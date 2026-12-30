"""Learn side deck plans by playing duels, then test them in whole best-of-3 matches.

    python scripts/train/side_deck.py run --keep DIR [--hours 2.5] [--test-hours 1] [--procs 5] [--device cuda]

`run` starts the duel processes, refits the plans every few minutes (each process then plays the newest ones) and copies
everything to --keep. Started again with the same --keep it goes on where it stopped. After the training hours the plans
are frozen and tested on deals that were never trained on; `report` prints that test again.

One deck (`--focus D.ydk --decks a.ydk,b.ydk,...`): only duels between that deck and the others are played, and the
opponents learn to side against it too. With `--base-ckpt` the test compares two bots on the same matches: that bot,
which does not side, against `--ckpt` without and with the plans. The opponents are played by --base-ckpt and side.
scripts/train/match_specialist.py runs this together with the deck's fine-tune.

Training: one deal is played by the unsided deck and by 5 side plans, in the same seat, so each plan is compared with not
siding. Half of the deals are against an opponent who sides with its own current plan.
Test: see `Match` below. Method and earlier results: docs/design/side-deck.md.
"""

import argparse
import glob
import json
import os
import random
import shutil
import signal
import subprocess
import sys
import time
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from decklight.decks import load_ydk
from decklight.eval import siding as S

DECKS = ("branded,ryzeal-mitsurugi-meta1,kewl-tune-meta1,sky-striker-meta1,radiant-typhoon-meta1,power-patron-artmage-meta1")
ARMS = 6
SEEDS = {"train": (0, 2_000_000_000), "test": (2_000_000_000, 4_000_000_000)}  # so no test deal was trained on
CELLS = [(0, 0), (1, 0), (0, 1), (2, 0), (0, 2), (2, 2)]  # strategies of the two players, S.NEVER etc.
BASE, TRAINED = 0, 1
FOCUS_CELLS = [(0, 2, BASE), (0, 2, TRAINED), (1, 2, TRAINED), (2, 2, TRAINED)]  # and who plays the focus deck


def deck_file(name):
    """A .ydk path, or a name in decks/pool."""
    return Path(name) if str(name).endswith(".ydk") else ROOT / f"decks/pool/{name}.ydk"


def lists(a):
    """All decks of the run, the focus deck first."""
    names = [n for n in a.decks.split(",") if n]
    return [a.focus, *(n for n in names if n != a.focus)] if a.focus else names


def load(names):
    """name (of a path: the file's name) -> (deck, side deck cards that go to the main deck, main deck)."""
    from decklight.web.view import DB

    stats = DB.stats()
    out = {}
    for n in names:
        d, key = load_ydk(deck_file(n)), deck_file(n).stem
        if key in out:
            raise SystemExit(f"two decks are named {key}")
        out[key] = (d, Counter(c for c in d.side if not stats[c][5] & S.EXTRA_TYPES), Counter(d.main))
    return out


def draw_pair(names, focus, rng):
    """Two different decks; with a focus deck it is always one of them, on either side."""
    if not focus:
        return rng.sample(names, 2)
    pair = [focus, rng.choice([n for n in names if n != focus])]
    return pair if rng.random() < 0.6 else pair[::-1]  # 60% of the deals compare the focus deck's own plans


def rows(pattern):
    out = []
    for f in sorted(glob.glob(pattern)):
        for line in open(f):  # noqa: SIM115
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:  # a line cut by a crash
                pass
    return out


def write(path, obj):
    tmp = Path(f"{path}.tmp")
    tmp.write_text(json.dumps(obj))
    tmp.replace(path)


def parse_lams(spec):
    return tuple(float(x.strip()) for x in spec.split(",") if x.strip())


def load_train_rows(work, cache_dir=""):
    """Load training rows from work and an optional earlier run (make_plans counts a repeated row once)."""
    data = []
    if cache_dir:
        data.extend(rows(f"{cache_dir}/train-*.jsonl"))
    data.extend(rows(f"{work}/train-*.jsonl"))
    return data


# ---- duel process ----

def visible(buf, live):
    """(game, seat, card, copies) of every opponent card that the seats to act can name now: their cards on the field, in
    the GY and banished, face-up Extra Deck and revealed hand cards, also ours that they own. No tokens, and no Xyz
    materials, whose owner is not in the observation. The room client keeps the same (edopro/match_memory)."""
    rows = buf["cards"][live]
    code, owner, where = rows[:, :, 0], rows[:, :, 4], rows[:, :, 1]
    shown = buf["card_mask"][live] & (code != 0) & (owner == 1) & (where != 8) & (rows[:, :, 7] & 0x4000 == 0)
    held = buf["card_known"][live] == 1  # a hidden hand card that was shown before
    code = np.where(held, buf["known_code"][live], code)
    i, j = np.nonzero(shown | (held & (code != 0)))
    key, n = np.unique(np.stack([buf["game"][live][i], buf["player"][live][i], code[i, j]]), axis=1, return_counts=True)
    return zip(*key.tolist(), n.tolist())


class Player:
    """The policy on both sides of many duels at once."""

    def __init__(self, device, envs, ckpt=None, emb=None, base=None):
        import torch

        from decklight.engine.duel import Engine
        from decklight.eval.bc_policy import BCPolicy

        ckpt_path = Path(ckpt) if ckpt else ROOT / "data/cache/ppoB40/best.pt"
        emb_path = Path(emb) if emb else ROOT / "data/cards/emb/qwen3-0.6b-d512.npz"
        torch.set_num_threads(1)
        self.engine, self.envs = Engine(), envs
        self.policy = BCPolicy(ckpt_path, emb_path, threads=1, device=device)
        self.base = BCPolicy(Path(base), emb_path, threads=1, device=device) if base else None
        self.seen = []

    def play(self, games, trained=None, watch=False):
        """games: (first deck, second deck, seed). -> (winning seat or None, turns, cut at the decision cap) each.

        trained: per game, the seats that `ckpt` plays; `base` plays the others. None = `ckpt` plays every seat.
        watch: keep in self.seen, per game and seat, the opponent's cards that the seat saw (`visible`)."""
        from decklight.engine.cpp_env import VecEnv
        from decklight.eval.loopguard import LoopGuard

        self.seen = [({}, {}) for _ in games]
        if not games:  # every match of a batch ended 2-0
            return []

        for p in (self.policy, self.base):
            if p is not None:
                p.guard = LoopGuard()  # nothing remembered from the last batch, so a duel does not depend on it
        by_ckpt = None if trained is None else np.array([[s in t for s in (0, 1)] for t in trained])
        ids, decks, sched = {}, [], []
        for d0, d1, seed in games:
            for d in (d0, d1):
                key = (tuple(d.main), tuple(d.extra))
                if key not in ids:
                    ids[key] = len(decks)
                    decks.append(d)
            sched.append((ids[tuple(d0.main), tuple(d0.extra)], ids[tuple(d1.main), tuple(d1.extra)], seed))
        vec = VecEnv(self.engine, decks, min(self.envs, len(sched)), 1, seed=0)
        vec.set_schedule(sched)
        vec.set_max_decisions(3000)
        out = [None] * len(sched)
        buf, n = vec.async_reset(), vec.num_envs

        def collect():
            for ep in vec.pop_finished():
                out[ep.index] = (ep.winner if ep.winner in (0, 1) else None, ep.turns, ep.winner == VecEnv.TRUNCATED)

        while True:
            ready = np.asarray(vec.recv(max(1, n // 4), n), dtype=np.int64)
            collect()
            live = np.ascontiguousarray(ready[buf["player"][ready] != -1])
            if len(live):
                if watch:
                    for g, p, c, k in visible(buf, live):
                        have = self.seen[g][p]
                        have[c] = max(have.get(c, 0), k)
                if by_ckpt is None:
                    vec.send(live, self.policy(buf, live))
                else:
                    ours, act = by_ckpt[buf["game"][live], buf["player"][live]], np.zeros(len(live), np.int32)
                    for mask, policy in ((ours, self.policy), (~ours, self.base)):
                        if mask.any():
                            act[mask] = policy(buf, live[mask])
                    vec.send(live, act)
            elif vec.remaining == 0 or len(ready) == 0:
                break
        collect()
        if None in out:
            raise RuntimeError("duels missing from a batch")
        return out


def random_plan(side, main, rng):
    plan = []
    for _ in range(rng.choice([1, 2, 3, 4])):
        # by copy, like shuffled cards: a 3-of is taken three times as often as a 1-of
        c = S.candidates(side, main, plan)
        plan.append(rng.choices(c, [side[i] * main[o] for i, o in c])[0])
    return plan


def read_plans(path):
    if not Path(path).exists():
        return None
    p = json.loads(Path(path).read_text())
    ctx = {(e["deck"], e["opp"], e["first"]): e for e in p["contexts"]}
    return S.Plans({c: [tuple(s) for s in e["best"]] for c, e in ctx.items()}, frozenset(map(tuple, p["second"]))), {
        c: [[tuple(s) for s in d] for d in e["draws"]] for c, e in ctx.items()}


def train_batch(player, cards, plans, rng, deals, focus=None):
    names = list(cards)
    sided = lambda n, swaps: replace(cards[n][0], main=tuple(S.apply_swaps(cards[n][0].main, swaps)))
    games, meta = [], []
    for _ in range(deals):
        me, opp = draw_pair(names, focus, rng)
        first, seed = rng.random() < 0.5, rng.randrange(*SEEDS["train"])
        osided = plans is not None and rng.random() < 0.5
        them = sided(opp, plans[0].swaps.get((opp, me, not first), [])) if osided else cards[opp][0]
        draws = plans[1].get((me, opp, first)) if plans else None
        for arm in range(ARMS):
            swaps = [] if arm == 0 else rng.choice(draws) if draws and arm > 2 else random_plan(*cards[me][1:], rng)
            mine = sided(me, swaps)
            games.append((mine, them, seed) if first else (them, mine, seed))
            meta.append({"deck": me, "opp": opp, "first": first, "osided": osided, "seed": seed, "arm": arm, "swaps": swaps})
    out = []
    for m, (w, turns, cut) in zip(meta, player.play(games)):
        out.append({**m, "win": 0.5 if w is None else float((w == 0) == m["first"]), "turns": turns, "cut": cut})
    return out


class Match:
    """One best-of-3 between player 0 and player 1. All cells of CELLS share the deals and duel 1, so they differ only
    in how the players side and who starts. The loser of a duel chooses who starts the next one, as on Multirole."""

    def __init__(self, decks, plans, cell, seeds, start):
        self.decks, self.plans, self.cell, self.seeds = decks, plans, cell, seeds
        self.start, self.swaps, self.results = start, ((), ()), []

    def next(self):
        """(deck names, swaps, starting player, seed) of the next duel. A third entry of the cell is not read here."""
        if self.results:
            last = self.results[-1]
            loser = 1 - self.start if last is None else 1 - last  # after a draw the other player starts
            d = self.decks
            self.swaps = tuple(self.plans.side(self.cell[p], d[p], d[1 - p], p == loser) for p in (0, 1))
            goes_first = last is None or self.plans.starts(self.cell[loser], d[loser], d[1 - loser])
            self.start = loser if goes_first else 1 - loser
        return self.decks, self.swaps, self.start, self.seeds[len(self.results)]


def test_batch(player, cards, plans, rng, deals, focus=None):
    """With a focus deck and two bots, player 0 has the focus deck and the cells are FOCUS_CELLS."""
    names, matches, two = list(cards), [], player.base is not None
    for _ in range(deals):
        decks = (focus, rng.choice([n for n in names if n != focus])) if two else tuple(draw_pair(names, focus, rng))
        seeds = [rng.randrange(*SEEDS["test"]) for _ in range(3)]
        matches += [Match(decks, plans, c, seeds, s) for s in (0, 1) for c in (FOCUS_CELLS if two else CELLS)]
    first = [m.start for m in matches]
    for _ in range(3):
        live = [m for m in matches if S.score(m.results) is None]
        jobs = {}
        for m in live:
            # cells that agree so far play the same duel only once
            jobs.setdefault((*m.next(), m.cell[2] if two else None), []).append(m)
        games = []
        for names2, swaps, start, seed, _ in jobs:
            d = [replace(cards[n][0], main=tuple(S.apply_swaps(cards[n][0].main, s))) for n, s in zip(names2, swaps)]
            games.append((d[start], d[1 - start], seed))
        trained = [() if who == BASE else (0 if start == 0 else 1,) for _, _, start, _, who in jobs] if two else None
        for (_, _, start, _, _), ms, (w, _, _) in zip(jobs, jobs.values(), player.play(games, trained)):
            for m in ms:
                m.results.append(None if w is None else start if w == 0 else 1 - start)
    return [{"decks": m.decks, "seed": m.seeds[0], "start": s, "cell": m.cell, "results": m.results,
             "score": S.score(m.results)} for m, s in zip(matches, first)]


def worker(a):
    cards, focus = load(lists(a)), deck_file(a.focus).stem if a.focus else None
    player = Player(a.device, a.envs, ckpt=a.ckpt, emb=a.emb, base=a.base_ckpt if a.phase == "test" else None)
    rng = random.Random(f"{a.phase}-{a.tag}-{os.getpid()}-{time.time_ns()}")
    out = Path(a.work) / f"{a.phase}-{a.tag}.jsonl"
    while True:
        plans = read_plans(Path(a.work) / ("plans.json" if a.phase == "train" else "final.json"))
        # A rare duel keeps one engine step busy for many minutes. The alarm ends the process, also inside C++; `run`
        # starts it again. Whole deals are lost, never single plans.
        signal.alarm(a.limit)
        r = train_batch(player, cards, plans, rng, a.deals, focus) if a.phase == "train" else test_batch(
            player, cards, plans[0], rng, max(1, a.deals // 2), focus)
        signal.alarm(0)
        with open(out, "a") as f:
            f.write("".join(json.dumps(x) + "\n" for x in r))


# ---- plans and report ----

def make_plans(a, final=False):
    """Fit all training duels -> plans.json (or final.json)."""
    from decklight.web.view import DB

    cards, focus = load(lists(a)), deck_file(a.focus).stem if a.focus else None
    data = load_train_rows(a.work, a.cache_dir)
    pairs = S.paired(data)
    if len(pairs) < a.min_pairs:
        return "too few duels for a fit"
    lams = parse_lams(a.lam_grid)
    model = S.fit(pairs, lams=lams)
    ctxs = [(d, o, f) for d in cards for o in cards if o != d and (not focus or focus in (d, o)) for f in (True, False)]
    draws = {} if final else S.draw_plans(model, ctxs, {n: c[1:] for n, c in cards.items()}, 24, np.random.default_rng())
    entries, names = [], DB.names()
    for c in ctxs:
        # A fit that predicts held-out deals no better than "no effect" is noise: do not side on it.
        plan, gain, se = S.best_plan(model, c, *cards[c[0]][1:]) if model.helps else ([], 0.0, 0.0)
        entries.append({"deck": c[0], "opp": c[1], "first": c[2], "best": plan, "gain": gain, "se": se, "draws": draws.get(c, []),
                        "in": dict(Counter(names[i] for i, _ in plan)), "out": dict(Counter(names[o] for _, o in plan))})
    # Which seat is better? Unsided duels by default. post-side reads the sided ones, but their swaps are random
    # or exploratory plans of training, not the plan the player will use, and up to five of them share a deal: one mean
    # per deal, or the error would be too small. Keyed by deal, so a row that is in two folders counts once.
    base, post = defaultdict(dict), defaultdict(lambda: defaultdict(dict))
    for r in data:
        for deck, opp, first, win in ((r["deck"], r["opp"], r["first"], r["win"]),
                                      (r["opp"], r["deck"], not r["first"], 1 - r["win"])):
            deal = (r["seed"], r["deck"], r["osided"])
            if r["arm"] == 0 and not r["osided"]:
                base[deck, opp, first][deal] = win
            elif r["arm"] != 0 and r["swaps"]:
                post[deck, opp, first][deal][r["arm"]] = win
    wins_base = {c: list(g.values()) for c, g in base.items()}
    wins_post = {c: [np.mean(list(d.values())) for d in g.values()] for c, g in post.items()}
    second = []
    for d, o in sorted({c[:2] for c in ctxs}):
        if a.seat_mode == "post-side":
            fp, sp = wins_post.get((d, o, True), []), wins_post.get((d, o, False), [])
            f, s = (fp, sp) if min(len(fp), len(sp)) > 30 else (wins_base.get((d, o, True), []), wins_base.get((d, o, False), []))
        else:
            f, s = wins_base.get((d, o, True), []), wins_base.get((d, o, False), [])
        if min(len(f), len(s)) > 30 and np.mean(s) - np.mean(f) > np.sqrt(np.var(f) / len(f) + np.var(s) / len(s)):
            second.append((d, o))
    write(Path(a.work) / ("final.json" if final else "plans.json"),
          {"duels": len(data), "lambda": model.lam, "lam_grid": list(lams), "seat_mode": a.seat_mode,
           "ckpt": str(a.ckpt), "helps": bool(model.helps), "contexts": entries, "second": second})
    y = np.array([p[3] for p in pairs])
    n = np.array([len(p[2]) for p in pairs])
    by_k = ", ".join(f"{k}: {100 * y[n == k].mean():+.1f}" for k in sorted(set(n)) if (n == k).sum() > 100)
    sides = [e for e in entries if e["best"]]
    return (f"{len(data)} duels, lambda {model.lam:g}, beats no effect: {model.helps}; {len(sides)} of {len(entries)} situations "
            f"side, mean estimated gain {100 * np.mean([e['gain'] for e in sides] or [0]):+.1f} pp; go second in {len(second)}; "
            f"mean change by swaps {by_k}")


def report(a):
    """Match results of the frozen plans. Each line compares two strategies of one player on the same deals."""
    ms = {(r["seed"], r["start"], tuple(r["decks"]), tuple(r["cell"])): r["score"] for r in rows(f"{a.work}/test-*.jsonl")}
    bases = sorted({k[:3] for k in ms})
    rng, lines = np.random.default_rng(1), [f"{len(bases)} deals and starts, {len(ms)} matches"]

    def line(name, terms, keep=lambda deck, opp: True):
        diffs, level, groups = [], [], []
        for b in bases:
            for player, new, old in terms:
                if keep(b[2][player], b[2][1 - player]) and (*b, new) in ms and (*b, old) in ms:
                    n, o = ms[(*b, new)], ms[(*b, old)]
                    diffs.append((n - o) * (1 if player == 0 else -1))
                    level.append(o if player == 0 else 1 - o)
                    groups.append(b[0])
        if not diffs:
            return
        d, (u, i) = np.array(diffs), np.unique(groups, return_inverse=True)
        tot, cnt = np.bincount(i, d), np.bincount(i)
        w = rng.multinomial(len(u), np.ones(len(u)) / len(u), 2000)
        lo, hi = np.quantile((w @ tot) / (w @ cnt), [0.025, 0.975])
        lines.append(f"{name:64} n {len(d):6}  {100 * np.mean(level):5.1f}% -> {100 * (np.mean(level) + d.mean()):5.1f}%  "
                     f"{100 * d.mean():+5.1f} pp [{100 * lo:+.1f}, {100 * hi:+.1f}]")

    if a.base_ckpt:
        base, new, side, seat = FOCUS_CELLS
        line("trained bot instead of the base bot, no siding", [(0, new, base)])
        line("  and side plans", [(0, side, new)])
        line("  and seat choice", [(0, seat, side)])
        line("ALL TOGETHER against the base bot without siding", [(0, seat, base)])
        for n in sorted({b[2][1] for b in bases}):
            line(f"  all together, against {n}", [(0, seat, base)], lambda d, o, n=n: o == n)
        text = "\n".join(lines)
        (Path(a.work) / "report.txt").write_text(text + "\n")
        return text
    side = [(0, (1, 0), (0, 0)), (1, (0, 1), (0, 0))]
    line("side plans, opponent never sides", side)
    line("side plans + seat choice, opponent never sides", [(0, (2, 0), (0, 0)), (1, (0, 2), (0, 0))])
    line("side plans + seat choice, opponent does the same", [(0, (2, 2), (0, 2)), (1, (2, 2), (2, 0))])
    line("seat choice alone", [(0, (2, 0), (1, 0)), (1, (0, 2), (0, 1))])
    for n in load(lists(a)):
        line(f"  side plans + seat choice, {n}", [(0, (2, 0), (0, 0)), (1, (0, 2), (0, 0))], lambda d, o, n=n: d == n)
    text = "\n".join(lines)
    (Path(a.work) / "report.txt").write_text(text + "\n")
    return text


# ---- the whole run ----

def run(a, script=__file__, fit=make_plans, report=report, extra=()):
    """script, fit, report, extra: another program with the same worker arguments and file names (side_model.py)."""
    work, keep = Path(a.work), Path(a.keep)
    work.mkdir(parents=True, exist_ok=True)
    keep.mkdir(parents=True, exist_ok=True)
    for f in keep.iterdir():
        if f.is_file() and not (work / f.name).exists():
            shutil.copy(f, work / f.name)
    state_file, log = work / "state.json", open(work / "run.log", "a")  # noqa: SIM115
    state = json.loads(state_file.read_text()) if state_file.exists() else {"train": 0.0, "test": 0.0}

    def say(text):
        line = f"{time.strftime('%H:%M:%S')} {text}"
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    def save():
        write(state_file, state)
        for f in work.iterdir():
            old = keep / f.name
            if f.is_file() and f.suffix != ".tmp" and (not old.exists() or old.stat().st_mtime < f.stat().st_mtime):
                tmp = keep / f"{f.name}.part"
                shutil.copy(f, tmp)
                tmp.replace(old)

    count = lambda phase: sum(1 for f in work.glob(f"{phase}-*.jsonl") for _ in open(f))  # noqa: SIM115
    sid = time.strftime("%m%d%H%M%S")

    def phase(name, hours, every, refresh):
        if state[name] >= hours * 3600:
            return
        env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}

        def start(k):
            cmd = [sys.executable, script, "worker", "--phase", name, "--tag", f"{sid}-{k}", "--work", str(work), "--decks", a.decks,
                   "--device", a.device, "--envs", str(a.envs), "--deals", str(a.deals), "--limit", str(a.limit),
                   "--ckpt", a.ckpt, "--emb", a.emb]
            cmd += ["--focus", a.focus] if a.focus else []
            cmd += ["--base-ckpt", a.base_ckpt] if a.base_ckpt else []
            cmd += extra
            return subprocess.Popen(cmd, env=env, stderr=open(work / "worker-errors.log", "a"))

        procs, bad, stuck = [start(k) for k in range(a.procs)], 0, 0
        t = last = tick = time.time()
        n0 = n = count(name)
        try:
            while state[name] < hours * 3600:
                time.sleep(min(10, every))
                now = time.time()
                state[name] += now - tick
                tick = now
                for k, p in enumerate(procs):
                    if p.poll() is not None:
                        if p.returncode == -signal.SIGALRM:
                            stuck += 1
                        else:
                            bad += 1
                            say(f"process {k} ended with code {p.returncode}")
                            if bad > 3 * a.procs:
                                raise SystemExit("too many failed processes, see worker-errors.log")
                        procs[k] = start(k)
                if now - last >= every:
                    new = count(name)
                    say(f"{name}: {new} rows, {60 * (new - n) / (now - last):.0f} a minute, {state[name] / 3600:.2f} of {hours} h, "
                        f"batches over the time limit {stuck}")
                    n, last = new, now
                    say(refresh())
                    save()
        finally:
            for p in procs:
                p.kill()
            for p in procs:
                p.wait()
            save()
        say(f"{name} done: {count(name) - n0} rows in {(time.time() - t) / 60:.0f} minutes")

    say(f"decks {a.decks}; {a.procs} processes on {a.device}; so far {state}")
    phase("train", a.hours, a.every, lambda: "plans: " + fit(a))
    if not (work / "final.json").exists():
        say("final plans: " + fit(a, final=True))
        if not (work / "final.json").exists():
            raise SystemExit("no final plans")
        save()
        for e in json.loads((work / "final.json").read_text()).get("contexts", []):
            if e["best"]:
                say(f"  {e['deck']} against {e['opp']}, going {'first' if e['first'] else 'second'}: in {e['in']} out {e['out']} "
                    f"({100 * e['gain']:+.1f} +- {100 * e['se']:.1f} pp)")
    phase("test", a.test_hours, a.every, lambda: "test so far\n" + report(a))
    say("RESULT\n" + report(a))
    say("ALL DONE")
    save()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["run", "worker", "fit", "report"])
    p.add_argument("--work", default=str(ROOT / "runs/side-deck"))
    p.add_argument("--keep", default=str(ROOT / "runs/side-deck-keep"))
    p.add_argument("--decks", default=DECKS, help="names in decks/pool or .ydk paths, comma separated")
    p.add_argument("--focus", default="", help="one deck (name or .ydk): only its duels against --decks are played")
    p.add_argument("--base-ckpt", default="", help="with --focus: the bot that --ckpt is tested against")
    p.add_argument("--hours", type=float, default=2.5)
    p.add_argument("--test-hours", type=float, default=1.0)
    p.add_argument("--every", type=float, default=480, help="seconds between refits and saves")
    p.add_argument("--procs", type=int, default=5)
    p.add_argument("--device", default="cuda")
    p.add_argument("--envs", type=int, default=96)
    p.add_argument("--deals", type=int, default=16, help="deals in one training batch")
    p.add_argument("--limit", type=int, default=300, help="seconds before a stuck batch is given up")
    p.add_argument("--min-pairs", type=int, default=500, help="sided duels needed for the first fit")
    p.add_argument("--phase", default="train")
    p.add_argument("--tag", default="0")
    p.add_argument("--ckpt", default=str(ROOT / "data/cache/ppoB40/best.pt"),
                   help="policy checkpoint (pass distilled Forge release best.pt after a Forge round)")
    p.add_argument("--emb", default=os.environ.get("YGO_EMB") or str(ROOT / "data/cards/emb/qwen3-0.6b-d512.npz"),
                   help="card text embeddings npz (default: $YGO_EMB, then the stock file)")
    p.add_argument("--lam-grid", default="10000,3000,1000,300,100,30",
                   help="ridge shrinkage grid for CV (widened above 1000)")
    p.add_argument("--seat-mode", choices=["post-side", "unsided"], default="unsided",
                   help="duels that decide who goes second: unsided (measured), or post-side (falls back if sparse)")
    p.add_argument("--cache-dir", default="",
                   help="optional previous run dir whose train-*.jsonl rows are reused incrementally")
    a = p.parse_args()
    if a.base_ckpt and not a.focus:
        p.error("--base-ckpt needs --focus")
    if a.command == "run":
        run(a)
    elif a.command == "worker":
        worker(a)
    else:
        print(make_plans(a, final=True) if a.command == "fit" else report(a))


if __name__ == "__main__":
    main()
