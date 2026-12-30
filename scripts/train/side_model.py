"""Train the side deck model (src/decklight/eval/side_model.py) and test it against decks it never met.

    python scripts/train/side_model.py run --keep DIR [--focus D.ydk] [--hours 3] [--test-hours 1.5] [--device cuda]

1. lists   the known decklists are split by deck type. Held-out types, and lists close to them, are never trained on.
2. guesser the author's deck guesser learns from the training lists (--guesser-steps 0 leaves it out)
3. train   simulated matches between training lists; before duel 2 or 3 one deal is played by the unsided deck and by 5
           side plans in the same seat. Each player knows only the cards it saw in the earlier duels.
4. test    whole best-of-3 matches against held-out decks: no siding, the same swaps against everyone, the model with the
           cards of duel 1, and the model with all cards seen. The opponent always sides with the model.

--focus: this deck plays --focus-share of the training deals and all test matches. Custom cards: YGO_EXTRA_CARDS, YGO_EMB.
--staples 0.4: in this share of the training deals the deck that sides has most of its side deck drawn from the cards that
many side decks hold. Each card is then tried in many decks, and --focus tries cards it does not run (listed in the report).
--test-decks all: a model for many decks. Use a small --focus-share with it.
--extend DIR: start with the lists and training duels of an earlier --keep folder; the test also plays against its model.
Everything is copied to --keep; the same command goes on where it stopped. Result: <keep>/final.npz and report.txt.
Method: docs/design/side-model.md.
"""

import argparse
import glob
import gzip
import hashlib
import json
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/train"))
import side_deck as SD

from decklight.decks import Deck, load_ydk
from decklight.eval import side_model as M
from decklight.eval import siding as S

SOURCES = "data/cache/wsp_prior/public,decks/pool,decks/meta-2026-11,decks/x4b"
ARMS = 6
CELLS = [M.NEVER, M.GENERAL, M.FIRST, M.STACKED]
EARLIER = "earlier"  # the model of --extend, with all cards seen
ALL_SEEN = "all seen"  # --all-seen: the model as if every Main and Extra Deck card of the opponent had been seen
STAPLE_LISTS = 5  # a staple is in this many side decks of the training lists
REAL_CARDS = 5  # side deck cards that stay when the others are drawn
SEEDS = {"train": (6_000_000_000, 8_000_000_000), "test": (8_000_000_000, 10_000_000_000)}  # apart from side_deck's


# ---- decklists ----

def split_lists(decks, canon, held_percent, near=0.3):
    """decks: name -> (Main and Extra Deck codes, label). -> (training names, held-out names).

    A label is held out by its hash. A training list that has `near` or more of the uncommon cards of a held-out list is
    left out of both, as it is the same deck under another label."""
    sets = {n: {canon(c) for c in cards} - {None} for n, (cards, _) in decks.items()}
    df = Counter(c for s in sets.values() for c in s)
    # (the largest deck types have about 4% of the lists; their own cards must not pass as common)
    common = {c for c, n in df.items() if n >= max(3, 0.08 * len(sets))}
    held = [n for n, (_, label) in decks.items()
            if label_hash(label) < held_percent]
    rare = [r for r in (sets[n] - common for n in held) if r]
    train = [n for n in decks if n not in set(held) and all(len(sets[n] & r) < near * len(r) for r in rare)]
    return train, held


def prepare_lists(a):
    """Every list of --sources whose cards the engine and the embeddings know -> <work>/lists.json."""
    out = Path(a.work) / "lists.json"
    if out.exists():
        return
    env = Env(a, lists=False)
    decks, seen, unknown = {}, set(), 0
    for src in a.sources.split(","):
        base = ROOT / src
        files = [str(base)] if base.suffix == ".ydk" else sorted(glob.glob(f"{base}/**/*.ydk", recursive=True))
        for f in files:
            d = load_ydk(f)
            key = tuple(sorted(d.main + d.extra))
            if key in seen or not 40 <= len(d.main) <= 60:
                continue
            if any(c not in env.types for c in (*d.main, *d.extra, *d.side)):
                unknown += 1
                continue
            seen.add(key)
            decks[Path(f).stem] = d
    label = lambda n: re.sub(r"^[0-9a-f]{16}-|-meta\d+$", "", n)
    train, held = split_lists({n: (d.main + d.extra, label(n)) for n, d in decks.items()}, env.canon, a.held_percent)
    full = lambda names: sum(len(decks[n].side) == 15 for n in names)
    if min(full(train), len(held)) < 5:
        raise SystemExit(f"too few lists: {len(train)} to train ({full(train)} with a side deck), {len(held)} held out")
    SD.write(out, {"decks": {n: [d.main, d.extra, d.side] for n, d in decks.items() if n in {*train, *held}},
                   "label": {n: label(n) for n in (*train, *held)}, "train": train, "held": held})
    print(f"{len(decks)} lists ({unknown} with unknown cards left out): {len(train)} to train, {full(train)} of them with 15 side "
          f"deck cards; {len(held)} held out from {len({label(n) for n in held})} deck types", flush=True)


def label_hash(label):
    return int(hashlib.md5(label.encode()).hexdigest()[:8], 16) % 100


def prepare_guesser(a):
    """Train the deck guesser on the training lists only -> <work>/guesser.pt, and guesser.json: is it used?"""
    out = Path(a.work) / "guesser.pt"
    if a.guesser_steps <= 0 or (Path(a.work) / "guesser.json").exists():
        return
    z = json.loads((Path(a.work) / "lists.json").read_text())
    corpus = Path(a.work) / "corpus.json.gz"
    with gzip.open(corpus, "wt") as f:
        json.dump({"decks": [{"main": z["decks"][n][0], "extra": z["decks"][n][1], "arch": z["label"][n]} for n in z["train"]]}, f)
    d, t = Path(a.work) / "guesser", time.time()
    cmd = [sys.executable, "-u", str(ROOT / "scripts/eval/wsp/belief/train_deck_guess.py"), "--corpus", str(corpus), "--emb", a.emb,
           "--out", str(d), "--steps", str(a.guesser_steps), "--eval-every", str(a.guesser_steps), "--eval-n", "60", "--batch", "128",
           "--struct", "1", "--device", a.device]
    log = Path(a.work) / "guesser.log"
    with open(log, "w") as f:
        # its last step is an evaluation for the search, which is not needed here
        p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT)
        while p.poll() is None and not (d / "final.pt").exists():
            time.sleep(1)
        time.sleep(3)
        p.kill()
        p.wait()
    if not (d / "final.pt").exists():
        raise SystemExit(f"the deck guesser did not train, see {log}: {log.read_text()[-400:]}")
    (d / "final.pt").replace(out)
    # Its trainer leaves out the types with a hash below 15 and lists close to them, so those can judge it here.
    env, rng = Env(a), np.random.default_rng(0)
    plain, res = M.Guess(env.known, env.space), []
    for n in [n for n in env.train if label_hash(env.label[n]) < 15] * 3:
        cards = [*env.decks[n].main, *env.decks[n].extra]
        seen = [dict(Counter(int(c) for c in rng.choice(cards, int(rng.integers(4, 16)), replace=False)))]
        true = env.guess._mean(Counter(cards).items())
        res.append([cosine(g.known(seen, env.same[n]).guess, true) for g in (plain, env.guess)])
    lists, both = np.mean(res, 0) if res else (0.0, 0.0)
    SD.write(Path(a.work) / "guesser.json", {"use": bool(both > lists), "lists": float(lists), "with": float(both), "n": len(res)})
    print(f"deck guesser trained in {time.time() - t:.0f} s; guessed deck against the real one, {len(res)} cases of types it never "
          f"saw: decklists {lists:.2f}, with the guesser {both:.2f} -> {'used' if both > lists else 'not used'}", flush=True)


def cosine(a, b):
    size = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / size) if size else 0.0


class Env:
    """Card data, decklists and the guess, the same in every process."""

    def __init__(self, a, lists=True):
        from decklight.engine.resources import load_cards
        from decklight.model.deck_guess import load_card_embeddings, make_canon
        from decklight.web.view import DB

        self.types = {c: v[5] for c, v in DB.stats().items()}
        codes, emb = load_card_embeddings(a.emb)
        cards = load_cards()
        self.canon = make_canon({int(c): i for i, c in enumerate(codes.tolist())}, cards)
        if not lists:
            return
        z = json.loads((Path(a.work) / "lists.json").read_text())
        self.decks = {n: Deck(name=n, main=tuple(m), extra=tuple(e), side=tuple(s)) for n, (m, e, s) in z["decks"].items()}
        self.train, self.held, self.label = z["train"], z["held"], z["label"]
        self.focus = ""
        if a.focus:
            f = SD.deck_file(a.focus)
            self.focus = f.stem
            self.decks[self.focus] = load_ydk(f)
            self.label[self.focus] = self.focus
            missing = {c for c in (*self.decks[self.focus].main, *self.decks[self.focus].side) if self.canon(c) is None}
            if missing:
                raise SystemExit(f"cards of --focus without a text in {a.emb}: {sorted(missing)} (set YGO_EMB)")
        self.cards = {n: M.split_deck(d.main, d.side, self.types) for n, d in self.decks.items()}
        self.sided = [n for n in self.train if sum(self.cards[n][1].values()) >= 10]
        self.held_sided = [n for n in self.held if n != self.focus and sum(self.cards[n][1].values()) >= 10]
        if self.focus and not self.cards[self.focus][1]:
            raise SystemExit("--focus has no side deck")
        known = [(Counter(d.main) + Counter(d.extra), Counter(d.side)) for d in (self.decks[n] for n in self.train)]
        own = [*self.decks[self.focus].main, *self.decks[self.focus].side] if self.focus else []
        self.space = M.CardSpace(codes, emb, self.types, {c for b, s in known for c in (*b, *s)} | set(own), self.canon)
        self.guesser = load_guesser(Path(a.work) / "guesser.pt", codes, emb, cards)
        self.known = known
        # Per training list, the known lists of the same deck type. Half of the training deals are played without them:
        # the opponent's own list is among the known ones, and the model would learn to trust every guess.
        self.same = {n: frozenset(i for i, k in enumerate(self.train) if self.label[k] == self.label[n]) for n in self.train}
        self.guess = M.Guess(known, self.space, self.guesser)
        self.staples = find_staples([self.cards[n] for n in self.train], self.canon)
        # weights of their own for the cards that many decks swap, and for those of the focus deck
        often = Counter(c for n in self.sided for c in set(self.cards[n][0]) | set(self.cards[n][1]))
        self.named = {c for c, _ in often.most_common(a.named)} | set(own)
        if a.staples:
            self.named |= set(self.staples)


def find_staples(cards, canon):
    """cards: (main, side) of the training lists. -> card -> (lists that side it, copies in those side decks, its limit).

    The limit is the most copies one list plays, so cards that the lists' ban list limits stay limited."""
    copies, limit = {}, Counter()
    for main, side in cards:
        for c, k in side.items():
            copies.setdefault(c, []).append(k)
        for c, k in (main + side).items():
            limit[c] = max(limit[c], k)
    out, prints = {}, set()
    for c, ks in sorted(copies.items(), key=lambda x: (-len(x[1]), x[0])):
        if len(ks) >= STAPLE_LISTS and canon(c) is not None and canon(c) not in prints:  # one print of each card
            prints.add(canon(c))
            out[c] = (len(ks), ks, min(limit[c], 3))
    return out


def staple_side(main, side, staples, canon, rng, size=15, keep=REAL_CARDS):
    """A side deck of `keep` cards of the real one and staples, the common ones more often, in the usual numbers."""
    real = [c for c, k in side.items() for _ in range(k)]
    out = Counter(rng.sample(real, min(keep, len(real))))
    have = Counter()
    for c, k in (main + out).items():
        have[canon(c)] += k
    pool = {c: n**0.5 for c, (n, _, limit) in staples.items() if have[canon(c)] < limit}
    while pool and sum(out.values()) < size:
        c = rng.choices(list(pool), list(pool.values()))[0]
        del pool[c]
        _, copies, limit = staples[c]
        k = min(rng.choice(copies), limit - have[canon(c)], size - sum(out.values()))
        out[c] += k
    return out


def load_guesser(path, codes, emb, cards):
    choice = path.with_suffix(".json")
    if not path.exists() or (choice.exists() and not json.loads(choice.read_text())["use"]):
        return None
    import torch

    from decklight.model.deck_guess import DeckGuesser, GuessConfig, card_relations

    z = torch.load(path, map_location="cpu", weights_only=False)
    order = np.argsort(codes)
    cfg = GuessConfig(**z["cfg"])
    m = DeckGuesser(emb[order], codes[order], cfg, relations=card_relations(codes[order], cards)[:2] if cfg.struct else None)
    m.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in z["state"].items()}, strict=False)
    return m.eval()


# ---- duels ----

def read_model(env, path):
    if not Path(path).exists():
        return None
    with np.load(path) as z:
        z = dict(z)
    return M.Sider(env.guess, M.SideModel.load(env.space, z, "full_"), M.SideModel.load(env.space, z, "general_"))


def sided(env, name, swaps):
    d = env.decks[name]
    return replace(d, main=tuple(S.apply_swaps(d.main, swaps))) if swaps else d


class Match:
    """A match up to some duel. The loser of a duel goes first in the next one, and both know that when they side."""

    def __init__(self, decks, start):
        self.decks, self.start, self.results, self.swaps = decks, start, [], ((), ())
        self.seen = ([], [])  # per player and earlier duel: the opponent's cards
        self.mine = None  # player 0's side deck, if it is not the list's own

    def game(self, env, seed):
        d = [sided(env, n, s) for n, s in zip(self.decks, self.swaps)]
        return d[self.start], d[1 - self.start], seed

    def note(self, winner, seen):
        """winner: the seat, or None. seen: per seat."""
        self.results.append(None if winner is None else self.start if winner == 0 else 1 - self.start)
        for p in (0, 1):
            self.seen[p].append(dict(seen[0 if p == self.start else 1]))
        # after a draw the other player starts
        self.start = 1 - self.start if winner is None else 1 - self.results[-1]

    def cards(self, env, p):
        main, side = env.cards[self.decks[p]]
        return main, side if p or self.mine is None else self.mine

    def side(self, env, sider, strategies, earlier=None):
        who = [earlier if s == EARLIER else sider for s in strategies]
        seen = [[Counter((*env.decks[self.decks[1 - p]].main, *env.decks[self.decks[1 - p]].extra))] if s == ALL_SEEN else self.seen[p]
                for p, s in enumerate(strategies)]
        self.swaps = tuple(who[p].side(M.STACKED if s in (EARLIER, ALL_SEEN) else s, self.decks[p], *self.cards(env, p), p == self.start, seen[p])
                           if who[p] else () for p, s in enumerate(strategies))


def train_batch(player, env, sider, rng, deals, a):
    draw = np.random.default_rng(rng.randrange(2**63))
    ms = []
    for _ in range(deals):
        staples = rng.random() < a.staples
        me = env.focus if env.focus and rng.random() < a.focus_share else rng.choice(env.train if staples else env.sided)
        opp = rng.choice([n for n in env.train if n != me])
        ms.append(Match((me, opp), rng.randrange(2)))
        if staples:
            ms[-1].mine = staple_side(*env.cards[me], env.staples, env.canon, rng)
    seed = lambda: rng.randrange(*SEEDS["train"])
    third = [rng.random() < a.third for _ in ms]
    for later in (False, True):
        part = [m for m, t in zip(ms, third) if t or not later]
        if later:
            for m in part:
                m.side(env, sider, (M.STACKED, M.STACKED))
        games = [m.game(env, seed()) for m in part]
        for m, (w, _, _), seen in zip(part, player.play(games, watch=True), player.seen):
            m.note(w, seen)
    out, games = [], []
    for m in ms:
        me, opp = m.decks
        main, side = m.cards(env, 0)
        osided = sider is not None and rng.random() < 0.5
        m.side(env, sider, (M.NEVER, M.STACKED if osided else M.NEVER))
        blind = rng.random() < 0.5
        known = env.guess.known(m.seen[0], env.same[opp] if blind else frozenset())
        first = m.start == 0
        plans = sider.full.draws(M.Situation(me, main, side, first, known.vector()), 3, draw) if sider else []
        plans = [p for p in plans if p]
        arms = [(), *plans, *(SD.random_plan(side, main, rng) for _ in range(ARMS - 1 - len(plans)))]
        s = seed()
        for swaps in arms:
            m.swaps = (tuple(swaps), m.swaps[1])
            games.append(m.game(env, s))
        out.append({"deck": me, "opp": opp, "first": first, "seed": s, "osided": osided, "blind": blind, "after": len(m.results),
                    "seen": [sorted(d.items()) for d in m.seen[0]], "swaps": [list(p) for p in arms], "win": [],
                    **({} if m.mine is None else {"side": sorted(m.mine.items())})})
    res = player.play(games)
    for k, r in enumerate(out):
        r["win"] = [0.5 if w is None else float((w == 0) == r["first"]) for w, _, _ in res[k * ARMS:(k + 1) * ARMS]]
    return out


def test_batch(player, env, sider, rng, deals, a, earlier=None):
    """Every strategy of player 0 plays the same deals and the same duel 1. Player 1 sides by the full model."""
    held, ms = [n for n in env.held if n != env.focus], []
    for _ in range(deals):
        if env.focus and a.test_decks == "focus":
            me = env.focus
        else:
            me = rng.choice(env.held_sided if env.held_sided and rng.random() < 0.5 else env.sided)
        opp, seeds = rng.choice([n for n in held if env.label[n] != env.label[me]]), [rng.randrange(*SEEDS["test"]) for _ in range(3)]
        ms += [(Match((me, opp), start), cell, seeds, start) for start in (0, 1)
               for cell in [*CELLS, *([EARLIER] if earlier else []), *([ALL_SEEN] if a.all_seen else [])]]
    for duel in range(3):
        jobs = {}
        for m, cell, seeds, _ in ms:
            if S.score(m.results) is None:
                if duel:
                    m.side(env, sider, (cell, M.STACKED), earlier)
                # strategies that agree so far play the same duel only once
                jobs.setdefault((m.decks, m.swaps, m.start, seeds[duel]), []).append(m)
        res = player.play([same[0].game(env, k[3]) for k, same in jobs.items()], watch=True)
        for same, (w, _, _), seen in zip(jobs.values(), res, player.seen):
            for m in same:
                m.note(w, seen)
    return [{"decks": m.decks, "seed": seeds[0], "start": start, "cell": cell, "results": m.results, "score": S.score(m.results),
             **({"seen": [sorted(d.items()) for d in m.seen[0]]} if cell == M.STACKED else {})} for m, cell, seeds, start in ms]


def worker(a):
    import torch

    torch.set_num_threads(1)
    env = Env(a)
    player = SD.Player(a.device, a.envs, ckpt=a.ckpt, emb=a.emb)
    rng = random.Random(f"{a.phase}-{a.tag}-{os.getpid()}-{time.time_ns()}")
    out, stamp, sider = Path(a.work) / f"{a.phase}-{a.tag}.jsonl", None, None
    earlier = read_model(env, Path(a.work) / "earlier.npz") if a.phase == "test" else None
    while True:
        model = Path(a.work) / ("plans.npz" if a.phase == "train" else "final.npz")
        if model.exists() and model.stat().st_mtime != stamp:
            stamp, sider = model.stat().st_mtime, read_model(env, model)
        signal.alarm(a.limit)  # see side_deck.worker
        r = (train_batch(player, env, sider, rng, a.deals, a) if a.phase == "train"
             else test_batch(player, env, sider, rng, max(1, a.deals // 2), a, earlier))
        signal.alarm(0)
        with open(out, "a") as f:
            f.write("".join(json.dumps(x) + "\n" for x in r))


# ---- fit and report ----

def fit(a, final=False):
    env = fit.env = getattr(fit, "env", None) or Env(a)
    data = SD.rows(f"{a.work}/train-*.jsonl")
    if sum(len(r["win"]) - 1 for r in data) < a.min_pairs:
        return "too few duels for a fit"
    deals = []
    for r in data:
        known = env.guess.known([dict(d) for d in r["seen"]], env.same[r["opp"]] if r["blind"] else frozenset())
        main, side = env.cards[r["deck"]]
        s = M.Situation(r["deck"], main, Counter(dict(r["side"])) if "side" in r else side, r["first"], known.vector())
        deals.append((env.label[r["opp"]], s, [([tuple(x) for x in w], y - r["win"][0]) for w, y in zip(r["swaps"][1:], r["win"][1:])]))
    lams = SD.parse_lams(a.lam_grid)
    full = M.SideModel(env.space, env.named, env.focus).fit(deals, lams)
    general = M.SideModel(env.space, env.named, env.focus, use_opponent=False).fit(deals, lams)
    path = Path(a.work) / ("final.npz" if final else "plans.npz")
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, **{f"full_{k}": v for k, v in full.save().items()}, **{f"general_{k}": v for k, v in general.save().items()})
    tmp.replace(path)
    info = {n: {"lambda": m.lam, "helps": m.helps, "skill": m.skill} for n, m in (("full", full), ("general", general))}
    if final:
        SD.write(Path(a.work) / "final.json", {"deals": len(data), "models": info, "ckpt": str(a.ckpt), "focus": env.focus})
    y = np.array([v for _, _, arms in deals for w, v in arms if w])
    text = "; ".join(f"{n}: lambda {m['lambda']:g}, explains {1e4 * m['skill']:.1f} per 10,000 on unseen deck types" for n, m in info.items())
    return f"{len(data)} deals, {len(y)} side plans, mean change {100 * y.mean():+.1f} pp; {text}"


def guess_quality(a, env, tests):
    """How close the guessed deck is to the real one (cosine of the text components), held-out opponents."""
    plain, out = M.Guess(env.known, env.space), []
    for n in (1, 2):
        got = {"decklists": [], "decklists and guesser": [], "confidence": []}
        for r in tests:
            if r["cell"] == M.STACKED and len(r["seen"]) >= n:
                d = env.decks[r["decks"][1]]
                true = env.guess._mean((Counter(d.main) + Counter(d.extra)).items())
                seen = [dict(x) for x in r["seen"][:n]]
                for name, g in (("decklists", plain), ("decklists and guesser", env.guess)):
                    v = g.known(seen)
                    got[name].append(cosine(v.guess, true))
                got["confidence"].append(v.confidence)
        if got["confidence"]:
            both = "" if env.guesser is None else f", with the guesser {np.mean(got['decklists and guesser']):.2f}"
            out.append(f"  after {n} duel(s): decklists {np.mean(got['decklists']):.2f}{both}; "
                       f"mean confidence {np.mean(got['confidence']):.2f}")
    return ["guessed deck against the real one (1 = the same):", *out] if out else []



def side_values(env, model, top=25):
    """The cards to bring for the focus deck: the value of each staple and own side card against an unknown opponent."""
    main, side = env.cards[env.focus]
    cards = sorted({*env.staples, *side})
    rows = 0
    for first in (True, False):
        s = M.Situation(env.focus, main, side, first, np.zeros(3 * M.OPP))
        x = model.rows(s, [*cards, *main])
        out = (x[len(cards):] * np.array([main[c] for c in main])[:, None]).sum(0) / sum(main.values())
        rows = rows + (x[:len(cards)] - out) / 2  # instead of an average card of the main deck
    value, error = rows @ model.mean, np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", rows, model.cov, rows), 0))
    order = np.argsort(error - value)[:top]
    return ["side deck cards by value - error, for one copy instead of an average main deck card (* = in the side deck now):",
            *(f"  {cards[i]:>10}{'*' if cards[i] in side else ' '} {100 * value[i]:+5.1f} +- {100 * error[i]:.1f} pp" for i in order)]


def report(a):
    env = fit.env = getattr(fit, "env", None) or Env(a)
    tests = SD.rows(f"{a.work}/test-*.jsonl")
    ms = {(r["seed"], r["start"], tuple(r["decks"]), r["cell"]): r for r in tests}
    bases = sorted({k[:3] for k in ms})
    rng = np.random.default_rng(1)
    lines = [f"{len(bases)} deals and starts, {len(ms)} matches, {len({b[2][1] for b in bases})} held-out decks"]

    def line(name, new, old, value=lambda r: r["score"], keep=lambda n, o: True):
        d, level, group = [], [], []
        for b in bases:
            n, o = ms.get((*b, new)), ms.get((*b, old))
            if n and o and keep(n, o):
                d.append(value(n) - value(o))
                level.append(value(o))
                group.append(b[2][1])  # by opponent: the question is how it does against another unseen deck
        if not d:
            return
        d, (u, i) = np.array(d), np.unique(group, return_inverse=True)
        tot, cnt = np.bincount(i, d), np.bincount(i)
        w = rng.multinomial(len(u), np.ones(len(u)) / len(u), 2000)
        lo, hi = np.quantile((w @ tot) / np.maximum(w @ cnt, 1), [0.025, 0.975])
        lines.append(f"{name:60} n {len(d):6}  {100 * np.mean(level):5.1f}% -> {100 * (np.mean(level) + d.mean()):5.1f}%  "
                     f"{100 * d.mean():+5.1f} pp [{100 * lo:+.1f}, {100 * hi:+.1f}]")

    line("the same swaps against everyone, instead of no siding", M.GENERAL, M.NEVER)
    line("side model, instead of no siding", M.STACKED, M.NEVER)
    line("side model, instead of the same swaps against everyone", M.STACKED, M.GENERAL)
    if a.test_decks == "all":
        for name, own in (("a deck of the training lists", set(env.sided)), ("a deck it never met", set(env.held_sided))):
            line(f"  the same, siding for {name}", M.STACKED, M.GENERAL, keep=lambda n, o, own=own: n["decks"][0] in own)
            line(f"  instead of no siding, for {name}", M.STACKED, M.NEVER, keep=lambda n, o, own=own: n["decks"][0] in own)
    won = lambda r: 0.5 if r["results"][2] is None else float(r["results"][2] == 0)
    line("duel 3: cards of duels 1 and 2, instead of duel 1 only", M.STACKED, M.FIRST, won,
         lambda n, o: len(n["results"]) == 3 and len(o["results"]) == 3)
    line("side model, instead of the model of --extend", M.STACKED, EARLIER)
    line("the opponent's whole deck known, instead of the cards seen", ALL_SEEN, M.STACKED)
    line("the opponent's whole deck known, instead of the same swaps", ALL_SEEN, M.GENERAL)
    lines += guess_quality(a, env, tests)
    final = Path(a.work) / "final.npz"
    if env.focus and final.exists():
        lines += side_values(env, read_model(env, final).general)
    text = "\n".join(lines)
    (Path(a.work) / "report.txt").write_text(text + "\n")
    return text


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["run", "worker", "fit", "report"])
    p.add_argument("--work", default=str(ROOT / "runs/side-model"))
    p.add_argument("--keep", default=str(ROOT / "runs/side-model-keep"))
    p.add_argument("--sources", default=SOURCES, help="folders and .ydk files with decklists, comma separated")
    p.add_argument("--focus", default="", help="one deck (name in decks/pool or .ydk) that is trained more and tested")
    p.add_argument("--focus-share", type=float, default=0.5, help="share of the training deals it plays")
    p.add_argument("--test-decks", choices=["focus", "all"], default="focus",
                   help="all: the test sides for random decks, half of them never trained on, not for --focus")
    p.add_argument("--all-seen", action="store_true",
                   help="also test the model with the opponent's whole deck known: the most that better guessing can give")
    p.add_argument("--held-percent", type=int, default=10, help="share of the deck types that is only used for the test")
    p.add_argument("--third", type=float, default=0.4, help="share of the training deals that stand before duel 3")
    p.add_argument("--staples", type=float, default=0.0, help="share of the training deals with a side deck drawn from staples")
    p.add_argument("--extend", default="", help="--keep folder of an earlier run to go on from; --hours are added to its duels")
    p.add_argument("--guesser-steps", type=int, default=6000, help="training steps of the deck guesser; 0 = without it")
    p.add_argument("--named", type=int, default=200, help="most used cards that get weights of their own")
    p.add_argument("--hours", type=float, default=3.0)
    p.add_argument("--test-hours", type=float, default=1.5)
    p.add_argument("--every", type=float, default=900, help="seconds between refits and saves")
    p.add_argument("--procs", type=int, default=5)
    p.add_argument("--device", default="cuda")
    p.add_argument("--envs", type=int, default=96)
    p.add_argument("--deals", type=int, default=16, help="deals in one training batch")
    p.add_argument("--limit", type=int, default=300, help="seconds before a stuck batch is given up")
    p.add_argument("--min-pairs", type=int, default=3000, help="sided duels needed for the first fit")
    p.add_argument("--lam-grid", default="10000,3000,1000,300")
    p.add_argument("--ckpt", default=str(ROOT / "data/cache/ppoB40/best.pt"), help="policy that plays every seat")
    p.add_argument("--emb", default=os.environ.get("YGO_EMB") or str(ROOT / "data/cards/emb/qwen3-0.6b-d512.npz"))
    p.add_argument("--phase", default="train")
    p.add_argument("--tag", default="0")
    p.add_argument("--decks", default="", help=argparse.SUPPRESS)  # side_deck.run passes them
    p.add_argument("--base-ckpt", default="", help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.command == "worker":
        worker(a)
    elif a.command == "fit":
        print(fit(a, final=True))
    elif a.command == "report":
        print(report(a))
    else:
        work, keep = Path(a.work), Path(a.keep)
        work.mkdir(parents=True, exist_ok=True)
        if a.extend and not (work / "lists.json").exists() and not (keep / "lists.json").exists():
            old = Path(a.extend)
            for f in (old / "lists.json", *old.glob("guesser.*"), *old.glob("train-*.jsonl")):
                shutil.copy(f, work / f.name)
            shutil.copy(old / "final.npz", work / "earlier.npz")
        for f in ("lists.json", "guesser.pt", "guesser.json"):  # an earlier run's split must stay
            if (keep / f).exists() and not (work / f).exists():
                (work / f).write_bytes((keep / f).read_bytes())
        prepare_lists(a)
        prepare_guesser(a)
        SD.run(a, __file__, fit, report, ["--focus-share", str(a.focus_share), "--third", str(a.third), "--named", str(a.named),
                                            "--staples", str(a.staples), "--test-decks", a.test_decks, *(["--all-seen"] if a.all_seen else [])])


if __name__ == "__main__":
    main()
