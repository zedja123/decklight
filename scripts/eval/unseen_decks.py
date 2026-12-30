"""Is a deck specialist also better against decks it never trained with?

    python scripts/eval/unseen_decks.py --deck D.ydk --ckpt NEW/best.pt --out DIR [--known decks/meta-2026-11] [--minutes 40]

Two bots play --deck on the same deals and in both seats against the released bot (--base). Nobody sides. Groups:
- known   the lists of --known, that the specialist trained with; the yardstick
- unseen  lists of --lists that share less than --near of their uncommon cards with every training list (decks/pool,
          decks/gauntlet and --known), one list per deck type
Rounds go over all opponents, so a run that is stopped early is still balanced. The same command goes on; `--report`
prints the result only. Intervals are over opponents: the question is how it does against another deck.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/train"))
import side_deck as SD

from decklight.decks import load_ydk

SEED0 = 10_000_000_000  # apart from the training and test deals of the side deck programs


def opponents(a):
    """-> [(group, name, path)], the same in every process."""
    from decklight.web.view import DB

    known_cards = DB.stats()
    files = lambda folder: sorted((ROOT / folder).glob("*.ydk"))
    known = files(a.known)
    trained = [*files("decks/pool"), *files("decks/gauntlet"), *known]
    other = files(a.lists)
    cards = {}
    for f in {*trained, *other}:
        d = load_ydk(f)
        cards[f] = {*d.main, *d.extra} if 40 <= len(d.main) <= 60 else set()
    df = Counter(c for s in cards.values() for c in s)
    common = {c for c, n in df.items() if n >= 0.08 * len(cards)}
    rare = {f: s - common for f, s in cards.items()}
    out, types = [("known", f.stem, f) for f in known], set()
    for f in other:
        label = re.sub(r"^[0-9a-f]{16}-", "", f.stem)
        if label in types or len(rare[f]) < 5 or any(c not in known_cards for c in cards[f]):
            continue
        if max(len(rare[f] & rare[t]) for t in trained) < a.near * len(rare[f]):
            types.add(label)
            out.append(("unseen", label, f))
    return out


def worker(a):
    deck, opps = load_ydk(a.deck), opponents(a)
    player = SD.Player(a.device, a.envs, ckpt=a.ckpt, emb=a.emb, base=a.base)
    out = Path(a.out) / f"duels-{a.k}.jsonl"
    done = {(r["opp"], r["round"]) for r in SD.rows(str(Path(a.out) / "duels-*.jsonl"))}
    jobs = [(r, i) for r in range(a.rounds) for i in range(len(opps)) if (r * len(opps) + i) % a.procs == a.k]
    jobs = [(r, i) for r, i in jobs if (opps[i][1], r) not in done]
    end = time.time() + 60 * a.minutes
    while jobs and time.time() < end:
        part, jobs = jobs[: a.batch], jobs[a.batch:]
        games, trained = [], []
        for r, i in part:
            opp, seed = load_ydk(opps[i][2]), SEED0 + 1000 * r + i
            for new in (False, True):
                for seat in (0, 1):
                    games.append((deck, opp, seed) if seat == 0 else (opp, deck, seed))
                    trained.append((seat,) if new else ())
        res = player.play(games, trained)
        with open(out, "a") as f:
            for n, (r, i) in enumerate(part):
                # [base bot first, base second, new first, new second]
                win = [0.5 if w is None else float(w == k % 2) for k, (w, _, _) in enumerate(res[4 * n: 4 * n + 4])]
                f.write(json.dumps({"group": opps[i][0], "opp": opps[i][1], "round": r, "win": win}) + "\n")


def report(a):
    by = defaultdict(dict)
    for r in SD.rows(str(Path(a.out) / "duels-*.jsonl")):
        by[r["group"], r["opp"]][r["round"]] = r["win"]
    rng, lines = np.random.default_rng(1), []
    for group in ("known", "unseen"):
        m = {o: np.mean(list(w.values()), 0) for (g, o), w in by.items() if g == group}
        if len(m) < 2:
            continue
        v = np.array(list(m.values()))
        old, new = v[:, :2].mean(1), v[:, 2:].mean(1)
        pick = rng.integers(0, len(v), (4000, len(v)))
        lo, hi = np.quantile((new - old)[pick].mean(1), [0.025, 0.975])
        n = sum(4 * len(w) for (g, _), w in by.items() if g == group)
        lines += [(f"{group}: {len(m)} decks, {n} duels: {100 * old.mean():.1f}% -> {100 * new.mean():.1f}%, "
                  f"{100 * (new - old).mean():+.1f} pp [{100 * lo:+.1f}, {100 * hi:+.1f}]; better against {(new > old).sum()} of {len(m)}"),
                  (f"  going first {100 * v[:, 0].mean():.1f}% -> {100 * v[:, 2].mean():.1f}%, "
                  f"second {100 * v[:, 1].mean():.1f}% -> {100 * v[:, 3].mean():.1f}%")]
        lines += [f"    {o:50} {100 * x[:2].mean():5.1f}% -> {100 * x[2:].mean():5.1f}%  ({4 * len(by[group, o])} duels)"
                  for o, x in sorted(m.items(), key=lambda t: -t[1][2:].mean())]
    text = "\n".join(lines) or "no duels yet"
    (Path(a.out) / "report.txt").write_text(text + "\n")
    return text


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--deck", required=True)
    p.add_argument("--ckpt", required=True, help="the trained policy")
    p.add_argument("--base", default=str(ROOT / "data/cache/ppoB40/best.pt"))
    p.add_argument("--out", required=True)
    p.add_argument("--known", default="decks/meta-2026-11")
    p.add_argument("--lists", default="data/cache/wsp_prior/public")
    p.add_argument("--near", type=float, default=0.3)
    p.add_argument("--rounds", type=int, default=100, help="deals per opponent, each played 4 times")
    p.add_argument("--minutes", type=float, default=40)
    p.add_argument("--procs", type=int, default=2)
    p.add_argument("--envs", type=int, default=96)
    p.add_argument("--batch", type=int, default=24, help="deals in one batch")
    p.add_argument("--device", default="cuda")
    p.add_argument("--emb", default=os.environ.get("YGO_EMB") or str(ROOT / "data/cards/emb/qwen3-0.6b-d512.npz"))
    p.add_argument("--report", action="store_true")
    p.add_argument("--k", type=int, default=-1, help=argparse.SUPPRESS)
    a = p.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    if a.k >= 0:
        worker(a)
        return
    if not a.report:
        groups = Counter(g for g, _, _ in opponents(a))
        print(f"opponents: {dict(groups)}", flush=True)
        env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
        procs = [subprocess.Popen([sys.executable, __file__, *sys.argv[1:], "--k", str(k)], env=env) for k in range(a.procs)]
        bad = [p.wait() for p in procs]
        if any(bad):
            print(f"ALERT unseen_decks: a process failed: {bad}", flush=True)
    print(report(a))


if __name__ == "__main__":
    main()
