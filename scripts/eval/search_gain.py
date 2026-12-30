"""How much does the search add to a bot? The same bot plays the same deals with and without it.

    . scripts/app/product.sh   # the product's search settings
    YGO_CORE=rust python scripts/eval/search_gain.py --deck D.ydk --ckpt BOT/best.pt --value VALUE/best.pt \\
        --opponents DIR --out runs/search-gain [--rounds 16] [--procs 2] [--minutes 60] -- $PRODUCT_SEARCH

Both arms are search_match.py; the opponent is the released bot (--base) without search. A round is every opponent
once in both seats, for both arms. The same command goes on after a stop; `--report` prints the result only. The
interval is over games, paired by deal and seat. Custom cards need their Rust ports in the core and YGO_ROOT set.
"""

import argparse
import json
import math
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def games(folder: Path) -> dict:
    out = {}
    for f in folder.glob("games-*.jsonl"):
        for x in f.read_text().splitlines():
            g = json.loads(x)
            s = g["s_seat"]
            out[g["decks"][1 - s], s] = (0.5 if g["winner"] not in (0, 1) else float(g["winner"] == s), g)
    return out


def report(out: Path) -> None:
    d, raw, by, searched, worlds, tries, sec = [], [], defaultdict(list), 0, 0, 0, 0.0
    for r in sorted(out.glob("r*/done")):
        a, b = games(r.parent / "search"), games(r.parent / "raw")
        for key in a.keys() & b.keys():
            d.append(a[key][0] - b[key][0])
            raw.append(b[key][0])
            by[key[0]].append((b[key][0], a[key][0]))
            g = a[key][1]
            searched, worlds, tries = searched + g["n_searched"], worlds + g["det_accepted"], tries + g["det_proposals"]
            sec += g["search_s"]
    n = len(d)
    if n < 2:
        return print("no finished round yet")
    m, base = sum(d) / n, sum(raw) / n
    e = 1.96 * math.sqrt(sum((x - m) ** 2 for x in d) / (n - 1) / n)
    print(f"{n} pairs of duels: raw {100 * base:.1f}%, with search {100 * (base + m):.1f}%, "
          f"gain {100 * m:+.1f} points [{100 * (m - e):+.1f}, {100 * (m + e):+.1f}]")
    print(f"{searched / n:.1f} searched decisions a duel, {sec / max(searched, 1):.1f} s each, worlds built {worlds}/{tries}")
    for k, v in sorted(by.items()):
        print(f"  {k:32s} {100 * sum(x for x, _ in v) / len(v):5.0f}% -> {100 * sum(y for _, y in v) / len(v):4.0f}%  ({len(v)})")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for x in ("deck", "ckpt", "value", "opponents"):
        ap.add_argument(f"--{x}", type=Path)
    ap.add_argument("--base", type=Path, default=ROOT / "data/cache/ppoB40/best.pt")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rounds", type=int, default=16)
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--minutes", type=float, default=60, help="start no new round after this")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("search", nargs="*", help="after --: the search settings for search_match.py")
    a = ap.parse_args()
    if a.report:
        report(a.out)
        return 0
    if not a.search:
        ap.error("give the search settings after --, for example $PRODUCT_SEARCH")
    decks = a.out / "decks"
    decks.mkdir(parents=True, exist_ok=True)
    opps = [p.stem for p in sorted(a.opponents.glob("*.ydk"))]
    for p in [a.deck, *a.opponents.glob("*.ydk")]:
        shutil.copy(p, decks)
    t0 = time.monotonic()
    for r in range(a.rounds):
        here = a.out / f"r{r:03d}"
        if (here / "done").exists():
            continue
        if time.monotonic() - t0 > 60 * a.minutes:
            break
        for arm in ("search", "raw"):
            shutil.rmtree(here / arm, ignore_errors=True)  # a round that was cut off starts again
            (here / arm).mkdir(parents=True)
            search = list(a.search)
            if arm == "raw" and "--s1-table" in search:  # it only picks the decisions to search
                i = search.index("--s1-table")
                del search[i:i + 2]
            cmd = [sys.executable, str(ROOT / "scripts/eval/search_match.py"), "--ckpt", str(a.ckpt), "--value",
                   str(a.value), *search, "--device", a.device, "--opp", "ckpt", "--opp-ckpt", str(a.base),
                   "--deck-dir", str(decks), "--pairs", ",".join(f"{a.deck.stem}:{o}" for o in opps), "--seeds", "1",
                   "--deal-seed0", str(900_000 + r), "--raw", str(int(arm == "raw")), "--nproc", str(a.procs),
                   "--out", str(here / arm)]
            with (here / f"{arm}.log").open("w") as log:
                ps = [subprocess.Popen([*cmd, "--proc", str(i)], stdout=log, stderr=log) for i in range(a.procs)]
                codes = [p.wait() for p in ps]
                if any(codes):
                    print(f"{arm} failed, see {here / arm}.log")
                    return 1
        (here / "done").touch()
        print(f"round {r + 1}, {(time.monotonic() - t0) / 60:.1f} min", flush=True)
        report(a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
