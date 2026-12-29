"""Best-of-3 matches in rooms of a local Multirole: the bot with search (product_join) against the released bot.

    scripts/dev/multirole_local.sh ~/mr [CUSTOM_CARDS]          # the server, once
    python scripts/eval/room_match.py --deck D.ydk --onnx DIR --opponents DIR --out runs/rooms.jsonl \\
        [--arms search+side,raw+side] [--side-plans final.json] [--matches 20] [--jobs 2] [--budget 60]

--opponents is a folder of deck lists; the opponent plays the released policy without search and never sides. Arms:
`search` or `raw` (the same client with the search switched off), with `+side` if it uses --side-plans. Arms take turns
on the same opponents. The server shuffles, so the arms do not share deals: the paired measure of the search is
search_match.py. Results are added to --out, and the same command goes on; `--report` prints them only.
Build product_join first (cargo build --release -p decklight-tools --bin product_join --features dyn-rust-core).
"""

import argparse
import json
import math
import os
import random
import subprocess
import sys
import threading
import time
import uuid
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts/eval/audit"), str(ROOT / "src")]


def play(a, agent, cards, opp: Path, arm: str, k: int) -> dict:
    from multirole_check import TCG_FLAGS, ClientSession, P, StreamView, find_room, last_record

    from decklight.decks import load_ydk

    d, note = load_ydk(opp), "rm-" + uuid.uuid4().hex[:8]
    rec = a.out.with_suffix("") / f"{k:04d}-{arm}-{opp.stem}"
    host = ClientSession(
        "127.0.0.1", a.port, "host", d, agent(seed=random.randrange(1 << 30)),
        view_factory=lambda seat, codes: StreamView({"main": list(d.main), "extra": list(d.extra)}, cards, seat=seat),
        timeout_s=600, clock_cap_s=900, record_dir=rec / "host", room_notes=note,
        create=P.HostInfo(rule=a.rule, start_lp=8000, best_of=3, time_limit=600,
                          duel_flag_low=TCG_FLAGS & 0xFFFFFFFF, duel_flag_high=TCG_FLAGS >> 32))
    host.live.message = host.live.pick = lambda *_, **__: None  # two duels at once would mix their move logs
    t0, end = time.monotonic(), {}
    t = threading.Thread(target=lambda: end.__setitem__("exit", host.run()), daemon=True)
    t.start()
    room = find_room("127.0.0.1", a.lobby_port, note, 60)
    cmd = [str(a.bin), "--host", "127.0.0.1", "--port", str(a.port), "--roomid", str(room), "--deck", str(a.deck),
           "--onnx", str(a.onnx), "--opp-deck-prior", str(a.prior), "--record-dir", str(rec / "join"),
           "--stale-cards-ok", "--clock-cap", "900", "--timeout", "120", "--search-budget", str(a.budget),
           "--think", "0,0", "--seed", str(k)]
    for x in os.environ.get("YGO_EXTRA_CARDS", "").split(":"):
        cmd += ["--extra-dir", x] if x else []
    cmd += ["--conf-skip", "0"] if arm.startswith("raw") else []
    cmd += ["--side-plans", str(a.side_plans)] if arm.endswith("+side") else []
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=a.max_s, check=False)
    rec.mkdir(parents=True, exist_ok=True)
    (rec / "join.log").write_text(p.stdout + p.stderr)
    t.join(5 if p.returncode == 2 else 120)  # 2: the bot refused to start, join.log says why
    j, h = last_record(rec / "join"), last_record(rec / "host")
    games = [(g["seat"], g["winner"]) for g in j.get("games", [])]
    won, lost = sum(s == w for s, w in games), sum(1 - s == w for s, w in games)
    return {"k": k, "arm": arm, "opp": opp.stem, "games": games, "won": won, "lost": lost,
            "exit": [p.returncode, end.get("exit")], "retries": [j.get("retries"), h.get("retries")],
            "siding": [s.get("opponent") for s in j.get("siding", [])], "seconds": round(time.monotonic() - t0, 1),
            "stats": [x for x in (p.stdout + p.stderr).splitlines() if "searched=" in x][-3:],
            "alerts": (j.get("alerts") or [])[:3]}


def report(rows: list[dict]) -> None:
    by = defaultdict(list)
    for r in rows:
        by[r["arm"]].append(r)
    for arm, v in sorted(by.items()):
        ok = [r for r in v if r["won"] != r["lost"]]
        n, w = len(ok), sum(r["won"] > r["lost"] for r in ok)
        p, z = w / max(n, 1), 1.96
        mid, half = (p + z * z / 2 / max(n, 1)), z * math.sqrt(p * (1 - p) / max(n, 1) + z * z / 4 / max(n, 1) ** 2)
        den = 1 + z * z / max(n, 1)
        sid = [(s, r["opp"]) for r in v for s in r["siding"]]
        print(f"{arm:12s} {w}/{n} matches won, {100 * p:.1f}% [{100 * (mid - half) / den:.1f}, {100 * (mid + half) / den:.1f}]"
              f"; {len(v) - n} undecided; faulty {sum(any(r['retries']) or any(r['exit']) for r in v)}"
              f"; opponent recognised {sum(s == o for s, o in sid)}/{len(sid)}, wrong {sum(bool(s) and s != o for s, o in sid)}"
              f"; {sum(r['seconds'] for r in v) / len(v):.0f} s a match")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--deck", type=Path)
    ap.add_argument("--onnx", type=Path)
    ap.add_argument("--opponents", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--side-plans", type=Path)
    ap.add_argument("--arms", default="search")
    ap.add_argument("--matches", type=int, default=20, help="all arms together")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--budget", type=float, default=60, help="seconds of search a turn")
    ap.add_argument("--prior", type=Path, default=ROOT / "data/cache/wsp_prior/public")
    ap.add_argument("--bin", type=Path, default=ROOT / "rust/target/release/product_join")
    ap.add_argument("--rule", type=int, default=5)
    ap.add_argument("--port", type=int, default=7911)
    ap.add_argument("--lobby-port", type=int, default=7922)
    ap.add_argument("--max-s", type=float, default=3600)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    rows = [json.loads(x) for x in a.out.read_text().splitlines()] if a.out.exists() else []
    if a.report:
        report(rows)
        return 0
    arms = a.arms.split(",")
    if any(x.endswith("+side") for x in arms) and a.side_plans is None:
        ap.error("an arm with +side needs --side-plans")
    from decklight.play.bundle import discover_bundles

    bot = discover_bundles([ROOT / "config/bots"])["raw-blueeyes"]  # the released policy; the deck is each opponent's
    cards = bot.engine().cards
    opps = sorted(a.opponents.glob("*.ydk"))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    done, lock = {r["k"] for r in rows}, threading.Lock()

    def one(k: int) -> None:
        opp, arm = opps[(k // len(arms)) % len(opps)], arms[k % len(arms)]
        try:
            r = play(a, bot.make_agent, cards, opp, arm, k)
        except (OSError, RuntimeError, ValueError, KeyError, subprocess.TimeoutExpired) as e:  # a refused deck or a lost room: say so and go on
            print(f"match {k} {arm} against {opp.stem} failed: {e!r}"[:300], flush=True)
            return
        with lock:
            rows.append(r)
            with a.out.open("a") as f:
                f.write(json.dumps(r) + "\n")
            print(f"{k} {arm} {r['opp']} {r['won']}-{r['lost']} {r['seconds']} s", r["siding"], r["exit"], flush=True)

    with ThreadPoolExecutor(a.jobs) as ex:
        list(ex.map(one, [k for k in range(a.matches) if k not in done]))
    report(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
