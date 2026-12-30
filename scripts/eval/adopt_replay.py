"""Run recorded belief adoptions again, without a room.

    DL_ADOPT_DUMP=DIR product_join ...                        # each request and its answer as one JSON file
    python scripts/eval/adopt_replay.py DIR [DIR ...]         # against the core built now

Shows which searches of a room failed when their world was rebuilt, and whether a change of the core repairs them.
The core needs the same cards as in the room (YGO_CORE=rust, custom ports built in, YGO_RS_CDB_DIR).
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dump", nargs="+", help="folders or files written with DL_ADOPT_DUMP")
    args = ap.parse_args()
    from decklight.search.belief_world import BeliefAdopt

    files = [f for d in map(Path, args.dump) for f in (sorted(d.glob("*.json")) if d.is_dir() else [d])]
    adopt, before, now = BeliefAdopt()._m.belief_adopt, 0, Counter()
    for f in files:
        rec = json.loads(f.read_text())
        before += bool((rec.get("response") or {}).get("ok"))
        out = json.loads(adopt(json.dumps(rec["request"])))
        reason = "ok" if out.get("ok") else str(out.get("error"))
        now[reason.split("[")[0].strip()[:90]] += 1
        if reason != "ok":
            print(f"{f.name}: {reason[:300]}", flush=True)
    print(f"{len(files)} requests: {before} succeeded when recorded, {now['ok']} now")
    for reason, n in now.most_common():
        print(f"  {n:5d}  {reason}")
    return 0 if now["ok"] == len(files) else 1


if __name__ == "__main__":
    raise SystemExit(main())
