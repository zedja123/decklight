"""Fine-tune a deck specialist for best-of-3 matches: its play and its side deck plans, in turns.

    python scripts/train/match_specialist.py --deck D.ydk --opponents decks/meta-2026-11 --keep DIR
        [--start BOT_DIR] [--iters 100 200] [--side-hours 0.75 0.75] [--test-hours 0.5] [--match-share 0.5] [-- extra train_rl flags]

1. play1   finetune_deck.py on the unsided list, to --iters[0]
2. side1   side_deck.py learns the plans of the deck against every opponent, and of every opponent against the deck
3. play2   the same fine-tune goes on to --iters[1]; --match-share of its duels are duels of simulated matches
4. side2   the plans again, for the bot of play2 (the duels of side1 count too)
5. test    whole matches on new deals: the base bot without siding against the new bot with its plans

A match duel is duel 1 (both lists unsided) or a later one: both decks sided by their plans, and the loser of the
duel before chooses who starts. The policy gets no match score and no memory of earlier duels, only the sided lists.
It needs none for the score: at 0-0, 1-0 and 0-1 a win of the current duel is worth more than anything else.

Everything is copied to --keep. The same command goes on where it stopped. Result: <keep>/bot (policy, value, bundle,
final.json with the plans) and <keep>/report.txt. Custom cards: set YGO_EXTRA_CARDS and YGO_EMB.

--start goes on from an earlier bot (a folder with policy/ and value/, such as <keep>/bot) in a new --keep. The test
still compares with --base, the released bot. The plans are fitted again for all --opponents, from new duels and from
the earlier bot's side deck duels (<bot>/duels). So opponents can be added: list the old ones and the new ones.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Self

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/train"))
import side_deck as SD

from decklight.engine.duel import shuffle_main
from decklight.eval import siding as S

STAGES = ("play1", "side1", "play2", "side2", "test")
SEEDS = (4_000_000_000, 6_000_000_000)  # apart from side_deck's training and test deals


def fail(msg: str) -> None:
    print(f"ALERT match_specialist: {msg}", flush=True)
    raise SystemExit(1)


def match_duels(cards: dict, focus: str, plans: S.Plans, draws: dict, n: int, rng: random.Random,
                explore: float = 0.25) -> list[dict]:
    """n duels of simulated matches between `focus` and its opponents, as train_rl start lines (--dags-starts).

    Duels 1, 2 and 3 come up as often as in matches between equal players (2 : 2 : 1). A share `explore` of the sided
    lists comes from `draws` (plausible plans), so the policy also meets lists that a later fit may choose."""
    names, out = [x for x in cards if x != focus], []
    while len(out) < n:
        opp = rng.choice(names)
        decks = (focus, opp)
        # the opponent sides in most matches; the focus deck always does
        m = SD.Match(decks, plans, (S.SIDE_AND_START, S.SIDE_AND_START if rng.random() < 0.75 else S.NEVER),
                     [rng.randrange(*SEEDS) for _ in range(3)], rng.randrange(2))
        while S.score(m.results) is None and len(out) < n:
            _, swaps, start, seed = m.next()
            lists = []
            for p, name in enumerate(decks):
                sw, options = swaps[p], draws.get((name, decks[1 - p], start == p))
                if m.results and m.cell[p] != S.NEVER and options and rng.random() < explore:
                    sw = rng.choice(options)
                lists.append(replace(cards[name][0], main=tuple(S.apply_swaps(cards[name][0].main, sw))))
            first, second = lists[start], lists[1 - start]
            mains = [list(first.main), list(second.main)]
            for seat, main in enumerate(mains):
                shuffle_main(main, seed, seat)
            # `learner_team`: the seat whose wins train_rl reports for these starts
            out.append({"main0": mains[0], "extra0": list(first.extra), "main1": mains[1], "extra1": list(second.extra),
                        "seed": seed, "prefix": [], "kind": "s1", "learner_team": 0 if start == 0 else 1,
                        "duel": len(m.results) + 1, "opp": opp})
            m.results.append(rng.randrange(2))
    return out


def without_text(cards: dict, codes) -> dict[str, list[int]]:
    """Deck -> its cards, side deck included, that have no text: the policy sees them all as one unknown card."""
    have = {int(c) for c in codes}
    miss = {n: sorted({*d.main, *d.extra, *d.side} - have) for n, (d, _, _) in cards.items()}
    return {n: m for n, m in miss.items() if m}


class Keeper:
    """Copies the fine-tune's state to --keep while it runs."""

    def __init__(self, src: Path, dst: Path) -> None:
        self.src, self.dst, self.seen, self.stop = src, dst, {}, threading.Event()
        dst.mkdir(parents=True, exist_ok=True)
        self.thread = threading.Thread(target=self._run, daemon=True)

    def copy(self, settle: float) -> None:
        for name in ("last.pt", "metrics.jsonl"):
            f = self.src / name
            if not f.is_file():
                continue
            stamp = f.stat().st_mtime
            if self.seen.get(name) == stamp or (name == "last.pt" and time.time() - stamp < settle):
                continue  # unchanged, or train_rl may still be writing it
            shutil.copyfile(f, self.dst / f"{name}.part")
            os.replace(self.dst / f"{name}.part", self.dst / name)
            self.seen[name] = stamp

    def _run(self) -> None:
        while not self.stop.wait(20):
            try:
                self.copy(5)
            except OSError as e:  # the target may be a network drive: try again next time
                print(f"[match] copy to {self.dst} failed: {e}", flush=True)

    def __enter__(self) -> Self:
        self.thread.start()
        return self

    def __exit__(self, *_) -> None:
        self.stop.set()
        self.thread.join()
        self.copy(0)


def sh(cmd: list[str], log: Path) -> None:
    """Run cmd; its output goes to `log`, and the lines that matter also to the screen."""
    print(f"[match] {' '.join(cmd)}", flush=True)
    show = ('"iter"', "ALERT", "Error", "[resume]", " pp", "a minute", "matches", "final plans", "plans:")
    with open(log, "a") as f:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        try:
            for line in p.stdout:
                f.write(line)
                f.flush()
                if any(s in line for s in show):
                    print(line.rstrip()[:260], flush=True)
        finally:
            if p.poll() is None and sys.exc_info()[0] is not None:  # stopped by hand: leave no training behind
                p.terminate()
        if p.wait():
            fail(f"{Path(cmd[1]).name} ended with code {p.returncode}; see {log}")


def deck_lists(cards: dict) -> dict:
    return {n: [sorted(d.main), sorted(d.extra), sorted(d.side)] for n, (d, _, _) in cards.items()}


def earlier_duels(bot: Path, cards: dict, dest: Path) -> int:
    """Copy the side deck duels of an earlier bot to `dest`: those between lists that this run still has unchanged."""
    src = bot / "duels"
    if not (src / "lists.json").is_file():
        return 0
    old, now = json.loads((src / "lists.json").read_text()), deck_lists(cards)
    same = {n for n in old if now.get(n) == old[n]}
    kept = [r for r in SD.rows(str(src / "train-*.jsonl")) if r["deck"] in same and r["opp"] in same]
    dest.mkdir(parents=True, exist_ok=True)
    tmp = dest / "train-earlier.part"
    tmp.write_text("".join(json.dumps(r) + "\n" for r in kept))
    tmp.rename(dest / "train-earlier.jsonl")
    return len(kept)


def iteration(last: Path) -> int:
    import torch

    return int(torch.load(last, map_location="cpu", weights_only=False)["iter"]) if last.is_file() else 0


def play(a, extra: list[str], stage: str, target: int, starts: Path | None) -> None:
    """The fine-tune up to iteration `target`; the bot goes to <keep>/<stage>."""
    out, kept = a.work / "ft", a.keep / "rl"
    rl = out / "rl"
    rl.mkdir(parents=True, exist_ok=True)
    if not (rl / "last.pt").is_file() and (kept / "last.pt").is_file():
        for name in ("last.pt", "metrics.jsonl"):
            shutil.copyfile(kept / name, rl / name)
    done = iteration(rl / "last.pt")
    if done > target:
        fail(f"{rl} is at iteration {done}, past {target} of {stage}")
    # An ended training whose export was cut short has nothing left to train: one more iteration writes it again.
    target = max(target, done + 1)
    cmd = [sys.executable, str(ROOT / "scripts/train/finetune_deck.py"), "--deck", str(a.deck), "--init", str(a.init),
           "--value-init", str(a.value_init), "--out", str(out), "--iters", str(target), "--hours", "48",
           "--kl-coef", str(a.kl_coef), "--eval-every", str(a.save_every)]  # train_rl saves its state with an eval
    cmd += ["--device", a.device] if a.device else []
    cmd += ["--resume", str(rl)] if done else []
    # A new seed per session, or a resumed run would repeat the first session's deals.
    cmd += ["--", "--eval-seeds", "1", "--seed", str(done), *extra]
    if starts is not None:
        cmd += ["--dags-starts", str(starts), "--dags-p", str(a.match_share)]
    with Keeper(rl, kept):
        sh(cmd, a.keep / f"{stage}.log")
    tmp = a.keep / f"{stage}.part"
    shutil.rmtree(tmp, ignore_errors=True)
    for part in ("policy", "value", "bundle"):
        shutil.copytree(out / part, tmp / part)
    shutil.rmtree(a.keep / stage, ignore_errors=True)
    tmp.rename(a.keep / stage)


def side(a, stage: str, bot: Path, hours: float, test_hours: float, earlier: Path | None = None) -> None:
    cmd = [sys.executable, str(ROOT / "scripts/train/side_deck.py"), "run", "--focus", str(a.deck),
           "--decks", ",".join(map(str, a.opponents)), "--ckpt", str(bot), "--emb", str(a.emb), "--seat-mode", "unsided",
           "--work", str(a.work / stage), "--keep", str(a.keep / stage), "--hours", str(hours),
           "--test-hours", str(test_hours), "--procs", str(a.procs), "--envs", str(a.side_envs), "--deals", str(a.deals),
           "--every", str(a.every), "--min-pairs", str(a.min_pairs), "--device", a.device or "cuda"]
    cmd += ["--cache-dir", str(earlier)] if earlier else []
    cmd += ["--base-ckpt", str(a.base)] if test_hours else []
    sh(cmd, a.keep / f"{stage}.log")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--deck", type=Path, required=True)
    ap.add_argument("--opponents", type=Path, nargs="+", required=True, help=".ydk files or dirs; lists with a side deck")
    ap.add_argument("--keep", type=Path, required=True, help="everything needed to go on, and the results")
    ap.add_argument("--work", type=Path, default=ROOT / "runs/match-specialist", help="fast local disk")
    ap.add_argument("--iters", type=int, nargs=2, default=(100, 200), metavar=("PLAY1", "PLAY2"), help="play2 counts from 0")
    ap.add_argument("--side-hours", type=float, nargs=2, default=(0.75, 0.75))
    ap.add_argument("--test-hours", type=float, default=0.5)
    ap.add_argument("--match-share", type=float, default=0.5, help="share of play2's duels that are match duels")
    ap.add_argument("--match-duels", type=int, default=20000, help="different match duels prepared for play2")
    ap.add_argument("--start", type=Path, default=None, help="earlier bot to train further (default: --base)")
    ap.add_argument("--base", type=Path, default=ROOT / "data/cache/ppoB40/best.pt", help="released bot")
    ap.add_argument("--value-base", type=Path, default=ROOT / "data/cache/value_p2/best.pt")
    ap.add_argument("--emb", type=Path, default=os.environ.get("YGO_EMB") or ROOT / "data/cards/emb/qwen3-0.6b-d512.npz")
    ap.add_argument("--kl-coef", type=float, default=0.1)
    ap.add_argument("--save-every", type=int, default=20, help="iterations between saves")
    ap.add_argument("--device", default="")
    ap.add_argument("--procs", type=int, default=5, help="duel processes of the side deck stages")
    ap.add_argument("--side-envs", type=int, default=96)
    ap.add_argument("--deals", type=int, default=16)
    ap.add_argument("--every", type=float, default=480, help="seconds between fits and saves of the side deck stages")
    ap.add_argument("--min-pairs", type=int, default=500)
    argv = sys.argv[1:]
    cut = argv.index("--") if "--" in argv else len(argv)
    a, extra = ap.parse_args(argv[:cut]), argv[cut + 1:]

    if not 3 <= a.iters[0] < a.iters[1]:
        ap.error("--iters needs 3 <= PLAY1 < PLAY2 (the first 2 iterations train the value head only)")
    if not 0 < a.match_share < 1:
        ap.error("--match-share must be between 0 and 1")
    a.opponents = [f for p in a.opponents for f in (sorted(p.glob("*.ydk")) if p.is_dir() else [p])]
    a.init, a.value_init = (a.start / "policy/best.pt", a.start / "value/best.pt") if a.start else (a.base, a.value_base)
    if missing := [str(p) for p in (a.init, a.value_init, a.base) if not p.is_file()]:
        ap.error(f"no such file: {missing}")
    # train_rl reads YGO_EMB, and finetune_deck writes it into the bundle
    os.environ["YGO_EMB"] = str(a.emb.resolve())
    a.keep, a.work = a.keep.resolve(), a.work.resolve()
    a.keep.mkdir(parents=True, exist_ok=True)
    a.work.mkdir(parents=True, exist_ok=True)

    cards = SD.load([str(a.deck), *map(str, a.opponents)])
    focus = a.deck.stem
    if len(cards) < 2:
        fail("no opponents")
    if not cards[focus][1]:
        fail(f"{a.deck} has no side deck")
    if miss := without_text(cards, np.load(a.emb)["codes"]):
        fail(f"cards without a text in {a.emb}: {miss}. Build a merged file (scripts/data/embed_cards.py --only-missing, "
             f"with YGO_EXTRA_CARDS set) and set YGO_EMB to it")
    if none := [n for n, c in cards.items() if not c[1]]:
        print(f"[match] no side deck, so these never side: {none}", flush=True)

    state_file = a.keep / "stages.json"
    done = json.loads(state_file.read_text()) if state_file.is_file() else []

    def stage(name: str, run) -> None:
        if name in done:
            print(f"[match] {name}: done before", flush=True)
            return
        t = time.time()
        print(f"[match] {time.strftime('%H:%M:%S')} {name}", flush=True)
        run()
        done.append(name)
        SD.write(state_file, done)
        print(f"[match] {name} took {(time.time() - t) / 60:.0f} minutes", flush=True)

    def side1() -> None:
        if a.start and not (a.keep / "side1/train-earlier.jsonl").is_file():
            print(f"[match] {earlier_duels(a.start, cards, a.keep / 'side1')} earlier side deck duels reused", flush=True)
        side(a, "side1", a.keep / "play1/policy/best.pt", a.side_hours[0], 0)

    def play2() -> None:
        plans, _ = SD.read_plans(a.keep / "side1/final.json")
        latest = SD.read_plans(a.keep / "side1/plans.json")
        rng = random.Random(f"match-{iteration(a.keep / 'rl/last.pt')}")
        duels = match_duels(cards, focus, plans, latest[1] if latest else {}, a.match_duels, rng)
        starts = a.work / "match-duels.jsonl"
        starts.write_text("".join(json.dumps(d) + "\n" for d in duels))
        print(f"[match] {len(duels)} match duels; {sum(map(bool, plans.swaps.values()))} of {len(plans.swaps)} situations side", flush=True)
        play(a, extra, "play2", a.iters[1], starts)

    def test() -> None:
        # the plans of side2 are final; only the test phase runs, in a folder of its own
        for d in (a.work / "test", a.keep / "test"):
            d.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(a.keep / "side2/final.json", d / "final.json")
        side(a, "test", a.keep / "play2/policy/best.pt", 0, a.test_hours)

    stage("play1", lambda: play(a, extra, "play1", a.iters[0], None))
    stage("side1", side1)
    stage("play2", play2)
    stage("side2", lambda: side(a, "side2", a.keep / "play2/policy/best.pt", a.side_hours[1], 0, a.keep / "side1"))
    stage("test", test)

    shutil.rmtree(a.keep / "bot", ignore_errors=True)
    shutil.copytree(a.keep / "play2", a.keep / "bot")
    shutil.copyfile(a.keep / "side2/final.json", a.keep / "bot/final.json")
    (a.keep / "bot/duels").mkdir()
    for name in ("side1", "side2"):  # for a later run with --start
        for f in (a.keep / name).glob("train-*.jsonl"):
            shutil.copyfile(f, a.keep / "bot/duels" / f"{f.stem}-{name}.jsonl")
    SD.write(a.keep / "bot/duels/lists.json", deck_lists(cards))
    shutil.copyfile(a.keep / "test/report.txt", a.keep / "report.txt")
    print((a.keep / "report.txt").read_text() + f"bot: {a.keep / 'bot'}", flush=True)


if __name__ == "__main__":
    main()
