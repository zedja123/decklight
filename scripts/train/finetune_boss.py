"""Fine-tune the bot of a Boss Battle Duel boss, one player against the boss (config/boss_battle).

    uv run python scripts/train/finetune_boss.py --players decks/meta-2026-11 --out runs/boss-code-talker
        --cards DIR --boss-deck DIR/boss.ydk [--hours 2] [--iters 0] [--device cuda]
        [--keep DIR] [extra train_rl args after --]

Runs scripts/train/train_rl.py with the boss's deck on seat 1 of every game (a player always goes first), a player deck on
seat 0, the learner on the boss's seat only and the frozen start policy as the player. The special rules come from a
Skill Card in the boss's Main Deck; `--cards` names the dirs with its database and script.
Writes <out>/bundle/: bot.toml, deck.ydk and policy/ (fp16 weights + the metrics.jsonl the loaders read the architecture
from). The bot is `raw`, the policy without search: search replays the duel in an engine that does not know the rules.

`--keep DIR` is for machines that can disappear (Google Colab): the full training state goes to DIR every --keep-every
iterations, and the same command continues from it on a new machine. Then set the length with --iters, the total over all
sessions; --hours limits one session.

Exits non-zero when training failed, the policy did not change, or the bundle does not load.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from decklight.engine.resources import EXTRA_CARDS_ENV
from decklight.model.ckpt import load_state

BOSS_DIR = ROOT / "config/boss_battle"
HEADS = ("value_head.", "q_head.")


def fail(msg: str) -> None:
    print(f"ALERT finetune_boss: {msg}", flush=True)
    raise SystemExit(1)


def train_cmd(a: argparse.Namespace, device: str) -> list[str]:
    cmd = [sys.executable, str(ROOT / "scripts/train/train_rl.py"), "--init", str(a.init),
           "--value-init", str(a.value_init), "--seat-decks", str(a.players), str(a.boss_deck), "--learner-seat", "1",
           "--p-bc", "1", "--log-games", "1", "--lr", str(a.lr), "--eval-every", str(a.keep_every if a.keep else 10**9), "--no-ygoagent",
           "--device", device, "--hours", str(a.hours), "--iters", str(a.iters), "--out", str(a.out / "rl")]  # fmt: skip
    if a.keep:
        cmd += ["--eval-seeds", "1"]  # train_rl saves its state with an eval; this one is on other decks, so keep it short
        if (a.out / "rl/last.pt").is_file():
            # A new seed per session: the resumed run would otherwise repeat the first session's deals.
            it = torch.load(a.out / "rl/last.pt", map_location="cpu", weights_only=False)["iter"]
            cmd += ["--resume", str(a.out / "rl"), "--seed", str(it)]
    return cmd + a.extra


def keep_state(rl: Path, keep: Path, done: int) -> int:
    """Copy last.pt to `keep` when it holds a newer iteration than `done`; returns the iteration kept."""
    src = rl / "last.pt"
    if not src.is_file() or time.time() - src.stat().st_mtime < 3:  # train_rl may still be writing it
        return done
    try:
        it = int(torch.load(src, map_location="cpu", weights_only=False)["iter"])
    except (RuntimeError, EOFError, OSError, pickle.UnpicklingError):
        return done
    if it <= done:
        return done
    keep.mkdir(parents=True, exist_ok=True)
    for name in ("metrics.jsonl", "last.pt"):
        shutil.copyfile(rl / name, keep / f"{name}.tmp")
        os.replace(keep / f"{name}.tmp", keep / name)
    print(f"[boss] iteration {it} kept in {keep}", flush=True)
    return it


def run(cmd: list[str], env: dict, rl: Path, keep: Path | None, done: int) -> int:
    """Run train_rl; meanwhile keep each saved state."""
    src = rl / "last.pt"
    seen = src.stat().st_mtime if src.is_file() else None
    p = subprocess.Popen(cmd, env=env)
    try:
        while True:
            try:
                code = p.wait(10)
            except subprocess.TimeoutExpired:
                code = None
            if keep is not None:
                stamp = src.stat().st_mtime if src.is_file() else None
                if code is not None and stamp is not None:
                    time.sleep(max(0.0, stamp + 3.1 - time.time()))
                if stamp is not None and stamp != seen and time.time() - stamp >= 3:
                    before, done = done, keep_state(rl, keep, done)
                    seen = stamp if done > before else seen  # a file that was still being written: try again
            if code is not None:
                return code
    finally:
        if p.poll() is None:  # interrupted (a notebook's stop button): do not leave the training behind
            p.terminate()
            p.wait()


def write_bundle(state: dict, init: Path, deck: Path, out: Path, name: str, refills: bool,
                 cards: list[Path] = ()) -> Path:
    """The policy of a train_rl state (its value heads dropped) as a bot bundle that plays from its own files."""
    policy = {k: v.half() if v.is_floating_point() else v for k, v in state.items() if not k.startswith(HEADS)}
    base = {k: v for k, v in load_state(init).items() if not k.startswith(HEADS)}
    if set(policy) != set(base):
        fail(f"the trained weights and {init} have different tensors: {sorted(set(policy) ^ set(base))[:3]}")
    if all(torch.equal(v, base[k].to(v.dtype)) for k, v in policy.items()):
        fail(f"the policy equals {init} (nothing trained; the first --value-warmup iterations train no policy)")
    pt = out / "policy/best.pt"
    pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(policy, pt)
    shutil.copyfile(init.parent / "metrics.jsonl", pt.parent / "metrics.jsonl")
    shutil.copyfile(deck, out / "deck.ydk")
    lines = [f"name = {json.dumps(name)}", 'description = "Boss of a Boss Battle Duel (one player against the boss)"',
             'agent = "raw"', 'deck = "deck.ydk"', 'ckpt = "policy/best.pt"',
             f"deck_refills = {json.dumps(refills)}"]
    if cards:
        lines.append(f"cards = {json.dumps([str(Path(d).resolve()) for d in cards])}")
    (out / "bot.toml").write_text("\n".join(lines) + "\n")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--players", type=Path, required=True, help="dir of the player's decks, or one .ydk")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--boss-deck", type=Path, default=BOSS_DIR / "code-talker.ydk")
    ap.add_argument("--cards", type=Path, nargs="+", default=[],
                    help="dirs with the boss's custom cards (*.cdb and script/c<code>.lua)")
    ap.add_argument("--no-deck-refills", dest="refills", action="store_false",
                    help="the rules do not add cards to the boss's Deck")
    ap.add_argument("--hours", type=float, default=2.0)
    ap.add_argument("--iters", type=int, default=0, help="stop after this many iterations (0 = by --hours)")
    ap.add_argument("--lr", type=float, default=4e-5)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--init", type=Path, default=ROOT / "data/cache/ppoB40/best.pt")
    ap.add_argument("--value-init", type=Path, default=ROOT / "data/cache/value_p2/best.pt")
    ap.add_argument("--keep", type=Path, default=None, help="dir that outlives this machine: save the state there and "
                    "continue from it")
    ap.add_argument("--keep-every", type=int, default=20, help="iterations between two saves (with --keep)")
    ap.add_argument("extra", nargs="*", help="more train_rl arguments, after --")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    done = 0
    if a.keep and (a.keep / "last.pt").is_file():
        (a.out / "rl").mkdir(exist_ok=True)
        for name in ("metrics.jsonl", "last.pt"):
            shutil.copyfile(a.keep / name, a.out / "rl" / name)
        done = int(torch.load(a.keep / "last.pt", map_location="cpu", weights_only=False)["iter"])
        print(f"[boss] continue from iteration {done} in {a.keep}", flush=True)
    if a.iters and done >= a.iters:
        print(f"[boss] already at iteration {done} of {a.iters}: only writing the bundle", flush=True)
        cmd = None
    else:
        cmd = train_cmd(a, a.device)
    env = {**os.environ, EXTRA_CARDS_ENV: os.pathsep.join(str(d.resolve()) for d in a.cards)}
    if cmd is not None:
        print(f"[boss] {' '.join(cmd)}", flush=True)
        code = run(cmd, env, a.out / "rl", a.keep, done)
        if code != 0:
            fail(f"train_rl exited {code}")
    bundle = write_bundle(load_state(a.out / "rl/last.pt"), a.init, a.boss_deck, a.out / "bundle", a.out.name, a.refills,
                          a.cards)

    from decklight.play.bundle import Bundle

    Bundle.load(bundle).make_agent()
    print(f"[boss] bot bundle: {bundle}", flush=True)


if __name__ == "__main__":
    main()
