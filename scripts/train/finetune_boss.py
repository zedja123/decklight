"""Fine-tune the bot of a Boss Battle Duel boss, one player against the boss (config/boss_battle).

    uv run python scripts/train/finetune_boss.py --players decks/meta-2026-11 --out runs/boss-code-talker
        --cards DIR --boss-deck DIR/boss.ydk [--hours 2] [--iters 0] [--device cuda] [extra train_rl args after --]

Runs scripts/train/train_rl.py with the boss's deck on seat 1 of every game (a player always goes first), a player deck on
seat 0, the learner on the boss's seat only and the frozen start policy as the player. The special rules come from a
Skill Card in the boss's Main Deck; `--cards` names the dirs with its database and script.
Writes <out>/bundle/: bot.toml, deck.ydk and policy/ (fp16 weights + the metrics.jsonl the loaders read the architecture
from). The bot is `raw`, the policy without search: search replays the duel in an engine that does not know the rules.

Exits non-zero when training failed, the policy did not change, or the bundle does not load.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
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
           "--p-bc", "1", "--log-games", "1", "--lr", str(a.lr), "--eval-every", str(10**9), "--no-ygoagent",
           "--device", device, "--hours", str(a.hours), "--iters", str(a.iters), "--out", str(a.out / "rl")]  # fmt: skip
    return cmd + a.extra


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
    ap.add_argument("extra", nargs="*", help="more train_rl arguments, after --")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    cmd = train_cmd(a, a.device)
    print(f"[boss] {' '.join(cmd)}", flush=True)
    env = {**os.environ, EXTRA_CARDS_ENV: os.pathsep.join(str(d.resolve()) for d in a.cards)}
    r = subprocess.run(cmd, check=False, env=env)
    if r.returncode != 0:
        fail(f"train_rl exited {r.returncode}")
    bundle = write_bundle(load_state(a.out / "rl/last.pt"), a.init, a.boss_deck, a.out / "bundle", a.out.name, a.refills,
                          a.cards)

    from decklight.play.bundle import Bundle

    Bundle.load(bundle).make_agent()
    print(f"[boss] bot bundle: {bundle}", flush=True)


if __name__ == "__main__":
    main()
