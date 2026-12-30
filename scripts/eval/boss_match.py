"""Win rate of the boss of a Boss Battle Duel, one player against the boss (config/boss_battle).

uv run python scripts/eval/boss_match.py --players decks/meta-2026-11 --cards DIR --boss-deck DIR/boss.ydk
    [--boss-ckpt runs/x/policy/best.pt] [--games 20]

The boss sits on seat 1 (a player always goes first). Its special rules come from a Skill Card in its Main Deck, whose
database and script are in `--cards`; without them the boss's deck plays with the normal rules. Every player deck plays
the same `--games` deals, so two boss checkpoints compare on equal deals (same `--seed0`). The player is `--player-ckpt`,
by default the product policy.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from decklight.decks import load_ydk
from decklight.engine.cpp_env import VecEnv
from decklight.engine.duel import Engine
from decklight.engine.obs import MAX_CARDS
from decklight.engine.resources import default_cdbs, index_scripts, load_cards
from decklight.eval.match import wilson

BOSS_SEAT = 1
BOSS_DIR = ROOT / "config/boss_battle"


def play(engine: Engine, boss, players: list, seeds: range, boss_policy, player_policy, envs: int, threads: int,
         max_decisions: int = 3000) -> list[dict]:
    """One record per game. `full_rows`: boss decisions whose observation filled every card row (cards may be cut)."""
    schedule = [(d, len(players), s) for d in range(len(players)) for s in seeds]
    vec = VecEnv(engine, [*players, boss], min(envs, len(schedule)), threads, seed=0)
    vec.set_schedule(schedule)
    vec.set_max_decisions(max_decisions)
    rows = np.zeros((len(schedule), 3), np.int64)  # per game: boss decisions, of them with full rows, most rows
    out = []
    buf = vec.reset()
    while vec.remaining > 0:
        actions = np.zeros(vec.num_envs, np.int32)
        for seat, policy in ((BOSS_SEAT, boss_policy), (1 - BOSS_SEAT, player_policy)):
            ids = np.flatnonzero(buf["player"] == seat)
            if not len(ids):
                continue
            if seat == BOSS_SEAT:
                n = buf["card_mask"][ids].sum(1)
                g = buf["game"][ids]
                rows[g, 0] += 1
                rows[g, 1] += n == MAX_CARDS
                rows[g, 2] = np.maximum(rows[g, 2], n)
            actions[ids] = policy(buf, ids)
        vec.step(actions)
        for ep in vec.pop_finished():
            n, full, most = rows[ep.index].tolist()
            out.append({"game": int(ep.index), "player_deck": int(schedule[ep.index][0]),
                        "seed": int(schedule[ep.index][2]), "winner": int(ep.winner), "turns": int(ep.turns),
                        "decisions": len(ep.choices), "boss_decisions": n, "full_rows": full, "most_rows": most})
    return sorted(out, key=lambda r: r["game"])


def boss_score(g: dict) -> float:
    return 0.5 if g["winner"] not in (0, 1) else float(g["winner"] == BOSS_SEAT)


def report(games: list[dict], names: list[str]) -> str:
    def line(label: str, gs: list[dict]) -> str:
        w = sum(boss_score(g) for g in gs)
        lo, hi = wilson(w, len(gs))
        return f"{label:<34} {100 * w / len(gs):5.1f}%  [{100 * lo:.1f}, {100 * hi:.1f}]  n={len(gs)}"

    out = [line("boss wins", games)]
    out += [line(f"  vs {n}", [g for g in games if g["player_deck"] == i]) for i, n in enumerate(names)]
    turns = np.array([g["turns"] for g in games])
    n, full = sum(g["boss_decisions"] for g in games), sum(g["full_rows"] for g in games)
    out.append(f"turns: mean {turns.mean():.1f}, 95th percentile {np.percentile(turns, 95):.0f}, most {turns.max()}; "
               f"draws or cut games: {sum(g['winner'] not in (0, 1) for g in games)}")
    out.append(f"card rows: most {max(g['most_rows'] for g in games)} of {MAX_CARDS}; all rows full in {full} of {n} "
               f"boss decisions, {sum(g['full_rows'] > 0 for g in games)} of {len(games)} games")
    return "\n".join(out)


def main() -> None:
    from decklight.eval.bc_policy import BCPolicy
    from decklight.search.product import PRODUCT_EMB, resolve_product_paths

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--boss-deck", type=Path, default=BOSS_DIR / "code-talker.ydk")
    ap.add_argument("--players", type=Path, nargs="+", required=True, help=".ydk files or dirs of the player's decks")
    ap.add_argument("--cards", type=Path, nargs="+", default=[],
                    help="dirs with the custom cards of the decks (*.cdb and script/c<code>.lua)")
    ap.add_argument("--boss-ckpt", type=Path, default=None, help="default: the product policy")
    ap.add_argument("--player-ckpt", type=Path, default=None, help="default: the product policy")
    ap.add_argument("--games", type=int, default=20, help="deals per player deck")
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--envs", type=int, default=64)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", type=Path, default=None, help="write one JSON line per game")
    a = ap.parse_args()

    files = [f for p in a.players for f in (sorted(p.glob("*.ydk")) if p.is_dir() else [p])]
    if not files:
        sys.exit(f"no .ydk files in {[str(p) for p in a.players]}")
    boss_deck = load_ydk(a.boss_deck)
    engine = Engine(cards=load_cards(default_cdbs(extra_dirs=a.cards)), scripts=index_scripts(extra_dirs=a.cards))
    if unknown := sorted({c for c in (*boss_deck.main, *boss_deck.extra) if c not in engine.cards}):
        sys.exit(f"{a.boss_deck}: no card data for {unknown[:5]} (missing --cards?)")
    base = resolve_product_paths(None, None, None)[0]
    ckpts = [Path(c or base) for c in (a.boss_ckpt, a.player_ckpt)]
    boss, player = (BCPolicy(c, PRODUCT_EMB, threads=a.threads, device=a.device) for c in ckpts)
    t0 = time.time()
    games = play(engine, boss_deck, [load_ydk(f) for f in files], range(a.seed0, a.seed0 + a.games),
                 boss, player, a.envs, a.threads)
    print(f"boss {ckpts[0]}, player {ckpts[1]}, deck {a.boss_deck}, {time.time() - t0:.0f} s")
    print(report(games, [f.stem for f in files]))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text("".join(json.dumps({**g, "deck": files[g["player_deck"]].stem}) + "\n" for g in games))


if __name__ == "__main__":
    main()
