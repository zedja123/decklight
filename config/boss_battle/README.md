# Boss Battle Duel

One bot, the boss, with a fixed deck and special rules against 1 to 4 players. Here: the parts for **one player against
the boss**, a two-player duel with 8000 LP each. A player goes first, so the boss is always player 1 (seat 1).

`code-talker.ydk` is the deck of the first boss without its Skill Card: 40 Main Deck cards at one copy each, 15 Extra
Deck cards.

## The rules are a Skill Card
The special rules (Endless Deck, skill, LP limits) are one card of type Skill in the boss's Main Deck, as its 41st card.
It leaves the Deck before the first hands and registers the rules for its owner. The card is not in this repository. The
tools take a dir with it:

```
DIR/<any name>.cdb             the database entry
DIR/script/c<code>.lua         the script
```

- New cards of the Endless Deck go to Deck position 16, a random place that is never the top or the bottom, without a
  shuffle. `third_party/patches/ygopro-core-deck-random.patch` adds it to the C++ core; run `build_core.sh` and
  `build_ext.sh` after an update. The Rust core does not have it and shuffles the Deck instead.
- The policy never reads the Skill Card: it is in no zone that the observation shows. So it needs no embedding.
- `tests/fixtures/boss_battle/` has a small Skill Card with an Endless Deck, for the tests only.

## Measure and train
```bash
uv run python scripts/eval/boss_match.py --players decks/meta-2026-11 --cards DIR --boss-deck boss.ydk --games 20
uv run python scripts/train/finetune_boss.py --players decks/meta-2026-11 --cards DIR --boss-deck boss.ydk \
    --out runs/boss --hours 2
uv run python scripts/eval/boss_match.py --players decks/meta-2026-11 --cards DIR --boss-deck boss.ydk --games 20 \
    --boss-ckpt runs/boss/bundle/policy/best.pt
uv run python scripts/release/export_onnx.py --ckpt runs/boss/bundle/policy/best.pt \
    --value data/cache/value_p2/best.pt --emb data/cards/emb/qwen3-0.6b-d512.npz --out runs/boss/onnx
```

On a machine that can disappear, such as Google Colab, add `--iters 180 --keep DIR` with a dir that stays (Google Drive).
The state is saved there every 20 iterations, and the same command continues from it.

## In rooms
A client knows its own Deck as the deck list minus the cards it saw leave, which is wrong once the rules add cards. With
refills it counts the Deck from the messages instead:

- Python (`scripts/app/edopro_join.py`): `deck_refills = true` in the bot's bundle. `finetune_boss.py` writes it.
- Rust (`edopro_join`, `product_join`): the option `--deck-refills`.

The search does not know these rules, so the boss plays the policy alone: `agent = "raw"`, or `product_join --conf-skip 0`.
