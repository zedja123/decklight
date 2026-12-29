# Learned side decking

`scripts/train/side_deck.py` learns which cards to swap between the duels of a match by playing duels with the released
policy on both sides, and then tests the plans in whole best-of-3 matches. No room client uses the plans yet.

## Training
- One deal is played by the unsided deck and by five side plans, in the same seat. The target is the difference in wins,
  so the model learns the value of a swap against not siding. An earlier version compared plans on different deals and
  produced plans that lost 7.1 points (95% interval 4.1 to 10.2).
- Half of the deals are against an opponent who sides with its own current plan, because real opponents side too.
- The model is a ridge regression on the cards in and out. Effects are shared over every deck, one deck, and one matchup.
- Two of the five plans are random. The others are the best plans under random draws of the model's weights (Thompson
  sampling), so most duels go to plausible plans.
- A plan grows by one swap at a time while the estimated gain minus one standard error rises. "No swap" is the default.
- Unsided duels decide which seat is better. `--seat-mode post-side` uses the sided training duels instead; their swaps
  are exploratory, not the final plan, and the option has no match test yet.

## Test
- Test deals come from another seed range than training deals.
- Between duels both players side first, and then the loser chooses who starts, as on Multirole. The winner sides for the
  seat it expects.
- Strategies: never side and go first; side; side and also choose the better seat. All combinations play the same deals.

## One deck, together with its fine-tune
`scripts/train/match_specialist.py` takes one deck and a list of opponents and runs in turns: play training, side plans,
play training in which a share of the duels are duels of simulated matches (sided lists, the loser chooses who starts),
side plans again, and a match test of the base bot against the new one. It uses `side_deck.py --focus`, where every duel
has the focus deck on one side, and the match duels reach `train_rl.py` as `--dags-starts` with an empty prefix.

## Limits
- After duel 1 each player is assumed to know the opponent's deck, but not its side deck or what it swapped.
- Duel 3 uses the same plan as duel 2 for the same seat. There is no bluffing, and nothing is learned from the cards
  seen in duel 2.
- The policy never saw these sided decks in training, so a plan's value is its value for this policy.
