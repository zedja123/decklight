# Side deck model for unknown opponents

`scripts/train/side_model.py` trains a model that sides against decks it has never met. `side_deck.py` learns one table
of swaps per pair of decks instead; it is the better choice when every opponent is known. No room client uses the model
yet.

## What it knows
- **Seen cards.** Each player keeps the opponent's cards it saw in the earlier duels, with the most copies seen at the same
  time. Duels are stacked by the highest count, not added up.
- **A guess of the deck.** Known lists are compared with the seen cards. A card counts by its rarity, so an archetype's own
  cards decide and staples do not. Cards of duel 1 must be in the Main or Extra Deck, later ones can also come from the Side
  Deck. The confidence is the share of the evidence that the best list explains, less when little was seen.
- **The deck guesser** (`model/deck_guess.py`, with its archetype features) fills in what the lists do not explain. It is
  only used if it brings the guess closer to the real deck, for deck types that its training left out.

## The model
The gain of a plan is the sum of the values of the cards that come in, minus those of the cards that go out. A card's value
is a regression on its text embedding, times the seen cards, the guessed deck, the guessed side deck, the player's own deck
and the seat. The 200 most used cards and the cards of `--focus` also have weights of their own. One pair of duels is almost
pure noise, so the model is linear and strongly shrunk. The shrinkage is chosen on deck types that are left out of the fit.
A swap is only made if its gain is larger than its error.

## Training and test
- About 10% of the deck types are held out, and with them every list that shares 30% of their uncommon cards. Neither the
  model, the guess nor the guesser sees them.
- A training deal comes after one or two duels of a simulated match. The unsided deck and 5 plans play the same deal in the
  same seat. In half of the deals the guess may not use lists of the opponent's type, or the model would trust every guess.
- `--staples 0.4`: in this share of the deals the deck that sides keeps 5 cards of its side deck and draws the rest from
  the cards that at least 5 training side decks hold, common ones more often, within the most copies a list plays. In the
  lists a card mostly comes with the decks that want it, so its own value is hard to tell; here it is tried in many decks.
  Opponents and the test keep their real side decks. The report lists the staples with the best value for `--focus`.
- `--extend DIR` goes on with the lists and duels of an earlier run, and the test plays the earlier model on the same deals.
  A gain can then come from the staples or just from more duels.
- `--test-decks all` is for one model that sides many decks. The test then sides for random decks, half of them from
  held-out types, and the report shows both halves. Use it with a small `--focus-share`.
- `--all-seen` adds a test in which the model gets every card of the opponent's deck. If that gains nothing, better guessing
  can't help and the card values are the limit.
- The test plays whole matches against held-out decks, on the same deals: no siding, the same swaps against everyone, the
  model with the cards of duel 1, the model with all cards. The opponent always sides with the model. The intervals are over
  opponents.

## Limits
- The loser always goes first in the next duel. The model does not choose the seat.
- The observation does not show who owns Xyz materials, and a card revealed at the very end of a duel is missed. So slightly
  fewer cards are seen than in a room.
- The search does not use the guess.
- One policy plays both sides, and plays unfamiliar decks less well. A plan is measured for that policy.
