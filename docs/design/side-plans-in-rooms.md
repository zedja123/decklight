# Learned side plans in rooms

`product_join --side-plans FILE` sides between the duels of a match with the plans that `scripts/train/side_deck.py`
learned (`final.json`). Without the option nothing changes: the same deck goes out again. Only the Rust client with
search has it; the Python client still sends the same deck.

- **When:** both our deck and the opponent's must be among the decks of the training run. Our deck must match its pool
  list exactly (any order), because a plan names cards of that list.
- **Recognising the opponent:** by the cards seen in the match so far (the match memory). Cards that appear in several
  of the known decks say nothing. The deck is named when at least three different cards belong to it alone, and they are
  at least 40% of the cards that say anything. Otherwise the bot does not side.
- **Which plan:** the server takes the decks before the loser chooses who starts. The loser sides for the seat it will
  choose; the winner sides for the loser's better seat.
- **Who starts:** if we lost, we take the seat that won more duels in training. The first duel is unchanged.
- **Duel 3** starts again from the registered deck, never from the deck of duel 2.

The recognition was checked with cards drawn at random from 679 public and pool lists (20 draws each):

| Different cards seen | Trained list | Other list of the same type | Other deck taken for a trained one |
|---|---|---|---|
| 5 | 78% | 31% | 1.3% |
| 8 | 94% | 53% | 2.7% |
| 12 | 100% | 58% | 2.7% |

A trained list was never taken for another trained list with 12 cards seen. The other decks taken for a trained one are
mostly relatives that share its engine.

The deck lists are read from a folder `decks` beside the plans file, or from `decks/pool` if there is none.

The match record has one `siding` entry per siding: the recognised opponent, the seat and the swaps.
