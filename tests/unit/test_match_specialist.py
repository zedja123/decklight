"""Best-of-3 specialist training: the match duels of the play stage, and the side deck stages for one deck."""

import importlib.util
import random
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from decklight.decks import Deck
from decklight.engine.duel import shuffle_main
from decklight.eval import siding as S

ROOT = Path(__file__).resolve().parents[2]


def _load(name):
    spec = importlib.util.spec_from_file_location(f"{name}_mod", ROOT / f"scripts/train/{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


MS = _load("match_specialist")
SD = MS.SD


def cards_of(n_opp=2):
    out = {}
    for k in range(n_opp + 1):
        main, side = tuple(range(100 * k + 1, 100 * k + 41)), (100 * k + 91, 100 * k + 92)
        out["me" if k == 0 else f"o{k}"] = (Deck(main, (100 * k + 81,), side, ""), Counter(side), Counter(main))
    return out


PLANS = S.Plans({("me", "o1", True): [(91, 1)], ("me", "o1", False): [(92, 2)], ("o1", "me", True): [(191, 101)],
                 ("o1", "me", False): [(192, 102)]}, frozenset({("me", "o2")}))


def test_match_duels_are_sided_for_the_seat_they_are_played_in():
    cards = cards_of()
    duels = MS.match_duels(cards, "me", PLANS, {}, 3000, random.Random(0), explore=0.0)
    assert len(duels) == 3000 and len({d["seed"] for d in duels}) > 2900
    share = Counter(d["duel"] for d in duels)
    assert share[1] / 3000 == pytest.approx(0.4, abs=0.04) and share[3] / 3000 == pytest.approx(0.2, abs=0.04)
    sided = Counter()
    for d in duels:
        seat = d["learner_team"]
        mine, theirs = set(d[f"main{seat}"]), set(d[f"main{1 - seat}"])
        assert d[f"extra{seat}"] == [81] and len(d["main0"]) == len(d["main1"]) == 40 and d["prefix"] == []
        assert all(c < 100 for c in mine)
        if d["opp"] == "o2" or d["duel"] == 1:
            assert not mine & {91, 92} and not theirs & {191, 192}
            continue
        # the plan is chosen for the expected seat; with no seat preference in this matchup the loser goes first
        assert mine & {91, 92} == ({91} if seat == 0 else {92})
        assert (1 in mine) == (seat == 1) and (2 in mine) == (seat == 0)
        sided[bool(theirs & {191, 192})] += 1
    assert sided[True] / sum(sided.values()) == pytest.approx(0.75, abs=0.05)


def test_match_duels_shuffle_like_an_ordinary_duel_and_explore():
    cards = cards_of(1)
    d = next(x for x in MS.match_duels(cards, "me", PLANS, {}, 50, random.Random(1)) if x["duel"] == 1)
    main = list(cards["me"][0].main)
    shuffle_main(main, d["seed"], d["learner_team"])
    assert d[f"main{d['learner_team']}"] == main
    draws = {("me", "o1", f): [[(91, 5)]] for f in (True, False)}
    duels = [x for x in MS.match_duels(cards, "me", PLANS, draws, 2000, random.Random(2), explore=0.5) if x["duel"] > 1]
    other = np.mean([5 not in x[f"main{x['learner_team']}"] for x in duels])
    assert other == pytest.approx(0.5, abs=0.06)


def test_cards_without_text_include_the_side_deck():
    cards = cards_of(1)
    have = [c for d, _, _ in cards.values() for c in (*d.main, *d.extra, *d.side) if c != 92]
    assert MS.without_text(cards, have) == {"me": [92]}


def test_focus_pairs_always_hold_the_focus_deck():
    rng = random.Random(0)
    pairs = [SD.draw_pair(["me", "o1", "o2"], "me", rng) for _ in range(2000)]
    assert all(("me" in p) and p[0] != p[1] for p in pairs)
    assert np.mean([p[0] == "me" for p in pairs]) == pytest.approx(0.6, abs=0.04)
    assert {tuple(sorted(SD.draw_pair(["me", "o1", "o2"], None, rng))) for _ in range(200)} > {("me", "o1")}


class FakePlayer:
    """The trained bot wins every duel it plays; between two base bots the second player wins."""

    base = object()

    def play(self, games, trained=None):
        self.seen = [(g, t) for g, t in zip(games, trained)]
        return [((t[0] if t else 1), 5, False) for t in trained]


def test_focus_test_compares_the_two_bots_on_the_same_matches():
    cards, player = cards_of(), FakePlayer()
    rows = SD.test_batch(player, cards, PLANS, random.Random(0), 3, "me")
    assert len(rows) == 3 * 2 * len(SD.FOCUS_CELLS)
    assert {r["cell"] for r in rows} == set(SD.FOCUS_CELLS) and all(r["decks"][0] == "me" for r in rows)
    assert all(r["score"] == 1.0 for r in rows if r["cell"][2] == SD.TRAINED)
    base = [r["score"] for r in rows if r["cell"][2] == SD.BASE]
    assert set(base) == {0.0, 1.0} or set(base) == {0.0} or set(base) == {1.0}


def test_deck_paths_and_names(tmp_path):
    assert SD.deck_file("branded") == ROOT / "decks/pool/branded.ydk"
    assert SD.deck_file(str(tmp_path / "x.ydk")) == tmp_path / "x.ydk"


def test_earlier_duels_are_reused_only_between_unchanged_lists(tmp_path):
    old, now = cards_of(2), cards_of(3)
    deck, side, main = now["o2"]
    now["o2"] = (Deck((999, *deck.main[1:]), deck.extra, deck.side, ""), side, main)
    src = tmp_path / "bot/duels"
    src.mkdir(parents=True)
    SD.write(src / "lists.json", MS.deck_lists(old))
    rows = [{"deck": "me", "opp": "o1"}, {"deck": "o1", "opp": "me"}, {"deck": "me", "opp": "o2"}]
    (src / "train-0.jsonl").write_text("".join(MS.json.dumps(r) + "\n" for r in rows))
    assert MS.earlier_duels(tmp_path / "bot", now, tmp_path / "side1") == 2
    assert SD.load_train_rows(tmp_path / "side1") == rows[:2]
    assert MS.earlier_duels(tmp_path / "none", now, tmp_path / "x") == 0
