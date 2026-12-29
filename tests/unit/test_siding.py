"""Side plans: the fit finds a planted effect, never invents one, and matches side and start as on Multirole."""

import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from decklight.eval import siding as S

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("side_deck", ROOT / "scripts/train/side_deck.py")
side_deck = importlib.util.module_from_spec(spec)
spec.loader.exec_module(side_deck)

SIDE, MAIN = Counter({1: 3, 2: 3}), Counter({11: 3, 12: 3, 13: 3})


def fake(effect, n=1500, seed=0):
    """Paired duel rows where every copy of a card moves the win probability by effect[card]."""
    rng, rows = np.random.default_rng(seed), []
    for deal in range(n):
        first, u = bool(deal % 2), rng.random()
        for arm in range(4):
            swaps = []
            for _ in range(arm and int(rng.integers(1, 4))):
                c = S.candidates(SIDE, MAIN, swaps)
                swaps.append(c[int(rng.integers(len(c)))])
            p = 0.5 + sum(effect.get(i, 0) + effect.get(o, 0) for i, o in swaps)
            rows.append({"seed": deal, "deck": "a", "opp": "b", "first": first, "osided": False, "arm": arm, "swaps": swaps,
                         "win": float(u < p)})
    return rows


def test_swaps_keep_the_other_cards_in_place():
    assert S.apply_swaps([11, 12, 11, 13], [(1, 11), (2, 13)]) == [1, 12, 11, 2]
    with pytest.raises(ValueError):
        S.apply_swaps([11], [(1, 12)])


def test_candidates_respect_copies_and_never_swap_a_card_with_itself():
    c = S.candidates(Counter({1: 1, 11: 1}), Counter({11: 1, 12: 2}), [(1, 12)])
    assert c == [(11, 12)]


def test_fit_finds_the_good_card_and_the_card_to_cut():
    model = S.fit(S.paired(fake({1: 0.08, 2: -0.05, 11: 0.04, 12: -0.06})))
    plan, gain, se = S.best_plan(model, ("a", "b", True), SIDE, MAIN)
    assert model.helps
    assert plan and {i for i, _ in plan} == {1} and plan[0] == (1, 11)
    assert gain > 2 * se
    draws = S.draw_plans(model, [("a", "b", True)], {"a": (SIDE, MAIN)}, 20, np.random.default_rng(0))["a", "b", True]
    assert np.mean([i == 1 for d in draws for i, _ in d]) > 0.7


def test_harmful_swaps_give_no_plan():
    model = S.fit(S.paired(fake({1: -0.05, 2: -0.05})))
    assert S.best_plan(model, ("a", "b", False), SIDE, MAIN)[0] == []


def test_paired_needs_the_unsided_duel():
    rows = fake({}, n=2)
    assert len(S.paired(rows)) == 6
    assert len(S.paired([r for r in rows if r["arm"] or r["seed"]])) == 3


def test_match_score():
    assert S.score([0, 0]) == 1.0 and S.score([0, 1]) is None and S.score([0, 1, 1]) == 0.0
    assert S.score([0, None]) is None and S.score([0, None, 1]) == 0.5


PLANS = S.Plans({("a", "b", True): [(1, 11)], ("a", "b", False): [(2, 12)], ("b", "a", False): [(3, 13)]}, frozenset({("a", "b")}))


def play(cell, winners, start=0):
    m = side_deck.Match(("a", "b"), PLANS, cell, [7, 8, 9], start)
    duels = []
    for w in winners:
        duels.append(m.next())
        m.results.append(w)
    return duels


def test_the_loser_starts_and_both_side_for_the_seat_they_expect():
    d1, d2 = play((S.SIDE, S.SIDE), [1, 0])
    assert d1 == (("a", "b"), ((), ()), 0, 7)
    assert d2 == (("a", "b"), (((1, 11),), ((3, 13),)), 0, 8)  # a lost: goes first; b expects to go second


def test_seat_choice():
    _, d2 = play((S.SIDE_AND_START, S.SIDE_AND_START), [1, 0])
    assert d2[2] == 1  # a lost and prefers to go second, so b starts
    assert d2[1] == (((2, 12),), ())  # b expects that and has no plan for going first
    _, d2 = play((S.SIDE_AND_START, S.NEVER), [0, 1])
    assert d2[2] == 1 and d2[1] == (((2, 12),), ())  # b lost and goes first; a sides for going second


def test_after_a_draw_the_other_player_starts():
    assert [d[2] for d in play((S.NEVER, S.NEVER), [None, None, None], start=1)] == [1, 0, 1]


def seat_choice(tmp_path, monkeypatch, rows, *flags):
    """`second` of the plans that `rows` give, for decks a and b."""
    from decklight.web.view import DB

    monkeypatch.setattr(DB, "names", lambda: {c: str(c) for c in [*SIDE, *MAIN]})
    (tmp_path / "train-0.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    monkeypatch.setattr(side_deck, "load", lambda names: {n: (None, SIDE, MAIN) for n in names})
    seen = []
    monkeypatch.setattr(side_deck, "run", seen.append)
    monkeypatch.setattr(sys, "argv", ["side_deck.py", "run", "--keep", str(tmp_path), "--work", str(tmp_path),
                                      "--decks", "a,b", "--min-pairs", "1", *flags])
    side_deck.main()
    side_deck.make_plans(seen[0], final=True)
    return json.loads((tmp_path / "final.json").read_text())["second"]


def test_seat_choice_ignores_the_random_training_swaps_by_default(tmp_path, monkeypatch):
    # Unsided, going first wins 60%; the random swaps lose every duel that goes first.
    rows = [{"seed": i, "deck": "a", "opp": "b", "first": i % 2 == 0, "osided": False, "arm": arm,
             "swaps": [(1, 11)] if arm else [], "turns": 5, "cut": False,
             "win": (0.0 if i % 2 == 0 else 1.0) if arm else float((i // 2 % 5 < 3) == (i % 2 == 0))}
            for i in range(400) for arm in range(3)]
    assert seat_choice(tmp_path, monkeypatch, rows) == []
    assert ["a", "b"] in seat_choice(tmp_path, monkeypatch, rows, "--seat-mode", "post-side")


def test_seat_choice_counts_deals_not_arms(tmp_path, monkeypatch):
    # 20 deals per seat with five arms each are 20 observations: too few to choose the second seat.
    rows = [{"seed": i, "deck": "a", "opp": "b", "first": i % 2 == 0, "osided": False, "arm": arm,
             "swaps": [(1, 11)] if arm else [], "turns": 5, "cut": False, "win": float(i % 2 or i % 4 == 0)}
            for i in range(40) for arm in range(6)]
    assert seat_choice(tmp_path, monkeypatch, rows, "--seat-mode", "post-side") == []
