"""The side deck model for unseen opponents: guess from seen cards, fit, plans, and the match test's bookkeeping."""

from __future__ import annotations

import importlib.util
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from decklight.eval import side_model as M
from decklight.eval import siding as S

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def sm():
    spec = importlib.util.spec_from_file_location("side_model_script", ROOT / "scripts/train/side_model.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def space(n=60, seed=0):
    codes = np.arange(1, n + 1)
    return M.CardSpace(codes, np.random.default_rng(seed).normal(size=(n, 40)), dict.fromkeys(codes.tolist(), 1), codes.tolist())


def test_seen_cards_are_stacked_by_the_most_copies_and_not_added_up():
    first, later = M.stack([{1: 1, 2: 2}, {1: 1, 2: 3, 5: 1}])
    assert first == {1: 1, 2: 2}
    assert later == {2: 1, 5: 1}  # the second copy of card 1 was never proven
    assert M.stack([]) == (Counter(), Counter())


LISTS = [(Counter({1: 3, 2: 3, 9: 3}), Counter({20: 2})), (Counter({5: 3, 6: 3, 9: 3}), Counter({21: 2})),
         (Counter({1: 3, 7: 3, 9: 3}), Counter({22: 2}))]


def test_own_cards_decide_the_guess_and_staples_do_not():
    g = M.Guess(LISTS, space())
    p, staple = g.lists([{9: 3}])
    assert np.ptp(p) < 1e-9 and staple < 0.05
    p, one = g.lists([{5: 1, 9: 1}])
    assert p.argmax() == 1 and p[1] > 0.9
    _, more = g.lists([{5: 2, 6: 2}])
    assert staple < one < more < 1


def test_duel_two_adds_evidence_and_side_deck_cards_only_count_from_then_on():
    g = M.Guess(LISTS, space())
    p1, c1 = g.lists([{1: 2}])
    assert p1[0] == pytest.approx(p1[2])  # both lists play card 1
    p2, c2 = g.lists([{1: 2}, {22: 1}])
    assert p2[2] > 0.95 and c2 > c1  # the side deck card tells them apart
    _, wrong = g.lists([{1: 2, 22: 1}])  # in duel 1 no list can show it
    assert wrong < c2


def test_unknown_deck_has_no_confidence_but_its_cards_still_speak():
    g = M.Guess(LISTS, space())
    k = g.known([{40: 3, 41: 2}])
    assert k.confidence == 0 and not k.guess.any() and k.seen.any()
    assert not g.known([]).vector().any()
    assert g.known([{5: 2}]).confidence > g.known([{5: 2}], frozenset({1})).confidence  # that list may not be used


def world(sp, rng, n, decks):
    """Deals where the side deck card 1 is good exactly when the opponent's cards point along the first text axis."""
    out = []
    for _ in range(n):
        d = int(rng.integers(decks))
        known = np.zeros(3 * M.OPP)
        known[0] = 1.0 if d % 2 else -1.0
        s = M.Situation("me", Counter({30: 3, 31: 3, 32: 3}), Counter({1: 3, 2: 3}), bool(rng.integers(2)), known)
        arms = []
        for _ in range(5):
            swaps = [(int(rng.choice([1, 2])), int(rng.choice([30, 31, 32]))) for _ in range(int(rng.integers(1, 3)))]
            arms.append((swaps, sum(0.25 * known[0] for i, _ in swaps if i == 1) + rng.normal(0, 0.5)))
        out.append((f"deck{d}", s, arms))
    return out


def test_model_learns_which_opponents_a_card_is_good_against():
    sp = space()
    deals = world(sp, np.random.default_rng(1), 1500, 20)
    full = M.SideModel(sp, [1, 2]).fit(deals, (300.0, 30.0), 3)
    general = M.SideModel(sp, [1, 2], use_opponent=False).fit(deals, (300.0, 30.0), 3)
    assert full.helps and full.skill > general.skill + 0.05
    s = deals[0][1]
    at = lambda v: M.Situation(s.deck, s.main, s.side, True, np.eye(3 * M.OPP)[0] * v)
    good, gain, se = full.plan(at(1.0))
    assert [i for i, _ in good][:3] == [1, 1, 1] and gain > 0.4 and se < gain
    assert 1 not in [i for i, _ in full.plan(at(-1.0))[0]]  # an opponent of the other kind
    assert full.draws(at(1.0), 3, np.random.default_rng(0))
    back = M.SideModel.load(sp, full.save())
    assert back.plan(at(1.0))[0] == good


def test_noise_gives_no_swaps():
    sp, rng = space(), np.random.default_rng(2)
    deals = [(g, s, [(w, rng.normal(0, 0.5)) for w, _ in arms]) for g, s, arms in world(sp, rng, 600, 20)]
    m = M.SideModel(sp, [1, 2]).fit(deals, (10000.0, 1000.0), 3)
    assert len(m.plan(deals[0][1])[0]) <= 1


def test_plans_use_only_cards_that_are_there():
    sp = space()
    m = M.SideModel(sp, [1, 2]).fit(world(sp, np.random.default_rng(3), 400, 6), (100.0,), 2)
    s = M.Situation("me", Counter({1: 1, 30: 2}), Counter({1: 2, 2: 1}), True, np.eye(3 * M.OPP)[0])
    for plan in [m.plan(s, 0.0)[0], *m.draws(s, 20, np.random.default_rng(0))]:
        ins, outs = Counter(i for i, _ in plan), Counter(o for _, o in plan)
        assert ins <= s.side and outs <= s.main and not set(ins) & set(outs)
        S.apply_swaps(list(s.main.elements()), plan)


def test_near_copies_of_held_out_lists_are_not_trained_on(sm):
    decks = {f"a{i}": (list(range(100 * i, 100 * i + 40)), f"type{i}") for i in range(40)}
    _, held = sm.split_lists(decks, lambda c: c, 15)
    assert 0 < len(held) < 20
    copy = [*decks[held[0]][0][:20], *range(9000, 9020)]
    train, held2 = sm.split_lists({**decks, "copy": (copy, next(d for n, (_, d) in decks.items() if n not in held))},
                                  lambda c: c, 15)
    assert "copy" not in train and "copy" not in held2 and set(held2) == set(held)


def test_match_keeps_seen_cards_by_player_and_the_loser_starts(sm):
    m = sm.Match(("me", "opp"), 1)  # the opponent goes first: seat 0
    m.note(0, ({11: 1}, {22: 1}))  # seat 0 wins; seat 1 (me) saw card 22
    assert m.results == [1] and m.start == 0
    assert m.seen == ([{22: 1}], [{11: 1}])
    m.note(None, ({33: 1}, {}))  # I went first and saw 33; after a draw the other player starts
    assert m.start == 1 and m.seen[0] == [{22: 1}, {33: 1}]
    assert m.results == [1, None]


def test_visible_counts_the_opponents_own_cards(sm):
    cards = np.zeros((1, 6, 21), np.int32)
    #        code, location, owner, type
    for i, (code, loc, owner, typ) in enumerate([(7, 5, 1, 1), (7, 4, 1, 2), (8, 4, 0, 1), (9, 4, 1, 0x4001), (5, 8, 1, 0), (0, 2, 0, 0)]):
        cards[0, i, [0, 1, 4, 7]] = code, loc, owner, typ
    buf = {"cards": cards, "card_mask": np.ones((1, 6), bool), "card_known": np.array([[0, 0, 0, 0, 0, 1]]),
           "known_code": np.array([[0, 0, 0, 0, 0, 6]]), "game": np.array([3]), "player": np.array([1])}
    # not ours, not the token, not the material; the shown hand card counts
    assert sorted(sm.SD.visible(buf, np.array([0]))) == [(3, 1, 6, 1), (3, 1, 7, 2)]


class FakePlayer:
    """Seat 0 always wins; every seat sees card 5."""

    def __init__(self):
        self.games = 0

    def play(self, games, trained=None, watch=False):
        self.games += len(games)
        self.seen = [({5: 1}, {5: 1}) for _ in games]
        return [(0, 3, False)] * len(games)


def test_match_test_shares_duels_and_reports(sm, tmp_path):
    env = SimpleNamespace(focus="me", held=["x", "y"], label={"me": "me", "x": "x", "y": "y"}, guesser=None, space=space(), known=LISTS,
                          guess=M.Guess(LISTS, space()),
                          decks={n: SimpleNamespace(main=(30, 31), extra=(), side=(1,)) for n in ("me", "x", "y")},
                          cards={n: (Counter([30, 31]), Counter([1])) for n in ("me", "x", "y")})
    sm.sided, old = (lambda env, name, swaps: (name, swaps)), sm.sided
    try:
        player = FakePlayer()
        sider = SimpleNamespace(side=lambda strategy, *rest: ((1, 30),) if strategy == M.STACKED else ())
        rows = sm.test_batch(player, env, sider, sm.random.Random(0), 2, SimpleNamespace(test_decks="focus", all_seen=False))
    finally:
        sm.sided = old
    assert len(rows) == 2 * 2 * 4
    assert player.games < 3 * len(rows) and all(r["score"] is not None for r in rows)
    (tmp_path / "test-0.jsonl").write_text("".join(sm.json.dumps(r) + "\n" for r in rows))
    sm.fit.env = env
    try:
        text = sm.report(SimpleNamespace(work=str(tmp_path), test_decks="focus", all_seen=False))
    finally:
        del sm.fit.env
    assert "side model, instead of no siding" in text and "guessed deck" in text


def test_staple_side_decks_stay_within_the_lists_limits(sm):
    # card 1 is in every side deck with 2 copies, card 2 is never played more than once, card 3 is in too few
    lists = [(Counter({30: 3, 1: 1}), Counter({1: 2, 2: 1, 10 + i: 3, 20 + i: 3})) for i in range(6)]
    lists[0][1][3] = 3
    canon = {4: 1}.get
    staples = sm.find_staples(lists, lambda c: canon(c, c))
    assert set(staples) == {1, 2} and staples[1][2] == 3 and staples[2][2] == 1
    rng = sm.random.Random(0)
    for _ in range(50):
        main, side = Counter({30: 3, 4: 2}), Counter({40: 3, 41: 3})  # 4 is another print of 1
        out = sm.staple_side(main, side, staples, lambda c: canon(c, c), rng)
        assert out[1] <= 1 and out[2] <= 1 and out[40] + out[41] == sm.REAL_CARDS and sum(out.values()) <= 15


def test_a_match_can_use_another_side_deck_and_the_earlier_model(sm):
    env = SimpleNamespace(cards={"me": (Counter([30]), Counter([1])), "opp": (Counter([31]), Counter([2]))},
                          decks={})
    asked = []

    def model(name):
        return SimpleNamespace(side=lambda strategy, deck, main, side, first, seen: asked.append((name, strategy, deck, dict(side))) or ())

    m = sm.Match(("me", "opp"), 0)
    m.mine = Counter([9])
    m.side(env, model("new"), (sm.EARLIER, M.STACKED), model("old"))
    assert asked == [("old", M.STACKED, "me", {9: 1}), ("new", M.STACKED, "opp", {2: 1})]


def test_the_test_can_side_for_many_decks(sm, tmp_path):
    names = ("me", "known", "x", "x2", "y")
    env = SimpleNamespace(focus="me", held=["x", "x2", "y"], label={n: n[0] for n in names}, guesser=None, space=space(), known=LISTS,
                          guess=M.Guess(LISTS, space()), sided=["known"], held_sided=["x", "x2", "y"],
                          decks={n: SimpleNamespace(main=(30, 31), extra=(), side=(1,)) for n in names},
                          cards={n: (Counter([30, 31]), Counter([1])) for n in names})
    a = SimpleNamespace(work=str(tmp_path), test_decks="all", all_seen=True)
    sm.sided, old = (lambda env, name, swaps: (name, swaps)), sm.sided
    try:
        sider = SimpleNamespace(side=lambda strategy, *rest: ())
        rows = sm.test_batch(FakePlayer(), env, sider, sm.random.Random(0), 40, a)
        assert {r["decks"][0] for r in rows} == {"known", "x", "x2", "y"} and sm.ALL_SEEN in {r["cell"] for r in rows}
        assert all(env.label[r["decks"][0]] != env.label[r["decks"][1]] for r in rows)  # not the same deck type
        (tmp_path / "test-1.jsonl").write_text("".join(sm.json.dumps(r) + "\n" for r in rows))
        sm.fit.env = env
        assert "siding for a deck it never met" in sm.report(a)
    finally:
        sm.sided = old
        del sm.fit.env


def test_the_whole_deck_of_the_opponent_can_be_given_to_the_model(sm):
    env = SimpleNamespace(cards={n: (Counter([30]), Counter([1])) for n in ("me", "opp")},
                          decks={n: SimpleNamespace(main=(30, 30, 31), extra=(40,)) for n in ("me", "opp")})
    asked = []
    m = sm.Match(("me", "opp"), 0)
    m.seen = ([{5: 1}], [{6: 1}])
    m.side(env, SimpleNamespace(side=lambda strategy, deck, main, side, first, seen: asked.append((strategy, seen)) or ()), (sm.ALL_SEEN, M.STACKED))
    assert asked == [(M.STACKED, [{30: 2, 31: 1, 40: 1}]), (M.STACKED, [{6: 1}])]
