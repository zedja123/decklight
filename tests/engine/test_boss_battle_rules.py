"""The rules of a Boss Battle Duel as a Skill Card in the boss's Main Deck: both envs, the client and the engine patch."""

import random
import sqlite3
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests/unit"))

from test_client_view import _stream_game

from decklight.decks import load_ydk
from decklight.engine import constants as C
from decklight.engine.duel import DuelConfig, Engine
from decklight.engine.env import PyEnv
from decklight.engine.resources import default_cdbs, index_scripts, load_cards
from decklight.play.bundle import TYPE_SKILL, Bundle, BundleError

SKILL = 999000001
FIXTURE = ROOT / f"tests/fixtures/boss_battle/c{SKILL}.lua"
BOSS = load_ydk(ROOT / "config/boss_battle/code-talker.ydk")


@pytest.fixture(scope="module")
def card_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("cards")
    (d / "script").mkdir()
    (d / "script" / FIXTURE.name).write_bytes(FIXTURE.read_bytes())
    con = sqlite3.connect(d / "skill.cdb")
    con.execute("CREATE TABLE datas (id, ot, alias, setcode, type, atk, def, level, race, attribute, category)")
    con.execute("INSERT INTO datas VALUES (?, 32, 0, 0, ?, 0, 0, 0, 0, 0, 0)", (SKILL, TYPE_SKILL))
    con.commit()
    con.close()
    return d


@pytest.fixture(scope="module")
def engine(card_dir):
    return Engine(cards=load_cards(default_cdbs(extra_dirs=[card_dir])), scripts=index_scripts(extra_dirs=[card_dir]))


def _cfg(seed: int, player: str = "BlueEyes") -> DuelConfig:
    boss = type(BOSS)([*BOSS.main, SKILL], list(BOSS.extra))
    return DuelConfig(load_ydk(ROOT / f"decks/gauntlet/{player}.ydk"), boss, seed=seed)


def _random_game(env, seed: int, each=None) -> list[int]:
    rng, obs, choices = random.Random(seed), env.reset(), []
    while obs is not None and len(choices) < 4000:
        if each is not None:
            each(env, obs)
        choices.append(rng.choice(np.flatnonzero(obs["action_mask"]).tolist()))
        obs = env.step(choices[-1])
    return choices


def test_the_skill_card_refills_the_deck_of_its_owner_only(engine):
    cfg, sizes, turns, exact = _cfg(1), Counter(), set(), [0]
    main = Counter(BOSS.main)

    def returned(trace):  # a card went back into the boss's Deck, which then holds more than one copy of it
        return any(raw[0] == C.MSG_MOVE and raw[6] and raw[15:17] == bytes([1, C.LOCATION_DECK]) for raw in trace)

    def check(env, obs):
        assert not (obs["cards"][:, 0] == SKILL).any()  # the policy never reads the Skill Card
        duel = env.duel
        turns.add(duel.turn)
        if duel.chain_len or duel.phase != C.PHASE_MAIN1:
            return
        deck = Counter(c.code for c in duel.query_location(1, C.LOCATION_DECK) if c)
        sizes[sum(deck.values())] += 1
        if not returned(duel.trace):
            exact[0] += 1
            assert deck == main

    env = PyEnv(engine, cfg)
    _random_game(env, 1, check)
    assert not env.duel.log
    assert min(sizes) >= 40 and exact[0] > 5 and len(turns) > 5, (sizes, exact)
    draws = [raw[2] for raw in env.duel.trace if raw[0] == C.MSG_DRAW and raw[1] == 1]
    assert draws[0] == 5 and max(draws[1:]) > 1  # the opening hand, then draws up to 5 cards
    assert len(env.duel.query_location(0, C.LOCATION_DECK)) < 35


def test_new_cards_go_to_a_random_place_without_a_shuffle(engine):
    env = PyEnv(engine, _cfg(6))
    env.reset()
    trace = env.duel.trace
    first_draw = next(i for i, raw in enumerate(trace) if raw[0] == C.MSG_DRAW and raw[1] == 1)
    after = trace[first_draw:]
    # MSG_MOVE: code, then (controller, location, sequence u32, position u32) before and after, then the reason
    seqs = [int.from_bytes(raw[17:21], "little") for raw in after
            if raw[0] == C.MSG_MOVE and raw[6] == 0 and raw[15:17] == bytes([1, C.LOCATION_DECK])]
    assert len(seqs) == 5 and len(set(seqs)) > 1
    assert all(0 < s < size for size, s in enumerate(seqs, start=35)), seqs  # size: cards before this one
    assert not any(raw[0] == C.MSG_SHUFFLE_DECK for raw in after)


@pytest.mark.parametrize("seed", [2, 3])
def test_cpp_env_plays_the_same_duel(engine, seed):
    CppEnv = pytest.importorskip("decklight.engine.cpp_env").CppEnv
    a, b = PyEnv(engine, _cfg(seed), auto_single=True), CppEnv(engine, _cfg(seed), True, core="cpp")
    oa, ob, rng, n = a.reset(), b.reset(), random.Random(seed), 0
    while oa is not None and n < 400:
        for k in oa:
            assert (oa[k] == ob[k]).all(), (k, n)
        c = rng.choice(np.flatnonzero(oa["action_mask"]).tolist())
        oa, ob, n = a.step(c), b.step(c), n + 1
    assert n > 100 and (oa is None) == (ob is None)


@pytest.mark.parametrize("seed", [1, 4, 5])
def test_the_client_sees_the_refilled_deck(engine, seed):
    env = PyEnv(engine, _cfg(seed, "Branded"), auto_single=True)
    choices = _random_game(env, seed)
    assert env.done
    rec = {"choices": choices, "winner": env.winner}
    # Random Cyberse duels differ in some status bits and live stats with the normal rules too; the rows' code, zone and
    # sequence (columns 0 to 2) are what the refills change.
    assert _stream_game(rec, 1, engine, _cfg(seed, "Branded"), refills=True, card_cols=3) > 10


def test_a_bundle_takes_a_skill_card_without_an_embedding(card_dir, tmp_path):
    ckpt = ROOT / "data/cache/ppoB40/best.pt"
    if not ckpt.is_file():
        pytest.skip("no released policy")
    ydk = "#main\n" + "".join(f"{c}\n" for c in (*BOSS.main, SKILL)) + "#extra\n" + "".join(f"{c}\n" for c in BOSS.extra)
    (tmp_path / "deck.ydk").write_text(ydk + "!side\n")
    toml = f'name = "b"\nagent = "raw"\ndeck = "deck.ydk"\nckpt = "{ckpt.as_posix()}"\n'
    (tmp_path / "bot.toml").write_text(toml)
    with pytest.raises(BundleError, match="missing from the card set"):
        Bundle.load(tmp_path)
    (tmp_path / "bot.toml").write_text(toml + f'cards = ["{card_dir.as_posix()}"]\n')
    assert Bundle.load(tmp_path).deck == "deck.ydk"
