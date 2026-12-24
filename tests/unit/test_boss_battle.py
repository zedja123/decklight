"""Boss Battle Duel pieces that need no engine duel: the client's refilled Deck, the bundle key, the trained bundle."""

import struct
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/train"))

from decklight.decks import load_ydk
from decklight.engine import constants as C
from decklight.play.bundle import Bundle, BundleError
from decklight.play.stream import StreamState


def _loc(con, loc, seq=0, pos=0):
    return struct.pack("<BBII", con, loc, seq, pos)


def _move(code, src, dst):
    return bytes([C.MSG_MOVE]) + struct.pack("<I", code) + src + dst + struct.pack("<I", 0)


def _codes(st):
    return sorted(c.code for c in st._own_deck())


def test_boss_deck_is_40_and_15_single_copies():
    d = load_ydk(ROOT / "config/boss_battle/code-talker.ydk")
    assert (len(set(d.main)), len(d.main), len(set(d.extra)), len(d.extra)) == (40, 40, 15, 15)


@pytest.mark.parametrize("refills", [False, True])
def test_a_refill_is_seen_only_with_refills(refills):
    st = StreamState([10, 20, 30], [], {}, seat=0, refills=refills)
    st.deck_count = [3, 0]
    st.feed(_move(20, _loc(0, C.LOCATION_DECK, 1), _loc(0, C.LOCATION_HAND)))
    assert _codes(st) == [10, 30]
    st.feed(_move(20, _loc(0, 0), _loc(0, C.LOCATION_DECK, 1)))  # a new copy of 20, created by the rules
    assert _codes(st) == ([10, 20, 30] if refills else [10, 30])
    st.feed(bytes([C.MSG_DRAW, 0]) + struct.pack("<III", 1, 30, 0))
    assert _codes(st) == ([10, 20] if refills else [10])


def _toml(tmp_path, value):
    deck = ROOT / "config/boss_battle/code-talker.ydk"
    (tmp_path / "bot.toml").write_text(f'name = "b"\ndeck = "{deck.as_posix()}"\n{value}')
    return tmp_path


def test_bundle_key(tmp_path):
    assert Bundle.load(_toml(tmp_path, "")).deck_refills is False
    assert Bundle.load(_toml(tmp_path, "deck_refills = true\n")).deck_refills is True
    with pytest.raises(BundleError, match="deck_refills"):
        Bundle.load(_toml(tmp_path, "deck_refills = 1\n"))


def test_trained_bundle(tmp_path):
    torch = pytest.importorskip("torch")
    import finetune_boss as FB

    init = tmp_path / "init/best.pt"
    init.parent.mkdir()
    torch.save({"a": torch.ones(2)}, init)
    (init.parent / "metrics.jsonl").write_text('{"args": {}}\n')
    deck = ROOT / "config/boss_battle/code-talker.ydk"
    with pytest.raises(SystemExit):  # the policy did not change
        FB.write_bundle({"a": torch.ones(2), "value_head.w": torch.ones(1)}, init, deck, tmp_path / "x", "b", True)
    out = FB.write_bundle({"a": torch.zeros(2), "value_head.w": torch.ones(1)}, init, deck, tmp_path / "y", "b", True)
    assert set(torch.load(out / "policy/best.pt")) == {"a"}
    assert (out / "policy/metrics.jsonl").is_file() and "deck_refills = true" in (out / "bot.toml").read_text()
