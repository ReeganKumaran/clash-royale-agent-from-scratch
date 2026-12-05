"""Device-free parts of the live loop: drawing, the tap guards, the decision log row and the dashboard hand-off."""

from __future__ import annotations

import json
import time

import numpy as np
import pytest

from live import play
from live.obs_builder import CARD_IDS
from tests.support import CAL, FakeCapture, RecordingTapper, battle_frame
from tests.support import blank_frame as blank


def test_draw_intent_marks_card_and_tile_for_a_play():
    probs = np.array([0.1, 0.9, 0.0, 0.0, 0.0])
    action = 1 + 0 * play.TILES + 20 * play.COLS + 4  # slot 0, column 4, row 20
    out = play.draw_intent(blank(), CAL, action, probs, "knight", 0.6, 12.0, dry=True)
    tx, ty = map(int, CAL.tile_center_px(4, 20))
    assert out[ty - 30 : ty + 30, tx - 30 : tx + 30].any()  # tile outline / arrow drawn near the target
    top = int(2050 - CAL.card_h / 2)
    assert out[top - 5 : top + 5, 300 - 10 : 300 + 10].any()  # outline of card slot 0, where the arrow starts


def test_draw_intent_for_wait_only_writes_the_status_line():
    out = play.draw_intent(blank(), CAL, 0, np.array([1.0, 0, 0, 0, 0]), None, 0.0, 9.0, dry=False)
    assert out[-60:].any()
    assert not out[:-60].any()


def test_render_map_dimensions_and_highlight():
    probs = np.zeros(play.TILES)
    probs[20 * play.COLS + 4] = 1.0
    img = play.render_map(probs, chosen=(4, 20), enemies=[(9.0, 10.0)], cell=10)
    assert img.shape == (play.ROWS * 10, play.COLS * 10, 3)
    empty = play.render_map(None, cell=10)
    assert not np.array_equal(img, empty)  # the probability, chosen tile and enemy dot are drawn


def test_publish_writes_frame_and_state_atomically(tmp_path, monkeypatch):
    monkeypatch.setattr(play, "LIVE_FRAME", tmp_path / "live_frame.jpg")
    monkeypatch.setattr(play, "LIVE_STATE", tmp_path / "live_state.json")
    play.publish(np.zeros((1800, 900, 3), np.uint8), {"ts": 1.0, "action": 0})
    assert (tmp_path / "live_frame.jpg").stat().st_size > 0
    assert json.loads((tmp_path / "live_state.json").read_text()) == {"ts": 1.0, "action": 0}
    assert not list(tmp_path.glob("*.tmp.*"))  # temporary files were renamed into place


def test_build_arg_parser_and_log_row():
    args = play._build_arg_parser().parse_args(["--ckpt", "checkpoints/bc/final.pt", "--dry-run"])
    assert args.dry_run
    assert args.ckpt == "checkpoints/bc/final.pt"
    row = play._build_log_row(
        {"time": 12.345, "elixir": 6.0, "hand": ["knight", "archers", "giant", "arrows"], "units": []},
        action=1 + 0 * play.TILES + 20 * play.COLS + 4,
        card="knight",
        probs=np.array([0.2, 0.8, 0.0, 0.0, 0.0]),
        conf=0.75,
        tapped=False,
        dry_run=True,
        skip_reason=None,
        n_enemy_my_half=1,
        deepest_enemy=22.0,
        in_battle=True,
        scr={"hud": True, "arena": True, "dialog": False},
        timings=(0.0, 0.005, 0.01, 0.015, 0.02),
    )
    assert row["tile"] == [4, 20]
    assert row["screen"] == "battle"
    assert row["p_play"] == pytest.approx(0.8)


def test_commit_action_guards():
    args = play._build_arg_parser().parse_args(
        ["--ckpt", "x.pt", "--dry-run", "--reserve", "4.0", "--min-interval", "0.5"]
    )
    p = {"elixir": 5.0, "hand": ["knight", "archers", "giant", "arrows"], "units": []}
    action = 1 + 0 * play.TILES + 20 * play.COLS + 4
    tapped, skip, card, _, _ = play._commit_action(action, p, args, False, 0.0, None, CAL, None)
    assert not tapped
    assert card == "knight"
    assert "reserve" in skip
    tapped2, skip2, _, _, _ = play._commit_action(0, p, args, False, 0.0, None, CAL, None)
    assert not tapped2
    assert skip2 is None


@pytest.mark.parametrize(("phone_card", "trained_card"), sorted(play.HAND_ALIAS.items()))
def test_hand_aliases_map_to_cards_the_policy_knows(phone_card, trained_card):
    assert trained_card in CARD_IDS
    assert trained_card in play.DEFAULT_DECK.split(",")


def test_show_slot_and_dialog_config(tmp_path):
    probs = np.array([0.2, 0.1, 0.6, 0.1, 0.0])
    assert play.show_slot(1 + 2 * play.TILES, probs, True) == 2
    assert play.show_slot(0, probs, True) == 1
    assert play.show_slot(0, probs, False) is None
    assert play.load_dialog_config(tmp_path / "missing.json") == (None, None)


def commit(elixir: float, argv: list[str], *, paused: bool = False, last: float = 0.0, cap=None, tapper=None):
    args = play._build_arg_parser().parse_args(["--ckpt", "x.pt", "--tap-gap", "0", *argv])
    p = {"elixir": elixir, "hand": ["knight", "archers", "giant", "arrows"], "units": []}
    return play._commit_action(1, p, args, paused, last, cap, CAL, tapper)


def test_play_is_held_back_by_each_guard_in_turn():
    assert commit(5.0, ["--reserve", "4"])[1] == "keeping 4 elixir in reserve"
    assert commit(9.5, ["--reserve", "4", "--dry-run"])[1] is None  # nearly full elixir overrides the reserve
    assert commit(5.0, [], last=time.time())[1] == "min-interval"
    assert commit(5.0, [], paused=True)[1] == "paused"
    assert commit(5.0, ["--dry-run"])[:3] == (False, None, "knight")


def test_tap_needs_enough_elixir_on_the_fresh_frame_and_taps_card_then_tile():
    tapper = RecordingTapper()
    empty_bar = FakeCapture()  # a black frame: the elixir bar reads 0
    assert commit(9.0, [], cap=empty_bar, tapper=tapper)[:2] == (False, "elixir 0.0 < 3")
    assert tapper.taps == []
    full_bar = FakeCapture(frame=battle_frame([]))
    assert commit(9.0, [], cap=full_bar, tapper=tapper)[:2] == (True, None)
    assert tapper.taps == [CAL.hand[0], CAL.tile_center_px(0, 0)]


@pytest.mark.parametrize(
    ("scr", "in_battle", "name"),
    [
        ({"dialog": True, "arena": True}, False, "dialog"),
        ({"dialog": False, "arena": True}, False, "arena, no cards"),
        ({"dialog": False, "arena": False}, False, "not in a battle"),
        ({"dialog": True, "arena": True}, True, "battle"),
    ],
)
def test_log_row_names_the_screen_and_has_no_tile_for_a_wait(scr, in_battle, name):
    row = play._build_log_row(
        {"time": 1.0, "elixir": 6.0, "hand": [None] * 4, "units": []},
        action=0,
        card=None,
        probs=np.array([1.0, 0.0, 0.0, 0.0, 0.0]),
        conf=0.0,
        tapped=False,
        dry_run=True,
        skip_reason=None,
        n_enemy_my_half=0,
        deepest_enemy=0.0,
        in_battle=in_battle,
        scr=scr,
        timings=(0.0, 0.0, 0.0, 0.0, 0.0),
    )
    assert row["screen"] == name
    assert row["tile"] is None
    assert row["p_play"] == 0.0


def test_dialog_settings_come_from_the_launcher_config():
    roi, tap = play.load_dialog_config()
    assert len(roi) == 4
    assert len(tap) == 2
