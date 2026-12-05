"""The live loop without a phone: real perception on a synthetic battle frame, and one full
capture -> perceive -> policy -> log -> publish iteration of LiveSession with fake devices."""

from __future__ import annotations

import json
import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from agent.model import Policy
from dashboard import data
from live import perception, play
from tests.support import (
    CAL,
    DECK,
    FakeCapture,
    FakePerceiver,
    FakeStreamer,
    RecordingTapper,
    battle_frame,
    blank_frame,
)


def test_perceiver_reads_a_synthetic_battle_frame():
    img = battle_frame([(9.0, 12.0), (5.0, 20.0)])
    scr = perception.screen_state(img, CAL)
    assert scr["arena"]
    assert scr["hud"]
    per = perception.Perceiver(CAL, DECK)
    p = per(img)
    assert p["elixir"] >= 9.0
    assert len(p["units"]) == 2
    assert all(u["side"] == "enemy" for u in p["units"])
    assert {round(u["x"]) for u in p["units"]} == {9, 5}
    assert all(u["card"] == "skeletons" for u in p["units"])  # not bunched: reported as a cheap troop
    assert perception.draw_perception(img, p, fps=10.0).shape == img.shape


def test_bunched_badges_are_reported_as_spell_worthy():
    pts = [(9.0 + dx, 12.0 + dy) for dx in (-1, 0, 1) for dy in (-0.8, 0.8)]
    units = perception.enemy_units(battle_frame(pts), CAL)
    assert len(units) >= 5
    assert any(u["card"] == "knight" for u in units)


def test_destroyed_princess_tower_stays_destroyed():
    per = perception.Perceiver(CAL, DECK)
    per.towers["enemy"][0] = 0.0
    per._update_towers(blank_frame(), CAL)
    assert per.towers["enemy"][0] == 0.0


def test_one_live_iteration_decides_logs_and_publishes(session):
    fr = session.step()
    assert fr.in_battle
    assert fr.obs_t is not None
    assert fr.row["in_battle"]
    assert fr.row["screen"] == "battle"
    assert not fr.row["tapped"]
    assert set(fr.row["latency_ms"]) == {"capture", "perceive", "model", "act", "total"}
    view = session._render(fr)
    assert view.shape == fr.img.shape
    session.clock.last_map = session.clock.last_stream = 0.0
    session._push_streams(view, fr)
    assert set(session.streamer.pushed) == {"phone", "map"}
    session._publish(view, fr)
    published = json.loads(play.LIVE_STATE.read_text())
    clean = data.sanitize_live_state(published)  # what the agent writes is exactly what the dashboard accepts
    assert clean["hand"] == DECK
    assert clean["mode"] == "DRY-RUN"
    assert len(clean["probs"]) == 5
    assert len(clean["tile_probs"]) == 576  # a full hand in a battle always has a placement map to show
    assert clean["tile_best"] == published["tile_best"]
    assert clean["tile_card"] in DECK


def test_live_run_loop_stops_on_the_stop_file_and_cleans_up(session):
    session.cap = FakeCapture(on_grab=play.LIVE_STOP.touch)
    session.run()
    rows = [json.loads(line) for line in play.LIVE_LOG.read_text().splitlines()]
    assert len(rows) == 1
    assert rows[0]["dry_run"] is True
    assert play.LIVE_PID.exists()
    session.close()
    assert not play.LIVE_PID.exists()
    assert session.cap.closed
    assert not session.streamer.ok


def test_paused_session_draws_a_banner_and_never_acts(session, monkeypatch):
    wants_to_play = (1, np.array([0.0, 1.0, 0.0, 0.0, 0.0]), 1.0, None, None)
    monkeypatch.setattr(play, "infer_action", lambda policy, p: wants_to_play)
    session.paused = True
    session.a.dry_run = False
    session.tapper = SimpleNamespace(tap=lambda *a: pytest.fail("a paused agent must not tap"))
    fr = session.step()
    assert fr.action == 1
    assert fr.skip == "paused"
    assert not fr.tapped
    unpaused = fr.img.copy()
    session.paused = False
    plain = session._render(fr)
    session.paused = True
    assert not np.array_equal(session._render(fr), plain)  # the PAUSED banner is drawn
    assert np.array_equal(fr.img, unpaused)


def test_menu_screens_are_logged_but_never_acted_on_and_the_map_is_cleared(session, monkeypatch):
    monkeypatch.setattr(play, "screen_state", lambda *a, **k: {"arena": False, "hud": False, "dialog": False})
    session.map_probs, session.map_card = np.full(576, 1 / 576), "knight"
    fr = session.step()
    assert not fr.in_battle
    assert fr.action == 0
    assert fr.row["screen"] == "not in a battle"
    assert fr.row["tile"] is None
    assert session.per.resets == 0
    session._push_streams(session._render(fr), fr)
    assert session.map_probs is None  # no battle for longer than the hold time: stop showing an old map
    assert session.dashboard_state(fr)["tile_probs"] is None


def test_a_battle_after_a_long_gap_is_a_new_match_but_the_next_frame_is_not(session):
    first, second = session.step(), session.step()
    assert session.per.resets == 1
    assert first.p["time"] == 0.0
    assert second.p["time"] == 12.0


@pytest.mark.parametrize(
    ("key", "keeps_running", "paused", "resets"), [("p", True, True, 0), ("c", True, False, 1), ("q", False, False, 0)]
)
def test_window_keys_pause_reset_the_clock_and_quit(session, monkeypatch, key, keeps_running, paused, resets):
    shown = []
    monkeypatch.setattr(play.cv2, "imshow", lambda title, img: shown.append(img.shape))
    monkeypatch.setattr(play.cv2, "waitKey", lambda delay: ord(key))
    assert session._window(blank_frame()) is keeps_running
    assert shown == [(900, 405, 3)]  # scaled down to the display height
    assert session.paused is paused
    assert session.per.resets == resets


def test_windowed_run_stops_when_q_is_pressed(session, monkeypatch):
    monkeypatch.setattr(play.cv2, "imshow", lambda title, img: None)
    monkeypatch.setattr(play.cv2, "waitKey", lambda delay: ord("q"))
    session.a.no_window = False
    session.run()
    assert len(play.LIVE_LOG.read_text().splitlines()) == 1


def test_publishing_and_unlabeled_crops_are_rate_limited(session, tmp_path, monkeypatch):
    monkeypatch.setattr(play, "UNLABELED", tmp_path / "unlabeled")
    session.a.publish_hz = 0.001
    fr = session.step()
    view = session._render(fr)
    session._publish(view, fr)
    first = play.LIVE_STATE.read_text()
    session.paused = True
    session._publish(view, fr)  # too soon: the files are left alone
    assert play.LIVE_STATE.read_text() == first
    fr.p["hand"] = [None, "knight", "giant", "archers"]
    session.clock.last_unlabeled = 0.0
    session._save_unlabeled(fr)
    session._save_unlabeled(fr)
    assert len(list((tmp_path / "unlabeled").glob("*.png"))) == 1


def test_session_without_a_capture_fails_with_a_clear_error(session):
    session.cap = None
    with pytest.raises(RuntimeError, match="no screen capture: start-up did not finish"):
        session.step()


@pytest.mark.parametrize(("reason", "expected_taps"), [(None, 2), ("slot 1 now holds giant", 0)])
def test_tap_is_cancelled_when_the_fresh_frame_disagrees(reason, expected_taps):
    a = play._build_arg_parser().parse_args(["--ckpt", "x.pt", "--min-interval", "0", "--tap-gap", "0"])
    p = {"elixir": 9.0, "hand": list(DECK), "units": []}
    cap = SimpleNamespace(grab=lambda: battle_frame([]))  # full elixir bar on the fresh frame
    tapper = RecordingTapper()
    tapped, skip, card, _, _ = play._commit_action(1, p, a, False, 0.0, cap, CAL, tapper, lambda *_: reason)
    assert card == "knight"
    assert len(tapper.taps) == expected_taps
    assert tapped is (reason is None)
    assert skip == reason


def test_live_session_rechecks_battle_and_hand(session, monkeypatch):
    session.per.hand = SimpleNamespace(match=lambda crop: ("giant", 0.9))
    assert session.still_valid(blank_frame(), 0, "knight") == "slot 1 now holds giant"
    assert session.still_valid(blank_frame(), 2, "giant") is None
    monkeypatch.setattr(play, "screen_state", lambda *a, **k: {"arena": False, "hud": False, "dialog": False})
    assert session.still_valid(blank_frame(), 0, "knight") == "battle no longer on screen"


def test_a_second_live_agent_refuses_to_start(session):
    play.LIVE_PID.write_text(str(os.getppid()))  # another live process holds the agent lock
    with pytest.raises(SystemExit, match="already running"):
        session.run()


def test_session_start_up_opens_everything_and_cleans_up_on_failure(tmp_path, monkeypatch):
    opened = []
    monkeypatch.setattr(play, "load_policy", lambda path, dev: (Policy().eval(), {"phase": "test"}))
    monkeypatch.setattr(play, "pick_serial", lambda s=None: "emulator-5554")
    monkeypatch.setattr(play, "open_capture", lambda serial, prefer: opened.append("cap") or FakeCapture())
    monkeypatch.setattr(play, "Perceiver", lambda cal, deck: FakePerceiver())
    monkeypatch.setattr(play, "Streamer", FakeStreamer)
    monkeypatch.setattr(play, "LIVE_PID", tmp_path / "live.pid")
    a = play._build_arg_parser().parse_args(["--ckpt", "x.pt", "--dry-run", "--deck", "knight,archers"])
    monkeypatch.setattr(play.Calibration, "load", staticmethod(lambda: CAL))
    s = play.LiveSession(a)
    assert opened == ["cap"]
    assert s.tapper is None
    assert s.streamer.pushed == ["map"]
    s.close()

    def broken_calibration():
        raise FileNotFoundError("config/calibration.json")

    monkeypatch.setattr(play.Calibration, "load", staticmethod(broken_calibration))
    with pytest.raises(FileNotFoundError):
        play.LiveSession(a)  # the capture opened before the failure is closed again


def test_waits_for_a_new_scrcpy_frame(session):
    session.cap = SimpleNamespace(name="scrcpy", frame_time=5.0)
    session.clock.last_frame = 4.0
    session._wait_for_new_frame()
    assert session.clock.last_frame == 5.0


def test_tutorial_bubbles_are_dismissed_at_a_limited_rate(session):
    taps = []
    session.a.dismiss_tutorial = True
    session.tapper = SimpleNamespace(tap=lambda x, y: taps.append((x, y)))
    session.dialog_tap = [540, 1800]
    fr = play._Frame(img=np.zeros((4, 4, 3), np.uint8), p={}, scr={"dialog": True}, in_battle=False)
    session._dismiss_tutorial(fr)
    session._dismiss_tutorial(fr)  # too soon: no second tap
    assert taps == [(540, 1800)]


def test_unrecognised_hand_cards_are_saved_for_labelling(session, tmp_path, monkeypatch):
    monkeypatch.setattr(play, "UNLABELED", tmp_path / "unlabeled")
    p = {"hand": ["knight", None, None, "giant"], "cal": CAL}
    fr = play._Frame(img=blank_frame(), p=p, scr={}, in_battle=True)
    session._save_unlabeled(fr)
    assert len(list((tmp_path / "unlabeled").glob("*.png"))) == 2
    assert session.clock.n_unlabeled == 2


def test_act_runs_the_tile_head_only_for_cards_played():
    torch.manual_seed(0)
    policy = Policy().eval()
    obs = torch.zeros(6, 399)
    mask = torch.zeros(6, 2305, dtype=torch.bool)
    mask[:, 0] = True  # only "wait" is legal: no row can play
    actions, _, conf = policy.act(obs, mask)
    assert (actions == 0).all()
    assert (conf == 0).all()
    mask[:, 1:] = True
    mask[:, 0] = False  # waiting is illegal: every row plays
    actions, _, conf = policy.act(obs, mask)
    assert (actions > 0).all()
    assert ((conf > 0) & (conf <= 1)).all()
