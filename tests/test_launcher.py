"""The match launcher with adb faked out: config validation, template matching, each screen handler
and the rule that Battle is only pressed while the training banner shows."""

from __future__ import annotations

import json
import os

import cv2
import numpy as np
import pytest

from live import launcher
from tests.support import REPO, FakeCapture

FRAME = np.zeros((2460, 1080, 3), np.uint8)  # the launcher's templates are measured on 1080x2460


def test_status_is_written_atomically(tmp_path, monkeypatch):
    monkeypatch.setattr(launcher, "STATUS", tmp_path / "runs" / "launcher_status.json")
    launcher.status("menu", "pressing OK")
    st = json.loads(launcher.STATUS.read_text())
    assert st["state"] == "menu"
    assert st["msg"] == "pressing OK"
    assert st["ts"] > 0


def test_matcher_finds_a_template_in_its_region(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    tpl = rng.integers(0, 255, (40, 60, 3), dtype=np.uint8)
    cv2.imwrite(str(tmp_path / "ok_button.png"), tpl)
    monkeypatch.setattr(launcher, "UI", tmp_path)
    m = launcher.Matcher({"templates": {"ok_button": [100, 200, 160, 240]}, "frame_size": [1080, 2460]})
    img = FRAME.copy()
    img[200:240, 100:160] = tpl
    assert m.has(img, "ok_button")
    assert not m.has(FRAME, "ok_button")
    score, xy = m.locate(img, "ok_button", [0, 0, 1080, 1000])
    assert score > 0.99
    assert xy == (130, 220)
    assert m.score(img, "missing") == 0.0
    assert m.locate(img, "missing", [0, 0, 10, 10]) == (0.0, None)


def test_agent_checkpoint_falls_back_to_imitation():
    assert launcher.agent_checkpoint({}) == launcher.DEFAULT_CKPT
    assert launcher.agent_checkpoint({"ckpt": "../../etc/passwd.pt"}) == launcher.FALLBACK_CKPT


def test_start_agent_builds_a_validated_command(tmp_path, monkeypatch):
    seen = {}

    class Proc:
        pid = 4242

    def fake_popen(cmd, **kw):
        seen["cmd"] = cmd
        return Proc()

    monkeypatch.setattr(launcher.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(launcher, "AGENT_PID", tmp_path / "live.pid")
    monkeypatch.setattr(launcher, "ROOT", tmp_path)
    ckpt = launcher.start_agent({"deck": "auto", "reserve": 2}, "emulator-5554", dry_run=True)
    assert ckpt == launcher.DEFAULT_CKPT
    assert seen["cmd"][-1] == "--dry-run"
    assert "--serial" in seen["cmd"]
    assert "2" in seen["cmd"]
    assert (tmp_path / "live.pid").read_text() == "4242"


def taps_of(lch: launcher.Launcher, name: str) -> int:
    x, y = lch.cfg["taps"][name]
    return sum(c[:3] == ("shell", "input", "tap") and c[3:5] == (str(x), str(y)) for c in lch.calls)


@pytest.mark.parametrize(
    ("visible", "button"),
    [
        ({"result_ok"}, "result_ok"),
        ({"training_confirm"}, "training_confirm_ok"),
        ({"nav_battle_tab"}, "nav_battle_tab"),
    ],
)
def test_recognised_screens_press_only_their_button(lnch, visible, button):
    lch = lnch(visible)
    assert lch.step(FRAME) is None
    assert taps_of(lch, button) == 1
    assert taps_of(lch, "battle_button") == 0


def test_unlocked_training_camp_is_pressed_where_it_was_found(lnch):
    lch = lnch(camp=(0.95, 0.85))
    assert lch.step(FRAME) is None
    assert ("shell", "input", "tap", "540", "900") in lch.calls


def test_menu_retry_then_gives_up_without_pressing_battle(lnch):
    lch = lnch({"home_nav"})
    codes = [lch.step(FRAME) for _ in range(12)]
    assert 2 in codes
    assert lch.tried_camp >= 1
    assert taps_of(lch, "battle_button") == 0
    assert ("shell", "input", "keyevent", "KEYCODE_BACK") in lch.calls


def test_battle_screen_hands_over_to_the_agent(lnch):
    lch = lnch()
    lch.scr["arena"] = True
    assert lch.step(FRAME) == 0
    assert ("status", "in_battle") in lch.calls


def test_run_waits_through_capture_errors_then_times_out(lnch):
    lch = lnch(cap=FakeCapture(fail_first=2))
    assert lch.run() == 1
    states = [c[1] for c in lch.calls if c[0] == "status"]
    assert states[0] == "opening"
    assert "waiting" in states
    assert states[-1] == "error"
    assert ("shell", "am", "start", "-n", lch.cfg["activity"]) in lch.calls


def test_run_returns_once_a_match_is_on_screen(lnch):
    lch = lnch(cap=FakeCapture())
    lch.scr["hud"] = True
    assert lch.run() == 0


def test_main_leaves_a_running_launcher_alone(monkeypatch, tmp_path):
    monkeypatch.setattr(launcher, "load_config", lambda: {"serial": "emulator-5554"})
    monkeypatch.setattr(launcher, "pick_serial", lambda s=None: "emulator-5554")
    monkeypatch.setattr(launcher, "acquire_pidfile", lambda path: False)
    monkeypatch.setattr("sys.argv", ["launcher"])
    assert launcher.main() == 0


def test_main_reports_a_broken_config(monkeypatch, tmp_path):
    def bad():
        raise SystemExit("config/launcher.json: invalid activity")

    reported = []
    monkeypatch.setattr(launcher, "load_config", bad)
    monkeypatch.setattr(launcher, "status", lambda state, msg: reported.append(state))
    monkeypatch.setattr("sys.argv", ["launcher"])
    assert launcher.main() == 1
    assert reported == ["error"]


def test_launcher_config_rejects_shell_text_in_the_activity(tmp_path):
    cfg = json.loads((REPO / "config" / "launcher.json").read_text())
    assert launcher.load_config(REPO / "config" / "launcher.json")["activity"] == cfg["activity"]
    bad = tmp_path / "l.json"
    bad.write_text(json.dumps({**cfg, "activity": "x/y; reboot"}))
    with pytest.raises(SystemExit, match="activity"):
        launcher.load_config(bad)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"templates": {"../../etc/x": [0, 0, 1, 1]}}, "template name"),
        ({"templates": {"ok": [0, 0, 1]}}, "region"),
        ({"deck": "knight,$(reboot)"}, "deck"),
        ({"reserve": 99}, "reserve"),
        ({"taps": []}, "objects"),
        ({"taps": {"ok": [1, 2, 3]}}, r"tap 'ok' must be \[x, y\]"),
        ({"taps": {"ok": [-1, 5]}}, "tap coordinate out of range"),
        ({"reserve": True}, "reserve"),
        ({"reserve": -0.5}, "reserve"),
        ({"activity": ""}, "invalid activity"),
    ],
)
def test_launcher_config_values_are_validated(tmp_path, change, message):
    cfg = json.loads((REPO / "config" / "launcher.json").read_text())
    bad = tmp_path / "l.json"
    bad.write_text(json.dumps({**cfg, **change}))
    with pytest.raises((SystemExit, ValueError), match=message):
        launcher.load_config(bad)
    bad.write_text("[1, 2]")
    with pytest.raises(SystemExit, match="object"):
        launcher.load_config(bad)


def test_training_banner_allows_battle_a_bounded_number_of_times(lnch):
    lch = lnch({"home_nav", "training_banner"})
    codes = [lch.step(FRAME) for _ in range(launcher.MAX_BATTLE_PRESSES + 1)]
    assert codes == [None] * launcher.MAX_BATTLE_PRESSES + [2]
    assert taps_of(lch, "battle_button") == launcher.MAX_BATTLE_PRESSES


def test_locked_training_camp_stops_with_an_error(lnch):
    lch = lnch(camp=(0.81, 0.9))
    assert lch.step(FRAME) == 2
    assert taps_of(lch, "battle_button") == 0
    assert ("shell", "input", "keyevent", "KEYCODE_BACK") in lch.calls


def test_launcher_only_sends_allow_listed_keys(lnch):
    with pytest.raises(ValueError, match="'KEYCODE_POWER' is not allowed"):
        lnch().key("KEYCODE_POWER")


def test_matcher_rescales_other_resolutions_and_skips_regions_smaller_than_the_template(tmp_path, monkeypatch):
    tpl = np.random.default_rng(0).integers(0, 255, (40, 60, 3), dtype=np.uint8)
    cv2.imwrite(str(tmp_path / "ok_button.png"), tpl)
    monkeypatch.setattr(launcher, "UI", tmp_path)
    m = launcher.Matcher({"templates": {"ok_button": [100, 200, 160, 240]}, "frame_size": [1080, 2460]})
    img = FRAME.copy()
    img[200:240, 100:160] = tpl
    double = cv2.resize(img, (2160, 4920), interpolation=cv2.INTER_NEAREST)
    assert m.score(double, "ok_button") > 0.9  # found again after scaling back to the configured frame size
    assert m.locate(double, "ok_button", [0, 0, 1080, 1000])[1] == (130, 220)
    assert m.locate(img, "ok_button", [0, 0, 30, 30]) == (0.0, None)
    m.regions["ok_button"] = [100, 200, 110, 205]
    assert m.score(img, "ok_button") == 0.0


def test_no_usable_checkpoint_stops_the_launcher(monkeypatch):
    monkeypatch.setattr(launcher, "FALLBACK_CKPT", "checkpoints/missing.pt")
    with pytest.raises(SystemExit, match="no usable checkpoint"):
        launcher.agent_checkpoint({"ckpt": "notes.txt"})


def test_agent_is_started_when_none_is_running_and_restarted_on_request(lnch, tmp_path, monkeypatch):
    started = []
    running = [False]
    monkeypatch.setattr(launcher, "agent_running", lambda: running[0])
    monkeypatch.setattr(launcher, "start_agent", lambda cfg, serial, dry_run: started.append(dry_run) or "ck.pt")
    monkeypatch.setattr(launcher, "LIVE_STOP", tmp_path / "live.stop")
    lch = lnch()
    lch.scr["arena"] = True
    assert lch.step(FRAME) == 0  # a battle with no agent running: start one, then hand over
    assert started == [True]
    assert lch.ckpt == "ck.pt"

    running[0] = True
    lch = lnch(restart_agent=True)
    lch.sleep = lambda s: running.__setitem__(0, False)  # the old agent exits once it sees the stop file
    lch.prepare_agent()
    assert (tmp_path / "live.stop").exists()
    assert started == [True, True]


def test_run_times_out_without_a_debug_screenshot_when_no_frame_was_ever_read(lnch, tmp_path):
    lch = lnch(cap=FakeCapture(fail_first=10**6))
    assert lch.run() == 1
    assert not list((tmp_path / "runs").iterdir())


@pytest.mark.parametrize(
    ("outcome", "code", "states"), [(0, 0, []), (launcher.AdbError("device offline"), 1, ["error"])]
)
def test_main_runs_the_launcher_and_always_releases_its_lock(tmp_path, monkeypatch, outcome, code, states):
    def run(self):
        assert launcher.LAUNCHER_PID.exists()  # the lock is held for the whole run
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    reported = []
    monkeypatch.setattr(launcher, "LAUNCHER_PID", tmp_path / "launcher.pid")
    monkeypatch.setattr(launcher, "pick_serial", lambda s=None: "emulator-5554")
    monkeypatch.setattr(launcher, "status", lambda state, msg: reported.append(state))
    monkeypatch.setattr(launcher.Launcher, "run", run)
    monkeypatch.setattr("sys.argv", ["launcher", "--dry-run"])
    assert launcher.main() == code
    assert reported == states
    assert not launcher.LAUNCHER_PID.exists()


def test_agent_running_reads_the_agents_pid_file(tmp_path, monkeypatch):
    monkeypatch.setattr(launcher, "AGENT_PID", tmp_path / "live.pid")
    assert not launcher.agent_running()
    (tmp_path / "live.pid").write_text(str(os.getpid()))
    assert launcher.agent_running()
