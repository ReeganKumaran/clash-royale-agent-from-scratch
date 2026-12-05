"""Phone access with adb faked out: argument validation, output parsing, error handling, the tap
shell and the capture fallback. No phone and no adb binary needed."""

from __future__ import annotations

import struct

import pytest

from live import device
from tests.support import FakeShell, completed


def test_adb_passes_a_validated_argument_list(monkeypatch):
    seen = {}

    def fake_run(cmd, **kw):
        seen["cmd"], seen["kw"] = cmd, kw
        return completed(b"ok\n")

    monkeypatch.setattr(device.subprocess, "run", fake_run)
    assert device.adb("shell", "wm", "size", serial="emulator-5554") == "ok\n"
    assert seen["cmd"][1:] == ["-s", "emulator-5554", "shell", "wm", "size"]
    assert "shell" not in seen["kw"]  # never through a local shell
    with pytest.raises(ValueError, match="not a valid adb serial"):
        device.adb("devices", serial="x; reboot")


def test_adb_failure_raises_with_its_message(monkeypatch):
    monkeypatch.setattr(device.subprocess, "run", lambda cmd, **kw: completed(returncode=1, stderr=b"device offline"))
    with pytest.raises(device.AdbError, match="device offline"):
        device.adb("shell", "true", serial="emulator-5554")


def test_device_listing_and_serial_choice(monkeypatch):
    listing = b"List of devices attached\nRZCX904D1QV device usb:1 model:SM_S711B\nemulator-5554 offline\n\n"
    monkeypatch.setattr(device.subprocess, "run", lambda cmd, **kw: completed(listing))
    devs = device.list_devices()
    assert devs[0] == {"serial": "RZCX904D1QV", "state": "device", "desc": "usb:1 model:SM_S711B"}
    assert device.pick_serial() == "RZCX904D1QV"  # the first one that is ready
    assert device.pick_serial("emulator-5554") == "emulator-5554"
    monkeypatch.setattr(device.subprocess, "run", lambda cmd, **kw: completed(b"List of devices attached\n"))
    with pytest.raises(SystemExit, match="No ADB device"):
        device.pick_serial()


def test_screen_size_prefers_the_override(monkeypatch):
    out = b"Physical size: 1080x2400\nOverride size: 720x1280\n"
    monkeypatch.setattr(device.subprocess, "run", lambda cmd, **kw: completed(out))
    assert device.screen_size("emulator-5554") == (720, 1280)


def test_screencap_capture_decodes_a_frame(monkeypatch):
    raw = struct.pack("<III", 3, 2, 1) + bytes(range(24))
    monkeypatch.setattr(device.subprocess, "run", lambda cmd, **kw: completed(raw))
    cap = device.ScreencapCapture("emulator-5554")
    assert cap.grab().shape == (2, 3, 3)
    cap.close()


def test_tapper_sends_only_bounded_integer_taps(monkeypatch):
    shell = FakeShell()
    monkeypatch.setattr(device.subprocess, "Popen", lambda cmd, **kw: shell)
    t = device.Tapper("emulator-5554")
    t.tap(100.9, 2000.2)
    with pytest.raises(ValueError, match="tap coordinate out of range"):
        t.tap(-5, 10)
    t.close()
    assert shell.lines == ["input tap 100 2000\n", "exit\n"]
    assert shell.waited


def test_tapper_kills_a_shell_that_is_already_gone(monkeypatch):
    shell = FakeShell(broken=True)
    monkeypatch.setattr(device.subprocess, "Popen", lambda cmd, **kw: shell)
    device.Tapper("emulator-5554").close()
    assert shell.killed


def test_capture_falls_back_to_screencap(monkeypatch):
    monkeypatch.setattr(device.shutil, "which", lambda name: None)
    assert isinstance(device.open_capture("emulator-5554"), device.ScreencapCapture)

    def broken(serial):
        raise RuntimeError("no frames")

    monkeypatch.setattr(device.shutil, "which", lambda name: "/usr/bin/scrcpy")
    monkeypatch.setattr(device, "ScrcpyCapture", broken)
    assert isinstance(device.open_capture("emulator-5554", "auto"), device.ScreencapCapture)


@pytest.mark.parametrize("serial", ["RZCX904D1QV", "emulator-5554", "192.168.1.5:5555"])
def test_real_adb_serials_are_accepted(serial):
    assert device.validate_serial(serial) == serial


@pytest.mark.parametrize("serial", ["a; reboot", "$(id)", "x y", "", "a" * 65, None])
def test_shell_metacharacters_never_reach_adb(serial):
    with pytest.raises(ValueError, match="not a valid adb serial"):
        device.validate_serial(serial)


def test_tap_coordinates_are_bounded_integers():
    assert device.screen_coord(540.7) == 540
    for bad in (-1, 99999):
        with pytest.raises(ValueError, match="tap coordinate out of range"):
            device.screen_coord(bad)


def test_screencap_decoding_checks_the_header():
    w, h = 4, 2
    good = struct.pack("<III", w, h, 1) + bytes(w * h * 4)
    assert device.decode_screencap(good).shape == (h, w, 3)
    for raw in (b"", struct.pack("<III", 0, 2, 1), struct.pack("<III", 99999, 2, 1), good[:-1]):
        with pytest.raises(RuntimeError):
            device.decode_screencap(raw)
