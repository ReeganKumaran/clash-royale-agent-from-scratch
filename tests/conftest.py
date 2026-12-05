"""Shared test setup and fixtures.

Tests that drive the third-party simulator carry the `sim` marker. They run whenever vendor/sim is
present (locally after `bash scripts/setup_sim.sh`, and in CI, which fetches it) and are skipped with
a clear reason otherwise, so the rest of the suite still runs on a fresh clone.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent import common  # noqa: E402 - needs ROOT on sys.path first
from agent.model import Policy  # noqa: E402
from live import launcher, play  # noqa: E402
from sim.env import simulator_installed  # noqa: E402
from tests.support import CAL, REPO, FakeCapture, FakeMatcher, FakePerceiver, FakeStreamer  # noqa: E402

SHIPPED_CHECKPOINT = "checkpoints/ppo/final.pt"
SIM_MODULES = {"test_sim.py", "test_pipeline.py"}
SIM_TESTS = {"test_python_mask_matches_server_mask"}


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    sim_ready = simulator_installed()
    skip_sim = pytest.mark.skip(reason="simulator not installed: run `bash scripts/setup_sim.sh`")
    for item in items:
        if item.path.name in SIM_MODULES or item.originalname in SIM_TESTS:
            item.add_marker(pytest.mark.sim)
        if "sim" in item.keywords and not sim_ready:
            item.add_marker(skip_sim)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """Point the checkpoint loader's repository root at a temporary directory."""
    monkeypatch.setattr(common, "ROOT", tmp_path)
    return tmp_path


@pytest.fixture(scope="session")
def policy() -> Policy:
    """The randomly initialised network (seed 0) in eval mode; tests must not train it."""
    torch.manual_seed(0)
    return Policy().eval()


@pytest.fixture(scope="session")
def shipped_policy() -> Policy:
    """The final PPO checkpoint, loaded on CPU through the safe loader."""
    loaded, _meta = common.load_policy(SHIPPED_CHECKPOINT, torch.device("cpu"))
    return loaded


@pytest.fixture
def session(tmp_path, monkeypatch):
    """A LiveSession wired to fake devices, writing its files under tmp_path, on a battle screen."""
    for name in ("LIVE_LOG", "LIVE_FRAME", "LIVE_STATE", "LIVE_PID", "LIVE_STOP"):
        monkeypatch.setattr(play, name, tmp_path / getattr(play, name).name)
    monkeypatch.setattr(play, "screen_state", lambda *a, **k: {"arena": True, "hud": True, "dialog": False})
    torch.manual_seed(0)
    s = object.__new__(play.LiveSession)  # skip __init__: it would look for a phone
    s.a = play._build_arg_parser().parse_args(["--ckpt", "x.pt", "--dry-run", "--no-window", "--publish-hz", "100"])
    s.policy, s.meta = Policy().eval(), {"phase": "test"}
    s.cap, s.tapper, s.cal0 = FakeCapture(), None, CAL
    s.per, s.dialog_roi, s.dialog_tap = FakePerceiver(), None, None
    s.clock, s.paused, s.map_probs, s.map_card = play._LoopClock(), False, None, None
    s.streamer = FakeStreamer()
    return s


@pytest.fixture
def lnch(monkeypatch, tmp_path):
    """Build a Launcher with adb, the status file and the screen check replaced by recorders.

    The returned launcher has `.calls` (every adb argument tuple and ("status", state) pair) and
    `.scr` (the screen state its battle check will see; all False until a test changes it).
    """
    calls: list[tuple] = []
    monkeypatch.setattr(launcher, "adb", lambda *a, **k: calls.append(a) or "")
    monkeypatch.setattr(launcher, "status", lambda state, msg: calls.append(("status", state)))
    monkeypatch.setattr(launcher, "agent_running", lambda: True)
    monkeypatch.setattr(launcher, "ROOT", tmp_path)  # debug screenshots go here, never into the repo
    (tmp_path / "runs").mkdir()
    scr = {"arena": False, "dialog": False, "hud": False}
    monkeypatch.setattr(launcher, "screen_state", lambda *a: scr)

    def build(visible=frozenset(), camp=(0.0, 0.0), cap=None, **flags) -> launcher.Launcher:
        cfg = launcher.load_config(REPO / "config" / "launcher.json")
        a = argparse.Namespace(**{"dry_run": True, "restart_agent": False, "timeout": 0.2, **flags})
        lch = launcher.Launcher(a, cfg, "emulator-5554", CAL, FakeMatcher(set(visible), camp), cap)
        lch.sleep = lambda s: None
        lch.calls, lch.scr = calls, scr
        return lch

    return build
