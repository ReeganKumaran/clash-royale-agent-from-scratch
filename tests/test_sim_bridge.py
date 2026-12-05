"""sim/env.py without the simulator: install checks, argument validation and worker failure handling.

The Node workers are replaced by an in-memory fake that answers the bridge's JSON protocol, so these
run on a fresh clone; tests/test_sim.py drives the real simulator.
"""

from __future__ import annotations

import base64
import subprocess
from pathlib import Path

import numpy as np
import pytest

from sim import env as sim_env
from sim.env import N_ACTIONS, OBS_DIM, CREnv, SimulatorNotInstalledError, _validate_actions, _Worker


class FakeWorker:
    """Answers init / reset / step like sim/server.ts, with all-zero observations."""

    obs_dim = OBS_DIM
    made: list[FakeWorker]

    def __init__(self) -> None:
        self.sent: list[dict] = []
        self.closed = False
        self.n = 0
        FakeWorker.made.append(self)

    def send(self, msg: dict) -> None:
        self.sent.append(msg)
        self.n = msg.get("n", self.n)

    def recv(self) -> dict:
        if self.sent[-1]["cmd"] == "init":
            return {"ok": True, "card_ids": ["knight"], "vocab": 37, "obs_dim": self.obs_dim, "n_actions": N_ACTIONS}
        obs = base64.b64encode(np.zeros((self.n, OBS_DIM), np.float32).tobytes()).decode()
        mask = base64.b64encode(np.ones((self.n, N_ACTIONS), np.uint8).tobytes()).decode()
        blank = {"rewards": [0.0] * self.n, "dones": [False] * self.n, "infos": [None] * self.n}
        return {"ok": True, "obs": obs, "mask": mask, "played": [False] * self.n, **blank}

    def close(self) -> None:
        self.closed = True


@pytest.fixture
def fake_workers(monkeypatch):
    FakeWorker.made = []
    monkeypatch.setattr(sim_env, "_Worker", FakeWorker)
    monkeypatch.setattr(sim_env, "check_simulator_installed", lambda: None)
    return FakeWorker.made


@pytest.mark.parametrize(
    ("missing", "fix"),
    [("SIM_DIR", "bash scripts/setup_sim.sh"), ("TSX", "npm ci"), ("node", "Install Node.js 20+")],
)
def test_missing_simulator_parts_are_reported_with_their_fix(tmp_path, monkeypatch, missing, fix):
    monkeypatch.setattr(sim_env, "SIM_DIR", tmp_path)
    monkeypatch.setattr(sim_env, "TSX", tmp_path)
    monkeypatch.setattr(sim_env.shutil, "which", lambda name: "/usr/bin/node")
    assert sim_env.simulator_installed()
    if missing == "node":
        monkeypatch.setattr(sim_env.shutil, "which", lambda name: None)
    else:
        monkeypatch.setattr(sim_env, missing, tmp_path / "absent")
    with pytest.raises(SimulatorNotInstalledError, match=fix):
        sim_env.check_simulator_installed()
    assert not sim_env.simulator_installed()
    with pytest.raises(SimulatorNotInstalledError):
        CREnv(2)  # no worker process is started when the simulator is absent


@pytest.mark.parametrize(
    ("actions", "message"),
    [
        ([0], "actions: expected 2 actions, got 1"),
        ([0, 0, 0], "expected 2 actions, got 3"),
        ([0, -1], r"must be in \[0, 2305\), got \[-1\]"),
        ([N_ACTIONS, 0], r"got \[2305\]"),
    ],
)
def test_action_lists_must_have_one_in_range_index_per_env(actions, message):
    with pytest.raises(ValueError, match=message):
        _validate_actions(actions, 2, "actions")


def test_boundary_actions_are_accepted_and_converted_to_ints():
    assert _validate_actions(np.array([0, N_ACTIONS - 1]), 2, "actions") == [0, N_ACTIONS - 1]


@pytest.mark.parametrize("num_envs", [0, -3])
def test_env_needs_at_least_one_game(num_envs):
    with pytest.raises(ValueError, match=f"num_envs must be >= 1, got {num_envs}"):
        CREnv(num_envs)


def test_env_rejects_unknown_options_before_starting_processes():
    with pytest.raises(TypeError, match="unexpected keyword arguments"):
        CREnv(2, decks="default")


@pytest.mark.parametrize(("num_envs", "workers", "sizes"), [(5, 2, [3, 2]), (2, 8, [1, 1]), (4, 0, [4])])
def test_games_are_spread_evenly_over_at_most_one_worker_per_game(fake_workers, num_envs, workers, sizes):
    with CREnv(num_envs, workers) as env:
        assert env.sizes == sizes
        obs, mask = env.reset()
        assert obs.shape == (num_envs, OBS_DIM)
        assert mask.shape == (num_envs, N_ACTIONS)
        assert [w.sent[-1]["seeds"] for w in fake_workers] == env._split(list(range(num_envs)))
    assert all(w.closed for w in fake_workers)
    assert env.workers == []


def test_reset_and_step_validate_their_arguments(fake_workers):
    with CREnv(3, 2) as env:
        with pytest.raises(ValueError, match="expected 3 seeds, got 2"):
            env.reset(seeds=[1, 2])
        env.reset(seeds=[1, 2, 3])
        with pytest.raises(ValueError, match='enemy_actions given but the env was created with enemy="bot"'):
            env.step([0, 0, 0], enemy_actions=[0, 0, 0])
        for name in ("enemy_obs", "enemy_mask", "teacher"):
            with pytest.raises(RuntimeError, match=f"{name} needs CREnv"):
                getattr(env, name)
        _obs, _mask, rew, done, infos = env.step([0, 1, 2])
        assert rew.dtype == np.float32
        assert not done.any()
        assert infos == [None] * 3
        assert [w.sent[-1]["actions"] for w in fake_workers] == [[0, 1], [2]]


def test_contract_mismatch_closes_every_started_worker(fake_workers, monkeypatch):
    monkeypatch.setattr(FakeWorker, "obs_dim", 400)
    with pytest.raises(RuntimeError, match="simulator contract mismatch: obs_dim=400 n_actions=2305, expected 399"):
        CREnv(4, 2)
    assert len(fake_workers) == 2
    assert all(w.closed for w in fake_workers)


class StuckProcess:
    """A worker process that ignores the close command until it is killed."""

    def __init__(self) -> None:
        self.killed = False

    def wait(self, timeout: float) -> int:
        if not self.killed:
            raise subprocess.TimeoutExpired("node", timeout)
        return -9

    def kill(self) -> None:
        self.killed = True


def test_worker_that_ignores_close_is_killed_and_its_files_released(tmp_path):
    w = object.__new__(_Worker)
    w.p = StuckProcess()
    w.stdin, w.stdout, w.stderr = ((tmp_path / n).open("w+") for n in ("in", "out", "err"))
    w.close()
    assert w.p.killed
    assert w.stdin.closed
    assert w.stdout.closed
    assert w.stderr.closed
    assert w.stderr_tail() == ""  # reading a closed stderr file must not raise while reporting an error


def test_worker_that_cannot_start_releases_its_stderr_file(monkeypatch):
    opened = []

    def temporary_file():
        opened.append(Path(__file__).open("rb"))  # noqa: SIM115 - closed by the code under test
        return opened[-1]

    def no_node(*a, **k):
        raise FileNotFoundError("node")

    monkeypatch.setattr(sim_env.tempfile, "TemporaryFile", temporary_file)
    monkeypatch.setattr(sim_env.subprocess, "Popen", no_node)
    with pytest.raises(FileNotFoundError, match="node"):
        _Worker()
    assert opened[0].closed
