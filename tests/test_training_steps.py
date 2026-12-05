"""Single training steps of imitation and PPO on synthetic batches (no simulator needed)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from agent import train_bc, train_ppo
from agent.model import N_ACTIONS, OBS_DIM


def test_failed_first_reset_shuts_the_simulator_workers_down(monkeypatch):
    closed = []

    class FailingEnv:
        def __init__(self, *a, **k) -> None:
            pass

        def reset(self, seeds):
            raise RuntimeError("simulator crashed")

        def close(self) -> None:
            closed.append(True)

    monkeypatch.setattr(train_ppo, "CREnv", FailingEnv)
    with pytest.raises(RuntimeError, match="crashed"):
        train_ppo._EnvPools(train_ppo.parse_args(["--envs", "4", "--workers", "2"]))
    assert closed == [True]


def test_closing_the_pools_before_self_play_only_closes_the_bot_pool(monkeypatch):
    class Env:
        closed = 0

        def __init__(self, *a, **k) -> None:
            pass

        def reset(self, seeds):
            return np.zeros((4, 399), np.float32), np.ones((4, 2305), bool)

        def close(self) -> None:
            Env.closed += 1

    monkeypatch.setattr(train_ppo, "CREnv", Env)
    pools = train_ppo._EnvPools(train_ppo.parse_args(["--envs", "4", "--workers", "2"]))
    assert [name for name, _ in pools.groups()] == ["bot"]
    pools.close()
    assert Env.closed == 1


def test_validation_on_an_empty_split_returns_nan_not_an_error(policy):
    out = train_bc.validate(policy, {}, np.array([], dtype=int), torch.device("cpu"))
    assert set(out) == {"val_loss", "val_gate_acc", "val_tile_acc", "val_tile_within1"}
    assert all(np.isnan(v) for v in out.values())


def teacher_data(n: int, plays: bool) -> dict[str, np.ndarray]:
    """`n` synthetic imitation samples: every action legal; the teacher waits, or plays slot 0 tile i."""
    mask = np.packbits(np.ones((n, N_ACTIONS), bool), axis=1)
    act = np.arange(1, n + 1, dtype=np.int64) if plays else np.zeros(n, np.int64)
    return {"obs": np.zeros((n, OBS_DIM), np.float16), "mask": mask, "act": act, "w": np.ones(n, np.float32)}


def test_imitation_loss_has_no_tile_term_when_the_teacher_only_waits(policy):
    batch = train_bc.make_batch(teacher_data(4, plays=False), np.arange(4), torch.device("cpu"))
    loss, gate, tile, stats = train_bc.bc_loss(policy, *batch)
    assert tile == 0.0
    assert loss.item() == pytest.approx(gate)
    assert set(stats) == {"gate_acc"}
    _loss, _gate, tile, stats = train_bc.bc_loss(
        policy, *train_bc.make_batch(teacher_data(4, plays=True), np.arange(4), torch.device("cpu"))
    )
    assert tile > 0
    assert 0.0 <= stats["tile_acc"] <= stats["tile_within1"] <= 1.0


@pytest.mark.parametrize(("n", "n_val"), [(0, 0), (19, 0), (20, 1), (1000, 50), (1_000_000, 20_000)])
def test_validation_split_is_five_percent_capped_and_disjoint(n, n_val):
    val, train = train_bc.split_indices(n)
    assert len(val) == n_val
    assert sorted([*val, *train]) == list(range(n)) if n <= 1000 else len(val) + len(train) == n
    assert np.array_equal(val, train_bc.split_indices(n)[0])  # fixed seed: the same split every run


def test_cached_teacher_data_is_reused_and_too_small_a_dataset_stops_training(tmp_path, monkeypatch):
    monkeypatch.setattr(train_bc, "DATA", tmp_path)
    monkeypatch.setattr(train_bc, "generate", lambda *a: pytest.fail("cached data must not be regenerated"))
    monkeypatch.setattr(train_bc, "evaluate", lambda *a, **k: pytest.fail("no evaluation without a full batch"))
    np.savez(tmp_path / "bc_3.npz", **teacher_data(8, plays=True))
    args = train_bc._build_arg_parser().parse_args(["--games", "3"])
    data = train_bc.load_or_generate(args)
    assert set(data) == {"obs", "mask", "act", "w"}
    assert data["act"].tolist() == list(range(1, 9))
    monkeypatch.setattr("sys.argv", ["train_bc", "--games", "3", "--batch", "16"])
    with pytest.raises(SystemExit, match="only 8 training samples: fewer than one --batch of 16"):
        train_bc.main()
