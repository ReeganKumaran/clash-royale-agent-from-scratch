"""Checkpoint files: architecture-config validation, malformed contents, and the shipped weights."""

from __future__ import annotations

import math

import pytest
import torch

from agent import common
from agent.common import CONFIG_INT_BOUNDS, CheckpointError, load_checkpoint, load_policy, validate_config
from agent.model import DEFAULT_CONFIG, N_ACTIONS, OBS_DIM, PARAM_LIMIT, TILES, param_count
from tests.conftest import SHIPPED_CHECKPOINT


@pytest.mark.parametrize(
    ("config", "message"),
    [
        (None, "must be a dict"),
        (7, "must be a dict"),
        ([("d", 128)], "must be a dict"),
        ({"d": True}, "must be an int"),
        ({"d": 4}, "must be an int"),
        ({"layers": 1.5}, "must be an int"),
        ({"heads": "4"}, "must be an int"),
        ({"d": None}, "must be an int"),
        ({"ff": None}, "must be an int"),
        ({"d": 130, "heads": 4}, "divisible"),
        ({"dropout": float("nan")}, "dropout"),
        ({"dropout": float("inf")}, "dropout"),
        ({"dropout": 1.0}, "dropout"),
        ({"dropout": -0.1}, "dropout"),
        ({"dropout": True}, "dropout"),
        ({"dropout": "0.1"}, "dropout"),
        ({"d": 1024, "layers": 12, "ff": 8192}, "parameters"),
        ({"__class__": "os.system"}, "unexpected config keys"),
        ({1: 2}, "unexpected config keys"),
    ],
)
def test_validate_config_rejects_bad_architectures(config, message):
    with pytest.raises(CheckpointError, match=message):
        validate_config(config)


@pytest.mark.parametrize("key", sorted(CONFIG_INT_BOUNDS))
def test_integer_config_bounds_are_inclusive(key):
    lo, hi = CONFIG_INT_BOUNDS[key]
    for outside in (lo - 1, hi + 1, 0, -1):
        with pytest.raises(CheckpointError, match=rf"config\['{key}'\] must be an int in \[{lo}, {hi}\]"):
            validate_config({key: outside})


@pytest.mark.parametrize("dropout", [0, 0.0, 0.5, math.nextafter(1.0, 0.0)])
def test_dropout_accepts_the_half_open_unit_interval(dropout):
    assert validate_config({"dropout": dropout}) == {"dropout": dropout}


def test_validate_config_accepts_the_shipped_architecture_and_returns_a_copy():
    config = dict(DEFAULT_CONFIG)
    out = validate_config(config)
    assert out == config
    assert out is not config


def test_validation_error_names_the_file_it_came_from():
    with pytest.raises(CheckpointError, match=r"^evil\.pt: config must be a dict, got str$"):
        validate_config("d=128", name="evil.pt")


def test_oversized_config_is_refused_with_its_parameter_count():
    with pytest.raises(CheckpointError, match=rf"limit {PARAM_LIMIT:,}"):
        validate_config({"d": 1024, "layers": 12, "heads": 16, "ff": 8192})


def test_checkpoint_with_non_tensor_weights_or_bad_meta_is_refused(repo):
    torch.save({"model": {"w": [1, 2, 3]}, "config": {}}, repo / "a.pt")
    with pytest.raises(CheckpointError, match="tensors"):
        load_checkpoint(repo / "a.pt")
    torch.save({"model": {"w": torch.zeros(1)}, "config": {}, "meta": ["x"]}, repo / "b.pt")
    with pytest.raises(CheckpointError, match="meta"):
        load_checkpoint(repo / "b.pt")
    torch.save({"model": {"w": torch.zeros(1)}, "config": None}, repo / "c.pt")
    with pytest.raises(CheckpointError, match="must be a dict"):
        load_checkpoint(repo / "c.pt")


@pytest.mark.parametrize("payload", [[1, 2, 3], {"weights": {}}, {"model": [torch.zeros(1)]}])
def test_checkpoint_without_a_state_dict_is_refused(repo, payload):
    torch.save(payload, repo / "shape.pt")
    with pytest.raises(CheckpointError, match=r"shape\.pt: expected a dict with a 'model' state dict"):
        load_checkpoint(repo / "shape.pt")


def test_checkpoint_without_config_or_meta_uses_the_defaults(repo):
    torch.save({"model": {"w": torch.zeros(1)}}, repo / "bare.pt")
    assert load_checkpoint(repo / "bare.pt")["config"] == {}


def test_oversized_checkpoint_is_refused_before_loading(repo, monkeypatch):
    torch.save({"model": {"w": torch.zeros(64)}}, repo / "big.pt")
    monkeypatch.setattr(common, "MAX_CHECKPOINT_BYTES", 16)
    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("an oversized file must not be opened"))
    with pytest.raises(CheckpointError, match="over the 16-byte limit"):
        load_checkpoint(repo / "big.pt")


def test_weights_that_do_not_fit_the_model_raise_a_checkpoint_error(repo):
    torch.save({"model": {"w": torch.zeros(1)}, "config": {}}, repo / "mismatch.pt")
    with pytest.raises(CheckpointError, match=r"mismatch\.pt: weights do not match the model"):
        load_policy(repo / "mismatch.pt", torch.device("cpu"))


def test_load_policy_picks_the_best_device_when_none_is_given(repo, policy, monkeypatch):
    common.save_ckpt(policy, repo / "ck.pt", {"phase": "test"})
    monkeypatch.setattr("agent.model.device", lambda: torch.device("cpu"))
    loaded, meta = load_policy(repo / "ck.pt")
    assert meta == {"phase": "test"}
    assert not loaded.training
    assert next(loaded.parameters()).device.type == "cpu"


def test_shipped_checkpoint_has_the_documented_architecture(shipped_policy):
    ck = load_checkpoint(SHIPPED_CHECKPOINT)
    assert ck["config"] == {"d": 128, "layers": 3, "heads": 4}  # ff and dropout come from the defaults
    assert shipped_policy.config == DEFAULT_CONFIG
    assert param_count(shipped_policy) == 847_619
    assert sum(v.numel() for v in ck["model"].values()) == 847_619
    assert all(torch.isfinite(v).all() for v in ck["model"].values())
    assert not shipped_policy.training


def golden_input() -> tuple[torch.Tensor, torch.Tensor]:
    """A fixed, seeded observation batch with a legal hand, and a mask allowing my half for every slot."""
    gen = torch.Generator().manual_seed(1234)
    g = OBS_DIM - 15
    obs = torch.zeros(3, OBS_DIM)
    ents = torch.rand(3, 8, 6, generator=gen)
    ents[..., 0] = torch.randint(1, 35, (3, 8), generator=gen).float()
    ents[..., 1] = torch.randint(0, 2, (3, 8), generator=gen).float()
    ents[..., 5] = 1.0
    obs[:, : 8 * 6] = ents.reshape(3, -1)
    obs[:, g : g + 10] = torch.rand(3, 10, generator=gen)
    obs[:, g + 10 : g + 15] = torch.tensor([1.0, 2.0, 5.0, 30.0, 6.0])
    mask = torch.zeros(3, N_ACTIONS, dtype=torch.bool)
    mask[:, 0] = True
    for slot in range(4):
        mask[:, 1 + slot * TILES + 17 * 18 : 1 + (slot + 1) * TILES] = True
    return obs, mask


def test_shipped_checkpoint_output_is_deterministic_for_a_fixed_observation(shipped_policy):
    obs, mask = golden_input()
    with torch.no_grad():
        gate, value, ctx = shipped_policy(obs, mask)
        tiles = shipped_policy.tile_logits(ctx, gate[:, 1:].argmax(1))
        first = shipped_policy.act(obs, mask, greedy=True)
        again = shipped_policy.act(obs, mask, greedy=True)

    fresh, _ = load_policy(SHIPPED_CHECKPOINT, torch.device("cpu"))
    with torch.no_grad():
        gate2, value2, _ = fresh(obs, mask)
        reloaded = fresh.act(obs, mask, greedy=True)

    assert gate.shape == (3, 5)
    assert tiles.shape == (3, TILES)
    assert torch.isfinite(gate).all()
    assert torch.isfinite(value).all()
    for a, b, c in zip(first, again, reloaded, strict=True):
        assert torch.equal(a, b)
        assert torch.equal(a, c)
    assert torch.equal(gate, gate2)
    assert torch.equal(value, value2)
    actions = first[0]
    assert mask[torch.arange(3), actions].all()
    # A trained tile head never prefers an illegal tile: its best tile is on my half of the arena.
    assert (tiles.argmax(1) // 18 >= 17).all()
