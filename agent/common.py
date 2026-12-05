"""Shared paths, checkpoint I/O, metrics logging and evaluation against the built-in bot."""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

# The module, not its names: `model.device` is looked up when called, so a test can replace it.
from agent import model
from sim.env import COLS, ROWS, TILES, CREnv

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from agent.model import DecodeTemps, Policy
    from sim.env import GameResult

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
CKPT = ROOT / "checkpoints"
METRICS = RUNS / "metrics.jsonl"
# Game seeds. Training only ever uses seeds from 20M up (PPO) and 50M up (imitation teacher games),
# so both ranges below are untouched by training. Per-epoch evaluation (and the shipped
# eval_baselines*.json) uses the validation range; the test range is used once, for a final check.
EVAL_SEED0 = 10_000_000  # validation seeds
TEST_SEED0 = 5_000_000  # test seeds: never used in training or in per-epoch evaluation

# Evaluation decoding: near-greedy play/wait (temperature 0.1); card and tile choice sharpened too.
EVAL_TEMPS: DecodeTemps = {"wait_temp": 0.1, "card_temp": 0.3, "tile_temp": 0.3}

# Architecture keys a checkpoint may set, with inclusive bounds; anything else is rejected.
CONFIG_INT_BOUNDS = {"d": (8, 1024), "layers": (1, 12), "heads": (1, 16), "ff": (8, 8192)}
ALLOWED_CONFIG_KEYS = frozenset({*CONFIG_INT_BOUNDS, "dropout"})
CHECKPOINT_SUFFIX = ".pt"
MAX_CHECKPOINT_BYTES = 64 * 1024 * 1024  # shipped checkpoints are 3.4 MB; refuse anything absurd


RUN_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")  # checkpoint folder names: no dots or slashes


class CheckpointError(ValueError):
    """Raised for a checkpoint that is missing, outside the repo, or malformed."""


# --------------------------------------------------------------------------- CLI argument types
def run_name(value: str) -> str:
    """Argparse type for --run: a plain folder name, so checkpoints cannot be written outside checkpoints/."""
    if not RUN_NAME_RE.fullmatch(value):
        raise argparse.ArgumentTypeError(f"run name must match {RUN_NAME_RE.pattern} (letters, digits, - and _)")
    return value


def positive_int(value: str) -> int:
    """Argparse type: an integer >= 1."""
    try:
        n = int(value)
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"expected an integer, got {value!r}") from e
    if n < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {n}")
    return n


def non_negative_int(value: str) -> int:
    """Argparse type: an integer >= 0."""
    try:
        n = int(value)
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"expected an integer, got {value!r}") from e
    if n < 0:
        raise argparse.ArgumentTypeError(f"must be >= 0, got {n}")
    return n


def non_negative_float(value: str) -> float:
    """Argparse type: a finite number >= 0."""
    try:
        x = float(value)
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"expected a number, got {value!r}") from e
    if not math.isfinite(x) or x < 0:
        raise argparse.ArgumentTypeError(f"must be a finite number >= 0, got {value}")
    return x


def positive_float(value: str) -> float:
    """Argparse type: a finite number > 0."""
    try:
        x = float(value)
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"expected a number, got {value!r}") from e
    if not math.isfinite(x) or x <= 0:
        raise argparse.ArgumentTypeError(f"must be a finite number > 0, got {value}")
    return x


def fraction(value: str) -> float:
    """Argparse type: a finite number in [0, 1]."""
    try:
        x = float(value)
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"expected a number, got {value!r}") from e
    if not 0.0 <= x <= 1.0:  # also false for NaN
        raise argparse.ArgumentTypeError(f"must be in [0, 1], got {value}")
    return x


def json_out_name(value: str) -> str:
    """Argparse type for result files: a plain *.json file name (they are always written under runs/)."""
    if Path(value).name != value or not value.endswith(".json") or value.startswith("."):
        raise argparse.ArgumentTypeError("must be a plain .json file name; results are always written under runs/")
    return value


def log_to_stdout() -> None:
    """Show this process's INFO log lines on stdout, bare; the command-line entry points call it first."""
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)


def run_dir(run: str) -> Path:
    """Return checkpoints/<run>, refusing names that would resolve outside checkpoints/."""
    path = CKPT / run_name(run)
    if not path.resolve().is_relative_to(CKPT.resolve()):  # e.g. checkpoints/<run> is a symlink elsewhere
        raise CheckpointError(f"run directory escapes {CKPT}: {run}")
    return path


def log_metrics(row: dict[str, Any]) -> None:
    """Append one JSON row (with a timestamp) to runs/metrics.jsonl."""
    RUNS.mkdir(exist_ok=True)
    row = {"ts": time.time(), **row}
    with METRICS.open("a") as f:
        f.write(json.dumps(row) + "\n")


def save_ckpt(policy: Policy, path: Path, meta: dict[str, Any]) -> None:
    """Save weights, the architecture config and metadata. Plain tensors and dicts only."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": policy.state_dict(), "config": dict(policy.config), "meta": meta}, path)


def resolve_checkpoint_path(path: str | Path, root: Path | None = None) -> Path:
    """Return an absolute path to a .pt file inside `root` (default: the repository), or raise CheckpointError."""
    root = root or ROOT
    p = Path(path)
    p = (p if p.is_absolute() else root / p).resolve()
    if p.suffix != CHECKPOINT_SUFFIX:
        raise CheckpointError(f"checkpoint must be a {CHECKPOINT_SUFFIX} file: {p.name}")
    if not p.is_relative_to(root.resolve()):
        raise CheckpointError(f"checkpoint must be inside the repository ({root}): {p}")
    if not p.is_file():
        raise CheckpointError(f"checkpoint not found: {p}")
    return p


def _check_int_fields(config: Mapping[str, object], name: str) -> None:
    """Every integer architecture key that is present must be a real int inside CONFIG_INT_BOUNDS."""
    for key, (lo, hi) in CONFIG_INT_BOUNDS.items():
        if key not in config:
            continue
        value = config[key]
        if isinstance(value, bool) or not isinstance(value, int) or not lo <= value <= hi:
            raise CheckpointError(f"{name}: config[{key!r}] must be an int in [{lo}, {hi}], got {value!r}")


def _check_dropout(config: Mapping[str, object], name: str) -> None:
    """Dropout, if set, must be a number in [0, 1); a bool is not accepted as a number."""
    if "dropout" not in config:
        return
    dropout = config["dropout"]
    if isinstance(dropout, bool) or not isinstance(dropout, (int, float)) or not 0 <= dropout < 1:
        raise CheckpointError(f"{name}: config['dropout'] must be a number in [0, 1), got {dropout!r}")


def validate_config(config: object, name: str = "checkpoint") -> dict[str, Any]:
    """Check an architecture config before it reaches the model constructor; raise CheckpointError.

    Keys must come from the allow-list, integers must be real ints inside CONFIG_INT_BOUNDS,
    `d` must divide evenly into `heads`, dropout must be a finite number in [0, 1), and the model
    it describes must stay under the 10M-parameter budget. The parameter count is taken on
    PyTorch's "meta" device, so an oversized config is refused without allocating any memory.
    """
    if not isinstance(config, dict):
        raise CheckpointError(f"{name}: config must be a dict, got {type(config).__name__}")
    unknown = sorted(str(k) for k in set(config) - ALLOWED_CONFIG_KEYS)
    if unknown:
        raise CheckpointError(f"{name}: unexpected config keys {unknown}")
    _check_int_fields(config, name)
    _check_dropout(config, name)
    d = config.get("d", model.DEFAULT_CONFIG["d"])
    heads = config.get("heads", model.DEFAULT_CONFIG["heads"])
    if d % heads:
        raise CheckpointError(f"{name}: config 'd' ({d}) must be divisible by 'heads' ({heads})")
    with torch.device("meta"):
        n_params = model.param_count(model.Policy(**config))
    if n_params >= model.PARAM_LIMIT:
        raise CheckpointError(f"{name}: config describes {n_params:,} parameters (limit {model.PARAM_LIMIT:,})")
    return dict(config)


def load_checkpoint(path: str | Path) -> dict[str, Any]:
    """Load a checkpoint safely.

    `weights_only=True` makes torch refuse anything but tensors and plain containers, so a
    tampered .pt file cannot run code on load (pickle deserialization). Oversized files are refused
    before loading, the state dict must map names to tensors, and the config is validated
    (validate_config) before it is passed to the model constructor.
    """
    p = resolve_checkpoint_path(path)
    if p.stat().st_size > MAX_CHECKPOINT_BYTES:
        raise CheckpointError(f"{p.name}: {p.stat().st_size:,} bytes is over the {MAX_CHECKPOINT_BYTES:,}-byte limit")
    ck: object = torch.load(p, map_location="cpu", weights_only=True)
    if not isinstance(ck, dict) or not isinstance(ck.get("model"), dict):
        raise CheckpointError(f"{p.name}: expected a dict with a 'model' state dict")
    if not all(isinstance(k, str) and isinstance(v, torch.Tensor) for k, v in ck["model"].items()):
        raise CheckpointError(f"{p.name}: 'model' must map parameter names to tensors")
    if not isinstance(ck.get("meta", {}), dict):
        raise CheckpointError(f"{p.name}: 'meta' must be a dict")
    ck["config"] = validate_config(ck.get("config", {}), p.name)
    return ck


def load_policy(path: str | Path, dev: torch.device | None = None) -> tuple[Policy, dict[str, Any]]:
    """Build a Policy from a checkpoint; returns (policy in eval mode on `dev`, metadata)."""
    dev = dev or model.device()
    ck = load_checkpoint(path)
    p = model.Policy(**ck.get("config", {}))
    try:
        p.load_state_dict(ck["model"])
    except RuntimeError as e:  # missing / unexpected / wrongly shaped tensors
        raise CheckpointError(f"{Path(path).name}: weights do not match the model ({str(e).splitlines()[0]})") from e
    return p.to(dev).eval(), ck.get("meta", {})


def wilson(wins: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a win rate (95% by default); (0, 0) when n == 0."""
    if n == 0:
        return (0.0, 0.0)
    p = wins / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def summarize_results(results: Sequence[GameResult]) -> dict[str, float]:
    """Win/loss/draw rates and mean crowns from a list of finished-game infos."""
    n = len(results)
    if n == 0:
        raise ValueError("no finished games to summarize")
    wins = sum(r["winner"] == "player" for r in results)
    losses = sum(r["winner"] == "enemy" for r in results)
    return {
        "win_rate": wins / n,
        "loss_rate": losses / n,
        "draw_rate": (n - wins - losses) / n,
        "crowns_for": float(np.mean([r["crowns"][0] for r in results])),
        "crowns_against": float(np.mean([r["crowns"][1] for r in results])),
    }


@dataclass(frozen=True)
class Opposition:
    """Who the evaluated policy plays against: the built-in bot, or `policy` when one is given."""

    deck: str = "default"  # the enemy's deck, as sim/server.ts names it
    policy: Policy | None = None


def _numpy_actions(policy: Policy, obs: np.ndarray, mask: np.ndarray, temps: DecodeTemps) -> np.ndarray:
    """One sampled action per env as an int64 array, for observations given as numpy arrays."""
    dev = next(policy.parameters()).device
    actions, _, _ = policy.act(torch.from_numpy(obs).to(dev), torch.from_numpy(mask).to(dev), **temps)
    return actions.cpu().numpy()


@torch.no_grad()
def evaluate(
    policy: Policy,
    n_games: int = 200,
    workers: int = 8,
    *,
    seed0: int = EVAL_SEED0,
    temps: DecodeTemps | None = None,
    versus: Opposition | None = None,
) -> dict[str, Any]:
    """Play n_games (one per env, seeds seed0, seed0+1, ...) against the built-in bot or `versus.policy`.

    Returns win/loss/draw rates, mean crowns, cards per game and a [32][18] placement heatmap.
    The policy is put in eval mode for the games and returned to training mode if it was in it.
    """
    temps = temps or EVAL_TEMPS
    versus = versus or Opposition()
    was_training = policy.training
    policy.eval()
    heat = np.zeros((ROWS, COLS), dtype=np.int64)
    finished: list[GameResult | None] = [None] * n_games
    enemy = "policy" if versus.policy is not None else "bot"
    with CREnv(n_games, workers, enemy_deck=versus.deck, enemy=enemy) as env:
        obs, mask = env.reset(seeds=[seed0 + i for i in range(n_games)])
        active = np.ones(n_games, dtype=bool)
        while active.any():
            a = _numpy_actions(policy, obs, mask, temps)
            ea = None
            if versus.policy is not None:
                ea = _numpy_actions(versus.policy, env.enemy_obs, env.enemy_mask, temps)
            obs, mask, _, done, infos = env.step(a, ea)
            for i in np.flatnonzero(active & env.played):
                t = (a[i] - 1) % TILES
                heat[t // COLS, t % COLS] += 1
            for i in np.flatnonzero(active & done):
                finished[i] = infos[i]
                active[i] = False
    if was_training:
        policy.train()
    results = [r for r in finished if r is not None]  # every game: the loop ends when none is active
    return {
        **summarize_results(results),
        "cards_per_game": float(np.mean([r["cards_played"] for r in results])),
        "heatmap": heat.tolist(),
    }
