"""From a perceived frame to one decision: policy inference, the hand-written tap guards, the log row.

Split out of live/play.py so the loop there only sequences stages. Nothing here keeps state between
frames; the only side effects are in `commit_action` (one extra capture and up to two taps).

Actions use the simulator's encoding: 0 = wait, otherwise 1 + slot * TILES + row * COLS + col.
Tile coordinates are in the player frame (row 0 at the enemy king, my side at the bottom).
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, TypedDict

import torch

from agent.common import EVAL_TEMPS
from live.obs_builder import CARD_META, COLS, TILES, build_mask, build_obs
from live.perception import Perception, ScreenState, read_elixir

if TYPE_CHECKING:
    import argparse
    from collections.abc import Callable

    import numpy as np
    import numpy.typing as npt

    from agent.model import Policy
    from live.calibrate import Calibration
    from live.device import Capture, Tapper

    Probs = npt.NDArray[np.floating]  # probabilities; float32 from the policy, any float width accepted
    # (fresh frame, hand slot, card) -> why the planned tap is no longer safe, or None if it still is.
    StillValid = Callable[[np.ndarray, int, str], str | None]

MY_HALF_ROW = 16.5  # tile rows below this (larger y) are my side of the river
# --reserve is ignored in an emergency: an enemy this deep, this many enemies on my side, or elixir this full.
EMERGENCY_ROW, EMERGENCY_ENEMIES, EMERGENCY_ELIXIR = 21.0, 4, 9.5
ELIXIR_READ_TOLERANCE = 0.05  # the bar reader may come in this far under the true amount

# phone-deck card -> the training-deck card the policy should be shown in its place
HAND_ALIAS = {"minions": "baby-dragon"}


class LatencyMs(TypedDict):
    """Per-stage wall-clock milliseconds of one loop iteration."""

    capture: float
    perceive: float
    model: float
    act: float
    total: float


class LogRow(TypedDict):
    """One line of runs/live.jsonl; the dashboard reads these keys."""

    ts: float  # unix time the row was built
    battle_t: float  # seconds since the battle clock was last reset
    action: int
    card: str | None
    tile: list[int] | None  # [col, row] of the chosen tile, None for "wait"
    p_play: float
    tile_conf: float
    elixir: float
    hand: list[str | None]
    units: int
    tapped: bool
    dry_run: bool
    skip: str | None  # why a chosen play was not tapped
    enemy_my_half: int
    enemy_deepest_row: float
    in_battle: bool
    screen: str
    latency_ms: LatencyMs


def action_tile(action: int) -> tuple[int, int]:
    """(col, row) of the tile a play action (> 0) targets."""
    tile = (action - 1) % TILES
    return tile % COLS, tile // COLS


def infer_action(policy: Policy, p: Perception) -> tuple[int, Probs, float, torch.Tensor, torch.Tensor]:
    """Run the policy on a perceived state.

    Cards the policy never trained on are shown to it as their HAND_ALIAS stand-in, unless that
    stand-in is itself in hand. The legality mask is built from the un-aliased hand, so costs and
    empty slots are the real ones.

    Returns:
        (action, decision probabilities [wait, slot 1-4], tile confidence, obs [1, OBS_DIM],
        mask [1, N_ACTIONS]); the two tensors are kept for drawing the placement map.
    """
    mask = build_mask(build_obs(p))
    seen = {c for c in p["hand"] if c}
    alias = {k: v for k, v in HAND_ALIAS.items() if v not in seen}
    obs = build_obs(
        dict(
            p,
            hand=[alias.get(c, c) if c else c for c in p["hand"]],
            next_card=alias.get(p["next_card"], p["next_card"]) if p["next_card"] else None,
        )
    )
    obs_t, mask_t = torch.from_numpy(obs)[None], torch.from_numpy(mask)[None]
    a_t, q, c = policy.act(
        obs_t,
        mask_t,
        wait_temp=EVAL_TEMPS["wait_temp"],
        card_temp=EVAL_TEMPS["card_temp"],
        tile_temp=EVAL_TEMPS["tile_temp"],
    )
    return int(a_t[0]), q[0].numpy(), float(c[0]), obs_t, mask_t


def enemy_pressure(p: Perception) -> tuple[int, float]:
    """(enemy units on my half, the deepest tile row any of them has reached; 0.0 if none)."""
    rows = [u["y"] for u in p["units"] if u["side"] == "enemy" and u["y"] > MY_HALF_ROW]
    return len(rows), max(rows, default=0.0)


def _guard_reason(card: str, p: Perception, a: argparse.Namespace, *, paused: bool, idle_s: float) -> str | None:
    """Why the play is held back before the device is even touched, or None to go ahead.

    `idle_s` is the time since the previous committed play.
    """
    n_enemy_my_half, deepest_enemy = enemy_pressure(p)
    emergency = (
        deepest_enemy >= EMERGENCY_ROW or n_enemy_my_half >= EMERGENCY_ENEMIES or p["elixir"] >= EMERGENCY_ELIXIR
    )
    if a.reserve > 0 and not emergency and p["elixir"] - CARD_META[card]["cost"] < a.reserve:
        return f"keeping {a.reserve:g} elixir in reserve"
    if idle_s < a.min_interval:
        return "min-interval"
    if paused:
        return "paused"
    return None


def _stale_reason(
    fresh: np.ndarray, slot: int, card: str, cal0: Calibration, still_valid: StillValid | None
) -> str | None:
    """Why the decision no longer holds on the frame grabbed just before tapping, or None."""
    elixir = read_elixir(fresh, cal0.for_image(fresh))
    changed = still_valid(fresh, slot, card) if still_valid else None
    cost = CARD_META[card]["cost"]
    if elixir + ELIXIR_READ_TOLERANCE < cost:
        return f"elixir {elixir:.1f} < {cost}"
    return changed or None


def _tap_card_then_tile(slot: int, tile: int, cal0: Calibration, tapper: Tapper, tap_gap: float) -> None:
    """Tap the hand slot, wait `tap_gap` seconds, tap the tile centre (device pixels)."""
    sx, sy = cal0.to_device(*cal0.hand[slot])
    tx, ty = cal0.to_device(*cal0.tile_center_px(tile % COLS, tile // COLS))
    tapper.tap(sx, sy)
    time.sleep(tap_gap)
    tapper.tap(tx, ty)


# The nine-argument positional form (including the `paused` flag) is the one tests/test_live_play.py
# and tests/test_live_session.py call, so it is kept as it is.
def commit_action(  # noqa: PLR0913, PLR0917
    action: int,
    p: Perception,
    a: argparse.Namespace,
    paused: bool,  # noqa: FBT001
    last_action_t: float,
    cap: Capture,
    cal0: Calibration,
    tapper: Tapper | None,
    still_valid: StillValid | None = None,
) -> tuple[bool, str | None, str | None, int, float]:
    """Apply the reserve / interval / pause guards, then tap card and tile unless this is a dry run.

    Just before tapping, a fresh frame is checked again: enough elixir, and (via `still_valid`) the
    battle still on screen with the chosen card still in its slot. Any change cancels the tap.
    `cap` is only read when a tap is actually about to happen (not in dry-run, i.e. `tapper` set).

    Args:
        action: The policy's action; 0 (wait) returns at once.
        p: Perceived state the action was chosen on.
        a: CLI options (reserve, min_interval, dry_run, tap_gap).
        paused: Tapping is paused from the window (p key).
        last_action_t: Unix time of the previous committed play, for --min-interval.
        cap: Source of the fresh frame for the re-check.
        cal0: Calibration at the device's native resolution, for tap coordinates.
        tapper: Sends the taps; None in dry-run.
        still_valid: Extra re-check on the fresh frame; returns the reason the tap must be cancelled.

    Returns:
        (tapped, skip reason, card, enemies on my half, deepest enemy row). The card is None for wait.
    """
    n_enemy_my_half, deepest_enemy = enemy_pressure(p)
    if action <= 0:
        return False, None, None, n_enemy_my_half, deepest_enemy

    slot, tile = (action - 1) // TILES, (action - 1) % TILES
    card = p["hand"][slot]
    if card is None:  # the mask never offers an unread slot; refuse rather than tap blind
        return False, "hand slot not read", None, n_enemy_my_half, deepest_enemy
    skip_reason = _guard_reason(card, p, a, paused=paused, idle_s=time.time() - last_action_t)
    tapped = False
    if skip_reason is None and not a.dry_run and tapper is not None:
        skip_reason = _stale_reason(cap.grab(), slot, card, cal0, still_valid)
        if skip_reason is None:
            _tap_card_then_tile(slot, tile, cal0, tapper, a.tap_gap)
            tapped = True
    return tapped, skip_reason, card, n_enemy_my_half, deepest_enemy


def _screen_name(scr: ScreenState, *, in_battle: bool) -> str:
    """Human-readable screen label for the log and the dashboard."""
    if in_battle:
        return "battle"
    if scr["dialog"]:
        return "dialog"
    return "arena, no cards" if scr["arena"] else "not in a battle"


# One keyword per logged field keeps the call in LiveSession.step readable; tests/test_live_play.py
# builds a row with exactly these keywords.
def build_log_row(  # noqa: PLR0913
    p: Perception,
    *,
    action: int,
    card: str | None,
    probs: Probs,
    conf: float,
    tapped: bool,
    dry_run: bool,
    skip_reason: str | None,
    n_enemy_my_half: int,
    deepest_enemy: float,
    in_battle: bool,
    scr: ScreenState,
    timings: tuple[float, float, float, float, float],
) -> LogRow:
    """Build one runs/live.jsonl decision record.

    `timings` are perf_counter readings in seconds: loop start, after capture, after perception,
    after the model, and after acting; they are logged as per-stage milliseconds.
    """
    t0, t_cap, t_per, t_model, t_end = timings
    return {
        "ts": time.time(),
        "battle_t": round(p["time"], 2),
        "action": action,
        "card": card,
        "tile": list(action_tile(action)) if action else None,
        "p_play": float(1 - probs[0]),
        "tile_conf": conf,
        "elixir": p["elixir"],
        "hand": p["hand"],
        "units": len(p["units"]),
        "tapped": tapped,
        "dry_run": dry_run,
        "skip": skip_reason,
        "enemy_my_half": n_enemy_my_half,
        "enemy_deepest_row": round(deepest_enemy, 1),
        "in_battle": in_battle,
        "screen": _screen_name(scr, in_battle=in_battle),
        "latency_ms": {
            "capture": (t_cap - t0) * 1000,
            "perceive": (t_per - t_cap) * 1000,
            "model": (t_model - t_per) * 1000,
            "act": (t_end - t_model) * 1000,
            "total": (t_end - t0) * 1000,
        },
    }


# `have_obs` stays positional: tests/test_live_play.py calls show_slot(action, probs, True).
def show_slot(action: int, probs: Probs, have_obs: bool) -> int | None:  # noqa: FBT001
    """Hand slot whose placement map to show: the played card, else the likeliest card, else none.

    `have_obs` is False when the policy did not run this frame (then `probs` is only a placeholder).
    """
    if action > 0:
        return (action - 1) // TILES
    if have_obs and float(probs[1:].max()) > 0:
        return int(probs[1:].argmax())
    return None
