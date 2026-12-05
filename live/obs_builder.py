"""Build the exact same observation + legal mask the simulator produces, from perceived state.

Perceived state (all in the player's frame, tile units, y=0 = enemy back line):
    elixir: float 0..10
    hand: [card_id x4]  (None if unknown)
    next_card: card_id or None
    time: seconds since battle start
    towers: {"my": [L, R, K], "enemy": [L, R, K]}  hp fractions, 0 = destroyed
    units: [{"card": card_id, "side": "my"|"enemy", "x": float, "y": float, "hp": 0..1}]
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, SupportsFloat, TypedDict, cast

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import numpy.typing as npt


class CardMeta(TypedDict):
    """One card's entry in config/cards.json."""

    cost: int  # elixir
    kind: str  # "troop", "building" or "spell"; spells may be cast anywhere on the arena
    name: str  # display name


class CleanUnit(TypedDict):
    """A troop or building on the arena, in the player's frame (tile units, hp as a 0..1 fraction)."""

    card: str
    side: str  # "my" or "enemy"
    x: float
    y: float
    hp: float


class CleanState(TypedDict):
    """A perceived state after sanitize_state: every field present, typed and inside its legal range."""

    elixir: float
    time: float
    towers: dict[str, list[float]]
    hand: list[str | None]
    next_card: str | None
    units: list[CleanUnit]


ROOT = Path(__file__).resolve().parent.parent
_meta = json.loads((ROOT / "config" / "cards.json").read_text(encoding="utf-8"))
CARD_IDS: list[str] = _meta["card_ids"]
CARD_META: dict[str, CardMeta] = _meta["card_meta"]
CARD_INDEX = {c: i + 1 for i, c in enumerate(CARD_IDS)}
PRINCESS_ID, KING_ID = len(CARD_IDS) + 1, len(CARD_IDS) + 2

COLS, ROWS, TILES, SLOTS = 18, 32, 576, 4
MAX_ENTITIES, ENT_FEATS, GLOBAL_FEATS = 64, 6, 15
OBS_DIM = MAX_ENTITIES * ENT_FEATS + GLOBAL_FEATS
N_ACTIONS = 1 + SLOTS * TILES
G = MAX_ENTITIES * ENT_FEATS

TOWER_POS = {  # player frame: my towers at the bottom
    "my": [(3.5, 25.5), (14.5, 25.5), (9.0, 29.5)],
    "enemy": [(3.5, 6.5), (14.5, 6.5), (9.0, 2.5)],
}
SIDES = ("my", "enemy")
# Tower lists are ordered [left princess, right princess, king] everywhere.
N_TOWERS = 3
KING_TOWER = 2

# Game rules mirrored from the simulator (seconds / elixir units).
MAX_ELIXIR = 10.0
MATCH_SECONDS = 300.0
OVERTIME_START_S = 180.0
DOUBLE_ELIXIR_S = 120.0
TRIPLE_ELIXIR_S = 240.0
MAX_ELIXIR_MULT = 3
RIVER_Y = 16.0
KING_EXCLUSION_RADIUS = 4.5
PRINCESS_EXCLUSION_RADIUS = 3.0
COST_TOLERANCE = 1e-4


def elixir_mult(t: float) -> int:
    """Elixir generation multiplier at match time t (1x, then 2x, then 3x)."""
    if t >= TRIPLE_ELIXIR_S:
        return 3
    if t >= DOUBLE_ELIXIR_S:
        return 2
    return 1


def _finite(v: object, lo: float, hi: float, default: float) -> float:
    """Coerce a perceived number to a finite float in [lo, hi]; screen reading can return junk."""
    try:
        # float() is the check: whatever it rejects (None, lists, non-numeric text) becomes `default`.
        f = float(cast("SupportsFloat", v))
    except (TypeError, ValueError):
        return default
    if not math.isfinite(f):
        return default
    return min(max(f, lo), hi)


MAX_UNITS_IN = 256  # perceived units looked at per frame (only MAX_ENTITIES reach the observation)


def _seq(v: object) -> list[object]:
    """`v` as a list if it is a list or tuple, else empty (a string is not a sequence of readings)."""
    return list(v) if isinstance(v, (list, tuple)) else []


def _card(v: object) -> str | None:
    """A known card id, or None (also for unhashable or non-string junk)."""
    return v if isinstance(v, str) and v in CARD_INDEX else None


def _clean_unit(u: object) -> CleanUnit | None:
    """A perceived unit with clamped numbers, or None if it is malformed or names an unknown card or side."""
    if not isinstance(u, dict) or _card(u.get("card")) is None or u.get("side") not in SIDES:
        return None
    return {
        "card": u["card"],
        "side": u["side"],
        "x": _finite(u.get("x"), 0.0, COLS, COLS / 2),
        "y": _finite(u.get("y"), 0.0, ROWS, ROWS / 2),
        "hp": _finite(u.get("hp", 1.0), 0.0, 1.0, 1.0),
    }


def sanitize_state(p: object) -> CleanState:
    """Validate and clamp a perceived state before it reaches the policy.

    Perception reads pixels, so every field is treated as untrusted: containers must have the
    expected type, numbers are clamped to their legal range, unknown or malformed card ids and
    sides are dropped, the unit list is capped, and missing towers count as destroyed.
    """
    raw = p if isinstance(p, dict) else {}
    raw_towers = raw.get("towers")
    towers = raw_towers if isinstance(raw_towers, dict) else {}
    clean_towers = {}
    for side in SIDES:
        hp = _seq(towers.get(side))[:N_TOWERS]
        hp += [0.0] * (N_TOWERS - len(hp))
        clean_towers[side] = [_finite(h, 0.0, 1.0, 0.0) for h in hp]
    hand = _seq(raw.get("hand"))[:SLOTS]
    hand += [None] * (SLOTS - len(hand))
    units = [c for c in map(_clean_unit, _seq(raw.get("units"))[:MAX_UNITS_IN]) if c is not None]
    return {
        "elixir": _finite(raw.get("elixir"), 0.0, MAX_ELIXIR, 0.0),
        "time": _finite(raw.get("time", 0.0), 0.0, MATCH_SECONDS, 0.0),
        "towers": clean_towers,
        "hand": [_card(c) for c in hand],
        "next_card": _card(raw.get("next_card")),
        "units": units,
    }


def _entities(state: CleanState) -> list[tuple[int, int, float, float, float]]:
    """Standing towers, then units, as (type id, side, x, y, hp) with side 0 = mine, 1 = enemy."""
    ents: list[tuple[int, int, float, float, float]] = []
    for side_name in SIDES:
        side = 0 if side_name == "my" else 1
        for k, hp in enumerate(state["towers"][side_name]):
            if hp > 0:
                x, y = TOWER_POS[side_name][k]
                ents.append((KING_ID if k == KING_TOWER else PRINCESS_ID, side, x, y, hp))
    ents.extend((CARD_INDEX[u["card"]], 0 if u["side"] == "my" else 1, u["x"], u["y"], u["hp"]) for u in state["units"])
    return ents


def _write_globals(obs: npt.NDArray[np.float32], state: CleanState) -> None:
    """Fill the 15 global features after the entity block: elixir, clock, tower hp, hand and next card."""
    t = state["time"]
    obs[G] = state["elixir"] / MAX_ELIXIR
    obs[G + 1] = t / MATCH_SECONDS
    obs[G + 2] = 1.0 if t >= OVERTIME_START_S else 0.0
    obs[G + 3] = elixir_mult(t) / MAX_ELIXIR_MULT
    obs[G + 4 : G + 7] = state["towers"]["my"]
    obs[G + 7 : G + 10] = state["towers"]["enemy"]
    for k, card in enumerate(state["hand"]):
        obs[G + 10 + k] = CARD_INDEX.get(card, 0) if card else 0
    obs[G + 14] = CARD_INDEX.get(state["next_card"] or "", 0)


def build_obs(p: Mapping[str, object]) -> npt.NDArray[np.float32]:
    """Encode a perceived state as the simulator's 399-float observation (see module docstring).

    The state is sanitised first, so junk from screen reading cannot produce an out-of-range feature.
    """
    state = sanitize_state(p)
    obs = np.zeros(OBS_DIM, dtype=np.float32)
    for i, (t, s, x, y, hp) in enumerate(_entities(state)[:MAX_ENTITIES]):
        obs[i * ENT_FEATS : (i + 1) * ENT_FEATS] = (t, s, x / COLS, y / ROWS, hp, 1)
    _write_globals(obs, state)
    return obs


def _near_enemy_tower(x: float, y: float, enemy_alive: Sequence[bool]) -> bool:
    """Whether tile point (x, y) is inside the no-deploy radius of an enemy tower that still stands."""
    for k, (tx, ty) in enumerate(TOWER_POS["enemy"]):
        radius = KING_EXCLUSION_RADIUS if k == KING_TOWER else PRINCESS_EXCLUSION_RADIUS
        if enemy_alive[k] and np.hypot(tx - x, ty - y) < radius:
            return True
    return False


def troop_grid(enemy_alive: Sequence[bool]) -> npt.NDArray[np.bool_]:
    """Tiles (ROWS x COLS) where the player may deploy a troop.

    Replicates canDeployTroopAt + nearEnemyTower from the sim: my own half always, and the enemy
    half only in a lane whose princess tower has fallen, away from the towers still standing.
    `enemy_alive` is [left princess, right princess, king].
    """
    g = np.zeros((ROWS, COLS), dtype=bool)
    open_left, open_right = not enemy_alive[0], not enemy_alive[1]
    for row in range(ROWS):
        y = row + 0.5
        if abs(y - RIVER_Y) < 1:
            continue  # river
        for col in range(COLS):
            x = col + 0.5
            if y > RIVER_Y:
                g[row, col] = True
                continue
            if not (open_left if x < COLS / 2 else open_right):
                continue
            g[row, col] = not _near_enemy_tower(x, y, enemy_alive)
    return g


def build_mask(obs: npt.NDArray[np.float32]) -> npt.NDArray[np.bool_]:
    """Legal-action mask from an observation vector (same as the server's)."""
    m = np.zeros(N_ACTIONS, dtype=bool)
    m[0] = True
    elixir = obs[G] * MAX_ELIXIR
    alive = [bool(obs[G + 7 + k] > 0) for k in range(N_TOWERS)]
    tg = troop_grid(alive).reshape(-1)
    for s in range(SLOTS):
        idx = int(obs[G + 10 + s])
        if idx < 1 or idx > len(CARD_IDS):
            continue
        meta = CARD_META[CARD_IDS[idx - 1]]
        if meta["cost"] > elixir + COST_TOLERANCE:
            continue
        m[1 + s * TILES : 1 + (s + 1) * TILES] = True if meta["kind"] == "spell" else tg
    return m


class DeckTracker:
    """Infers the next card from the 8-card deck and the cycle (played card -> back of queue)."""

    def __init__(self, deck: list[str]) -> None:
        self.deck = list(deck)
        self.hand: list[str | None] = [None] * SLOTS
        self.queue: list[str] = []  # cards not in hand, next one to be drawn first

    def update(self, hand: Sequence[str | None]) -> str | None:
        """Record the current hand; returns the predicted next card (None until the cycle is known).

        A hand with an unrecognised slot (None) is ignored, so one bad template match cannot
        scramble the queue.
        """
        if None not in hand:
            if self.hand == [None] * SLOTS or not self.queue:
                self.queue = [c for c in self.deck if c not in hand]
            else:
                self._cycle(hand)
            self.hand = list(hand)
        return self.queue[0] if self.queue else None

    def _cycle(self, hand: Sequence[str | None]) -> None:
        """For each slot whose card changed: the new card left the queue, the played one joins its back."""
        for old, new in zip(self.hand, hand, strict=True):
            if old and new and old != new:
                if new in self.queue:
                    self.queue.remove(new)
                if old not in self.queue:
                    self.queue.append(old)
