"""Real screen -> the same perceived state the simulator exposes.

  elixir : purple pixels along the calibrated bar -> 0..10
  hand   : template match of the 4 slot crops against templates/hand/<card_id>/*.png
  units  : enemy troops from their crimson level badges (positions only, see detect_badges)
  towers : rough HP from the width of the coloured health bar above each tower

Everything here is hand-written image processing: no learned detector and no model weights are
loaded, so perception cannot deserialise untrusted files. The policy is trained from random init
in the simulator.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import TYPE_CHECKING, NotRequired, TypedDict

import cv2
import numpy as np

from live.calibrate import COLS, ROWS, Calibration
from live.obs_builder import KING_TOWER, N_TOWERS, TOWER_POS, DeckTracker

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy.typing as npt

    from live.device import Frame

ROOT = Path(__file__).resolve().parent.parent
TEMPLATES = ROOT / "templates" / "hand"
TPL_SIZE = (64, 80)

N_HAND_SLOTS = 4
# Elixir-purple hue band (OpenCV hue, 0..179); shared by the elixir reader and the HUD check.
ELIXIR_HUE_LO, ELIXIR_HUE_HI = 125, 170
# Tile row sampled for river water by screen_state (the river spans rows 15..17).
RIVER_ROW = 16.75
# A princess tower counts as destroyed once its roof colour stays below this fraction for
# ROOF_GONE_HOLD_S seconds (a single bad frame, e.g. a spell effect, must not kill it).
ROOF_GONE_FRAC = {"my": 0.05, "enemy": 0.02}
ROOF_GONE_HOLD_S = 1.5
# Enemy troops come from their level badges: cap on reported troops, and the "bunched" test that
# decides whether a badge is reported as a spell-worthy troop (see Perceiver.__call__).
MAX_BADGE_UNITS = 40
BUNCH_RADIUS_TILES = 2.5
BUNCH_MIN_NEIGHBOURS = 4

# Colour thresholds below are OpenCV HSV: hue 0..179, saturation and value 0..255. A hue band is
# (lo, hi) inclusive; one with lo > hi wraps through red (179 -> 0). All were measured on real
# 1080x2460 battle frames.

# Elixir bar: a sample counts as filled when it is purple and at least this saturated and bright;
# the fill ends at the last point where more than ELIXIR_FILLED_FRAC of a short window is filled.
ELIXIR_MIN_SAT = 70
ELIXIR_MIN_VAL = 90
ELIXIR_SMOOTH_SAMPLES = 5
ELIXIR_FILLED_FRAC = 0.5
# The empty part of the bar is a dark, saturated blue track (saturation above, value below).
ELIXIR_TRACK_HUE = (100, 120)
ELIXIR_TRACK_SAT_ABOVE = 180
ELIXIR_TRACK_VAL_BELOW = 190

# Princess-tower health bar: blue for us, red for the enemy, strongly coloured in both cases.
MY_BAR_HUE = (95, 125)
ENEMY_BAR_HUE = (170, 8)
TOWER_BAR_SAT_ABOVE = 110
TOWER_BAR_VAL_ABOVE = 110
# The crop must be at least this big to judge, a column is "bar" when over this fraction of it is
# bar-coloured, and a real bar has a few such columns, starts at the left edge and has no big holes.
TOWER_BAR_MIN_H_PX = 4
TOWER_BAR_MIN_W_PX = 20
TOWER_BAR_COLUMN_FRAC = 0.4
TOWER_BAR_MIN_COLUMNS = 3
TOWER_BAR_MAX_LEFT_GAP_FRAC = 0.08
TOWER_BAR_MAX_HOLES_FRAC = 0.15

# Princess-tower roof tiles (blue for us, red for the enemy); rubble has neither.
MY_ROOF_HUE = (100, 118)
ENEMY_ROOF_HUE = (165, 6)
ROOF_SAT_ABOVE = 120
ROOF_VAL_ABOVE = 100

# screen_state: river water colour, the white tutorial speech bubble, and the fraction of sampled
# pixels that must match before each flag is raised.
RIVER_HUE = (88, 105)
RIVER_SAT_ABOVE = 150
RIVER_VAL_ABOVE = 150
BUBBLE_SAT_BELOW = 35
BUBBLE_VAL_ABOVE = 225
ARENA_MIN_WATER_FRAC = 0.8
HUD_MIN_BAR_FRAC = 0.8
DIALOG_MIN_BUBBLE_FRAC = 0.7
DIALOG_MIN_WATER_FRAC = 0.3  # the tutorial intro zooms out, so only part of the river lines up

# Troop level badges: crimson for the enemy, blue for us.
ENEMY_BADGE_HUE = (166, 3)
MY_BADGE_HUE = (100, 116)
BADGE_MIN_SAT = 150
ENEMY_BADGE_MIN_VAL = 150
MY_BADGE_MIN_VAL = 170
# A badge is about 0.55 tile wide; accept blobs this many tiles high, filled to at least
# BADGE_MIN_FILL of the smallest accepted square.
BADGE_MIN_TILES, BADGE_MAX_TILES = 0.36, 0.80
BADGE_MIN_FILL = 0.45
BADGE_ABOVE_FEET_TILES = 1.3  # the badge floats this far above where the troop stands
ARENA_EDGE_MARGIN_TILES = 0.5  # troops are never reported closer than this to the top or bottom edge


class Unit(TypedDict):
    """A troop seen on the arena. Position is in tiles (player's frame), ``box`` in frame pixels."""

    card: str  # a stand-in card id: badges give a position, not the troop type
    side: str  # "my" or "enemy"
    x: float
    y: float
    hp: float
    conf: float
    box: list[float]  # x0, y0, x1, y1 of the badge
    label: NotRequired[str]  # set on units that came from badge detection via enemy_units


class Perception(TypedDict):
    """What Perceiver reads from one frame."""

    elixir: float  # 0..10
    hand: list[str | None]  # card id per slot, None where no template matched
    hand_scores: list[float]
    next_card: str | None
    time: float  # seconds since reset_clock
    towers: dict[str, list[float]]  # side -> hp fractions [left princess, right princess, king]
    units: list[Unit]
    perceive_ms: float
    cal: Calibration  # rescaled to this frame's resolution
    hsv: Frame  # the frame in HSV, for further colour checks without converting again


class ScreenState(TypedDict):
    """Which screen a frame shows; the three fractions are the evidence behind the three flags."""

    arena: bool
    hud: bool
    dialog: bool
    water: float
    bar: float
    bubble: float


def _in_hue_band(hue: npt.NDArray[np.integer], band: tuple[int, int]) -> npt.NDArray[np.bool_]:
    """Mask of hues inside an inclusive (lo, hi) band; lo > hi means the band wraps through red."""
    lo, hi = band
    return (hue >= lo) | (hue <= hi) if lo > hi else (hue >= lo) & (hue <= hi)


# ------------------------------------------------------------------ elixir
def to_hsv(img: Frame) -> Frame:
    """HSV copy of a BGR frame; Perceiver converts each frame once and shares it."""
    return np.asarray(cv2.cvtColor(img, cv2.COLOR_BGR2HSV), dtype=np.uint8)


def read_elixir(img: Frame, cal: Calibration, n: int = 200, hsv: Frame | None = None) -> float:
    """Elixir (0..10, one decimal) from the fraction of the bar, from the left, that is purple.

    Samples ``n`` points along the calibrated bar. Pass ``hsv`` if the frame is already converted.
    """
    (x0, y0), (x1, y1) = cal.elixir
    xs = np.linspace(x0, x1, n).astype(int).clip(0, img.shape[1] - 1)
    ys = np.linspace(y0, y1, n).astype(int).clip(0, img.shape[0] - 1)
    # sample a 3-px tall strip for robustness against the segment dividers
    hsv = to_hsv(img) if hsv is None else hsv
    filled = np.zeros(n, dtype=bool)
    for dy in (-2, 0, 2):
        px = hsv[(ys + dy).clip(0, img.shape[0] - 1), xs]
        h, s, v = px[:, 0].astype(int), px[:, 1].astype(int), px[:, 2].astype(int)
        filled |= (h >= ELIXIR_HUE_LO) & (h <= ELIXIR_HUE_HI) & (s >= ELIXIR_MIN_SAT) & (v >= ELIXIR_MIN_VAL)
    # the bar fills left->right: take the last index where a mostly-filled run ends
    window = np.ones(ELIXIR_SMOOTH_SAMPLES) / ELIXIR_SMOOTH_SAMPLES
    k = np.convolve(filled.astype(float), window, mode="same") > ELIXIR_FILLED_FRAC
    idx = np.flatnonzero(k)
    frac = (idx[-1] + 1) / n if len(idx) else 0.0
    return round(min(10.0, frac * 10), 1)


# ------------------------------------------------------------------ hand
class HandMatcher:
    """Identify hand cards by template-matching slot crops against templates/hand/<card_id>/*.png."""

    def __init__(self, deck: list[str] | None = None, threshold: float = 0.55) -> None:
        self.threshold = threshold
        self.templates: list[tuple[str, npt.NDArray[np.float32]]] = []
        if TEMPLATES.exists():
            for d in sorted(TEMPLATES.iterdir()):
                if d.is_dir() and (deck is None or d.name in deck):
                    for f in sorted(d.glob("*.png")):
                        img = cv2.imread(str(f))
                        if img is not None:  # skip unreadable or corrupt template files
                            self.templates.append((d.name, self._prep(np.asarray(img, dtype=np.uint8))))

    @staticmethod
    def _prep(crop: Frame) -> npt.NDArray[np.float32]:
        """Resize to the common template size and blur slightly, so matching tolerates small shifts."""
        c = cv2.resize(crop, TPL_SIZE, interpolation=cv2.INTER_AREA)
        return cv2.GaussianBlur(c, (3, 3), 0).astype(np.float32)

    def match(self, crop: Frame) -> tuple[str | None, float]:
        """Best (card_id, score); card_id is None if no template clears the threshold."""
        if not self.templates or crop.size == 0:
            return None, 0.0
        q = self._prep(crop)
        best, score = None, -1.0
        for name, t in self.templates:
            s = float(cv2.matchTemplate(q, t, cv2.TM_CCOEFF_NORMED)[0, 0])
            if s > score:
                best, score = name, s
        return (best, score) if score >= self.threshold else (None, score)


# ------------------------------------------------------------------ towers
# Princess-tower HP bar geometry, in tiles relative to the tower centre: (x0, x1, y0, y1).
# Measured on a real 1080x2460 battle frame (bars are 136 px wide, anchored on the left).
TOWER_BAR = {"enemy": (-0.80, 1.56, -3.44, -2.92), "my": (-0.78, 1.52, -0.39, 0.0)}


def tower_bar_hp(img: Frame, cal: Calibration, side: str, k: int) -> float | None:
    """Rough HP fraction of princess tower k (0 = left, 1 = right) from its coloured bar.

    Returns None when no clean, left-anchored bar is visible (covered by a dialog, or gone).
    King towers return None: their bar is hidden at full HP and its position is not measured yet.
    """
    if k == KING_TOWER:
        return None
    x, y = TOWER_POS[side][k]
    bx0, bx1, by0, by1 = TOWER_BAR[side]
    (ax, ay), (bx, by) = cal.tile_to_px(x + bx0, y + by0), cal.tile_to_px(x + bx1, y + by1)
    roi = img[max(0, int(ay)) : int(by) + 1, max(0, int(ax)) : int(bx) + 1]
    if roi.shape[0] < TOWER_BAR_MIN_H_PX or roi.shape[1] < TOWER_BAR_MIN_W_PX:
        return None
    hsv = to_hsv(roi)
    hh, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    strong = (s > TOWER_BAR_SAT_ABOVE) & (v > TOWER_BAR_VAL_ABOVE)
    col = strong & _in_hue_band(hh, MY_BAR_HUE if side == "my" else ENEMY_BAR_HUE)
    cols = col.mean(0) > TOWER_BAR_COLUMN_FRAC
    idx = np.flatnonzero(cols)
    w = roi.shape[1]
    # a real bar starts at the left edge and is one solid run
    if len(idx) < TOWER_BAR_MIN_COLUMNS or idx[0] > TOWER_BAR_MAX_LEFT_GAP_FRAC * w:
        return None
    if (idx[-1] - idx[0] + 1) - len(idx) > TOWER_BAR_MAX_HOLES_FRAC * w:
        return None
    return float(np.clip((idx[-1] + 1) / w, 0, 1))


def tower_roof(img: Frame, cal: Calibration, side: str, k: int) -> float:
    """Fraction of roof-coloured pixels (blue for us, red for the enemy) around tower k.

    Measured on real frames: about 0.16-0.20 (ours) / 0.10 (enemy) when standing, 0.0 for rubble.
    Returns 1.0 (standing) if the tower lies outside the frame.
    """
    x, y = TOWER_POS[side][k]
    (x0, y0), (x1, y1) = cal.tile_to_px(x - 1.3, y - 2.4), cal.tile_to_px(x + 1.3, y + 0.3)
    roi = img[max(0, int(y0)) : int(y1), max(0, int(x0)) : int(x1)]
    if roi.size == 0:
        return 1.0
    hsv = to_hsv(roi)
    hh, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    col = (
        _in_hue_band(hh, MY_ROOF_HUE if side == "my" else ENEMY_ROOF_HUE) & (s > ROOF_SAT_ABOVE) & (v > ROOF_VAL_ABOVE)
    )
    return float(col.mean())


# ------------------------------------------------------------------ all together
class Perceiver:
    """Turn a captured frame into the perceived game state (elixir, hand, towers, units).

    Stateful across frames: it tracks the deck cycle and remembers destroyed towers.
    """

    def __init__(self, cal: Calibration, deck: list[str]) -> None:
        self.cal = cal
        self.deck = list(deck)
        self.hand = HandMatcher(self.deck)
        self.tracker = DeckTracker(self.deck)
        self.towers = {"my": [1.0, 1.0, 1.0], "enemy": [1.0, 1.0, 1.0]}
        # Per princess tower: when its roof colour was first seen missing, None while it is visible.
        self.gone_since: dict[str, list[float | None]] = {"my": [None, None], "enemy": [None, None]}
        self.unit_source = "badges"
        self.t_start = time.time()

    def reset_clock(self) -> None:
        """Reset match time, tower state and deck tracking for a new match."""
        self.t_start = time.time()
        self.towers = {"my": [1.0, 1.0, 1.0], "enemy": [1.0, 1.0, 1.0]}
        self.gone_since = {"my": [None, None], "enemy": [None, None]}
        self.tracker = DeckTracker(self.deck)

    def __call__(self, img: Frame) -> Perception:
        """Perceive one frame; the result also carries the resolution-matched calibration as "cal"."""
        cal = self.cal.for_image(img)
        t0 = time.perf_counter()
        hsv = to_hsv(img)  # one colour conversion per frame, shared by every check below
        elixir = read_elixir(img, cal, hsv=hsv)
        matches = [self.hand.match(cal.hand_crop(img, s)) for s in range(N_HAND_SLOTS)]
        hand, scores = [m[0] for m in matches], [m[1] for m in matches]
        nxt = self.tracker.update(hand)
        # Only trust arena readings while the battle HUD is on screen: result banners, menus and
        # tutorial dialogs otherwise produce junk tower values and phantom troops.
        hud = screen_state(img, cal, hsv=hsv)["hud"]
        units = enemy_units(img, cal, hsv) if hud else []
        if hud:
            self._update_towers(img, cal)
        return {
            "elixir": elixir,
            "hand": hand,
            "hand_scores": scores,
            "next_card": nxt,
            "time": time.time() - self.t_start,
            "towers": {k: list(v) for k, v in self.towers.items()},
            "units": units,
            "perceive_ms": (time.perf_counter() - t0) * 1000,
            "cal": cal,
            "hsv": hsv,
        }

    def _update_towers(self, img: Frame, cal: Calibration) -> None:
        """Tower HP from the health bars; a princess tower is gone once its roof colour stays missing."""
        now = time.time()
        for side in ("my", "enemy"):
            for k in range(N_TOWERS):
                if self.towers[side][k] <= 0:
                    continue  # a destroyed tower stays destroyed for the rest of the match
                hp = tower_bar_hp(img, cal, side, k)
                if hp is not None:
                    self.towers[side][k] = hp
                if k != KING_TOWER:
                    self._check_princess_roof(img, cal, side, k, now)

    def _check_princess_roof(self, img: Frame, cal: Calibration, side: str, k: int, now: float) -> None:
        """Mark princess tower k destroyed if its roof colour has been missing for ROOF_GONE_HOLD_S."""
        if tower_roof(img, cal, side, k) >= ROOF_GONE_FRAC[side]:
            self.gone_since[side][k] = None
            return
        since = self.gone_since[side][k] or now
        self.gone_since[side][k] = since
        if now - since > ROOF_GONE_HOLD_S:
            self.towers[side][k] = 0.0


def enemy_units(img: Frame, cal: Calibration, hsv: Frame | None = None) -> list[Unit]:
    """Enemy troops from their crimson level badges (positions only, at most MAX_BADGE_UNITS).

    The badge gives a position but not the troop type. Reported as Knights, any 3-4 troops look worth
    a Fireball and the policy burns ~30% of its elixir on spells against cheap goblins. So each is
    reported as a cheap ground troop, unless 5+ are bunched within 2.5 tiles, where a spell really is
    a good trade.
    """
    units: list[Unit] = [{**u, "label": "enemy troop"} for u in detect_badges(img, cal, hsv) if u["side"] == "enemy"]
    units = units[:MAX_BADGE_UNITS]
    if not units:
        return units
    pts = np.array([(u["x"], u["y"]) for u in units])
    for u in units:
        close = int((np.hypot(pts[:, 0] - u["x"], pts[:, 1] - u["y"]) <= BUNCH_RADIUS_TILES).sum()) - 1
        u["card"] = "knight" if close >= BUNCH_MIN_NEIGHBOURS else "skeletons"
    return units


def _draw_units(out: Frame, units: list[Unit], cal: Calibration) -> None:
    """Mark each unit on ``out`` in place: a ring and foot dot for badge finds, a named box otherwise."""
    for u in units:
        x0, y0, x1, y1 = map(int, u["box"])
        color = (255, 160, 0) if u["side"] == "my" else (0, 0, 255)
        if "label" in u:  # troop found by its level badge: bright ring on the badge, dot where it stands
            r = max(9, int(0.9 * (x1 - x0)))
            cv2.circle(out, ((x0 + x1) // 2, (y0 + y1) // 2), r, (0, 0, 0), 4)
            cv2.circle(out, ((x0 + x1) // 2, (y0 + y1) // 2), r, (0, 255, 255), 2)
            fx, fy = cal.tile_to_px(u["x"], u["y"])
            cv2.circle(out, (int(fx), int(fy)), 4, (0, 0, 255), -1)
            continue
        # anything else (e.g. from a trained detector) knows its troop type: box it and name it
        cv2.rectangle(out, (x0, y0), (x1, y1), color, 2)
        cv2.putText(
            out, f"{u['card']} ({u['x']:.0f},{u['y']:.0f})", (x0, y0 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1
        )


def draw_perception(img: Frame, p: Perception, fps: float | None = None) -> Frame:
    """Debug overlay of a Perceiver result (units, hand matches, towers, timing) on a copy of ``img``."""
    out = img.copy()
    cal = p["cal"]
    _draw_units(out, p["units"], cal)
    # Perceiver fills hand and hand_scores together, one entry per slot.
    for s, (c, sc) in enumerate(zip(p["hand"], p["hand_scores"], strict=True)):
        x, y = map(int, cal.hand[s])
        cv2.putText(
            out,
            f"{c or '?'} {sc:.2f}",
            (x - 40, y - int(cal.card_h / 2) - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            2,
        )
    lines = [
        f"elixir {p['elixir']:.1f}",
        f"next {p['next_card']}",
        f"t {p['time']:.0f}s",
        f"towers me {[f'{v:.2f}' for v in p['towers']['my']]}",
        f"enemy {[f'{v:.2f}' for v in p['towers']['enemy']]}",
        f"enemy troops seen {sum(u['side'] == 'enemy' for u in p['units'])}  perceive {p['perceive_ms']:.0f} ms",
    ]
    if fps is not None:
        lines.append(f"FPS {fps:.1f}")
    for i, ln in enumerate(lines):
        cv2.putText(out, ln, (10, 30 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
        cv2.putText(out, ln, (10, 30 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
    return out


# ------------------------------------------------------------------ which screen is this?
def screen_state(
    img: Frame, cal: Calibration, dialog_roi: Sequence[float] | None = None, hsv: Frame | None = None
) -> ScreenState:
    """Cheap colour checks, valid at any capture resolution (`cal` must match `img`).

      arena  : the river is visible where the calibration says it is -> we are on the battle screen
      hud    : the elixir bar (purple fill or its dark-blue track) is visible -> cards can be played
      dialog : a white tutorial speech bubble covers the lower arena (only meaningful when arena)

    The agent only acts when arena and hud are both true, so it can never tap in menus.
    ``dialog_roi`` is the bubble's (x0, y0, x1, y1) in device pixels; without it dialog is False.
    """
    hsv = to_hsv(img) if hsv is None else hsv
    h, w = img.shape[:2]
    pts = [cal.tile_to_px(x, RIVER_ROW) for x in np.linspace(5.2, 12.8, 40)]
    px = np.array([hsv[min(h - 1, int(y)), min(w - 1, int(x))] for x, y in pts]).astype(int)
    water = float(
        (_in_hue_band(px[:, 0], RIVER_HUE) & (px[:, 1] > RIVER_SAT_ABOVE) & (px[:, 2] > RIVER_VAL_ABOVE)).mean()
    )
    (x0, y0), (x1, _y1) = cal.elixir
    xs = np.linspace(x0 + 0.014 * (x1 - x0), x1 - 0.014 * (x1 - x0), 80).astype(int).clip(0, w - 1)
    row = hsv[min(h - 1, int(y0)), xs].astype(int)
    bar = float(
        (
            ((row[:, 0] >= ELIXIR_HUE_LO) & (row[:, 0] <= ELIXIR_HUE_HI) & (row[:, 1] > ELIXIR_MIN_SAT))
            | (
                _in_hue_band(row[:, 0], ELIXIR_TRACK_HUE)
                & (row[:, 1] > ELIXIR_TRACK_SAT_ABOVE)
                & (row[:, 2] < ELIXIR_TRACK_VAL_BELOW)
            )
        ).mean()
    )
    bubble = 0.0
    if dialog_roi is not None:
        sx, sy = w / cal.d.get("device_size", cal.size)[0], h / cal.d.get("device_size", cal.size)[1]
        bx0, by0, bx1, by1 = dialog_roi
        b = hsv[int(by0 * sy) : int(by1 * sy), int(bx0 * sx) : int(bx1 * sx)]
        if b.size:
            bubble = float(((b[..., 1] < BUBBLE_SAT_BELOW) & (b[..., 2] > BUBBLE_VAL_ABOVE)).mean())
    return {
        "arena": water >= ARENA_MIN_WATER_FRAC,
        "hud": bar >= HUD_MIN_BAR_FRAC,
        "dialog": bubble >= DIALOG_MIN_BUBBLE_FRAC and water >= DIALOG_MIN_WATER_FRAC,
        "water": water,
        "bar": bar,
        "bubble": bubble,
    }


# ------------------------------------------------------------------ troops from their level badges
def _tower_zones(h: int, w: int, cal: Calibration) -> npt.NDArray[np.bool_]:
    """Pixel mask (h x w) covering every tower and its health bar, which share the badge colours."""
    blocked = np.zeros((h, w), bool)
    for side in ("my", "enemy"):
        for k, (tx, ty) in enumerate(TOWER_POS[side]):
            r = 2.1 if k != KING_TOWER else 2.6
            (x0, y0), (x1, y1) = (
                cal.tile_to_px(tx - r, ty - (3.9 if side == "enemy" else 2.6)),
                cal.tile_to_px(tx + r, ty + 1.6),
            )
            blocked[max(0, int(y0)) : int(y1), max(0, int(x0)) : int(x1)] = True
    return blocked


def detect_badges(img: Frame, cal: Calibration, hsv: Frame | None = None) -> list[Unit]:
    """Find troops by the small level badge each one carries: crimson for the enemy, blue for us.

    No trained detector is involved. The card type is unknown, so every unit is reported as a
    generic ground troop. Coarse on purpose: it gives the policy positions to react to.
    """
    h, w = img.shape[:2]
    hsv = to_hsv(img) if hsv is None else hsv
    hh, ss, vv = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    tile_w = abs(cal.tile_to_px(1, 16)[0] - cal.tile_to_px(0, 16)[0])
    lo, hi = BADGE_MIN_TILES * tile_w, BADGE_MAX_TILES * tile_w
    masks = {
        "enemy": _in_hue_band(hh, ENEMY_BADGE_HUE) & (ss >= BADGE_MIN_SAT) & (vv >= ENEMY_BADGE_MIN_VAL),
        "my": _in_hue_band(hh, MY_BADGE_HUE) & (ss >= BADGE_MIN_SAT) & (vv >= MY_BADGE_MIN_VAL),
    }
    blocked = _tower_zones(h, w, cal)
    units: list[Unit] = []
    for side, mask in masks.items():
        m = (mask & ~blocked).astype(np.uint8)
        n, _, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        for i in range(1, n):
            x, y, bw, bh, area = stats[i]
            if not (lo <= bh <= hi) or bw < lo or area < BADGE_MIN_FILL * lo * lo:
                continue
            if bw > hi:  # badge with its health bar attached: the badge is the left end
                bw = bh
            cx, cy = x + bw / 2, y + bh / 2
            tx, ty = cal.px_to_tile(cx, cy)
            ty += BADGE_ABOVE_FEET_TILES
            if not (0 <= tx <= COLS and ARENA_EDGE_MARGIN_TILES <= ty <= ROWS - ARENA_EDGE_MARGIN_TILES):
                continue
            units.append(
                {
                    "card": "knight",
                    "side": side,
                    "x": float(tx),
                    "y": float(ty),
                    "hp": 1.0,
                    "conf": 0.5,
                    "box": [float(x), float(y), float(x + bw), float(y + bh)],
                }
            )
    return units
