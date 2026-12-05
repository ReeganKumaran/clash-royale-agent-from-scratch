"""Stand-ins for the phone, shared by the live-play, launcher and dashboard tests.

Nothing here talks to adb, scrcpy or a real screen: frames are synthetic images drawn with the same
colours the perception code looks for, and the capture, tap shell, template matcher and video
streamer are small in-memory fakes that record what was asked of them.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import numpy as np

from live.calibrate import Calibration

REPO = Path(__file__).resolve().parent.parent
APP = str(REPO / "dashboard" / "app.py")

FRAME_H, FRAME_W = 2400, 1080
CAL = Calibration(
    {
        "arena_corners": [[40, 200], [1040, 200], [1040, 1800], [40, 1800]],
        "hand_slots": [[300, 2050], [500, 2050], [700, 2050], [900, 2050]],
        "elixir_bar": [[260, 2250], [1000, 2250]],
        "image_size": [FRAME_W, FRAME_H],
        "device_size": [FRAME_W, FRAME_H],
    }
)
DECK = ["knight", "archers", "giant", "fireball"]

WATER_HSV = (96, 220, 220)
ELIXIR_HSV = (150, 200, 200)
ENEMY_BADGE_HSV = (176, 230, 230)
MY_BADGE_HSV = (108, 230, 230)
ENEMY_BAR_HSV = (176, 220, 220)
MY_BAR_HSV = (110, 220, 220)
MY_ROOF_HSV = (110, 200, 200)
ENEMY_ROOF_HSV = (176, 200, 200)


def blank_frame() -> np.ndarray:
    """An all-black frame at the calibrated resolution."""
    return np.zeros((FRAME_H, FRAME_W, 3), np.uint8)


def hsv_bgr(h: int, s: int, v: int) -> tuple[int, int, int]:
    """The BGR colour OpenCV converts back to exactly this HSV triple."""
    px = cv2.cvtColor(np.uint8([[[h, s, v]]]), cv2.COLOR_HSV2BGR)[0, 0]
    return int(px[0]), int(px[1]), int(px[2])


def fill_tiles(img: np.ndarray, x0: float, y0: float, x1: float, y1: float, hsv: tuple[int, int, int]) -> None:
    """Fill the rectangle between two tile coordinates with one HSV colour."""
    (px0, py0), (px1, py1) = CAL.tile_to_px(x0, y0), CAL.tile_to_px(x1, y1)
    cv2.rectangle(img, (int(px0), int(py0)), (int(px1), int(py1)), hsv_bgr(*hsv), -1)


def draw_badge(img: np.ndarray, tx: float, ty: float, hsv: tuple[int, int, int] = ENEMY_BADGE_HSV) -> None:
    """Draw a troop's level badge for a troop standing at tile (tx, ty)."""
    tile_w = abs(CAL.tile_to_px(1, 16)[0] - CAL.tile_to_px(0, 16)[0])
    half = int(0.55 * tile_w) / 2
    cx, cy = CAL.tile_to_px(tx, ty - 1.3)  # badges float above the troop's feet
    cv2.rectangle(img, (int(cx - half), int(cy - half)), (int(cx + half), int(cy + half)), hsv_bgr(*hsv), -1)


def battle_frame(enemies: list[tuple[float, float]]) -> np.ndarray:
    """A frame with river water, a full elixir bar and crimson level badges at the given tiles."""
    img = blank_frame()
    fill_tiles(img, 0, 16.2, 18, 17.3, WATER_HSV)
    (ex0, ey), (ex1, _) = CAL.elixir
    cv2.rectangle(img, (int(ex0) - 5, int(ey) - 6), (int(ex1) + 5, int(ey) + 6), hsv_bgr(*ELIXIR_HSV), -1)
    for tx, ty in enemies:
        draw_badge(img, tx, ty)
    return img


def completed(stdout: bytes = b"", returncode: int = 0, stderr: bytes = b"") -> subprocess.CompletedProcess:
    """What `subprocess.run` returns for a finished adb command."""
    return subprocess.CompletedProcess(args=[], returncode=returncode, stdout=stdout, stderr=stderr)


class FakeCapture:
    """A screen-capture backend that returns black frames and can fail its first grabs."""

    name = "screencap"

    def __init__(self, on_grab=None, fail_first: int = 0, frame: np.ndarray | None = None) -> None:
        self.on_grab, self.fail_first, self.closed = on_grab, fail_first, False
        self.frame = blank_frame() if frame is None else frame

    def grab(self) -> np.ndarray:
        if self.fail_first:
            self.fail_first -= 1
            raise RuntimeError("screen off")
        if self.on_grab:
            self.on_grab()
        return self.frame

    def close(self) -> None:
        self.closed = True


class FakePerceiver:
    """Always sees a battle: full hand, 8 elixir, one enemy troop on my side."""

    unit_source = "badges"

    def __init__(self) -> None:
        self.towers = {"my": [1.0, 1.0, 1.0], "enemy": [1.0, 1.0, 1.0]}
        self.resets = 0

    def reset_clock(self) -> None:
        self.resets += 1

    def __call__(self, img: np.ndarray) -> dict:
        return {
            "elixir": 8.0,
            "hand": list(DECK),
            "hand_scores": [0.9] * 4,
            "next_card": "musketeer",
            "time": 12.0,
            "towers": {k: list(v) for k, v in self.towers.items()},
            "units": [{"card": "knight", "side": "enemy", "x": 9.0, "y": 22.0, "hp": 1.0, "box": [0, 0, 1, 1]}],
            "perceive_ms": 1.0,
            "cal": CAL,
        }


class FakeStreamer:
    """Records which streams were pushed instead of serving them."""

    ok, port = True, 8502

    def __init__(self) -> None:
        self.pushed: list[str] = []

    def push(self, name: str, img: np.ndarray, quality: int = 78) -> None:
        self.pushed.append(name)

    def close(self) -> None:
        self.ok = False


class RecordingTapper:
    """A tap shell that only remembers the taps it was asked to send."""

    def __init__(self) -> None:
        self.taps: list[tuple[float, float]] = []
        self.closed = False

    def tap(self, x: float, y: float) -> None:
        self.taps.append((x, y))

    def close(self) -> None:
        self.closed = True


class FakeShell:
    """Stands in for the persistent `adb shell` process the Tapper writes to."""

    def __init__(self, broken: bool = False) -> None:
        self.lines: list[str] = []
        self.killed = self.waited = False
        self.broken = broken
        self.stdin = self

    def write(self, text: str) -> None:
        if self.broken:
            raise BrokenPipeError
        self.lines.append(text)

    def flush(self) -> None:
        pass

    def wait(self, timeout: float | None = None) -> int:
        self.waited = True
        return 0

    def kill(self) -> None:
        self.killed = True


class FakeMatcher:
    """Pretends the given UI templates are on screen; `camp` = (unlocked, locked) Training Camp scores."""

    CAMP_XY = (540, 900)

    def __init__(self, visible: set[str], camp: tuple[float, float] = (0.0, 0.0)) -> None:
        self.visible, self.camp = visible, camp

    def has(self, img: np.ndarray, name: str, thr: float = 0.75) -> bool:
        return name in self.visible

    def locate(self, img: np.ndarray, name: str, region: list[int]) -> tuple[float, tuple[int, int]]:
        return (self.camp[0] if name == "menu_training_camp" else self.camp[1]), self.CAMP_XY
