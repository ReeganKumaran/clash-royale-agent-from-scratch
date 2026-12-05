"""Stage 5: live play on the phone/emulator.

    python -m live.play --ckpt checkpoints/ppo/final.pt --dry-run     # draw intent, never tap
    python -m live.play --ckpt checkpoints/ppo/final.pt               # tap for real

ONLY use Training Camp or Friendly Battles, on a secondary account.
Loop: capture -> perceive -> obs/mask (same encoding as the sim) -> policy -> (re-check elixir) ->
tap card slot, then tile. At most one action every --min-interval seconds (0.5 s).
Keys in the window: q quit, c reset battle clock (press at battle start), p pause/unpause tapping.
Every decision is logged to runs/live.jsonl (action, confidence, latency) for the dashboard.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import cv2
import numpy as np
import torch

from agent.common import EVAL_TEMPS, load_policy, non_negative_float, positive_float
from live.calibrate import Calibration
from live.decision import HAND_ALIAS, action_tile, infer_action, show_slot

# The two helpers below keep the private names they had when they lived in this module.
from live.decision import build_log_row as _build_log_row
from live.decision import commit_action as _commit_action
from live.device import Capture, Tapper, open_capture, pick_serial
from live.locks import acquire_pidfile
from live.obs_builder import COLS, MAX_ELIXIR, ROWS, TILES
from live.perception import TEMPLATES, Perceiver, Perception, ScreenState, draw_perception, screen_state
from live.render import draw_intent, render_map
from live.stream import Streamer

if TYPE_CHECKING:
    from live.decision import LogRow, Probs

# Names other modules and the tests reach through this module, besides its own definitions.
__all__ = [
    "COLS",
    "DEFAULT_DECK",
    "HAND_ALIAS",
    "ROWS",
    "TILES",
    "Calibration",
    "LiveSession",
    "draw_intent",
    "load_dialog_config",
    "main",
    "publish",
    "render_map",
    "show_slot",
]

log = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parent.parent
LIVE_LOG = ROOT / "runs" / "live.jsonl"
LIVE_FRAME = ROOT / "runs" / "live_frame.jpg"  # latest annotated phone frame, for the dashboard
LIVE_STATE = ROOT / "runs" / "live_state.json"  # latest perception + model output, for the dashboard
UNLABELED = ROOT / "templates" / "unlabeled"  # crops of hand cards the matcher did not recognise
LIVE_PID = ROOT / "runs" / "live.pid"  # pid of the running agent (the launcher checks it)
LIVE_STOP = ROOT / "runs" / "live.stop"  # touch this file to stop a --no-window run
DEFAULT_DECK = "knight,archers,giant,fireball,musketeer,mini-pekka,baby-dragon,arrows"
VIEW_MAX_H = 900  # annotated frames are downscaled to at most this height for display/streaming
STREAM_FPS, MAP_FPS = 15, 6  # dashboard MJPEG rates for the phone view and the placement map
# A battle screen after this many seconds of menus is a new match: reset clock, towers and deck memory.
NEW_MATCH_GAP_S = 8
MAP_HOLD_S = 5  # the placement map is cleared this long after the last battle screen
NEW_FRAME_WAIT_S, NEW_FRAME_POLL_S = 0.1, 0.003  # how long / how often to wait for scrcpy's next frame
DISMISS_INTERVAL_S = 1.2  # min seconds between taps on tutorial speech bubbles
UNLABELED_INTERVAL_S, MAX_UNLABELED = 4, 60  # how often / how many unknown hand crops to save per run
FPS_SMOOTHING = 0.9  # weight of the previous value in the loop-rate moving average


@runtime_checkable
class _TimestampedCapture(Protocol):
    """A capture backend that decodes in the background and stamps each new frame (scrcpy)."""

    frame_time: float  # unix time the latest frame was decoded


def _fit_view(view: np.ndarray) -> np.ndarray:
    """Downscale an annotated frame to at most VIEW_MAX_H pixels high (never upscale)."""
    sc = min(1.0, VIEW_MAX_H / view.shape[0])
    return cv2.resize(view, None, fx=sc, fy=sc)


def publish(view: np.ndarray, state: dict[str, Any]) -> None:
    """Atomically write the annotated frame + model state for dashboard/app.py.

    Each file is written under a temporary name and renamed into place, so the dashboard never
    reads a half-written frame or state.
    """
    tmp = LIVE_FRAME.with_suffix(".tmp.jpg")
    cv2.imwrite(str(tmp), _fit_view(view), [cv2.IMWRITE_JPEG_QUALITY, 80])
    tmp.replace(LIVE_FRAME)
    tmp = LIVE_STATE.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(state))
    tmp.replace(LIVE_STATE)


def _elixir(value: str) -> float:
    """Argparse type for --reserve: an elixir amount in [0, 10]."""
    x = non_negative_float(value)
    if x > MAX_ELIXIR:
        raise argparse.ArgumentTypeError(f"elixir must be in [0, 10], got {value}")
    return x


def _build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for live play."""
    ap = argparse.ArgumentParser(description="Live play on a phone (Training Camp / Friendly Battles only).")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument(
        "--dismiss-tutorial",
        action="store_true",
        help="tap away the tutorial King's speech bubbles during a battle (live mode only)",
    )
    ap.add_argument(
        "--no-window",
        action="store_true",
        help="headless: watch it in the dashboard instead; stop with `touch runs/live.stop`",
    )
    ap.add_argument(
        "--publish-hz", type=positive_float, default=4.0, help="how often the dashboard frame/state is refreshed"
    )
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--deck", default=DEFAULT_DECK, help="comma list, or 'auto' = every card that has templates")
    ap.add_argument("--serial")
    ap.add_argument("--capture", default="auto", choices=("auto", "scrcpy", "screencap"))
    ap.add_argument("--min-interval", type=non_negative_float, default=0.5)
    ap.add_argument(
        "--tap-gap", type=non_negative_float, default=0.08, help="seconds between the card tap and the tile tap"
    )
    ap.add_argument(
        "--reserve",
        type=_elixir,
        default=0.0,
        help="hand-written guard, not learned: keep this much elixir after a play unless it is an emergency "
        "(enemy within reach of my towers, 4+ enemies on my side, or elixir nearly full). 0 = off",
    )
    return ap


def load_dialog_config(path: Path = ROOT / "config" / "launcher.json") -> tuple[list[int] | None, list[int] | None]:
    """(tutorial dialog region, tap point) from config/launcher.json; (None, None) if unavailable.

    The region is [x0, y0, x1, y1] and the tap point [x, y], both in device pixels.
    """
    try:
        cfg = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(cfg, dict):
            raise TypeError("the file is not a JSON object")
    except (OSError, json.JSONDecodeError, TypeError) as e:
        log.warning("no tutorial-dialog settings (%s): speech bubbles will not be dismissed", e)
        return None, None
    return cfg.get("tutorial_dialog_roi"), cfg.get("taps", {}).get("tutorial_dialog")


@dataclass
class _LoopClock:
    """Timestamps (unix seconds) and counters the play loop keeps between frames."""

    last_action: float = 0.0
    last_frame: float = 0.0
    last_publish: float = 0.0
    last_dismiss: float = 0.0
    last_unlabeled: float = 0.0
    n_unlabeled: int = 0
    last_battle_screen: float = 0.0
    last_stream: float = 0.0
    last_map: float = 0.0
    fps: float = 0.0
    last_tick: float = field(default_factory=time.time)


@dataclass
class _Frame:
    """Everything one loop iteration learned and decided, for drawing, streaming and logging."""

    img: np.ndarray
    p: Perception  # perceived state, see live/perception.py
    scr: ScreenState  # screen_state flags: arena, hud, dialog
    in_battle: bool
    action: int = 0
    probs: Probs = field(default_factory=lambda: np.array([1.0, 0, 0, 0, 0]))  # [wait, slot 1-4]
    conf: float = 0.0
    obs_t: torch.Tensor | None = None
    mask_t: torch.Tensor | None = None
    card: str | None = None
    skip: str | None = None
    tapped: bool = False
    row: LogRow | None = None  # filled in by LiveSession.step
    latency_ms: float = 0.0


class LiveSession:
    """The capture -> perceive -> policy -> tap loop, one method per stage.

    Single-threaded: everything runs on the caller's thread; only the Streamer serves viewers on
    its own threads. `cap`, `tapper` and `streamer` stay None until opened, so close() can release
    whatever a failed start-up had already acquired.
    """

    def __init__(self, a: argparse.Namespace) -> None:
        self.a = a
        self.cap: Capture | None = None
        self.tapper: Tapper | None = None
        self.streamer: Streamer | None = None
        self.policy, self.meta = load_policy(ROOT / a.ckpt, torch.device("cpu"))
        serial = pick_serial(a.serial)
        try:
            self._open(serial)
        except BaseException:
            self.close()  # release whatever was already opened (phone capture, tap shell, port)
            raise

    def _open(self, serial: str) -> None:
        a = self.a
        self.cap = open_capture(serial, a.capture)
        self.tapper = None if a.dry_run else Tapper(serial)
        self.cal0 = Calibration.load()
        deck = sorted(d.name for d in TEMPLATES.iterdir() if d.is_dir()) if a.deck == "auto" else a.deck.split(",")
        self.per = Perceiver(self.cal0, deck)
        self.dialog_roi, self.dialog_tap = load_dialog_config()
        self.clock = _LoopClock()
        self.paused = False
        self.map_probs: Probs | None = None
        self.map_card: str | None = None
        self.streamer = Streamer()
        self.streamer.push("map", render_map())

    def _capture(self) -> Capture:
        """The open phone capture; it is only missing if start-up failed, and then nothing else runs."""
        if self.cap is None:
            raise RuntimeError("the live session has no screen capture: start-up did not finish")
        return self.cap

    # ------------------------------------------------------------------ loop
    def run(self) -> None:
        """Loop until q, the stop file (runs/live.stop), or Ctrl-C."""
        LIVE_LOG.parent.mkdir(exist_ok=True)
        if not acquire_pidfile(LIVE_PID):
            raise SystemExit("another live agent is already running (runs/live.pid); stop it first")
        LIVE_STOP.unlink(missing_ok=True)
        mode = "DRY-RUN" if self.a.dry_run else "LIVE"
        log.info(
            "policy %s (%s), capture=%s, mode=%s; press c at battle start",
            self.a.ckpt,
            self.meta,
            self._capture().name,
            mode,
        )
        with LIVE_LOG.open("a") as logf:
            while not self._stop_requested():
                self._wait_for_new_frame()
                fr = self.step()
                logf.write(json.dumps(fr.row) + "\n")
                logf.flush()
                view = self._render(fr)
                self._push_streams(view, fr)
                self._publish(view, fr)
                if not self.a.no_window and not self._window(view):
                    break

    def _stop_requested(self) -> bool:
        if LIVE_STOP.exists():
            LIVE_STOP.unlink(missing_ok=True)
            return True
        return False

    def _wait_for_new_frame(self) -> None:
        """Scrcpy decodes in the background: wait (up to 0.1 s) for a frame newer than the last one."""
        cap = self._capture()
        if cap.name != "scrcpy" or not isinstance(cap, _TimestampedCapture):
            return
        t_wait = time.time()
        while cap.frame_time == self.clock.last_frame and time.time() - t_wait < NEW_FRAME_WAIT_S:
            time.sleep(NEW_FRAME_POLL_S)
        self.clock.last_frame = cap.frame_time

    def step(self) -> _Frame:
        """Capture, perceive, decide and (maybe) tap once; returns the frame record with its log row."""
        cap = self._capture()
        t0 = time.perf_counter()
        img = cap.grab()
        t_cap = time.perf_counter()
        fr = self._perceive(img)
        t_per = time.perf_counter()
        self._dismiss_tutorial(fr)
        self._save_unlabeled(fr)
        if fr.in_battle and any(c is not None for c in fr.p["hand"]):
            fr.action, fr.probs, fr.conf, fr.obs_t, fr.mask_t = infer_action(self.policy, fr.p)
        t_model = time.perf_counter()
        fr.tapped, fr.skip, fr.card, n_enemy, deepest = _commit_action(
            fr.action,
            fr.p,
            self.a,
            self.paused,
            self.clock.last_action,
            cap,
            self.cal0,
            self.tapper,
            self.still_valid,
        )
        committed = fr.action > 0 and fr.skip is None
        if committed:
            self.clock.last_action = time.time()
        t_end = time.perf_counter()
        fr.latency_ms = (t_end - t0) * 1000
        fr.row = _build_log_row(
            fr.p,
            action=fr.action,
            card=fr.card,
            probs=fr.probs,
            conf=fr.conf,
            tapped=fr.tapped,
            dry_run=self.a.dry_run,
            skip_reason=fr.skip,
            n_enemy_my_half=n_enemy,
            deepest_enemy=deepest,
            in_battle=fr.in_battle,
            scr=fr.scr,
            timings=(t0, t_cap, t_per, t_model, t_end),
        )
        if committed:
            log.info(
                "[%6.1fs] %s %12s -> tile %s  p_play %.2f conf %.2f  %.0f ms",
                fr.p["time"],
                "TAP" if fr.tapped else "DRY",
                fr.card,
                fr.row["tile"],
                fr.row["p_play"],
                fr.conf,
                fr.latency_ms,
            )
        return fr

    # ------------------------------------------------------------------ stages
    def still_valid(self, fresh: np.ndarray, slot: int, card: str) -> str | None:
        """Why a planned tap is no longer safe on the fresh frame, or None if it still is."""
        cal = self.cal0.for_image(fresh)
        if not screen_state(fresh, cal, self.dialog_roi)["hud"]:
            return "battle no longer on screen"
        now, _ = self.per.hand.match(cal.hand_crop(fresh, slot))
        if now is not None and now != card:
            return f"slot {slot + 1} now holds {now}"
        return None

    def _perceive(self, img: np.ndarray) -> _Frame:
        """Read the screen; a battle screen after NEW_MATCH_GAP_S of menus starts a new match."""
        p = self.per(img)
        scr = screen_state(img, p["cal"], self.dialog_roi, hsv=p.get("hsv"))
        in_battle = scr["hud"] and (scr["arena"] or any(c is not None for c in p["hand"]))
        if scr["arena"] or scr["dialog"] or in_battle:
            if time.time() - self.clock.last_battle_screen > NEW_MATCH_GAP_S:
                self.per.reset_clock()
                p["time"], p["towers"] = 0.0, {k: list(v) for k, v in self.per.towers.items()}
            self.clock.last_battle_screen = time.time()
        return _Frame(img=img, p=p, scr=scr, in_battle=in_battle)

    def _dismiss_tutorial(self, fr: _Frame) -> None:
        """Tap a tutorial speech bubble away (--dismiss-tutorial, live mode), at most every DISMISS_INTERVAL_S."""
        c = self.clock
        if not (fr.scr["dialog"] and self.a.dismiss_tutorial and self.tapper and self.dialog_tap):
            return
        if time.time() - c.last_dismiss > DISMISS_INTERVAL_S:
            self.tapper.tap(*self.dialog_tap)
            c.last_dismiss = time.time()

    def _save_unlabeled(self, fr: _Frame) -> None:
        """Keep a few crops of hand cards the matcher did not recognise, for labelling later."""
        c = self.clock
        if not fr.in_battle or time.time() - c.last_unlabeled <= UNLABELED_INTERVAL_S or c.n_unlabeled >= MAX_UNLABELED:
            return
        for k_slot, c_name in enumerate(fr.p["hand"]):
            if c_name is None:
                UNLABELED.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(UNLABELED / f"{int(time.time())}_{k_slot}.png"), fr.p["cal"].hand_crop(fr.img, k_slot))
                c.n_unlabeled += 1
        c.last_unlabeled = time.time()

    def _render(self, fr: _Frame) -> np.ndarray:
        """Annotated frame: perception overlay, intended action, and a PAUSED banner when paused."""
        now = time.time()
        c = self.clock
        c.fps = FPS_SMOOTHING * c.fps + (1 - FPS_SMOOTHING) / max(1e-3, now - c.last_tick)
        c.last_tick = now
        view = draw_perception(fr.img, fr.p, c.fps)
        shown = fr.action if fr.skip in (None, "min-interval") else 0
        view = draw_intent(view, fr.p["cal"], shown, fr.probs, fr.card, fr.conf, fr.latency_ms, dry=self.a.dry_run)
        if self.paused:
            cv2.putText(view, "PAUSED (p)", (10, view.shape[0] // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 255), 3)
        return view

    def _push_streams(self, view: np.ndarray, fr: _Frame) -> None:
        """Feed the dashboard's phone video and placement-map streams at their own rates."""
        now, c = time.time(), self.clock
        if now - c.last_stream >= 1 / STREAM_FPS:
            c.last_stream = now
            if self.streamer is not None:
                self.streamer.push("phone", _fit_view(view))
        if now - c.last_map < 1 / MAP_FPS:
            return
        c.last_map = now
        self._update_map(fr)
        chosen = action_tile(fr.action) if fr.action > 0 else None
        enemies = [(u["x"], u["y"]) for u in fr.p["units"] if u["side"] == "enemy"]
        if self.streamer is not None:
            self.streamer.push("map", render_map(self.map_probs, chosen, enemies), quality=90)

    def _update_map(self, fr: _Frame) -> None:
        """Recompute the placement map for the card to show; clear it MAP_HOLD_S after the battle ends."""
        slot = show_slot(fr.action, fr.probs, fr.obs_t is not None)
        if slot is not None and fr.obs_t is not None and fr.mask_t is not None:
            with torch.no_grad():
                _, _, ctx = self.policy(fr.obs_t, fr.mask_t)
                tl = self.policy.tile_logits(ctx, torch.tensor([slot]))
                self.map_probs = torch.softmax(tl.float() / EVAL_TEMPS["tile_temp"], 1)[0].numpy()
            self.map_card = fr.p["hand"][slot]
        elif time.time() - self.clock.last_battle_screen > MAP_HOLD_S:
            self.map_probs, self.map_card = None, None

    def dashboard_state(self, fr: _Frame) -> dict[str, Any]:
        """The runs/live_state.json payload: the log row plus what the dashboard's live view shows."""
        streamer = self.streamer
        return {
            **(fr.row or {}),
            "mode": "DRY-RUN" if self.a.dry_run else "LIVE",
            "paused": self.paused,
            "ckpt": self.a.ckpt,
            "ckpt_meta": self.meta,
            "probs": [float(v) for v in fr.probs],
            "hand_scores": [float(v) for v in fr.p["hand_scores"]],
            "next_card": fr.p["next_card"],
            "towers": fr.p["towers"],
            **self._map_state(),
            "loop_fps": self.clock.fps,
            "capture": self._capture().name,
            "unit_source": self.per.unit_source,
            "stream": f"http://127.0.0.1:{streamer.port}" if streamer is not None and streamer.ok else None,
            "pid": os.getpid(),
        }

    def _map_state(self) -> dict[str, Any]:
        """The placement-map part of the dashboard state; "tile_best" is [col, row]."""
        mp = self.map_probs
        if mp is None:
            return {"tile_card": self.map_card, "tile_probs": None, "tile_max": None, "tile_best": None}
        best = int(mp.argmax())
        return {
            "tile_card": self.map_card,
            "tile_probs": [round(float(v), 4) for v in mp],
            "tile_max": float(mp.max()),
            "tile_best": [best % COLS, best // COLS],
        }

    def _publish(self, view: np.ndarray, fr: _Frame) -> None:
        """Refresh the dashboard's frame and state files, at most --publish-hz times a second."""
        now = time.time()
        if now - self.clock.last_publish >= 1.0 / self.a.publish_hz:
            self.clock.last_publish = now
            publish(view, self.dashboard_state(fr))

    def _window(self, view: np.ndarray) -> bool:
        """Show the frame and handle keys (q quit, c reset clock, p pause); False means quit."""
        cv2.imshow("cr-agent live (q quit, c clock, p pause)", _fit_view(view))
        k = cv2.waitKey(1) & 0xFF
        if k == ord("c"):
            self.per.reset_clock()
            log.info("battle clock reset")
        elif k == ord("p"):
            self.paused = not self.paused
        return k != ord("q")

    def close(self) -> None:
        """Release the phone, the stream server and the window, and remove the pid file."""
        LIVE_PID.unlink(missing_ok=True)
        for resource in (self.streamer, self.cap, self.tapper):
            if resource is not None:
                resource.close()
        cv2.destroyAllWindows()


def main() -> None:  # pragma: no cover - needs a phone streaming frames over scrcpy/adb
    """CLI entry point: run the capture -> perceive -> policy -> tap loop until stopped."""
    a = _build_arg_parser().parse_args()
    logging.basicConfig(level=logging.INFO, format="[%(name)s] %(message)s", stream=sys.stdout)
    log.warning(
        "REMINDER: Training Camp / Friendly Battles only, on a secondary account. Automation can break Supercell's ToS."
    )
    session = LiveSession(a)
    try:
        session.run()
    finally:
        session.close()


if __name__ == "__main__":
    main()
