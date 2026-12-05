"""ADB device access: screen capture (scrcpy stream if available, else screencap) and taps.

python -m live.device            # list devices, measure capture latency, save a frame
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import logging
import re
import shutil
import socket
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import IO, TYPE_CHECKING, Literal, Protocol, overload

import cv2
import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from types import ModuleType

log = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parent.parent
ADB = shutil.which("adb") or str(Path.home() / "Library/Android/sdk/platform-tools/adb")
# adb serials: USB ids, "emulator-5554", or "host:port" for network devices. Nothing shell-special.
SERIAL_RE = re.compile(r"[A-Za-z0-9._:-]{1,64}")
MAX_SCREEN_PX = 8192  # sanity bound for screen sizes reported by the device
SCREENCAP_HEADER = 12  # width, height, pixel format (3 x uint32) before the raw RGBA pixels
STALE_FRAME_S = 2.0  # a scrcpy frame older than this means the stream stalled: stop acting on it
DEVICE_LINE_MIN_FIELDS = 2  # an `adb devices -l` row has at least a serial and a state
# scrcpy start-up: how often to retry the forwarded socket, and how long to wait for the first frame.
SCRCPY_CONNECT_ATTEMPTS = 60
SCRCPY_CONNECT_RETRY_S = 0.15
SCRCPY_FIRST_FRAME_TIMEOUT_S = 5.0

# A captured screen: height x width x 3, BGR channel order (OpenCV's convention), 8 bits per channel.
Frame = npt.NDArray[np.uint8]


class Capture(Protocol):
    """What the play loop needs from a screen-capture backend."""

    name: str

    def grab(self) -> Frame:
        """Return the current screen as a BGR frame."""
        ...

    def close(self) -> None:
        """Release the backend's processes and sockets."""
        ...


class AdbError(RuntimeError):
    """An adb command failed (non-zero exit status)."""


def validate_serial(serial: str) -> str:
    """Return `serial` if it looks like an adb serial; raise ValueError otherwise."""
    if not isinstance(serial, str) or not SERIAL_RE.fullmatch(serial):
        raise ValueError(f"not a valid adb serial: {serial!r}")
    return serial


def screen_coord(v: float) -> int:
    """A tap coordinate as a bounded int (taps are sent as text to `adb shell input tap`)."""
    n = int(v)
    if not 0 <= n <= MAX_SCREEN_PX:
        raise ValueError(f"tap coordinate out of range: {v}")
    return n


@overload
def adb(*args: str, serial: str | None = None, timeout: float = 10, binary: Literal[False] = False) -> str: ...


@overload
def adb(*args: str, serial: str | None = None, timeout: float = 10, binary: Literal[True]) -> bytes: ...


def adb(*args: str, serial: str | None = None, timeout: float = 10, binary: bool = False) -> str | bytes:
    """Run one adb command and return its stdout (decoded text, or raw bytes if ``binary``).

    Arguments go to adb as a list (no local shell). Raises AdbError on a non-zero exit status.
    """
    cmd = [ADB] + (["-s", validate_serial(serial)] if serial else []) + [str(x) for x in args]
    out = subprocess.run(cmd, capture_output=True, timeout=timeout, check=False)  # noqa: S603 - fixed adb binary, list args
    if out.returncode != 0:
        msg = out.stderr.decode(errors="replace").strip()[:300]
        raise AdbError(f"adb {' '.join(map(str, args[:2]))} failed ({out.returncode}): {msg}")
    return out.stdout if binary else out.stdout.decode(errors="replace")


def list_devices() -> list[dict[str, str]]:
    """Parse `adb devices -l` into dicts with serial, state and description."""
    lines = adb("devices", "-l").strip().splitlines()[1:]
    devs = []
    for ln in lines:
        parts = ln.split()
        if len(parts) >= DEVICE_LINE_MIN_FIELDS:
            devs.append({"serial": parts[0], "state": parts[1], "desc": " ".join(parts[2:])})
    return devs


def pick_serial(serial: str | None = None) -> str:
    """Return ``serial`` if given, else the first connected device; exit with a hint if none."""
    if serial:
        return validate_serial(serial)
    devs = [d for d in list_devices() if d["state"] == "device"]
    if not devs:
        raise SystemExit(
            "No ADB device in 'device' state. Run `adb devices`: 'unauthorized' means accept the "
            "USB-debugging prompt on the phone; empty means check the cable / emulator ADB setting."
        )
    return devs[0]["serial"]


def decode_screencap(raw: bytes) -> Frame:
    """Decode `screencap` output (12-byte header, then raw RGBA) into a BGR image, checking its size."""
    if len(raw) < SCREENCAP_HEADER:
        raise RuntimeError("screencap returned nothing")
    w, h, _fmt = struct.unpack("<III", raw[:SCREENCAP_HEADER])
    if not (0 < w <= MAX_SCREEN_PX and 0 < h <= MAX_SCREEN_PX):
        raise RuntimeError(f"screencap reported an implausible size {w}x{h}")
    n_px = w * h * 4
    if len(raw) < SCREENCAP_HEADER + n_px:
        raise RuntimeError(f"screencap returned {len(raw)} bytes, expected at least {SCREENCAP_HEADER + n_px}")
    img = np.frombuffer(raw[len(raw) - n_px :], dtype=np.uint8).reshape(h, w, 4)
    return np.asarray(cv2.cvtColor(img, cv2.COLOR_RGBA2BGR), dtype=np.uint8)


class ScreencapCapture:
    """Fallback: `adb exec-out screencap` (raw RGBA, skips PNG encoding on the phone)."""

    name = "screencap"

    def __init__(self, serial: str) -> None:
        self.serial = validate_serial(serial)

    def grab(self) -> Frame:
        """Capture one BGR frame."""
        raw = adb("exec-out", "screencap", serial=self.serial, binary=True, timeout=10)
        return decode_screencap(raw)

    def close(self) -> None:
        """Nothing to release; present for interface parity with ScrcpyCapture."""


def _import_av() -> ModuleType:
    """PyAV, imported on first use: it is an optional dependency that only the scrcpy path needs.

    Raises ImportError when it is not installed (pip install av); open_capture then falls back.
    """
    return importlib.import_module("av")


class ScrcpyCapture:  # pragma: no cover - needs scrcpy and a phone streaming H.264
    """Fast path: decode the scrcpy server's raw H.264 stream in a background thread.

    The server comes from a local scrcpy install and the stream is decoded with PyAV. grab()
    returns the latest decoded frame, so it never blocks on the phone.
    """

    name = "scrcpy"

    def __init__(self, serial: str, max_size: int = 1024, port: int = 27199) -> None:
        _import_av()  # fail before touching the phone if the decoder is missing
        server, scrcpy_bin = self._find_server(), shutil.which("scrcpy")
        if not server or not scrcpy_bin:
            raise RuntimeError("scrcpy / scrcpy-server not found (brew install scrcpy)")
        out = subprocess.run([scrcpy_bin, "--version"], capture_output=True, text=True, timeout=10, check=False)  # noqa: S603 - resolved binary
        version = [*out.stdout.split(), "", ""][1]
        if not re.fullmatch(r"\d+(\.\d+){1,3}", version):
            raise RuntimeError(f"could not read the scrcpy version from {out.stdout[:80]!r}")
        self.serial = validate_serial(serial)
        adb("push", server, "/data/local/tmp/scrcpy-server.jar", serial=serial)
        adb("forward", f"tcp:{port}", "localabstract:scrcpy", serial=serial)
        self.proc = subprocess.Popen(  # noqa: S603 - fixed adb binary and arguments; version checked above
            [
                ADB,
                "-s",
                serial,
                "shell",
                "CLASSPATH=/data/local/tmp/scrcpy-server.jar",
                "app_process",
                "/",
                "com.genymobile.scrcpy.Server",
                version,
                "tunnel_forward=true",
                "audio=false",
                "control=false",
                "raw_stream=true",
                f"max_size={max_size}",
                "max_fps=30",
                "video_codec=h264",
                "cleanup=true",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        # `adb forward` accepts the TCP connection even before the server listens, then
        # closes it; retry until the first real bytes of the stream arrive.
        stream = self._connect(port)
        if stream is None:
            self.proc.kill()
            raise RuntimeError("could not connect to scrcpy server")
        self.sock, self.first = stream
        self.frame: Frame | None = None
        self.frame_time = 0.0  # time.time() of the latest decoded frame
        self.running = True
        self.t = threading.Thread(target=self._loop, daemon=True)
        self.t.start()
        t0 = time.time()
        while self.frame is None and time.time() - t0 < SCRCPY_FIRST_FRAME_TIMEOUT_S:
            time.sleep(0.02)
        if self.frame is None:
            self.close()
            raise RuntimeError("scrcpy produced no frames")

    @staticmethod
    def _connect(port: int) -> tuple[socket.socket, bytes] | None:
        """Connect to the forwarded stream; returns the socket and its first bytes, or None on failure."""
        for _ in range(SCRCPY_CONNECT_ATTEMPTS):
            try:
                s = socket.create_connection(("127.0.0.1", port), timeout=2)
                s.settimeout(2)
                data = s.recv(1 << 16)
                if data:
                    s.settimeout(None)
                    return s, data
                s.close()
            except OSError:
                pass
            time.sleep(SCRCPY_CONNECT_RETRY_S)
        return None

    @staticmethod
    def _find_server() -> str | None:
        """Path of the scrcpy-server binary shipped with a local scrcpy install, if there is one."""
        for p in [
            "/opt/homebrew/share/scrcpy/scrcpy-server",
            "/usr/local/share/scrcpy/scrcpy-server",
            "/usr/share/scrcpy/scrcpy-server",
        ]:
            if Path(p).exists():
                return p
        return None

    def _loop(self) -> None:
        """Decoder thread: parse the H.264 byte stream and keep only the newest frame."""
        av = _import_av()
        codec = av.CodecContext.create("h264", "r")
        data = self.first
        while self.running:
            if not data:
                try:
                    data = self.sock.recv(1 << 16)
                except OSError:
                    break
                if not data:
                    break
            for pkt in codec.parse(data):
                for fr in codec.decode(pkt):
                    self.frame = fr.to_ndarray(format="bgr24")
                    self.frame_time = time.time()
            data = b""

    def grab(self) -> Frame:
        """Return a copy of the most recently decoded frame; raise if the stream has stalled.

        A static screen still sends frames now and then, so a frame older than STALE_FRAME_S means
        the decoder or the phone link died. Raising stops the play loop instead of letting it keep
        deciding (and tapping) on a frozen picture.
        """
        if not self.running or time.time() - self.frame_time > STALE_FRAME_S:
            raise RuntimeError(f"scrcpy stream stalled (last frame {time.time() - self.frame_time:.1f} s ago)")
        assert self.frame is not None  # __init__ only returns once the first frame has arrived
        return self.frame.copy()

    def close(self) -> None:
        """Stop the decoder thread and the on-device server, and reap the adb process."""
        self.running = False
        # Socket may already be closed by the peer and the process may have exited.
        with contextlib.suppress(OSError):
            self.sock.close()
        with contextlib.suppress(OSError):
            self.proc.kill()
        with contextlib.suppress(subprocess.TimeoutExpired):
            self.proc.wait(timeout=2)
        if getattr(self, "t", None) is not None and self.t is not threading.current_thread():
            self.t.join(timeout=2)


def open_capture(serial: str, prefer: str = "auto") -> ScrcpyCapture | ScreencapCapture:
    """Open the fastest available capture backend (scrcpy if allowed and working, else screencap)."""
    if prefer in ("auto", "scrcpy") and shutil.which("scrcpy"):
        try:
            return ScrcpyCapture(serial)
        except (RuntimeError, OSError, ImportError, subprocess.SubprocessError) as e:  # fall back, but say why
            log.warning("scrcpy unavailable (%s); falling back to adb screencap", e)
    return ScreencapCapture(serial)


class Tapper:
    """Persistent `adb shell` so each tap doesn't pay process start-up."""

    def __init__(self, serial: str) -> None:
        cmd = [ADB, "-s", validate_serial(serial), "shell"]
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, text=True, bufsize=1)  # noqa: S603 - fixed adb binary
        assert self.p.stdin is not None  # opened as a pipe just above
        self.stdin: IO[str] = self.p.stdin

    def tap(self, x: float, y: float) -> None:
        """Tap device coordinates (x, y); only bounded integers ever reach the device shell."""
        self.stdin.write(f"input tap {screen_coord(x)} {screen_coord(y)}\n")
        self.stdin.flush()

    def close(self) -> None:
        """Exit the shell, killing it if it does not exit promptly."""
        try:
            self.stdin.write("exit\n")
            self.stdin.flush()
            self.p.wait(timeout=2)
        except (OSError, ValueError, subprocess.TimeoutExpired):  # pipe already closed, or shell hung
            self.p.kill()
            self.p.wait(timeout=2)


def screen_size(serial: str) -> tuple[int, int]:
    """Device screen size (w, h) in pixels, preferring the override size if one is set."""
    out = adb("shell", "wm", "size", serial=serial)
    nums = [ln.split(":")[-1].strip() for ln in out.splitlines() if "size" in ln]
    w, h = map(int, nums[-1].split("x"))
    return w, h


def main() -> None:  # pragma: no cover - interactive, needs a phone
    """List devices, measure capture latency and save one frame to config/last_frame.png."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--serial")
    ap.add_argument("--capture", default="auto", choices=["auto", "scrcpy", "screencap"])
    ap.add_argument("--n", type=int, default=10)
    a = ap.parse_args()
    # The report is this command's output: send it, undecorated, to stdout.
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    log.info("adb devices:")
    for d in list_devices():
        log.info("  %-24s %-12s %s", d["serial"], d["state"], d["desc"])
    serial = pick_serial(a.serial)
    log.info("using %s, screen %s", serial, screen_size(serial))
    cap = open_capture(serial, a.capture)
    lat = []
    for _ in range(a.n):
        t0 = time.time()
        img = cap.grab()
        lat.append((time.time() - t0) * 1000)
        if cap.name == "scrcpy":
            time.sleep(1 / 30)
    if isinstance(cap, ScrcpyCapture):
        # grab() just copies the latest decoded frame; report delivered fps and frame age instead
        seen: set[float] = set()
        ages: list[float] = []
        t_end = time.time() + 3
        while time.time() < t_end:
            seen.add(cap.frame_time)
            ages.append((time.time() - cap.frame_time) * 1000)
            time.sleep(0.005)
        log.info(
            "capture=%s: grab %.1f ms, stream %.0f fps (static screens send fewer), "
            "decoded-frame age median %.0f ms (+ encoder/transport delay on the device)",
            cap.name,
            np.median(lat),
            len(seen) / 3,
            np.median(ages),
        )
    else:
        log.info(
            "capture=%s: median %.0f ms, min %.0f, max %.0f over %d grabs",
            cap.name,
            np.median(lat),
            min(lat),
            max(lat),
            a.n,
        )
    out = ROOT / "config" / "last_frame.png"
    out.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(out), img)
    log.info("frame %dx%d saved to %s", img.shape[1], img.shape[0], out)
    cap.close()


if __name__ == "__main__":
    main()
