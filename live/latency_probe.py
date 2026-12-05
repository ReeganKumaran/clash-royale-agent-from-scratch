"""Measure end-to-end visual latency from a screen change to the frame that shows it.

A change is issued over adb (open/close the notification shade) and timed until the captured
frame reflects it, so the figure includes the adb command, device render, encode/transfer and
decode.
"""

from __future__ import annotations

import argparse
import subprocess
import time
from typing import TYPE_CHECKING

import numpy as np

from agent.common import positive_int
from live.device import ADB, open_capture, pick_serial

if TYPE_CHECKING:
    import numpy.typing as npt

    from live.device import Frame

CHANGE_TIMEOUT_S = 5  # give up on one open/close if the frame has not changed by then
# Mean absolute difference (0..255 scale, on the 1/8-scale copy) that counts as "the shade moved".
CHANGE_MEAN_ABS_DIFF = 6


def small(im: Frame) -> npt.NDArray[np.int16]:
    """Cheap 1/8-scale signed copy, so frame differences don't wrap around uint8."""
    return im[::8, ::8].astype(np.int16)


def main() -> None:
    """Run the probe on the connected device and print latency statistics."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--serial")
    ap.add_argument("--capture", default="auto")
    ap.add_argument("--n", type=positive_int, default=6)
    a = ap.parse_args()
    serial = pick_serial(a.serial)  # validated adb serial
    cap = open_capture(serial, a.capture)
    sh = subprocess.Popen([ADB, "-s", serial, "shell"], stdin=subprocess.PIPE, text=True, bufsize=1)  # noqa: S603 - fixed adb binary
    assert sh.stdin is not None  # opened as a pipe just above
    res: list[float] = []
    try:
        for i in range(a.n):
            cmd = "expand-notifications" if i % 2 == 0 else "collapse"
            time.sleep(1.2)
            ref = small(cap.grab())
            t0 = time.time()
            sh.stdin.write(f"cmd statusbar {cmd}\n")
            sh.stdin.flush()
            while time.time() - t0 < CHANGE_TIMEOUT_S:
                if np.abs(small(cap.grab()) - ref).mean() > CHANGE_MEAN_ABS_DIFF:
                    res.append((time.time() - t0) * 1000)
                    break
                if cap.name == "scrcpy":
                    time.sleep(0.003)
        sh.stdin.write("cmd statusbar collapse\nexit\n")
        sh.stdin.flush()
    finally:
        cap.close()
        try:
            sh.wait(timeout=5)
        except subprocess.TimeoutExpired:
            sh.kill()
            sh.wait(timeout=5)
    if not res:
        raise SystemExit("no screen change detected; is the device unlocked?")
    print(
        f"capture={cap.name}: change-to-frame latency median {np.median(res):.0f} ms "
        f"(min {min(res):.0f}, max {max(res):.0f}, n={len(res)})"
    )


if __name__ == "__main__":
    main()
