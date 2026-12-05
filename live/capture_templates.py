"""Capture + label hand-card templates (once per deck).

During a Training Camp match:
    python -m live.capture_templates --deck knight,archers,giant,fireball,musketeer,mini-pekka,baby-dragon,arrows
Press SPACE to grab the 4 hand slots. For each crop, type its number from the deck list
(or Enter to skip). Repeat after playing cards until every deck card has 1-3 templates.
Press q to finish. Crops are saved to templates/hand/<card_id>/<n>.png
"""

from __future__ import annotations

import argparse
import time
from typing import TYPE_CHECKING

import cv2

from live.calibrate import Calibration
from live.device import open_capture, pick_serial
from live.obs_builder import CARD_IDS
from live.perception import N_HAND_SLOTS, TEMPLATES

if TYPE_CHECKING:
    from live.device import Frame

THUMB_W, THUMB_H = 128, 160  # size each hand crop is shown at in the labelling window


def _show_hand(crops: list[Frame]) -> None:
    """Show the slot crops side by side, numbered 1..4, in the labelling window."""
    strip = cv2.hconcat([cv2.resize(c, (THUMB_W, THUMB_H)) for c in crops])
    for s in range(len(crops)):
        cv2.putText(strip, str(s + 1), (s * THUMB_W + 6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.imshow("hand (SPACE=label, q=quit)", strip)


def _label_crops(crops: list[Frame], deck: list[str]) -> None:
    """Ask on the terminal which deck card each crop shows and save the labelled ones as templates."""
    for s, c in enumerate(crops):
        ans = input(f"slot {s + 1} card number (0-{len(deck) - 1}, Enter=skip): ").strip()
        if ans.isdigit() and int(ans) < len(deck):
            d = TEMPLATES / deck[int(ans)]
            d.mkdir(parents=True, exist_ok=True)
            f = d / f"{int(time.time() * 1000)}_{s}.png"
            cv2.imwrite(str(f), c)
            print("  saved", f.relative_to(TEMPLATES.parent.parent))
    have = {c: len(list((TEMPLATES / c).glob("*.png"))) if (TEMPLATES / c).exists() else 0 for c in deck}
    print("templates per card:", have)


def main() -> None:
    """Show the four hand crops live and save the ones the operator labels as templates."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--deck", default="knight,archers,giant,fireball,musketeer,mini-pekka,baby-dragon,arrows")
    ap.add_argument("--serial")
    a = ap.parse_args()
    deck = a.deck.split(",")
    unknown = [c for c in deck if c not in CARD_IDS]  # card ids become folder names under templates/hand/
    if unknown:
        ap.error(f"unknown card ids {unknown}; choose from config/cards.json")
    cal0 = Calibration.load()
    cap = open_capture(pick_serial(a.serial))
    print("deck:", ", ".join(f"{i}={c}" for i, c in enumerate(deck)))
    while True:
        img = cap.grab()
        cal = cal0.for_image(img)
        crops = [cal.hand_crop(img, s) for s in range(N_HAND_SLOTS)]
        _show_hand(crops)
        k = cv2.waitKey(50) & 0xFF
        if k == ord("q"):
            break
        if k == ord(" "):
            _label_crops(crops, deck)
    cap.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
