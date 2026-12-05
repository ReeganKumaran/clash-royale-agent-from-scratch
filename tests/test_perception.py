"""Screen reading on synthetic frames: calibration geometry, elixir, hand, tower HP, badges and screen type."""

import cv2
import numpy as np
import pytest

from live import perception
from live.perception import (
    HandMatcher,
    read_elixir,
    tower_bar_hp,
)
from tests.support import (
    CAL,
    DECK,
    ENEMY_BADGE_HSV,
    ENEMY_BAR_HSV,
    ENEMY_ROOF_HSV,
    MY_BADGE_HSV,
    battle_frame,
    blank_frame,
    draw_badge,
    fill_tiles,
)


def test_tile_pixel_roundtrip():
    for x, y in [(0, 0), (9, 16), (17.5, 31.5), (3.5, 25.5)]:
        px = CAL.tile_to_px(x, y)
        assert np.allclose(CAL.px_to_tile(*px), (x, y), atol=1e-6)
    assert np.allclose(CAL.tile_center_px(0, 0), (40 + 1000 / 36, 200 + 1600 / 64))


def test_elixir_reading():
    for true in [0, 2.5, 5, 7.3, 10]:
        img = np.full((2400, 1080, 3), 40, np.uint8)
        x1 = int(260 + (1000 - 260) * true / 10)
        if true > 0:
            cv2.rectangle(img, (260, 2240), (x1, 2260), (200, 40, 200), -1)  # BGR magenta-purple
        assert abs(read_elixir(img, CAL) - true) <= 0.2, (true, read_elixir(img, CAL))


def test_scaled_calibration():
    s = CAL.scaled_to(540, 1200)
    assert np.allclose(s.tile_to_px(9, 16), np.array(CAL.tile_to_px(9, 16)) / 2)


def test_hand_matcher_with_synthetic_templates(tmp_path, monkeypatch):
    import live.perception as lp

    card_dir = tmp_path / "knight"
    card_dir.mkdir()
    crop = np.zeros((80, 64, 3), np.uint8)
    cv2.rectangle(crop, (10, 10), (54, 70), (20, 180, 240), -1)
    cv2.imwrite(str(card_dir / "0.png"), crop)
    monkeypatch.setattr(lp, "TEMPLATES", tmp_path)

    hm = HandMatcher(deck=["knight"], threshold=0.5)
    card, score = hm.match(crop)
    assert card == "knight"
    assert score > 0.5
    assert hm.match(np.zeros((0, 0, 3), np.uint8)) == (None, 0.0)


def test_blank_screen_is_not_a_battle_and_reports_nothing():
    img = blank_frame()
    scr = perception.screen_state(img, CAL)
    assert scr == {"arena": False, "hud": False, "dialog": False, "water": 0.0, "bar": 0.0, "bubble": 0.0}
    assert perception.enemy_units(img, CAL) == []
    per = perception.Perceiver(CAL, DECK)
    p = per(img)
    assert p["units"] == []
    assert p["elixir"] == 0.0
    assert p["towers"] == {"my": [1.0, 1.0, 1.0], "enemy": [1.0, 1.0, 1.0]}  # no HUD: towers are not re-read
    assert per.gone_since == {"my": [None, None], "enemy": [None, None]}


def test_tutorial_bubble_counts_as_a_dialog_only_over_the_arena():
    roi = (100, 1900, 900, 2100)
    img = battle_frame([])
    cv2.rectangle(img, roi[:2], roi[2:], (255, 255, 255), -1)
    assert perception.screen_state(img, CAL, roi)["dialog"]
    assert not perception.screen_state(img, CAL)["dialog"]
    menu = blank_frame()
    cv2.rectangle(menu, roi[:2], roi[2:], (255, 255, 255), -1)
    scr = perception.screen_state(menu, CAL, roi)
    assert scr["bubble"] >= 0.7
    assert not scr["dialog"]  # a white panel without the river behind it is a menu, not the tutorial


def enemy_left_bar(filled_from: float, filled_to: float):
    """A frame with the left enemy princess tower's health bar filled between two fractions of its width."""
    img = blank_frame()
    x0, x1, y0, y1 = perception.TOWER_BAR["enemy"]
    tx, ty = perception.TOWER_POS["enemy"][0]
    width = x1 - x0
    fill_tiles(img, tx + x0 + width * filled_from, ty + y0, tx + x0 + width * filled_to, ty + y1, ENEMY_BAR_HSV)
    return img


@pytest.mark.parametrize(("filled", "expected"), [((0, 1), 1.0), ((0, 0.5), 0.5), ((0, 0.1), 0.1), ((0.4, 1), None)])
def test_tower_hp_is_the_width_of_a_left_anchored_bar(filled, expected):
    hp = tower_bar_hp(enemy_left_bar(*filled), CAL, "enemy", 0)
    assert hp == (None if expected is None else pytest.approx(expected, abs=0.05))


def test_tower_hp_is_unknown_without_a_measurable_bar():
    full = enemy_left_bar(0, 1)
    assert tower_bar_hp(full, CAL, "enemy", 1) is None  # the other tower has no bar drawn
    assert tower_bar_hp(full, CAL, "enemy", 2) is None  # king tower bars are not measured
    small = np.zeros((90, 40, 3), np.uint8)
    assert tower_bar_hp(small, CAL.for_image(small), "enemy", 0) is None  # too few pixels to trust
    assert perception.tower_roof(np.zeros((100, 1080, 3), np.uint8), CAL, "my", 0) == 1.0  # off-screen: assume standing


def test_princess_tower_falls_only_after_its_roof_stays_missing(monkeypatch):
    img = battle_frame([])
    bx0, bx1, by0, by1 = perception.TOWER_BAR["enemy"]
    tx, ty = perception.TOWER_POS["enemy"][0]
    fill_tiles(img, tx + bx0, ty + by0, tx + bx0 + (bx1 - bx0) / 2, ty + by1, ENEMY_BAR_HSV)
    fill_tiles(img, tx - 1.3, ty - 2.4, tx + 1.3, ty + 0.3, ENEMY_ROOF_HSV)
    per = perception.Perceiver(CAL, DECK)
    first = per(img)["towers"]
    assert first["enemy"] == [pytest.approx(0.5, abs=0.05), 1.0, 1.0]  # one missing-roof frame destroys nothing
    assert first["my"] == [1.0, 1.0, 1.0]
    later = perception.time.time() + perception.ROOF_GONE_HOLD_S + 0.5
    monkeypatch.setattr(perception.time, "time", lambda: later)
    towers = per(img)["towers"]
    assert towers["enemy"] == [
        pytest.approx(0.5, abs=0.05),
        0.0,
        1.0,
    ]  # roofed tower and king stand
    assert towers["my"] == [0.0, 0.0, 1.0]
    per.reset_clock()
    assert per.towers == {"my": [1.0, 1.0, 1.0], "enemy": [1.0, 1.0, 1.0]}
    assert per.gone_since["my"] == [None, None]


def test_badge_detector_ignores_blobs_that_are_not_badges():
    img = blank_frame()
    draw_badge(img, 9.0, 12.0)
    draw_badge(img, 4.0, 22.0, MY_BADGE_HSV)
    draw_badge(img, 9.0, 0.2)  # above the arena: not a troop
    fill_tiles(img, 12, 20, 15, 23, ENEMY_BADGE_HSV)  # a 3-tile red blob: far too big
    fill_tiles(img, 2.0, 9.72, 4.5, 10.28, ENEMY_BADGE_HSV)  # a badge with its health bar attached
    units = perception.detect_badges(img, CAL)
    found = sorted((u["side"], round(u["x"], 1), round(u["y"])) for u in units)
    assert found == [("enemy", 2.3, 11), ("enemy", 9.0, 12), ("my", 4.0, 22)]
    assert all(u["card"] == "knight" for u in units)
    assert all(u["hp"] == 1.0 for u in units)
    p = {"units": units, "hand": [None] * 4, "hand_scores": [0.0] * 4, "elixir": 0.0, "next_card": None, "time": 0.0}
    p |= {"towers": {"my": [1.0] * 3, "enemy": [1.0] * 3}, "perceive_ms": 1.0, "cal": CAL}
    drawn = perception.draw_perception(img, p)
    assert drawn.shape == img.shape
    assert not np.array_equal(drawn, img)
    assert not np.array_equal(drawn, perception.draw_perception(img, p, fps=30.0))  # the FPS line is extra


def test_corrupt_template_files_are_skipped(tmp_path, monkeypatch):
    (tmp_path / "knight").mkdir()
    (tmp_path / "knight" / "broken.png").write_bytes(b"not a png")
    monkeypatch.setattr(perception, "TEMPLATES", tmp_path)
    assert perception.HandMatcher(["knight"]).templates == []
