"""Accessibility regressions: colour contrast, non-colour encodings, widget labels, table headers."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from dashboard import data

APP = str(Path(__file__).resolve().parent.parent / "dashboard" / "app.py")
LIGHT_BACKGROUND = "#ffffff"  # Streamlit's light theme
DARK_BACKGROUND = "#0e1117"  # Streamlit's dark theme
MIN_GRAPHICS_CONTRAST = 3.0  # WCAG 2.2 SC 1.4.11 (non-text contrast)


def relative_luminance(colour: str) -> float:
    """WCAG relative luminance of an sRGB colour written as #rrggbb."""
    channels = [int(colour.lstrip("#")[i : i + 2], 16) / 255 for i in (0, 2, 4)]
    linear = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def contrast_ratio(first: str, second: str) -> float:
    """WCAG contrast ratio between two colours (1 to 21)."""
    hi, lo = sorted((relative_luminance(first), relative_luminance(second)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


@pytest.fixture(scope="module")
def app() -> AppTest:
    return AppTest.from_file(APP, default_timeout=60).run()


def test_contrast_function_matches_known_values():
    assert contrast_ratio("#000000", "#ffffff") == pytest.approx(21.0)
    assert contrast_ratio("#777777", "#ffffff") == pytest.approx(4.48, abs=0.01)


@pytest.mark.parametrize("background", [LIGHT_BACKGROUND, DARK_BACKGROUND])
def test_phase_colours_meet_non_text_contrast_on_both_themes(background):
    for phase, colour in data.PHASE_COLORS.items():
        assert contrast_ratio(colour, background) >= MIN_GRAPHICS_CONTRAST, (phase, colour, background)


def test_phases_are_also_told_apart_by_marker_shape():
    assert set(data.PHASE_SHAPES) == set(data.PHASE_COLORS) == set(data.PHASE_LABEL)
    assert len(set(data.PHASE_SHAPES.values())) == len(data.PHASE_SHAPES)


def test_table_headers_are_human_readable():
    for key, label in data.COLUMN_LABELS.items():
        assert "_" not in label, key
        assert label[0].isupper(), key


def test_every_widget_has_a_visible_label(app):
    assert not app.exception
    widgets = [*app.toggle, *app.select_slider, *app.button]
    assert widgets
    for widget in widgets:
        assert widget.label.strip()
        assert widget.proto.label_visibility.value == 0  # 0 = visible


def test_live_updates_can_be_paused(app):
    toggle = next(t for t in app.toggle if t.label == "Pause live updates")
    assert toggle.help  # the purpose is explained
    assert not toggle.set_value(True).run().exception


def test_missing_data_shows_a_message_instead_of_an_error(tmp_path, monkeypatch):
    for name in ("METRICS", "LIVE", "LIVE_STATE", "LIVE_FRAME", "EVAL_FINAL", "EVAL_INIT", "TEST_FINAL", "LATENCY"):
        monkeypatch.setattr(data, name, tmp_path / f"missing_{name.lower()}")
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    messages = " ".join(i.value for i in at.info)
    for expected in ("No held-out evaluation yet", "No training metrics yet", "No live feed", "No live data yet"):
        assert expected in messages
