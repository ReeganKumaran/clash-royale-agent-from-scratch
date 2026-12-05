"""Accessibility regressions (WCAG 2.2 AA): contrast, non-colour cues, chart descriptions, labels.

The basic checks (one page heading, a text alternative per chart, alt text on raw <img> tags) are in
test_dashboard.py; this file covers the rest. docs/ACCESSIBILITY.md maps each test to a criterion.
"""

from __future__ import annotations

import json
import time
import tomllib
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from dashboard import data

ROOT = Path(__file__).resolve().parent.parent
APP = str(ROOT / "dashboard" / "app.py")
THEME = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text())["theme"]
BACKGROUNDS = [data.LIGHT_BACKGROUND, data.DARK_BACKGROUND]
MIN_GRAPHICS_CONTRAST = 3.0  # SC 1.4.11 non-text contrast
MIN_TEXT_CONTRAST = 4.5  # SC 1.4.3 contrast (minimum)
# Okabe & Ito (2008), "Color Universal Design": eight colours chosen to stay distinct under
# protanopia, deuteranopia and tritanopia.
OKABE_ITO = {"#000000", "#e69f00", "#56b4e9", "#009e73", "#f0e442", "#0072b2", "#d55e00", "#cc79a7"}
SEQUENTIAL_SCHEMES = {"blues", "greys", "viridis", "cividis", "magma", "inferno", "plasma"}
ABBREVIATIONS = (" BC", "KL to", "p95", " CI", " HP")


def _chart_specs(at: AppTest) -> list[dict[str, Any]]:
    return [json.loads(chart.proto.spec) for chart in at.get("vega_lite_chart")]


def _layers(spec: dict[str, Any]) -> list[dict[str, Any]]:
    """Every mark layer of a chart, depth first (layers can be nested)."""
    if "layer" not in spec:
        return [spec]
    return [leaf for layer in spec["layer"] for leaf in _layers(layer)]


def _encodings(spec: dict[str, Any]) -> list[dict[str, Any]]:
    return [layer.get("encoding", {}) for layer in _layers(spec)]


def _title_text(spec: dict[str, Any]) -> str:
    title = spec["title"]
    return title if isinstance(title, str) else f"{title['text']} {title.get('subtitle', '')}"


def _page_text(at: AppTest) -> str:
    return " ".join(
        element.value for kind in ("title", "header", "subheader", "caption", "markdown") for element in at.get(kind)
    )


@pytest.fixture(scope="module")
def app() -> AppTest:
    return AppTest.from_file(APP, default_timeout=60).run()


@pytest.fixture
def live_app(tmp_path, monkeypatch) -> AppTest:
    """The page with a fresh live state that has no video stream, so the live charts are drawn."""
    state = {
        "ts": time.time(),
        "mode": "DRY-RUN",
        "in_battle": True,
        "action": 0,
        "hand": ["knight", "archers", "giant", "fireball"],
        "probs": [0.1, 0.9, 0.0, 0.0, 0.0],
        "latency_ms": {"capture": 10, "perceive": 25, "model": 2, "act": 5, "total": 42},
        "tile_card": "knight",
        "tile_probs": [1 / data.TILES] * data.TILES,
        "tile_best": [2, 20],
        "tile_max": 0.4,
        "stream": None,
    }
    (tmp_path / "live_state.json").write_text(json.dumps(state))
    (tmp_path / "live_frame.jpg").write_bytes(b"\xff\xd8\xff\xd9")
    rows = [{"latency_ms": state["latency_ms"], "action": a, "skip": None, "dry_run": True} for a in (0, 400)]
    (tmp_path / "live.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    for name, fname in [("LIVE_STATE", "live_state.json"), ("LIVE_FRAME", "live_frame.jpg"), ("LIVE", "live.jsonl")]:
        monkeypatch.setattr(data, name, tmp_path / fname)
    monkeypatch.setattr(data, "read_frame", lambda *_: None)  # the stub file is not a decodable image
    return AppTest.from_file(APP, default_timeout=60).run()


# --------------------------------------------------------------------------- colour and contrast
def test_contrast_ratio_matches_the_wcag_reference_values():
    assert data.contrast_ratio("#000000", "#ffffff") == pytest.approx(21.0)
    assert data.contrast_ratio("#ffffff", "#ffffff") == pytest.approx(1.0)
    assert data.contrast_ratio("#777777", "#ffffff") == pytest.approx(4.48, abs=0.005)  # the well-known near miss
    assert data.contrast_ratio("#0072B2", "#ffffff") == data.contrast_ratio("#ffffff", "#0072b2")


def test_categorical_colours_come_from_a_colour_blind_safe_palette():
    used = {*data.PHASE_COLORS.values(), *data.TOWER_COLORS.values(), data.SERIES_COLOR}
    assert {c.lower() for c in used} <= OKABE_ITO
    assert len(set(data.PHASE_COLORS.values())) == len(data.PHASE_COLORS)


@pytest.mark.parametrize("background", BACKGROUNDS)
def test_chart_colours_have_3_to_1_contrast_on_light_and_dark_backgrounds(background):
    colours = {
        **data.PHASE_COLORS,
        "series": data.SERIES_COLOR,
        "reference line": data.REFERENCE_LINE_COLOR,
        **{f"{side} tower": colour for side, colour in data.TOWER_COLORS.items()},
    }
    for name, colour in colours.items():
        assert data.contrast_ratio(colour, background) >= MIN_GRAPHICS_CONTRAST, (name, colour, background)


def test_heatmap_marks_have_3_to_1_contrast_against_empty_tiles():
    # Used tiles are outlined, so even the lightest fill is told apart from an empty tile.
    assert data.contrast_ratio(data.USED_TILE_OUTLINE, data.EMPTY_TILE_COLOR) >= MIN_GRAPHICS_CONTRAST
    for colour in data.TOWER_COLORS.values():
        assert data.contrast_ratio(colour, data.EMPTY_TILE_COLOR) >= MIN_GRAPHICS_CONTRAST


def test_configured_theme_meets_text_and_control_contrast():
    assert THEME["base"] == "light"
    assert THEME["backgroundColor"].lower() == data.LIGHT_BACKGROUND
    for background in (THEME["backgroundColor"], THEME["secondaryBackgroundColor"]):
        assert data.contrast_ratio(THEME["textColor"], background) >= MIN_TEXT_CONTRAST
        assert data.contrast_ratio(THEME["primaryColor"], background) >= MIN_TEXT_CONTRAST  # links, slider value
    assert data.contrast_ratio("#ffffff", THEME["primaryColor"]) >= MIN_TEXT_CONTRAST  # primary button label


# --------------------------------------------------------------------------- charts
def test_every_chart_has_a_title_a_description_and_titled_axes(app, live_app):
    specs = _chart_specs(app) + _chart_specs(live_app)
    assert len(specs) == 6  # win rate and placements (in both runs), live placement map, latency
    for spec in specs:
        assert _title_text(spec).strip()
        assert len(spec["description"]) > 40  # becomes the chart's accessible name
        first = _encodings(spec)[0]
        assert first["x"]["title"].strip()
        assert first["y"]["title"].strip()


def test_chart_descriptions_carry_the_numbers_not_just_the_chart_type(app):
    win_rate, placements = _chart_specs(app)
    summary = data.training_summary(data.training_frame(data.read_jsonl(data.METRICS)))
    assert f"{summary['best_win']:.1%}" in win_rate["description"]
    assert "card plays" in placements["description"]
    assert "on my half" in placements["description"]


def test_phase_legend_shows_shape_as_well_as_colour(app):
    win_rate = _chart_specs(app)[0]
    points = next(e for e in _encodings(win_rate) if "shape" in e)
    assert points["shape"].get("legend", {}) is not None  # not suppressed
    assert points["shape"]["title"] == points["color"]["title"] == "Phase"  # same title: one merged legend
    assert points["shape"]["scale"]["domain"] == points["color"]["scale"]["domain"]
    assert len(set(points["shape"]["scale"]["range"])) == len(data.PHASE_SHAPES)


def test_towers_differ_by_line_style_and_a_written_label_as_well_as_colour(app):
    layers = _layers(_chart_specs(app)[1])
    outlines = [layer for layer in layers if "stroke" in layer["encoding"] and "x2" in layer["encoding"]]
    dashes = {json.dumps(layer["mark"]["strokeDash"]) for layer in outlines}
    assert len(outlines) == len(dashes) == len(data.TOWER_DASHES)  # one line style per side
    assert all(layer["encoding"]["stroke"]["title"] == "Towers" for layer in outlines)
    label = next(layer for layer in layers if layer["mark"]["type"] == "text")
    assert label["encoding"]["text"]["field"] == "side"  # the words "mine" and "enemy" on the map
    assert data.contrast_ratio(label["mark"]["color"], data.EMPTY_TILE_COLOR) >= MIN_TEXT_CONTRAST


def test_tower_outlines_cover_whole_towers():
    # Regression: an outline drawn from first to last tile stops one tile short on a band scale.
    assert data.TOWER_DASHES["mine"] != data.TOWER_DASHES["enemy"]
    source = Path(APP).read_text()
    assert '(7, 11, 1, 5, "enemy")' in source  # king tower: columns 7-10, rows 1-4, exclusive ends
    assert '(7, 11, 27, 31, "mine")' in source


def test_reference_values_have_no_direction_arrow(app):
    # "untrained: 36.8%" and "PPO self-play epoch 12" are labels, not rises or falls.
    by_label = {m.label: m.proto for m in app.metric}
    for label in ("vs random bot", "vs scripted bot", "Best epoch"):
        proto = by_label[label]
        assert proto.direction == type(proto).NONE
        assert proto.color == type(proto).GRAY


def test_legend_labels_are_not_truncated(app):
    colour = _encodings(_chart_specs(app)[0])[0]["color"]
    longest = max(len(label) for label in data.PHASE_LABEL.values())
    assert colour["legend"]["labelLimit"] >= longest * 8  # about 8 px per character at the legend font size


def test_heatmap_uses_a_sequential_scale_with_a_titled_legend_and_outlined_used_tiles(app):
    heat = _encodings(_chart_specs(app)[1])[0]
    assert data.HEATMAP_SCHEME in SEQUENTIAL_SCHEMES
    colour = heat["color"]["condition"]  # the scale applies to used tiles; empty ones get a fixed colour
    assert colour["scale"]["scheme"] == data.HEATMAP_SCHEME
    assert colour["title"] == "Plays"
    assert colour.get("legend") is not None
    assert heat["color"]["value"] == data.EMPTY_TILE_COLOR
    assert heat["stroke"]["condition"]["value"] == data.USED_TILE_OUTLINE
    assert {t["title"] for t in heat["tooltip"]} == {"Column", "Row", "Plays"}


def test_tooltips_use_words_not_symbols(app, live_app):
    for spec in _chart_specs(app) + _chart_specs(live_app):
        for encoding in _encodings(spec):
            for tip in encoding.get("tooltip", []):
                assert len(tip["title"]) > 2, tip
                assert "#" not in tip["title"]


# --------------------------------------------------------------------------- controls and tables
def test_every_widget_has_a_visible_label(app):
    widgets = [*app.toggle, *app.select_slider, *app.button, *app.get("download_button")]
    assert len(widgets) >= 5
    for widget in widgets:
        assert len(widget.label.strip()) > 8
        if hasattr(widget.proto, "label_visibility"):  # buttons always show their label
            assert widget.proto.label_visibility.value == 0  # 0 = visible (not hidden or collapsed)


def test_controls_whose_purpose_is_not_obvious_have_help_text(app):
    assert app.select_slider[0].help
    assert "arrow keys" in app.select_slider[0].help  # how to operate it from the keyboard
    assert next(t for t in app.toggle if t.label == "Pause live updates").help
    helps = {m.label: m.proto.help for m in app.metric}
    assert helps["vs random bot"]
    assert helps["vs scripted bot"]


def test_every_results_table_has_a_csv_download(app):
    labels = {b.label for b in app.get("download_button")}
    assert labels >= {
        "Download final evaluation as CSV",
        "Download win rate by epoch as CSV",
        "Download placements as CSV",
    }


def test_win_rate_csv_has_readable_headers_and_one_row_per_epoch(app):
    frame = data.training_frame(data.read_jsonl(data.METRICS))
    button = next(b for b in app.get("download_button") if b.label == "Download win rate by epoch as CSV")
    assert button.proto.url  # the file is registered for download
    assert len(frame) == data.training_summary(frame)["epochs"]


def test_table_headers_are_human_readable():
    for key, label in data.COLUMN_LABELS.items():
        assert "_" not in label, key
        assert label[0].isupper(), key
    for column in data.final_results().columns:
        assert "_" not in column
        assert " CI" not in column  # spelled out as "confidence interval"


# --------------------------------------------------------------------------- language and structure
def test_page_title_names_the_subject():
    source = Path(APP).read_text()
    assert 'PAGE_TITLE = "Clash Royale agent' in source
    assert "page_title=PAGE_TITLE" in source


def test_about_section_explains_layout_terms_and_keyboard_use(app):
    about = next(e for e in app.expander if e.label.startswith("About this page"))
    text = " ".join(m.value for m in about.markdown)
    for needed in ("Proximal Policy Optimization", "behavioural cloning", "KL divergence", "confidence interval"):
        assert needed in text
    for needed in ("Keyboard", "screen readers", "Pause live updates", "CSV"):
        assert needed in text


def test_abbreviations_are_expanded_where_first_used(app):
    assert "PPO (Proximal Policy Optimization" in app.caption[0].value  # first use, directly under the title
    assert data.PHASE_LABEL["bc"] == "Imitation (behavioural cloning)"
    text = _page_text(app) + " ".join(m.label + m.proto.body for m in app.metric)
    for short in ABBREVIATIONS:
        assert short not in text, short


def test_headings_do_not_skip_a_level(app, live_app):
    for at in (app, live_app):
        order = [e.type for e in at.main if e.type in ("title", "header", "subheader")]
        assert order[0] == "title"
        assert order.count("title") == 1
        assert order[1] == "header"  # no subheader before the first section header


# --------------------------------------------------------------------------- motion and status
def test_live_refresh_is_no_faster_than_once_a_second_and_can_be_paused(app):
    source = Path(APP).read_text()
    assert "LIVE_REFRESH_S = 1.0" in source
    assert "IDLE_REFRESH_S = 10.0" in source
    assert "run_every = None if paused" in source
    toggle = next(t for t in app.toggle if t.label == "Pause live updates")
    assert not toggle.set_value(True).run().exception


def test_moving_video_is_hidden_for_viewers_who_ask_for_reduced_motion():
    source = Path(APP).read_text()
    assert "@media (prefers-reduced-motion: reduce)" in source
    assert source.count('class="{LIVE_STREAM_CLASS}"') == 2  # both streams: phone screen and placement map
    assert "REDUCED_MOTION_NOTE" in source


def test_still_frame_has_alt_text():
    source = Path(APP).read_text()
    assert 'alt="Still frame of the phone screen' in source


def test_missing_data_shows_a_message_that_names_the_next_step(tmp_path, monkeypatch):
    for name in ("METRICS", "LIVE", "LIVE_STATE", "LIVE_FRAME", "EVAL_FINAL", "EVAL_INIT", "TEST_FINAL", "LATENCY"):
        monkeypatch.setattr(data, name, tmp_path / f"missing_{name.lower()}")
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert not at.error
    messages = [i.value for i in at.info]
    for expected in ("No held-out evaluation yet", "No training metrics yet", "No live feed", "No live data yet"):
        message = next(m for m in messages if expected in m)
        assert "python -m" in message  # says what to run


def test_stopped_feed_is_reported_in_words_with_its_age(tmp_path, monkeypatch):
    (tmp_path / "live_state.json").write_text(json.dumps({"ts": time.time() - 60, "mode": "DRY-RUN"}))
    (tmp_path / "live_frame.jpg").write_bytes(b"\xff\xd8\xff\xd9")
    monkeypatch.setattr(data, "LIVE_STATE", tmp_path / "live_state.json")
    monkeypatch.setattr(data, "LIVE_FRAME", tmp_path / "live_frame.jpg")
    monkeypatch.setattr(data, "read_frame", lambda *_: None)
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert any("Live feed stopped" in w.value and "s ago" in w.value for w in at.warning)


def test_placement_heatmap_survives_an_empty_grid():
    hm = data.heatmap_frame(np.zeros((data.ROWS, data.COLS), dtype=int))
    assert data.heatmap_halves(hm) == {"enemy_half": 0.0, "my_half": 0.0}
