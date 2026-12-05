"""The Streamlit dashboard rendered headlessly: evidence shown, live view, phone controls and text alternatives."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from dashboard import data

APP = str(Path(__file__).resolve().parent.parent / "dashboard" / "app.py")


@pytest.fixture(scope="module")
def app() -> AppTest:
    return AppTest.from_file(APP, default_timeout=60).run()


def test_dashboard_renders_without_exceptions(app):
    assert not app.exception
    assert app.title[0].value.startswith("CR Agent")


def test_dashboard_shows_rubric_evidence(app):
    labels = {m.label: m.value for m in app.metric}
    assert labels["vs random bot"].endswith("%")  # live play beats a random bot
    assert "Random init win rate" in labels  # curve starts at epoch 0
    headers = [h.value for h in app.header]
    assert any("Final evaluation" in h for h in headers)
    assert any("Training" in h for h in headers)


def test_reference_values_are_not_coloured_as_changes(app):
    # "untrained: 36.8%" is a reference, not a gain or a loss: no red/green colour or arrow.
    refs = [m for m in app.metric if m.label in ("vs random bot", "vs scripted bot")]
    assert len(refs) == 2
    for m in refs:
        assert m.proto.delta.startswith("untrained:")
        assert m.proto.color == type(m.proto).GRAY


def test_accessibility_single_h1_and_ordered_headings(app):
    assert len(app.title) == 1  # exactly one page-level heading
    assert len(app.header) >= 3
    assert len(app.subheader) >= 1


def test_accessibility_every_chart_has_a_text_alternative(app):
    """Each chart section is followed by a caption, markdown summary or data table with the same data."""
    text = " ".join(c.value for c in app.caption) + " ".join(m.value for m in app.markdown)
    assert "Text version" in text  # win-rate curve described in words
    assert re.search(r"\d+% on my half", text)  # heatmap described in words
    assert len(app.dataframe) >= 2  # result table and most-used-tiles table


def test_accessibility_raw_html_images_have_alt_text():
    source = Path(APP).read_text()
    tags = re.findall(r"<img\s[^>]*>", source)
    assert tags, "expected the live-stream <img> tags"
    for tag in tags:
        assert 'alt="' in tag


def _write_live_fixture(root: Path, stream: str | None, tile_probs: list[float] | None) -> None:
    """A live state and decision log shaped exactly like the ones live/play.py writes."""
    import time

    import cv2

    runs = root / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(runs / "live_frame.jpg"), np.zeros((64, 32, 3), dtype=np.uint8))
    state = {
        "ts": time.time(),
        "mode": "DRY-RUN",
        "paused": False,
        "pid": 1234,
        "stream": stream,
        "in_battle": True,
        "units": 2,
        "elixir": 6.5,
        "action": 1 + 2 * 18 + 20 * 18,
        "card": "knight",
        "tile": [2, 20],
        "hand": ["knight", "archers", "giant", "fireball"],
        "next_card": "musketeer",
        "probs": [0.1, 0.9, 0.0, 0.0, 0.0],
        "towers": {"my": [1.0, 1.0, 1.0], "enemy": [0.5, 1.0, 1.0]},
        "latency_ms": {"capture": 10, "perceive": 25, "model": 2, "act": 5, "total": 42},
        "tile_card": "knight",
        "tile_probs": tile_probs,
        "tile_best": [2, 20] if tile_probs else None,
        "tile_max": 0.4 if tile_probs else None,
    }
    (runs / "live_state.json").write_text(json.dumps(state))
    rows = [
        {
            "latency_ms": state["latency_ms"],
            "action": a,
            "skip": None,
            "dry_run": True,
            "battle_t": 10.0 + i,
            "card": "knight",
            "tile": [2, 20],
            "p_play": 0.9,
            "tile_conf": 0.4,
            "elixir": 6.0,
            "tapped": False,
        }
        for i, a in enumerate([0, 400, 0, 401])
    ]
    (runs / "live.jsonl").write_text("\n".join(json.dumps(r) for r in rows))


@pytest.mark.parametrize(
    ("stream", "tile_probs"),
    [("http://127.0.0.1:8765", None), (None, [1 / 576] * 576), ("http://evil.example.com", None)],
)
def test_live_view_renders_from_play_loop_output(tmp_path, monkeypatch, stream, tile_probs):
    _write_live_fixture(tmp_path, stream, tile_probs)
    runs = tmp_path / "runs"
    for name, fname in [
        ("LIVE_STATE", "live_state.json"),
        ("LIVE_FRAME", "live_frame.jpg"),
        ("LIVE", "live.jsonl"),
        ("LAUNCH_STATUS", "launcher_status.json"),
    ]:
        monkeypatch.setattr(data, name, runs / fname)
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    text = " ".join(m.value for m in at.markdown)
    assert "Model decision:" in text
    assert "Knight" in text
    assert "evil.example.com" not in text  # untrusted stream hosts never reach the page
    labels = {m.label: m.value for m in at.metric}
    assert labels["Median latency"] == "42 ms"


def test_public_dashboard_is_read_only(monkeypatch):
    # A deployed dashboard must not be able to start processes on its host.
    monkeypatch.delenv(data.CONTROLS_ENV, raising=False)
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert not [b for b in at.button if b.label in ("Start match", "Stop agent")]
    assert any("Read-only view" in c.value for c in at.caption)


def test_phone_controls_render_when_enabled(monkeypatch):
    monkeypatch.setenv(data.CONTROLS_ENV, "1")
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert {b.label for b in at.button} >= {"Start match", "Stop agent"}


def test_start_match_is_refused_while_a_launcher_runs(tmp_path, monkeypatch):
    pidfile = tmp_path / "launcher.pid"
    pidfile.write_text(str(os.getpid()))  # this test process: certainly alive
    monkeypatch.setattr(data, "LAUNCHER_PID", pidfile)
    monkeypatch.setenv(data.CONTROLS_ENV, "1")

    def no_spawn(*a, **k):
        raise AssertionError("a second launcher must not be started")

    monkeypatch.setattr(subprocess, "Popen", no_spawn)
    at = AppTest.from_file(APP, default_timeout=60).run()
    next(b for b in at.button if b.label == "Start match").click().run()
    assert not at.exception
    assert data.launcher_running()


def test_live_updates_can_be_paused():
    at = AppTest.from_file(APP, default_timeout=60).run()
    toggle = next(t for t in at.toggle if t.label == "Pause live updates")
    toggle.set_value(True).run()
    assert not at.exception
    assert at.toggle[0].value is True


@pytest.fixture
def controls(tmp_path, monkeypatch):
    """Phone controls switched on, with every file they touch redirected to tmp_path and no real launcher."""
    spawned = []

    class Proc:
        pid = os.getpid()  # alive, so the lock the dashboard writes for it counts as held

    monkeypatch.setenv(data.CONTROLS_ENV, "1")
    for name in ("LAUNCHER_PID", "AGENT_PID", "LIVE_STOP", "LAUNCH_STATUS"):
        monkeypatch.setattr(data, name, tmp_path / getattr(data, name).name)
    monkeypatch.setattr(subprocess, "Popen", lambda cmd, **kw: spawned.append(cmd) or Proc())
    logs = Path(APP).parent.parent / "logs"
    existed = logs.exists()
    yield spawned
    if not existed:
        shutil.rmtree(logs, ignore_errors=True)


def click(at: AppTest, label: str) -> AppTest:
    return next(b for b in at.button if b.label == label).click().run()


def test_start_match_starts_one_launcher_and_a_second_click_is_refused(controls):
    at = click(AppTest.from_file(APP, default_timeout=60).run(), "Start match")
    assert not at.exception
    assert controls == [[sys.executable, "-u", "-m", "live.launcher"]]  # nothing from the page reaches the command
    assert data.LAUNCHER_PID.read_text() == str(os.getpid())
    assert [t.value for t in at.toast] == ["Starting a training match on the phone"]
    at = click(at, "Start match")
    assert len(controls) == 1
    assert [t.value for t in at.toast] == ["A match or the agent is already running"]


@pytest.mark.parametrize(("state", "element"), [("error", "error"), ("in_battle", "success"), ("menu", "info")])
def test_stop_button_and_launcher_status_line(controls, state, element):
    data.LAUNCH_STATUS.write_text(json.dumps({"ts": time.time(), "state": state, "msg": "Training Camp <locked>"}))
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert any("Start match: Training Camp <locked>" in e.value for e in getattr(at, element))
    assert not data.LIVE_STOP.exists()
    at = click(at, "Stop agent")
    assert not at.exception
    assert data.LIVE_STOP.exists()
    assert controls == []


def test_partial_evaluation_file_shows_its_table_without_the_missing_headline_numbers(tmp_path, monkeypatch):
    idle = {"win_rate": 1.0, "wins": 4, "games": 4, "wilson95": [0.51, 1.0]}
    (tmp_path / "eval.json").write_text(json.dumps({"results": {"idle": idle}}))
    monkeypatch.setattr(data, "EVAL_FINAL", tmp_path / "eval.json")
    for name in ("EVAL_INIT", "TEST_FINAL", "LATENCY"):
        monkeypatch.setattr(data, name, tmp_path / "missing.json")
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    labels = {m.label for m in at.metric}
    assert not {"vs random bot", "vs scripted bot"} & labels
    assert not any(label.startswith("Model inference") for label in labels)
    assert not any("fresh test seeds" in h.value for h in at.subheader)
    assert at.dataframe[0].value["Wins"].tolist() == ["4/4"]
