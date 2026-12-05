"""dashboard/data.py: tolerant file readers, sanitising of live files, and the tables behind each chart."""

from __future__ import annotations

import json

import numpy as np
import pytest

from dashboard import data


def test_read_jsonl_skips_partial_and_malformed_lines(tmp_path):
    p = tmp_path / "m.jsonl"
    p.write_text('{"a": 1}\nnot json\n[1, 2]\n{"a": 2}\n{"a": 3')  # last line is half-written
    assert data.read_jsonl(p) == [{"a": 1}, {"a": 2}]
    assert data.read_jsonl(tmp_path / "missing.jsonl") == []


def test_read_json_tolerates_missing_and_invalid(tmp_path):
    bad = tmp_path / "x.json"
    bad.write_text("{oops")
    assert data.read_json(bad) is None
    assert data.read_json(tmp_path / "nope.json") is None


def test_training_frame_and_summary_from_shipped_metrics():
    df = data.training_frame(data.read_jsonl(data.METRICS))
    assert len(df) >= 2
    assert df["step"].tolist() == list(range(len(df)))
    s = data.training_summary(df)
    assert s["start_win"] == 0.0  # epoch 0 is the untrained network
    assert s["best_win"] >= s["latest_win"]
    assert s["epochs"] == len(df)
    assert data.training_frame([]).empty
    assert data.training_summary(data.training_frame([])) == {}


def test_heatmap_frame_validates_shape_and_shares():
    grid = np.zeros((32, 18), dtype=int)
    grid[25, 4] = 3
    grid[5, 9] = 1
    hm = data.heatmap_frame(grid)
    assert len(hm) == 576
    assert hm["share"].sum() == pytest.approx(1.0)
    assert data.heatmap_halves(hm) == {"enemy_half": 0.25, "my_half": 0.75}
    assert data.heatmap_halves(data.heatmap_frame(np.zeros((32, 18)))) == {"enemy_half": 0.0, "my_half": 0.0}
    with pytest.raises(ValueError, match="heatmap must be"):
        data.heatmap_frame(np.zeros((18, 32)))


def test_final_results_table_matches_evaluation_file():
    res = data.final_results()
    shipped = json.loads(data.EVAL_FINAL.read_text())["results"]
    row = res[res["Opponent"] == data.OPPONENT_LABEL["random"]].iloc[0]
    assert row["Final model"] == shipped["random"]["win_rate"]
    assert row["Final model"] > row["Untrained (epoch 0)"]


def test_decision_text_and_latency_helpers():
    names = {"knight": "Knight"}
    assert data.decision_text({"action": 0}, names) == "Wait"
    assert data.decision_text({"action": 5, "card": "knight", "tile": [3, 20]}, names) == "Play Knight at tile (3, 20)"
    live = [{"latency_ms": {"total": 40, "capture": 10, "perceive": 20, "model": 2, "act": 8}, "action": 0}] * 3
    df = data.latency_frame([*live, {"no_latency": True}])
    assert len(df) == 3
    assert df["total_ms"].median() == 40
    assert data.stage_latency(df).iloc[0]["perceive"] == 20


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ({}, False),
        ({"CR_DASHBOARD_CONTROLS": ""}, False),
        ({"CR_DASHBOARD_CONTROLS": "0"}, False),
        ({"CR_DASHBOARD_CONTROLS": "no"}, False),
        ({"CR_DASHBOARD_CONTROLS": "1"}, True),
        ({"CR_DASHBOARD_CONTROLS": " TRUE "}, True),
        ({"CR_DASHBOARD_CONTROLS": "on"}, True),
    ],
)
def test_phone_controls_are_opt_in(env, expected):
    assert data.controls_enabled(env) is expected


@pytest.mark.parametrize("url", ["http://[", "http://[::1", "http://127.0.0.1:99999", "javascript:alert(1)"])
def test_malformed_stream_urls_are_dropped_not_raised(url):
    assert data.safe_stream_url(url) is None


def test_live_state_with_wrong_types_is_cleaned():
    state = {
        "ts": 1.0,
        "action": "1; drop",
        "probs": [0.5, "x", 0, 0, 0],
        "hand": ["knight", {"a": 1}, None, None],
        "tile_card": "<b>knight</b>",
        "elixir": 12,
        "towers": {"my": [1.0, 2.0]},
        "mode": "LIVE",
    }
    clean = data.sanitize_live_state(state)
    assert clean == {"ts": 1.0, "mode": "LIVE"}
    assert data.sanitize_live_state({"action": 1}) is None  # no timestamp
    assert data.sanitize_live_state(["not", "a", "dict"]) is None


def test_jsonl_reader_reads_only_a_bounded_tail(tmp_path, monkeypatch):
    p = tmp_path / "big.jsonl"
    p.write_text("\n".join(json.dumps({"i": i}) for i in range(1000)) + "\n" + json.dumps({"x": "y" * 200}))
    monkeypatch.setattr(data, "MAX_JSONL_BYTES", 400)
    monkeypatch.setattr(data, "MAX_LINE_BYTES", 100)
    rows = data.read_jsonl(p)
    assert rows
    assert rows[-1] == {"i": 999}
    assert all("x" not in r for r in rows)
    assert len(rows) < 50


def test_top_tiles_is_the_text_version_of_the_map():
    probs = np.zeros(576)
    probs[20 * 18 + 4] = 0.7
    probs[5] = 0.2
    top = data.top_tiles(probs.tolist(), k=2)
    assert top.iloc[0].to_dict() == {"Column": 4, "Row": 20, "Probability": 0.7}
    assert top.iloc[1]["Column"] == 5


def test_null_numbers_in_live_state_are_dropped():
    clean = data.sanitize_live_state({"ts": 1.0, "elixir": None, "paused": None, "card": None, "tile_probs": None})
    assert "elixir" not in clean
    assert "paused" not in clean
    assert clean["card"] is None
    assert clean["tile_probs"] is None


def test_training_rows_with_missing_or_junk_fields_do_not_crash():
    df = data.training_frame([{"win_rate": 0.5}, {"win_rate": "junk", "phase": "bc"}, {"win_rate": 7}])
    assert len(df) == 1
    assert df.iloc[0]["phase"] == "unknown"
    assert df.iloc[0]["step"] == 0


def test_dashboard_survives_partial_run_files():
    live = [{"latency_ms": {"total": 40}}, {"latency_ms": {"total": "x"}}, {"latency_ms": "bad"}]
    df = data.latency_frame(live)
    assert len(df) == 1
    assert df.iloc[0]["action"] == 0
    assert df.iloc[0]["skip"] is None
    assert data.latency_report({"ms_mean": 1.2}) is None
    assert data.latency_report({"ms_mean": 1.2, "ms_p95": 1.4})["ms_p95"] == 1.4
    assert not data.has_heatmap({"heatmap": [[0] * 18] * 31})
    assert data.has_heatmap({"heatmap": [[0] * 18] * 32})
    assert data.sanitize_live_state({"ts": 1.0, "tile": [18, 5]}) == {"ts": 1.0}  # column 18 does not exist


def test_unreadable_frame_is_not_shown(tmp_path):
    assert data.read_frame(tmp_path / "missing.jpg") is None
    big = tmp_path / "big.jpg"
    big.write_bytes(b"0" * 64)
    assert data.read_frame(big, max_bytes=16) is None
    assert data.read_frame(big) == b"0" * 64


def test_heatmaps_with_malformed_cells_are_skipped():
    good = [[0] * 18 for _ in range(32)]
    bad = [row[:] for row in good]
    bad[3][4] = -1
    worse = [row[:] for row in good]
    worse[0][0] = "x"
    assert data.has_heatmap({"heatmap": good})
    assert not data.has_heatmap({"heatmap": bad})
    assert not data.has_heatmap({"heatmap": worse})


def test_launcher_status_file_is_validated():
    assert data.sanitize_launch_status({"ts": "x", "state": "menu", "msg": "hi"}) is None
    assert data.sanitize_launch_status({"ts": 1.0, "state": ["menu"], "msg": "hi"}) is None
    assert data.sanitize_launch_status({"ts": 1.0, "state": "menu", "msg": "x" * 999})["msg"] == "x" * 300


def test_live_refresh_only_while_a_feed_is_active():
    assert not data.live_feed_active(None)
    assert data.live_feed_active({"ts": 100.0}, now=101.0)
    assert not data.live_feed_active({"ts": 100.0}, now=200.0)


def test_best_epoch_is_reported_within_its_phase():
    rows = [
        {"phase": "bc", "epoch": 0, "win_rate": 0.0},
        {"phase": "bc", "epoch": 1, "win_rate": 0.3},
        {"phase": "ppo-bot", "epoch": 1, "win_rate": 0.6},
    ]
    s = data.training_summary(data.training_frame(rows))
    assert s["best_step"] == 2
    assert s["best_epoch"] == 1
    assert s["best_phase"] == "PPO vs bot"
