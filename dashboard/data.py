"""Data loading and shaping for the dashboard (no Streamlit here, so it is unit-tested directly).

Every reader tolerates a missing or partly written file: the training and live loops append to
these files while the dashboard is open.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
METRICS = RUNS / "metrics.jsonl"
LIVE = RUNS / "live.jsonl"
LIVE_FRAME = RUNS / "live_frame.jpg"
LIVE_STATE = RUNS / "live_state.json"
LAUNCH_STATUS = RUNS / "launcher_status.json"
LIVE_STOP = RUNS / "live.stop"
EVAL_FINAL = RUNS / "eval_baselines.json"
EVAL_INIT = RUNS / "eval_baselines_init.json"
LATENCY = RUNS / "latency.json"
CARDS = ROOT / "config" / "cards.json"

COLS, ROWS, TILES = 18, 32, 576
LIVE_STALE_S = 3.0  # a live state older than this is shown as "feed stopped"
LIVE_LOG_WINDOW = 2000  # most recent live decisions the dashboard summarises
LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost"})

PHASE_LABEL = {"bc": "Imitation (BC)", "ppo-bot": "PPO vs bot", "ppo-selfplay": "PPO self-play"}
# Categorical colours checked for >= 3:1 contrast on white and on Streamlit's dark background;
# phases are also told apart by marker shape, so colour is never the only cue.
PHASE_COLORS = {"bc": "#1f6fd1", "ppo-bot": "#c75000", "ppo-selfplay": "#007f5f"}
PHASE_SHAPES = {"bc": "circle", "ppo-bot": "square", "ppo-selfplay": "triangle-up"}
OPPONENT_LABEL = {
    "random": "Random legal moves",
    "idle": "Idle (never plays; sanity check)",
    "bot": "Simulator's scripted bot",
}
TEACHER_WIN = 0.445  # mirrored built-in bot vs bot, same deck, 200 games (sim/bench_teacher.py)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Rows of a JSON-lines file; malformed lines (e.g. a half-written last line) are skipped."""
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def read_json(path: Path) -> dict[str, Any] | None:
    """A JSON object from disk, or None if the file is missing, unreadable or not an object."""
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def load_card_names(path: Path = CARDS) -> dict[str, str]:
    """card_id -> display name; empty if config/cards.json is missing."""
    data = read_json(path) or {}
    return {k: v.get("name", k) for k, v in data.get("card_meta", {}).items()}


def card_name(card: str | None, names: dict[str, str]) -> str:
    return names.get(card, card) if card else "unknown"


def training_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """One row per evaluated epoch, with a continuous `step` axis (0 = random init) across phases."""
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    if "win_rate" not in df:
        return pd.DataFrame()
    df = df[df["win_rate"].notna()].reset_index(drop=True)
    df["step"] = np.arange(len(df))
    df["phase_label"] = df["phase"].map(PHASE_LABEL).fillna(df["phase"])
    return df


def training_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Headline numbers for the training curve: start, latest, best and epoch count."""
    if df.empty:
        return {}
    best = df.loc[df["win_rate"].idxmax()]
    return {
        "start_win": float(df.iloc[0]["win_rate"]),
        "latest_win": float(df.iloc[-1]["win_rate"]),
        "best_win": float(best["win_rate"]),
        "best_step": int(best["step"]),
        "best_phase": PHASE_LABEL.get(best["phase"], best["phase"]),
        "epochs": len(df),
    }


def heatmap_frame(heat: list[list[int]] | np.ndarray) -> pd.DataFrame:
    """Long-form (col, row, count, share) table from a [32][18] placement-count grid."""
    grid = np.asarray(heat, dtype=np.int64)
    if grid.shape != (ROWS, COLS):
        raise ValueError(f"heatmap must be {ROWS}x{COLS}, got {grid.shape}")
    hm = pd.DataFrame(
        [(c, r, int(grid[r, c])) for r in range(ROWS) for c in range(COLS)], columns=["col", "row", "count"]
    )
    hm["share"] = hm["count"] / max(1, int(hm["count"].sum()))
    return hm


def heatmap_halves(hm: pd.DataFrame) -> dict[str, float]:
    """Share of plays on the enemy half (rows 0-15) vs my half (rows 16-31): a text summary of the map."""
    total = int(hm["count"].sum())
    if total == 0:
        return {"enemy_half": 0.0, "my_half": 0.0}
    enemy = int(hm.loc[hm["row"] < ROWS // 2, "count"].sum())
    return {"enemy_half": enemy / total, "my_half": 1 - enemy / total}


def final_results() -> pd.DataFrame:
    """Held-out 1,000-game results: untrained network vs final checkpoint, per opponent."""
    final, init = read_json(EVAL_FINAL), read_json(EVAL_INIT)
    if not final:
        return pd.DataFrame()
    rows = []
    for opp, label in OPPONENT_LABEL.items():
        r = final.get("results", {}).get(opp)
        if not r:
            continue
        r0 = (init or {}).get("results", {}).get(opp, {})
        lo, hi = r.get("wilson95", [None, None])
        rows.append(
            {
                "Opponent": label,
                "Untrained (epoch 0)": r0.get("win_rate"),
                "Final model": r["win_rate"],
                "Wins": f"{r['wins']}/{r['games']}",
                "95% CI": f"{lo:.1%}-{hi:.1%}" if lo is not None else "",
            }
        )
    return pd.DataFrame(rows)


def safe_stream_url(url: Any) -> str | None:
    """Return `url` only if it is an http(s) URL on this machine; it is embedded in an <img> tag."""
    if not isinstance(url, str):
        return None
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or parsed.hostname not in LOCAL_HOSTS:
        return None
    try:
        port = parsed.port  # raises ValueError for a non-numeric port such as '8000"><script>'
    except ValueError:
        return None
    # Rebuild from validated parts only, so nothing else from the input reaches the HTML.
    return f"{parsed.scheme}://{parsed.hostname}" + (f":{port}" if port else "")


def live_state_age(state: dict[str, Any], now: float | None = None) -> float:
    """Seconds since the live loop last wrote its state."""
    return (now if now is not None else time.time()) - float(state.get("ts", 0))


def decision_text(state: dict[str, Any], names: dict[str, str]) -> str:
    """Plain-language description of the model's latest decision."""
    if not state.get("action"):
        return "Wait"
    tile = state.get("tile") or ["?", "?"]
    text = f"Play {card_name(state.get('card'), names)} at tile ({tile[0]}, {tile[1]})"
    if state.get("skip"):
        text += f" (held: {state['skip']})"
    return text


def latency_frame(live: list[dict[str, Any]]) -> pd.DataFrame:
    """Recent live decisions with total latency; empty if the log has no latency fields."""
    rows = [r for r in live[-LIVE_LOG_WINDOW:] if isinstance(r.get("latency_ms"), dict)]
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df["total_ms"] = df["latency_ms"].apply(lambda d: d.get("total", np.nan))
    df["i"] = np.arange(len(df))
    return df


def stage_latency(df: pd.DataFrame, stages: tuple[str, ...] = ("capture", "perceive", "model", "act")) -> pd.DataFrame:
    """Median latency per pipeline stage, one row."""
    med = {s: df["latency_ms"].apply(lambda d, s=s: d.get(s, np.nan)).median() for s in stages}
    return pd.DataFrame([med])
