"""Data loading and shaping for the dashboard (no Streamlit here, so it is unit-tested directly).

Every reader tolerates a missing or partly written file: the training and live loops append to
these files while the dashboard is open.
"""

from __future__ import annotations

import json
import math
import os
import re
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final
from urllib.parse import urlparse

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
METRICS = RUNS / "metrics.jsonl"
LIVE = RUNS / "live.jsonl"
LIVE_FRAME = RUNS / "live_frame.jpg"
LIVE_STATE = RUNS / "live_state.json"
LAUNCH_STATUS = RUNS / "launcher_status.json"
LIVE_STOP = RUNS / "live.stop"
LAUNCHER_PID = RUNS / "launcher.pid"  # written by live/launcher.py while a Start match is running
AGENT_PID = RUNS / "live.pid"  # written by live/play.py while the agent is running
EVAL_FINAL = RUNS / "eval_baselines.json"
EVAL_INIT = RUNS / "eval_baselines_init.json"
TEST_FINAL = RUNS / "test_eval.json"  # same evaluation on the untouched test seeds (--split test)
TEST_INIT = RUNS / "test_eval_init.json"
LATENCY = RUNS / "latency.json"
CARDS = ROOT / "config" / "cards.json"

COLS, ROWS, TILES = 18, 32, 576
LIVE_STALE_S = 3.0  # a live state older than this is shown as "feed stopped"
LIVE_LOG_WINDOW = 2000  # most recent live decisions the dashboard summarises
LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost"})
CONTROLS_ENV = "CR_DASHBOARD_CONTROLS"  # set to 1 on the laptop that drives the phone
TRUTHY = frozenset({"1", "true", "yes", "on"})
# Read limits, so a huge or corrupted file cannot exhaust the dashboard's memory.
MAX_JSONL_BYTES = 8 * 1024 * 1024  # only the tail of a JSON-lines file is read
MAX_JSON_BYTES = 1024 * 1024
MAX_LINE_BYTES = 64 * 1024
N_HAND_SLOTS, N_GATE = 4, 5  # 4 cards in hand; gate = wait + one entry per slot
MAX_TILE_COUNT = 10_000_000  # sanity bound for one tile's play count in a heatmap
# Human-readable names for the data-table columns (screen readers read headers aloud).
COLUMN_LABELS = {
    "step": "Epoch (continuous)",
    "phase_label": "Phase",
    "loss": "Training loss",
    "val_loss": "Validation loss",
    "val_gate_acc": "Play/wait accuracy (validation)",
    "val_tile_acc": "Exact-tile accuracy (validation)",
    "kl_bc": "KL divergence from the imitation policy",
    "ent": "Policy entropy",
    "win_rate": "Win rate",
    "draw_rate": "Draw rate",
    "cards_per_game": "Cards per game",
    "battle_t": "Battle time (s)",
    "card": "Card",
    "tile": "Tile (column, row)",
    "p_play": "Play probability",
    "tile_conf": "Tile probability",
    "elixir": "Elixir",
    "tapped": "Tapped on phone",
    "total_ms": "End-to-end latency (ms)",
    "col": "Column",
    "row": "Row",
    "count": "Plays",
    "share": "Share of plays",
    "prob": "Probability",
}

PHASE_LABEL = {"bc": "Imitation (behavioural cloning)", "ppo-bot": "PPO vs bot", "ppo-selfplay": "PPO self-play"}
# Chart colours. The categorical ones are the blue, vermillion and bluish green of the Okabe-Ito
# palette, which stays distinguishable under the common colour-vision deficiencies. Each has at least
# 3:1 contrast on both Streamlit backgrounds (asserted in tests/test_accessibility.py), and phases
# are also told apart by marker shape, towers by line style, so colour is never the only cue.
LIGHT_BACKGROUND = "#ffffff"  # the theme configured in .streamlit/config.toml
DARK_BACKGROUND = "#0e1117"  # Streamlit's dark theme, which a viewer can still select
PHASE_COLORS = {"bc": "#0072B2", "ppo-bot": "#D55E00", "ppo-selfplay": "#009E73"}
PHASE_SHAPES = {"bc": "circle", "ppo-bot": "square", "ppo-selfplay": "triangle-up"}
TOWER_COLORS = {"mine": "#0072B2", "enemy": "#D55E00"}
TOWER_DASHES = {"mine": [1, 0], "enemy": [4, 3]}  # solid = mine, dashed = enemy
TOWER_LABEL_COLOR = "#1a1a1a"  # the words "mine" / "enemy" written inside the king towers
SERIES_COLOR = "#0072B2"  # single-series line charts
REFERENCE_LINE_COLOR = "#666666"  # dashed teacher line on the win-rate chart
RIVER_COLOR = "#7fb2e5"  # landmark band on the arena maps (described in text next to them)
HEATMAP_SCHEME: Final = "blues"  # single hue, light to dark: reads the same with any colour vision
EMPTY_TILE_COLOR = "#eef3ea"  # tiles with a value of zero
USED_TILE_OUTLINE = "#08306b"  # outline of tiles with a value above zero, so they never rely on fill alone
_SRGB_LINEAR_THRESHOLD = 0.04045
_LUMINANCE_WEIGHTS = (0.2126, 0.7152, 0.0722)  # red, green, blue (WCAG 2.2 relative luminance)
_CONTRAST_OFFSET = 0.05
OPPONENT_LABEL = {
    "random": "Random legal moves",
    "idle": "Idle (never plays; sanity check)",
    "bot": "Simulator's scripted bot",
}
TEACHER_WIN = 0.445  # mirrored built-in bot vs bot, same deck, 200 games (sim/bench_teacher.py)


def relative_luminance(colour: str) -> float:
    """Return the WCAG 2.2 relative luminance (0 = black, 1 = white) of an sRGB ``#rrggbb`` colour."""
    digits = colour.lstrip("#")
    total = 0.0
    for weight, start in zip(_LUMINANCE_WEIGHTS, range(0, len(digits), 2), strict=True):
        channel = int(digits[start : start + 2], 16) / 255
        if channel <= _SRGB_LINEAR_THRESHOLD:
            total += weight * channel / 12.92
        else:
            total += weight * ((channel + 0.055) / 1.055) ** 2.4
    return total


def contrast_ratio(first: str, second: str) -> float:
    """Return the WCAG 2.2 contrast ratio (1 to 21) between two ``#rrggbb`` colours."""
    low, high = sorted((relative_luminance(first), relative_luminance(second)))
    return (high + _CONTRAST_OFFSET) / (low + _CONTRAST_OFFSET)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Rows of a JSON-lines file; malformed lines (e.g. a half-written last line) are skipped."""
    try:
        with path.open("rb") as f:
            size = f.seek(0, os.SEEK_END)
            f.seek(max(0, size - MAX_JSONL_BYTES))
            blob = f.read(MAX_JSONL_BYTES)
    except OSError:
        return []
    lines = blob.splitlines()
    if size > MAX_JSONL_BYTES and lines:
        lines = lines[1:]  # the first line of a tail read is usually cut in half
    rows = []
    for line in lines:
        if len(line) > MAX_LINE_BYTES:
            continue
        try:
            row = json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def _read_bounded(path: Path, limit: int) -> bytes | None:
    """The whole file, or None if it is missing, unreadable or longer than `limit` bytes.

    Reads at most limit + 1 bytes, so a file that grows after it was opened is still refused.
    """
    try:
        with path.open("rb") as f:
            blob = f.read(limit + 1)
    except OSError:
        return None
    return blob if len(blob) <= limit else None


def read_json(path: Path) -> dict[str, Any] | None:
    """A JSON object from disk, or None if the file is missing, too large, unreadable or not an object."""
    blob = _read_bounded(path, MAX_JSON_BYTES)
    if blob is None:
        return None
    try:
        data = json.loads(blob)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None
    return data if isinstance(data, dict) else None


def load_card_names(path: Path = CARDS) -> dict[str, str]:
    """card_id -> display name; empty if config/cards.json is missing."""
    data = read_json(path) or {}
    return {k: v.get("name", k) for k, v in data.get("card_meta", {}).items()}


def card_name(card: str | None, names: dict[str, str]) -> str:
    """Display name of a card id; the id itself if it has no name, "unknown" if there is no card."""
    return names.get(card, card) if card else "unknown"


def training_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """One row per evaluated epoch, with a continuous `step` axis (0 = random init) across phases."""
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    if "win_rate" not in df:
        return pd.DataFrame()
    df["win_rate"] = pd.to_numeric(df["win_rate"], errors="coerce")  # junk values become NaN and drop out
    df = df[df["win_rate"].between(0, 1)].reset_index(drop=True)
    if "phase" not in df:
        df["phase"] = "unknown"
    if "epoch" not in df:
        df["epoch"] = np.arange(len(df))
    df["phase"] = df["phase"].fillna("unknown").astype(str)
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
        "best_epoch": int(best["epoch"]) if pd.notna(best.get("epoch")) else int(best["step"]),  # within its phase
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


def final_results(final_path: Path | None = None, init_path: Path | None = None) -> pd.DataFrame:
    """Held-out 1,000-game results: untrained network vs final checkpoint, per opponent.

    Defaults to the validation-seed files; pass TEST_FINAL / TEST_INIT for the untouched test seeds.
    """
    final, init = read_json(final_path or EVAL_FINAL), read_json(init_path or EVAL_INIT)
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
                "95% confidence interval": f"{lo:.1%}-{hi:.1%}" if lo is not None else "",
            }
        )
    return pd.DataFrame(rows)


def controls_enabled(env: Mapping[str, str] | None = None) -> bool:
    """Whether the phone controls (Start match, Stop agent) are shown.

    They start processes on the host, so they are opt-in: off unless CR_DASHBOARD_CONTROLS is set to
    1/true/yes/on. A public deployment of the dashboard is therefore read-only by default.
    """
    value = (os.environ if env is None else env).get(CONTROLS_ENV, "")
    return value.strip().lower() in TRUTHY


def safe_stream_url(url: object) -> str | None:
    """Return `url` only if it is an http(s) URL on this machine; it is embedded in an <img> tag."""
    if not isinstance(url, str):
        return None
    try:
        parsed = urlparse(url)  # raises ValueError for e.g. an unclosed IPv6 bracket ("http://[")
        hostname = parsed.hostname
        port = parsed.port  # raises ValueError for a non-numeric port such as '8000"><script>'
    except ValueError:
        return None
    if parsed.scheme not in ("http", "https") or hostname not in LOCAL_HOSTS:
        return None
    # Rebuild from validated parts only, so nothing else from the input reaches the HTML.
    return f"{parsed.scheme}://{hostname}" + (f":{port}" if port else "")


def _finite(x: object, lo: float = -math.inf, hi: float = math.inf) -> bool:
    """True for a real, finite number in [lo, hi]; bools do not count as numbers."""
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and lo <= x <= hi


def _int_in(x: object, lo: int, hi: int) -> bool:
    """True for an int (not a bool) in [lo, hi]."""
    return isinstance(x, int) and not isinstance(x, bool) and lo <= x <= hi


CARD_ID_RE = re.compile(r"[a-z0-9][a-z0-9-]{0,39}")  # card ids as in config/cards.json, e.g. "mini-pekka"


def _card_or_none(x: object) -> bool:
    """True for None or a well-formed card id."""
    return x is None or (isinstance(x, str) and CARD_ID_RE.fullmatch(x) is not None)


def _is_tile(v: object) -> bool:
    """True for a [col, row] list that names a tile inside the arena."""
    if not isinstance(v, list):
        return False
    match v:
        case [col, row]:
            return _int_in(col, 0, COLS - 1) and _int_in(row, 0, ROWS - 1)
        case _:
            return False


MAX_SKIP_CHARS = 120  # longest "why the play was held back" note the page will show


NULLABLE_LIVE_FIELDS = frozenset(
    {"stream", "card", "next_card", "tile_card", "skip", "tile", "tile_best", "tile_probs"}
)


def sanitize_live_state(state: dict[str, Any] | None) -> dict[str, Any] | None:
    """Keep only well-formed fields of runs/live_state.json; drop anything with the wrong type or shape.

    The file is written by the play loop, but the dashboard treats it as untrusted input: a corrupt or
    hand-edited file must not crash the page or inject unexpected values into it.
    """
    if not isinstance(state, dict) or not _finite(state.get("ts")):
        return None
    checks: dict[str, Callable[[object], bool]] = {
        "mode": lambda v: v in ("LIVE", "DRY-RUN"),
        "paused": lambda v: isinstance(v, bool),
        "in_battle": lambda v: isinstance(v, bool),
        "pid": lambda v: _int_in(v, 1, 2**31),
        "stream": lambda v: v is None or isinstance(v, str),
        "action": lambda v: _int_in(v, 0, N_HAND_SLOTS * TILES),
        "card": _card_or_none,
        "next_card": _card_or_none,
        "tile_card": _card_or_none,
        "skip": lambda v: v is None or (isinstance(v, str) and len(v) <= MAX_SKIP_CHARS),
        "units": lambda v: _int_in(v, 0, 1000),
        "elixir": lambda v: _finite(v, 0, 10),
        "tile_max": lambda v: _finite(v, 0, 1),
        "hand": lambda v: isinstance(v, list) and len(v) == N_HAND_SLOTS and all(map(_card_or_none, v)),
        "probs": lambda v: isinstance(v, list) and len(v) == N_GATE and all(_finite(x, 0, 1) for x in v),
        "tile": _is_tile,
        "tile_best": _is_tile,
        "tile_probs": lambda v: isinstance(v, list) and len(v) == TILES and all(_finite(x, 0, 1) for x in v),
        "towers": lambda v: (
            isinstance(v, dict)
            and all(
                isinstance(v.get(k, []), list) and all(_finite(x, 0, 1) for x in v.get(k, [])) for k in ("my", "enemy")
            )
        ),
        "latency_ms": lambda v: isinstance(v, dict) and all(_finite(x, 0) for x in v.values()),
    }
    clean: dict[str, Any] = {"ts": float(state["ts"])}
    for key, ok in checks.items():
        value = state.get(key)
        if value is not None and ok(value):
            clean[key] = value
        elif value is None and key in NULLABLE_LIVE_FIELDS and key in state:
            clean[key] = None  # e.g. no card to show yet; numeric and boolean fields never pass as null
    return clean


LAUNCH_STATES = frozenset({"opening", "menu", "waiting", "in_battle", "error"})


def sanitize_launch_status(status: dict[str, Any] | None) -> dict[str, Any] | None:
    """runs/launcher_status.json if well-formed: numeric ts, a known state and a short message."""
    if not isinstance(status, dict) or not _finite(status.get("ts")):
        return None
    state = status.get("state")
    if not isinstance(state, str) or state not in LAUNCH_STATES or not isinstance(status.get("msg"), str):
        return None
    return {"ts": float(status["ts"]), "state": status["state"], "msg": status["msg"][:300]}


def live_feed_active(state: dict[str, Any] | None, now: float | None = None) -> bool:
    """True while the play loop is writing fresh state (the dashboard then refreshes every second)."""
    return state is not None and live_state_age(state, now) <= LIVE_STALE_S


def top_tiles(tile_probs: list[float], k: int = 5) -> pd.DataFrame:
    """The k most likely tiles of a placement map, as a table (the text alternative to the map)."""
    pr = np.asarray(tile_probs, dtype=float)
    order = np.argsort(pr)[::-1][:k]
    return pd.DataFrame(
        {"Column": order % COLS, "Row": order // COLS, "Probability": pr[order]},
    )


def _pid_alive(pidfile: Path) -> bool:
    try:
        pid = int(pidfile.read_text().strip())
        os.kill(pid, 0)  # signal 0: only checks that the process exists
    except (OSError, ValueError):
        return False
    return True


def launcher_running() -> bool:
    """True while a Start match (live/launcher.py) or the agent (live/play.py) is already running."""
    return _pid_alive(LAUNCHER_PID) or _pid_alive(AGENT_PID)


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
    rows = [
        r
        for r in live[-LIVE_LOG_WINDOW:]
        if isinstance(r.get("latency_ms"), dict) and _finite(r["latency_ms"].get("total"), 0)
    ]
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df["total_ms"] = df["latency_ms"].apply(lambda d: float(d["total"]))
    # Older or partial log rows may lack fields the dashboard reads; give them neutral values.
    df["action"] = pd.to_numeric(df["action"], errors="coerce").fillna(0) if "action" in df else 0
    if "skip" not in df:
        df["skip"] = None
    df["i"] = np.arange(len(df))
    return df


def latency_report(report: dict[str, Any] | None) -> dict[str, Any] | None:
    """runs/latency.json if it has the fields the dashboard shows (finite ms_mean / ms_p95), else None."""
    if not report or not all(_finite(report.get(k), 0) for k in ("ms_mean", "ms_p95")):
        return None
    return report


def has_heatmap(row: pd.Series) -> bool:
    """True if a metrics row carries a well-formed 32 x 18 placement heatmap."""
    hm = row.get("heatmap")
    if not (isinstance(hm, list) and len(hm) == ROWS and all(isinstance(r, list) and len(r) == COLS for r in hm)):
        return False
    return all(_int_in(c, 0, MAX_TILE_COUNT) for r in hm for c in r)  # play counts: non-negative integers


def read_frame(path: Path, max_bytes: int = 4 * MAX_JSON_BYTES) -> bytes | None:
    """The last captured phone frame (JPEG bytes), or None if missing, unreadable or implausibly large."""
    return _read_bounded(path, max_bytes)


def stage_latency(df: pd.DataFrame, stages: tuple[str, ...] = ("capture", "perceive", "model", "act")) -> pd.DataFrame:
    """Median latency per pipeline stage, one row."""
    med = {s: df["latency_ms"].apply(lambda d, s=s: d.get(s, np.nan)).median() for s in stages}
    return pd.DataFrame([med])
