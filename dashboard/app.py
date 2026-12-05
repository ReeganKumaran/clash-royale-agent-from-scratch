"""Training and live-play dashboard (PS-AI-02: placement heatmap and win rate from epoch 0 to final).

    streamlit run dashboard/app.py        # http://127.0.0.1:8501

Run it from the repository root so Streamlit picks up .streamlit/config.toml (localhost only,
headless, no usage statistics).

Reads runs/metrics.jsonl (training), runs/eval_baselines*.json (held-out results) and, while the
agent is playing on a phone, runs/live_state.json and runs/live.jsonl. Every chart has a table or a
sentence next to it with the same information, so nothing depends on seeing colour or the chart.
"""

from __future__ import annotations

import html
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:  # `streamlit run` only puts dashboard/ on the path
    sys.path.insert(0, str(ROOT))

import altair as alt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from dashboard import data  # noqa: E402

LIVE_REFRESH_S = 1.0  # seconds between live-view refreshes while a feed is active
IDLE_REFRESH_S = 10.0  # ... and while no agent is running

PAGE_TITLE = "Clash Royale agent: training results and live play"  # browser tab and screen-reader title
LEGEND_LABEL_LIMIT_PX = 320  # wide enough that no legend label is cut off
WIN_RATE_CHART_HEIGHT_PX = 420  # plot area plus the legend, which sits below the chart
LIVE_STREAM_CLASS = "cr-live-stream"  # moving <img> streams, hidden when the viewer asks for reduced motion
MOTION_NOTE_CLASS = "cr-motion-note"  # the sentence shown in their place
# WCAG 2.3.3 / 2.2.2: a viewer whose system asks for reduced motion gets a sentence instead of the
# moving video; the "Pause live updates" switch then shows the last still frame.
REDUCED_MOTION_CSS = (
    f"<style>.{MOTION_NOTE_CLASS}{{display:none}}"
    "@media (prefers-reduced-motion: reduce){"
    f"img.{LIVE_STREAM_CLASS}{{display:none}}.{MOTION_NOTE_CLASS}{{display:block}}}}</style>"
)
REDUCED_MOTION_NOTE = (
    f'<p class="{MOTION_NOTE_CLASS}">Moving video is hidden because your system asks for reduced motion. '
    "Turn on Pause live updates to see the last still frame.</p>"
)

st.set_page_config(page_title=PAGE_TITLE, page_icon="🎯", layout="wide")


@st.cache_data(show_spinner=False, max_entries=4)  # bounded: a new entry per file modification time
def _cached_jsonl(path: str, mtime: float) -> list[dict[str, Any]]:  # noqa: ARG001 - mtime is the cache key
    """Parse a JSON-lines file once per modification time instead of on every rerun."""
    return data.read_jsonl(Path(path))


def read_jsonl_cached(path: Path) -> list[dict[str, Any]]:
    """Rows of a JSON-lines file, re-read only when the file's modification time changes."""
    mtime = path.stat().st_mtime if path.exists() else 0.0
    return _cached_jsonl(str(path), mtime)


@st.cache_data(show_spinner=False)
def card_names() -> dict[str, str]:
    """Card id -> display name from config/cards.json, loaded once per session."""
    return data.load_card_names()


def arena_overlay() -> tuple[alt.Chart, alt.LayerChart]:
    """River band (gaps = bridges) and labelled tower outlines, drawn over an 18x32 tile heatmap."""
    river = pd.DataFrame(
        [(c, r) for r in (15, 16) for c in range(data.COLS) if c not in (2, 3, 4, 13, 14, 15)], columns=["col", "row"]
    )
    riv = alt.Chart(river).mark_rect(color=data.RIVER_COLOR, opacity=0.55).encode(x="col:O", y="row:O")
    # One outline per tower: first column, column after the last, first row, row after the last, side.
    towers = pd.DataFrame(
        [
            *[(2, 5, 5, 8, "enemy"), (13, 16, 5, 8, "enemy"), (7, 11, 1, 5, "enemy")],
            *[(2, 5, 24, 27, "mine"), (13, 16, 24, 27, "mine"), (7, 11, 27, 31, "mine")],
        ],
        columns=["col", "col_end", "row", "row_end", "side"],
    )
    sides = list(data.TOWER_COLORS)
    # Three cues, so colour is never the only one: line style (solid = mine, dashed = enemy), a
    # word written inside each king tower, and position (enemy towers are at the top).
    outlines = [
        alt.Chart(towers[towers["side"] == side])
        .mark_rect(filled=False, strokeWidth=2, strokeDash=data.TOWER_DASHES[side])
        .encode(
            x="col:O",
            x2="col_end:O",
            y="row:O",
            y2="row_end:O",
            stroke=alt.Stroke(
                "side:N",
                title="Towers",
                scale=alt.Scale(domain=sides, range=[data.TOWER_COLORS[s] for s in sides]),
            ),
        )
        for side in sides
    ]
    king_centres = pd.DataFrame([(9, 3, "enemy"), (9, 29, "mine")], columns=["col", "row", "side"])
    labels = (
        alt.Chart(king_centres)
        .mark_text(fontSize=10, fontWeight="bold", color=data.TOWER_LABEL_COLOR)
        .encode(x=alt.X("col:O", bandPosition=0), y=alt.Y("row:O", bandPosition=0), text="side:N")
    )
    tw = alt.LayerChart(layer=[*outlines, labels])
    return riv, tw


def tile_heatmap(hm: pd.DataFrame, value: str, title: str, fmt: str) -> alt.Chart:
    """18x32 arena heatmap of `value`, with zero tiles drawn in a neutral colour.

    Tiles above zero use a single-hue light-to-dark scale and also get a dark outline, so the
    lightest used tile is still told apart from an empty one (WCAG 1.4.11, 1.4.1).
    """
    used = f"datum.{value} > 0"
    chart: alt.Chart = (
        alt.Chart(hm)
        .mark_rect(strokeWidth=0.5)
        .encode(
            x=alt.X("col:O", title="Column", axis=alt.Axis(values=list(range(0, data.COLS, 3)), labelAngle=0)),
            y=alt.Y("row:O", title="Row (0 = enemy side)", axis=alt.Axis(values=list(range(0, data.ROWS, 4)))),
            color=alt.condition(
                used,
                alt.Color(
                    f"{value}:Q",
                    title=title,
                    scale=alt.Scale(scheme=data.HEATMAP_SCHEME),
                    legend=alt.Legend(format=fmt),
                ),
                alt.value(data.EMPTY_TILE_COLOR),
            ),
            stroke=alt.condition(used, alt.value(data.USED_TILE_OUTLINE), alt.value("#00000010")),
            tooltip=[
                alt.Tooltip("col:O", title="Column"),
                alt.Tooltip("row:O", title="Row"),
                alt.Tooltip(f"{value}:Q", format=fmt, title=title),
            ],
        )
    )
    return chart


# --------------------------------------------------------------------------- held-out results
def render_final_results() -> None:
    """Render the held-out 1,000-game evaluation metrics and inference latency."""
    st.header("Final evaluation: 1,000 held-out games per opponent")
    res = data.final_results()
    if res.empty:
        st.info("No held-out evaluation yet: run `python -m agent.eval_baselines --games 1000`.")
        return
    random_row = res[res["Opponent"] == data.OPPONENT_LABEL["random"]]
    bot_row = res[res["Opponent"] == data.OPPONENT_LABEL["bot"]]
    c1, c2, c3 = st.columns(3)
    # The "untrained" line is a reference value, not a change, so it is shown without an up/down
    # arrow or a red/green colour (delta_color="off", delta_arrow="off").
    if not random_row.empty:
        r = random_row.iloc[0]
        c1.metric(
            "vs random bot",
            f"{r['Final model']:.1%}",
            f"untrained: {r['Untrained (epoch 0)']:.1%}",
            delta_color="off",
            delta_arrow="off",
            help="Share of 1,000 games won against an opponent that plays random legal moves. "
            "The small line is the same network before any training.",
        )
    if not bot_row.empty:
        r = bot_row.iloc[0]
        c2.metric(
            "vs scripted bot",
            f"{r['Final model']:.1%}",
            f"untrained: {r['Untrained (epoch 0)']:.1%}",
            delta_color="off",
            delta_arrow="off",
            help="Share of 1,000 games won against the simulator's built-in scripted bot. "
            "The small line is the same network before any training.",
        )
    latency = data.latency_report(data.read_json(data.LATENCY))
    if latency:
        c3.metric(
            f"Model inference per decision (1 CPU thread, {latency.get('machine', '?')})",
            f"{latency['ms_mean']:.2f} ms",
            f"95th percentile: {latency['ms_p95']:.2f} ms",
            delta_color="off",
            delta_arrow="off",
            help="Policy network only. Screen capture and screen reading on the phone take longer; "
            "see the live play log below.",
        )
    st.dataframe(
        res.style.format({"Untrained (epoch 0)": "{:.1%}", "Final model": "{:.1%}"}, na_rep="-"),
        hide_index=True,
        width="stretch",
    )
    st.download_button(
        "Download final evaluation as CSV",
        res.to_csv(index=False),
        file_name="final_evaluation.csv",
        mime="text/csv",
        help="The same rows as the table above; win rates are fractions between 0 and 1.",
    )
    st.caption(
        "Validation seeds start at 10,000,000 and were never used in training. 95% confidence intervals are "
        "Wilson intervals. These 1,000-game numbers are the headline results; the per-epoch curve below uses 200 "
        "games per point and swings by several points."
    )
    test = data.final_results(data.TEST_FINAL, data.TEST_INIT)
    if not test.empty:
        st.subheader("Confirmation on fresh test seeds (1,000 games each)", anchor=False)
        st.dataframe(
            test.style.format({"Untrained (epoch 0)": "{:.1%}", "Final model": "{:.1%}"}, na_rep="-"),
            hide_index=True,
            width="stretch",
        )
        st.caption(
            "Test seeds start at 5,000,000: never used in training or in the per-epoch evaluation, and "
            "evaluated once, after training, with the same decoding."
        )


# --------------------------------------------------------------------------- training curve
def _render_training_chart(df: pd.DataFrame, s: dict[str, object]) -> None:
    """Render the Altair win-rate-by-epoch chart with an accessible text summary."""
    st.subheader("Win rate vs the scripted bot, by epoch (200 games each)")
    phases = list(data.PHASE_COLORS)
    base = alt.Chart(df).encode(
        x=alt.X("step:Q", title="Epoch (0 = random init, continuous across phases)", axis=alt.Axis(tickMinStep=1)),
        y=alt.Y("win_rate:Q", title="Win rate", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
        color=alt.Color(
            "phase_label:N",
            title="Phase",
            scale=alt.Scale(domain=[data.PHASE_LABEL[k] for k in phases], range=[data.PHASE_COLORS[k] for k in phases]),
            legend=alt.Legend(orient="bottom", labelLimit=LEGEND_LABEL_LIMIT_PX),  # full labels, no "..."
        ),
    )
    points = base.mark_point(size=80, filled=True).encode(
        shape=alt.Shape(
            "phase_label:N",
            scale=alt.Scale(domain=[data.PHASE_LABEL[k] for k in phases], range=[data.PHASE_SHAPES[k] for k in phases]),
            title="Phase",  # same title as the colour scale, so one legend shows colour and shape together
        ),
        tooltip=[
            alt.Tooltip("step:Q", title="Epoch"),
            alt.Tooltip("phase_label:N", title="Phase"),
            alt.Tooltip("win_rate:Q", format=".1%", title="Win rate"),
            alt.Tooltip("draw_rate:Q", format=".1%", title="Draw rate"),
            alt.Tooltip("cards_per_game:Q", format=".1f", title="Cards per game"),
        ],
    )
    teacher = (
        alt.Chart(pd.DataFrame({"y": [data.TEACHER_WIN], "t": [f"teacher (bot mirrored) {data.TEACHER_WIN:.1%}"]}))
        .mark_rule(strokeDash=[4, 4], color=data.REFERENCE_LINE_COLOR)
        .encode(y="y:Q")
    )
    teacher_label = teacher.mark_text(align="left", dx=4, dy=-6).encode(x=alt.value(0), text="t:N")
    summary = (
        f"{s['start_win']:.0%} at random init, {s['best_win']:.1%} at best "
        f"({s['best_phase']} epoch {s['best_epoch']}), {s['latest_win']:.1%} at the last epoch"
    )
    chart = (base.mark_line(strokeWidth=2) + points + teacher + teacher_label).properties(
        height=WIN_RATE_CHART_HEIGHT_PX,
        title="Win rate by epoch; marker shape shows the phase",
        # Vega puts the description on the rendered chart as its aria-label.
        description=f"Line chart of win rate against the scripted bot for every training epoch: {summary}.",
    )
    st.altair_chart(chart, width="stretch")
    st.caption(
        f"Text version: {summary}. Circles = imitation, squares = PPO vs bot, "
        f"triangles = PPO self-play. The dashed line at {data.TEACHER_WIN:.1%} is the teacher being imitated "
        "(the simulator's bot playing itself)."
    )


def render_training(df: pd.DataFrame) -> None:
    """Render training KPIs, win-rate curve, and per-epoch data table."""
    st.header("Training: random init to final checkpoint")
    if df.empty:
        st.info("No training metrics yet: run `python -m agent.train_bc`.")
        return
    s = data.training_summary(df)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Random init win rate", f"{s['start_win']:.0%}")
    c2.metric("Latest epoch win rate", f"{s['latest_win']:.1%}", f"{(s['latest_win'] - s['start_win']) * 100:+.1f} pts")
    c3.metric(
        "Best epoch",
        f"{s['best_win']:.1%}",
        f"{s['best_phase']} epoch {s['best_epoch']}",
        delta_color="off",
        delta_arrow="off",
    )
    c4.metric("Epochs logged", f"{s['epochs']}")
    _render_training_chart(df, s)
    cols = [
        "step",
        "phase_label",
        "loss",
        "val_loss",
        "val_gate_acc",
        "val_tile_acc",
        "kl_bc",
        "ent",
        "win_rate",
        "draw_rate",
        "cards_per_game",
    ]
    with st.expander("Data table: losses and win rate for every epoch"):
        table = df[[c for c in cols if c in df]].rename(columns=data.COLUMN_LABELS)
        st.dataframe(table.style.format(precision=3, na_rep="-"), width="stretch", hide_index=True)
        st.download_button(
            "Download win rate by epoch as CSV",
            table.to_csv(index=False),
            file_name="win_rate_by_epoch.csv",
            mime="text/csv",
            help="The same rows as the table above, for a spreadsheet or a screen reader.",
        )


def render_heatmap(df: pd.DataFrame) -> None:
    """Render the evaluation card-placement heatmap and top-tile table."""
    st.subheader("Where the agent deploys cards (evaluation games)")
    if not df.empty and "heatmap" in df:
        df = df[df.apply(data.has_heatmap, axis=1)]
    if df.empty or "heatmap" not in df:
        st.info("No placement data yet.")
        return
    options = [f"{int(r.step)}: {r.phase_label} epoch {int(r.epoch)}" for r in df.itertuples()]
    pick = st.select_slider(
        "Epoch shown in the heatmap",
        options=options,
        value=options[-1],
        help="Each option is the continuous epoch number, then the training phase and the epoch within it. "
        "With the keyboard: Tab to the slider, then the left and right arrow keys.",
    )
    row = df.iloc[options.index(pick)]
    hm = data.heatmap_frame(row["heatmap"])
    halves = data.heatmap_halves(hm)
    riv, tw = arena_overlay()
    left, right = st.columns([1, 1])
    left.altair_chart(
        (tile_heatmap(hm, "count", "Plays", "d") + riv + tw).properties(
            width=300,
            height=533,
            title=alt.TitleParams("Card placements", subtitle=f"Epoch {pick}"),  # two lines fit the narrow map
            description=(
                f"Heatmap of the 18 by 32 tile arena for epoch {pick}: {int(hm['count'].sum())} card plays, "
                f"{halves['my_half']:.0%} on my half and {halves['enemy_half']:.0%} on the enemy half. "
                "The tables next to the chart list the tiles."
            ),
        ),
        width="content",
    )
    right.markdown(
        f"**{int(hm['count'].sum())} plays** in this epoch's evaluation games: "
        f"{halves['my_half']:.0%} on my half, {halves['enemy_half']:.0%} on the enemy half.  \n"
        "Top = enemy side, bottom = my side; the shaded band is the river (gaps are the bridges). "
        "Large outlined squares are towers (solid line and the word mine, dashed line and the word enemy). "
        "A tile with at least one play "
        "has a thin dark outline, and a darker fill means more plays. Plays above the river are spells, "
        "or troops after a tower falls."
    )
    with st.expander("All 576 tiles for this epoch (table and CSV)"):
        full = hm[["col", "row", "count", "share"]].rename(columns=data.COLUMN_LABELS)
        st.dataframe(full.style.format({data.COLUMN_LABELS["share"]: "{:.1%}"}), hide_index=True, width="stretch")
        st.download_button(
            "Download placements as CSV",
            full.to_csv(index=False),
            file_name=f"placements_epoch_{int(row['step'])}.csv",
            mime="text/csv",
        )
    right.caption("Most-used tiles (the same data as the heatmap)")
    top = hm.sort_values("count", ascending=False).head(8)
    right.dataframe(
        top[["col", "row", "count", "share"]]
        .rename(columns=data.COLUMN_LABELS)
        .style.format({data.COLUMN_LABELS["share"]: "{:.1%}"}),
        hide_index=True,
        width="stretch",
    )


# --------------------------------------------------------------------------- live play
def _start_match() -> bool:
    """Launch the phone match runner in the background (output in logs/launcher.log); False if refused.

    Refused when the controls are off (defence in depth: the button is hidden then too) or when a
    launcher or agent is already running, so repeated clicks cannot start duplicate processes.
    """
    if not data.controls_enabled() or data.launcher_running():
        return False
    (ROOT / "logs").mkdir(exist_ok=True)
    # The child inherits the file descriptor, so the parent can close its handle right away.
    with (ROOT / "logs" / "launcher.log").open("a") as log:
        cmd = [sys.executable, "-u", "-m", "live.launcher"]
        # This interpreter running the repo's own launcher module; nothing from the page is passed in.
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)  # noqa: S603
    data.LAUNCHER_PID.parent.mkdir(exist_ok=True)
    data.LAUNCHER_PID.write_text(str(proc.pid))  # claim the lock now, so a quick second click is refused
    return True


def _render_phone_controls() -> None:
    """Start/Stop buttons and the launcher status line (only when controls are enabled)."""
    b1, b2, b3 = st.columns([1, 1, 4])
    if b1.button("Start match", type="primary", help="Opens Clash Royale and starts a Training Camp match"):
        if _start_match():
            st.toast("Starting a training match on the phone")
        else:
            st.toast("A match or the agent is already running")
    if b2.button("Stop agent", help="Stops the agent; the game itself keeps running"):
        data.LIVE_STOP.touch()
        st.toast("Agent stopping")
    status = data.sanitize_launch_status(data.read_json(data.LAUNCH_STATUS))
    if status:
        line = f"Start match: {status['msg']} ({data.live_state_age(status):.0f} s ago)"
        {"error": b3.error, "in_battle": b3.success}.get(status["state"], b3.info)(line)
    else:
        b3.caption("Start match only opens Training Camp. It never presses Battle once multiplayer is unlocked.")


def render_live_view(*, paused: bool = False) -> None:
    """Render live phone status, controls, placement map, and decision log.

    main() runs this as a fragment that refreshes every LIVE_REFRESH_S seconds unless the viewer
    paused live updates; while paused, the moving video streams are replaced by the last still frame.
    """
    st.header("Live phone view")
    names = card_names()
    if not data.controls_enabled():
        st.caption(
            "Read-only view: phone controls are off. On the laptop connected to the phone, start the "
            f"dashboard with `{data.CONTROLS_ENV}=1` to show the Start match and Stop agent buttons."
        )
    else:
        _render_phone_controls()

    state = data.sanitize_live_state(data.read_json(data.LIVE_STATE))
    if not state or not data.LIVE_FRAME.exists():
        st.info("No live feed. Start one with `python -m live.play --ckpt checkpoints/ppo/final.pt --dry-run`.")
        return
    age = data.live_state_age(state)
    if age > data.LIVE_STALE_S:
        st.warning(f"Live feed stopped {age:.0f} s ago; showing the last frame and decision.")
    stream = data.safe_stream_url(state.get("stream")) if age <= data.LIVE_STALE_S and not paused else None
    pid = html.escape(str(state.get("pid", "")))

    left, mid, right = st.columns([0.9, 1.2, 0.9])
    with left:
        if stream:
            # An <img> on the agent's MJPEG stream keeps playing without Streamlit redrawing it.
            st.markdown(
                f'{REDUCED_MOTION_CSS}<img class="{LIVE_STREAM_CLASS}" src="{stream}/phone?pid={pid}" '
                'width="330" height="754" '
                'style="border-radius:8px;object-fit:contain;background:#000;max-width:100%;height:auto" '
                f'alt="Live phone screen with the agent\'s detections drawn on it">{REDUCED_MOTION_NOTE}',
                unsafe_allow_html=True,
            )
        else:
            frame = data.read_frame(data.LIVE_FRAME)
            if frame is not None:
                st.image(
                    frame,
                    width=330,
                    caption="Last captured phone screen (still frame)",
                    alt="Still frame of the phone screen with the agent's detections drawn on it",
                )
        st.caption(
            "What the agent reads: hand, elixir and tower hit points. Yellow rings mark enemy troops it has "
            "detected; the yellow box and arrow are its intended play."
        )
    with mid:
        render_live_decision(state, names)
    with right:
        render_live_map(state, names, stream, pid)


def render_live_decision(state: dict[str, Any], names: dict[str, str]) -> None:
    """Render the latest decision: status metrics, the option probabilities and what was read from the screen."""
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Mode", str(state.get("mode", "?")) + (" (paused)" if state.get("paused") else ""))
    m2.metric("Loop time", f"{state.get('latency_ms', {}).get('total', 0):.0f} ms")
    m3.metric("Elixir read", f"{state.get('elixir', 0):.1f}")
    m4.metric("Enemies seen", f"{state.get('units', 0)}" if state.get("in_battle") else "no battle")
    st.markdown(f"**Model decision:** {html.escape(data.decision_text(state, names))}")
    hand = state.get("hand") or [None] * 4
    probs = state.get("probs") or [1, 0, 0, 0, 0]
    chosen = 0 if not state.get("action") else 1 + (state["action"] - 1) // data.TILES
    options = ["Wait"] + [f"Slot {i + 1}: {data.card_name(c, names)}" for i, c in enumerate(hand)]
    table = pd.DataFrame(
        {
            "Option": options,
            "Probability": probs,
            "Chosen": ["yes" if i == chosen else "" for i in range(len(options))],
        }
    )
    st.caption("Decision probabilities (play-or-wait is near-greedy, so values are usually near 0% or 100%)")
    st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        column_config={
            "Probability": st.column_config.ProgressColumn("Probability", format="percent", min_value=0, max_value=1)
        },
    )
    towers = state.get("towers", {})
    info = pd.DataFrame(
        {
            "Read from screen": ["Hand", "Next card (inferred)", "My towers L / R / King", "Enemy towers L / R / King"],
            "Value": [
                ", ".join(data.card_name(c, names) for c in hand),
                data.card_name(state.get("next_card"), names),
                " / ".join(f"{v:.0%}" for v in towers.get("my", [])),
                " / ".join(f"{v:.0%}" for v in towers.get("enemy", [])),
            ],
        }
    )
    st.dataframe(info, hide_index=True, width="stretch")


def render_live_map(state: dict[str, Any], names: dict[str, str], stream: str | None, pid: str) -> None:
    """Render the tile-placement map (live stream if there is one, else a chart) with its text alternative."""
    tile_probs = state.get("tile_probs")
    label = data.card_name(state.get("tile_card"), names)
    st.subheader(f"Where it would place {label}" if tile_probs is not None else "Placement map", anchor=False)
    if stream:
        best = state.get("tile_best")
        where = f"; most likely tile column {best[0]}, row {best[1]}" if best else ""
        card = f" for {label}" if state.get("tile_card") else ""
        map_alt = f"Placement probability map{card}{where}"
        st.markdown(
            f'<img class="{LIVE_STREAM_CLASS}" src="{stream}/map?pid={pid}" width="252" height="448" '
            f'style="border-radius:6px" alt="{html.escape(map_alt)}">',
            unsafe_allow_html=True,
        )
    elif tile_probs is not None and len(tile_probs) == data.TILES:
        tdf = pd.DataFrame(
            [(i % data.COLS, i // data.COLS, v) for i, v in enumerate(tile_probs)], columns=["col", "row", "prob"]
        )
        riv, tw = arena_overlay()
        st.altair_chart(
            (tile_heatmap(tdf, "prob", "Tile probability", ".0%") + riv + tw).properties(
                width=250,
                height=444,
                title=alt.TitleParams("Placement probability", subtitle=f"Card: {label}"),
                description=(
                    f"Heatmap of the 18 by 32 tile arena: probability that the model places {label} on each "
                    "tile. The table below lists the five most likely tiles."
                ),
            ),
            width="content",
        )
    else:
        st.caption("No placement map: the model has no card it wants to play.")
        return
    if state.get("tile_best"):
        col, row = state["tile_best"]
        st.caption(
            f"Most likely tile: column {col}, row {row} ({state.get('tile_max', 0):.0%}). Top = enemy side; "
            "a darker tile = more likely; on the moving map, dots are enemy troops the agent sees."
        )
    if tile_probs is not None:
        st.caption("Five most likely tiles (the same data as the map)")
        st.dataframe(data.top_tiles(tile_probs).style.format({"Probability": "{:.1%}"}), hide_index=True)


def render_live_log(live: list[dict[str, Any]]) -> None:
    """Render latency metrics, the per-stage medians and the recent decisions from runs/live.jsonl."""
    st.header("Live play log")
    ldf = data.latency_frame(live)
    if ldf.empty:
        st.info("No live data yet: run `python -m live.play --ckpt checkpoints/ppo/final.pt --dry-run`.")
        return
    acts = ldf[(ldf["action"] > 0) & ldf["skip"].isna()] if "skip" in ldf else ldf[ldf["action"] > 0]
    a1, a2, a3, a4 = st.columns(4)
    a1.metric("Median latency", f"{ldf['total_ms'].median():.0f} ms")
    a2.metric(
        "95th-percentile latency",
        f"{ldf['total_ms'].quantile(0.95):.0f} ms",
        help="95 in 100 decisions were at least this fast, from screen capture to tap.",
    )
    a3.metric("Actions (window)", f"{len(acts)}")
    a4.metric("Mode", "dry-run" if ldf.iloc[-1].get("dry_run") is True else "LIVE")
    chart = (
        alt.Chart(ldf.tail(300))
        .mark_line(strokeWidth=2, color=data.SERIES_COLOR)
        .encode(
            x=alt.X("i:Q", title="Decision number"),
            y=alt.Y("total_ms:Q", title="End-to-end latency (ms)"),
            tooltip=[
                alt.Tooltip("i:Q", title="Decision number"),
                alt.Tooltip("total_ms:Q", format=".0f", title="Latency (ms)"),
            ],
        )
        .properties(
            height=220,
            title="End-to-end latency per decision",
            description=(
                "Line chart of end-to-end latency in milliseconds for the most recent decisions; the median is "
                f"{ldf['total_ms'].median():.0f} ms. The tables below give the per-stage medians and every decision."
            ),
        )
    )
    st.altair_chart(chart, width="stretch")
    st.caption("Median latency by stage (ms)")
    stages = data.stage_latency(ldf).rename(columns=str.capitalize)
    st.dataframe(stages.style.format("{:.0f}"), hide_index=True)
    shown = [
        c for c in ("battle_t", "card", "tile", "p_play", "tile_conf", "elixir", "tapped", "total_ms") if c in acts
    ]
    st.caption("Last 15 actions")
    recent = acts.tail(15).iloc[::-1][shown].rename(columns=data.COLUMN_LABELS)
    st.dataframe(recent, hide_index=True, width="stretch")
    with st.expander("Every decision in the window (table and CSV)"):
        cols = [c for c in ("i", "battle_t", "action", "card", "tile", "skip", "total_ms") if c in ldf]
        every = ldf[cols].rename(
            columns={"i": "Decision number", "action": "Action", "skip": "Held back", **data.COLUMN_LABELS}
        )
        st.dataframe(every, hide_index=True, width="stretch")
        st.download_button("Download decisions as CSV", every.to_csv(index=False), "live_decisions.csv", "text/csv")


def render_live_sections(*, paused: bool) -> None:
    """Live phone view and live play log; main() reruns this every LIVE_REFRESH_S unless paused."""
    render_live_view(paused=paused)
    st.divider()
    render_live_log(read_jsonl_cached(data.LIVE))


# --------------------------------------------------------------------------- page
ABOUT_TEXT = """
**What is on this page, in order**

1. **Final evaluation**: how often the trained agent wins 1,000 games against each opponent, next to
   the same network before training.
2. **Training**: win rate after every training epoch (one pass over the training data or one round of
   self-improvement), then a map of where the agent places its cards.
3. **Live phone view** and **Live play log**: what the agent sees and decides while it plays on a
   phone. On the hosted copy no phone is connected, so these sections say that there is no live feed.

**Terms used**

- *Imitation (behavioural cloning)*: the agent first learns by copying the moves of the simulator's
  built-in bot, called the teacher.
- *PPO*: Proximal Policy Optimization, a reinforcement-learning method. The agent plays games and
  shifts towards the moves that led to wins.
- *KL divergence*: a measure of how far the agent's choices have moved from the imitation policy.
- *95% confidence interval*: the range that would contain the true win rate in 95 of 100 repeats.
- *Tile*: one square of the 18-column by 32-row arena grid. Row 0 is the enemy's back line.
- *Elixir*: the in-game resource spent to play a card.

**Reading it without the charts, or with a keyboard**

- Every chart has the same information as text or as a table next to it, and each chart carries a
  one-sentence description for screen readers.
- The tables are drawn by Streamlit on a canvas, which some screen readers read poorly. The
  "Download ... as CSV" buttons give the same rows as a file.
- Colour is never the only cue: training phases also differ by marker shape, towers by solid or
  dashed outline, and used tiles on the placement map have a dark outline.
- Keyboard: Tab moves between controls; Enter or Space opens a section like this one; the left and
  right arrow keys move the epoch slider; Space flips the "Pause live updates" switch.
- The live sections refresh by themselves (every second while the agent plays, every ten seconds
  otherwise). "Pause live updates" stops that and replaces the moving video with a still frame.
"""


def render_about() -> None:
    """Render the collapsed "About this page" guide: layout, glossary, keyboard and screen-reader notes."""
    with st.expander("About this page and how to read it"):
        st.markdown(ABOUT_TEXT)


def main() -> None:
    """Render the whole page: results, training, placement map, then the self-refreshing live sections."""
    st.title("CR Agent: a Clash Royale agent trained from random weights")
    st.caption(
        "847,619-parameter Transformer policy. Random init, then imitation of the simulator's bot, "
        "then PPO (Proximal Policy Optimization, a reinforcement-learning method) and self-play. "
        "No pre-trained weights and no external AI APIs."
    )
    render_about()
    training = data.training_frame(read_jsonl_cached(data.METRICS))
    render_final_results()
    st.divider()
    render_training(training)
    render_heatmap(training)
    st.divider()
    paused = st.toggle(
        "Pause live updates",
        key="live_paused",
        help="Stops the once-a-second refresh and the moving phone video, so the page holds still.",
    )
    # Refresh every second while the agent is writing a live feed, slowly otherwise (so the page notices
    # when one starts), and never while paused.
    active = data.live_feed_active(data.sanitize_live_state(data.read_json(data.LIVE_STATE)))
    run_every = None if paused else (LIVE_REFRESH_S if active else IDLE_REFRESH_S)
    st.fragment(run_every=run_every)(render_live_sections)(paused=paused)


main()
