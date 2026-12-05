# Accessibility of the dashboard

Scope: the Streamlit dashboard in `dashboard/app.py` and `dashboard/data.py`. This page lists what
the code does today, the test that checks each item, and what is not done.

## WCAG 2.2 mapping

| Success criterion | How the dashboard meets it | Checked by |
|---|---|---|
| 1.1.1 Non-text content | The two live-stream `<img>` tags carry alt text; the still frame has a caption. Every chart has a sentence or table next to it with the same data (win-rate "Text version" caption, per-epoch table, most-used-tiles table, all-576-tiles table with CSV download, five-most-likely-tiles table, decision table with CSV download). | `tests/test_dashboard.py`: `test_accessibility_raw_html_images_have_alt_text`, `test_accessibility_every_chart_has_a_text_alternative` |
| 1.3.1 Info and relationships | One page title, then section headers, then subheaders. Table columns use the readable names in `data.COLUMN_LABELS`. | `test_accessibility_single_h1_and_ordered_headings`; `tests/test_accessibility.py`: `test_table_headers_are_human_readable` |
| 1.4.1 Use of colour | Training phases differ by marker shape (circle, square, triangle) as well as colour; towers differ by solid or dashed outline; reference values on the metrics are shown without red/green colouring. | `test_phases_are_also_told_apart_by_marker_shape`, `test_reference_values_are_not_coloured_as_changes` |
| 1.4.11 Non-text contrast | The three phase colours have at least 3:1 contrast against both Streamlit backgrounds (numbers below). | `test_phase_colours_meet_non_text_contrast_on_both_themes` |
| 2.2.2 Pause, stop, hide | The "Pause live updates" switch stops the periodic refresh (1 s with a live feed, 10 s without) and replaces the moving video with the last still frame. | `test_live_updates_can_be_paused` |
| 3.3.2 / 4.1.2 Labels, name and role | Every switch, slider and button has a visible text label; none is hidden or collapsed. The pause switch and the phone-control buttons have help text. | `test_every_widget_has_a_visible_label` |
| 4.1.3 Status messages | Missing data produces an `st.info` sentence that names the command to run, not a blank area or a traceback; a stopped feed produces an `st.warning` with its age in seconds. | `test_missing_data_shows_a_message_instead_of_an_error` |

## Contrast ratios

Computed with the WCAG relative-luminance formula (`contrast_ratio` in `tests/test_accessibility.py`).

| Colour | Used for | On white `#ffffff` | On dark `#0e1117` |
|---|---|---|---|
| `#1f6fd1` | Imitation phase, latency line, own towers | 4.94 | 3.83 |
| `#c75000` | PPO vs bot phase | 4.59 | 4.12 |
| `#007f5f` | PPO self-play phase | 5.00 | 3.78 |
| `#c62828` | Enemy tower outline | 5.62 | 3.36 |
| `#666666` | Dashed teacher reference line | 5.74 | 3.29 |

Only the first three rows are asserted by a test; the last two were computed by hand with the same
function.

## Known limits

- The river band on the placement map (`#7fb2e5` at 55% opacity) is about 2:1 against the empty
  tiles. It is a landmark described in the text beside the map, not data.
- The heatmap uses the single-hue "blues" scale. Tiles with very few plays are close in colour to
  empty tiles; the tile table and CSV give the exact counts.
- The charts do not set an Altair `description`, so a screen reader gets the chart title and the
  adjacent text alternative but no aria-label on the chart itself.
- The tower legend shows colour only; the solid/dashed distinction is explained in the text.
- No theme is pinned in `.streamlit/config.toml`. Streamlit's default accent colour (`#ff4b4b`) is
  3.30:1 on white, below 4.5:1 for text.
- The phase palette has not been run through a colour-vision-deficiency simulation; marker shape is
  the cue that does not depend on colour.
- The live video does not react to the operating system's reduced-motion setting; the pause switch
  is the control.
- Abbreviations (PPO, BC, KL, p95, CI) are not all expanded on the page.
- Keyboard focus order, focus styling, the `lang` attribute and the markup of tables (drawn on a
  canvas) come from Streamlit and cannot be changed from the app. No screen-reader or keyboard
  walk-through of the running page was done for this document.

## Checking it yourself

```
.venv/bin/python -m pytest -q tests/test_accessibility.py tests/test_dashboard.py
streamlit run dashboard/app.py
```

In the browser: Tab through the page and confirm the epoch slider (arrow keys), the table expanders
(Enter) and the "Pause live updates" switch (Space) are reachable and labelled.
