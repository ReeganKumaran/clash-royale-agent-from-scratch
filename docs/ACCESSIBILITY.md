# Accessibility

Scope: the Streamlit dashboard (`dashboard/app.py`, `dashboard/data.py`, `.streamlit/config.toml`)
against WCAG 2.2 AA, and the repository. Each row names the tests that fail if the property
regresses, without the `test_` prefix: `A:` is `tests/test_accessibility.py`, `D:` is
`tests/test_dashboard.py`.

## WCAG 2.2 mapping

| Criterion | How the dashboard meets it | Test |
|---|---|---|
| 1.1.1 Non-text content | Each chart sets a Vega `description` with its headline numbers; it is rendered as the chart's `aria-label`. Each chart also has a sentence or table beside it with the same data. Live-stream images and the still frame have alt text. | A: `every_chart_has_a_title_a_description_and_titled_axes`, `chart_descriptions_carry_the_numbers_not_just_the_chart_type`, `still_frame_has_alt_text`; D: `accessibility_every_chart_has_a_text_alternative`, `accessibility_raw_html_images_have_alt_text` |
| 1.3.1 Info and relationships | One `h1`, sections as `h2`, sub-sections as `h3`, no skipped level. Table headers are words, not field names. | A: `headings_do_not_skip_a_level`, `table_headers_are_human_readable` |
| 1.4.1 Use of colour | Phases: marker shape and colour in one legend. Towers: solid or dashed outline plus the words "mine" and "enemy" on the map. Used heatmap tiles: a dark outline. Reference values on metrics: grey, no arrow. | A: `phase_legend_shows_shape_as_well_as_colour`, `towers_differ_by_line_style_and_a_written_label_as_well_as_colour`, `reference_values_have_no_direction_arrow` |
| 1.4.3 Contrast (text) | The theme is pinned to light with a blue accent in place of Streamlit's default red. | A: `configured_theme_meets_text_and_control_contrast` |
| 1.4.11 Non-text contrast | Categorical colours are Okabe-Ito blue, vermillion and bluish green; each has at least 3:1 on the light and the dark background. The heatmap is a single-hue light-to-dark scale with a titled legend. | A: `categorical_colours_come_from_a_colour_blind_safe_palette`, `chart_colours_have_3_to_1_contrast_on_light_and_dark_backgrounds`, `heatmap_marks_have_3_to_1_contrast_against_empty_tiles`, `heatmap_uses_a_sequential_scale_with_a_titled_legend_and_outlined_used_tiles` |
| 2.1.1 Keyboard | Only native Streamlit controls are used; the slider's help text says which keys move it. | A: `controls_whose_purpose_is_not_obvious_have_help_text` |
| 2.2.2 Pause, stop, hide; 2.3.3 Animation | Live sections refresh every 1 s with a feed and every 10 s without. "Pause live updates" stops the refresh and swaps the video for a still frame. With `prefers-reduced-motion: reduce` the video is hidden and a sentence says how to see the still frame. | A: `live_refresh_is_no_faster_than_once_a_second_and_can_be_paused`, `moving_video_is_hidden_for_viewers_who_ask_for_reduced_motion` |
| 2.4.2 Page titled; 2.4.6 Headings and labels | Tab title "Clash Royale agent: training results and live play"; every chart has a title and titled axes; tooltips use words. | A: `page_title_names_the_subject`, `tooltips_use_words_not_symbols` |
| 3.1.4 Abbreviations (AAA), 3.1.5 Reading level (AAA) | PPO is expanded at first use; BC, KL, CI, p95 and HP are written out; an "About this page and how to read it" section explains the layout, the terms and keyboard use. | A: `abbreviations_are_expanded_where_first_used`, `about_section_explains_layout_terms_and_keyboard_use` |
| 3.3.2 Labels; 4.1.2 Name, role, value | Every switch, slider and button has a visible text label; none is hidden or collapsed. | A: `every_widget_has_a_visible_label` |
| 4.1.3 Status messages | Missing data gives an `st.info` sentence naming the command to run; a stopped feed gives an `st.warning` with its age. No blank areas, no tracebacks. | A: `missing_data_shows_a_message_that_names_the_next_step`, `stopped_feed_is_reported_in_words_with_its_age` |
| Non-visual data access | CSV downloads for the final evaluation, win rate by epoch, placements and live decisions. | A: `every_results_table_has_a_csv_download` |

## Contrast ratios

Computed by `data.contrast_ratio` (WCAG relative luminance); asserted in the tests above.

| Colour | Used for | On white `#ffffff` | On dark `#0e1117` | On empty tile `#eef3ea` |
|---|---|---|---|---|
| `#0072B2` | Imitation phase, own towers, latency line | 5.19 | 3.64 | 4.60 |
| `#D55E00` | PPO vs bot phase, enemy towers | 3.87 | 4.89 | 3.43 |
| `#009E73` | PPO self-play phase | 3.42 | 5.52 | 3.04 |
| `#666666` | Dashed teacher line | 5.74 | 3.29 | 5.10 |
| `#08306b` | Outline of used heatmap tiles | | | 11.33 |
| `#1a1a1a` | Tower labels | | | 15.45 |

Theme: body text `#31333f` is 12.53:1 on the page and 11.18:1 on the secondary background; the
accent `#0072B2` is 5.19:1 and 4.63:1 (Streamlit's default `#ff4b4b` is 3.30:1 on white).

## Known limits

- Streamlit draws tables on a canvas. Screen-reader support for them is Streamlit's; the CSV
  downloads are the alternative. Two short live tables (decision probabilities, values read from
  the screen) have no CSV.
- Focus order, focus styling, the `lang="en"` attribute and metric markup come from Streamlit.
- A viewer can still choose Streamlit's dark theme from the page menu. Chart colours are checked on
  it; Streamlit's own dark-theme text colours are not.
- The river band on the arena maps is 1.98:1 against empty tiles. It is a landmark described in
  the text beside the map, not data.
- The teacher label in the win-rate chart uses Streamlit's chart text colour (not asserted); the
  caption repeats its value. Tower legend swatches show colour only; the map has the other cues.
- Start/Stop feedback uses short-lived toasts, only on the operator's laptop; a status line
  repeats the state.
- Checked in Chrome on macOS: chart `aria-label`s, heading order, the reduced-motion style rule,
  the merged phase legend and the tower outlines. No screen-reader session was run.

## Checking it yourself

```bash
.venv/bin/python -m pytest -q tests/test_accessibility.py tests/test_dashboard.py
.venv/bin/streamlit run dashboard/app.py
```

Keyboard walk-through: Tab to "About this page and how to read it" and press Enter; Tab to
"Epoch shown in the heatmap" and press the left and right arrow keys; Tab to each "Download ... as
CSV" button and press Enter; Tab to "Pause live updates" and press Space.

## Repository

- One-command setup: `make setup` runs `scripts/setup.sh`, which stops with a message naming the
  missing requirement (for example Node.js 20+).
- All 14 `<img>` tags in `README.md` have descriptive alt text; badges have alt text.
- Missing-data messages in the dashboard name the command that produces the data.
