# CR Agent: a Clash Royale agent trained from blank weights

**PS-AI-02 — Build & train a deep learning model from scratch to play Clash Royale.** An 847,619-parameter
Transformer policy that starts from random weights, learns by imitation and then reinforcement learning
in a headless simulator, beats a random-move bot in **99.6%** of 1,000 held-out games, and plays live
Training Camp matches on an Android phone. The network itself needs about 1.2 ms per decision on one CPU
thread of an Apple Silicon (arm64) Mac and about 4.8 ms on an x86-64 Windows laptop (model inference
only; screen capture and screen reading on the phone take longer).

[![CI](https://github.com/gokul6350/clash-royale-agent-from-scratch/actions/workflows/ci.yml/badge.svg)](https://github.com/gokul6350/clash-royale-agent-from-scratch/actions/workflows/ci.yml)
![params](https://img.shields.io/badge/parameters-847%2C619_(%3C10M)-blue)
![tests](https://img.shields.io/badge/tests-221_passing-brightgreen)
![coverage](https://img.shields.io/badge/coverage-93%25-brightgreen)
![license](https://img.shields.io/badge/license-MIT-lightgrey)

| | |
|---|---|
| Hosted dashboard (read-only) | **[cr-agent-from-scratch.streamlit.app](https://cr-agent-from-scratch.streamlit.app)**: held-out results, win rate from epoch 0, placement heatmaps |
| Live play | Runs on a laptop that drives an Android phone over USB: `CR_DASHBOARD_CONTROLS=1 streamlit run dashboard/app.py` |
| Submission checkpoint | [`checkpoints/ppo/final.pt`](checkpoints/ppo/final.pt) (3.4 MB) |
| Rubric → evidence map | [`EVALUATION.md`](EVALUATION.md) |
| Full training evidence | [`training_evidence/EVIDENCE.md`](training_evidence/EVIDENCE.md) |
| Technical details | [`docs/TECHNICAL.md`](docs/TECHNICAL.md) (observation, model, perception, live play) |

---

## Submission at a glance

**Chosen vertical.** *Clash of Commits*, problem statement **PS-AI-02**: build and train a compact deep
learning model from scratch that plays Clash Royale. The persona is a clan at a 24-hour hackathon that
needs an agent which reads the board, manages elixir and places counters in real time, without hard-coded
if-else rules or a slow cloud language model.

**Approach and logic.** The agent is a smart, context-driven decision maker. Every 0.5–1 s it reads the
current game context (its four cards, elixir, tower health and every visible unit) and decides *whether*
to act and *what* and *where* to play:

1. **Observe:** the board becomes 64 unit tokens plus elixir, time, towers, hand and next card, mirrored
   so the agent always plays from the bottom.
2. **Mask:** illegal moves (not enough elixir, illegal tiles) are removed using the game's own rules, so
   every decision is valid.
3. **Decide:** a 3-layer Transformer (847,619 parameters, random init) outputs *wait*, or *card × tile*
   from 2,305 actions.
4. **Learn:** imitation of a scripted bot (20,000 games), then PPO with a KL anchor, then self-play.

**How it works end to end.** Training runs headless in an open-source simulator (about 120 games/s).
The same policy then plays the real game: phone screen → screen reading → the same observation →
policy → two ADB taps. The dashboard shows held-out results, the win-rate curve from epoch 0 to the
final checkpoint and per-epoch placement heatmaps; it is [hosted read-only](https://cr-agent-from-scratch.streamlit.app) and, on the laptop
driving the phone, adds a live view with the model's probabilities and intended tile.

**Assumptions.** The simulator approximates the real game; the live demo uses Training Camp or
Friendly Battles only, on a secondary account; the phone runs at a fixed resolution that matches
`config/calibration.json`; the hosted dashboard shows recorded results, because live play needs a phone on USB.
The full list is under [Assumptions and limitations](#assumptions-and-limitations).

## The problem and how this solves it

The [problem statement](PROBLEM.md) asks for a compact (<10M parameters) deep learning agent, trained
from blank random weights without pre-trained gameplay models or external AI APIs, that plays Clash
Royale in real time, beats a random or naive bot, and comes with a live dashboard showing a placement
heatmap and win-rate progression from epoch 1 to the final checkpoint.

| Requirement in the problem statement | How CR Agent meets it | Where |
|---|---|---|
| Compact model, under 10M parameters | 847,619 parameters (8.5% of the budget), checked by a test and in CI | [`agent/model.py`](agent/model.py), `tests/test_model.py` |
| Blank random weights, no pre-trained gameplay models | Built from `torch.manual_seed(0)`; only this repo's own checkpoints are ever loaded | [`agent/train_bc.py`](agent/train_bc.py), [`agent/common.py`](agent/common.py) |
| Trained by imitation, RL or self-play | Imitation of the simulator's bot (20,000 games), then PPO with action masking and a KL anchor, then self-play | [`agent/train_bc.py`](agent/train_bc.py), [`agent/train_ppo.py`](agent/train_ppo.py) |
| No external AI APIs for decisions | The policy runs locally on CPU; nothing in the decision path makes a network call | [`live/play.py`](live/play.py) |
| Reads the board, manages elixir, picks counters and exact tiles | Board-as-tokens observation (64 units + elixir, towers, hand); one action = wait, or one of 4 cards × 576 tiles, masked by elixir and deploy rules | [`sim/env.py`](sim/env.py), [`live/obs_builder.py`](live/obs_builder.py) |
| Plays live and autonomously, in real time | Phone screen → same 399-float observation → policy → two ADB taps, Training Camp only | [`live/`](live/) |
| Beats a random or naive bot | **99.6%** vs random legal moves (1,000 held-out games); the untrained network wins 36.8% | [`runs/eval_baselines.json`](runs/eval_baselines.json) |
| Live dashboard: placement heatmap and win rate from epoch 1 to final | Streamlit dashboard: held-out results, win rate by epoch from epoch 0, per-epoch placement heatmap, live phone view and decision log | [`dashboard/app.py`](dashboard/app.py) |
| Training Camp / Friendly Battles only | The launcher refuses to press multiplayer *Battle* | [`live/launcher.py`](live/launcher.py) |

## Results

All simulator numbers use **held-out seeds** (from 10,000,000; never used in training) and **1,000 games
per row**, with Wilson 95% intervals. The policy samples its moves, so re-running an evaluation gives
numbers a few points either side of these.

| Opponent | Untrained network (epoch 0) | After imitation | **Final (imitation → PPO → self-play)** |
|---|---|---|---|
| Random legal moves | 36.8% (368/1000) | — | **99.6%** (996/1000, CI 99.0–99.8) |
| Simulator's scripted bot, same deck | 0.4% (4/1000) | 46.7% | **52.0%** (520/1000, CI 48.9–55.1) |
| Scripted bot with a random deck | — | 61.7% | **66.9%** |
| Idle opponent (sanity check) | 100% | — | 100% |

**Fresh test seeds** (from 5,000,000; never used in training or per-epoch evaluation, run once after training): 99.5% vs random (995/1000), 52.3% vs the scripted bot (523/1000), 100% vs idle, in [`runs/test_eval.json`](runs/test_eval.json).

Sources: [`runs/eval_baselines.json`](runs/eval_baselines.json), [`runs/eval_baselines_init.json`](runs/eval_baselines_init.json),
[`training_evidence/logs/final_eval.log`](training_evidence/logs/final_eval.log). The scripted bot is also the
teacher; mirrored onto our side it wins 44.5%, so the final policy is slightly stronger than what it imitated.

**On a real phone** (tutorial and Training Camp, against the game's trainer AI): 3 wins and 3 losses over
6 matches (W 3–0, L 1–2, L 0–3, W 3–1, W 2–0, L 0–1). That is a small sample; each match is described in
[`docs/TECHNICAL.md`](docs/TECHNICAL.md#on-the-phone-so-far), with screenshots in
[`training_evidence/images/`](training_evidence/images/INDEX.md).

![Win rate against the scripted bot by epoch, from random initialisation](training_evidence/charts/02_win_rate_by_epoch.png)

*Win rate against the scripted bot at every epoch, from the untrained network (epoch 0) through imitation and
PPO. Each point is 200 games, so neighbouring points vary by several percentage points.*

## Architecture

```mermaid
flowchart LR
  subgraph Train["Training (headless simulator, ~120 games/s)"]
    S["Simulator<br/>8 Node workers"] -->|"399-float obs + legal mask"| P
    T["Scripted bot,<br/>run on a mirrored board"] -->|"teacher actions"| BC["Imitation<br/>20,000 games"]
    BC --> P["Policy<br/>847,619 params"]
    P -->|"PPO + KL to imitation,<br/>then self-play"| P
  end
  subgraph Live["Live (Android phone)"]
    C["scrcpy frames"] --> R["Screen reading<br/>elixir, hand, towers, enemies"]
    R -->|"sanitized, same 399-float obs"| P2["Same policy"]
    P2 -->|"wait, or card + tile"| A["ADB taps"]
  end
  P -. "checkpoint" .-> P2
  P2 --> D["Dashboard<br/>results, win rate by epoch,<br/>heatmap, live view"]
```

- **Observation:** 64 entity tokens `[type, side, x, y, hp, valid]` plus elixir, time, tower HP, hand and
  next card. The board is mirrored so the agent always plays from the bottom.
- **Action:** `0` = wait, otherwise `1 + slot·576 + row·18 + col` (2,305 actions), masked by the
  simulator's own deploy and elixir rules.
- **Network:** `[CLS, STATE, HAND×4, NEXT, UNIT×64]` tokens → 3-layer Transformer (d=128, 4 heads), with a
  gate head (wait + card pointer), an 18×32 tile head and a detached value head.
- **Reward:** +1 win, −1 loss, plus 0.5 × the change in tower-damage difference.

## Tech stack

Python 3.14, PyTorch 2.15 (CPU or Apple MPS), NumPy, Streamlit + Altair (dashboard), OpenCV + scrcpy +
ADB (live play), Node 24 + `tsx` (simulator bridge), pytest, ruff, GitHub Actions. No cloud services: the
problem statement forbids external AI APIs for decisions, and everything runs on one laptop.

## Evaluation criteria

| Criterion | What was done | Files |
|---|---|---|
| **Problem Statement Alignment** | Every requirement maps to working code and measured evidence (table above); held-out results and the epoch-0-to-final curve are on the dashboard | `EVALUATION.md`, `dashboard/app.py`, `runs/` |
| **Code Quality** | One agent, clear packages (`agent/`, `sim/`, `live/`, `dashboard/`); ruff with pyflakes, bugbear, bandit, pyupgrade and a cyclomatic-complexity limit of 10: 0 findings; small single-purpose functions and modules (the live loop is a `LiveSession` class with the video server, drawing and locks in their own modules; the menu driver is a `Launcher` with one handler per screen); typed interfaces (`Capture` protocol), docstrings, named constants; cleanup guaranteed on error paths | `pyproject.toml`, `agent/train_ppo.py`, `dashboard/data.py` |
| **Security** | One safe checkpoint loader (`weights_only=True`, size cap, config validated before allocation); every untrusted input validated (screen readings, dashboard files, CLI arguments, adb strings, simulator commands); read-only public dashboard; hardened local video stream; SHA-pinned CI actions, `pip-audit` and `npm audit`; bandit rules on with no blanket exemptions; no secrets | [`SECURITY.md`](SECURITY.md), `agent/common.py`, `live/device.py`, `dashboard/data.py` |
| **Efficiency** | 847,619 parameters; model inference 1.18 ms per decision on one CPU thread of an Apple Silicon (arm64) Mac (p95 1.22 ms), 4.84 ms on an x86-64 Windows laptop with an AMD Ryzen 9 8940HX (p95 5.60 ms); tile head runs only on rows that play a card; ~120 simulated games/s across 8 workers; cached dashboard reads | `runs/latency.json`, `runs/latency_x86_64.json`, `agent/model.py`, `sim/env.py` |
| **Testing** | 221 tests, 93% line coverage (90% floor in CI), CI on every push: model, security, input sanitization, training maths, dashboard rendering and accessibility, and end-to-end random-init → imitation → PPO → evaluation runs against the real simulator | `tests/`, `.github/workflows/ci.yml` |
| **Accessibility** | Dashboard: one page heading and ordered sections; a text or table alternative for every chart (including a top-5 table for the live placement map); a *Pause live updates* switch that stops auto-refresh and moving video (WCAG 2.2.2); labelled heatmap axes; human-readable table headers; descriptive alt text; phases told apart by marker shape and towers by solid/dashed outline, never by colour alone. Repo: one-command setup, pinned simulator, clear errors | `dashboard/app.py`, `tests/test_dashboard.py`, `scripts/setup.sh` |

## Setup, run and test

Requirements: Python 3.12+ (3.14 used), Node 20+ and git. For live play only: `adb`, `scrcpy` and an
Android phone with USB debugging.

```bash
git clone https://github.com/gokul6350/clash-royale-agent-from-scratch.git && cd clash-royale-agent-from-scratch
bash scripts/setup.sh                       # venv, pinned dependencies, simulator at its pinned commit

.venv/bin/python -m agent.model             # 847,619 parameters, 8.5% of the 10M limit
.venv/bin/python -m pytest                  # 221 tests (simulator tests run because setup fetched it)
.venv/bin/ruff check . && .venv/bin/ruff format --check .
.venv/bin/streamlit run dashboard/app.py    # dashboard on http://127.0.0.1:8501
```

Reproduce the evidence:

```bash
.venv/bin/python training_evidence/verify_training.py                 # hashes, random-init fingerprint, quick checks (~40 s)
.venv/bin/python -m agent.eval_baselines --games 1000                 # final model vs random / idle / scripted bot (~5 min)
.venv/bin/python -m agent.eval_baselines --ckpt init --games 1000 --out eval_baselines_init.json
.venv/bin/python -m agent.bench_latency                               # decision latency, writes runs/latency.json
```

Retrain from scratch: `python -m agent.train_bc` (20,000 teacher games, then imitation), then
`python -m agent.train_ppo`. Live play: see [`docs/TECHNICAL.md`](docs/TECHNICAL.md#live-play).

**Environment variables:** none are needed. `CR_DASHBOARD_CONTROLS=1` shows the phone controls
(Start match, Stop agent) on the dashboard; without it the dashboard is read-only, which is how it is hosted. No secrets or API keys are
used anywhere.

## Deployment

The dashboard is hosted on Streamlit Community Cloud at **https://cr-agent-from-scratch.streamlit.app**, deployed straight from
`main` with `dashboard/app.py` as the entrypoint. Community Cloud installs `dashboard/requirements.txt`
(Streamlit, Altair, pandas, NumPy only, no PyTorch), so the hosted app is small and starts quickly. The
phone controls stay off there because `CR_DASHBOARD_CONTROLS` is not set.

## Repository layout

```
agent/              policy network, imitation and PPO training, evaluation, latency benchmark
sim/                Python wrapper and Node bridge for the third-party simulator
live/               phone capture (device), calibration, screen reading (perception), observation builder,
                    play loop (play: LiveSession), video server (stream), drawing (render), locks, launcher
dashboard/          Streamlit dashboard (app.py) and its tested data layer (data.py)
checkpoints/        the two shipped checkpoints: bc/final.pt and ppo/final.pt
runs/               evaluation results, per-epoch training metrics, latency
training_evidence/  logs, charts, file hashes and a verification script
tests/              221 pytest tests
scripts/            setup.sh (everything) and setup_sim.sh (simulator only)
config/             card metadata, phone calibration, launcher settings
docs/TECHNICAL.md   observation and action contract, model, perception, live play
```

## Assumptions and limitations

- **Simulator.** Training uses an open-source Clash Royale clone ([Tamoura/clash-royale-clone](https://github.com/Tamoura/clash-royale-clone)
  at commit `23b483e5`), unmodified and fetched at setup rather than redistributed. It approximates the real
  game; its scripted bot is both the imitation teacher and the main opponent.
- **PPO adds a little on top of imitation** (46.7% → 52.0% against the scripted bot); most of the skill comes
  from imitation. The win against a random bot is decisive (99.6%).
- **The live sample is small:** 6 phone matches, 3 W / 3 L. The simulator results are the statistically
  meaningful ones.
- **Screen reading is hand-written** (template matching and colour rules, not a trained detector): enemy troops
  are seen as positions without types, and our own troops are not seen.
- **Coverage gaps:** the scrcpy video decoder and the interactive tools (calibration, template capture, preview,
  latency probe) need a real phone and are excluded from coverage. The live loop, launcher and adb layer are tested
  with fake devices, and perception on synthetic frames, not on annotated real screenshots.
- **Rules followed:** Training Camp / Friendly Battles only, on a secondary account; weights trained from random
  initialisation inside this project; no external AI APIs at decision time. Third-party code and ideas are listed
  in [`THIRD_PARTY.md`](THIRD_PARTY.md).

## Team

Built for PromptWars × IEEE RAS VIT Chennai by S K Gokulbarath ([@gokul6350](https://github.com/gokul6350)),
Meda Venkata Sai Charan ([@NINJA981](https://github.com/NINJA981)) and Reegan Kumaran
([@ReeganKumaran](https://github.com/ReeganKumaran)).

Licensed under MIT ([`LICENSE`](LICENSE)); third-party components keep their own terms.
