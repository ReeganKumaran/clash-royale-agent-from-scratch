# CR Agent: a Clash Royale agent trained from blank weights

PS-AI-02, "Build and train a deep learning model from scratch to play Clash Royale". An
847,619-parameter Transformer policy starts from random weights, learns by imitation and then
reinforcement learning in a headless simulator, beats a random-move bot in 99.6% of 1,000 held-out
games, and plays live Training Camp matches on an Android phone. Model inference takes 1.2 ms per
decision on one CPU thread of an Apple Silicon Mac and 4.8 ms on an x86-64 Windows laptop.

[![CI](https://github.com/ReeganKumaran/clash-royale-agent-from-scratch/actions/workflows/ci.yml/badge.svg)](https://github.com/ReeganKumaran/clash-royale-agent-from-scratch/actions/workflows/ci.yml)
![parameters: 847,619, under 10M](https://img.shields.io/badge/parameters-847%2C619_(%3C10M)-blue)
![tests: 291 passing](https://img.shields.io/badge/tests-291_passing-brightgreen)
![line coverage: 94%](https://img.shields.io/badge/coverage-94%25-brightgreen)
![license: MIT](https://img.shields.io/badge/license-MIT-lightgrey)

| | |
|---|---|
| Hosted dashboard (read-only) | [cr-agent-from-scratch.streamlit.app](https://cr-agent-from-scratch.streamlit.app) |
| Submission checkpoint | [`checkpoints/ppo/final.pt`](checkpoints/ppo/final.pt) (3.4 MB) |
| Rubric to evidence map | [`EVALUATION.md`](EVALUATION.md) |
| Training evidence | [`training_evidence/EVIDENCE.md`](training_evidence/EVIDENCE.md) |
| Technical details | [`docs/TECHNICAL.md`](docs/TECHNICAL.md) |
| Security and accessibility notes | [`SECURITY.md`](SECURITY.md), [`docs/THREAT_MODEL.md`](docs/THREAT_MODEL.md), [`docs/ACCESSIBILITY.md`](docs/ACCESSIBILITY.md) |

## Contents

1. [Chosen vertical / challenge](#chosen-vertical--challenge)
2. [Approach and logic](#approach-and-logic)
3. [How it works](#how-it-works)
4. [Assumptions](#assumptions)
5. [Problem statement requirements and evidence](#problem-statement-requirements-and-evidence)
6. [Results and measured data](#results-and-measured-data)
7. [Dashboard and phone screenshots](#dashboard-and-phone-screenshots)
8. [Setup, run and test](#setup-run-and-test)
9. [Interface reference](#interface-reference)
10. [Code quality](#code-quality)
11. [Testing](#testing)
12. [Security](#security)
13. [Efficiency](#efficiency)
14. [Accessibility](#accessibility)
15. [How AI assistance was used](#how-ai-assistance-was-used)
16. [Deployment](#deployment)
17. [Repository layout](#repository-layout)
18. [Limitations](#limitations)
19. [Third-party components, team and licence](#third-party-components-team-and-licence)

## Chosen vertical / challenge

Challenge: Clash of Commits (PromptWars × IEEE RAS VIT Chennai, on Hack2skill). Problem statement:
PS-AI-02, reproduced in [`PROBLEM.md`](PROBLEM.md). It asks for a compact deep learning agent
(under 10M parameters) trained from blank random weights, with no pre-trained gameplay models and
no external AI APIs, that plays Clash Royale in real time, beats a random or naive bot, and comes
with a live dashboard showing a placement heatmap and the win rate from epoch 1 to the final
checkpoint. Live play is restricted to Training Camp or Friendly Battles.

## Approach and logic

Every 0.5 s the agent reads the game state and decides whether to act, which card to play and on
which tile. There are no hand-written if-else game rules in the decision; the policy is a neural
network trained in three stages.

1. Observe. The board becomes 64 unit tokens plus elixir, time, tower health, the four hand cards
   and the next card (399 floats). The board is mirrored so the agent always plays from the bottom.
2. Mask. Moves the game would reject (not enough elixir, a tile where that card cannot be placed)
   are removed using the simulator's own deploy rules, so every sampled action is legal.
3. Decide. A 3-layer Transformer (d=128, 4 heads, 847,619 parameters) outputs one of 2,305
   actions: wait, or one of 4 cards × 576 tiles.
4. Learn. Stage one is imitation of the simulator's scripted bot on 20,000 teacher games. Stage
   two is PPO with action masking and a KL penalty that keeps the policy near the imitation model.
   Stage three adds self-play against frozen earlier checkpoints.

Why this design: imitation gives a policy that plays sensibly within an hour of training, which a
24-hour hackathon needs; PPO from random weights alone did not get there in the time available.
The KL anchor stops PPO from forgetting the imitation behaviour while the value head is still
poor. A token-per-unit observation lets the same network read a simulator state and a state
reconstructed from phone pixels, so nothing is retrained for live play.

## How it works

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

Training. `sim/env.py` runs Node workers that drive the third-party simulator through
`sim/server.ts` over JSON lines. `agent/train_bc.py` seeds PyTorch with `torch.manual_seed(0)`,
builds the network, generates the teacher dataset and trains by imitation. `agent/train_ppo.py`
continues from that checkpoint. Each epoch writes a checkpoint, a 200-game evaluation and a
placement heatmap to `runs/metrics.jsonl`.

Network. Tokens `[CLS, STATE, HAND×4, NEXT, UNIT×64]` go through the Transformer. A gate head picks
wait or a card (a wait logit plus a pointer from CLS to the hand tokens). A tile head scores the
18×32 grid for the chosen card and runs only for rows that play a card. A value head reads a
detached CLS. Reward is +1 for a win, −1 for a loss, plus 0.5 × the change in tower-damage
difference.

Live play. `live/play.py` captures a frame, reads it, builds the same 399-float observation
(`live/obs_builder.py`), runs the policy, re-checks a fresh frame, then sends two taps (card, then
tile) over ADB. Screen reading is hand-written image processing, not a trained model: elixir from
the purple fraction of the calibrated bar, hand cards by template matching, enemy troop positions
from the red level badge above each troop, tower health from health-bar width.

| Calibration | Enemy badge detection | Agent overlay and placement map |
|---|---|---|
| <img src="training_evidence/images/calibration/calibration.jpg" width="150" alt="Phone battle frame with the 18 by 32 tile grid drawn in yellow over the arena, red dots on the six tower centres and magenta boxes on the four hand slots"> | <img src="training_evidence/images/perception_source_frames/badges_dbg.jpg" width="330" alt="Three phone frames side by side with yellow boxes drawn on detected enemy level badges; the middle frame shows two badges the detector missed and the right frame has no troops and no boxes"> | <img src="training_evidence/images/perception_source_frames/overlay_test.jpg" width="210" alt="Phone frame with the agent's overlay: status text, yellow circles on six detected enemy troops, a name and match score over each hand card, and a small arena map with red dots for the enemies"> |
| The tile grid from `config/calibration.json` drawn on a real frame. It maps a chosen tile to a screen tap. | Detector output on three frames. It finds positions only, and the middle frame shows two misses. | What the agent read from one frame, and the same enemies on the placement map. |

Dashboard. `dashboard/app.py` (Streamlit) shows the 1,000-game results, win rate by epoch from
epoch 0, the placement heatmap for any epoch, and, on the laptop driving the phone, the live phone
view with the model's probabilities and intended tile.

## Assumptions

- The open-source simulator approximates the real game. Its scripted bot is the imitation teacher
  and the main opponent in every simulator win rate.
- "Beats a random or naive bot" is measured in the simulator against an opponent that plays
  uniformly random legal moves, over 1,000 games on seeds never used in training.
- Live play uses Training Camp or Friendly Battles only, on a secondary account.
- The phone runs at the resolution in `config/calibration.json` (1080 × 2460) with the deck the
  agent trained on: Knight, Archers, Giant, Fireball, Musketeer, Mini P.E.K.K.A, Baby Dragon, Arrows.
- The hosted dashboard shows recorded results. Live play needs a phone on USB, so it runs on a laptop.
- "From blank weights" covers the policy network. The simulator and its bot are third-party
  ([`THIRD_PARTY.md`](THIRD_PARTY.md)).

What does not work well is listed under [Limitations](#limitations).

## Problem statement requirements and evidence

| Requirement | How it is met | Where |
|---|---|---|
| Under 10M parameters | 847,619 parameters, 8.5% of the budget; checked by a test and a CI step | [`agent/model.py`](agent/model.py), `tests/test_model.py` |
| Blank random weights, no pre-trained gameplay models | Built after `torch.manual_seed(0)`; only this repo's own checkpoints are ever loaded, through one loader | [`agent/train_bc.py`](agent/train_bc.py), [`agent/common.py`](agent/common.py) |
| Trained by imitation, RL or self-play | Imitation (20,000 teacher games), PPO with masking and a KL anchor, then self-play | [`agent/train_bc.py`](agent/train_bc.py), [`agent/train_ppo.py`](agent/train_ppo.py) |
| No external AI APIs for decisions | The policy runs locally on CPU; the decision path makes no network call | [`live/play.py`](live/play.py) |
| Reads the board, manages elixir, picks counters and tiles | Token observation; one action is wait or card × tile, masked by elixir and deploy rules | [`sim/env.py`](sim/env.py), [`live/obs_builder.py`](live/obs_builder.py) |
| Plays live in real time | Phone screen → 399-float observation → policy → two ADB taps | [`live/`](live/) |
| Beats a random or naive bot | 99.6% vs random legal moves over 1,000 held-out games; the untrained network wins 36.8% | [`runs/eval_baselines.json`](runs/eval_baselines.json) |
| Dashboard with placement heatmap and win rate from epoch 1 to final | Win rate by epoch from epoch 0, per-epoch heatmap, held-out results, live view | [`dashboard/app.py`](dashboard/app.py) |
| Training Camp / Friendly Battles only | The launcher presses Battle only while multiplayer is locked (tutorial); afterwards it opens Training Camp from the menu and never presses Battle | [`live/launcher.py`](live/launcher.py) |

## Results and measured data

### Held-out simulator results

1,000 games per cell on validation seeds starting at 10,000,000, which training never uses
(imitation uses seeds from 50,000,000, PPO from 20,000,000). Intervals are Wilson 95%. The policy
samples its moves, so a re-run lands a few points either side.

| Opponent | Untrained network (epoch 0) | After imitation | Final (imitation → PPO → self-play) |
|---|---|---|---|
| Random legal moves | 36.8% (368/1000, CI 33.9–39.8) | not measured | 99.6% (996/1000, CI 99.0–99.8) |
| Scripted bot, same deck | 0.4% (4/1000, CI 0.2–1.0) | 46.7% | 52.0% (520/1000, CI 48.9–55.1) |
| Scripted bot, random deck | not measured | 61.7% | 66.9% |
| Idle opponent (sanity check) | 100% (1000/1000) | not measured | 100% (1000/1000) |

Fresh test seeds (from 5,000,000, never used in training or per-epoch evaluation, run once after
training): 99.5% vs random (995/1000, CI 98.8–99.8), 52.3% vs the scripted bot (523/1000,
CI 49.2–55.4), 100% vs idle.

The "after imitation" and "random deck" cells come from a separate 1,000-game run
([`runs/final_eval.json`](runs/final_eval.json)); in that run the final model scored 51.7% against
the same-deck bot, consistent with the 52.0% above. The scripted bot is also the teacher. Mirrored
onto our side it wins 44.5% of 200 games (`sim/bench_teacher.py`), so the final policy is slightly
stronger than what it imitated.

### Win rate by epoch

200 games per epoch against the scripted bot, from `runs/metrics.jsonl`. With 200 games a point
moves by several percentage points between runs; the 1,000-game table above is the result to trust.

| Phase | Epochs | Win rate per epoch (%) |
|---|---|---|
| Random init | 0 | 0.0 |
| Imitation | 1–5 | 46.0, 42.5, 44.0, 50.0, 38.0 |
| PPO vs bot | 1–8 | 44.5, 46.5, 37.0, 43.5, 48.0, 50.0, 49.5, 53.0 |
| PPO with self-play | 9–14 | 47.5, 56.5, 56.0, 61.5, 53.0, 61.0 |

Imitation epoch 4 is the shipped imitation checkpoint. Imitation loss fell from 2.80 to 0.60 and
exact-tile accuracy on held-out teacher data rose from 56.4% to 77.7%.

### Training charts

Drawn by `training_evidence/build_evidence.py` from the logs and checkpoints.

| | |
|---|---|
| <img src="training_evidence/charts/02_win_rate_by_epoch.png" width="420" alt="Line chart of win rate against the scripted bot at every epoch: 0 percent at random initialisation, 38 to 50 percent over five imitation epochs, 37 to 61.5 percent over fourteen PPO epochs, with 95 percent error bars and dashed lines at the 1,000-game results"> | <img src="training_evidence/charts/01_imitation_training.png" width="420" alt="Two panels for imitation epochs 1 to 5: training loss falling from 2.80 to 0.60, and validation accuracy rising to 97.6 percent for wait-or-card, 91.7 percent for tile within one, and 77.7 percent for exact tile"> |
| Win rate by epoch. The network goes from 0 wins in 200 to about level with the bot. | Imitation. Loss falls and held-out accuracy rises every epoch, so the network is learning the teacher's moves. |
| <img src="training_evidence/charts/03_ppo_kl_entropy.png" width="420" alt="Two panels for PPO epochs 1 to 14: KL distance from the imitation model rising from 0 to about 0.038 and ending at 0.030, and policy entropy staying between 0.07 and 0.09"> | <img src="training_evidence/charts/04_weights_changed.png" width="420" alt="Bar charts of relative weight change per part of the network: 10 to 34 percent from random init to the imitation model with 0 percent for the value head, and 0.1 to 0.9 percent from imitation to final with 8.5 percent for the value head"> |
| PPO diagnostics. The policy moved a small, bounded distance from the imitation model; entropy did not collapse. | Weight change per module. Imitation moved every part except the value head; PPO mostly trained the value head. |
| <img src="training_evidence/charts/05_init_fingerprint.png" width="420" alt="Six bars of L2 distance from the imitation model to a fresh random model built with seeds 0 to 5: seed 0 is 17.2 and the other five are between 156.4 and 159.1"> | |
| Initialisation fingerprint. The trained weights are 17.2 from a fresh seed-0 network and 156–159 from other seeds, which is what training from our own `torch.manual_seed(0)` start produces. | |

### On a real phone

Six matches against the game's trainer AI (tutorial and Training Camp): 3 wins, 3 losses
(W 3–0, L 1–2, L 0–3, W 3–1, W 2–0, L 0–1). Six matches is a small sample. Each match is described in
[`docs/TECHNICAL.md`](docs/TECHNICAL.md#on-the-phone-so-far).

### Latency and size

| Measure | Value | Source |
|---|---|---|
| Parameters | 847,619 (limit 10,000,000) | `python -m agent.model` |
| Checkpoint size | 3,410,730 bytes | `checkpoints/ppo/final.pt` |
| Inference, Apple Silicon (arm64), 1 CPU thread, 1,000 decisions | mean 1.18 ms, p50 1.18 ms, p95 1.22 ms | [`runs/latency.json`](runs/latency.json) |
| Inference, x86-64 Windows laptop (AMD Ryzen 9 8940HX), 1 CPU thread, 1,000 decisions | mean 4.84 ms, p50 4.69 ms, p95 5.60 ms | [`runs/latency_x86_64.json`](runs/latency_x86_64.json) |
| Simulator throughput | about 120 games/s with 8 workers; a PPO epoch takes about 80 s | `docs/TECHNICAL.md` |

Latency is model inference only (`Policy.act`, batch of 1, a card-playing decision). Screen capture
and screen reading on the phone take longer; the live loop logs per-stage times to `runs/live.jsonl`.

### Data files

| File | Contents |
|---|---|
| `runs/eval_baselines.json`, `.log` | Final checkpoint vs random, idle and scripted bot; 1,000 games each on validation seeds; wins, draws, crowns, Wilson interval |
| `runs/eval_baselines_init.json`, `.log` | The same evaluation for the untrained seed-0 network |
| `runs/test_eval.json` | The same evaluation for the final checkpoint on the untouched test seeds |
| `runs/final_eval.json` | 1,000-game win rates vs the bot (same deck, random deck) for the imitation model, PPO epoch 12 and the final model |
| `runs/metrics.jsonl` | 20 rows, one per epoch: losses, validation accuracy, PPO diagnostics (policy and value loss, entropy, KL to imitation, clip fraction), 200-game win rate, 32×18 placement heatmap |
| `runs/self_eval.json` | The imitation model playing a mirrored copy of itself, with sweeps over decoding temperatures |
| `runs/latency.json`, `runs/latency_x86_64.json` | Inference latency on the two machines |
| `training_evidence/` | Training logs, the five charts, SHA-256 manifest of every checkpoint, `verify_training.py` and its saved output |

Imitation dataset: 20,000 teacher games (10,000 with the default deck, 10,000 with random decks),
1,376,485 samples of which 601,200 are card plays. It is game-state numbers, not images. The file
`data/bc_20000.npz` is 1.5 GB, so it is not in the repository; `python -m agent.train_bc`
regenerates it in about 2.5 minutes. Its hash and array shapes are in
[`training_evidence/EVIDENCE.md`](training_evidence/EVIDENCE.md).

## Dashboard and phone screenshots

| Dashboard during a live match | Earlier layout, "Read from screen" table |
|---|---|
| <img src="training_evidence/images/dashboard_and_results/dashboard_live_view_enemy_detection_v3.jpg" width="420" alt="Dashboard during a live match: phone view on the left with yellow circles on enemy troops, tiles for the model decision, elixir and six enemy troops seen, a bar per action, and the placement map with red dots for enemies"> | <img src="training_evidence/images/dashboard_and_results/dashboard_live_view_read_from_screen.jpg" width="420" alt="Dashboard scrolled to the Read from screen table listing hand cards, next card, tower health and battle clock, with the top of the Training section below it"> |
| Phone view with detections, the model's decision and the tile map it would place on. One hand slot reads "unknown" in this capture: the template matcher missed it. | What the agent read from the screen, before enemy detection was added. |

| Tutorial, won 3–0 | Training Camp, lost 1–2 | Training Camp, won 3–1 | Agent overlay mid-match |
|---|---|---|---|
| <img src="training_evidence/images/dashboard_and_results/phone_result_tutorial_win_3-0.jpg" width="150" alt="Phone result screen: the trainer has 0 crowns and our side has 3 crowns under a Winner banner"> | <img src="training_evidence/images/dashboard_and_results/phone_result_training_camp_loss_1-2.jpg" width="150" alt="Phone result screen: the trainer has 2 crowns under a Winner banner and our side has 1 crown, with the overtime clock visible"> | <img src="training_evidence/images/dashboard_and_results/phone_result_latest.jpg" width="150" alt="Phone result screen: the trainer has 1 crown and our side has 3 crowns under a Winner banner, with the overtime clock visible"> | <img src="training_evidence/images/dashboard_and_results/phone_live_agent_view_midbattle.jpg" width="150" alt="Phone frame with the agent's green status text, a card name and match score over each of the four hand cards, and the line wait p_wait 1.00, 7 ms, LIVE at the bottom"> |

Every tracked image is described in [`training_evidence/images/INDEX.md`](training_evidence/images/INDEX.md).
None of them were used to train the network.

## Setup, run and test

Requirements: Python 3.12+ (3.14 used), Node 20+ and git. Live play also needs `adb`, `scrcpy` and
an Android phone with USB debugging.

```bash
git clone https://github.com/ReeganKumaran/clash-royale-agent-from-scratch.git && cd clash-royale-agent-from-scratch
bash scripts/setup.sh                       # venv, pinned dependencies, simulator at its pinned commit

.venv/bin/python -m agent.model             # prints 847,619 parameters, 8.5% of the 10M limit
.venv/bin/python -m pytest                  # test suite (simulator tests run because setup fetched it)
.venv/bin/streamlit run dashboard/app.py    # dashboard on http://127.0.0.1:8501
```

Reproduce the evidence:

```bash
.venv/bin/python training_evidence/verify_training.py     # hashes, random-init fingerprint, quick checks (~40 s)
.venv/bin/python -m agent.eval_baselines --games 1000     # final model vs random / idle / scripted bot (~5 min)
.venv/bin/python -m agent.eval_baselines --ckpt init --games 1000 --out eval_baselines_init.json
.venv/bin/python -m agent.bench_latency                   # inference latency, writes runs/latency.json
```

Lint, type and coverage commands are under [Code quality](#code-quality) and [Testing](#testing).

Retrain from scratch: `python -m agent.train_bc`, then `python -m agent.train_ppo`. Live play steps
are in [`docs/TECHNICAL.md`](docs/TECHNICAL.md#live-play).

## Interface reference

### Observation and action contract

| Item | Definition |
|---|---|
| Observation | 399 float32 = 64 entity tokens × 6 features `[type, side, x/18, y/32, hp fraction, valid]` + 15 globals (elixir, time, overtime, elixir multiplier, 6 tower HP fractions, 4 hand cards, next card). Towers come first. |
| Action | Integer in `[0, 2305)`. `0` = wait; otherwise `1 + slot·576 + row·18 + col` with 4 hand slots and an 18 × 32 tile grid. |
| Legal mask | 2,305 booleans from the simulator's own deploy check plus affordability. |
| Step | 0.5 s of game time (15 ticks at 1/30 s). |

The constants are declared in `sim/env.py`, `agent/model.py` and `live/obs_builder.py`. The phone
side deliberately does not import the simulator, so agreement is enforced by tests:
`tests/test_obs_builder.py` compares the phone-side mask with the simulator's over 11,200 states.

### Environment variable and configuration files

| Name | Keys / values | Used by |
|---|---|---|
| `CR_DASHBOARD_CONTROLS` (the only environment variable) | `1`, `true`, `yes` or `on` shows the phone controls (Start match, Stop agent). Unset means read-only, which is how the dashboard is hosted. | `dashboard/data.py` |
| `config/calibration.json` | `arena_corners`, `hand_slots`, `elixir_bar`, `image_size`, `device_size`, `note` | `live/calibrate.py` |
| `config/launcher.json` | `package`, `activity`, `frame_size`, `templates` (name → box), `taps` (name → point), `tutorial_dialog_roi`, `ckpt`, `deck`, `reserve` | `live/launcher.py`, `live/play.py` |
| `config/cards.json` | `card_ids` (34 ids; their order is the observation's card index), `card_meta` (`cost`, `kind`, `name`) | `live/obs_builder.py`, `dashboard/data.py` |
| `.streamlit/config.toml` | Binds to `127.0.0.1:8501`, headless, usage statistics off | Streamlit |
| `pyproject.toml` | Lint, test and coverage settings | tooling |

No secrets or API keys are used anywhere.

### Command-line entry points

<details>
<summary>All commands and flags (defaults in brackets)</summary>

| Command | Purpose | Flags |
|---|---|---|
| `python -m agent.model` | Print the parameter count; non-zero exit if over budget | none |
| `python -m agent.train_bc` | Generate teacher data, train by imitation | `--games` [20000], `--keep-wait` [0.1], `--epochs` [8], `--batch` [1024], `--lr` [3e-4], `--envs` [200], `--workers` [8], `--eval-games` [200], `--regen`, `--run` [bc] |
| `python -m agent.train_ppo` | PPO vs the bot, then self-play | `--bc` [checkpoints/bc/final.pt], `--run` [ppo], `--bot-epochs` [15], `--selfplay-epochs` [15], `--iters-per-epoch` [8], `--envs` [128], `--workers` [8], `--horizon` [128], `--lr` [2e-5], `--gamma` [0.995], `--lam` [0.95], `--clip` [0.1], `--ppo-epochs` [3], `--minibatch` [1024], `--vf-coef` [0.5], `--ent-coef` [0.002], `--kl-coef` [0.05], `--wait-temp` [0.3], `--card-temp` [1.0], `--tile-temp` [1.0], `--enemy-deck` [default], `--eval-games` [200], `--value-warmup-iters` [4], `--device` [best available] |
| `python -m agent.eval_baselines` | Evaluate a checkpoint on held-out seeds | `--ckpt` [checkpoints/ppo/final.pt, or `init`], `--out` [eval_baselines.json], `--games` [500], `--workers` [4], `--opponents` [random,idle,bot], `--split` [validation, or test] |
| `python -m agent.bench_latency` | Time model inference | `--ckpt` [checkpoints/ppo/final.pt], `--n` [1000], `--out` [latency.json] |
| `python -m sim.bench_random` | Random legal moves vs the bot | `--games` [200], `--envs` [50], `--workers` [8], `--enemy-deck` [default] |
| `python -m sim.bench_teacher` | The mirrored bot vs the bot | none |
| `python -m live.device` | adb check and capture latency | `--serial`, `--capture` [auto, scrcpy, screencap], `--n` [10] |
| `python -m live.calibrate` | Click-through phone calibration | `--image`, `--serial` |
| `python -m live.capture_templates` | Label hand-card crops | `--deck`, `--serial` |
| `python -m live.preview` | Perception overlay | `--deck`, `--serial`, `--capture` [auto], `--image` |
| `python -m live.latency_probe` | Tap-to-screen latency on the phone | `--serial`, `--capture` [auto], `--n` [6] |
| `python -m live.play` | Live play | `--ckpt` (required), `--dry-run`, `--no-window`, `--dismiss-tutorial`, `--publish-hz` [4.0], `--deck`, `--serial`, `--capture` [auto], `--min-interval` [0.5], `--tap-gap` [0.08], `--reserve` [0.0] |
| `python -m live.launcher` | Open the game and start a Training Camp match | `--serial`, `--dry-run`, `--timeout` [150], `--restart-agent` |
| `streamlit run dashboard/app.py` | Dashboard | none |

Numeric flags are parsed by typed validators in `agent/common.py` (`positive_int`, `fraction`,
`run_name`, `json_out_name` and others), so a bad value is rejected by argparse before any work starts.
The shipped run stopped imitation after 5 epochs and used 8 bot epochs and 6 self-play epochs.

</details>

## Code quality

### Quality gates

Every gate has a threshold and runs in CI on every push.

| Tool | What it enforces | Threshold | Where it runs |
|---|---|---|---|
| `ruff check` | 11 rule families (below) | 0 findings | CI `lint` job |
| `ruff format --check` | One code format, 120 columns, double quotes | 0 files to reformat | CI `lint` job |
| McCabe (ruff `C90`) | Cyclomatic complexity per function | ≤ 10 | with `ruff check` |
| `pytest` | Test suite | all pass | CI `test` job |
| `pytest --cov` | Line coverage of the four packages | fail under 90% | CI `test` job |
| `python -m agent.model` | Parameter budget | under 10,000,000 | CI `test` job, `tests/test_model.py` |
| `pip-audit`, `npm audit` | Known vulnerabilities in pinned dependencies | none (npm: none at high or above) | CI `audit` job |
| CodeQL | Static security analysis of Python, TypeScript and the workflows | no alerts | `codeql.yml` |
| `scripts/check_repo_size.py` | Tracked files within the submission limit | ≤ 10,000,000 bytes | run by hand before a push |

Ruff rule families selected in `pyproject.toml`: pycodestyle (`E`, `W`), pyflakes (`F`), isort
(`I`), bugbear (`B`), pyupgrade (`UP`), simplify (`SIM`), comprehensions (`C4`), bandit (`S`),
ruff-specific (`RUF`) and McCabe (`C90`).

Exemptions are few and each has a reason next to it in `pyproject.toml`: typographic characters in
labels, `assert` for internal invariants, `random` for game seeds, and the bandit rules inside
`tests/`. One file, the one-off chart generator `training_evidence/build_evidence.py`, is exempt
from the complexity limit. The code is not yet checked by a static type checker; signatures on the
main interfaces are annotated, and [`.editorconfig`](.editorconfig) fixes whitespace and line
endings for every editor.

### Design principles and where they show in the code

| Principle | Where |
|---|---|
| Single responsibility | `live/` is one module per job: `device.py` (adb and capture), `perception.py` (pixels → readings), `obs_builder.py` (readings → observation and mask), `play.py` (the loop), `stream.py` (local video server), `render.py` (drawing), `locks.py` (pid files), `launcher.py` (menus). The dashboard is split into `app.py` (Streamlit layout) and `data.py` (file reading, validation and shaping, with no Streamlit import, so it is unit-tested directly). |
| Open/closed | `Launcher.step` walks a tuple of screen handlers (`_battle`, `_result_screen`, `_training_confirm`, `_side_menu`, `_menu_retry`, `_home_screen`, `_other_tab`). Supporting a new screen means adding one method and one tuple entry. `open_capture` chooses a capture backend without the play loop knowing which. |
| Liskov substitution | The code has little inheritance, so this applies in one real place: `ScrcpyCapture`, `ScreencapCapture` and the test `FakeCapture` are interchangeable behind `Capture`, and `open_capture` falls back from one to the other at run time. `CheckpointError` subclasses `ValueError` so callers that catch `ValueError` keep working. |
| Interface segregation | `Capture` (`live/device.py`) is a `typing.Protocol` with `grab()`, `close()` and `name`. Tapping is a separate `Tapper`. The play loop depends on those two narrow interfaces and nothing else of adb. |
| Dependency inversion | `LiveSession` works against `Capture`, so `tests/test_live_session.py` runs a full capture → perceive → policy → log → publish iteration with fake devices. `Launcher` receives its matcher and capture through the constructor. `dashboard/data.py` functions take the environment mapping, file paths and the clock as parameters. |
| DRY | One checkpoint loader (`agent/common.py::load_checkpoint`, the only `torch.load` in the code base) used by training, evaluation, benchmark and live play. One set of argparse validators shared by every CLI. One Wilson-interval function used by evaluation and the evidence charts. One observation contract for simulator and phone (see the caveat under [Interface reference](#observation-and-action-contract): the constants are repeated in three modules and pinned together by tests). |
| KISS / YAGNI | Screen reading is template matching and colour rules; an unused YOLO detector script was removed before submission. The simulator bridge is JSON lines over stdin/stdout, not a network service. Configuration is argparse plus three JSON files. |
| Fail fast at trust boundaries | Checkpoint configuration is validated before any tensor is allocated; CLI values, run names, adb serials, tap coordinates and `config/launcher.json` are validated on entry; a missing simulator raises `SimulatorNotInstalledError` with the command to fix it. |
| Pure functions for the maths | `compute_gae`, `clipped_policy_loss`, `kl_to_reference` (`agent/train_ppo.py`), `wilson` (`agent/common.py`), `encode_action` / `decode_action` (`sim/env.py`), `elixir_mult` (`live/obs_builder.py`) take values and return values, and `tests/test_training_math.py` checks them against hand computations. |
| Named constants | Thresholds and sizes are module-level names with a comment giving the unit or reason (`STALE_FRAME_S`, `MAX_CHECKPOINT_BYTES`, `MAX_VIEWERS`, `EMERGENCY_ELIXIR`). |
| PEP 8 | Enforced by ruff (`E`, `W`) and `ruff format`, not by convention. |
| Conventional Commits | `feat:`, `fix(sim):`, `test:`, `docs:`, `ci:`, `refactor(live):`; see `git log`. |
| Reproducible builds | Exact version pins in `requirements*.txt` and `package-lock.json`; the simulator is fetched at a full 40-character commit; every GitHub Action is pinned to a commit SHA. |
| Twelve-factor, where it applies | Dependencies are declared and pinned; the one deployment setting is an environment variable; the hosted dashboard runs the same `dashboard/app.py` as a laptop, with `dashboard/requirements.txt` pinned to the same versions. |

Package dependencies point one way: `sim/env.py` imports nothing from the project, `agent/` imports
`sim/`, `live/` imports `agent.common` for the loader and validators, and `dashboard/` imports none
of the other three. The diagram and the two exceptions are in
[`docs/TECHNICAL.md`](docs/TECHNICAL.md#module-responsibilities-and-dependencies).

## Testing

291 tests, 94% line coverage (93% counting branches), run on every push with the real simulator.

| Layer | What it covers |
|---|---|
| Unit | Model shapes, masking and seeding; GAE, PPO-clip, KL and Wilson maths; observation building; dashboard data shaping |
| Parametrised boundary | Rejected and accepted values at each validator: run names, output file names, adb serials, stream URLs, action indices |
| Integration with the real simulator | Determinism (same seeds give identical games), mask agreement between phone-side code and simulator over 11,200 states, worker shutdown |
| End to end | Random init → imitation → PPO with self-play → evaluation CLI on a small budget, asserting the trained policy beats random play |
| Security and hardening | A tampered checkpoint cannot run code; path escapes, shell metacharacters, HTML injection and video-stream misuse are refused |
| Dashboard and accessibility | Every section renders without error; each chart has a text or table alternative; controls are hidden unless enabled |

<details>
<summary>Test files and what each verifies</summary>

| File | Verifies |
|---|---|
| `tests/test_model.py` | Parameter budget, seeded random init, masking, split decoding used in training |
| `tests/test_training_math.py` | GAE against a hand computation, PPO-clip loss, KL anchor, Wilson intervals |
| `tests/test_sim.py` | Simulator wrapper: shapes, legal masks, determinism, action encoding |
| `tests/test_obs_builder.py` | Phone-side mask equals the simulator's mask |
| `tests/test_live_inputs.py` | Malformed screen readings are clamped or dropped before they reach the policy |
| `tests/test_perception.py` | Calibration geometry and elixir reading on synthetic frames |
| `tests/test_live_play.py` | Overlay drawing, placement map, dashboard hand-off |
| `tests/test_live_session.py` | One full iteration of `LiveSession` with fake devices; the re-check before each tap; locks |
| `tests/test_devices.py` | adb parsing and errors, tap shell, capture fallback, each launcher screen handler |
| `tests/test_hardening.py` | Argument and config validation, untrusted files, launcher safety rules, the local video server |
| `tests/test_security.py` | Safe checkpoint loading, input validation, no HTML injection |
| `tests/test_dashboard.py` | Data shaping, rendering, accessibility basics |
| `tests/test_security_audit.py` | Repository-wide rules: no unsafe calls in the source (checked on the syntax tree), pinned requirements, SHA-pinned workflow actions, no secrets in tracked files, simulator bridge limits |
| `tests/test_accessibility.py` | Dashboard accessibility checks (see [`docs/ACCESSIBILITY.md`](docs/ACCESSIBILITY.md)) |
| `tests/test_pipeline.py` | End-to-end training and evaluation against the real simulator |
| `tests/test_bench.py` | The latency benchmark writes the fields quoted above |

</details>

```bash
.venv/bin/python -m pytest                                   # the suite
.venv/bin/python -m pytest --cov --cov-branch                # with line and branch coverage
.venv/bin/python -m pytest -m "not sim"                      # skip tests that need the simulator
```

Tests that drive the simulator are marked `sim` and are skipped with a reason when `vendor/sim` is
absent; CI fetches the simulator, so they always run there. Not covered: the scrcpy H.264 decoder
and the four interactive phone tools (`calibrate`, `capture_templates`, `preview`,
`latency_probe`), which need a real phone and are excluded in `pyproject.toml`.

## Security

Policy and measures: [`SECURITY.md`](SECURITY.md). Threat model:
[`docs/THREAT_MODEL.md`](docs/THREAT_MODEL.md). In summary:

- The system is offline: no accounts, no personal data, no secrets, no external API calls.
- Checkpoints are untrusted. One loader accepts `.pt` files inside the repository only, at most
  64 MB, with `torch.load(weights_only=True)`, and validates the architecture config and the
  parameter budget before allocating anything.
- Every other input is validated where it enters: screen readings (`sanitize_state`), files read by
  the dashboard (`sanitize_live_state`, size-limited reads), CLI arguments, adb serials and tap
  coordinates, and commands to the simulator bridge.
- adb is called with an argument list and an absolute path, never through a local shell.
- The public dashboard is read-only. Phone controls need `CR_DASHBOARD_CONTROLS=1` and are
  re-checked server-side.
- The local video stream binds to loopback, checks the `Host` header, refuses cross-site embeds
  and caps viewers at 4.
- Supply chain: exact version pins, `pip-audit` and `npm audit` in CI, SHA-pinned GitHub Actions,
  the simulator fetched over https at a fixed commit and installed with `npm ci --ignore-scripts`.
- Ruff's bandit rules are on with no blanket exemption in project code; each remaining subprocess
  call has a one-line justification.

## Efficiency

- 847,619 parameters, 8.5% of the budget; the checkpoint is 3.4 MB.
- Inference is 1.18 ms mean on one arm64 CPU thread and 4.84 ms on x86-64
  ([table](#latency-and-size)), against a decision interval of 500 ms. No GPU is needed to play.
- The tile head, the most expensive part of the network, runs only on rows that play a card.
- Training data is generated at about 120 games/s by 8 simulator workers; legal-move grids are
  cached per tower state in the simulator bridge.
- The teacher dataset stores observations as float16 and legal masks as packed bits.
- The dashboard caches file reads by modification time and reads only the tail of log files.
- The hosted dashboard installs four packages (`dashboard/requirements.txt`) and no PyTorch.

## Accessibility

Details and the WCAG 2.2 mapping: [`docs/ACCESSIBILITY.md`](docs/ACCESSIBILITY.md).

- The dashboard has one page heading and ordered sections.
- Every chart has a text or table alternative, including a top-5 table for the live placement map.
- A "Pause live updates" switch stops auto-refresh and moving video (WCAG 2.2.2).
- Training phases are told apart by marker shape and towers by solid or dashed outline, not by
  colour alone. Heatmap axes are labelled and table headers are plain words.
- Images in the dashboard and in this README carry descriptive alt text.
- The three training-phase colours have at least 3:1 contrast on both the light and dark Streamlit
  backgrounds (3.78 to 5.00), asserted in `tests/test_accessibility.py`. Every widget has a visible
  label, and missing data shows a plain message with the command to run.
- Known gaps are listed in `docs/ACCESSIBILITY.md`: the charts have no screen-reader description
  beyond their adjacent table, and legends show colour only.
- Repository: one-command setup, error messages that name the fix, a table of contents and
  collapsible reference tables in this README.

## How AI assistance was used

The team used Claude (Anthropic's Claude Code) as a pair-programming and review tool during
development. It was used for three things: a security audit of the simulator bridge, the workflows and the dashboard settings;
widening the test suite; and reviewing the documentation. The team designed the approach, wrote and ran the training, played the phone
matches, and reviewed every change before it was committed.

This is development tooling only. The agent that plays the game uses no external AI API: a
decision is one forward pass of the 847,619-parameter network in `checkpoints/ppo/final.pt` on the
local CPU, and nothing in `agent/`, `sim/` or `live/` makes a network request. The check is
`git grep -nE "requests|openai|anthropic|urlopen" -- agent sim live`, which prints nothing.

## Deployment

The dashboard is hosted on Streamlit Community Cloud at https://cr-agent-from-scratch.streamlit.app,
deployed from `main` with `dashboard/app.py` as the entry point. Community Cloud installs
`dashboard/requirements.txt` (Streamlit, Altair, pandas, NumPy). Phone controls stay off there
because `CR_DASHBOARD_CONTROLS` is not set.

## Repository layout

```
agent/              policy network, imitation and PPO training, evaluation, latency benchmark
sim/                Python wrapper (env.py) and Node bridge (server.ts) for the third-party simulator
live/               device, calibrate, perception, obs_builder, play, stream, render, locks, launcher
dashboard/          Streamlit UI (app.py) and its data layer (data.py)
checkpoints/        the two shipped checkpoints: bc/final.pt and ppo/final.pt
runs/               evaluation results, per-epoch training metrics, latency
training_evidence/  logs, charts, screenshots, file hashes and a verification script
tests/              pytest suite
scripts/            setup.sh (everything), setup_sim.sh (simulator only), repository checks
config/             card metadata, phone calibration, launcher settings
templates/          hand-card and menu crops used by template matching
docs/               TECHNICAL, THREAT_MODEL, ACCESSIBILITY
```

Tech stack: Python 3.14, PyTorch 2.15 (CPU or Apple MPS), NumPy, Streamlit and Altair, OpenCV,
scrcpy and ADB, Node 24 with `tsx`, pytest, ruff, GitHub Actions.

## Limitations

- The simulator is an open-source clone ([Tamoura/clash-royale-clone](https://github.com/Tamoura/clash-royale-clone)
  at commit `23b483e5`), unmodified and fetched at setup. It approximates the real game.
- PPO adds little on top of imitation: 46.7% → about 52% against the scripted bot, with roughly ±3
  points of sampling error on each number. Most of the skill comes from imitation. The final epoch
  is shipped, not the best one (PPO epoch 12 scored 56.0%).
- The live sample is 6 phone matches, 3 won. The simulator results are the statistically
  meaningful ones.
- Screen reading is hand-written. Enemy troops are seen as positions without types, and our own
  troops are not seen.
- The elixir-reserve guard (`--reserve`) is a hand-written rule, not learned. It is off by default
  because the one match played with it on was lost 0–1.
- The live loop, launcher and adb layer are tested with fake devices and perception on synthetic
  frames, not on annotated real screenshots.
- The script that produced `runs/final_eval.json` was not saved; `agent.eval_baselines` is the
  reproducible evaluation.

## Third-party components, team and licence

The simulator and its scripted bot are third-party and are not redistributed here. The architecture
borrows ideas (board-as-tokens, card pointer with a wait logit, 18×32 tile head, detached value
head) from the MIT-licensed [hastylmao/Hasty-CR](https://github.com/hastylmao/Hasty-CR); no code or
weights from it are used. The full list is in [`THIRD_PARTY.md`](THIRD_PARTY.md).

Built for PromptWars × IEEE RAS VIT Chennai by S K Gokulbarath ([@gokul6350](https://github.com/gokul6350)),
Meda Venkata Sai Charan ([@NINJA981](https://github.com/NINJA981)) and Reegan Kumaran
([@ReeganKumaran](https://github.com/ReeganKumaran)).

Licensed under MIT ([`LICENSE`](LICENSE)); third-party components keep their own terms.
