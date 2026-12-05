# CR Agent: a Clash Royale agent trained from blank weights

PS-AI-02, "Build and train a deep learning model from scratch to play Clash Royale". An
847,619-parameter Transformer policy starts from random weights, learns by imitation and then
reinforcement learning in a headless simulator, beats a random-move bot in 99.6% of 1,000 held-out
games, and plays live Training Camp matches on an Android phone. Model inference takes 1.2 ms per
decision on one CPU thread of an Apple Silicon Mac and 4.8 ms on an x86-64 Windows laptop.

[![CI](https://github.com/ReeganKumaran/clash-royale-agent-from-scratch/actions/workflows/ci.yml/badge.svg)](https://github.com/ReeganKumaran/clash-royale-agent-from-scratch/actions/workflows/ci.yml)
![parameters: 847,619, under 10M](https://img.shields.io/badge/parameters-847%2C619_(%3C10M)-blue)
![tests: 498 passing](https://img.shields.io/badge/tests-498_passing-brightgreen)
![line coverage: 99%](https://img.shields.io/badge/coverage-99%25-brightgreen)
![license: MIT](https://img.shields.io/badge/license-MIT-lightgrey)

| | |
|---|---|
| Hosted dashboard (read-only) | [cr-agent-from-scratch.streamlit.app](https://cr-agent-from-scratch.streamlit.app) |
| Submission checkpoint | [`checkpoints/ppo/final.pt`](checkpoints/ppo/final.pt) (3.4 MB) |
| Rubric to evidence map | [`EVALUATION.md`](EVALUATION.md) |
| Training evidence | [`training_evidence/EVIDENCE.md`](training_evidence/EVIDENCE.md) |
| Technical details | [`docs/TECHNICAL.md`](docs/TECHNICAL.md) |
| Test strategy and full results | [`docs/TESTING.md`](docs/TESTING.md), [`docs/TEST_RESULTS.md`](docs/TEST_RESULTS.md) |
| Contributor and agent guides | [`CONTRIBUTING.md`](CONTRIBUTING.md), [`AGENTS.md`](AGENTS.md) |

## Contents

1. [Chosen vertical / challenge](#chosen-vertical--challenge)
2. [Approach and logic](#approach-and-logic)
3. [How it works](#how-it-works)
4. [Assumptions](#assumptions)
5. [Problem statement requirements and evidence](#problem-statement-requirements-and-evidence)
6. [Results and measured data](#results-and-measured-data)
7. [Dashboard and phone screenshots](#dashboard-and-phone-screenshots)
8. [Setup, run and test](#setup-run-and-test)
9. [Technical design](#technical-design)
10. [Interface reference](#interface-reference)
11. [Code quality](#code-quality)
12. [Testing](#testing)
13. [Security](#security)
14. [Efficiency](#efficiency)
15. [Accessibility](#accessibility)
16. [How AI assistance was used](#how-ai-assistance-was-used)
17. [Deployment](#deployment)
18. [Repository layout](#repository-layout)
19. [Limitations](#limitations)
20. [Third-party components, team and licence](#third-party-components-team-and-licence)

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

Why this design: about an hour of imitation took the network from 0 wins in 200 to roughly level
with the scripted bot, which fits a 24-hour hackathon. The KL anchor keeps PPO close to the
imitation behaviour while the value head, which imitation does not train, is still poor. A token-per-unit observation lets the same network read a simulator state and a state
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
| Inference, x86-64 Windows laptop (recorded as "AMD64 Family 25 Model 97 Stepping 2, AuthenticAMD", Python 3.12.10), 1 CPU thread, 1,000 decisions | mean 4.84 ms, p50 4.69 ms, p95 5.60 ms | [`runs/latency_x86_64.json`](runs/latency_x86_64.json) |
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

## Technical design

Every value in this section was read from the source file named beside it, the training logs in
`training_evidence/logs/` or the shipped checkpoint.

### Network architecture

Source: `agent/model.py`. The checkpoint `checkpoints/ppo/final.pt` stores the config
`{"d": 128, "layers": 3, "heads": 4}`; feed-forward width 512 and dropout 0.0 are the constructor
defaults.

Input is a sequence of 71 tokens of width 128: `[CLS, STATE, HAND×4, NEXT, UNIT×64]`.

| Token | Built from |
|---|---|
| `CLS` | one learned vector |
| `STATE` | `Linear(10→128)` of the 10 scalar globals (elixir, time, overtime, multiplier, 6 tower HP) |
| `HAND` ×4 | card embedding (37 × 128, index 0 is padding) + slot embedding (4 × 128) + `Linear(1→128)` of "this slot is playable now", taken from the legal mask |
| `NEXT` | card embedding of the next card |
| `UNIT` ×64 | type embedding (37 × 128: 34 cards, princess tower, king tower, padding) + side embedding (2 × 128) + `Linear(3→128)` of `(x, y, hp)` |

Each token also gets one of 5 learned token-type vectors. Empty unit slots are excluded with a
key-padding mask. The trunk is 3 pre-norm Transformer encoder layers (4 heads, feed-forward 512,
GELU) followed by a LayerNorm.

The policy is factorised as $`\pi(a) = \pi_g(\text{wait})`$ for the wait action and
$`\pi(a) = \pi_g(k)\,\pi_t(\text{tile} \mid k)`$ for card slot $k$:

- Gate head, 5 logits. The wait logit is `Linear(128→1)` of the CLS output. The logit of slot $k$
  is a pointer: $`\langle W h_{\text{CLS}},\, h_{\text{HAND}_k} \rangle / \sqrt{128}`$. Slots with no
  legal tile are masked to $-10^9$.
- Tile head, 576 logits for one chosen slot. 576 learned tile-position queries, each added to an
  MLP of `[CLS; chosen hand token]`, cross-attend (one 4-head attention layer) to all 71 trunk
  outputs, then LayerNorm and an MLP to one logit per tile. The last linear layer is zero-initialised,
  so an untrained network places uniformly over legal tiles.
- Value head. A 2-layer MLP on the CLS output with gradients detached, so the value loss cannot
  disturb the features the policy uses.

The tile head needs 576 queries per row, which is most of the cost of a forward pass. `Policy.act`
and `Policy.evaluate` therefore run it only for rows that play a card; a waiting row has no tile.
In the imitation data 601,200 of 1,376,485 samples are plays, and that is after waits were
subsampled to one in ten.

| Component | Parameters |
|---|---:|
| Embeddings and input layers (CLS, type, card, side, slot, token-type, three input `Linear`s) | 13,184 |
| Transformer trunk (3 × 198,272) and final LayerNorm | 595,072 |
| Gate head (wait logit 129, card query 16,512) | 16,641 |
| Tile head (queries 73,728, context MLP 49,408, cross-attention 66,048, LayerNorm 256, output MLP 16,641) | 206,081 |
| Value head | 16,641 |
| Total | 847,619 |

Decoding uses three temperatures (`gate_logq`). With gate probabilities $p$,
$`z = (\log p_{\text{play}} - \log p_{\text{wait}})/\tau_w`$, $`q_{\text{wait}} = \sigma(-z)`$,
$`q_k = \sigma(z)\,\mathrm{softmax}_k(g_k/\tau_c)`$, and the tile is drawn from
$`\mathrm{softmax}(\ell/\tau_t)`$. Evaluation and live play use $`\tau_w = 0.1`$, $`\tau_c = \tau_t = 0.3`$
(`EVAL_TEMPS`). PPO scores actions under the same tempered distribution it samples from.

### Observation vector

399 float32. The simulator writes it in `sim/server.ts::encodeObs`; the phone side writes the same
layout in `live/obs_builder.py::build_obs`.

| Offset | Field | Encoding |
|---|---|---|
| `6i + 0`, i = 0..63 | entity type | 0 padding, 1–34 card id (order of `config/cards.json`), 35 princess tower, 36 king tower |
| `6i + 1` | side | 0 mine, 1 enemy |
| `6i + 2` | x | tiles / 18 |
| `6i + 3` | y | tiles / 32, measured from the enemy back line; the enemy's own view is mirrored (`32 − y`) |
| `6i + 4` | hit points | current / maximum, floored at 0 |
| `6i + 5` | valid | 1 for a real entity, 0 for padding |
| 384 | elixir | amount / 10 |
| 385 | time | seconds / 300 |
| 386 | overtime | 0 or 1 |
| 387 | elixir multiplier | 1, 2 or 3, divided by 3 |
| 388–390 | my tower HP | left princess, right princess, king; 0 = destroyed |
| 391–393 | enemy tower HP | same order |
| 394–397 | hand | card id per slot |
| 398 | next card | card id |

Towers are sorted first, so they are never cut off when more than 64 entities exist.

### Actions and the legal mask

`0` is wait. Otherwise `a = 1 + slot·576 + row·18 + col`, and the card is placed at the tile centre
`(col + 0.5, row + 0.5)`. `sim/env.py::encode_action` and `decode_action` are the two directions.

Simulator side (`encodeMask`): wait is always legal. A slot is skipped when its card costs more
than the current elixir. For an affordable slot, each of the 576 tiles is legal when the
simulator's own `checkDeploy` returns `ok` or `no-elixir` for that card and tile. The 576-tile
grid depends only on the side, whether the card is a spell, and which enemy towers stand, so it is
cached under that key. For the enemy's view the rows are mirrored.

Phone side (`build_mask`, `troop_grid`): the same rule is re-implemented without the simulator.
Spells may target any tile. Troops may be placed on our half (`y > 16`), never on the river
(`|y − 16| < 1`), and on the enemy half only in a lane whose princess tower has fallen and outside
a radius of 3.0 tiles from a standing princess tower and 4.5 from the king tower. Affordability
uses the elixir read from the screen with a tolerance of 1e-4. `tests/test_obs_builder.py` checks
the two implementations agree on 11,200 simulator states.

### Imitation training

Source: `agent/train_bc.py`, log `training_evidence/logs/train_bc.log`.

| Item | Value |
|---|---|
| Teacher | The simulator's scripted bot. It is hard-wired to the enemy side, so the bridge runs it on a y-flipped deep copy of the battle with the sides swapped and reads back the card and position. |
| Games | 20,000: 10,000 with the default enemy deck (seeds from 50,000,000), 10,000 with random enemy decks (seeds from 100,000,000) |
| Samples | 1,376,485 = 601,200 card plays + 775,285 waits |
| Wait subsampling | Every play is kept. A wait step is kept with probability 0.1 (`--keep-wait`) and given weight 10, so the weighted loss is unbiased. |
| Storage | observations as float16, masks as packed bits (289 bytes per sample) |
| Validation split | 5% of samples capped at 20,000, fixed by seed 0 |
| Optimiser | AdamW, learning rate 3e-4, weight decay 0.01, gradient-norm clip 1.0 |
| Schedule | `OneCycleLR` over `--epochs` × steps per epoch, 5% warm-up |
| Batch size | 1,024 (1,324 steps per epoch) |
| Epochs | `--epochs` defaults to 8. The shipped run was stopped after epoch 5 and epoch 4 was kept. |

Loss for a batch with teacher gate target $`g_i`$ (wait or slot), teacher tile $`t_i`$, weight $`w_i`$,
and $P$ the set of play rows:

```math
L_{\text{BC}} = \frac{\sum_i w_i \,\bigl(-\log \pi_g(g_i \mid s_i)\bigr)}{\sum_i w_i} \;+\; \frac{1}{|P|} \sum_{i \in P} -\log \pi_t(t_i \mid s_i, k_i)
```

Logged result: loss 2.802 → 0.602 over epochs 1–5; validation gate accuracy 0.949 → 0.976,
exact-tile accuracy 0.564 → 0.777, tile within one 0.842 → 0.917.

### PPO and self-play

Source: `agent/train_ppo.py`, log `training_evidence/logs/train_ppo.log`. The table gives the
argparse defaults. The command line of the shipped run was not saved. The log shows it differed
from the defaults in at least the epoch counts (8 bot epochs and 6 self-play epochs, not 15 and
15), and that every update in epoch 1 was value-only.

| Item | Default |
|---|---|
| Environments, workers | 128 games across 8 Node workers |
| Rollout | horizon 128 steps × 128 games = 16,384 samples per iteration; 8 iterations per epoch |
| Discount, GAE | $\gamma = 0.995$, $\lambda = 0.95$ |
| Clip range | $\epsilon = 0.1$ |
| Update | 3 passes over each rollout in minibatches of 1,024; Adam, learning rate 2e-5, `eps` 1e-5, gradient-norm clip 0.5 |
| Coefficients | value 0.5, entropy 0.002, KL to imitation 0.05 |
| Value warm-up | the first 4 iterations optimise only the value loss, because imitation never trained the value head |
| Sampling temperatures | $`\tau_w = 0.3`$, $`\tau_c = \tau_t = 1.0`$ |
| Self-play | From the first self-play epoch the games and workers are split in half: one half plays the scripted bot, the other a frozen copy of the policy. Before each iteration the opponent's weights are drawn uniformly from the five most recent checkpoints plus the imitation model. |
| Seeds | from 20,000,000; never overlap the evaluation ranges |

Reward (`sim/server.ts`). With $`D_t`$ = (tower damage dealt − tower damage taken) / 5,400, where
5,400 is the total hit points of one side's three towers:

```math
r_t = 0.5\,(D_t - D_{t-1}) + \begin{cases} +1 & \text{win} \\ -1 & \text{loss} \\ 0 & \text{draw or game not over} \end{cases}
```

Advantages (`compute_gae`), with $`d_t = 1`$ when the game ended at step $t$:

```math
\delta_t = r_t + \gamma (1 - d_t) V(s_{t+1}) - V(s_t), \qquad A_t = \delta_t + \gamma \lambda (1 - d_t) A_{t+1}
```

Loss (`_ppo_update`), with $`\rho_t = \pi_\theta(a_t \mid s_t) / \pi_{\text{old}}(a_t \mid s_t)`$,
$\hat{A}$ the advantages normalised per minibatch and $`R_t = A_t + V_{\text{old}}(s_t)`$:

```math
L = -\,\mathbb{E}\bigl[\min(\rho_t \hat{A}_t,\ \mathrm{clip}(\rho_t, 1-\epsilon, 1+\epsilon)\,\hat{A}_t)\bigr] + 0.5 \cdot \tfrac{1}{2}\,\mathbb{E}\bigl[(V_\theta(s_t) - R_t)^2\bigr] - 0.002\,\mathbb{E}\bigl[H(\pi_\theta)\bigr] + 0.05\,\mathrm{KL}(\pi_\theta \,\|\, \pi_{\text{BC}})
```

The KL term (`kl_to_reference`) is exact over the five gate outcomes. For the tile it is a sample
estimate: the tile-head KL is added only on rows that played a card, for the slot the rollout
chose, averaged over the whole batch. Logged per epoch: KL to imitation rose from 0 to a peak of
0.038 and ended at 0.030; entropy stayed between 0.070 and 0.090; clip fraction stayed under 0.04.

### Evaluation method

Source: `agent/eval_baselines.py`, `agent/common.py::evaluate`.

- One game per environment with seeds `seed0, seed0 + 1, …`. Validation uses `seed0` = 10,000,000,
  the single final check uses 5,000,000. Imitation data uses 50,000,000 and up and PPO 20,000,000
  and up, so the ranges are disjoint.
- Opponents: `random` draws uniformly from its legal actions every step, `idle` always waits, `bot`
  is the simulator's scripted bot.
- A game seed fixes the deck shuffles and the bot, and the simulator is deterministic for a given
  seed and action sequence (`tests/test_sim.py::test_same_seeds_identical`). The agent's own moves
  are sampled from the tempered distribution with an unseeded generator, so two evaluations of the
  same checkpoint on the same seeds differ by a few points.
- Interval: Wilson score with $z = 1.96$, for $w$ wins in $n$ games and $\hat{p} = w/n$
  (`agent/common.py::wilson`):

```math
\frac{\hat{p} + \frac{z^2}{2n} \pm z \sqrt{\frac{\hat{p}(1-\hat{p})}{n} + \frac{z^2}{4n^2}}}{1 + \frac{z^2}{n}}
```

### Simulator bridge

Source: `sim/server.ts` (Node, run with `tsx`) and `sim/env.py`.

Each worker is one Node process. Python writes one JSON object per line to its stdin and reads one
JSON reply per line from its stdout.

| Command | Fields | Reply |
|---|---|---|
| `init` | `n`, `player_deck`, `enemy_deck` (`default`, `random` or a list), `enemy` (`bot` or `policy`), `teacher`, `shaping` | `card_ids`, `vocab`, `obs_dim`, `n_actions`; `CREnv` refuses to start if the last two are not 399 and 2,305 |
| `reset` | `seeds` (one per game) | `obs`, `mask` |
| `step` | `actions`, optional `enemy_actions` | `obs`, `mask`, `rewards`, `dones`, `infos`, `played` |
| `close` | none | the process exits |

`obs` is base64 of a Float32 array N × 399 and `mask` base64 of a Uint8 array N × 2,305. With
`enemy: "policy"` a reply also carries `enemy_obs` and `enemy_mask` in the enemy's mirrored frame;
with `teacher: true` it carries the bot's action for our side. A finished game's `infos` entry
holds `winner`, `crowns`, `steps`, `time`, `seed` and `cards_played`. Every field of every command
is range-checked (at most 4,096 games per worker, seeds below 2³¹, actions in `[0, 2305)`), and an
error reply carries a message only.

`CREnv` splits N games as evenly as possible over the workers, sends each its chunk and joins the
replies. One step advances a game 15 ticks of 1/30 s. A finished game is replaced in the same step
by a new one with seed `previous + n·100003`. Deck shuffles use a `mulberry32` generator seeded
from the game seed. Worker stderr goes to a temporary file, not a pipe, so a worker that logs
heavily cannot block. `close()` asks each worker to exit, waits 2 s and then kills it.

### Perception pipeline

Source: `live/calibrate.py`, `live/perception.py`, `live/obs_builder.py`, `live/decision.py`,
`live/play.py`, `live/device.py`. All colour thresholds are OpenCV HSV values measured on
1080 × 2460 frames and are named constants at the top of `live/perception.py`.

1. Capture. scrcpy H.264 frames (longest side 1,024 px by default), with `adb screencap` as the
   fallback. A scrcpy frame older than 2.0 s raises an error, so the loop stops and does not act on
   a frozen picture.
2. Calibration. `config/calibration.json` holds the four arena corners. `cv2.getPerspectiveTransform`
   gives the homography from tile coordinates (0..18, 0..32) to pixels, and its inverse maps a pixel
   to a tile. The calibration is rescaled to the capture resolution; taps are sent in device pixels.
3. Screen check. Three colour tests (river water, elixir bar, tutorial speech bubble) decide
   whether a battle is on screen. A battle seen after 8 s of menus resets the clock, towers and deck
   memory.
4. Elixir. 200 samples along the calibrated bar. A sample is filled when hue is 125–170,
   saturation ≥ 70 and value ≥ 90. The fill ends at the last point where more than half of a
   5-sample window is filled. The result is rounded to 0.1.
5. Hand. Each slot crop is resized to 64 × 80, lightly blurred and compared with every template
   using normalised cross-correlation (`TM_CCOEFF_NORMED`). The best match is accepted at a score
   of 0.55 or more; otherwise the slot is unknown. A card the policy never trained on is shown to
   it as a stand-in (`HAND_ALIAS`: Minions as Baby Dragon), while the mask uses the real card's cost.
6. Next card. `DeckTracker` infers it from the 8-card deck and the play cycle. A hand with an
   unknown slot is ignored, so one bad match cannot scramble the queue.
7. Tower health. Princess towers: the width of the coloured health bar. A tower is marked destroyed
   when its roof colour stays under 5% (ours) or 2% (enemy) of the sampled area for 1.5 s. The king
   tower's bar is not read; it stays at full health.
8. Enemy troops. Crimson level badges are found by an HSV threshold and 8-connected components,
   kept when 0.36–0.80 tiles high and at least 45% filled, at most 40 per frame. The troop stands
   1.3 tiles below its badge. A badge gives a position and no type, so each troop is encoded with a
   stand-in card id: Knight when at least 4 others are within 2.5 tiles, otherwise Skeletons.
9. Sanitise. `sanitize_state` treats every reading as untrusted: wrong container types become
   empty, numbers are clamped to their legal range, unknown card ids and sides are dropped, at most
   256 units are examined and 64 encoded.
10. Decide. `build_obs` and `build_mask`, then one `Policy.act` call at the evaluation temperatures.
11. Guards and re-check (`commit_action`). A play is held back within 0.5 s of the previous one
    (`--min-interval`), while paused, or by the optional `--reserve` rule. Then a fresh frame is
    captured and the tap is cancelled if the elixir read plus 0.05 is below the card's cost, the
    battle is no longer on screen, or the slot now matches a different card.
12. Act. Tap the hand slot, wait 0.08 s (`--tap-gap`), tap the tile centre.

Every iteration appends a row to `runs/live.jsonl` with per-stage times in milliseconds
(`capture`, `perceive`, `model`, `act`, `total`), and the dashboard charts them. That file is
written during play and is not tracked, so this repository contains no aggregate live-latency
figure. The tracked latency numbers are model inference only.

### Design decisions

Each row is recorded in the code or the evidence files.

| Decision | Alternative | Reason |
|---|---|---|
| Factorised gate and tile heads | One softmax over 2,305 actions | The tile head runs only for plays, and play-or-wait can be decoded at its own temperature (`agent/model.py`) |
| Value head on a detached CLS | Shared gradients | The value loss cannot move the policy's features; PPO changed the value head by 8.5% and other parts by under 1% (chart 4) |
| KL penalty to the imitation policy | Plain PPO | Bounds the distance from the imitation policy; logged KL stayed at or below 0.038 |
| Value-only warm-up iterations | Update the policy from the first rollout | Imitation leaves the value head at its random initialisation (bit-identical to seed 0), so its first advantages carry no information |
| Subsample waits, weight them back | Keep every step | Waits are the majority of steps; the weight keeps the loss unbiased |
| Teacher run on a mirrored copy | Modify the simulator's bot | The vendored simulator stays unmodified (`sim/server.ts`) |
| Ship the final epoch | Ship the best epoch (PPO epoch 12, 56.0%) | The reported checkpoint was not selected on its evaluation score; both numbers are published (`training_evidence/EVIDENCE.md`) |
| Template matching and colour rules | A trained detector | An optional YOLO script was never run and was removed; loading third-party detector weights is a deserialisation risk (`docs/TECHNICAL.md`) |
| Phone-side mask written in Python | Import the simulator | Live play then needs neither Node nor the simulator; a test pins the two together |
| Elixir-reserve guard off by default | On | The one match played with it on was lost 0–1 with almost no attacks (`config/launcher.json`) |

## Interface reference

### Observation and action contract

| Item | Definition |
|---|---|
| Observation | 399 float32 = 64 entity tokens × 6 features + 15 globals. Field-by-field layout: [Observation vector](#observation-vector). |
| Action | Integer in `[0, 2305)`. `0` = wait; otherwise `1 + slot·576 + row·18 + col` with 4 hand slots and an 18 × 32 tile grid. |
| Legal mask | 2,305 booleans from the simulator's own deploy check plus affordability: [Actions and the legal mask](#actions-and-the-legal-mask). |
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

Every gate has a threshold and runs automatically. `make check` runs lint, the type check, the tests with the coverage gate, the parameter budget and the size check locally; the dependency audits run in CI only.

| Tool | What it enforces | Threshold | Where it runs |
|---|---|---|---|
| `ruff check` | 25 rule families (below) | 0 findings | CI `lint` job, pre-commit, `make lint` |
| `ruff format --check` | One code format, 120 columns, double quotes | 0 files to reformat | CI `lint` job, pre-commit |
| `mypy --strict` | Static types over `agent/`, `sim/`, `live/`, `dashboard/`; `warn_unreachable` on | 0 errors | CI, pre-commit, `make typecheck` |
| McCabe (ruff `C90`) | Cyclomatic complexity per function | ≤ 10 | with `ruff check` |
| pylint rules (ruff `PL`) | Arguments per function ≤ 6 (set in `pyproject.toml`); branch and statement counts at ruff's defaults; no magic values | 0 findings, with three signatures exempted in place because tests call them positionally | with `ruff check` |
| `pytest` | Test suite | all pass | CI `test` job, `make test` |
| `pytest --cov` | Combined line and branch coverage of the four packages | fail under 95% (currently 98.45%) | CI `test` job, `make coverage` |
| `python -m agent.model` | Parameter budget | under 10,000,000 | CI `test` job, `tests/test_model.py` |
| `pip-audit`, `npm audit` | Known vulnerabilities in pinned dependencies | none (npm: none at high or above) | CI `audit` job |
| `scripts/check_repo_size.py` | Tracked files within the submission limit | ≤ 10,000,000 bytes | CI `lint` job, pre-commit |

Ruff rule families selected in `pyproject.toml`: pycodestyle (`E`, `W`), pyflakes (`F`), isort
(`I`), bugbear (`B`), pyupgrade (`UP`), simplify (`SIM`), comprehensions (`C4`), bandit (`S`),
ruff-specific (`RUF`), McCabe (`C90`), pydocstyle with the Google convention (`D`: every public
module, class and function has a docstring), flake8-annotations (`ANN`: every signature is typed),
pep8-naming (`N`), pytest-style (`PT`), unused arguments (`ARG`), pathlib (`PTH`), perflint
(`PERF`), pylint (`PL`), type-checking imports (`TC`), return (`RET`), pie (`PIE`), eradicate
(`ERA`: no commented-out code), boolean trap (`FBT`) and no stray `print` (`T20`).

Exemptions are few and each has a reason next to it in `pyproject.toml`: typographic characters in
labels, `assert` for internal invariants, `random` for game seeds, `__init__` docstrings folded
into the class docstring, and relaxed docstring, annotation and literal rules inside `tests/`. One
file, the one-off chart generator `training_evidence/build_evidence.py`, is exempt from the
complexity limit.

Supporting files: [`.pre-commit-config.yaml`](.pre-commit-config.yaml) (the hooks call the tools
from the project's own virtualenv, so a commit and CI use the same pinned versions),
[`Makefile`](Makefile) (`make lint`, `make typecheck`, `make test`, `make coverage`, `make check`),
[`.editorconfig`](.editorconfig), [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`AGENTS.md`](AGENTS.md).

### Design principles and where they show in the code

| Principle | Where |
|---|---|
| Single responsibility | `live/` is one module per job: `device.py` (adb and capture), `perception.py` (pixels → readings), `obs_builder.py` (readings → observation and mask), `decision.py` (inference, tap guards, log row), `play.py` (the loop that sequences the stages), `stream.py` (local video server), `render.py` (drawing), `locks.py` (pid files), `launcher.py` (menus). The dashboard is split into `app.py` (Streamlit layout) and `data.py` (file reading, validation and shaping, with no Streamlit import, so it is unit-tested directly). |
| Open/closed | `Launcher.step` walks a tuple of screen handlers (`_battle`, `_result_screen`, `_training_confirm`, `_side_menu`, `_menu_retry`, `_home_screen`, `_other_tab`). Supporting a new screen means adding one method and one tuple entry. `open_capture` chooses a capture backend without the play loop knowing which. |
| Liskov substitution | The code has little inheritance, so this applies in one real place: `ScrcpyCapture`, `ScreencapCapture` and the test `FakeCapture` (`tests/support.py`) are interchangeable behind `Capture`, and `open_capture` falls back from one to the other at run time. `CheckpointError` subclasses `ValueError` so callers that catch `ValueError` keep working. |
| Interface segregation | `Capture` (`live/device.py`) is a `typing.Protocol` with `grab()`, `close()` and `name`. Tapping is a separate `Tapper`. The play loop depends on those two narrow interfaces and nothing else of adb. |
| Dependency inversion | `LiveSession` works against `Capture`, so `tests/test_live_session.py` runs a full capture → perceive → policy → log → publish iteration with fake devices. `Launcher` receives its matcher and capture through the constructor. `dashboard/data.py` functions take the environment mapping, file paths and the clock as parameters. |
| DRY | One checkpoint loader (`agent/common.py::load_checkpoint`, the only `torch.load` in the code base) used by training, evaluation, benchmark and live play. One set of argparse validators shared by every CLI. One Wilson-interval function used by evaluation and the evidence charts. One observation contract for simulator and phone (see the caveat under [Interface reference](#observation-and-action-contract): the constants are repeated in three modules and pinned together by tests). |
| KISS / YAGNI | Screen reading is template matching and colour rules; an unused YOLO detector script was removed before submission. The simulator bridge is JSON lines over stdin/stdout, not a network service. Configuration is argparse plus three JSON files. |
| Fail fast at trust boundaries | Checkpoint configuration is validated before any tensor is allocated; CLI values, run names, adb serials, tap coordinates and `config/launcher.json` are validated on entry; a missing simulator raises `SimulatorNotInstalledError` with the command to fix it. |
| Pure functions for the maths | `compute_gae`, `clipped_policy_loss`, `kl_to_reference` (`agent/train_ppo.py`), `wilson` (`agent/common.py`), `encode_action` / `decode_action` (`sim/env.py`), `elixir_mult` (`live/obs_builder.py`) take values and return values, and `tests/test_training_math.py` checks them against hand computations. |
| Named constants | Thresholds and sizes are module-level names with a comment giving the unit or reason (`STALE_FRAME_S`, `MAX_CHECKPOINT_BYTES`, `MAX_VIEWERS`, `EMERGENCY_ELIXIR`); ruff `PLR2004` rejects unexplained literals. |
| PEP 8, PEP 257, PEP 484 | Enforced by ruff (`E`, `W`, `N`, `D`, `ANN`) and `mypy --strict`, not by convention. |
| Conventional Commits | `feat:`, `fix(sim):`, `test:`, `docs:`, `ci:`, `refactor(live):`; see `git log`. |
| Reproducible builds | Exact version pins in `requirements*.txt` and `package-lock.json`; the simulator is fetched at a full 40-character commit; every GitHub Action is pinned to a commit SHA. |
| Twelve-factor, where it applies | Dependencies are declared and pinned; the one deployment setting is an environment variable; the hosted dashboard runs the same `dashboard/app.py` as a laptop, with `dashboard/requirements.txt` pinned to the same versions. |

Package dependencies point one way: `sim/env.py` imports nothing from the project, `agent/` imports
`sim/`, `live/` imports `agent.common` for the loader and validators, and `dashboard/` imports none
of the other three. The diagram and the two exceptions are in
[`docs/TECHNICAL.md`](docs/TECHNICAL.md#module-responsibilities-and-dependencies).

## Testing

498 tests, 99.2% line coverage and 95.3% branch coverage, run on every push with the real simulator. Strategy:
[`docs/TESTING.md`](docs/TESTING.md). Full generated results (every test ID with its outcome,
per-module line and branch coverage): [`docs/TEST_RESULTS.md`](docs/TEST_RESULTS.md), regenerated
by `python scripts/test_report.py`.

| Layer | What it covers |
|---|---|
| Unit | Model shapes, masking and seeding; GAE, PPO-clip, KL and Wilson maths; observation building; dashboard data shaping |
| Property-based (Hypothesis) | Invariants that must hold for any input, such as action encode/decode round trips and sanitizers never emitting out-of-range values |
| Parametrised boundary | Rejected and accepted values at each validator: run names, output file names, adb serials, stream URLs, action indices |
| Integration with the real simulator | Determinism (same seeds give identical games), mask agreement between phone-side code and simulator over 11,200 states, worker shutdown |
| End to end | Random init → imitation → PPO with self-play → evaluation CLI on a small budget, asserting the trained policy beats random play |
| Security and hardening | A tampered checkpoint cannot run code; path escapes, shell metacharacters, HTML injection and video-stream misuse are refused |
| Dashboard and accessibility | Every section renders without error; each chart has a text or table alternative; controls are hidden unless enabled |
| Checkpoint regression | The shipped checkpoint still loads, has 847,619 parameters and gives the same output twice for a fixed observation |

<details>
<summary>Test files and what each verifies</summary>

| File | Verifies |
|---|---|
| `tests/test_model.py` | Parameter budget, seeded random init, masking, split decoding used in training |
| `tests/test_training_math.py` | GAE against a hand computation, PPO-clip loss, KL anchor, Wilson intervals |
| `tests/test_training_steps.py` | One imitation step and one PPO step on synthetic batches, without the simulator |
| `tests/test_checkpoints.py` | Architecture-config validation, malformed checkpoint contents, and the shipped weights (regression) |
| `tests/test_cli_arguments.py` | argparse validators, impossible training settings, the simulator setup script |
| `tests/test_sim.py` | Simulator wrapper against the real simulator: shapes, legal masks, determinism, action encoding |
| `tests/test_sim_bridge.py` | `sim/env.py` without the simulator: install checks, argument validation, worker failure handling, using an in-memory fake of the JSON protocol |
| `tests/test_obs_builder.py` | Phone-side mask equals the simulator's mask |
| `tests/test_live_inputs.py` | Malformed screen readings are clamped or dropped before they reach the policy |
| `tests/test_perception.py` | Calibration geometry and elixir reading on synthetic frames |
| `tests/test_live_play.py` | Overlay drawing, placement map, dashboard hand-off |
| `tests/test_live_session.py` | One full iteration of `LiveSession` with fake devices; the re-check before each tap |
| `tests/test_devices.py` | adb argument validation, output parsing, errors, tap shell, capture fallback |
| `tests/test_launcher.py` | Launcher config validation, template matching, each screen handler, and the rule that Battle is pressed only while the training banner shows |
| `tests/test_locks.py` | One launcher and one agent at a time; recovery from a crashed lock holder |
| `tests/test_stream.py` | Local video server: loopback `Host` check, cross-site embeds, viewer cap, headers |
| `tests/test_security.py` | A tampered checkpoint cannot run code, input validation, no HTML injection |
| `tests/test_security_audit.py` | Repository-level checks: banned calls, pinned dependencies and actions, no committed secrets |
| `tests/test_dashboard_data.py` | `dashboard/data.py`: tolerant file readers, sanitising of live files, the table behind each chart |
| `tests/test_dashboard.py` | Dashboard rendering without errors, accessibility basics |
| `tests/test_accessibility.py` | Contrast, non-colour encodings, widget labels, table headers (see [`docs/ACCESSIBILITY.md`](docs/ACCESSIBILITY.md)) |
| `tests/test_properties.py` | Hypothesis properties: action encode/decode round trips over all 2,305 indices, observations stay fixed-length and finite for any perception input, the mask never offers a card that costs more elixir than available, Wilson intervals are ordered and inside [0, 1], config validation only ever raises its declared error, the policy only chooses legal actions, sanitisers are idempotent |
| `tests/test_pipeline.py` | End-to-end training and evaluation against the real simulator |
| `tests/test_bench.py` | The latency benchmark writes the fields quoted above |
| `tests/support.py` | Not a test file: the fake capture, perceiver, streamer, adb shell and matcher shared by the tests above |

</details>

```bash
make test                                   # the suite
make coverage                               # with line and branch coverage; fails under 95%
.venv/bin/python -m pytest -m "not sim"     # skip tests that need the simulator
.venv/bin/python scripts/test_report.py     # regenerate docs/TEST_RESULTS.md
```

Tests that drive the simulator are marked `sim` and are skipped with a reason when `vendor/sim` is
absent; CI fetches the simulator, so they always run there. Not covered: the scrcpy H.264 decoder
and the four interactive phone tools (`calibrate`, `capture_templates`, `preview`,
`latency_probe`), which need a real phone and are excluded in `pyproject.toml`, and the scrcpy
capture class and the two `main()` entry points of `live/device.py` and `live/play.py`, excluded
in place with `# pragma: no cover`. The coverage gate assumes the simulator is installed; without
it the 20 simulator tests are skipped and coverage is about 86%.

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
- The simulator bridge (`sim/server.ts`) accepts only known card ids (own-property check, so
  inherited names such as `constructor` are refused), discards any input line over 1 MiB with one
  error reply, and imports nothing but the simulator's game modules.
- Dashboard files are read through a bounded read (`limit + 1` bytes), so a file that grows after
  the size check is still refused. Streamlit runs with XSRF protection on, static serving off,
  a 1 MB upload limit and error details hidden from visitors.
- The public dashboard is read-only. Phone controls need `CR_DASHBOARD_CONTROLS=1` and are
  re-checked server-side.
- The local video stream binds to loopback, checks the `Host` header, refuses cross-site embeds
  and caps viewers at 4.
- Supply chain: exact version pins, `pip-audit` and `npm audit` in CI, SHA-pinned GitHub Actions,
  the simulator fetched over https at a fixed commit and installed with `npm ci --ignore-scripts`.
  CodeQL analyses Python, TypeScript and the workflows on every push; checkouts do not persist the
  token, and every workflow has a read-only default permission.
- `tests/test_security_audit.py` (42 cases) checks these rules on the repository itself: no
  `eval`, `exec`, pickle, `shell=True` or unpinned requirement anywhere in the source (walked as a
  syntax tree), one `torch.load` and it passes `weights_only=True`, every action pinned to a
  40-character SHA, no secret patterns in tracked files.
- Not done, stated in `SECURITY.md`: requirements are pinned by version, not by hash, and there is
  no secret-scanning job in CI.
- Ruff's bandit rules are on for all project code. Two are disabled with a stated reason (`assert`
  for invariants, `random` for game seeds), and each remaining subprocess call has a one-line
  justification.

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

- One page heading with ordered sections (h1, h2, h3, no skipped level). Every chart carries a
  one-sentence description that becomes its `aria-label`, plus a text or table alternative
  beside it.
- The final evaluation, win rate by epoch, placements and live decisions are offered as CSV
  downloads.
- Colour is never the only cue: training phases differ by marker shape, towers by solid or dashed
  outline and a written label, and used heatmap tiles have a dark outline.
- Chart colours are the Okabe–Ito blue, vermillion and bluish green, with at least 3:1 contrast
  on both Streamlit backgrounds (WCAG 1.4.11): 5.19, 3.87 and 3.42 on white; 3.64, 4.89 and 5.52
  on dark. The pinned light theme uses an accent with 5.19:1 on white (Streamlit's default red is
  3.30:1). `tests/test_accessibility.py` computes the ratios and asserts the 3:1 and 4.5:1 thresholds.
- A "Pause live updates" switch stops auto-refresh and the moving video (WCAG 2.2.2), and the
  video is hidden when the system asks for reduced motion.
- An "About this page and how to read it" section explains the layout, the abbreviations (PPO, KL
  divergence, behavioural cloning) and keyboard use. Widgets have visible labels and help text;
  missing data shows a plain message with the command to run.
- Images in the dashboard and in this README carry descriptive alt text.
- Known limits are listed in the same document: Streamlit draws its tables on a canvas, the river
  band on the heatmap has 1.98:1 contrast, tower legend swatches show colour only, and no
  screen-reader session was run (the page was checked in Chrome for `aria-label`s and heading
  order).
- Repository: one-command setup, error messages that name the fix, a table of contents and
  collapsible reference tables in this README.

## How AI assistance was used

The team used Claude (Anthropic's Claude Code) as a pair-programming and review tool during
development. It was used for three things: refactoring driven by static analysis, to bring the code
up to the stricter lint and typing rules above; widening the test suite; and reviewing the
documentation. The team designed the approach, wrote and ran the training, played the phone
matches, and reviewed every change before it was committed.

This is development tooling only. The agent that plays the game uses no external AI API: a
decision is one forward pass of the 847,619-parameter network in `checkpoints/ppo/final.pt` on the
local CPU, and nothing in `agent/`, `sim/` or `live/` makes a network request. The check is
`git grep -nE "^\s*(import|from) (requests|openai|anthropic|httpx|urllib\.request)|urlopen|from_pretrained|hub\.load" -- agent sim live`,
which prints nothing.

## Deployment

The dashboard is hosted on Streamlit Community Cloud at https://cr-agent-from-scratch.streamlit.app,
deployed from `main` with `dashboard/app.py` as the entry point. Community Cloud installs
`dashboard/requirements.txt` (Streamlit, Altair, pandas, NumPy). Phone controls stay off there
because `CR_DASHBOARD_CONTROLS` is not set.

## Repository layout

```
agent/              policy network, imitation and PPO training, evaluation, latency benchmark
sim/                Python wrapper (env.py) and Node bridge (server.ts) for the third-party simulator
live/               device, calibrate, perception, obs_builder, decision, play, stream, render, locks, launcher
dashboard/          Streamlit UI (app.py) and its data layer (data.py)
checkpoints/        the two shipped checkpoints: bc/final.pt and ppo/final.pt
runs/               evaluation results, per-epoch training metrics, latency
training_evidence/  logs, charts, screenshots, file hashes and a verification script
tests/              pytest suite
scripts/            setup.sh (everything), setup_sim.sh (simulator only), repository checks
config/             card metadata, phone calibration, launcher settings
templates/          hand-card and menu crops used by template matching
docs/               TECHNICAL, TESTING, TEST_RESULTS, THREAT_MODEL, ACCESSIBILITY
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
