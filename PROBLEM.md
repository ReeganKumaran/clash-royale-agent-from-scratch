# Problem statement

## Title

Build & Train a Deep Learning Model From Scratch to Play Clash Royale

## Goal

Design, build, and train a compact (**&lt;10M params**) deep learning agent from **blank weights** to play Clash Royale autonomously in real time.

## Problem

Hard-coded if-else bots break the moment an opponent plays an unexpected deck, and giant cloud language models are far too slow and expensive to react to real-time strategy games. Mastering a fast-paced game like Clash Royale requires reading chaotic visual states, managing elixir, timing counters, and choosing exact tile placements under pressure. Very few teams ever build and train a compact deep learning agent from blank weights that genuinely learns game strategy from scratch.

## Scenario

A clan designs a lightweight custom neural network from blank random weights — no pre-trained gameplay models and no external AI APIs — and trains it during a 24-hour hackathon using recorded matches (imitation learning), reinforcement learning, or fast simulator self-play. During live judging in a Training Camp or Friendly Battle match, the opponent drops a heavy push at the bridge; the model reads the board state, waits for the right elixir count, and deploys a counter-troop in the center to pull the push — while a live dashboard displays the model's placement heatmap and win-rate progression from Epoch 1 to its final checkpoint.

## Judging emphasis (internal rubric)

| Share | Focus |
|---:|---|
| 25% | From-scratch build (architecture + blank init + training code) |
| 30% | Live play that beats a random or naive bot |
| 25% | Training rigor and learning curves |
| 20% | Model efficiency (&lt;10M) plus live dashboard |

## Constraints

- Policy parameters must stay under **10,000,000**.
- Training starts from **random weights** (no imported gameplay policies).
- No external AI APIs for decision making.
- Live demos use **Training Camp** or **Friendly Battles** only.
