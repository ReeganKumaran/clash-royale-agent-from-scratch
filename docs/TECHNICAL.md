# CR Agent: technical details

Companion to the [README](../README.md), which has the results, setup and the rubric mapping. This page
covers module boundaries, the observation and action contract, the model, screen reading and how to
run live play.

> **Use only Training Camp or Friendly Battles, on a secondary account.** Automating the game can break
> Supercell's terms of service.

## Module responsibilities and dependencies

| Package | Responsibility | May import |
|---|---|---|
| `sim/` | Run the third-party simulator in Node workers and expose it as a vectorised environment (`sim/env.py`, `sim/server.ts`) | nothing from the project |
| `agent/` | Policy network, training, evaluation, checkpoint I/O | `sim/` |
| `live/` | Phone capture (`device`), screen reading (`perception`), observation building (`obs_builder`), inference, tap guards and log row (`decision`), the loop (`play`), video server, drawing, locks, menus | `agent.common` (checkpoint loader, argparse validators) |
| `dashboard/` | Read `runs/` files, validate and display them | nothing from the project |
| `training_evidence/`, `tests/` | Evidence scripts and tests | any of the above |

```mermaid
flowchart TD
  agent --> sim
  live --> agent
  evidence["training_evidence/ scripts"] --> agent
  evidence --> sim
  tests --> agent & sim & live & dashboard
  dashboard -. "files in runs/" .-> live
  dashboard -. "files in runs/" .-> agent
```

Solid arrows are imports. Dotted arrows are data: the dashboard reads the JSON files that training
and the live loop write, and starts the launcher as a subprocess (`python -m live.launcher`) when
phone controls are enabled. It never imports `live/` or `agent/`, which is why the hosted copy
needs neither PyTorch nor OpenCV.

Two exceptions to the one-way rule, both in standalone benchmark scripts: `sim/bench_random.py`
and `sim/bench_teacher.py` import `agent.common.summarize_results`. `sim/env.py` itself imports
nothing from the project. `live/` does not import `sim/`, so phone play does not need Node or the
simulator; the observation layout is therefore declared again in `live/obs_builder.py` and checked
against the simulator by `tests/test_obs_builder.py`.

Check: `grep -rnE "^\s*(from|import) (agent|sim|live|dashboard)\b" agent sim live dashboard`.

## Simulator speed and per-epoch noise

- About 120 headless games per second on an Apple M5 with 8 Node workers; a PPO epoch takes about 80 s.
- The per-epoch curve in `runs/metrics.jsonl` uses 200 fixed seeds per epoch, so single epochs swing by
  several points (PPO epochs ranged from 37% to 61.5%). Headline numbers use 1,000 held-out games.
- PPO epoch 12 scored 56.0% (same deck) and 64.0% (random deck) in the 1,000-game evaluation; the final
  checkpoint (epoch 14) is the one shipped and reported: the final epoch, not the best one
  (see [`training_evidence/EVIDENCE.md`](../training_evidence/EVIDENCE.md)).

## Simulator interface

- One step is 0.5 s, i.e. 15 ticks at 1/30 s.
- The player side is the agent. The enemy is the built-in bot, or a frozen past policy (self-play).
- **Observation** (399 floats):
  - 64 entity tokens, each `[type, side, x/18, y/32, hp fraction, valid]`. Towers come first.
  - Globals: elixir, time, overtime, elixir multiplier, 6 tower HP fractions, 4 hand cards, the next card.
  - The enemy's view is y-mirrored, so every policy sees itself at the bottom.
- **Actions** (2305): `0` = wait, else `1 + slot*576 + row*18 + col`. A tile's centre is `(col+.5, row+.5)`.
- **Legal mask**: from the sim's own `checkDeploy`, plus affordability. Grids are cached per tower state.
- **Reward**: +1 for a win, −1 for a loss, plus 0.5 × the change in tower-damage difference.
- Each deck is shuffled with a seed. The vendored sim deals the hand in deck order, so this adds variety. The same seeds always give identical games.
- **Teacher**: the bot is hard-wired to the enemy side. To get its move for our side, we run it on a y-flipped deep copy of the battle and read back the card and position. The real battle is never touched, and the vendor code is unchanged.

## Model

- Tokens: `[CLS, STATE, HAND×4, NEXT, UNIT×64]`.
- **Gate head** (5 outputs: wait + 4 slots): a wait logit, plus a pointer from CLS to the hand tokens.
- **Tile head** (18×32): 576 learned tile queries plus the chosen card. They cross-attend to the board tokens.
- **Value head**: reads a detached CLS.
- **Decoding** is split: play-vs-wait at temperature 0.1 (near-greedy), card and tile at 0.3. PPO scores actions under the same tempered distribution it samples from.

Ideas borrowed (MIT) from [hastylmao/Hasty-CR](https://github.com/hastylmao/Hasty-CR) `tools/league/model.py`:
board-as-tokens policy, card pointer + wait logit, 18×32 tile head, detached value head, and split
play/wait vs card decoding. No code or weights from it are used.

## Perception (real screen → same observation)

- **Elixir**: purple-pixel fraction along the calibrated bar.
- **Hand**: template matching against crops you capture once (`live/capture_templates.py`).
- **Next card**: inferred from your 8-card deck and the play cycle.
- **Enemy troops**: positions are read from the crimson level badge above each enemy troop (`detect_badges`, a colour rule, not a trained model). This gives positions only, not troop types, and our own troops are not seen.
- **No learned detector**: screen reading is hand-written image processing only. An optional YOLO detector script was removed before submission (it was never run, and loading third-party detector weights is a deserialisation risk), so perception loads no model files at all.
- **Tower HP**: rough, from the width of the coloured health bar. A destroyed princess tower is detected when its roof colour disappears.

### On the phone so far

Six matches, all against the game's own trainers (tutorial and Training Camp):

| # | Match | What the agent could see | Elixir-reserve guard | Result |
|---|---|---|---|---|
| 1 | Tutorial | elixir, hand, towers | off | Won 3–0 |
| 2 | Training Camp | elixir, hand, towers | off | Lost 1–2 (overtime) |
| 3 | Training Camp | elixir, hand, towers | off | Lost 0–3 |
| 4 | Training Camp | + enemy troop positions | off | Won 3–1 (overtime) |
| 5 | Training Camp | + enemy troop positions | switched on partway through | Won 2–0 |
| 6 | Training Camp | + enemy troop positions | on | Lost 0–1 |

In the 0–3 loss, 15 of its 17 plays were attacks at one bridge and none were defensive. With enemy
positions visible, 9 of 29 plays were defensive. A handful of matches is not proof of either effect.

### Elixir-reserve guard (a hand-written rule, not learned)

The policy copies the simulator bot's habit of answering every enemy on its side the moment it can afford a card. On the phone that left it with under 1 elixir after 22 of 29 plays, so it had nothing when a real push arrived. `live/play.py --reserve 3` (set in `config/launcher.json`, `0` turns it off) keeps 3 elixir back unless an enemy is near our towers, four or more enemies are on our side, or elixir is nearly full. In one full match with it on, plays that left under 1 elixir fell to 14 of 27 and time spent broke while enemies were visible fell from 98 s to 59 s, but it also attacked less (one Giant in the whole match, no damage to enemy towers) and lost that match 0–1. It is therefore **off by default**. The real fix is retraining.

Use the deck the agent trained with, so the sim matches the real game:
**Knight, Archers, Giant, Fireball, Musketeer, Mini P.E.K.K.A, Baby Dragon, Arrows.**

## Live play

```bash
.venv/bin/python -m live.device                 # adb check + capture latency
.venv/bin/python -m live.calibrate              # click 4 arena corners, 4 hand slots, elixir ends
.venv/bin/python -m live.capture_templates      # label hand-card crops once
.venv/bin/python -m live.preview                # perception overlay + FPS
.venv/bin/python -m live.play --ckpt checkpoints/ppo/final.pt --dry-run
.venv/bin/python -m live.play --ckpt checkpoints/ppo/final.pt          # taps for real
```
