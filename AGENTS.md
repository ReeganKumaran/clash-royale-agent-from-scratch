# Guide for AI coding agents and reviewers

CR Agent is a hackathon submission for PS-AI-02: an 847,619-parameter policy trained from random
weights to play Clash Royale. Start with [`README.md`](README.md); this file is the short version
for anyone changing the code.

## Project map

| Path | Role |
|---|---|
| `agent/model.py` | The policy network and the observation/action constants |
| `agent/common.py` | Checkpoint loader, argparse validators, evaluation, Wilson interval |
| `agent/train_bc.py`, `agent/train_ppo.py` | Imitation, then PPO and self-play |
| `agent/eval_baselines.py`, `agent/bench_latency.py` | Held-out evaluation, inference latency |
| `sim/env.py`, `sim/server.ts` | Python wrapper and Node bridge for the third-party simulator in `vendor/sim` |
| `live/` | Phone play: `device`, `calibrate`, `perception`, `obs_builder`, `decision` (inference, tap guards, log row), `play`, `stream`, `render`, `locks`, `launcher` |
| `dashboard/app.py`, `dashboard/data.py` | Streamlit UI and its data layer |
| `tests/` | pytest suite |
| `runs/`, `training_evidence/` | Measured results and training evidence. Do not edit by hand |
| `docs/` | Technical notes, test strategy and results, threat model, accessibility |

Import direction: `sim/env.py` imports nothing from the project; `agent/` imports `sim/`; `live/`
imports `agent.common`; `dashboard/` imports none of them. Keep it that way
([`docs/TECHNICAL.md`](docs/TECHNICAL.md#module-responsibilities-and-dependencies)).

## Commands

```bash
make setup        # venv, pinned dependencies, simulator at its pinned commit
make lint         # ruff check + ruff format --check
make format       # apply formatting and safe fixes
make typecheck    # mypy --strict over agent/, sim/, live/, dashboard/
make test         # pytest
make coverage     # pytest with line and branch coverage and the coverage floor
make report       # regenerate docs/TEST_RESULTS.md
make check        # lint + typecheck + coverage: what CI checks
```

## Conventions

- Lint and types: the rule set in `pyproject.toml` must report 0 findings and `mypy --strict`
  0 errors. Do not add `noqa`, `type: ignore` or a per-file ignore without a one-line reason.
- Every public module, class and function has a Google-style docstring; every signature is typed.
- Functions stay at cyclomatic complexity ≤ 10 and ≤ 6 arguments. Split a function before relaxing a limit.
- No magic numbers: use a module-level constant with a comment giving the unit or reason.
- No `print` in library code, no commented-out code, `pathlib` for paths.
- No behaviour change without a test that fails before it and passes after it.
- Untrusted input (checkpoints, screen readings, files the dashboard reads, CLI values, adb strings)
  is validated where it enters. Load checkpoints only through `agent.common.load_checkpoint`.
- Commits follow Conventional Commits: `feat:`, `fix(scope):`, `test:`, `docs:`, `ci:`, `refactor(scope):`.

## Hard limits

- Tracked files must stay under 10,000,000 bytes (`python scripts/check_repo_size.py`). Add no
  images; reuse the tracked ones.
- Never commit `data/`, `vendor/`, per-epoch checkpoints, `.env` files or any secret.
- Never automate multiplayer. The launcher may only start Training Camp matches.
- No external AI API and no pre-trained weights in `agent/`, `sim/` or `live/`.
- One branch (`main`).
- Do not invent numbers. Results in documentation come from `runs/` and `training_evidence/`.

## Where the evidence lives

| Claim | File |
|---|---|
| Win rates, 1,000 games, Wilson intervals | `runs/eval_baselines.json`, `runs/eval_baselines_init.json`, `runs/test_eval.json`, `runs/final_eval.json` |
| Win rate and heatmap per epoch | `runs/metrics.jsonl` |
| Inference latency | `runs/latency.json`, `runs/latency_x86_64.json` |
| Training from random weights | `training_evidence/EVIDENCE.md`, `training_evidence/verify_training.py` |
| Test results and coverage | `docs/TEST_RESULTS.md` |
| Rubric to evidence | `EVALUATION.md` |

## Definition of done

- [ ] `make check` passes.
- [ ] New or changed behaviour has a test; no test was deleted or weakened to pass.
- [ ] `python -m agent.model` still prints 847,619 parameters, unless the change is a deliberate retrain.
- [ ] `python scripts/check_repo_size.py` passes.
- [ ] Documentation that quotes a changed number, flag or file name is updated, and `make report` was run if tests changed.
- [ ] The commit message follows the convention and describes the change.
