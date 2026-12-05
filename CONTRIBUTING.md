# Contributing

## Setup

```bash
bash scripts/setup.sh                      # venv, pinned dependencies, simulator at its pinned commit
.venv/bin/python -m pip install pre-commit && .venv/bin/pre-commit install
```

Requires Python 3.12+, Node 20+ and git.

## Quality gates

`make check` runs what CI runs. A change is ready when all of these pass:

| Command | Gate |
|---|---|
| `make lint` | `ruff check` with 0 findings; `ruff format --check` clean |
| `make typecheck` | `mypy --strict` with 0 errors |
| `make coverage` | all tests pass; line coverage at or above the floor in the `Makefile` |
| `python scripts/check_repo_size.py` | tracked files ≤ 10,000,000 bytes |

The pre-commit hooks run ruff, mypy and the size check on every commit. The rule set and its few
exemptions are in `pyproject.toml`; the conventions are in [`AGENTS.md`](AGENTS.md).

## Commit convention

Conventional Commits: `type(scope): summary`, with types `feat`, `fix`, `refactor`, `test`, `docs`,
`ci`, `build`, `eval`. Examples from the history: `fix(sim): validated bridge commands, leak-free
start-up, pinned setup`, `test, ci: ...`. Work on `main`; the submission must stay on one branch.

## Adding a test

1. Put it in the `tests/test_*.py` file that matches the module (the table in the
   [README](README.md#testing) lists them).
2. Name it for the behaviour: `test_<what>_<expected>`.
3. Use `pytest.mark.parametrize` for boundary values and Hypothesis for invariants over arbitrary input.
4. Tests must not need a phone. Use the fakes in `tests/support.py`.
5. Tests that drive the simulator go in `tests/test_sim.py` or `tests/test_pipeline.py`, or are
   listed in `SIM_TESTS` in `tests/conftest.py`, so they get the `sim` marker.
6. Write only under `tmp_path`.
7. Run `make report` to refresh `docs/TEST_RESULTS.md`.

## Pull request checklist

- [ ] `make check` passes locally.
- [ ] Behaviour changes come with tests.
- [ ] No new images, datasets, checkpoints or secrets are tracked.
- [ ] Numbers quoted in Markdown match `runs/` and `training_evidence/`.
- [ ] Nothing automates multiplayer or calls an external AI API.

Security problems: report privately as described in [`SECURITY.md`](SECURITY.md).
