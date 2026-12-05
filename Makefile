# Developer shortcuts. `make check` runs everything CI runs.
PY ?= .venv/bin/python

.PHONY: setup lint format typecheck test coverage report check clean

setup:            ## virtualenv, pinned dependencies, simulator at its pinned commit
	bash scripts/setup.sh

lint:             ## ruff lint rules and formatting, no changes written
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .

format:           ## apply formatting and safe lint fixes
	$(PY) -m ruff format .
	$(PY) -m ruff check --fix .

typecheck:        ## mypy --strict over agent/, sim/, live/, dashboard/
	$(PY) -m mypy

test:             ## full test suite
	$(PY) -m pytest

coverage:         ## tests with line and branch coverage, fails under the floor
	$(PY) -m pytest --cov --cov-branch --cov-report=term-missing --cov-fail-under=95

report:           ## regenerate docs/TEST_RESULTS.md
	$(PY) scripts/test_report.py

check: lint typecheck coverage   ## what CI checks, except the dependency audits
	$(PY) -m agent.model
	$(PY) scripts/check_repo_size.py

clean:
	rm -rf .pytest_cache .ruff_cache .mypy_cache .hypothesis htmlcov .coverage coverage.xml
	find . -name __pycache__ -not -path './.venv/*' -not -path './node_modules/*' -prune -exec rm -rf {} +
