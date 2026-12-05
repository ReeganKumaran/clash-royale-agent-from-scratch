#!/usr/bin/env bash
# One-command setup from a fresh clone: Python env, simulator runner, simulator.
#
#   bash scripts/setup.sh          # then: .venv/bin/python -m pytest
#
# Needs Python 3.12+, Node 20+ and git. Nothing is installed outside this folder.
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON="${PYTHON:-python3}"
"$PYTHON" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 12) else "Python 3.12+ is required")'
command -v node >/dev/null || { echo "error: Node.js 20+ is required (https://nodejs.org)" >&2; exit 1; }

[ -d .venv ] || "$PYTHON" -m venv .venv
.venv/bin/python -m pip install --quiet --upgrade pip
.venv/bin/python -m pip install --quiet -r requirements.txt -r requirements-dev.txt
npm ci --ignore-scripts --no-audit --no-fund --silent
bash scripts/setup_sim.sh

.venv/bin/python -m agent.model
echo
echo "Ready. Next:"
echo "  .venv/bin/python -m pytest                    # full test suite"
echo "  .venv/bin/streamlit run dashboard/app.py      # dashboard on http://127.0.0.1:8501"
