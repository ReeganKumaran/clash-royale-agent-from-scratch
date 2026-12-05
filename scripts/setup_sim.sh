#!/usr/bin/env bash
# Fetch the third-party simulator (not part of this repo) into vendor/sim at a pinned commit.
#
#   bash scripts/setup_sim.sh                 # default source and commit (what every result used)
#   bash scripts/setup_sim.sh <git-url> [ref] # override, e.g. a mirror
#
# The simulator is an open-source Clash Royale clone, used unmodified as the training/evaluation
# environment and as the imitation teacher. It is fetched, never redistributed here.
set -euo pipefail

DEFAULT_URL="https://github.com/Tamoura/clash-royale-clone.git"
DEFAULT_REF="23b483e5c21b4473c32e2a4bbeaca3201c32b18a"
URL="${1:-$DEFAULT_URL}"
REF="${2:-$DEFAULT_REF}"

cd "$(dirname "$0")/.."
if [ ! -d vendor/sim/.git ]; then
  git clone --quiet "$URL" vendor/sim
fi
git -C vendor/sim fetch --quiet origin "$REF" 2>/dev/null || true
git -C vendor/sim -c advice.detachedHead=false checkout --quiet "$REF"
# --ignore-scripts: never run third-party install hooks.
(cd vendor/sim && npm ci --ignore-scripts --no-audit --no-fund --silent)

for f in battle sim bot cards arena; do
  [ -f "vendor/sim/src/game/$f.ts" ] || { echo "error: vendor/sim/src/game/$f.ts missing at $REF" >&2; exit 1; }
done
echo "simulator ready in vendor/sim at $(git -C vendor/sim rev-parse --short HEAD)"
