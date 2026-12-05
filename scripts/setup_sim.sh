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

# Only an https source and a full 40-character commit hash: a branch or tag name could move, and
# the results in this repository were all produced at exactly DEFAULT_REF.
[[ "$URL" =~ ^https://[A-Za-z0-9._/-]+(\.git)?$ ]] || { echo "error: source must be an https git URL: $URL" >&2; exit 1; }
[[ "$REF" =~ ^[0-9a-f]{40}$ ]] || { echo "error: ref must be a full 40-character commit hash: $REF" >&2; exit 1; }

cd "$(dirname "$0")/.."
if [ ! -d vendor/sim/.git ]; then
  git clone --quiet -- "$URL" vendor/sim
fi
if ! git -C vendor/sim fetch --quiet origin "$REF"; then
  echo "note: could not fetch $REF directly; checking it out from the cloned history" >&2
fi
git -C vendor/sim -c advice.detachedHead=false checkout --quiet "$REF"
HEAD_SHA="$(git -C vendor/sim rev-parse HEAD)"
[ "$HEAD_SHA" = "$REF" ] || { echo "error: vendor/sim is at $HEAD_SHA, expected $REF" >&2; exit 1; }
# --ignore-scripts: never run third-party install hooks.
(cd vendor/sim && npm ci --ignore-scripts --no-audit --no-fund --silent)

for f in battle sim bot cards arena; do
  [ -f "vendor/sim/src/game/$f.ts" ] || { echo "error: vendor/sim/src/game/$f.ts missing at $REF" >&2; exit 1; }
done
echo "simulator ready in vendor/sim at $(git -C vendor/sim rev-parse --short HEAD)"
