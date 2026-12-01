#!/usr/bin/env bash
# Open the YAM pick-and-place scene in the interactive MuJoCo viewer.
#
# Usage:
#   bash scripts/1-view.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SCENE="$ROOT/assets/menagerie/i2rt_yam/pick_cube.xml"

bash "$ROOT/scripts/0-fetch-model.sh" >/dev/null
cd "$ROOT"
exec uv run python -m mujoco.viewer --mjcf="$SCENE"
