#!/usr/bin/env bash
# Open a YAM task scene in the interactive MuJoCo viewer.
#
# Usage:
#   bash scripts/1-view.sh [pick_cube|stack_cubes|stack_cubes_3|stack_red_3|adaptive_stack|sort_stack]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TASK="${1:-pick_cube}"
SCENE="$ROOT/assets/menagerie/i2rt_yam/${TASK}.xml"

bash "$ROOT/scripts/0-fetch-model.sh" >/dev/null
cd "$ROOT"
exec uv run python -m mujoco.viewer --mjcf="$SCENE"
