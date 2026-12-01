#!/usr/bin/env bash
# Roll out a trained policy on the simulated YAM with Rerun visualization.
#
# Usage:
#   bash scripts/4-eval.sh [checkpoint-dir] [extra lerobot-rollout args...]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CKPT="${1:-$ROOT/outputs/train/act-yam-pick-cube/checkpoints/last/pretrained_model}"
shift $(( $# > 1 ? 1 : $# ))

bash "$ROOT/scripts/0-fetch-model.sh" >/dev/null
cd "$ROOT"

if [ "$(uname)" = "Darwin" ]; then
    export DYLD_FALLBACK_LIBRARY_PATH=/opt/homebrew/opt/ffmpeg@7/lib
fi

exec uv run lerobot-rollout \
    --strategy.type=base \
    --policy.path="$CKPT" \
    --robot.type=yam_sim \
    --robot.discover_packages_path=yam_sim \
    --task="Pick up the red cube and put it on the green disk" \
    --fps=30 \
    --robot.fps=30 \
    --duration=20 \
    --display_data=true \
    "$@"
