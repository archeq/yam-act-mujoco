#!/usr/bin/env bash
# Run a trained policy for N episodes in YAMSim, save MP4 videos + JSON summary,
# and count how many times the cube ends on the green disk.
#
# Usage:
#   bash scripts/5-eval-count.sh [checkpoint-dir-or-hf-repo] [extra args...]
#
# Extra args (see yam_sim/eval_batch.py):
#   --task-name=stack_cubes        task scene & success check (default: pick_cube)
#   --num-episodes=10              number of episodes (default 10)
#   --duration=20                  length of one episode in seconds (default 20)
#   --seed=1000                    seed of cube positions for reproducible comparison
#   --temporal-ensemble-coeff=0.01 enable ACT temporal ensembling at eval time
#   --no-wrist-cam                 disable wrist camera (front-only ablation)
#   --domain-randomization         enable visual/physical Domain Randomization per reset
#   --device=cpu                   force a device (default: cuda, then mps, then cpu)
#   --display-data                 show the cameras live in Rerun
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CKPT="${1:-$ROOT/outputs/train/act-yam-pick-cube/checkpoints/last/pretrained_model}"
TASK_NAME="${TASK:-pick_cube}"
DEFAULT_DURATION=20
if [ "$TASK_NAME" = "stack_red_3" ] || [ "$TASK_NAME" = "stack_cubes_3" ] || [ "$TASK_NAME" = "adaptive_stack" ]; then
    DEFAULT_DURATION=32
elif [ "$TASK_NAME" = "sort_stack" ]; then
    # 6-cube expert episode lasts ~45 s.
    DEFAULT_DURATION=55
fi
shift $(( $# > 1 ? 1 : $# ))

bash "$ROOT/scripts/0-fetch-model.sh" >/dev/null
cd "$ROOT"

if [ "$(uname)" = "Darwin" ]; then
    export DYLD_FALLBACK_LIBRARY_PATH=/opt/homebrew/opt/ffmpeg@7/lib
fi

# Derive a clean output folder name for both local checkpoints and HF Hub repo IDs.
if [ -d "$CKPT" ] && [ "$(basename "$CKPT")" = "pretrained_model" ]; then
    STEP_DIR="$(dirname "$CKPT")"
    JOB_DIR="$(dirname "$(dirname "$STEP_DIR")")"
    NAME="$(basename "$JOB_DIR")_$(basename "$STEP_DIR")"
else
    NAME="${CKPT//\//__}"
fi
OUT="$ROOT/outputs/eval/$NAME"

exec uv run python -m yam_sim.eval_batch \
    --mode=policy \
    --task-name="$TASK_NAME" \
    --policy-path="$CKPT" \
    --num-episodes=10 \
    --duration="$DEFAULT_DURATION" \
    --seed=1000 \
    --video-dir="$OUT/videos" \
    --results="$OUT/results.json" \
    "$@"
