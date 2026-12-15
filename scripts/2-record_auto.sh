#!/usr/bin/env bash
# Record episodes with the scripted 6-DoF IK expert (mink).
#
# Usage:
#   bash scripts/2-record_auto.sh <hf-user>/<dataset-name> [num-episodes] [extra args...]
#
# Select task via TASK env var (pick_cube | stack_cubes | stack_cubes_3 | stack_red_3 | adaptive_stack | sort_stack), e.g.:
#   TASK=adaptive_stack bash scripts/2-record_auto.sh <hf-user>/yam-adaptive-stack 300 --dataset.push_to_hub=true
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REPO="${1:?give the dataset repo id, for example my-hf-user/yam-pick-cube-auto}"
EPISODES="${2:-50}"
TASK_NAME="${TASK:-pick_cube}"
shift $(( $# > 2 ? 2 : $# ))

case "$TASK_NAME" in
    pick_cube)
        SINGLE_TASK="Pick up the red cube and put it on the green disk"
        ;;
    stack_cubes)
        SINGLE_TASK="Pick up the red cube and stack it on top of the blue cube"
        ;;
    stack_cubes_3)
        SINGLE_TASK="Stack the red cube on the blue cube, then stack the yellow cube on the red cube"
        ;;
    stack_red_3)
        SINGLE_TASK="Stack all three red cubes into a tower on the red disk"
        ;;
    adaptive_stack)
        SINGLE_TASK="Stack all red cubes into a tower on the red disk if present, otherwise stack them onto each other"
        ;;
    sort_stack)
        SINGLE_TASK="Sort the red and green cubes and stack them into two towers on the matching colored disks"
        ;;
    *)
        echo "Unknown TASK=$TASK_NAME (use pick_cube, stack_cubes, stack_cubes_3, stack_red_3, adaptive_stack, or sort_stack)" >&2
        exit 1
        ;;
esac

bash "$ROOT/scripts/0-fetch-model.sh" >/dev/null
cd "$ROOT"

if [ "$(uname)" = "Darwin" ]; then
    export DYLD_FALLBACK_LIBRARY_PATH=/opt/homebrew/opt/ffmpeg@7/lib
fi

exec uv run python -m yam_sim.record_auto \
    --task_name="$TASK_NAME" \
    --dataset.repo_id="$REPO" \
    --dataset.root="$ROOT/outputs/datasets/${REPO#*/}" \
    --dataset.no_stamp=true \
    --dataset.push_to_hub=false \
    --dataset.private=true \
    --dataset.num_episodes="$EPISODES" \
    --dataset.single_task="$SINGLE_TASK" \
    --dataset.streaming_encoding=true \
    --dataset.rgb_encoder.vcodec=libsvtav1 \
    "$@"
