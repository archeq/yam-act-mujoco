#!/usr/bin/env bash
# Record pick-and-place episodes with the scripted IK expert (mink).
#
# Usage:
#   bash scripts/2-record_auto.sh <hf-user>/<dataset-name> [num-episodes] [extra args...]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REPO="${1:?give the dataset repo id, for example my-hf-user/yam-pick-cube-auto}"
EPISODES="${2:-50}"
shift $(( $# > 2 ? 2 : $# ))

bash "$ROOT/scripts/0-fetch-model.sh" >/dev/null
cd "$ROOT"

if [ "$(uname)" = "Darwin" ]; then
    export DYLD_FALLBACK_LIBRARY_PATH=/opt/homebrew/opt/ffmpeg@7/lib
fi

exec uv run python -m yam_sim.record_auto \
    --dataset.repo_id="$REPO" \
    --dataset.root="$ROOT/outputs/datasets/${REPO#*/}" \
    --dataset.no_stamp=true \
    --dataset.push_to_hub=false \
    --dataset.private=true \
    --dataset.num_episodes="$EPISODES" \
    --dataset.single_task="Pick up the red cube and put it on the green disk" \
    --dataset.streaming_encoding=true \
    --dataset.rgb_encoder.vcodec=libsvtav1 \
    "$@"
