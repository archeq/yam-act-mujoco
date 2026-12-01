#!/usr/bin/env bash
# Teleoperate the simulated YAM with the keyboard and record a LeRobot dataset.
#
# Usage:
#   bash scripts/2-record.sh <hf-user>/<dataset-name> [num-episodes] [extra lerobot-record args...]
#
# Arm keys (global listener):
#   a / d   joint1 (base yaw)
#   w / s   joint2 (shoulder pitch)
#   e / c   joint3 (elbow pitch)
#   t / g   joint4 (wrist pitch)
#   f / h   joint5 (wrist yaw/roll)
#   y / u   joint6 (tool roll)
#   o / p   gripper open / close
#   x       reset arm and randomize cube position
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REPO="${1:?give the dataset repo id, for example my-hf-user/yam-pick-cube}"
EPISODES="${2:-10}"
shift $(( $# > 2 ? 2 : $# ))

bash "$ROOT/scripts/0-fetch-model.sh" >/dev/null
cd "$ROOT"

if [ "$(uname)" = "Darwin" ]; then
    export DYLD_FALLBACK_LIBRARY_PATH=/opt/homebrew/opt/ffmpeg@7/lib
fi

exec uv run lerobot-record \
    --robot.type=yam_sim \
    --robot.discover_packages_path=yam_sim \
    --teleop.type=yam_keyboard \
    --dataset.repo_id="$REPO" \
    --dataset.root="$ROOT/outputs/datasets/${REPO#*/}" \
    --dataset.no_stamp=true \
    --dataset.push_to_hub=false \
    --dataset.private=true \
    --dataset.num_episodes="$EPISODES" \
    --dataset.episode_time_s=200 \
    --dataset.reset_time_s=10 \
    --dataset.single_task="Pick up the red cube and put it on the green disk" \
    --dataset.streaming_encoding=true \
    --dataset.rgb_encoder.vcodec=h264 \
    --display_data=true \
    "$@"
