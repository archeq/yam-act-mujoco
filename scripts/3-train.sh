#!/usr/bin/env bash
# Train an ACT policy on a dataset (local or Hub).
#
# Usage:
#   bash scripts/3-train.sh <hf-user>/<dataset-name> [job-name] [extra lerobot-train args...]
#
# LeRobot picks the best available device automatically (cuda, mps, or cpu).
# To force one, pass e.g. --policy.device=cpu. To resume an interrupted run:
#   bash scripts/3-train.sh <repo> <job-name> --resume=true \
#       --config_path=outputs/train/<job-name>/checkpoints/last/pretrained_model/train_config.json
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REPO="${1:?give the dataset repo id, for example my-hf-user/yam-pick-cube-auto}"
JOB="${2:-act-yam-pick-cube}"
shift $(( $# > 2 ? 2 : $# ))

cd "$ROOT"
exec uv run lerobot-train \
    --dataset.repo_id="$REPO" \
    --policy.type=act \
    --policy.private=true \
    --policy.push_to_hub=false \
    --output_dir="outputs/train/$JOB" \
    --job_name="$JOB" \
    --batch_size=16 \
    --steps=40000 \
    --save_freq=5000 \
    "$@"
