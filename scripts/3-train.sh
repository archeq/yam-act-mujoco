#!/usr/bin/env bash
# Train an ACT policy on a dataset (local or Hub).
#
# Usage:
#   bash scripts/3-train.sh <hf-user>/<dataset-name> [job-name] [extra lerobot-train args...]
#
# Defaults to CUDA (for NVIDIA GPU). Pass --policy.device=cpu or mps if needed.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REPO="${1:?give the dataset repo id, for example my-hf-user/yam-pick-cube-auto}"
JOB="${2:-act-yam-pick-cube}"
shift $(( $# > 2 ? 2 : $# ))

cd "$ROOT"
exec uv run lerobot-train \
    --dataset.repo_id="$REPO" \
    --policy.type=act \
    --policy.device=cuda \
    --policy.private=true \
    --policy.push_to_hub=false \
    --output_dir="outputs/train/$JOB" \
    --job_name="$JOB" \
    --batch_size=16 \
    --steps=40000 \
    --save_freq=5000 \
    "$@"
