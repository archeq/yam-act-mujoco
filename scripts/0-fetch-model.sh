#!/usr/bin/env bash
# Download the i2rt_yam model from mujoco_menagerie and copy the task scene.
#
# Usage:
#   bash scripts/0-fetch-model.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MODEL_DIR="$ROOT/assets/menagerie/i2rt_yam"

if [ ! -d "$MODEL_DIR" ]; then
    git clone --depth 1 --filter=blob:none --sparse \
        https://github.com/google-deepmind/mujoco_menagerie.git "$ROOT/assets/menagerie"
    git -C "$ROOT/assets/menagerie" sparse-checkout set i2rt_yam
fi

if [ -f "$ROOT/yam_sim/scene.xml" ]; then
    cp "$ROOT/yam_sim/scene.xml" "$MODEL_DIR/pick_cube.xml"
fi
