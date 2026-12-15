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

for pair in \
    "scene.xml:pick_cube.xml" \
    "scene_stack.xml:stack_cubes.xml" \
    "scene_stack3.xml:stack_cubes_3.xml" \
    "scene_stack_red3.xml:stack_red_3.xml" \
    "scene_adaptive_stack.xml:adaptive_stack.xml" \
    "scene_sort_stack.xml:sort_stack.xml"; do
    src="${pair%%:*}"
    dst="${pair##*:}"
    if [ -f "$ROOT/yam_sim/$src" ]; then
        cp "$ROOT/yam_sim/$src" "$MODEL_DIR/$dst"
    fi
done
