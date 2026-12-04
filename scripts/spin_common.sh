#!/usr/bin/env bash
# Common recipe paths for the standalone Wuji Hand 2 cube.
set -euo pipefail
repo="$(cd -- "$(dirname -- "$BASH_SOURCE")/.." && pwd)"
spin_recipe="$repo/configs/in_hand/spin_ppo.toml"
cube_scene="$repo/configs/in_hand/wuji_hand2_cube.toml"
robot_args=()
if [[ -n "${WUJI_HAND2_MJCF:-}" ]]; then
  robot_args=(--robot-model "$WUJI_HAND2_MJCF")
fi
