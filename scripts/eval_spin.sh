#!/usr/bin/env bash
source "$(dirname -- "$0")/spin_common.sh"
exec ego2hand infer --task in_hand.spin --scene "$cube_scene" --backend native --record "${robot_args[@]}" "$@"
