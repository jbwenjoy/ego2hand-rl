#!/usr/bin/env bash
source "$(dirname -- "$0")/spin_common.sh"
exec ego2hand train --config "$spin_recipe" "${robot_args[@]}" "$@"
