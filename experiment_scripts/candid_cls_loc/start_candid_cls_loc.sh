#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIRECTORY=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$SCRIPT_DIRECTORY/../common.sh"

fx_start_arguments "$0" "$@"

fx_launch_experiment \
    candid_cls_loc \
    "$seed" \
    start \
    "$smoke" \
    "$eval_split" \
    candidptxCLS,candidptxLOC \
    200 \
    --batch_size 4 --batch_size_cls 24 --batch_size_seg 24
