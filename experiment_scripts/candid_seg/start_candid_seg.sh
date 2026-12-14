#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIRECTORY=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$SCRIPT_DIRECTORY/../common.sh"

fx_start_arguments "$0" "$@"

fx_launch_experiment \
    candid_seg \
    "$seed" \
    start \
    "$smoke" \
    "$eval_split" \
    candidptxSEG \
    200 \
    --batch_size 24
