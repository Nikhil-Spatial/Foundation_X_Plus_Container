#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIRECTORY=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$SCRIPT_DIRECTORY/../common.sh"

if [[ $# -ne 1 ]]; then
    echo "Usage: $0 <seed>" >&2
    exit 2
fi

seed="$1"
smoke=false

fx_launch_experiment \
    candid_cls_loc_seg \
    "$seed" \
    resume \
    "$smoke" \
    candidptxCLS,candidptxLOC,candidptxSEG \
    300 \
    --batch_size 4 --batch_size_cls 24 --batch_size_seg 24
