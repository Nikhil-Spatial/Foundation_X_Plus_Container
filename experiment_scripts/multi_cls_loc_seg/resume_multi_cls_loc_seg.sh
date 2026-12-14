#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIRECTORY=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$SCRIPT_DIRECTORY/../common.sh"

if [[ $# -ne 1 ]]; then
    echo "Usage: $0 <seed>" >&2
    exit 2
fi

seed="$1"

fx_launch_experiment \
    multi_cls_loc_seg \
    "$seed" \
    resume \
    false \
    "" \
    candidptxCLS,candidptxLOC,candidptxSEG,rsnapneumoniaCLS,rsnapneumoniaLOC,chestxdetCLS,chestxdetLOC,chestxdetSEG,siimacrCLS,siimacrLOC,siimacrSEG \
    1100 \
    --batch_size 4 --batch_size_cls 24 --batch_size_seg 24
