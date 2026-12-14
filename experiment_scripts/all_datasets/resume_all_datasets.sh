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
    all_datasets \
    "$seed" \
    resume \
    false \
    "" \
    chexpertCLS,nihchestxray14CLS,vindrcxrCLS,nihshenzenCLS,mimic2CLS,tbx11kCLS,tbx11kLOC,node21CLS,node21LOC,candidptxCLS,candidptxLOC,candidptxSEG,rsnapneumoniaCLS,rsnapneumoniaLOC,chestxdetCLS,chestxdetLOC,chestxdetSEG,siimacrCLS,siimacrLOC,siimacrSEG \
    2000 \
    --batch_size 4 --batch_size_cls 24 --batch_size_seg 24
