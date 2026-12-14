#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIRECTORY=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$SCRIPT_DIRECTORY/../common.sh"

if [[ $# -lt 1 || $# -gt 2 || ( $# -eq 2 && "$2" != "--smoke" ) ]]; then
    echo "Usage: $0 <seed> [--smoke]" >&2
    exit 2
fi

seed="$1"
smoke=false
if [[ "${2:-}" == "--smoke" ]]; then
    smoke=true
fi

fx_launch_experiment \
    candid_seg \
    "$seed" \
    start \
    "$smoke" \
    candidptxSEG \
    200 \
    --batch_size 24
