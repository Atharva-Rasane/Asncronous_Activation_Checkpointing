#!/usr/bin/env bash
set -euo pipefail

if (( $# != 1 )) || [[ ! -r $1/slurm-job.txt || ! -r $1/config.txt ]]; then
    echo "Usage: $0 DELTA_RUN_DIRECTORY" >&2
    exit 2
fi

touch -- "$1/STOP"
echo "Requested stop for $1. Logs, outputs and the allocation are preserved."
