#!/usr/bin/env bash
# Run after the user explicitly approves the measured follow-up sizes.
set -euo pipefail

if (( $# != 3 )) || [[ ! $2 =~ ^[0-9]+$ || ! $3 =~ ^[0-9]+$ ]]; then
    echo "Usage: $0 RUN_DIRECTORY ZERO3_MICROBATCH ZERO2_MICROBATCH" >&2
    exit 2
fi
run_dir=$1
choice="$2 $3"
if [[ ! -s $run_dir/capacity-ready || -e $run_dir/STOP || -e $run_dir/pipeline.exit ]] ||
    [[ $(<"$run_dir/capacity-ready") != "$choice" ]]; then
    echo "Those sizes do not match the measured follow-up for this run." >&2
    exit 2
fi
temporary=$(mktemp "$run_dir/.capacity-choice.XXXXXXXX")
trap 'rm -f -- "$temporary"' EXIT
printf '%s\n' "$choice" > "$temporary"
ln -- "$temporary" "$run_dir/capacity-choice"
