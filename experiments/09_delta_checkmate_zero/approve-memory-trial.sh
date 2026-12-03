#!/usr/bin/env bash
# Run only after the user explicitly chooses a measured target for this run.
set -euo pipefail

if (( $# != 2 )) || [[ ! $2 =~ ^[0-9]+$ ]]; then
    echo "Usage: $0 DELTA_RUN_DIRECTORY TARGET_LABEL" >&2
    exit 2
fi
run_dir=$1
label=$2
if [[ ! -s $run_dir/ready-for-choice || -e $run_dir/STOP || -e $run_dir/pipeline.exit ]] ||
    ! grep -Fxq -- "$label" < <(tail -n +2 -- "$run_dir/ready-for-choice"); then
    echo "The target is not an available measured choice for this run." >&2
    exit 2
fi
temporary=$(mktemp "$run_dir/.choice.XXXXXXXX")
trap 'rm -f -- "$temporary"' EXIT
printf '%s\n' "$label" > "$temporary"
if ! ln -- "$temporary" "$run_dir/choice"; then
    echo "This run already has a choice." >&2
    exit 2
fi
echo "Approved target $label for $run_dir."
