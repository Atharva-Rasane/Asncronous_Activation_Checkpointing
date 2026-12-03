#!/usr/bin/env bash
# Run short trials or an explicitly approved full comparison.
set -euo pipefail

warmup=2
steps=3
if [[ ${1:-} == --approved-full ]]; then
    warmup=5
    steps=30
    shift
fi
if (( $# != 7 )) || [[ ! $1 =~ ^[0-9]+$ || ! $5 =~ ^[1-9][0-9]*$ ]]; then
    echo "Usage: $0 [--approved-full] RUNNING_JOB_ID BUNDLED_SIF MODEL_DIR TOKENS_NPY MICROBATCH APPROVED_CHECKMATE_PLAN NEW_RESULTS_DIR" >&2
    exit 2
fi
job=$1
image=$(realpath -e -- "$2")
model=$(realpath -e -- "$3")
tokens=$(realpath -e -- "$4")
batch=$5
plan=$(realpath -e -- "$6")
results=$(realpath -m -- "$7")
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
shared="$here/../09_delta_checkmate_zero"

info=$(scontrol show job -o "$job")
[[ $info == *" JobState=RUNNING "* && $info == *" NumNodes=4 "* ]] || {
    echo "A running four-node allocation is required." >&2
    exit 2
}
mapfile -t nodes < <(scontrol show hostnames "$(squeue -h -j "$job" -o %N)")
(( ${#nodes[@]} == 4 ))
mkdir -- "$results"
printf '%s\n' "$info" > "$results/slurm-job.txt"
export DELTA_RUNTIME_BUNDLED=1 CHECKMATE_ATTENTION="kernels-community/flash-attn2@v2" CHECKMATE_TRACE=1

status=0
port=$((39000 + 2 * (job % 1000)))
for case in default-zero3 retained-zero3; do
    out="$results/$case"
    mkdir -- "$out"
    cp -- "$plan" "$out/checkmate-plan.json"
    replay_args=()
    if [[ $case == retained-zero3 ]]; then replay_args+=(--prefetch-replay); fi
    if srun --jobid="$job" --exact --immediate=30 --nodes=4 --ntasks=4 --ntasks-per-node=1 \
        --distribution=block --cpus-per-task=16 --mem=192G --gpus-per-node=4 --gpu-bind=none \
        --kill-on-bad-exit=1 --output="$out/node-%N.log" --error="$out/node-%N.err" \
        bash "$shared/run-node.sh" "$image" "" "${nodes[0]}" "$port" \
        "$here/train.py" "${replay_args[@]}" --checkmate-plan "$out/checkmate-plan.json" --model "$model" --tokens "$tokens" \
        --microbatch "$batch" --sequence-length "${SEQUENCE_LENGTH:-4096}" --learning-rate "${LEARNING_RATE:-1e-5}" \
        --warmup "$warmup" --steps "$steps" --output "$out/metrics.json"; then
        echo "$case completed"
    else
        rc=$?
        printf '%s\n' "$rc" > "$out/exit-code"
        status=1
    fi
    port=$((port + 1))
done
exit "$status"
