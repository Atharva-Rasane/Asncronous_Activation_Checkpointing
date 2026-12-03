#!/bin/bash
set -euo pipefail
b=$1
out=$2
base=$3
run() {
    local dir=$1 deadline=$2 port=$3
    shift 3
    mkdir -p "$dir"
    timeout --kill-after=10s "${deadline}s" srun --jobid=24806277 --exact --immediate=25 -N4 -n4 --ntasks-per-node=1 -c16 --mem=192G --gpus-per-node=4 --gpu-bind=none --kill-on-bad-exit=1 --output="$dir/node-%N.log" --error="$dir/node-%N.err" bash "$b/run-node.sh" "$b/qwen-runtime-v1.sif" "" gpub001 "$port" "$b/train.py" --microbatch 1 --model "$base/qwen3-4b-base" --tokens "$base/fineweb_edu_qwen3_56m.npy" "$@" >"$dir/launcher.log" 2>&1 &
    local child=$!
    (
        while kill -0 "$child" 2>/dev/null; do
            if [[ -e $out/STOP ]]; then kill -TERM "$child" 2>/dev/null || true; exit; fi
            sleep 2
        done
    ) &
    local watcher=$! rc=0
    wait "$child" || rc=$?
    kill "$watcher" 2>/dev/null || true
    wait "$watcher" 2>/dev/null || true
    return "$rc"
}
target=${4:?Pass the explicitly approved target}
case_dir=$out/zero2-optimized-mb1-target-$target-trial
plan=$out/checkmate-mb1-$target/plan.json
[[ -s $case_dir/metrics.json && -s $out/zero3-baseline-mb1-trial/metrics.json && -s $plan ]] || exit 4
python3 - "$case_dir/metrics.json" "$out/zero3-baseline-mb1-trial/metrics.json" <<'CHECK'
import json
import sys
key = 'peak_allocated_bytes_per_rank'
optimized, baseline = [json.load(open(name)) for name in sys.argv[1:]]
assert optimized[key] < baseline[key], 'approved trial must use less allocated GPU memory than ZeRO-3'
CHECK
[[ ! -e $out/STOP ]] || exit 0
for mode in baseline optimized; do
    case_args=()
    if [[ $mode == baseline ]]; then
        stage=3
        port=42300
        dir=$out/zero3-baseline-mb1-main
    else
        stage=2
        port=42302
        dir=$out/zero2-optimized-mb1-target-$target-main
        case_args=(--schedule "$plan")
    fi
    for attempt in 1 2; do
        [[ ! -e $out/STOP ]] || exit 0
        attempt_dir=$dir/attempt-$attempt
        if run "$attempt_dir" 650 "$port" --mode "$mode" --stage "$stage" --output "$attempt_dir/metrics.json" --warmup 5 --steps 30 "${case_args[@]}"; then
            ln -s "$attempt_dir/metrics.json" "$dir/metrics.json"
            break
        fi
        port=$((port + 1))
        if grep -Eqi 'torch.OutOfMemoryError|CUDA out of memory' "$attempt_dir"/node-*.err; then exit 5; fi
    done
    [[ -s $dir/metrics.json ]] || exit 6
done
