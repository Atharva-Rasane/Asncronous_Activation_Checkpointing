#!/bin/bash
set -euo pipefail
b=$1
out=$2
base=$3
run() {
    local dir=$1 deadline=$2 port=$3
    shift 3
    mkdir -p "$dir"
    timeout --kill-after=10s "${deadline}s" srun --jobid=24806277 --exact --immediate=25 -N4 -n4 --ntasks-per-node=1 -c16 --mem=192G --gpus-per-node=4 --gpu-bind=none --kill-on-bad-exit=1 --output="$dir/node-%N.log" --error="$dir/node-%N.err" bash "$b/run-node.sh" "$b/qwen-runtime-v1.sif" "" gpub001 "$port" "$b/train.py" --microbatch 2 --model "$base/qwen3-4b-base" --tokens "$base/fineweb_edu_qwen3_56m.npy" "$@" >"$dir/launcher.log" 2>&1 &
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
profile=$out/zero2-profile-mb2
baseline=$out/zero3-baseline-mb2-trial
run "$profile" 250 42210 --mode profile --stage 2 --output "$profile/profile.json" --warmup 10 --steps 1 --profile-samples 3
[[ ! -e $out/STOP && -s $profile/profile.json ]] || exit 0
run "$baseline" 205 42212 --mode baseline --stage 3 --output "$baseline/metrics.json" --warmup 5 --steps 3
printf 'zero3-baseline-mb2-trial\tok\t0\n' >"$baseline/status.tsv"
