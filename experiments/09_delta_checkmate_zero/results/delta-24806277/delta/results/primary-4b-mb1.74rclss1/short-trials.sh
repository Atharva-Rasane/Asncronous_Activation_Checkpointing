#!/usr/bin/env bash
set -euo pipefail
root=$1
base=/scratch/bidb/arasane/checkmate-zero-24806277
b=$base/qwen-study
baseline=$root/zero3-baseline-mb1-trial
export DELTA_RUNTIME_BUNDLED=1 HF_HUB_OFFLINE=1 CHECKMATE_DISABLE_MODEL_MMAP=1 CHECKMATE_STAGE_MODEL_LOCAL=1 CHECKMATE_OFI_DIR="$base/ofi-probe.FcA2yNNz" CHECKMATE_TRACE=0 CHECKMATE_NETWORK=1
for ((i=0;i<80;i++)); do
    [[ ! -e $root/STOP ]] || exit 0
    [[ ! -s $baseline/status.tsv ]] || break
    sleep 3
done
[[ -s $baseline/metrics.json && -s $baseline/status.tsv ]] || { echo "ZeRO-3 trial did not produce metrics."; exit 3; }
port=42250
for target in 0 15 35 60; do
    [[ ! -e $root/STOP ]] || exit 0
    case_name=zero2-optimized-mb1-target-$target-trial
    case_dir=$root/$case_name
    mkdir -p "$case_dir"
    plan=$root/checkmate-mb1-$target/plan.json
    for attempt in 1 2; do
        out=$case_dir/attempt-$attempt
        mkdir -p "$out"
        echo "Starting $case_name attempt $attempt"
        timeout --kill-after=10s 210s srun --jobid=24806277 --exact --immediate=20 -N4 -n4 --ntasks-per-node=1 -c16 --mem=192G --gpus-per-node=4 --gpu-bind=none --kill-on-bad-exit=1 --output="$out/node-%N.log" --error="$out/node-%N.err" bash "$b/run-node.sh" "$b/qwen-runtime-v1.sif" "" gpub001 "$port" "$b/train.py" --mode optimized --stage 2 --microbatch 1 --model "$base/qwen3-4b-base" --tokens "$base/fineweb_edu_qwen3_56m.npy" --output "$out/metrics.json" --warmup 5 --steps 3 --schedule "$plan" >"$out/launcher.log" 2>&1 &
        child=$!
        (
            while kill -0 "$child" 2>/dev/null; do
                if [[ -e $root/STOP ]]; then kill -TERM "$child" 2>/dev/null || true; exit; fi
                sleep 2
            done
        ) &
        watcher=$!
        rc=0
        wait "$child" || rc=$?
        kill "$watcher" 2>/dev/null || true
        wait "$watcher" 2>/dev/null || true
        port=$((port + 1))
        if [[ -e $root/STOP ]]; then exit 0; fi
        if [[ -s $out/metrics.json ]]; then
            ln -s "$out/metrics.json" "$case_dir/metrics.json"
            state=ok
            rc=0
            break
        fi
        state=failed
        if grep -Eiql 'torch.OutOfMemoryError|CUDA out of memory|CUDNN_STATUS_ALLOC_FAILED|oom.kill' "$out"/node-*.err "$out/launcher.log" 2>/dev/null; then
            state=oom
            break
        fi
        if [[ $rc == 124 ]]; then state=timeout; break; fi
    done
    printf '%s\t%s\t%s\n' "$case_name" "$state" "$rc" >"$case_dir/status.tsv"
    echo "$case_name $state"
done
python3 "$b/summarize_memory_trials.py" "$root" --microbatch 1 --targets 0 15 35 60
