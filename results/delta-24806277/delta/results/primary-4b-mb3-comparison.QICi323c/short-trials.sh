#!/usr/bin/env bash
set -euo pipefail
root=$1
base=/scratch/bidb/arasane/checkmate-zero-24806277
b=$base/qwen-study
baseline=$b/results/primary-4b-mb3-zero3-trial.9Y7Ofavs
export DELTA_RUNTIME_BUNDLED=1 HF_HUB_OFFLINE=1 CHECKMATE_DISABLE_MODEL_MMAP=1 CHECKMATE_STAGE_MODEL_LOCAL=1 CHECKMATE_OFI_DIR="$base/ofi-probe.FcA2yNNz" CHECKMATE_TRACE=0 CHECKMATE_NETWORK=1
for ((i=0;i<80;i++)); do
    [[ ! -e $root/STOP ]] || exit 0
    if ! squeue -s -h -j 24806277 -o '%i' | grep -Fxq 24806277.11; then break; fi
    sleep 3
done
case_name=zero3-baseline-mb3-trial
mkdir -p "$root/$case_name"
if [[ ! -s $baseline/metrics.json ]]; then
    printf '%s\tfailed\t1\n' "$case_name" >"$root/$case_name/status.tsv"
    echo "ZeRO-3 produced no metrics. Review its original trial logs."
    exit 3
fi
ln -s "$baseline/metrics.json" "$root/$case_name/metrics.json"
printf '%s\tok\t0\n' "$case_name" >"$root/$case_name/status.tsv"
port=42200
for target in 0 35 70 100; do
    [[ ! -e $root/STOP ]] || exit 0
    case_name=zero2-optimized-mb3-target-$target-trial
    case_dir=$root/$case_name
    mkdir -p "$case_dir"
    plan=$root/checkmate-mb3-$target/plan.json
    for attempt in 1 2; do
        out=$case_dir/attempt-$attempt
        mkdir -p "$out"
        echo "Starting $case_name attempt $attempt"
        timeout --kill-after=10s 210s srun --jobid=24806277 --exact --immediate=20 -N4 -n4 --ntasks-per-node=1 -c16 --mem=192G --gpus-per-node=4 --gpu-bind=none --kill-on-bad-exit=1 --output="$out/node-%N.log" --error="$out/node-%N.err" bash "$b/run-node.sh" "$b/qwen-runtime-v1.sif" "" gpub001 "$port" "$b/train.py" --mode optimized --stage 2 --microbatch 3 --model "$base/qwen3-4b-base" --tokens "$base/fineweb_edu_qwen3_56m.npy" --output "$out/metrics.json" --warmup 5 --steps 3 --schedule "$plan" >"$out/launcher.log" 2>&1 &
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
python3 "$b/summarize_memory_trials.py" "$root" --output "$root/memory-trials.md"
