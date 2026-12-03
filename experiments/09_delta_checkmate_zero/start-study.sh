#!/usr/bin/env bash
# Run on the workstation. The training coordinator runs on Delta.
set -euo pipefail

if (( $# < 3 || $# > 4 )) || [[ ! $2 =~ ^[0-9]+$ || ! $3 =~ ^/[a-zA-Z0-9_./-]+$ ]]; then
    echo "Usage: $0 DELTA_HOST JOB_ID DELTA_ASSETS_DIRECTORY [high-activation]" >&2
    exit 2
fi

host=$1
job=$2
base=$3
preset=${4:-primary}
[[ $preset == primary || $preset == high-activation ]] || exit 2
study="$base/qwen-study"
directory=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
state_dir="${XDG_CACHE_HOME:-$HOME/.cache}/delta-checkmate-study/$job"
mkdir -p "$state_dir"
exec 9>"$state_dir/lock"
flock -n 9 || { echo "A workstation coordinator is already running for job $job." >&2; exit 2; }
export SOLVER_PYTHON="${SOLVER_PYTHON:-${XDG_CACHE_HOME:-$HOME/.cache}/delta-checkmate-solver/bin/python}"
export CHECKMATE_ROOT="${CHECKMATE_ROOT:-${XDG_CACHE_HOME:-$HOME/.cache}/delta-checkmate-upstream}"
"$SOLVER_PYTHON" -c 'import cvxpy, highspy'
[[ -r $CHECKMATE_ROOT/checkmate/core/solvers/cvxpy_solver.py ]]
remote=(ssh -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=20 "$host")
echo "Waiting for Delta allocation $job."
empty=0
while true; do
    if state=$("${remote[@]}" "squeue -h -j $job -o %T"); then
        case "$state" in
            RUNNING) break ;;
            CONFIGURING|PENDING) empty=0 ;;
            "") empty=$((empty + 1)); (( empty < 4 )) || exit 1 ;;
            *) echo "Delta allocation state is $state"; exit 1 ;;
        esac
    fi
    sleep 20
done

# Stage source and config separately from the immutable runtime.
tar -czf - -C "$directory" train.py tensor_checkpoint.py config.sh run-pipeline.sh run-node.sh compare.py summarize_memory_trials.py summarize_network.py \
    stop-run.sh approve-memory-trial.sh approve-capacity.sh summarize_iterations.py | "${remote[@]}" "tar -xzf - -C '$study'"

run_phase() {
    local phase=$1 controller remote_pid remote_log run_dir='' attempt exit_code
    local reported_choice=0 reported_capacity=0
    controller=$("${remote[@]}" bash -s -- "$job" "$base" "$phase" "$preset" <<'REMOTE'
set -euo pipefail
job=$1
base=$2
phase=$3
preset=$4
study="$base/qwen-study"
log=$(mktemp "$study/control-$job-$phase.XXXXXXXX.log")
export CHECKMATE_ATTENTION="kernels-community/flash-attn2@v2"
if [[ -s $study/qwen-runtime-v1.sif ]]; then
    export DELTA_IMAGE="$study/qwen-runtime-v1.sif"
    export DELTA_RUNTIME_BUNDLED=1
else
    export HF_HOME="$base/hf-cache"
    export HF_HUB_OFFLINE=1
    export LOCAL_KERNELS="kernels-community/flash-attn2=$HF_HOME/hub/kernels--kernels-community--flash-attn2/snapshots/db6b51744f0cd7061386442c09df890fc6d9f47e/build/torch212-cxx11-cu130-x86_64-linux"
fi
model="$base/qwen3-4b-base"
results="$study/results"
if [[ $preset == high-activation ]]; then
    model="$base/qwen3-1.7b-base"
    results="$study/high-activation-results"
    export MICROBATCHES=8 SEQUENCE_LENGTH=4096 CHECKMATE_CAPACITY_ONLY=1
    [[ -s $model/model.safetensors ]] || { echo "Optional model is not staged." >&2; exit 2; }
fi
if [[ $phase == smoke ]]; then
    model="$study/smoke-model"
    results="$study/smoke-results"
    export MICROBATCHES=1 SEQUENCE_LENGTH=128 STEPS=2 WARMUP=1 PROFILE_WARMUP=1
    export PROFILE_STEPS=1 PROFILE_SAMPLES=1 RETRIES=0 TRAIN_TIMEOUT=300 POLL_SECONDS=2
    export CHECKMATE_TRACE=0 CHECKMATE_SMOKE=1
    export CHECKMATE_CAPACITY_ONLY=0
    export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET
fi
nohup bash "$study/run-pipeline.sh" "$job" "$model" "$base/fineweb_edu_qwen3_56m.npy" "$results" \
    </dev/null >"$log" 2>&1 &
echo "$! $log"
REMOTE
)
    read -r remote_pid remote_log <<< "$controller"
    echo "Delta $phase coordinator PID $remote_pid. Log $remote_log"
    for (( attempt=0; attempt<12; attempt++ )); do
        run_dir=$("${remote[@]}" "sed -n 's/^Results: //p' '$remote_log' | head -n 1") || true
        if [[ -n $run_dir ]]; then
            break
        fi
        sleep 5
    done
    if [[ -z $run_dir ]]; then
        "${remote[@]}" "tail -40 '$remote_log'" >&2 || true
        return 1
    fi
    printf '%s\n' "$run_dir" > "$state_dir/remote-run-path"
    echo "Results ($phase): $run_dir"
    (
        bash "$directory/run-local-solver.sh" "$host" "$run_dir" "$state_dir/solver" ||
            bash "$directory/run-local-solver.sh" "$host" "$run_dir" "$state_dir/solver"
    ) 9>&- &
    local worker_pid=$!

    while true; do
        if [[ $phase == study && $reported_choice == 0 ]] && \
            "${remote[@]}" "test -s '$run_dir/ready-for-choice'"; then
            echo "Short trials are ready. Which measured memory target should run full-length?"
            "${remote[@]}" "cat '$run_dir/memory-trials.md'"
            reported_choice=1
        fi
        if [[ $reported_capacity == 0 ]] && "${remote[@]}" "test -s '$run_dir/capacity-ready'"; then
            echo "Capacity trials are ready. Which measured follow-up sizes should run full-length?"
            "${remote[@]}" "cat '$run_dir/capacity-summary.txt' '$run_dir/capacity.tsv'"
            reported_capacity=1
        fi
        if exit_code=$("${remote[@]}" "cat '$run_dir/pipeline.exit' 2>/dev/null"); then
            wait "$worker_pid" || true
            echo "Delta $phase exited $exit_code. Results: $run_dir"
            if [[ $phase == smoke && $exit_code == 0 ]]; then
                "${remote[@]}" "cat '$run_dir/summary.tsv'; test \$(awk -F '\t' '\$2 == \"ok\" {count++} END {print count+0}' '$run_dir/summary.tsv') -eq 4"
            else
                return "$exit_code"
            fi
            return
        fi
        if state=$("${remote[@]}" "squeue -h -j $job -o %T") && [[ -z $state ]]; then
            kill "$worker_pid" 2>/dev/null || true
            echo "Delta allocation ended. Partial results: $run_dir" >&2
            return 1
        fi
        sleep 5
    done
}

if [[ ${DELTA_SMOKE:-1} == 1 ]]; then
    run_phase smoke
fi
run_phase study
if [[ $preset == primary ]]; then
    remaining=$("${remote[@]}" "squeue -h -j $job -o %L") || remaining=''
    if [[ $remaining =~ ^([0-9]+):([0-9]{2}):([0-9]{2})$ ]] &&
        (( 3600*10#${BASH_REMATCH[1]} + 60*10#${BASH_REMATCH[2]} + 10#${BASH_REMATCH[3]} >= 300 )); then
        preset=high-activation
        run_phase saturation
    else
        echo "Less than five minutes verified for the 1.7B probes. Skipping the optional phase."
    fi
fi
