#!/usr/bin/env bash
set -euo pipefail

if (( $# < 3 || $# > 4 )); then
    echo "Usage: $0 JOB_ID MODEL_PATH TOKENS_PATH [RESULTS_PARENT]" >&2
    exit 2
fi

job_id=$1
[[ $job_id =~ ^[0-9]+$ ]] || { echo "Invalid Slurm job ID: $job_id" >&2; exit 2; }
experiment_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$experiment_dir/config.sh"
read -r -a batches <<< "$MICROBATCHES"
read -r -a targets <<< "$CACHE_TARGETS"
trial_steps=$TRIAL_STEPS
trial_warmup=$TRIAL_WARMUP
if [[ ${CHECKMATE_SMOKE:-0} == 1 ]]; then
    targets=(100)
    trial_steps=$STEPS
    trial_warmup=$WARMUP
fi
model=$(realpath -e -- "$2")
tokens=$(realpath -e -- "$3")
results_parent=${4:-"$experiment_dir/results"}
image=${DELTA_IMAGE:-"/work/nvme/bicu/$USER/pccheck-phase1-shared/runtime/actuary-baselines-git-ready.sif"}
deps=${DELTA_DEPS:-"$experiment_dir/deps"}

[[ -r $image && -r $experiment_dir/train.py ]] && \
    [[ ${DELTA_RUNTIME_BUNDLED:-0} == 1 || -d $deps ]] || {
    echo "Require a readable DELTA_IMAGE, DELTA_DEPS directory, and trainer." >&2
    exit 2
}
for value in "$PROFILE_TIMEOUT" "$TRAIN_TIMEOUT" "$SOLVER_WAIT_TIMEOUT" "$POLL_SECONDS"; do
    [[ $value =~ ^[1-9][0-9]*$ ]] || { echo "Timeouts and polling must be positive seconds." >&2; exit 2; }
done
[[ $RETRIES =~ ^(0|[1-9][0-9]*)$ ]] || { echo "RETRIES must be a nonnegative integer." >&2; exit 2; }
declare -A seen=()
for batch in "${batches[@]}"; do
    [[ $batch =~ ^[1-9][0-9]*$ && ! -v seen[$batch] ]] || {
        echo "MICROBATCHES must contain unique positive integers." >&2
        exit 2
    }
    seen[$batch]=1
done
(( ${#batches[@]} > 0 )) || { echo "MICROBATCHES is empty." >&2; exit 2; }

previous_target=101
for target in "${targets[@]}"; do
    [[ $target =~ ^(0|[1-9][0-9]{0,2})$ ]] && (( target < previous_target )) || {
        echo "CACHE_TARGETS must contain unique decreasing percentages between 0 and 100." >&2
        exit 2
    }
    previous_target=$target
done
(( ${#targets[@]} > 0 )) || { echo "CACHE_TARGETS is empty." >&2; exit 2; }

job_info=$(scontrol show job -o "$job_id")
[[ $job_info == *" JobState=RUNNING "* && $job_info == *" NumNodes=4 "* ]] || {
    echo "Job $job_id must be running with four nodes." >&2
    exit 2
}
node_list=$(squeue --noheader --jobs="$job_id" --format='%N')
mapfile -t nodes < <(scontrol show hostnames "$node_list")
(( ${#nodes[@]} == 4 )) || { echo "Expected four allocated nodes." >&2; exit 2; }
master_addr=${nodes[0]}
base_port=$((20000 + 32 * (10#$job_id % 1000)))
launch_index=0

mkdir -p -- "$results_parent"
results_parent=$(cd -- "$results_parent" && pwd)
run_dir=$(mktemp -d "$results_parent/job-$job_id-pipeline.XXXXXXXX")
printf '%s\n' "$job_info" > "$run_dir/slurm-job.txt"
cp -- "$experiment_dir/config.sh" "$run_dir/config.sh"
if [[ -r ${tokens%.*}.json ]]; then
    cp -- "${tokens%.*}.json" "$run_dir/data-provenance.json"
fi
for key in model tokens image deps MICROBATCHES SEQUENCE_LENGTH LEARNING_RATE MEMORY_MARGIN_GIB \
    STEPS WARMUP PROFILE_STEPS PROFILE_WARMUP PROFILE_SAMPLES RETRIES PROFILE_TIMEOUT TRAIN_TIMEOUT \
    SOLVER_TIMEOUT SOLVER_WAIT_TIMEOUT SOLVER_POLL_TIMEOUT POLL_SECONDS GPU_STEP_MEMORY \
    CHECKMATE_ATTENTION DELTA_RUNTIME_BUNDLED CACHE_TARGETS TRIAL_STEPS TRIAL_WARMUP; do
    [[ -v $key ]] || continue
    printf '%s=%q\n' "$key" "${!key}"
done > "$run_dir/config.txt"
printf '%s\n' "${batches[@]}" > "$run_dir/microbatches.txt"
echo "Results: $run_dir"

record() {
    local case_dir=$1 state=$2 exit_code=$3
    printf '%s\t%s\t%s\n' "${case_dir##*/}" "$state" "$exit_code" > "$case_dir/.status.tmp"
    mv -- "$case_dir/.status.tmp" "$case_dir/status.tsv"
    echo "${case_dir##*/}: $state (exit $exit_code)"
}

active_pid=''
watch_pid=''
finalize() {
    local rc=$?
    trap - EXIT INT TERM HUP
    if [[ -n $watch_pid ]]; then
        kill "$watch_pid" 2>/dev/null || true
        wait "$watch_pid" 2>/dev/null || true
    fi
    if [[ -n $active_pid ]]; then
        kill -TERM "$active_pid" 2>/dev/null || true
        wait "$active_pid" 2>/dev/null || true
    fi
    {
        printf 'case\tstatus\texit_code\n'
        find "$run_dir" -mindepth 2 -maxdepth 2 -name status.tsv -print0 | \
            sort -z | xargs -0r cat
    } > "$run_dir/summary.tsv"
    if [[ -r $experiment_dir/compare.py ]]; then
        python3 "$experiment_dir/compare.py" "$run_dir" > "$run_dir/comparison.log" 2>&1 || \
            echo "Comparison generation failed. See $run_dir/comparison.log." >&2
    fi
    printf '%s\n' "$rc" > "$run_dir/pipeline.exit"
    echo "Summary: $run_dir/summary.tsv"
}
trap finalize EXIT
trap 'touch -- "$run_dir/STOP"; exit 130' INT
trap 'touch -- "$run_dir/STOP"; exit 143' TERM HUP

check_stop() {
    if [[ -e $run_dir/STOP ]]; then
        echo "Manual stop requested. Preserved results in $run_dir."
        exit 130
    fi
}

stop_watcher() {
    while kill -0 "$1" 2>/dev/null; do
        if [[ -e $run_dir/STOP ]]; then
            kill -TERM "$1" 2>/dev/null || true
            return
        fi
        sleep "$POLL_SECONDS"
    done
}

run_gpu() {
    local mode=$1 stage=$2 microbatch=$3 case_timeout=$4 case_steps=$5 case_warmup=$6
    shift 6
    local case_dir="$run_dir/zero$stage-$mode-mb$microbatch${case_suffix:-}"
    local output=metrics.json
    local attempt attempt_dir rc state port
    [[ $mode != profile ]] || output=profile.json

    check_stop
    mkdir -- "$case_dir"
    for ((attempt=1; attempt<=RETRIES+1; attempt++)); do
        check_stop
        attempt_dir="$case_dir/attempt-$attempt"
        mkdir -- "$attempt_dir"
        port=$((base_port + launch_index))
        launch_index=$((launch_index + 1))
        echo "Starting ${case_dir##*/} attempt $attempt at step zero."
        timeout --kill-after=20s "${case_timeout}s" \
            srun --jobid="$job_id" --exact --immediate=30 --nodes=4 --ntasks=4 --ntasks-per-node=1 \
            --distribution=block --cpus-per-task=16 --mem="$GPU_STEP_MEMORY" --gpus-per-node=4 --gpu-bind=none \
            --kill-on-bad-exit=1 --export=ALL \
            --output="$attempt_dir/node-%N.log" --error="$attempt_dir/node-%N.err" \
            bash "$experiment_dir/run-node.sh" "$image" "$deps" "$master_addr" "$port" \
            "$experiment_dir/train.py" --mode "$mode" --stage "$stage" --microbatch "$microbatch" \
            --model "$model" --tokens "$tokens" --output "$attempt_dir/$output" \
            --steps "$case_steps" --warmup "$case_warmup" --sequence-length "$SEQUENCE_LENGTH" \
            --learning-rate "$LEARNING_RATE" --memory-margin-gib "$MEMORY_MARGIN_GIB" \
            --profile-samples "$PROFILE_SAMPLES" \
            "$@" > "$attempt_dir/launcher.log" 2>&1 &
        active_pid=$!
        stop_watcher "$active_pid" &
        watch_pid=$!
        rc=0
        wait "$active_pid" || rc=$?
        active_pid=''
        kill "$watch_pid" 2>/dev/null || true
        wait "$watch_pid" 2>/dev/null || true
        watch_pid=''

        if [[ -e $run_dir/STOP ]]; then
            state=stopped
        elif (( rc == 0 )) && [[ -s $attempt_dir/$output ]]; then
            state=ok
        elif grep -Eiq 'out.of.memory|CUDNN_STATUS_ALLOC_FAILED|OOM Kill' \
            "$attempt_dir/launcher.log" "$attempt_dir"/node-*.{log,err} 2>/dev/null; then
            state=oom
        elif (( rc == 124 || rc == 137 )); then
            state=timeout
        elif (( rc == 0 )); then
            state=missing_output
        else
            state=failed
        fi
        record "$attempt_dir" "$state" "$rc"
        case "$state" in
            ok)
                cp -- "$attempt_dir/$output" "$case_dir/$output"
                break
                ;;
            oom|stopped)
                break
                ;;
        esac
    done
    record "$case_dir" "$state" "$rc"
    check_stop
}

case_ok() {
    grep -Fq $'\tok\t' "$run_dir/$1/status.tsv"
}

case_oom() {
    grep -Fq $'\toom\t' "$run_dir/$1/status.tsv"
}

remaining_seconds() {
    local remaining
    remaining=$(squeue -h -j "$job_id" -o %L) || return 1
    [[ $remaining =~ ^([0-9]+):([0-9]{2}):([0-9]{2})$ ]] || return 1
    printf '%s\n' "$((3600*10#${BASH_REMATCH[1]} + 60*10#${BASH_REMATCH[2]} + 10#${BASH_REMATCH[3]}))"
}

record_capacity() {
    local stage=$1 batch=$2 status=$3 metrics=$4 peak='' throughput=''
    if [[ $status == ok ]]; then
        read -r peak throughput < <(python3 -c 'import json,sys; m=json.load(open(sys.argv[1])); print(m["peak_allocated_bytes_per_rank"], m["tokens_per_second"])' "$metrics")
    fi
    printf '%s\t%s\t%s\t%s\t%s\n' "$stage" "$batch" "$status" "$peak" "$throughput" >> "$run_dir/capacity.tsv"
}

capacity_followup() {
    local matched=$1 max3=$2 max2=$3 remaining stage batch mode
    local expected=0
    (( max3 > matched )) && expected=$max3
    local batch3=$expected batch2=0
    (( max2 > matched )) && batch2=$max2
    (( batch3 || batch2 )) || return 0
    printf '%s %s\n' "$batch3" "$batch2" > "$run_dir/.capacity-ready.tmp"
    mv -- "$run_dir/.capacity-ready.tmp" "$run_dir/capacity-ready"
    echo "Waiting for explicit capacity follow-up approval in $run_dir/capacity-choice."
    while [[ ! -s $run_dir/capacity-choice || $(<"$run_dir/capacity-choice") != "$batch3 $batch2" ]]; do
        check_stop
        if ! remaining_seconds >/dev/null; then return 0; fi
        sleep "$POLL_SECONDS"
    done
    check_stop
    for stage in 3 2; do
        local -a plan_args=()
        if (( stage == 3 )); then
            batch=$batch3
            mode=baseline
        else
            batch=$batch2
            mode=optimized
            plan_args=(--schedule "$run_dir/checkmate-mb$batch-101/plan.json")
        fi
        (( batch )) || continue
        remaining=$(remaining_seconds) || return 0
        local estimate
        estimate=$(python3 - "$run_dir/zero$stage-$mode-mb$batch-capacity/metrics.json" "$STEPS" "$WARMUP" <<'PYTHON'
import json, math, sys
with open(sys.argv[1]) as handle:
    trial = json.load(handle)
step_seconds = trial["seconds"] / trial["steps"]
print(math.ceil(60 + 1.25 * step_seconds * (int(sys.argv[2]) + int(sys.argv[3]))))
PYTHON
        )
        if (( remaining < estimate )); then
            echo "Skipping ZeRO-$stage capacity follow-up: ${remaining}s left, ${estimate}s estimated."
            continue
        fi
        CHECKMATE_NETWORK=1 case_suffix=-capacity-full run_gpu "$mode" "$stage" "$batch" \
            "$TRAIN_TIMEOUT" "$STEPS" "$WARMUP" "${plan_args[@]}"
    done
}

capacity_probe() {
    local stage=$1 batch=$2 cap requests plan_dir deadline
    if (( stage == 3 )); then
        CHECKMATE_TRACE=0 case_suffix=-capacity run_gpu baseline 3 "$batch" 90 2 1
        status=$(cut -f2 "$run_dir/zero3-baseline-mb$batch-capacity/status.tsv")
        record_capacity 3 "$batch" "$status" "$run_dir/zero3-baseline-mb$batch-capacity/metrics.json"
        return
    fi
    CHECKMATE_TRACE=0 case_suffix=-capacity run_gpu profile 2 "$batch" 90 1 2
    status=$(cut -f2 "$run_dir/zero2-profile-mb$batch-capacity/status.tsv")
    if [[ $status == ok ]]; then
        cap=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["activation_budget_bytes"])' \
            "$run_dir/zero2-profile-mb$batch-capacity/profile.json")
        requests="$run_dir/solver-cases.tsv"
        { if [[ -f $requests ]]; then cat "$requests"; fi; printf '%s\t101\t%s\n' "$batch" "$cap"; } > "$requests.tmp"
        mv -- "$requests.tmp" "$requests"
        plan_dir="$run_dir/checkmate-mb$batch-101"
        deadline=$((SECONDS + 45))
        while [[ ! -s $plan_dir/status.tsv ]] && (( SECONDS < deadline )); do
            check_stop
            sleep "$POLL_SECONDS"
        done
        if [[ -s $plan_dir/plan.json ]] && case_ok "checkmate-mb$batch-101"; then
            CHECKMATE_TRACE=0 case_suffix=-capacity run_gpu optimized 2 "$batch" 90 2 1 \
                --schedule "$plan_dir/plan.json"
            status=$(cut -f2 "$run_dir/zero2-optimized-mb$batch-capacity/status.tsv")
        else
            status=plan_unavailable
        fi
    fi
    record_capacity 2 "$batch" "$status" "$run_dir/zero2-optimized-mb$batch-capacity/metrics.json"
}

capacity_sweep() {
    local matched=$1 stage batch remaining status direction
    local first=${2:-$((matched+1))}
    local max_batch
    max_batch=$(python3 - "$tokens" "$STEPS" "$WARMUP" "$SEQUENCE_LENGTH" <<'PYTHON'
import ast, struct, sys
with open(sys.argv[1], "rb") as f:
    magic = f.read(8)
    if magic[:6] != b"\x93NUMPY" or magic[6] not in (1, 2, 3):
        raise SystemExit("Expected a NumPy token array")
    size, = struct.unpack("<H" if magic[6] == 1 else "<I", f.read(2 if magic[6] == 1 else 4))
    count, = ast.literal_eval(f.read(size).decode("latin1"))["shape"]
print(count // (16 * int(sys.argv[4]) * (int(sys.argv[2]) + int(sys.argv[3]))))
PYTHON
    )
    local -A best=([3]=$matched [2]=$matched) next=([3]=$first [2]=$first) directions=([3]=1 [2]=1)
    printf 'stage\tmicrobatch\tstatus\tpeak_allocated_bytes_per_gpu\ttokens_per_second\n' > "$run_dir/capacity.tsv"
    while (( next[3] || next[2] )); do
        for stage in 3 2; do
            batch=${next[$stage]}
            (( batch )) || continue
            remaining=$(remaining_seconds) || remaining=0
            if (( remaining < 300 || batch > max_batch )); then
                next[$stage]=0
                continue
            fi
            check_stop
            capacity_probe "$stage" "$batch"
            direction=${directions[$stage]}
            if [[ $status == ok ]]; then
                best[$stage]=$batch
                if (( direction < 0 )); then next[$stage]=0; else next[$stage]=$((batch+1)); fi
            elif [[ $status == oom ]] && (( matched == 0 && best[$stage] == 0 )); then
                directions[$stage]=-1
                next[$stage]=$((batch-1))
            else
                next[$stage]=0
            fi
        done
    done
    printf 'Largest verified microbatch per GPU: ZeRO-3 %s, ZeRO-2 %s\n' "${best[3]}" "${best[2]}" \
        | tee "$run_dir/capacity-summary.txt"
    if (( matched == 0 && best[3] == 0 && best[2] == 0 )); then
        echo "No high-activation microbatch was verified."
    fi
    capacity_followup "$matched" "${best[3]}" "${best[2]}"
}

if [[ ${CHECKMATE_CAPACITY_ONLY:-0} == 1 ]]; then
    capacity_sweep 0 "${batches[0]}"
    exit 0
fi

for microbatch in "${batches[@]}"; do
    baseline_case="zero3-baseline-mb$microbatch-trial"
    CHECKMATE_TRACE=0 case_suffix=-trial run_gpu baseline 3 "$microbatch" \
        "$PROFILE_TIMEOUT" "$trial_steps" "$trial_warmup"
    if ! case_ok "$baseline_case"; then
        case_oom "$baseline_case" || exit 1
        mkdir -- "$run_dir/zero2-profile-mb$microbatch"
        record "$run_dir/zero2-profile-mb$microbatch" skipped_baseline_oom 0
        continue
    fi

    run_gpu profile 2 "$microbatch" "$PROFILE_TIMEOUT" "$PROFILE_STEPS" "$PROFILE_WARMUP"
    if ! case_ok "zero2-profile-mb$microbatch"; then
        case_oom "zero2-profile-mb$microbatch" || exit 1
        continue
    fi
    profile="$run_dir/zero2-profile-mb$microbatch/profile.json"
    baseline_metrics="$run_dir/$baseline_case/metrics.json"
    read -r headroom baseline_peak < <(python3 - "$profile" "$baseline_metrics" "$MEMORY_MARGIN_GIB" \
        "${CHECKMATE_SMOKE:-0}" <<'PYTHON'
import json
import sys

with open(sys.argv[1]) as source:
    profile = json.load(source)
with open(sys.argv[2]) as source:
    baseline = json.load(source)
headroom = profile["activation_budget_bytes"]
baseline_peak = baseline["peak_allocated_bytes_per_rank"]
if sys.argv[4] != "1":
    profile_peak = profile["peak_allocated_bytes_per_rank"]
    margin = int(float(sys.argv[3]) * 1024**3)
    headroom = min(headroom, max(0, baseline_peak - profile_peak - margin))
print(headroom, baseline_peak)
PYTHON
    )
    [[ $headroom =~ ^[0-9]+$ && $baseline_peak =~ ^[0-9]+$ ]] || exit 1
    request_file="$run_dir/solver-cases.tsv"
    if [[ -f $request_file ]]; then
        cp -- "$request_file" "$request_file.tmp"
    else
        : > "$request_file.tmp"
    fi
    for target in "${targets[@]}"; do
        printf '%s\t%s\t%s\n' "$microbatch" "$target" "$((headroom * target / 100))"
    done >> "$request_file.tmp"
    mv -- "$request_file.tmp" "$request_file"

    candidates=()
    solver_deadline=$((SECONDS + SOLVER_WAIT_TIMEOUT))
    finish_requested=0
    for target in "${targets[@]}"; do
        plan_case="checkmate-mb$microbatch-$target"
        plan_dir="$run_dir/$plan_case"
        while [[ ! -s $plan_dir/status.tsv ]] && (( SECONDS < solver_deadline )); do
            check_stop
            if (( SOLVER_WAIT_TIMEOUT > 30 && ! finish_requested && SECONDS >= solver_deadline - 30 )); then
                for pending in "${targets[@]}"; do
                    pending_dir="$run_dir/checkmate-mb$microbatch-$pending"
                    if [[ ! -s $pending_dir/status.tsv ]]; then
                        mkdir -p -- "$pending_dir"
                        touch -- "$pending_dir/finish-requested"
                    fi
                done
                finish_requested=1
            fi
            sleep "$POLL_SECONDS"
        done
        check_stop
        if ! [[ -s $plan_dir/plan.json ]] || ! case_ok "$plan_case"; then
            echo "Target $target did not publish a usable Checkmate plan."
            continue
        fi

        trial_case="zero2-optimized-mb$microbatch-target-$target-trial"
        CHECKMATE_TRACE=0 case_suffix="-target-$target-trial" \
            run_gpu optimized 2 "$microbatch" "$PROFILE_TIMEOUT" "$trial_steps" "$trial_warmup" \
            --schedule "$plan_dir/plan.json"
        if case_ok "$trial_case"; then
            trial_peak=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["peak_allocated_bytes_per_rank"])' \
                "$run_dir/$trial_case/metrics.json")
            [[ $trial_peak =~ ^[0-9]+$ ]] || exit 1
            if [[ ${CHECKMATE_SMOKE:-0} == 1 ]] || (( trial_peak < baseline_peak )); then
                candidates+=("$target")
            fi
        fi
    done

    if [[ -r $experiment_dir/summarize_memory_trials.py ]]; then
        python3 "$experiment_dir/summarize_memory_trials.py" "$run_dir" --microbatch "$microbatch" \
            --targets "${targets[@]}"
    fi
    (( ${#candidates[@]} > 0 )) || continue
    if [[ ${CHECKMATE_SMOKE:-0} == 1 ]]; then
        exit 0
    fi

    # Discard any selection written before results were ready for inspection.
    if [[ -e $run_dir/choice ]]; then
        mv -- "$run_dir/choice" "$run_dir/choice.before-trials"
    fi
    printf '%s\n' "$microbatch" "${candidates[@]}" > "$run_dir/.ready-for-choice.tmp"
    mv -- "$run_dir/.ready-for-choice.tmp" "$run_dir/ready-for-choice"
    echo "Short trials completed for microbatch $microbatch. Available targets: ${candidates[*]}."
    echo "Waiting for an explicit choice in $run_dir/choice before starting full training."

    selected=''
    while [[ -z $selected ]]; do
        check_stop
        if [[ -s $run_dir/choice ]]; then
            choice=$(<"$run_dir/choice")
            for target in "${candidates[@]}"; do
                if [[ $choice == "$target" ]]; then
                    selected=$choice
                    break
                fi
            done
        fi
        if [[ -z $selected ]]; then
            state=$(squeue --noheader --jobs="$job_id" --format='%T') || state=UNKNOWN
            if [[ $state != RUNNING && $state != UNKNOWN ]]; then
                echo "Allocation ended while waiting for a choice. Short trial results are preserved." >&2
                exit 1
            fi
            sleep "$POLL_SECONDS"
        fi
    done
    check_stop
    printf '%s\n' "$selected" > "$run_dir/selected-target"
    printf '%s\n' "$microbatch" > "$run_dir/selected-microbatch"
    CHECKMATE_NETWORK=1 run_gpu baseline 3 "$microbatch" "$TRAIN_TIMEOUT" "$STEPS" "$WARMUP"
    case_ok "zero3-baseline-mb$microbatch" || exit 1
    CHECKMATE_NETWORK=1 run_gpu optimized 2 "$microbatch" "$TRAIN_TIMEOUT" "$STEPS" "$WARMUP" \
        --schedule "$run_dir/checkmate-mb$microbatch-$selected/plan.json"
    case_ok "zero2-optimized-mb$microbatch" || exit 1
    capacity_sweep "$microbatch"
    exit 0
done
echo "No configured microbatch produced a validated ZeRO-2 policy below the ZeRO-3 peak." >&2
exit 1
