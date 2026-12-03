#!/usr/bin/env bash
set -euo pipefail

if (( $# < 2 || $# > 3 )); then
    echo "Usage: $0 DELTA_HOST DELTA_RUN_DIRECTORY [LOCAL_RESULTS_PARENT]" >&2
    exit 2
fi

host=$1
run_dir=$2
experiment_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$experiment_dir/config.sh"
local_parent=${3:-"$experiment_dir/results"}
python=${SOLVER_PYTHON:-python3}
ssh_options=(-o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=10 -o ServerAliveCountMax=3)

[[ $run_dir == /* && $host != -* && -n $host ]] || {
    echo "Specify a Delta host and an absolute Delta run directory." >&2
    exit 2
}
"$python" -c 'import cvxpy, highspy, toposort; from scipy.optimize import milp'

mkdir -p -- "$local_parent"
local_dir=$(mktemp -d "$local_parent/${run_dir##*/}-solver.XXXXXXXX")
upload_tag=${local_dir##*.}
echo "Local solver results: $local_dir"
printf '%s\n' "$host:$run_dir" > "$local_dir/source.txt"

remote() {
    local command attempt
    local script
    script=$(cat)
    printf -v command ' %q' "$@"
    for attempt in 1 2 3; do
        if ssh "${ssh_options[@]}" "$host" "bash -s --$command" <<< "$script"; then
            return
        fi
        sleep "$POLL_SECONDS"
    done
    return 1
}

fetch() {
    local attempt
    for attempt in 1 2 3; do
        if scp "${ssh_options[@]}" -q -- "$host:$1" "$2.tmp"; then
            mv -- "$2.tmp" "$2"
            return
        fi
        sleep "$POLL_SECONDS"
    done
    return 1
}

upload() {
    local remote_case=$1 local_case=$2 state=$3 attempt
    for attempt in 1 2 3; do
        if [[ $state == ok || $state == infeasible ]]; then
            if ! scp "${ssh_options[@]}" -q -- "$local_case/plan.json" \
                "$host:$remote_case/.plan.$upload_tag.tmp"; then
                sleep "$POLL_SECONDS"
                continue
            fi
        fi
        if scp "${ssh_options[@]}" -q -- "$local_case/status.tsv" \
            "$host:$remote_case/.status.$upload_tag.tmp"; then
            return
        fi
        sleep "$POLL_SECONDS"
    done
    return 1
}

solver_pid=''
relay_pid=''

cleanup() {
    if [[ -n $relay_pid ]]; then
        kill "$relay_pid" 2>/dev/null || true
        wait "$relay_pid" 2>/dev/null || true
    fi
    if [[ -n $solver_pid ]]; then
        kill -TERM "$solver_pid" 2>/dev/null || true
        wait "$solver_pid" 2>/dev/null || true
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM HUP

relay_finish() {
    local child=$1 marker=$2 remote_case=$3 remote_state
    while kill -0 "$child" 2>/dev/null; do
        remote_state=$(remote "$run_dir" "$remote_case" <<'REMOTE' || true
if [[ -e $1/STOP || -e $1/pipeline.exit || -e $2/finish-requested ]]; then
    printf '%s\n' finish
fi
REMOTE
)
        if [[ $remote_state == finish ]]; then
            touch -- "$marker"
            for (( grace=0; grace<15; grace++ )); do
                kill -0 "$child" 2>/dev/null || return 0
                sleep 1
            done
            if [[ -s ${marker%/*}/plan.json ]]; then
                kill -TERM "$child" 2>/dev/null || true
            fi
            return
        fi
        sleep "$POLL_SECONDS"
    done
}

plan_status() {
    "$python" -c 'import json, sys; print(json.load(open(sys.argv[1]))["status"])' "$1"
}

restore_plan() {
    local case_name=$1 target=$2 profile=$3 old_dir candidate result
    local -a candidates=()
    for candidate in "$local_parent"/"${run_dir##*/}"-solver.*/"$case_name"/{,attempt-*/}plan.json; do
        [[ -s $candidate && $candidate != "$target" ]] || continue
        old_dir=${candidate%/*/*}
        if [[ ${old_dir##*/} == "$case_name" ]]; then
            old_dir=${old_dir%/*}
        fi
        [[ $(cat "$old_dir/source.txt" 2>/dev/null) == "$host:$run_dir" ]] || continue
        candidates+=("$candidate")
    done
    (( ${#candidates[@]} )) || return 1
    result=$("$python" -c '
import hashlib, json, math, sys
from pathlib import Path
profile = json.loads(Path(sys.argv[2]).read_text())
keys = {node["checkpoint_key"]: node for node in profile["tensor_graph"]["nodes"]}
budget = profile["activation_budget_bytes"]
graph_hash = hashlib.sha256(json.dumps(
    profile["tensor_graph"], sort_keys=True, separators=(",", ":"), allow_nan=False,
).encode()).hexdigest()
plans = []
for name in sys.argv[3:]:
    try:
        plan = json.loads(Path(name).read_text())
        status = plan["status"]
        if (plan["microbatch"] != profile["microbatch"]
                or plan["activation_budget_bytes"] != budget
                or plan["tensor_graph_sha256"] != graph_hash):
            continue
        if status in {"feasible", "optimal"}:
            saved, replayed = plan["save_keys"], plan["replay_keys"]
            if len(saved) + len(replayed) != len(keys) or set(saved + replayed) != keys.keys():
                continue
            used = sum(keys[key]["activation_bytes"] for key in saved)
            if used > budget or used != plan["retained_activation_bytes"]:
                continue
            replay_cost = math.fsum(keys[key]["replay_ms"] for key in replayed)
            if replay_cost != plan["estimated_replay_ms"]:
                continue
            plans.append((replay_cost, status != "optimal", name))
        elif status == "infeasible" and budget < 0:
            plans.append((float("inf"), True, name))
    except (OSError, TypeError, ValueError, KeyError):
        continue
if not plans:
    sys.exit(1)
selected = Path(min(plans)[2]).read_bytes()
output = Path(sys.argv[1])
temporary = output.with_suffix(".tmp")
temporary.write_bytes(selected)
temporary.replace(output)
print(json.loads(selected)["status"])
' "$target" "$profile" "${candidates[@]}") || return 1
    printf '%s\n' "$result"
}

fetch "$run_dir/config.txt" "$local_dir/config.txt"
while IFS='=' read -r key value; do
    case "$key" in
        SOLVER_TIMEOUT|SOLVER_POLL_TIMEOUT|POLL_SECONDS|RETRIES)
            printf -v "$key" '%s' "$value"
            ;;
    esac
done < "$local_dir/config.txt"
for value in "$SOLVER_TIMEOUT" "$SOLVER_POLL_TIMEOUT" "$POLL_SECONDS"; do
    [[ $value =~ ^[1-9][0-9]*$ ]] || { echo "Timeouts and polling must be positive seconds." >&2; exit 2; }
done
[[ $RETRIES =~ ^(0|[1-9][0-9]*)$ ]] || { echo "RETRIES must be a nonnegative integer." >&2; exit 2; }

run_case() (
    local microbatch=$1 target=$2 budget=$3 source_profile=$4
    local case_name="checkmate-mb$microbatch-$target"
    local remote_case="$run_dir/$case_name" local_case="$local_dir/$case_name"
    local state rc restored attempt attempt_dir stop_file plan_status
    trap cleanup EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM HUP

    remote "$run_dir" "$remote_case" <<'REMOTE'
set -eu
mkdir -p -- "$2"
REMOTE
    mkdir -- "$local_case"
    "$python" - "$source_profile" "$local_case/profile.json" "$microbatch" "$budget" <<'PYTHON'
import json
from pathlib import Path
import sys

source, output, microbatch, budget = sys.argv[1:]
profile = json.loads(Path(source).read_text())
if profile["microbatch"] != int(microbatch) or int(budget) > profile["activation_budget_bytes"]:
    raise SystemExit("Solver request does not match the measured microbatch and activation headroom")
profile["activation_budget_bytes"] = int(budget)
Path(output).write_text(json.dumps(profile, separators=(",", ":")) + "\n")
PYTHON
    state=failed
    rc=0
    restored=$(restore_plan "$case_name" "$local_case/plan.json" "$local_case/profile.json") || true
    if [[ $restored == optimal || $restored == feasible ]]; then
        state=ok
    elif [[ $restored == infeasible ]]; then
        state=infeasible
        rc=2
    else
        for ((attempt=1; attempt<=RETRIES+1; attempt++)); do
            attempt_dir="$local_case/attempt-$attempt"
            mkdir -- "$attempt_dir"
            rc=0
            stop_file="$attempt_dir/finish-requested"
            timeout --kill-after=10s "$((SOLVER_TIMEOUT + 120))s" "$python" \
                "$experiment_dir/solve_checkmate.py" --profile "$local_case/profile.json" \
                --output "$attempt_dir/plan.json" --time-limit "$SOLVER_TIMEOUT" \
                --stop-file "$stop_file" > "$attempt_dir/solver.log" 2>&1 &
            solver_pid=$!
            relay_finish "$solver_pid" "$stop_file" "$remote_case" &
            relay_pid=$!
            wait "$solver_pid" || rc=$?
            solver_pid=''
            kill "$relay_pid" 2>/dev/null || true
            wait "$relay_pid" 2>/dev/null || true
            relay_pid=''
            plan_status=''
            if [[ -s $attempt_dir/plan.json ]]; then
                plan_status=$(plan_status "$attempt_dir/plan.json") || true
            fi
            case "$plan_status" in
                optimal|feasible) state=ok ;;
                infeasible) state=infeasible ;;
                *)
                    if (( rc == 124 || rc == 137 )); then
                        state=timeout
                    else
                        state=failed
                    fi
                    ;;
            esac
            if [[ $state == ok || $state == infeasible ]]; then
                cp -- "$attempt_dir/plan.json" "$local_case/plan.json"
            fi
            printf '%s\t%s\t%s\n' "attempt-$attempt" "$state" "$rc" > "$attempt_dir/status.tsv"
            case "$state" in
                ok|infeasible) break ;;
            esac
        done
    fi
    printf '%s\t%s\t%s\n' "$case_name" "$state" "$rc" > "$local_case/status.tsv"
    upload "$remote_case" "$local_case" "$state"
    remote "$run_dir" "$remote_case" "$state" "$upload_tag" <<'REMOTE'
set -eu
if [[ -e $1/STOP || -e $1/pipeline.exit || -s $2/status.tsv ]]; then
    exit 0
fi
if [[ $3 == ok || $3 == infeasible ]]; then
    mv -- "$2/.plan.$4.tmp" "$2/plan.json"
fi
mv -- "$2/.status.$4.tmp" "$2/status.tsv"
REMOTE
    echo "$case_name: $state (exit $rc)"
)

declare -A running=()
declare -A submitted=()
terminate_workers() {
    local child
    for child in "${running[@]}"; do
        kill -TERM "$child" 2>/dev/null || true
    done
    for child in "${running[@]}"; do
        wait "$child" 2>/dev/null || true
    done
}
trap terminate_workers EXIT

deadline=$((SECONDS + SOLVER_POLL_TIMEOUT))
while (( SECONDS < deadline )); do
    for case_name in "${!running[@]}"; do
        child=${running[$case_name]}
        if ! kill -0 "$child" 2>/dev/null; then
            wait "$child" || { echo "Solver worker failed for $case_name." >&2; exit 1; }
            unset 'running[$case_name]'
        fi
    done

    snapshot=$(remote "$run_dir" <<'REMOTE'
set -eu
if [[ -e $1/STOP || -e $1/pipeline.exit ]]; then
    printf '%s\n' finished
    exit 0
fi
printf '%s\n' waiting
if [[ -s $1/solver-cases.tsv ]]; then
    while IFS=$'\t' read -r microbatch target budget; do
        [[ -s $1/checkmate-mb$microbatch-$target/status.tsv ]] && continue
        printf '%s\t%s\t%s\n' "$microbatch" "$target" "$budget"
    done < "$1/solver-cases.tsv"
fi
REMOTE
)
    if [[ $snapshot == finished ]]; then
        exit 0
    fi

    while IFS=$'\t' read -r microbatch target budget; do
        [[ $microbatch != waiting ]] || continue
        if [[ ! $microbatch =~ ^[1-9][0-9]*$ || ! $target =~ ^(0|100|101|[1-9][0-9]?)$ || ! $budget =~ ^(0|[1-9][0-9]*)$ ]]; then
            echo "Invalid Delta solver request." >&2
            exit 1
        fi
        case_name="checkmate-mb$microbatch-$target"
        if [[ -v submitted[$case_name] ]]; then
            [[ ${submitted[$case_name]} == "$budget" ]] || {
                echo "Delta changed its byte budget for $case_name." >&2
                exit 1
            }
            continue
        fi
        profile_case="zero2-profile-mb$microbatch"
        if [[ $target == 101 ]]; then profile_case+=-capacity; fi
        source_profile="$local_dir/$profile_case.json"
        if [[ ! -s $source_profile ]]; then
            fetch "$run_dir/$profile_case/profile.json" "$source_profile"
        fi
        run_case "$microbatch" "$target" "$budget" "$source_profile" &
        running[$case_name]=$!
        submitted[$case_name]=$budget
    done <<< "$snapshot"
    sleep "$POLL_SECONDS"
done

echo "Timed out waiting for Delta to finish requesting solver cases." >&2
exit 1
