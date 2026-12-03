#!/usr/bin/env bash
#SBATCH --job-name=checkpoint-smoke
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=checkpoint-smoke-%j.log

set -euo pipefail
if [[ $# != 2 ]]; then
    echo "Usage: sbatch [site options] $0 ABSOLUTE_REPO_PATH ABSOLUTE_RUN_PARENT" >&2
    exit 2
fi
cd -- "$1"
run=$(mktemp -d -- "$2/checkpoint-smoke-${SLURM_JOB_ID:?}.XXXXXX")
python=${PYTHON:-python3}
echo "Artifacts: $run"
set -x
git rev-parse HEAD
git status --short
nvcc --version
"$python" --version
sm=$("$python" - <<'PY'
import cvxpy as cp
import toposort
import torch
from scipy.optimize import milp

if "SCIPY" not in cp.installed_solvers():
    raise SystemExit("CVXPY needs the SciPy solver")
if torch.cuda.device_count() != 1:
    raise SystemExit("Expected exactly one visible CUDA GPU")
major, minor = torch.cuda.get_device_capability()
print(f"{major}{minor}")
PY
)
nvidia-smi -L

bash experiments/build-linux.sh native "$sm" "$run/native"
"$run/native" --model d6 --sequence-length 64 --rounds 1 --steps 2 --output "$run/experiment1"

bash experiments/build-linux.sh checkmate "$sm" "$run/checkmate"
common=(--model d6 --sequence-length 64 --steps 2 --replay-early-stop)
results="$run/experiment2"
"$run/checkmate" --mode base "${common[@]}" --output "$results/base"
"$python" experiments/nirajan_experiments/02_checkmate_schedule/src/solve.py --costs "$results/base/costs.csv" \
    --output "$results" --pool-slots 3 --separate-pools
for mode in sync async; do
    "$run/checkmate" --mode "$mode" "${common[@]}" --plan "$results/$mode.plan" --output "$results/$mode"
done
"$python" experiments/nirajan_experiments/02_checkmate_schedule/src/analyze.py --results "$results"

"$python" experiments/nirajan_experiments/03_pytorch_stream_overlap/run.py --warmup 1 --repeats 3 --output "$run/experiment3"
"$python" experiments/nirajan_experiments/03_pytorch_stream_overlap/render_async_sync.py --output "$run/experiment3"
bash experiments/build-linux.sh fused "$sm" "$run/fused"
"$run/fused" --warmup 1 --repeats 3 --output "$run/experiment3/fused.csv"
echo 'Delta smoke passed.'
