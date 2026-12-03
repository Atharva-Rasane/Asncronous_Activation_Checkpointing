#!/usr/bin/env bash
# Run bench.py on one GPU of NCSA Delta. Submit from the repository root:
#
#   sbatch --account=<acct>-delta-gpu experiments/nirajan_experiments/07_checkpoint_bench/slurm/delta.sbatch --preset medium
#   sbatch --account=<acct>-delta-gpu --partition=gpuA40x4 experiments/nirajan_experiments/07_checkpoint_bench/slurm/delta.sbatch \
#          --layers 12,24,48 --width 1024,1600 --tokens 8192 --tag a40-sweep
#
# Everything after the script name is passed to bench.py unchanged. Command-line --account / --partition
# / --time override the #SBATCH defaults below. Find your account name with `accounts` on Delta.
#
# Where things end up:
#   experiments/nirajan_experiments/07_checkpoint_bench/runs/slurm-<job>.out     stdout + stderr of this job (live: tail -f)
#   experiments/nirajan_experiments/07_checkpoint_bench/runs/<time>_<job>_<tag>/ bench.log, env.json, samples.jsonl, summary.*
#
#SBATCH --job-name=ckpt-bench
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64g
#SBATCH --time=01:00:00
#SBATCH --output=experiments/nirajan_experiments/07_checkpoint_bench/runs/slurm-%j.out
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
if [ ! -f pyproject.toml ] || [ ! -d .venv ]; then
    echo "ERROR: submit from the repository root after running slurm/setup_delta.sh (cwd: $(pwd))" >&2
    exit 2
fi
export PATH="$HOME/.local/bin:$PATH"
export PYTHONUNBUFFERED=1  # log lines reach the .out file immediately, not at exit

echo "job $SLURM_JOB_ID on $(hostname) | partition $SLURM_JOB_PARTITION | gpus ${CUDA_VISIBLE_DEVICES:-none} | $(date -Is)"
echo "git $(git rev-parse --short HEAD) on $(git rev-parse --abbrev-ref HEAD)$(git diff --quiet || echo ' (uncommitted changes)')"
nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.max.sm --format=csv,noheader || true

status=0
uv run --frozen python experiments/nirajan_experiments/07_checkpoint_bench/bench.py "$@" || status=$?
echo "bench.py exited with status $status at $(date -Is)"
exit $status
