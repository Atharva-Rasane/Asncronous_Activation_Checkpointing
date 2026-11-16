#!/usr/bin/env bash
# ZeRO stages 0-3 on the 4 GPUs of one NCSA Delta node. Submit from the repository root:
#
#   sbatch --account=bidb-delta-gpu experiments/08_zero_async/slurm/delta_zero.sbatch --preset medium
#   sbatch --account=bidb-delta-gpu experiments/08_zero_async/slurm/delta_zero.sbatch --preset large --tag large
#
# Arguments after the script go to bench_zero.py. One-time setup: experiments/07_checkpoint_bench/slurm/setup_delta.sh
#
#   experiments/08_zero_async/runs/slurm-<job>.out              rank 0's log + warnings/errors from every rank
#   experiments/08_zero_async/runs/<time>_<job>_zero4_<tag>/    bench.log, rank<r>.log, env.json, summary.*
#
#SBATCH --job-name=zero-bench
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=16
#SBATCH --mem=128g
#SBATCH --time=00:45:00
#SBATCH --output=experiments/08_zero_async/runs/slurm-%j.out
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
if [ ! -f pyproject.toml ] || [ ! -d .venv ]; then
    echo "ERROR: submit from the repository root after running setup_delta.sh (cwd: $(pwd))" >&2
    exit 2
fi
export PATH="$HOME/.local/bin:$PATH"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4          # torchrun warns and defaults to 1 otherwise
# Uncomment to have NCCL explain its choices (rings, NVLink vs PCIe) in the log when debugging:
# export NCCL_DEBUG=INFO

NGPU="${SLURM_GPUS_ON_NODE:-4}"
echo "job $SLURM_JOB_ID on $(hostname) | partition $SLURM_JOB_PARTITION | $NGPU GPUs (${CUDA_VISIBLE_DEVICES:-none}) | $(date -Is)"
echo "git $(git rev-parse --short HEAD) on $(git rev-parse --abbrev-ref HEAD)$(git diff --quiet || echo ' (uncommitted changes)')"
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv,noheader || true

status=0
# --standalone: single node, torchrun picks a free port itself. One process per GPU.
uv run --frozen torchrun --standalone --nproc-per-node "$NGPU" experiments/08_zero_async/bench_zero.py "$@" || status=$?
echo "bench_zero.py exited with status $status at $(date -Is)"
exit $status
