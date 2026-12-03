#!/usr/bin/env bash
# One-time setup on an NCSA Delta LOGIN node (needs internet; compute nodes may not have it).
#
#   cd <your clone of the repo>
#   bash experiments/nirajan_experiments/07_checkpoint_bench/slurm/setup_delta.sh
#
# Creates <repo>/.venv with the exact package versions in uv.lock (PyTorch built for CUDA 12.6).
# Nothing is installed system-wide: uv itself goes to ~/.local/bin, packages into .venv.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
cd "$REPO"

# The home quota is small and the PyTorch download is several GB. Point the uv cache somewhere roomier
# (e.g. your /projects or /work directory) by exporting UV_CACHE_DIR before running this script.
export UV_CACHE_DIR="${UV_CACHE_DIR:-$HOME/.cache/uv}"
echo "uv cache: $UV_CACHE_DIR"

if ! command -v uv >/dev/null 2>&1 && [ ! -x "$HOME/.local/bin/uv" ]; then
    echo "installing uv into ~/.local/bin"
    curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"

uv --version
uv sync --frozen  # --frozen: use uv.lock exactly, never re-resolve
uv run --frozen python - <<'EOF'
import torch
print(f"torch {torch.__version__}, built for CUDA {torch.version.cuda}")
print("GPU visible here:", torch.cuda.is_available(), "(False is expected on a login node)")
EOF

mkdir -p experiments/nirajan_experiments/07_checkpoint_bench/runs  # SLURM writes its .out files here; it must exist
echo
echo "Setup done. Submit a job from $REPO with, for example:"
echo "  sbatch --account=<your_account>-delta-gpu experiments/nirajan_experiments/07_checkpoint_bench/slurm/delta.sbatch --preset medium"
