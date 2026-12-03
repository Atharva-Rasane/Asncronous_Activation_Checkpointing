#!/usr/bin/env bash
set -euo pipefail

if (( $# != 4 )); then
    echo "Usage: $0 BASE_SIF DEPS_DIR FLASH_ATTN2_BUILD_DIR OUTPUT_SIF" >&2
    exit 2
fi
recipe=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/runtime.def
base=$(realpath -e -- "$1")
deps=$(realpath -e -- "$2")
kernel=$(realpath -e -- "$3")
output=$(realpath -m -- "$4")
[[ -r $base && -d $deps && -d $kernel && ! -e $output ]]
mkdir -p -- "$(dirname -- "$output")"
work=$(mktemp -d "${TMPDIR:-/tmp}/checkmate-runtime.XXXXXXXX")
publish=$(mktemp -d "$(dirname -- "$output")/.checkmate-publish.XXXXXXXX")
trap 'rm -rf -- "$work" "$publish"' EXIT

# Hub snapshots contain symlinks into the cache blob store.
cp -aL -- "$kernel" "$work/kernel"
APPTAINER_TMPDIR="$work" apptainer build \
    --mksquashfs-args "-comp gzip -Xcompression-level 1 -processors 4" \
    --build-arg "base=$base" --build-arg "deps=$deps" --build-arg "kernel=$work/kernel" \
    "$work/runtime.sif" "$recipe"

apptainer exec --cleanenv "$work/runtime.sif" python - <<'PY'
import os
import deepspeed
import torch
import transformers
from kernels import get_kernel
from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss
from transformers import AutoModelForCausalLM, Qwen3Config

assert os.environ["HF_HUB_OFFLINE"] == "1"
get_kernel("kernels-community/flash-attn2", revision="v2")
config = Qwen3Config(hidden_size=64, intermediate_size=128, num_hidden_layers=1,
                     num_attention_heads=4, num_key_value_heads=2, head_dim=16, vocab_size=128)
with torch.device("meta"):
    AutoModelForCausalLM.from_config(config, attn_implementation="kernels-community/flash-attn2@v2")
print(f"torch={torch.__version__} deepspeed={deepspeed.__version__} transformers={transformers.__version__}")
PY
cp -- "$work/runtime.sif" "$publish/runtime.sif"
mv -T -- "$publish/runtime.sif" "$output"
sha256sum -- "$output"
