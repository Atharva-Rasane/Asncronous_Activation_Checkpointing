#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
if [[ $# != 3 || ! $2 =~ ^[0-9]+$ ]]; then
    echo "Usage: bash $0 {native|checkmate|fused} SM_NUMBER OUTPUT" >&2
    exit 2
fi

llmc="$root/../third_party/llm.c"
flags=(-O3 --use_fast_math -std=c++17 "-arch=sm_$2")
libraries=()
case "$1" in
    native) source="$root/01_native_cuda_checkpointing/src/benchmark.cu" ;;
    checkmate) source="$root/02_checkmate_schedule/src/benchmark.cu" ;;
    fused) source="$root/03_pytorch_stream_overlap/fused_mlp_probe.cu" ;;
    *) echo "Unknown build target: $1" >&2; exit 2 ;;
esac

nvcc=$(command -v nvcc) || { echo 'Load a CUDA toolkit with nvcc first.' >&2; exit 1; }
if [[ $1 != fused ]]; then
    cuda_root=$(dirname -- "$(dirname -- "$(readlink -f -- "$nvcc")")")
    flags+=(-DENABLE_BF16 -I "$llmc" -I "$root/../third_party/cutlass/include")
    libraries=(-L "$cuda_root/lib64/stubs" -L "$cuda_root/targets/x86_64-linux/lib/stubs"
               -lcublas -lcublasLt -lnvidia-ml -lcuda -ldl)
fi
mkdir -p -- "$(dirname -- "$3")"
"$nvcc" "${flags[@]}" "$source" "${libraries[@]}" -o "$3"
