# Third-party code

Three external projects are vendored (copied in full or in part) into this repository so the
experiments build without network access or submodules. Provenance below was verified by
comparing git blob hashes of every vendored file against the upstream commit.

| Directory | Upstream | Commit | License | Local modifications |
| --- | --- | --- | --- | --- |
| `experiments/experiment1/llm.c` | [karpathy/llm.c](https://github.com/karpathy/llm.c) | `f1e2ace651495b74ae22d45d1723443fd00ecd3a` | MIT | Yes, see below |
| `experiments/experiment1/cutlass` | [NVIDIA/cutlass](https://github.com/NVIDIA/cutlass) | `f7b19de32c5d1f3cedfc735c2849f12b537522ee` (v3.5.1) | BSD-3-Clause | None. Subset only: 665 of 5,819 files (`include/cutlass`, `include/cute`, build metadata) |
| `experiments/experiment2/checkmate` | [parasj/checkmate](https://github.com/parasj/checkmate) | `6041c777422328bb8ceaf04b34e3f68575b76ea2` (2022-02-21) | Apache-2.0 | None (one file differs only in CRLF line endings). Compatibility shims live in `experiments/experiment2/ourcode/solve.py` |

## llm.c local modifications

The full diff is [`third_party_patches/llm.c-local-changes.patch`](third_party_patches/llm.c-local-changes.patch).
It applies cleanly to upstream `f1e2ace` with `git apply -p1` from the llm.c root.

1. **`llmc/attention.cuh`: stream fix.** Upstream launches
   `softmax_autoregressive_backward_inplace_kernel<<<grid, 256>>>` with no stream argument, so it
   runs on the legacy default stream. That stream implicitly synchronizes with every blocking stream,
   so the kernel escapes the two-stream async schedule. The patch passes `stream` explicitly.
2. **`llmc/matmul.cuh`: `force_fp32_compute` flag.** This is a new trailing parameter on
   `matmul_cublaslt`. When it is true, the cuBLASLt descriptor uses `CUBLAS_COMPUTE_32F` instead
   of the global `cublas_compute` (which may be TF32 or FP16). The default (`false`) behaves the same
   as upstream. The FP32 experiments use it.

## Updating a vendored dependency

1. Download the new upstream commit into a scratch directory.
2. Replace the vendored directory with it. For cutlass, keep only `include/`.
3. Re-apply the patch for llm.c: `git apply -p1 third_party_patches/llm.c-local-changes.patch`.
4. Update the commit hash in this table.
