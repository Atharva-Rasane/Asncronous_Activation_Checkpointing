# Code review: experiments 1–3 (2026-11-14)

This review was done by reading the code. Nothing was compiled or run, because no CUDA device was
available. Line numbers refer to commit `5002cc2` (file paths are given in the current layout). The status column is updated as fixes land on
`nirajan-dev`; every fix still needs a GPU run to confirm it.

## Summary

- The core async schedule in `01_native_cuda_checkpointing/src/benchmark.cu` (GPT-2) is correct. I traced it
  buffer by buffer: the `ready`/`consumed` events give a proper double-buffered
  producer/consumer pipeline, each stream has its own cuBLASLt handle, workspace and scratch,
  and the recovery count is asserted.
- Experiment 2's Checkmate plan is also safe. `solve.py:assign_slots` frees a slot only after its
  last consumer in host enqueue order, and that is exactly the order in which
  `cudaStreamWaitEvent` sees event records.
- The statistics are careful: balanced or permuted run order, paired rounds, bootstrap
  intervals. The READMEs honestly say that validation compares against the same kernels,
  not against an independent reference.
- The main weaknesses are in the *secondary* experiment-1 drivers (`identical_layers.cu`,
  `tiny_async.cu`): validation that cannot catch some bugs, and sync-vs-async comparisons that
  are not like-for-like.

## Findings

| # | Severity | Finding | Location | Status |
|---|---|---|---|---|
| 1 | High | Gradients are never zeroed before a validated step. All three runners share one `grads` buffer and the baseline runs first, so if async skipped or mis-targeted a layer's dW, the baseline's leftover value would still be there and the check would pass. `benchmark.cu:208` already does this correctly with `cudaMemsetAsync`. | `identical_layers.cu:444-475`, `tiny_async.cu:245-294` | Open |
| 2 | High | In `tiny_async`, async defaults to per-layer CUDA graphs (`use_graphs=true`) while baseline and sync run eagerly. At 512×128 the workload is launch-bound, so graphs alone can explain the "async win". | `tiny_async.cu:21,136-147` | Open |
| 3 | Medium-high | An intermittent async-only validation failure (599 mismatches, d24/T64) passed on rerun. With deterministic kernels this looks like a race. One candidate: the llm.c softmax-backward kernel ran on the legacy default stream before the stream patch (see `third_party/README.md`). Reproduce with the patched llm.c before trusting "all checks pass exactly". | `results/shape_sweep/validation_failures.json` | Open |
| 4 | Medium (latent) | `fp16_fused_pair_cast` is launched with a grid of `CEIL_DIV(weight_stride,256)`, but it also writes `n = tokens*width` elements. When tokens > width, part of `dx`/`z` is never written. The default shapes happen to be safe. | `tiny_async.cu:123`, `fused_pair.cuh:89-90` | Open |
| 5 | Medium | The FP8 and CUDA-core builds give async a *different* recovery GEMM (SIMT, pedantic or hybrid) than sync, which uses FP8 tensor cores. That compares algorithms, not overlap. These builds also can't pass `identical_layers`' exact-equality check. | `identical_layers.cu:156-164,474` | Open |
| 6 | Medium | Sync gets two recovery slots but needs one. That hides the real trade-off: async buys its overlap with one extra activation block of memory. (Experiment 2 handles this correctly with 17 + 1 slots.) | `benchmark.cu:110-111` | Open |
| 7 | Medium | Hybrid reconstruction creates `hybrid_stream` in the primary context, not the recovery green context, so its SIMT half escapes the SM partition. | `fp8_forward.cuh:148` | Open |
| 8 | Medium | The 5% relative-L2 tolerance in `tiny_async` is pooled over all parameters, so one wrong layer can hide under it. Check per layer instead. | `tiny_async.cu:271-287` | Open |
| 9 | Low | `validation.json` hard-codes `relative_l2_limit:0.05` and `post_iteration_check_passed:true` regardless of what actually ran. | `tiny_async.cu:473-480` | Open |
| 10 | Low | Repo hygiene: build binaries and about 250 MB of Nsight traces were tracked, and the submodule pointers had no `.gitmodules`. | repo | **Fixed** (vendoring in `5002cc2`, `.gitignore`, `third_party/README.md`) |

## Methodology notes (not bugs, but they matter for the write-up)

- **Why the speedups are small.** Recovery and backward share the same SMs. Async only wins
  when backward leaves SMs idle: 5.4% at 124M/T128, but only 1.5% at 774M/T1024. The SM
  partitioning experiments are the right direction for this question.
- **`identical_layers` saves little memory.** Every layer input is kept and recovery is one GEMM,
  so the recompute cost is small. Results may not carry over to real multi-layer checkpoint
  segments.
- **The probes overstate the tensor-core vs CUDA-core gap.** `persistent_probe.cu` and
  `one_layer_cycles.cu` use dependent `mma_sync`/FMA chains, which are latency-bound, and naive
  SIMT GEMMs with no shared-memory tiling.
- **Separate runs.** Hybrid, priority and disjoint configurations ran one after another under
  thermal throttling (86 °C was reported). Comparisons across those runs, such as
  `hybrid_sm.md:43` (42.68 vs 46.42 ms), need paired reruns.
- **Experiment 3** overlaps the forward of one model with the backward of a *different* model, so
  it gives the best-case overlap, not a checkpointing measurement.
- **Experiment 2 memory.** "Peak tracked allocation" is the steady-state total of explicit
  allocations (everything is preallocated), not a dynamic peak.

## Restoring the untracked profiler traces

The Nsight `.nsys-rep`/`.sqlite` files are no longer tracked, but they remain in git history:

```bash
# Writes the files to disk without re-adding them to git (run from the repo root)
git archive 5002cc2:experiments/experiment3/results | tar -x -C experiments/nirajan_experiments/03_pytorch_stream_overlap/results
```
