# Kernel launch counts and measurable checkpoint overhead

The requested shape screen is: backward plus recovery should fit in the same number of waves as backward alone. A large enough baseline/sync gap is also required so removing recomputation would be measurable.

This GPU has 36 SMs × 1,536 resident threads/SM = 55,296 resident threads. That is a hardware thread ceiling, not the residency capacity of every kernel.

```text
N_B = backward grid blocks × threads/block
N_F = recovery-forward grid blocks × threads/block
C   = GPU resident thread ceiling
thread-count screen: ceil((N_B + N_F) / C) == ceil(N_B / C)
```

This is a useful hypothetical packing test under equal-duration waves and thread-only residency limits. Actual launches are sequences of different kernels. Registers, shared memory, block granularity, dependencies and execution duration determine whether the predicted packing can happen. A pass is not a concurrency guarantee.

## Confirmation with a measurable recomputation cost

Model: GPT-2 d24, 354,871,296 padded parameter elements, width 1024, 24 layers, batch 1, 256 tokens, BF16. Alternating checkpoint layers and identical full recovery work in sync and async. GPU was otherwise idle before the sweep.

| Backward | Mean ms |
| --- | ---: |
| Baseline | 16.298 |
| Sync | 19.425 |
| Async | 18.195 |

Sync adds **3.128 ms** (paired-round 95% interval 3.067–3.187 ms). Async removes **1.230 ms** (1.178–1.282 ms), about 39.3% of that observed extra backward cost. Async backward remains 11.64% above baseline. This demonstrates partial hiding, with no claim of full hiding.

Whole-step async speedup over sync: 4.65% (95% interval 4.46–4.83%). 240 samples per mode in 24 balanced rounds, with all six mode orders repeated. Intervals resample paired rounds, not individual kernels. The confirmation is separate from shape selection. All padded gradients matched exactly across all three modes for three validation inputs before timing.

## Every actual launch

[Thread-count plot](../results/shape_sweep/launched_threads.png) | [Every kernel and resource count](../results/shape_sweep/kernel_launches.csv) | [Every GEMM pair and the requested thread-wave test](../results/shape_sweep/gemm_pair_thread_screen.csv)

Launch counts come from one forward and one backward block per shape, filtered with NVTX and CUDA profiler boundaries. Nsight Compute collected launch metadata only; these captures were not used for timings. Its reported waves include kernel-specific occupancy limits. The CSV also gives raw thread-only waves so the two can be compared. The same-SM exclusion column checks one block each against physical register/shared-memory/thread ceilings. It is an optimistic necessary check: passing does not guarantee residency; failing excludes that pair on a single SM. Separate SMs and partial waves can still permit overlap.

In the confirmed d24/T256 shape, a backward weight GEMM launches **256 x 128 = 32,768 threads**, and forward QKV launches **144 x 128 = 18,432 threads**. Together, **51,200 threads** fit below the raw 55,296-thread ceiling. However, they use 234 and 240 registers/thread. Each is limited to two 128-thread blocks per SM. For these GEMMs, a full resident wave is **36 x 2 x 128 = 9,216 threads**. Backward needs 3.56 such waves; the added forward grid needs two. In a simplified equal-duration block-packing model, their combined grids require six waves rather than the four for backward alone. Thus the raw thread-count condition passes for this pair, while the kernel-specific capacity condition does not. These arithmetic slot counts do not predict elapsed time for different-duration kernels.

For example, in d6/T128 both the forward QKV GEMM and one backward weight GEMM launch 36 blocks × 128 threads = 4,608 threads. Together their 9,216 threads are below 55,296, so the raw thread test passes. But each block uses 80 KiB shared memory; an SM has 100 KiB. A block of each cannot co-reside on an SM. Each of those isolated launches is one full SM wave with one block per SM, despite its small total thread count. This is a direct example of the additional condition a selected shape must satisfy.

## Screened shapes

| Model | Tokens | Sync extra backward ms | Async saved backward ms | Async vs sync whole step % | Status |
| --- | ---: | ---: | ---: | ---: | --- |
| d6 | 64 | 0.319 | 0.264 | 4.07 | valid |
| d6 | 128 | 0.424 | 0.234 | 7.20 | valid |
| d6 | 256 | 0.310 | -0.192 | -2.96 | valid |
| d12 | 64 | 0.874 | 0.176 | -0.20 | valid |
| d12 | 128 | 1.090 | 0.430 | 6.11 | valid |
| d12 | 256 | 1.378 | 0.346 | 2.74 | valid |
| d24 | 64 | 1.442 | -0.131 | -0.92 | excluded_validation_failure_observed |
| d24 | 128 | 1.942 | 0.542 | 2.59 | valid |
| d24 | 256 | 3.138 | 1.381 | 5.25 | valid |

Each screen used 36 samples/mode in six balanced rounds. These are exploratory estimates. The d6/T128 confirmation had a whole-step interval including zero; its small timing gain is inconclusive. d24/T64 failed its first async gradient comparison; a later run passed. It remains excluded until the intermittent failure is understood. The recorded failure is in validation_failures.json. No validation tolerance was relaxed.

[Timing comparison](../results/shape_sweep/shape_comparison.png) | [Confirmation data and intervals](../results/shape_sweep/measurable_confirmation.json)

CUDA residency references: [NVIDIA occupancy API](https://developer.nvidia.com/blog/cuda-pro-tip-occupancy-api-simplifies-launch-configuration/) and [CUDA Best Practices: occupancy](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#occupancy).

Reproduce from the repository root:

```powershell
.\experiments\01_native_cuda_checkpointing\build.ps1
.\experiments\01_native_cuda_checkpointing\.venv\Scripts\python.exe experiments/01_native_cuda_checkpointing/analysis/sweep_shapes.py
.\experiments\01_native_cuda_checkpointing\.venv\Scripts\python.exe experiments/01_native_cuda_checkpointing/analysis/collect_shape_launches.py --model d24 --sequence-length 256 --output experiments/01_native_cuda_checkpointing/results/shape_sweep/launches_d24_t256
.\experiments\01_native_cuda_checkpointing\.venv\Scripts\python.exe experiments/01_native_cuda_checkpointing/analysis/analyze_shape_fit.py
```

The thread CSVs above also include d6/T128 and d6/T256 launch captures. Use collect_shape_launches.py with those shapes and their recorded output directories to reproduce them.
