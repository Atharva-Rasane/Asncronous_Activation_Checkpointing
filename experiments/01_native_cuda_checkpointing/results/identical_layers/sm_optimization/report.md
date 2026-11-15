# Calibrated SM allocation for identical layers

Backward may slow down if that improves total async time. Single-layer calibration guides the tested allocations; screening selection minimizes measured async iteration time divided by its own full-device baseline. Both mode timings are measured within each run to reduce sensitivity to drift between runs.

Network: 64 identical Dense -> GELU layers, width 1024, 128 input rows. The GPU has 36 SMs. Baseline and sync use all 36 SMs. Only async backward/recovery use the disjoint partitions. Every initial forward uses all 36 SMs. All modes execute the same forward/backward functions and the same recovery work.

Lookahead 1 primes one discarded layer. Lookahead 2 primes two discarded layers using the same two buffers, then refills a buffer when its prior backward has consumed it. It can hide recovery across two backward layers in steady state. Ready/consumed events protect every buffer. Recovery remains serial within its own stream.

| Async allocation | Lookahead | Async iteration ms | Async overhead vs baseline % | Async faster than sync % |
| --- | ---: | ---: | ---: | ---: |
| 24B/12F | 2 | 6.623 | 27.05 | -7.81 |
| Shared | 1 | 5.330 | 23.01 | 1.08 |
| Shared | 2 | 4.707 | 12.05 | 9.65 |
| 32B/4F | 2 | 5.290 | 22.26 | -4.13 |
| 30B/6F | 2 | 5.687 | 29.92 | -4.86 |
| 28B/8F | 2 | 5.238 | 21.56 | -7.73 |
| 20B/16F | 2 | 5.802 | 30.61 | -5.60 |
| 24B/12F | 1 | 5.338 | 24.49 | -1.92 |

Each screen uses six balanced rounds and 36 samples/mode. Configurations run sequentially; their screening differences are exploratory, not paired causal estimates across allocations.

## Separate confirmations

### Shared, lookahead 2

| Mode | Forward ms | Backward ms | Full iteration ms |
| --- | ---: | ---: | ---: |
| base | 1.612 | 2.713 | 4.338 |
| sync | 1.590 | 3.644 | 5.250 |
| async | 1.666 | 3.799 | 5.482 |

Async speedup vs sync: -4.41% (paired-round 95% interval -12.83 to 2.18%). Async iteration overhead vs baseline: 26.37% (20.17 to 33.60%). Async backward remains 40.04% above baseline. It removes -16.7% of the observed extra sync backward time. Each confirmation uses 24 balanced rounds and 240 samples per mode.

### 28B/8F, lookahead 2

| Mode | Forward ms | Backward ms | Full iteration ms |
| --- | ---: | ---: | ---: |
| base | 1.430 | 2.484 | 3.928 |
| sync | 1.542 | 3.577 | 5.134 |
| async | 1.474 | 3.591 | 5.080 |

Async speedup vs sync: 1.06% (paired-round 95% interval -3.37 to 5.63%). Async iteration overhead vs baseline: 29.34% (24.26 to 34.70%). Async backward remains 44.56% above baseline. It removes -1.3% of the observed extra sync backward time. Each confirmation uses 24 balanced rounds and 240 samples per mode.

## Interpretation

Full hiding was not achieved. The apparent shared-stream screening gain did not reproduce in the separate confirmation. Both confirmation intervals for async speedup versus sync include zero, so these runs do not establish a reliable speed advantage. In both confirmations async iteration time remains clearly above baseline. The 24-backward/12-forward proposal was tested with both lookahead settings and was slower than its sync control in screening. The results apply to the tested dimensions, kernels and Windows GPU driver, and do not establish an optimum over all shapes or schedules.

[Comparison graph](sm_comparison.png) | [Screening data](screening.json) | [Confirmation data](confirmation.json) | [Single-layer calibration curve](../sm_calibration/width1024_rows128/calibration.png) | [Calibration data](../sm_calibration/width1024_rows128/calibration.json)

Every valid run checked all parameter gradients and final outputs exactly for three inputs before timing. Physical SM-ID probes verified every partition count and that forward/backward SM sets were disjoint. No gradient tolerances were relaxed. Partitioning SMs does not isolate cache or DRAM bandwidth.

The single-layer calibration repeatedly reuses one layer and can benefit from warm caches. Four randomized trials bracket every allocation with full-device measurements. Calibration input gradients, parameter gradients and output are checked exactly for every allocation. Latency curves and raw calibration data are saved alongside this experiment.

This experiment measures end-to-end timing and readiness through dependency events. It does not by itself quantify physical kernel overlap percentages or identify which shared hardware resource limits any remaining slowdown.

References: [CUDA 12.4 Green Contexts](https://docs.nvidia.com/cuda/archive/12.4.0/cuda-driver-api/group__CUDA__GREEN__CONTEXTS.html).

Reproduce:

```powershell
.\experiments\01_native_cuda_checkpointing\build.ps1 -Identical
.\experiments\01_native_cuda_checkpointing\.venv\Scripts\python.exe experiments/01_native_cuda_checkpointing/analysis/calibrate_identical.py --width 1024 --tokens 128 --layers 64 --output experiments/01_native_cuda_checkpointing/results/identical_layers/sm_calibration/width1024_rows128
.\experiments\01_native_cuda_checkpointing\.venv\Scripts\python.exe experiments/01_native_cuda_checkpointing/analysis/optimize_identical_sms.py
```
