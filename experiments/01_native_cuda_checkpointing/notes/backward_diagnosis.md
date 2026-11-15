# Native CUDA: backward kernel stretching at 774M

The per-layer recovery event is not the demonstrated bottleneck. The earlier operation windows showed all 18 recoveries finishing before their activations were needed. The new kernel trace shows that backward execution itself stretches during overlap.

| Diagnostic mean per step | Baseline | Sync | Async |
| --- | ---: | ---: | ---: |
| Actual block-backward kernel execution (ms) | 23.455 | 22.660 | 25.358 |
| Gaps inside block backward (ms) | 1.991 | 1.863 | 3.036 |
| Sum of block-backward spans (ms) | 25.446 | 24.522 | 28.393 |

Async's matched backward kernels take 11.91% longer than sync's: +2.698 ms. The paired-round diagnostic interval is 11.81-12.03% longer. Internal gaps also increase by 1.173 ms. These are separate profiler-run measurements, not replacements for the unprofiled model-scaling bar chart.

Kernel positions whose async execution overlaps recovery for more than 10% of their duration have an aggregate 25.82% stretch relative to identical sync positions. Positions with zero direct overlap have a 4.86% stretch. For example, the same BF16 GEMM at layer 13, kernel position 12, averages about 24.04 microseconds in sync versus 77.85 microseconds in async, with about 90% of its async duration overlapping recovery. This grouping is descriptive, not a randomized per-kernel causal intervention.

For every adjacent kernel pair inside block backward, the next launch API had already returned before the preceding GPU kernel ended. Both API-start and API-return bounds on late-host-launch gaps were zero. Therefore these internal gaps cannot be explained by the host failing to submit the next command in time in this trace. GPU admission, driver scheduling or other device-side dependencies may contribute; this trace does not identify which hardware resource is limiting.

Recovery can finish before its deadline, eliminating an activation-readiness stall, while still making concurrently executing backward kernels slower. The idealized argument assumes both tasks keep their isolated execution speeds. Those speeds do not hold here. Two streams share one GPU. The measurements support GPU-side interference/scheduling as the next area to investigate, without establishing specifically tensor-core saturation, DRAM bandwidth saturation or an occupancy limit.

The baseline/sync kernel-time difference also shows that cache, allocation, clock or other execution conditions affect durations. This profile does not attribute all differences exclusively to concurrent arithmetic. Resource counters or a controlled throttling experiment would be needed to distinguish compute from cache/bandwidth effects.

## Evidence and scope

- Six balanced rounds with two measured steps per mode: 12 steps each for baseline, sync and async.
- 936 backward kernel positions per step matched exactly by layer, ordinal, name, grid and block shape across all modes.
- Kernel execution uses Nsight device start/end timestamps, attributed via CUDA correlation IDs and Backward/Recovery NVTX ranges.
- Validation and warmups are excluded. Measured step order is checked against the native raw sample CSV.
- Aggregates exclude output-head and embedding backward, and exclude serial recoveries or waits between blocks. They are not a complete whole-step timing decomposition.
- The profile run passed three-batch full-gradient validation. It uses fixed random weights, BF16, batch 1, sequence 128 and no optimizer.

[Plot](../results/backward_diagnosis/backward_stretch.png) | [Aggregate measurements](../results/backward_diagnosis/analysis.json) | [Every matched kernel](../results/backward_diagnosis/matched_kernels.csv) | [Per-step measurements](../results/backward_diagnosis/steps.csv)

## Reproduce

```powershell
& 'C:/Program Files/NVIDIA Corporation/Nsight Systems 2026.5.1/target-windows-x64/nsys.exe' profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --force-overwrite=true --export=sqlite --output=experiments/01_native_cuda_checkpointing/build/stretch_774m .\experiments\01_native_cuda_checkpointing\build\benchmark.exe --model d36 --rounds 6 --steps 2 --output experiments/01_native_cuda_checkpointing/build/stretch_774m_run
.\experiments\01_native_cuda_checkpointing\.venv\Scripts\python.exe experiments/01_native_cuda_checkpointing/analysis/analyze_stretch.py experiments/01_native_cuda_checkpointing/build/stretch_774m.sqlite --run experiments/01_native_cuda_checkpointing/build/stretch_774m_run
```

Follow-up: [separate physical SM partitions were implemented and tested](sm_partitioning.md).

Further measurement: [kernel launch counts and model-shape selection](shape_fit.md). The 350M/256-token confirmation measures a 3.128 ms baseline/sync backward gap; async removes 1.230 ms. The report lists every launched grid, block size, thread count, and kernel residency limit.

The current simplified setup is a [plain neural network with identical Dense -> GELU layers](identical_layers.md), with verified repeated launch configurations.
