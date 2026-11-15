# Disjoint-SM checkpointing experiment

This experiment uses the CUDA 12.4 Driver API Green Context mechanism to assign different physical SM groups to recovery and backward. It is not merely a second CUDA stream or a stream-priority hint.

The RTX 4070 Laptop exposes 36 SMs. The driver resource query, split, descriptor creation and Green Context creation all succeeded. CUDA 12.4 documents a minimum of four SMs per partition on compute capability 8.x, with counts aligned to multiples of two: [NVIDIA reference](https://docs.nvidia.com/cuda/archive/12.4.0/cuda-driver-api/group__CUDA__GREEN__CONTEXTS.html).

`sm_partition.h` creates two disjoint resource descriptors from the same split, converts each Green Context to a primary-context view, and creates its stream under that view. The stream associations are checked with `cuStreamGetGreenCtx`. A CUDA probe reads the physical SM ID register across many thread blocks on each stream, verifies the observed SM counts, and rejects any overlapping IDs.

Only the async backward/recovery phase uses these streams. Every model forward, and the baseline and synchronous reference modes, use the full-device stream. Ready/consumed events and the complete recovery algorithm remain unchanged. At the end of the step, device synchronization and a successful completion-event query verify that timing covers completed work. Gradient comparisons still cover all 774,090,240 parameter elements for three input batches.

The two configurations are 32 backward + 4 recovery SMs and 28 backward + 8 recovery SMs. Each is measured with 24 balanced rounds, ten samples per mode per round, BF16, batch 1, sequence 128, random fixed weights and no optimizer. A fresh shared-SM run uses the same rebuilt executable. Configurations run sequentially; within-run comparisons to their own full-device controls are balanced, but the differences between configurations are not paired causal estimates.

SM isolation does not create additional compute capacity or partition DRAM bandwidth and cache. Whether it helps depends on how the workload uses the smaller groups. This experiment measures the tradeoff instead of assuming either outcome.

## Reproduce

```powershell
.\experiments\01_native_cuda_checkpointing\build.ps1
.\experiments\01_native_cuda_checkpointing\build\benchmark.exe --model d36 --rounds 24 --steps 10 --output experiments/01_native_cuda_checkpointing/results/sm_partitioning/shared
.\experiments\01_native_cuda_checkpointing\build\benchmark.exe --model d36 --recovery-sms 4 --rounds 24 --steps 10 --output experiments/01_native_cuda_checkpointing/results/sm_partitioning
.\experiments\01_native_cuda_checkpointing\build\benchmark.exe --model d36 --recovery-sms 8 --rounds 24 --steps 10 --output experiments/01_native_cuda_checkpointing/results/sm_partitioning
```

Positive `--recovery-sms` creates a `partition_N` output subdirectory automatically. Unsupported driver/device combinations fail with the returned CUDA error; they do not silently fall back to shared-SM streams.

## Measured result

| Async execution | Full-device baseline (ms) | Full-device sync (ms) | Async (ms) | Async vs own sync |
| --- | ---: | ---: | ---: | ---: |
| Shared 36 SMs | 38.644 | 43.451 | 41.734 | -3.95% |
| 32 backward / 4 recovery SMs | 38.627 | 43.434 | 46.416 | +6.87% |
| 28 backward / 8 recovery SMs | 39.129 | 43.879 | 44.503 | +1.42% |

Negative percentages mean async is faster. Shared-SM async is 3.95% faster than its sync control (paired-round 95% interval 3.56-4.33% faster). The 4/32 split is 6.87% slower than its sync control (6.62-7.12% slower), and the 8/28 split is 1.42% slower (0.91-2.05% slower). All configurations passed every gradient check exactly. Both partitioned configurations passed the physical SM-ID probe with the exact requested counts and no shared IDs.

In the separate single diagnostic step, shared execution had zero late recoveries. The 4-SM recovery partition had 16 of 18 recoveries finish after the preceding retained-layer backward ended, with 4.54 ms summed lateness. The 8-SM recovery partition had zero late recoveries, but its mean backward interval was 33.14 ms versus 27.76 ms in its full-device baseline and 30.50 ms in shared-SM async. Diagnostic readiness windows and mean backward timings are different measurements and should not be subtracted as an exact decomposition.

The suggestion is implemented successfully: the workloads really use disjoint SMs. It does not improve performance in these tested splits. A small recovery partition introduces readiness delays; a larger recovery partition leaves fewer SMs for backward. The full-device baseline can use all 36, while split backward is limited to 32 or 28. DRAM, cache and other GPU resources are still shared. This is a real capacity tradeoff, not an event-wait bug.

These tests retain the original kernel launch geometry and cuBLAS heuristic settings. They are not an exhaustive search of partition sizes or partition-aware kernel tuning. The results do not prove that no other split or tuned implementation could improve on shared execution. They do show that placing recovery on separate SMs alone does not make its cost disappear.

[Comparison graph](../results/sm_partitioning/sm_comparison.png) | [Structured comparison](../results/sm_partitioning/comparison.json)

Plot each result with `plot.py --results experiments/01_native_cuda_checkpointing/results/sm_partitioning/partition_4` (or `shared` / `partition_8`). The comparison is generated with:

```powershell
.\experiments\01_native_cuda_checkpointing\.venv\Scripts\python.exe experiments/01_native_cuda_checkpointing/analysis/plot.py --compare-partitions experiments/01_native_cuda_checkpointing/results/sm_partitioning/shared experiments/01_native_cuda_checkpointing/results/sm_partitioning/partition_4 experiments/01_native_cuda_checkpointing/results/sm_partitioning/partition_8 --results experiments/01_native_cuda_checkpointing/results/sm_partitioning
```

The corrected user-requested [hybrid policy with borrowing and backward priority](hybrid_sm.md) is implemented and measured separately.
