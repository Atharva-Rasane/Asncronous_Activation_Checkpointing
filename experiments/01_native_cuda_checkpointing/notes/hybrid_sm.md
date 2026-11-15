# Hybrid SM policy: reserved recovery capacity plus borrowing

This implements the corrected policy: 32 SMs are eligible for both workloads, backward uses the highest CUDA stream priority, and four additional SMs are eligible only for recovery. Recovery may therefore use all 36 SMs rather than being restricted to four. The ordinary forward pass continues to use the full GPU.

This is different from the earlier disjoint 32/4 experiment, which prevented recovery from borrowing the backward partition.

## Implementation

- A Green Context built from the 32-SM remainder restricts backward to that subset.
- A second Green Context built from the whole 36-SM resource allows recovery on all SMs, including the reserved four.
- A physical SM-ID probe verifies exactly 32 IDs in common and four recovery-only IDs.
- Backward's stream priority is the device's highest value (-5 here); recovery's is the lowest (0 here), checked after stream creation.
- Priorities favor scheduling newly eligible work. They do not preempt recovery blocks already executing, and they are not a strict block-level scheduling guarantee.
- Data, checkpoint boundaries, complete recovery work, precision, gradient checks and warmup/sampling are unchanged.

NVIDIA explicitly describes overlapping/oversubscribed Green Context resources in its [programming guide](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/green-contexts.html). The [stream-priority discussion](https://developer.nvidia.com/blog/control-how-your-gpu-shares-work-with-green-contexts/) explains the non-preemption limit. The implementation uses the installed CUDA 12.4 Driver API and the current NVIDIA driver; no driver, operating-system or GPU-mode changes are made.

## Controls

The new priority-only case gives both streams access to all 36 SMs, with the same backward-high/recovery-low priorities but no reserved SMs. It isolates whether the hybrid reservation helps beyond a priority preference. Both cases retain full-device no-checkpoint and synchronous controls in each balanced timing run.

Three input batches are checked against the native no-checkpoint baseline for every mode, covering all 774,090,240 gradient elements. Timing uses 24 balanced rounds and 240 samples per mode, BF16, batch 1, sequence 128, random fixed weights and no optimizer. Configurations execute sequentially; cross-configuration differences are not paired causal estimates.

## Reproduce

```powershell
.\experiments\01_native_cuda_checkpointing\build.ps1
.\experiments\01_native_cuda_checkpointing\build\benchmark.exe --model d36 --sm-policy priority --rounds 24 --steps 10 --output experiments/01_native_cuda_checkpointing/results/hybrid_sm
.\experiments\01_native_cuda_checkpointing\build\benchmark.exe --model d36 --sm-policy hybrid --recovery-sms 4 --rounds 24 --steps 10 --output experiments/01_native_cuda_checkpointing/results/hybrid_sm
```

Outputs are placed in `priority/` and `hybrid_4/` respectively. The metadata distinguishes SM eligibility (recovery 36, backward 32), shared count (32), reserved recovery count (4), verified layout, and both actual priority values. The disjoint flag is false for the hybrid layout by design.

## Measured result

| Async configuration | Full-device baseline (ms) | Full-device sync (ms) | Async step (ms) | Async vs own sync |
| --- | ---: | ---: | ---: | ---: |
| Shared, equal priority | 38.644 | 43.451 | 41.734 | -3.95% |
| Shared, backward priority | 38.819 | 43.502 | 42.086 | -3.26% |
| 32 shared + 4 recovery-only, backward priority | 38.576 | 43.313 | 42.680 | -1.46% |
| Disjoint 32 backward / 4 recovery | 38.627 | 43.434 | 46.416 | +6.87% |

The corrected hybrid policy improves substantially over the earlier disjoint 32/4 allocation: 42.68 ms versus 46.42 ms in these runs. Recovery is no longer capped at four SMs. It may use the full GPU whenever the shared portion is available. The diagnostic step had zero recoveries completing after the preceding retained-layer backward ended, versus 16 of 18 in the earlier four-SM-only recovery test.

The hybrid case is 1.46% faster than its own full-device sync reference, with a paired-round 95% interval of 1.19-1.74% faster. Priority alone is 3.26% faster than its sync reference, with a 2.91-3.54% interval. The hybrid result does not beat priority alone or the earlier ordinary shared-SM run. These cross-configuration means are not paired estimates. Their full-device controls remain in the table to show drift.

Backward eligibility is limited to 32 SMs in the hybrid case, so it cannot simultaneously retain access to all 36 baseline SMs. The four reserved SMs prevent backward from occupying the entire device, while recovery can borrow the shared portion. Shared cache, memory bandwidth and other resources are not isolated. This test implements the proposed eligibility/priority policy, but does not establish a hardware-resource bottleneck or rule out other policies or partition-aware kernel tuning.

Both new configurations passed nine full-model correctness comparisons (three input batches times three modes), with zero maximum gradient error across all 774,090,240 parameter elements. Their SM layouts and actual stream-priority values passed runtime checks. The current code retains the original CUDA kernels and launch geometry.

[Comparison graph](../results/hybrid_sm/sm_comparison.png) | [Structured comparison](../results/hybrid_sm/comparison.json)

To regenerate the comparison:

```powershell
.\experiments\01_native_cuda_checkpointing\.venv\Scripts\python.exe experiments/01_native_cuda_checkpointing/analysis/plot.py --compare-partitions experiments/01_native_cuda_checkpointing/results/sm_partitioning/shared experiments/01_native_cuda_checkpointing/results/hybrid_sm/priority experiments/01_native_cuda_checkpointing/results/hybrid_sm/hybrid_4 experiments/01_native_cuda_checkpointing/results/sm_partitioning/partition_4 --results experiments/01_native_cuda_checkpointing/results/hybrid_sm
```

The comparison graph is [results/hybrid_sm/sm_comparison.png](../results/hybrid_sm/sm_comparison.png). The older disjoint-SM report remains a different experiment, not a test of this corrected hybrid policy.
