# Async performance tuning at d36 / 1,024 tokens

The larger workload does not reproduce the earlier 4–6% async advantage. Balanced measurements currently show a 1.5–2.3% advantage. The useful implementation change is to stop checkpoint replay once the saved intermediates through GELU have been rebuilt: the final projection and residual output are already represented by the retained block boundaries and backward does not read the replayed output. This optimization applies equally to sync and async. The full original forward pass and all backward kernels remain the same.

## Candidates

All candidates use native CUDA, d36, batch 1, 1,024 tokens and the 18-slot activation limit. Each passes three input-batch gradient comparisons plus a final full gradient/loss comparison. Separate-run timings below are descriptive; they do not isolate thermal or clock drift.

| Candidate | Mean async iteration (ms) | Measured iterations | Outcome |
| --- | ---: | ---: | --- |
| Original full replay | 227.577 | 120 | Reference |
| CUDA Graphs, full replay | 227.207 | 24 | No meaningful gain; optional |
| Spread checkpoint layout, full replay | 227.444 | 36 | No meaningful gain; optional |
| Two-layer lookahead, full replay | 228.915 | 36 | Slower; optional |
| Replay early stop | 220.994 | 36 | Adopted for sync and async |
| Replay early stop, default stream priority | 221.127 | 120 | Confirmed in longer run |
| Replay early stop, backward stream priority | 219.959 | 120 | Optional; separate run cannot establish the priority effect |

The solver still uses measured full-block forward costs as a conservative approximation for replay. It solves the block-intermediate retention problem; it does not optimize individual tensors or predict interference between concurrent kernels.

## Balanced comparison

One runner reuses a single 18-slot physical allocation pool for both policies so that both fit in VRAM. Each of 12 rounds contains ten sync and ten async iterations; their order alternates by round, with two excluded warmups on each switch. Both policies use identical weights, inputs, replay early stopping and memory provision. Exact full-gradient/loss checks pass for both policies in the first and last rounds. Confidence intervals resample paired round means 10,000 times, seed 42.

| Configuration | Sync mean (ms) | Async mean (ms) | Async advantage | 95% paired interval |
| --- | ---: | ---: | ---: | ---: |
| Default priority | 234.887 | 231.305 | 1.53% | 1.03–1.94% |
| Backward priority | 229.884 | 224.609 | 2.29% | 1.96–2.57% |

The GPU reached 86°C and reported software thermal slowdown during the longer default-priority run. Absolute iteration time increased within both comparisons. Pairing helps account for drift within each run; the difference between the two priority configurations is still not a paired estimate of a priority benefit. These results do not support a large async speedup on this workload.

## Evidence and reproduction

- [Paired statistics and validation](results/performance_tuning/comparison.json)
- [Default-priority samples](results/performance_tuning/early_stop/async/paired_samples.csv)
- [Priority samples](results/performance_tuning/priority/async/paired_samples.csv)
- [Thermal observation](results/performance_tuning/thermal_observation.json)
- Candidate CSVs, configuration and validation are preserved under `results/performance_tuning/candidates/`.

```powershell
.\experiments\02_checkmate_schedule\src\run.ps1 -Paired
.\experiments\02_checkmate_schedule\src\run.ps1 -Paired -BackwardPriority
```

Default execution uses early stopping. `-FullReplay` restores the previous replay behavior. `-CudaGraphs`, `-CheckpointLayout spread`, and `-PrefetchDistance 2` reproduce the other candidates. Paired comparison currently uses eager execution.
