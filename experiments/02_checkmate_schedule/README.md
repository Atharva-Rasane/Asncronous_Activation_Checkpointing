# Experiment 2: Checkmate at GPU-scale memory

This experiment uses Experiment 1's native CUDA kernels with GPT-2 d36 (774M parameters), a 1,024-token context, batch size 1, BF16 weights/activations/gradients and FP32 accumulation. It compares no checkpointing, synchronous Checkmate, and asynchronous Checkmate. Weights are fixed and no optimizer runs.

## Current results

Each mode completed 120 measured iterations after ten warmups. Checkmate had an 18-slot total budget: 17 synchronous slots plus one async lookahead slot.

Checkpoint replay now stops after rebuilding the intermediates through GELU. The final projection and output residual are already saved at block boundaries and are not needed by backward. The same early stop applies to sync and async. All initial forward and backward kernels are unchanged.

| Mode | Peak tracked allocation (GiB) | Block activation pool (GiB) | Total loop (s) | Mean iteration (ms) | Mean forward (ms) | Mean backward (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| No checkpointing | 6.055 | 2.725 | 24.619 | 198.811 | 65.931 | 132.828 |
| Checkmate sync | 4.617 | 1.287 | 27.892 | 226.112 | 66.108 | 159.969 |
| Checkmate async | 4.693 | 1.362 | 27.288 | 221.127 | 66.140 | 154.950 |

Compared with the baseline, peak tracked allocation fell by **1.438 GiB (23.7%)** with sync and **1.362 GiB (22.5%)** with async. The activation pool itself fell by 52.8% and 50.0%, respectively. Async used one more activation slot than sync and finished 120 iterations 0.60 seconds sooner, while using 77.5 MiB more peak allocation. The table describes separate sequential runs.

The longer, alternating 12-round comparison found a **1.53% async advantage** at default priority (paired 95% interval 1.03–1.94%). Backward priority measured 2.29% (1.96–2.57%) in a separate comparison. The GPU reported software thermal slowdown at 86°C, and absolute timings drifted during both comparisons. These measurements do not support a large async speedup on this workload. [Tuning candidates, paired samples and limitations](performance_tuning.md).

Async follows Experiment 1's native pipeline: replay layers are queued in descending backward-demand order, one backward layer before use, on a dedicated recovery stream. CUDA ready/consumed events guard activation-slot reuse. The earlier full-replay Nsight capture measured 18.69 ms mean physical recovery/backward overlap per step; sync measured zero. Those historical traces are preserved in the [full-replay analysis](results/context_1024_d36/analysis.json); they are not attached to the new early-stop timing dataset.

The GPU has 8 GiB reported capacity. During the baseline run, `nvidia-smi` showed about 6.45 GiB in use, while the benchmark's explicit-allocation high-water mark was 6.055 GiB. The tracked figure includes weights, gradients, activation/scratch pools and explicit workspaces; it excludes CUDA context/driver and internal library allocations. The three 32-MiB cuBLASLt workspaces and 774M-parameter model make the baseline a multi-GiB workload, unlike the earlier d12/512 run.

Total loop time includes gradient clearing and CSV bookkeeping. Iteration time excludes clearing. Backward time spans backward, checkpoint replay, embedding gradients, and loss reduction/transfer; all work joins before timing ends.

All 774,090,240 padded gradient elements matched exactly in each mode for three validation inputs and after all 120 measured iterations. Losses also matched, including the first and last paired rounds under both policies. Checkmate optimizes whole-block intermediate tensors; boundary residuals and other fixed allocations stay resident. Its binary Checkmate/HiGHS model selects 19 of 36 blocks for replay. Full-forward costs conservatively approximate early-stop replay costs; the actual solver input is saved as `solver_costs.csv` beside the schedule.

## Results and reproduction

- [Current summary](results/context_1024_d36_early_stop/summary.csv)
- [Every measured iteration](results/context_1024_d36_early_stop/samples.csv)
- [Checkmate schedule and memory budget](results/context_1024_d36_early_stop/schedule.json)
- [Memory/timing analysis and correctness checks](results/context_1024_d36_early_stop/analysis.json)
- [Earlier d12, 512-token run](results/context_512/summary.csv)

Run from the repository root:

```powershell
.\experiments\02_checkmate_schedule\src\run.ps1
```

Defaults are d36, 1,024 tokens, 120 iterations, 18 slots and replay early stopping. Use `-Paired` for the balanced comparison and `-FullReplay` to reproduce the previous replay behavior. Other tuning switches are documented in [performance_tuning.md](performance_tuning.md). Experiment 1 remains the standalone native CUDA baseline and kernel implementation.
