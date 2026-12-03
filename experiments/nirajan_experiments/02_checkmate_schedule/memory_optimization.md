# Experiment 2: reducing memory beyond the initial 50% pool budget

The initial implementation exposed only block intermediates to Checkmate. At batch 1, sequence length 128, that entire pool was **38.27 MiB**, out of **629.46 MiB** tracked native allocation. Halving it could therefore save only **19.14 MiB**. That small result reflected the adapter and workload, rather than a general limit on Checkmate.

## What changed

The same GPT-2 124M model, batch, sequence length, BF16 precision, native kernels, fixed inputs and fixed weights are retained. There is still no optimizer. The initial results remain in `results/native/`; new results are in `results/min_memory/`.

1. Checkmate now solves with one serial activation slot instead of five. Each policy provisions only the number of physical slots it actually needs: **one for sync, two for async**. The initial final block remains live; blocks 10 through 0 are replayed once in descending order. This reduces block-intermediate storage by **91.67% for sync** and **83.33% for async**, relative to the twelve-slot baseline.
2. The main execution context borrows the common workspace, eliminating a duplicate reservation. Baseline and sync reuse the compute context for recovery, rather than allocating an unused second context and its scratch. Async keeps a separate recovery context because it runs concurrently.
3. Workspace caps of 0, 1, 2, 3, 4 and 32 MiB were tested. **4 MiB is the smallest tested whole-MiB cap that exactly preserves the original 32-MiB-workspace gradients** on all three input batches. Smaller caps failed exact matching and were rejected. Different algorithms can change floating-point rounding; failure of exact matching alone does not establish an incorrect mathematical gradient.
4. Main-stream forward scratch shares storage with backward reduction scratch, whose lifetime is separate. After output-head backward consumes logits, four block-backward buffers reuse the logits allocation. Recovery-stream scratch remains separate to preserve overlap.
5. Validation now compares every gradient after the measured loop, as well as before timing, to catch problems with repeated slot/event reuse.

The solver reports optimal status for the constrained whole-block graph. One block buffer is a lower bound for the unchanged whole-block operators; actual recovery/backward overlap needs two live block buffers. This is not a claim of a globally minimal tensor-level implementation. Boundary residuals and output-head storage remain outside the solver decisions.

## Results on the same short input

240 measured iterations per mode, after ten warmups. Each target configuration is checked against the original native 32-MiB-workspace baseline, not merely against another optimized mode.

| Mode | Peak tracked allocation (MiB) | Block pool (MiB) | Total loop (s) | Mean iteration (ms) | Mean backward (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Optimized no-checkpoint baseline | 534.08 | 38.27 | 2.360 | 8.806 | 5.988 |
| Minimum-pool Checkmate sync | 499.00 | 3.19 | 2.850 | 10.855 | 8.115 |
| Minimum-pool Checkmate async | 506.94 | 6.38 | 2.727 | 10.342 | 7.543 |

Compared with the previous checkpoint peak of 610.32 MiB, sync saves **111.32 MiB** and async saves **103.38 MiB**. These include implementation improvements. Against the equally optimized no-checkpoint baseline, the net saving is **35.08 MiB for sync** and **27.14 MiB for async**. Async's extra workspace/scratch reduces its net saving.

The previous six-slot checkpoint runs averaged 9.597 ms sync and 9.045 ms async. The smaller pools increase replay work from seven to eleven blocks and trade time for memory. Timings are sequential measurements from separate runs; no significance claim is made. Do not attribute workspace/aliasing savings to Checkmate alone.

## Where the remaining memory goes

| Allocation | Optimized baseline (MiB) | Sync (MiB) | Async (MiB) |
| --- | ---: | ---: | ---: |
| BF16 weights | 237.42 | 237.42 | 237.42 |
| BF16 gradients | 237.42 | 237.42 | 237.42 |
| cuBLASLt workspaces | 4.00 | 4.00 | 8.00 |
| Block-intermediate pool | 38.27 | 3.19 | 6.38 |
| Boundary residuals | 2.44 | 2.44 | 2.44 |
| Logits / reused backward buffers | 12.28 | 12.28 | 12.28 |
| Other fixed buffers | 2.25 | 2.25 | 3.00 |

**Weights plus gradients already require 474.84 MiB.** The sync result is 24.16 MiB above that floor. Activation checkpointing cannot reduce those resident parameter/gradient buffers. A 50% reduction of total memory is therefore impossible for this workload while keeping both fully resident in the existing representation. Larger activation-heavy inputs would show larger absolute checkpoint savings; they were not substituted into this comparison.

The peaks count successful explicit native device allocations, including parameters, gradients and explicit workspaces. CUDA context/driver memory and allocations internal to libraries are excluded. Pools are static during measured iterations. The validation reference is destroyed before target measurement, and the allocation counter resets after warmup.

## Validation and profiling

All three input batches match loss and all 124,475,904 padded gradient elements exactly against the original native baseline. The final gradients after all 240 measured iterations also match exactly in each mode. Compute Sanitizer memcheck reports **zero errors** for the optimized minimum-pool async path. Separate long-run and profiling evidence is recorded in `results/min_memory/workspace_checks.json` and `analysis.json`.

Fresh Nsight captures confirm recovery/backward kernels overlap on two streams in both profiled async steps (5.852 and 5.862 ms), while sync has zero overlap. These diagnostic durations include profiler effects and are excluded from all reported benchmark timings; they must not be substituted for elapsed backward time.

One initial async attempt failed with an unspecified launch failure after 46 sample rows. A subsequent 240-step retry, the final 240-step run, and a separate **1,000-step stress run** completed; the latter also exactly matched all final gradients. Memcheck did not reproduce the failure. Its cause is unconfirmed and the isolated failure is retained in the diagnostic record. Failed/instrumented attempts are excluded from final timings.

## Files and reproduction

- [Summary](results/min_memory/summary.csv), [all 720 timed iterations](results/min_memory/samples.csv), and [analysis](results/min_memory/analysis.json).
- [Checkmate R/S matrices and execution plans](results/min_memory/schedule.json).
- Allocation breakdowns: [baseline](results/min_memory/base/memory_breakdown.csv), [sync](results/min_memory/sync/memory_breakdown.csv), [async](results/min_memory/async/memory_breakdown.csv).
- Each mode directory includes `configuration.json`, `validation.json`, and `postrun_validation.json`.

```powershell
.\experiments\02_checkmate_schedule\src\run.ps1
```

This defaults to two total slots, separate policy pools and 4-MiB workspaces. Use `-PoolSlots 6` to explore more retained activations, or `-WorkspaceMiB 32` to retain the larger workspace cap. Keep separate output snapshots when comparing budgets; the runner writes `results/min_memory/`.

Capture current profiles without overwriting the timing samples:

```powershell
New-Item -ItemType Directory -Force -Path experiments/nirajan_experiments/02_checkmate_schedule/build/min_memory | Out-Null
foreach ($mode in @('sync', 'async')) {
    & 'C:/Program Files/NVIDIA Corporation/Nsight Systems 2026.5.1/target-windows-x64/nsys.exe' profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --capture-range=cudaProfilerApi --capture-range-end=stop --force-overwrite=true --export=sqlite --output="experiments/nirajan_experiments/02_checkmate_schedule/build/min_memory/${mode}_overlap" .\experiments\02_checkmate_schedule\build\benchmark.exe --mode $mode --compact --workspace-mib 4 --plan "experiments/nirajan_experiments/02_checkmate_schedule/results/min_memory/$mode.plan" --steps 2 --profile --output "experiments/nirajan_experiments/02_checkmate_schedule/build/memory_probe/profile_$mode"
}
.\experiments\02_checkmate_schedule\.venv\Scripts\python.exe experiments/nirajan_experiments/02_checkmate_schedule/src/analyze.py --results experiments/nirajan_experiments/02_checkmate_schedule/results/min_memory --traces experiments/nirajan_experiments/02_checkmate_schedule/build/min_memory
```
