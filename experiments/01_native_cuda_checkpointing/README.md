> New: [124M versus 774M model-size comparison and separate backward timings](notes/model_scaling.md). This 124M benchmark was rerun after consolidating the CUDA experiment into `experiments/01_native_cuda_checkpointing`.

# Experiment 1: native CUDA checkpointing

## Layout

| Path | Contents |
| --- | --- |
| `build.ps1` | Builds every executable (switches select the variant). Output goes to `build/` (git-ignored). |
| `src/` | CUDA sources. `benchmark.cu` is the GPT-2 base/sync/async driver; `identical_layers.cu` and `tiny_async.cu` are the Dense→GELU variants; `*.cuh`/`*.h` are shared helpers. |
| `analysis/` | Python scripts for sweeps, Nsight analysis and plotting. They read `results/` and `build/` relative to this experiment folder. |
| `notes/` | Write-ups of individual findings (model scaling, SM partitioning, backward diagnosis, ...). |
| `results/` | Measured CSV/JSON/PNG outputs. |

llm.c and cutlass are in [`third_party/`](../../third_party/README.md) at the repository root.

The new [FP8 forward / FP16 backward proof of concept](results/mixed_precision/report.md) uses native SM 8.9 FP8 GEMMs and FP16 backward. [Graph](results/mixed_precision/bar_graph.png). The [1024-wide comparison](results/mixed_precision/width1024/report.md) includes its own graph and validation. Build with build.ps1 -MixedPrecision.

The current simplified experiment uses [identical Dense -> GELU layers](notes/identical_layers.md). The [new bar graph](results/identical_layers/bar_graph.png), validation, timings, and launch counts are in results/identical_layers. Launch configurations were verified to repeat across all 16 layers.

[Calibrated SM allocations and deeper prefetch](results/identical_layers/sm_optimization/report.md) test the minimum backward SM budget and permit backward slowdown to improve total async time, including 24 backward / 12 forward. Separate confirmations and calibration curves are included.

Follow-up: [actual kernel launch thread counts, wave fitting, and a 350M/256-token comparison](notes/shape_fit.md). Includes a separate 240-sample confirmation with a measurable baseline/sync backward gap.

The earlier GPT-2 comparison is [results/bar_graph.png](results/bar_graph.png).

| Mode | Total measured iteration time (s) | Mean iteration (ms) | Mean backward (ms) | Sample SD (ms) |
| --- | ---: | ---: | ---: | ---: |
| No checkpointing | 1.043 | 8.683 | 6.078 | 0.960 |
| Synchronous | 1.210 | 10.083 | 7.457 | 1.074 |
| Asynchronous | 1.145 | 9.538 | 6.973 | 1.098 |

Async was 5.40% faster than sync in this rerun. A paired-round bootstrap gives a 95% interval of 2.59% to 8.06% faster (12 balanced rounds, 120 samples per mode). It remains slower than the no-checkpoint baseline. Total sums the 120 measured iteration wall times and excludes validation and warmup.

A separate Nsight Systems trace confirms simultaneous recovery/backward GPU kernels in all four profiled async steps: 0.765 to 0.962 ms of physical kernel overlap per step. Kernel launches were attributed through CUDA correlation IDs and Recovery/Backward NVTX ranges, then their device-time intervals were intersected across streams. These profiling timings are not used for the bar graph. The trace is in ignored `build/native_overlap.nsys-rep` / `.sqlite`, with the extracted measurements recorded in `results/analysis.json`.

Build and run from the repository root. Set up the optional Python tools for plots and analysis once:

```powershell
python -m venv experiments/01_native_cuda_checkpointing/.venv
.\experiments\01_native_cuda_checkpointing\.venv\Scripts\python.exe -m pip install -r experiments/01_native_cuda_checkpointing/requirements.txt
```

```powershell
.\experiments\01_native_cuda_checkpointing\build.ps1
.\experiments\01_native_cuda_checkpointing\build\benchmark.exe
.\experiments\01_native_cuda_checkpointing\.venv\Scripts\python.exe experiments/01_native_cuda_checkpointing/analysis/plot.py
```

The native executable needs CUDA and NVIDIA libraries, with no Python or PyTorch runtime. Python is used only to draw the plot and analyze recorded timings. This Windows build targets the installed CUDA 12.4 / Visual Studio 2022 toolchain and RTX 4070 Laptop (SM 8.9). Use `build.ps1 -Upstream` for the upstream trainer, or `build.ps1 -Smoke` for the original upstream smoke check.

`benchmark.cu` reuses GPT-2 CUDA kernels from [karpathy/llm.c](https://github.com/karpathy/llm.c), MIT license, pinned at `f1e2ace651495b74ae22d45d1723443fd00ecd3a`. The independent `llm.c/` checkout has one local change: the attention-backward softmax kernel now launches on the passed stream instead of implicitly using the default stream. The experiment driver keeps block boundaries explicit rather than using upstream's fusion across successive blocks.

All three modes share a randomly initialized GPT-2 124M, fixed inputs/weights, batch 1, sequence length 128, BF16 weights/activations/gradients and FP32 matrix accumulation. Baseline retains all block activations. Both checkpoint modes retain odd block activations and block-boundary residuals, discard even block intermediates, and replay all six even blocks using exactly the same `block_forward` function. Two reusable recovery buffers replace the six discarded blocks. The mode-specific allocations are 135,264,772 bytes for baseline and 115,198,468 bytes for each checkpoint mode; these are allocation accounting, not isolated peak-memory measurements, and exclude shared weights/gradients.

Sync replays a checkpoint immediately before its backward on the main stream. Async primes the highest checkpoint on a nonblocking recovery stream and then pipelines preceding recoveries with the current/next block backward. Ready/consumed CUDA events protect each reused buffer. Recovery has its own activation scratch, cuBLASLt handle, and workspace. All work joins before the timing ends. There are no host worker threads, graph capture, early-stop differences, or reduced recovery work in async.

Before timing, three input batches each passed full loss/gradient comparisons for all modes: all 124,475,904 padded gradient elements matched the native baseline exactly, with zero maximum absolute error. This validates the scheduling and recomputation against the same native implementation; it is not an independent mathematical gradient check. Weights are fixed and no optimizer is run. Timing includes forward, backward, embedding-gradient host bookkeeping, loss reduction/transfer, and device synchronization. Gradient clearing, input transfers, allocations and validation are outside timing. Ten warmup steps per mode precede measurement; six permutations of mode order repeat twice.

Outputs:

- `bar_graph.png`: the current three-mode comparison, with sample SD error bars.
- `summary.csv`, `samples.csv`: summary and raw measurements.
- `validation.json`: setup, allocation accounting and full gradient checks.
- `analysis.json`: paired-round speed comparison and diagnostic operation-window overlap.
- `operation_windows.csv`: CUDA-event recovery/backward windows from separate traced steps. These windows include submission gaps and alone do not prove simultaneous GPU kernels.


To reproduce the overlap check with Nsight Systems installed, run the profiler against a short, separate benchmark and regenerate the analysis:

```powershell
& 'C:/Program Files/NVIDIA Corporation/Nsight Systems 2026.5.1/target-windows-x64/nsys.exe' profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --force-overwrite=true --export=sqlite --output=experiments/01_native_cuda_checkpointing/build/native_overlap .\experiments\01_native_cuda_checkpointing\build\benchmark.exe --rounds 1 --steps 2 --output experiments/01_native_cuda_checkpointing/build/profile_check
.\experiments\01_native_cuda_checkpointing\.venv\Scripts\python.exe experiments/01_native_cuda_checkpointing/analysis/plot.py
```


See [the 774M kernel-level backward diagnosis](notes/backward_diagnosis.md): matched backward kernels stretch during async execution even though recovery is ready before use.

[Disjoint-SM experiment](notes/sm_partitioning.md): actual Green Context partitions, physical SM-ID verification, and 774M comparisons for shared, 4/32 and 8/28 SM allocations.

[Hybrid SM policy](notes/hybrid_sm.md): 32 shared SMs with backward priority, four recovery-only SMs, and recovery allowed to borrow all 36. This is distinct from the previous disjoint split.
