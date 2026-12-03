# Experiment 2: Checkmate schedules on native CUDA

Archived report of the initial 50% pool experiment. Current results and commands are in [README.md](README.md). The default `run.ps1` now runs the smaller-pool configuration; the reproduction section below records the earlier workflow.

Uses [Experiment 1 CUDA](../../01_native_cuda_checkpointing/README.md)'s forward/backward kernels. Model execution is native CUDA. Python runs Checkmate and analyzes outputs. Previous PyTorch results are archived in `results/legacy_pytorch/` and are superseded.

## Results

RTX 4070 Laptop GPU, randomly initialized GPT-2 124M (`d12`), batch 1, sequence length 128, BF16 weights/activations/gradients with FP32 accumulation. There are 240 measured iterations per mode after ten warmups, each mode in a separate process. Like Experiment 1 CUDA, this is a **fixed-weight forward/backward benchmark with no optimizer**.

| Mode | Peak tracked GPU allocation (MiB) | Block-intermediate pool (MiB) | Total 240 iterations (s) | Mean iteration (ms) | Mean backward (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base: no checkpointing | 629.46 | 38.27 | 2.365 | 8.812 | 5.985 |
| Checkmate sync | 610.32 | 19.14 | 2.558 | 9.597 | 6.937 |
| Checkmate async | 610.32 | 19.14 | 2.418 | 9.045 | 6.379 |

Async's mean iteration time is 5.75% lower than sync's in this run, while remaining slower than baseline. Sequential mode measurements in one run do not establish statistical significance. Every mode matched loss and all **124,475,904 padded gradient elements exactly** on each of three input batches.

[Summary](results/native/summary.csv) · [Every iteration and backward time](results/native/samples.csv) · [Analysis and profiler evidence](results/native/analysis.json)

## Checkmate integration

`src/solve.py` imports the local Checkmate checkout's `ILPSolverCVXPY` R/S memory, dependency and free constraints, then uses `schedule_from_rs` to emit register allocation, evaluation and deallocation operations. Checkmate revision: `6041c777422328bb8ceaf04b34e3f68575b76ea2`. The adapter restores binary decisions to the upstream continuous CVXPY formulation and solves with SciPy/HiGHS. It strengthens free-liveness constraints to prevent phantom frees, forbids backward recomputation, and preserves native initial-forward order. Per-block CUDA-event costs from ten calibration steps supply the objective.

The graph operates at **whole-block granularity**. As in the native runner, all block-boundary residuals remain fixed in GPU memory; Checkmate chooses whether to retain or recompute block intermediates. Weights, gradients, output head, residual boundaries, backward scratch and workspaces are outside these decisions. This is a constrained block-level Checkmate optimization, not a tensor-level optimization of the full model.

The selected **50% block-intermediate budget** allows six slots instead of twelve. One slot is reserved for async lookahead, so the serial solver budget is five slots. Both checkpoint modes provision six slots for equal memory. The solver returned optimal status for this constrained model in 0.223 seconds, selecting zero-based blocks **10, 9, 8, 6, 5, 2, 1** for replay and retaining **0, 3, 4, 7, 11** through forward. This replaces Experiment 1's hand-selected alternating policy.

Sync executes Checkmate's emitted evaluation order on the main stream. Async moves each replay one backward operation earlier and submits it on the recovery stream. The adapter recomputes physical register lifetimes after reordering and checks both plans against the six-slot budget. Ready/consumed events protect cross-stream reads and slot reuse. Both modes execute exactly the same seven replay blocks and twelve backward blocks.

[R/S matrices, cost model, emitted schedule and plans](results/native/schedule.json) · [Sync plan](results/native/sync.plan) · [Async plan](results/native/async.plan)

## Measurement definitions

- **Iteration:** synchronized host wall time for forward, backward, embedding-gradient bookkeeping, loss reduction/transfer and final synchronization. Gradient clearing is excluded. Forward/backward CUDA-event intervals are saved per iteration.
- **Backward:** CUDA-event interval after forward through backward, including recomputation, embedding gradients and loss reduction/transfer. No host synchronization separates forward from backward. All replay results are consumed before the end event and all GPU work joins before wall timing ends.
- **Total:** the 240-iteration loop's wall time, including gradient clearing, CSV output and bookkeeping. Setup, solver, validation, calibration, warmup and profiling are excluded. Sum of individual iteration times is reported separately. This is not training to convergence.
- **Peak memory:** high-water counter over explicit successful native `cudaMalloc`/`cudaFree` calls. Includes weights, gradients, activation/scratch pools and explicit cuBLASLt workspaces. The validation baseline is destroyed before target measurements, and the peak resets after warmup. Training uses fixed preallocated pools. **Excludes context/driver memory and internal library allocations**; it is not total process VRAM or `nvidia-smi` usage. Host validation buffers are excluded.
- **Budget:** 50% refers to block intermediates, not total GPU memory. Fixed storage limits total tracked memory reduction to 3.04%. The block footprint is 3,344,384 bytes, verified against the actual allocation difference between modes.
- **Profiling:** separate Nsight Systems captures contain actual CUDA kernels and NVTX ranges. Correlation IDs attribute launches to recovery/backward; unions of GPU intervals are intersected. Async has **1.031 and 1.036 ms** of physical overlap in two captured steps; sync has **0 ms** in both. Profiler timings are excluded from benchmark samples. Summing overlapping kernel durations does not measure elapsed backward time.

Local Nsight reports/SQLite exports are in ignored `build/{sync,async}_overlap.{nsys-rep,sqlite}`. Extracted evidence is saved in `results/native/analysis.json`.

## Reproduce

From the repository root with the existing CUDA 12.4 / Visual Studio 2022 setup:

```powershell
python -m venv experiments/nirajan_experiments/02_checkmate_schedule/.venv
.\experiments\02_checkmate_schedule\.venv\Scripts\python.exe -m pip install -r experiments/nirajan_experiments/02_checkmate_schedule/src/requirements.txt
.\experiments\02_checkmate_schedule\src\run.ps1
```

`run.ps1` builds the native executable, measures/calibrates baseline, solves Checkmate, measures sync/async and combines outputs. Use `-SkipBuild` to reuse the executable. Neither TensorFlow nor PyTorch executes the model.

Capture separate profiles after solving:

```powershell
foreach ($mode in @('sync', 'async')) {
    & 'C:/Program Files/NVIDIA Corporation/Nsight Systems 2026.5.1/target-windows-x64/nsys.exe' profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --capture-range=cudaProfilerApi --capture-range-end=stop --force-overwrite=true --export=sqlite --output="experiments/nirajan_experiments/02_checkmate_schedule/build/${mode}_overlap" .\experiments\02_checkmate_schedule\build\benchmark.exe --mode $mode --plan "experiments/nirajan_experiments/02_checkmate_schedule/results/native/$mode.plan" --steps 2 --profile --output "experiments/nirajan_experiments/02_checkmate_schedule/results/native/profile/$mode"
}
.\experiments\02_checkmate_schedule\.venv\Scripts\python.exe experiments/nirajan_experiments/02_checkmate_schedule/src/analyze.py
```
