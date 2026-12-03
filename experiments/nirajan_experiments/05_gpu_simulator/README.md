# 05: GPU scheduling simulator

This is a discrete-event model of an RTX 4070 Laptop GPU (36 SMs) running the **exact** stream/event
schedules of experiments 01 and 02. It answers "what if" questions about scheduling in about 0.1 s per
run, without a GPU.

```bash
uv run python experiments/nirajan_experiments/05_gpu_simulator/validate.py   # calibrate + compare with measurements, ~3 s
uv run pytest experiments/nirajan_experiments/05_gpu_simulator                # engine and schedule tests
```

## How it works

| File | What it models |
| --- | --- |
| `gpusim.py` | SMs with a resource budget, kernels as `blocks × block_time` with a per-SM residency limit (waves), in-order streams, CUDA event semantics, stream priorities, and an optional `interference` slowdown for co-running streams |
| `workload.py` | llm.c GPT-2 forward/backward kernel sequence, sized from tensor shapes (tile heuristic, FLOP/byte block times) |
| `schedules.py` | Line-by-line translations of `benchmark.cu` `Runner::step` (exp 01) and `ScheduledRunner::enqueue` (exp 02, reading the real Checkmate `.plan` files) |
| `validate.py` | Fits **one** scale factor per configuration to the measured *base forward* time; everything else is a prediction |

## Results (`results/validation.json`)

| | exp 01: 124M (d12), T=128 | exp 02: 774M (d36), T=1024 |
| --- | ---: | ---: |
| Base backward: measured / simulated | 6.08 / 4.96 ms (−19%) | 132.8 / 131.3 ms (−1.1%) |
| Sync backward: measured / simulated | 7.46 / 6.02 ms (−19%) | 160.0 / 155.7 ms (−2.7%) |
| Async backward: measured / simulated | 6.97 / 5.40 ms (−23%) | 154.9 / 154.9 ms (−0.1%) |
| **Recompute hidden by async**, measured | **35%** | **18%** |
| **Recompute hidden by async**, simulated | **58%** | **4%** |
| Simulated hidden, with interference 0.1 / 0.25 | 46% / 29% | 3.5% / 3.5% |

### Interpretation

1. **The kernel model is reasonable at large scale.** Calibrating on forward alone predicts the 774M
   backward within 3%. At 124M/T=128 it underestimates backward by about 20%. Small kernels there are
   dominated by fixed overheads that the model only approximates (2 µs per kernel).
2. **At small scale, idle SMs explain more overlap than actually happens.** Pure SM sharing predicts
   58% hidden versus 35% measured. A 10–25% slowdown of co-running blocks reproduces the measurement.
   This is consistent with the kernel stretching measured in `01_native_cuda_checkpointing/notes/backward_diagnosis.md`.
3. **At large scale, SM-slot sharing cannot explain the measured overlap.** The model says the GPU is full
   (4% hidden), yet 18% was hidden in reality. The likely missing mechanism: an SM has *separate* budgets
   for registers, shared memory and threads. A GEMM block limited by shared memory still leaves room for
   elementwise blocks, and DRAM-bound and tensor-core-bound kernels use different units. The model's
   single resource pool cannot represent that complementarity.

## Known limitations (and what v2 should do)

- **One resource per SM.** Next step: use the per-resource occupancy limits that Nsight Compute already
  reports (`launch__occupancy_limit_{registers,shared_mem,warps,blocks}` in
  `01_native_cuda_checkpointing/results/shape_sweep/launches/*_raw.txt`).
- **DRAM bandwidth** is a fixed per-SM share rather than a shared pool. A fluid bandwidth model would
  capture memory-bound kernels speeding up when alone and slowing down together.
- **Block counts are approximate.** Against Nsight data for d6/T=128, the model has 5.8 vs 7.8 forward
  waves and 11.5 vs 18.1 backward waves. It omits split-K and bias-reduction kernels.
- **Interference** is a single global knob applied at block dispatch, not a mechanism.
- Hardware peak numbers are rough. Only their ratio matters after calibration.
