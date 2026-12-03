# Fused MLP layer prototype

This is a focused test of fusion, not a fused implementation of all seven model families. It computes one independent 512-wide × 128-row FP16 linear forward and one linear backward (`dX` and `dW`) on an RTX 4070 Laptop GPU. All three schedules use WMMA Tensor Core arithmetic, FP32 accumulation, the same inputs, and FP32 outputs:

1. **Serial:** separate forward, `dX`, and `dW` kernels, with backward waiting for forward.
2. **Two streams:** the same three kernels, with forward on one stream and `dX`/`dW` on the other.
3. **Fused:** one warp-specialized kernel containing forward and backward work.

Validation found zero maximum absolute difference between the separate and fused outputs for forward, `dX`, and `dW`. The fused kernel recorded positive forward/backward warp-lifetime overlap in all 32 blocks, median 54,063 SM clock cycles. Warp lifetimes overlapping does not prove same-cycle issue on different execution units.

| Independent run | Serial median | Two-stream median | Fused median | Median paired fused − two-stream |
|---|---:|---:|---:|---:|
| 1 | 158.4 µs | 102.7 µs | 103.6 µs | +3.5 µs |
| 2 | 150.0 µs | 112.6 µs | 116.7 µs | +4.2 µs |
| 3 | 153.0 µs | 113.8 µs | 116.1 µs | +5.2 µs |
| 4 | 184.8 µs | 77.8 µs | 121.5 µs | +42.0 µs |

Each run used 20 warmup passes and 101 rounds with rotating schedule order. The GPU clocks and timing varied across runs. Fusion beat serial launches, but it did **not** beat the two-stream schedule in any of the four runs. The first three paired differences were small (3.5–5.2 µs); the fourth was much larger. This does not rule out a better-tuned fused kernel.

The Nsight capture (`fused_mlp_probe.nsys-rep`; Nsight trace, not in git) labels `SERIAL separate WMMA`, `TWO STREAMS separate WMMA`, and `FUSED one kernel WMMA`. In its profiled sample, the forward, `dX`, and `dW` kernels took 18.9, 29.9, and 21.6 µs separately; the fused kernel took 85.1 µs. Individual kernel durations cannot be added to predict two-stream wall time because independent kernels may overlap.

Reproduce with `./experiments/nirajan_experiments/03_pytorch_stream_overlap/build_fused.ps1`, then `./experiments/nirajan_experiments/03_pytorch_stream_overlap/fused_mlp_probe.exe --warmup 20 --repeats 101 --output experiments/nirajan_experiments/03_pytorch_stream_overlap/results/fused_mlp_run_1.csv`. The four [sample CSVs](fused_mlp_run_1.csv) through `fused_mlp_run_4.csv` contain every round.
