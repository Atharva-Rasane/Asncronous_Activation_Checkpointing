# Small fused recovery/backward experiment

Shape: 8 layers, width 512, 128 rows, FP16 storage, RTX 4070 Laptop GPU. Each odd backward layer and the preceding checkpoint recovery run in one 128-thread CUDA block grid: warps 0–1 recover the forward preactivation, while warps 2–3 compute backward dX and dW with WMMA Tensor Core instructions. The even layer still uses its captured cuBLASLt backward graph. There are 32 blocks per fused launch.

## What happened

| Recovery implementation | Median fused kernel (Nsight) | Median per-CTA warp-interval overlap | Median async GPU time, 20 comparison rounds |
|---|---:|---:|---:|
| SIMT CUDA cores | 1,059 µs | 237k SM cycles | 3.210 ms |
| WMMA Tensor Cores | 84.8 µs | 45.5k SM cycles | 0.738 ms |

The overlap was positive in all 128 sampled CTAs in each mode (4 pairs × 32 CTAs). In SIMT mode, the backward warp interval fits entirely inside recovery; the median recovery interval is 1.72 million SM cycles and the backward interval is 237k cycles. In Tensor Core mode, the **recovery** interval fits inside backward; the median intervals are 45.6k and 108k cycles respectively. These are clock intervals for warps in the same CTA, on the same SM. They establish overlapping warp lifetimes, not same-cycle instruction issue.

The Nsight GPU-wide samples align with the timing shift: median Tensor Active during fused kernels rose from 0% (SIMT mode, dominated by a long recovery tail) to 5% (Tensor Core mode); median SM Issue rose from 3% to 8%. GPU counters are sampled and cannot isolate each warp group's issue cycles.

All three validation inputs passed against the no-checkpoint reference. The SIMT mode's largest relative L2 error was 0.00101 in input gradients. The Tensor Core mode matched the reference exactly in the three reported outputs for those inputs.

This proves the small fused approach can keep recovery and backward resident together, and Tensor Core recovery removes the long SIMT tail. It **does not yet beat** the existing sync checkpoint path: in the 20-round Tensor Core run, median async time was 0.738 ms versus 0.522 ms for sync checkpoint, and 0.445 ms with no checkpointing. The custom WMMA GEMMs, conversion kernel, and scheduling are a prototype, so these timings do not establish a limit for a tuned implementation.

## Artifacts

- [Tensor Core recovery timeline](fused_pair_timeline.html) and Nsight report (`fp16_fused_pair_tensor_forward_small_trace.nsys-rep`; Nsight trace, not in git)
- [SIMT recovery timeline](../fp16_fused_pair_small_trace/fused_pair_timeline.html) and Nsight report (`fp16_fused_pair_small_trace.nsys-rep`; Nsight trace, not in git)
- [Tensor Core 20-round samples](../fp16_fused_pair_tensor_benchmark/comparison.csv) and [SIMT 20-round samples](../fp16_fused_pair_simt_benchmark/comparison.csv)
- [Per-CTA warp intervals](fused_warp_intervals.csv)

Reproduce with `./experiments/01_native_cuda_checkpointing/build.ps1 -TinyFp16FusedPair`, then `./experiments/01_native_cuda_checkpointing/build/tiny_fp16_fused_pair.exe --fused-forward-tensor --layers 8 --width 512 --tokens 128 --warmup 10 --iterations 20 --profile-mode async --output experiments/01_native_cuda_checkpointing/results/fp16_fused_pair_tensor_benchmark`.
