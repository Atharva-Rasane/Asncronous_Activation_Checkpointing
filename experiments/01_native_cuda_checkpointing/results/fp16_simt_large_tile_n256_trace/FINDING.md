# Larger FP16 CUDA-core recovery tile

The FP16 recovery GEMM's CUTLASS thread-block tile was changed from the default 128×128×8 to 128×256×8, enlarging the dimension that spans the 4096-wide matrix. The model shape, FP16 tensor-core backward GEMMs, per-layer backward graphs, and GPU-event scheduler stayed the same. The earlier 256×128×8 attempt enlarged the already-128 dimension, left the launch at 32 blocks, and is not the comparison used here.

| Measurement | Default tile | 128×256×8 tile |
|---|---:|---:|
| Recovery grid blocks | 32 | 16 |
| Recovery static + dynamic shared memory per block | 10,304 B | 18,496 B |
| Recovery registers per thread | 122 | 124 |
| Median recovery GEMM duration in Nsight Systems | 421 µs | 2,070 µs |
| Median intended-pair GEMM overlap | 6.9 µs | 2,040 µs |
| Async GPU time per iteration, unprofiled 30-run | 16.72 ms | 20.26 ms |

The larger tile achieves substantial physical overlap, but does not improve absolute throughput compared with the default tile. In the large-tile capture, backward `nn` GEMMs that intersect recovery have a median GPU event duration of **2,297 µs** (36 kernels), while those that do not intersect recovery have a median of **315 µs** (36 kernels). These event durations include time before all thread blocks are admitted; they do not imply tensor arithmetic itself became seven times slower. Odd/even layer position and cache state also differ.

A controlled schedule test added after this capture runs the **same** large-tile recovery and backward kernels with two event schedules: overlapping and serialized recovery after the paired odd backward graph. Thirty alternating rounds measured 19.83 ms for overlap and 21.52 ms for serialized, a mean 1.69 ms saving (24/30 rounds favored overlap). Thus overlap **does hide work** for this tile, although the tile's 2.07 ms recovery GEMM makes it slower overall than the default tile. [Raw paired samples](../fp16_large_tile_schedule_ab_30/schedule_comparison.csv).

In a separate metrics-enabled capture, the median sampled Tensor Active metric during the middle of overlap with the odd backward GEMM was 6%, versus 44% during the even backward GEMM without recovery. DRAM Read Bandwidth was about 11% of peak during recovery. This is evidence of low tensor utilization during simultaneous execution, not proof that DRAM bandwidth is saturated or that a specific hardware queue is responsible. [Metrics timeline](../fp16_large_tile_overlap_metrics_trace/split_timeline_metrics.html).

The unprofiled 30-iteration comparison for the large-tile variant is 12.53 ms without checkpointing, 14.31 ms with synchronous checkpointing, and 20.26 ms with async checkpointing. Approximate FP16 validation passed all three inputs with loss scaling. The [timeline](split_timeline.html) shows the recovery and backward GEMMs running together.
