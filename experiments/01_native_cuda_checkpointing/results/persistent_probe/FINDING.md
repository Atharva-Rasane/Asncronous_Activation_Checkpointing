# Intra-SM SIMT and tensor probe

The [Plasticine paper](https://doi.org/10.1109/iccd53106.2021.00054) proposes compiler and runtime scheduling around persistent and elastic blocks to exploit CUDA-core and tensor-core parallelism within an SM. Its abstract reports a 15.3% system-wide throughput gain on a 2080 Ti for its evaluated workloads. That result is not a prediction for this RTX 4070 training benchmark.

`persistent_probe.cu` is a hardware feasibility check. Each 128-thread persistent CTA dedicates two warps to a dependent FP32 `FFMA` loop and two warps to a dependent FP16 `HMMA` loop. The two tasks have independent inputs and outputs. The executable compares SIMT-only, tensor-only, two concurrent streams, and both tasks inside one CTA. It checks both numerical outputs against expected values. Disassembly contains both `FFMA` and `HMMA.16816.F32`. The fused CTA reports 26 registers per thread and zero static shared memory. This is a synthetic probe, not the model's GEMM or activation recovery.

On the 36-SM RTX 4070 Laptop GPU, five sequential runs with 36 CTAs, 100,000 iterations and 20 timed repeats per run yielded these **medians of run means**. The SIMT and tensor loops perform different numbers and shapes of arithmetic operations, so their solo times **cannot be used to compare CUDA-core and tensor-core throughput**:

Per CTA and iteration, the SIMT side performs 64 scalar FMAs, while the tensor side performs two 16×16×16 matrix multiply-accumulates, equivalent to 8,192 scalar FMAs. The tensor side therefore does **128 times more multiply-add work** in this timing table.

| Mode | Time |
|---|---:|
| SIMT only | 1.17 ms |
| Tensor only | 2.83 ms |
| Two concurrent streams | 3.05 ms |
| Both warp groups in one CTA | 2.83 ms |

The combined work completes near the tensor-only time in both concurrent modes; it is much shorter than the sum of the solo times. Thus this GPU can make progress on both tasks concurrently. The persistent CTA is slightly faster than two streams in this probe, but the synthetic kernel uses almost no shared memory, has small register demand, and has no cross-task dependency. It cannot establish an expected speedup for the model's GEMMs. In particular, the table does **not** show CUDA cores outperforming tensor cores on the same multiplication.

The real next design is a **pair-level fused kernel**: one CTA or persistent CTA group owns an independent output tile of recovery forward and a backward tile; separate warps perform SIMT and tensor math, with a block barrier only where a data dependency requires it. It needs a custom tensor GEMM and a custom SIMT recovery GEMM in the same kernel. A separate graph/stream scheduler cannot force the existing cuBLASLt and CUTLASS kernels to share one CTA. Before implementation, measure whether each task can be divided into similarly sized tiles and whether the fused CTA's register and shared-memory allocation still allows enough resident blocks. A two-stream low-resource kernel already overlaps in this probe, so launch/resource tuning remains a valid alternative.

Build: `./experiments/01_native_cuda_checkpointing/build.ps1 -PersistentProbe`. Run: `./experiments/01_native_cuda_checkpointing/build/persistent_probe.exe 36 100000 20`.
