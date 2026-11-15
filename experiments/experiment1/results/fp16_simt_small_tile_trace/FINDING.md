# Smaller FP16 recovery tile

To reduce actual per-block shared memory, the FP16 CUDA-core recovery GEMM was rebuilt with a CUTLASS 32×32×8 thread-block tile and 32×32×8 warp tile. The workload, FP16 tensor-core backward kernels, per-layer backward graphs, and GPU-event scheduler were kept the same as the default FP16 SIMT recovery run.

| Measurement | Default recovery tile | 32×32×8 tile |
|---|---:|---:|
| Recovery static + dynamic shared memory per block | 10,304 B | 2,560 B |
| Recovery registers per thread | 122 | 94 |
| Recovery grid blocks | 32 | 512 |
| Median recovery GEMM duration in Nsight Systems | 421 µs | 2,092 µs |
| Median intended-pair GEMM overlap | 6.9 µs | 33.1 µs |
| Async GPU time per iteration, unprofiled 30-run | 16.72 ms | 18.49 ms |

The smaller tile reduces shared memory by 75% and produces more physical overlap, but it launches many more blocks and makes recovery about 5× slower. The added overlap does not compensate for that work. The two backward kernels are unchanged and request 98,304 B and 32,768 B of static-plus-dynamic shared memory per block. `sharedMemoryExecuted` in the SQLite export is a driver-set shared-memory size, not a per-block request.

The 30-iteration comparison for the small-tile variant is 12.12 ms without checkpointing, 13.73 ms with synchronous checkpointing, and 18.49 ms with async checkpointing. Approximate FP16 validation passed three inputs with loss scaling; the input-gradient relative L2 difference was about 3.54% for input 0.
