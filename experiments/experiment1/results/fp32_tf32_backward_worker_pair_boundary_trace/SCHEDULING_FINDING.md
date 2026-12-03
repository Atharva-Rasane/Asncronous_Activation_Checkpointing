# Paired recovery and backward scheduling

The original scheduler enqueued backward layer `n-1` and immediately advanced to the next loop iteration. Its next recovery graph could therefore run while that previous even backward layer was still executing. In the original FP32-forward/TF32-backward capture, the intended recovery `n-1` overlapped backward `n` in only 3 of 36 pairs. The median overlap was 0 µs.

The scheduler now waits for the even backward layer to complete before starting the next pair. In the new capture, intended pairs overlap in 36 of 36 cases. The median overlap is still only 60 µs: recovery starts about 1.15 ms before the first GEMM of its paired backward layer. The trace establishes the GPU start skew but does not establish which host or driver operation causes it.

The 30-iteration unprofiled comparison remains unfavorable: no checkpointing 27.02 ms, synchronous checkpointing 31.25 ms, asynchronous checkpointing 31.92 ms per iteration. The scheduling fix aligns the pairs logically, but their physical GEMM overlap is too short to establish a speedup. Pair timings for both captures are in `pair_overlap.csv`.
