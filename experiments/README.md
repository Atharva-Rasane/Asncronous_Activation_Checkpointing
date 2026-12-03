# Experiments

[Native CUDA experiment](01_native_cuda_checkpointing/README.md) compares no checkpointing, synchronous checkpointing and asynchronous checkpointing. It includes timing results, correctness validation, GPU overlap profiling, model scaling, backward diagnosis, and SM-partitioning studies.

[Checkmate context experiment](nirajan_experiments/02_checkmate_schedule/README.md) uses GPT-2 d36 with a 1,024-token context and compares native CUDA baseline, Checkmate synchronous, and asynchronous schedules; it includes peak memory, iteration timing, and backward timing.

Experiments 04–07 are Python and run with `uv` from the repository root (see the root README):
[CPU reference](nirajan_experiments/04_cpu_reference/README.md), [GPU simulator](nirajan_experiments/05_gpu_simulator/README.md),
[ZeRO on CPU](nirajan_experiments/06_zero_cpu/README.md), and the [checkpointing benchmark](nirajan_experiments/07_checkpoint_bench/README.md)
for real GPUs and the Delta cluster. [ZeRO on GPUs](nirajan_experiments/08_zero_async/README.md) extends 06 to
multi-GPU nodes and is where ZeRO-3 prefetch and async recompute will be combined.
