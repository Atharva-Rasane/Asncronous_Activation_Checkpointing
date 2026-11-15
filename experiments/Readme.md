# Experiments

[Native CUDA experiment](experiment1/README.md) compares no checkpointing, synchronous checkpointing and asynchronous checkpointing. It includes timing results, correctness validation, GPU overlap profiling, model scaling, backward diagnosis, and SM-partitioning studies.

[Checkmate context experiment](experiment2/Readme.md) uses GPT-2 d36 with a 1,024-token context and compares native CUDA baseline, Checkmate synchronous, and asynchronous schedules; it includes peak memory, iteration timing, and backward timing.
