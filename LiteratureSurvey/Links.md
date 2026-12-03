
[PaReprop](PaReprop.md): https://arxiv.org/pdf/2306.09342

- [Async-Checkpoint: Redesigning Gradient Checkpointing with Asynchronous Execution](https://dl.acm.org/doi/pdf/10.1145/3832810.3832892) (Ma et al., ICPP 2026). [Figure 2 on synchronous and dual-stream execution](reference-images/async-checkpoint-figure-2.png).
- [Checkmate: Breaking the Memory Wall with Optimal Tensor Rematerialization](https://proceedings.mlsys.org/paper_files/paper/2020/hash/0b816ae8f06f8dd3543dc3d9ef196cab-Abstract.html) (MLSys 2020). The tensor rematerialization solver used in Experiment 4.
- [Automatic Horizontal Fusion for GPU Kernels](https://www.cs.toronto.edu/~fanl/papers/hfuse-cgo22.pdf) (CGO 2022). Related work for the [Experiment 3 fused MLP prototype](../experiments/nirajan_experiments/03_pytorch_stream_overlap/results/FUSED_MLP_FINDING.md), which combines independent forward and backward work in one kernel.
