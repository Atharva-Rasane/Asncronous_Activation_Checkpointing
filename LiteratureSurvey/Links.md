
[PaReprop](PaReprop.md): https://arxiv.org/pdf/2306.09342

- [Async-Checkpoint: Redesigning Gradient Checkpointing with Asynchronous Execution](https://dl.acm.org/doi/pdf/10.1145/3832810.3832892) (Ma et al., ICPP 2026). [Figure 2 on synchronous and dual-stream execution](reference-images/async-checkpoint-figure-2.png).
- [Checkmate: Breaking the Memory Wall with Optimal Tensor Rematerialization](https://proceedings.mlsys.org/paper_files/paper/2020/hash/0b816ae8f06f8dd3543dc3d9ef196cab-Abstract.html) (MLSys 2020). The tensor rematerialization solver used in Experiment 4.
- [Automatic Horizontal Fusion for GPU Kernels](https://www.cs.toronto.edu/~fanl/papers/hfuse-cgo22.pdf) (CGO 2022). Related work for the [Experiment 3 fused MLP prototype](../experiments/nirajan_experiments/03_pytorch_stream_overlap/results/FUSED_MLP_FINDING.md), which combines independent forward and backward work in one kernel.

- [Tacker: Tensor-CUDA Core Kernel Fusion for Improving the GPU Utilization while Ensuring QoS](https://ieeexplore.ieee.org/document/9773253/) (HPCA 2022). Fuses independent kernels to use CUDA cores and Tensor Cores together.
- [CoTC-SpMM: A Cooperative Tensor–CUDA Cores Scheme for Efficient Sparse Matrix Multiplication](https://icpp2026.github.io/schedule/) (ICPP 2026). Related work that uses both types of cores for sparse matrix multiplication.

## GPU compute and kernel concurrency

- [NVIDIA CUDA C++ Programming Guide, Concurrent Kernel Execution](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-c-programming-guide/index.html#concurrent-kernel-execution). CUDA streams and the hardware limits on concurrent kernels.
- [NVIDIA Matrix Multiplication Background User’s Guide](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/). GEMM tiling, arithmetic intensity, and thread-block waves.
- [Fasi et al., Matrix Multiplication in Multiword Arithmetic](https://doi.org/10.1137/21M1465032) (SIAM Journal on Scientific Computing, 2023). FP16 GEMM scaling on V100 and A100. [Author manuscript, Figure 4.1](https://eprints.maths.manchester.ac.uk/2862/3/fhlm22-R1.pdf#page=11).
- [Ambati and Diep, AMD MI300X GPU Performance Analysis](https://arxiv.org/abs/2510.27583) (2025 preprint). Includes H100 and B200 GEMM measurements and dense peak specifications.
- [NVIDIA Ampere Architecture In-Depth](https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/). Volta and Ampere SM counts, Tensor Core organization, and arithmetic throughput.
- [NVIDIA Hopper Architecture In-Depth](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/). H100 SM counts, Tensor Core organization, and peak throughput.
- [NVIDIA DGX Spark and B200 comparison](https://developer.nvidia.com/blog/?p=114188). Published B200 SM count.
- [Yadav et al., Evaluating CUDA Tile for AI Workloads on Hopper and Blackwell GPUs](https://arxiv.org/abs/2604.23466) (2026). Table III reports square BF16 GEMM measurements on H100 NVL, B200, and RTX PRO 6000.
- [NVIDIA Ada GPU Architecture Whitepaper](https://images.nvidia.com/aem-dam/Solutions/Data-Center/l4/nvidia-ada-gpu-architecture-whitepaper-V2.02.pdf). The SKU tables include A40, L40, L4, and T4.
- [NVIDIA L40S specifications](https://www.nvidia.com/en-us/data-center/l40s/). L40S core counts, used with the Ada SM layout.
- [Cornell Center for Advanced Computing, Inside a Blackwell B200 SM](https://cvw.cac.cornell.edu/gpu-architecture/horizon-gpus-blackwell-b200/b200_sm). Documents four Tensor Cores per B200 SM.
- [NVIDIA Blackwell Ultra architecture](https://developer.nvidia.com/blog/inside-nvidia-blackwell-ultra-the-chip-powering-the-ai-factory-era/). B300 SM and Tensor Core counts.
- [NVIDIA H200 CUDA device properties](https://github.com/NVIDIA/trt-samples-for-hackathon-cn/blob/master/cookbook/90-Misc/DeviceInfo/output/h200.txt#L66). Reports 132 SMs.
- [NVIDIA RTX PRO 6000 Blackwell Server Edition](https://www.nvidia.com/en-us/data-center/rtx-pro-6000-blackwell-server-edition/) and [NVIDIA RTX PRO Blackwell architecture, Table 1](https://www.nvidia.com/content/dam/en-zz/Solutions/design-visualization/quadro-product-literature/NVIDIA-RTX-Blackwell-PRO-GPU-Architecture-v1.0.pdf#page=13). The Server Edition has the same enabled SM count as the 188-SM configuration documented in the architecture table.
- [NVIDIA V100 datasheet](https://images.nvidia.com/content/technologies/volta/pdf/tesla-volta-v100-datasheet-letter-fnl-web.pdf#page=1) and [NVIDIA A100 specifications](https://www.nvidia.com/en-eu/data-center/a100/). Memory capacities for the 32 GB V100 SXM2 and 80 GB A100 SXM4.
- [NVIDIA HGX H100, H200, and B200 specifications](https://docs.nvidia.com/reference-architectures/hgx-ai-factory-h100-h200-b200/components) and [NVIDIA HGX B300 specifications](https://docs.nvidia.com/reference-architectures/hgx-ai-factory/components). Memory capacity per SXM GPU.

## Dataset

- [Hugging Face FineWeb-Edu dataset card](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu). Describes the educational web text corpus used to prepare the Experiment 4 token sample.
