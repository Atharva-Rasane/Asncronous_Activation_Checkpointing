# Quick transformer check

The existing native CUDA GPT-2 benchmark ran a randomly initialized **6-block, 384-channel, 128-token BF16 transformer** on the RTX 4070 Laptop GPU. Each block includes layer normalization, attention/softmax, residuals, and an MLP. The three schedules use the same kernels. All three test inputs passed exact loss and gradient comparison across no checkpoint, synchronous checkpoint, and asynchronous checkpoint modes (30,357,504 gradient elements per input).

## Iteration timing

Six balanced rounds, four measured steps per mode (24 samples per mode), after the benchmark's warmup:

| Mode | Mean full iteration | Mean forward | Mean backward |
|---|---:|---:|---:|
| No checkpoint | 6.217 ms | 2.149 ms | 4.046 ms |
| Sync checkpoint | 7.151 ms | 2.188 ms | 4.936 ms |
| Async checkpoint | 6.744 ms | 2.034 ms | 4.690 ms |

Async was 0.407 ms (5.7%) faster than sync in this short run, but slower than no checkpoint. Only four of the six round-level async/sync comparisons favored async, so treat that small difference as exploratory.

## What a transformer block spends on the GPU

Nsight Systems captured one baseline forward and backward step. CUDA launch correlation IDs linked kernels to each block's NVTX range; the values below are medians over six blocks, **sums of kernel execution time**, not full block wall time:

| Block phase | Tensor GEMM kernels | GEMM reduction kernels | Other kernels | Tensor GEMM share of active kernel time |
|---|---:|---:|---:|---:|
| Forward | 52.1 µs | 3.2 µs | 20.0 µs | 69% |
| Backward | 115.5 µs | 4.5 µs | 72.5 µs | 60% |

The other kernels include layer normalization, softmax, GELU, residual, bias-gradient and reduction work. Thus the block is meaningfully more than matrix multiplication: non-GEMM work is about 31% of its forward active kernel time and 40% of its backward active kernel time. These percentages do not imply that all that work can overlap with an independent Tensor Core GEMM; dependencies and SM resource use still matter.

The short **async backward** Nsight capture showed **0 µs of physical kernel overlap** between the recovery stream and backward stream at this shape. The streams' kernels alternated, with long submission gaps. The measured async timing difference therefore cannot be attributed to simultaneous recovery and backward kernel execution in this capture. This check also did not benchmark an all-CUDA-core transformer GEMM path.

Artifacts: [samples](samples.csv), [summary](summary.csv), [validation](validation.json), forward trace (`transformer_quick_forward.nsys-rep`; Nsight trace, not in git), backward trace (`transformer_quick_backward.nsys-rep`; Nsight trace, not in git), and async backward trace (`transformer_quick_async_backward.nsys-rep`; Nsight trace, not in git).
