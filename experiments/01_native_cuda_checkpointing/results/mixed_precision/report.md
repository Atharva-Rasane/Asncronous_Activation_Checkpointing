# Native FP8 forward / FP16 backward proof of concept

24 identical Dense -> GELU layers, width 768, 128 input rows. Forward GEMMs use actual E4M3 FP8 operands on SM 8.9 Tensor Cores, with FP16 output and FP32 accumulation. Backward GEMMs use FP16 operands/output and FP32 accumulation. GELU, stored activations, weights and scaled gradients are FP16. Baseline, sync and async all use this same mixed-precision path.

Every even-indexed layer is checkpointed. Both checkpoint modes replay exactly the same complete forward function. Async uses two streams and two reusable recovery buffers, with the recorded lookahead setting. Current lookahead: 2. Weights remain fixed and no optimizer update is timed; this tests checkpoint correctness and scheduling, not convergence.

## Timing

| Mode | Forward ms | Backward ms | Full iteration ms |
| --- | ---: | ---: | ---: |
| base | 0.706 | 0.904 | 1.629 |
| sync | 0.685 | 1.240 | 1.941 |
| async | 0.675 | 1.168 | 1.858 |

Async vs sync full-iteration speedup: 4.28% (paired-round bootstrap 95% interval -3.35 to 11.33%). Async backward remains 29.20% above baseline. A negative speedup means async is slower. 240 samples per mode, with balanced mode orders and ten warmup steps per mode. Different widths and different precision schemes are separate workloads; timings should not be treated as paired comparisons.

## Precision and validation

FP16 weights are converted to E4M3 once during setup, using a quantization multiplier of 1024. Each forward and replay quantizes its FP16 input to FP8 with multiplier 16 * 2^floor(layer/2). The inverse per-tensor scales are supplied to cuBLASLt. Activation conversion, native FP8 GEMM, and GELU are all timed. GEMM descriptors and algorithms for both forward and backward are selected once per stream before timing. The layer-dependent input scale is a fixed proof-of-concept policy for this random GELU stack, not an adaptive training recipe.

A fixed loss scale of 1024 keeps FP16 backward signals representable. Stored gradients are scaled gradients. Backward uses FP16 weights/activations with a straight-through treatment of forward quantization; it is an approximate mixed-precision backward pass, not the derivative of discrete FP8 rounding.

Three inputs passed exact comparisons of all 14,155,776 parameter gradients and 98,304 final output elements across all modes. Nonfinite outputs/gradients and all-zero reference gradients cause failure. Native FP8 forward was also checked against an FP16 GEMM on the same dequantized FP8 operands: relative L2 error 0.000239716; maximum absolute error 0.00195312.

Quantization counters cover setup, validation, warmup and measurement:
- base: 0 clipped values; 0 nonfinite values.
- sync: 0 clipped values; 0 nonfinite values.
- async: 0 clipped values; 0 nonfinite values.

## Actual kernel resources

Launch metadata verified that configurations repeat across all 24 layers. The forward kernel name contains sm89 and e4m3; backward kernel names contain fp16. No BF16 fallback is used. These are metadata captures, not the timing source.

| Phase / ordinal | Threads launched | Shared memory/block KiB | Registers/thread |
| --- | ---: | ---: | ---: |
| forward / 0 | 98,304 | 0.0 | 16 |
| forward / 1 | 3,072 | 48.0 | 132 |
| forward / 2 | 12,288 | 0.0 | 18 |
| backward / 0 | 12,288 | 0.0 | 24 |
| backward / 1 | 3,072 | 80.0 | 98 |
| backward / 2 | 4,608 | 40.0 | 234 |

One forward GEMM block + backward GEMM 1: 128.0 KiB shared memory, 29,440 registers before allocation rounding, 256 threads. Necessary resource check: fails.

One forward GEMM block + backward GEMM 2: 88.0 KiB shared memory, 46,848 registers before allocation rounding, 256 threads. Necessary resource check: passes.

Passing the resource check permits potential co-residency; it does not establish actual overlap, scheduler placement, or unchanged kernel speed. Nsight launch counts and resource usage are in kernel_launches.csv.

[Bar graph](bar_graph.png) | [Samples](samples.csv) | [Analysis](analysis.json) | [Kernel launch counts](kernel_launches.csv)

## Reproduce

```powershell
.\experiments\01_native_cuda_checkpointing\build.ps1 -MixedPrecision
.\experiments\01_native_cuda_checkpointing\build\mixed_precision.exe --layers 24 --width 768 --tokens 128 --lookahead 2 --rounds 24 --steps 10 --output experiments/01_native_cuda_checkpointing/results/mixed_precision
.\experiments\01_native_cuda_checkpointing\.venv\Scripts\python.exe experiments/01_native_cuda_checkpointing/analysis/report_mixed_precision.py --results experiments/01_native_cuda_checkpointing/results/mixed_precision --collect-launches
```

Native FP8 type/scaling support: [NVIDIA cuBLAS 12.4 documentation](https://docs.nvidia.com/cuda/archive/12.4.0/cublas/index.html#bit-floating-point-data-types-fp8-usage).
