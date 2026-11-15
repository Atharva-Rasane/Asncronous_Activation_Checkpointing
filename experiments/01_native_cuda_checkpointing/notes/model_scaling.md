# Native CUDA: larger-model experiment

Both models were rerun on the RTX 4070 Laptop with the same phase-instrumented executable, BF16 weights/activations/gradients, batch 1, sequence length 128, fixed random weights, no optimizer, ten warmups per mode, and 24 balanced rounds of ten samples per mode. The original 124M results are preserved separately.

[Model comparison graph](../results/model_scaling/model_comparison.png)

| Model | Mode | Forward + loss (ms) | Backward incl. recovery (ms) | Whole-step wall (ms) |
| --- | --- | ---: | ---: | ---: |
| 124M (12 layers, width 768) | base | 2.777 | 5.816 | 8.606 |
| 124M (12 layers, width 768) | sync | 2.791 | 6.921 | 9.726 |
| 124M (12 layers, width 768) | async | 2.745 | 6.518 | 9.280 |
| 774M (36 layers, width 1280) | base | 11.359 | 27.852 | 39.243 |
| 774M (36 layers, width 1280) | sync | 11.278 | 32.678 | 43.981 |
| 774M (36 layers, width 1280) | async | 11.187 | 30.793 | 42.011 |

The larger model has 774,090,240 padded parameters, 6.22 times the 124M model. Async is 4.48% faster than sync in whole-step wall time, with a paired-round 95% interval of 3.99?5.07% faster. Its backward interval is 5.77% shorter than sync (95% interval 5.18?6.44% shorter). All 774,090,240 gradient elements matched baseline exactly for three input batches in every mode.

The fresh 124M whole-step async advantage is 4.58%. Increasing model size increased the absolute saving from about 0.45 ms to 1.97 ms per step, but did not increase the percentage saving in these two runs. Each model has 240 samples per mode. This is one fixed batch/sequence configuration and does not establish a general scaling law.

## Why backward is slower

For a dense forward operation Y = XW, backward needs both dX = dY W^T and dW = X^T dY: typically two matrix multiplications versus one in forward. It also performs activation derivatives, bias/normalization reductions and gradient accumulation. This explains why backward costs more even in the no-checkpoint baseline: the 774M baseline measured 11.36 ms forward and 27.85 ms backward.

Checkpoint modes additionally replay every even block: six blocks at 124M and eighteen at 774M. Sync performs each replay immediately before its backward. Async overlaps recovery with other ready gradient work, but each checkpoint backward still depends on its recovery completing. The recovery also uses the same physical GPU resources. It does not eliminate the extra work. The 774M async backward interval is 30.79 ms versus baseline 27.85 ms and sync 32.68 ms. The measured backward penalty is therefore reduced by about 1.88 ms, while about 2.94 ms remains. These timing observations do not identify a particular compute, bandwidth or occupancy bottleneck.

## Timing and validation limits

Primary timing is synchronized host wall time. Forward/backward columns are CUDA-event timeline intervals measured without inserting a host synchronization between phases. They include host submission gaps. Forward includes loss computation; backward includes checkpoint recovery, embedding-gradient host bookkeeping and loss reduction/transfer. Their sum can be slightly below wall time because of host boundaries. They are not sums of individual kernel execution times.

All three modes share the same block forward/backward kernels for a given model, identical weights and tokens, and three full loss/gradient checks before timing. Inputs, allocations and gradient clearing are outside the timed interval. Mode allocation counters are not isolated GPU peak measurements; the model weights/gradients are shared and all three runners coexist. The models are randomly initialized, so these are computation/correctness benchmarks, not convergence results.

The new operation-window CSVs are diagnostic event intervals. They are not proof of physical kernel overlap. The old 124M Nsight trace is deliberately not attached to these new results. No new kernel-level trace was collected for 774M.

## Reproduce

```powershell
.\experiments\01_native_cuda_checkpointing\build.ps1
.\experiments\01_native_cuda_checkpointing\build\benchmark.exe --model d12 --rounds 24 --steps 10 --output experiments/01_native_cuda_checkpointing/results/model_scaling/d12
.\experiments\01_native_cuda_checkpointing\build\benchmark.exe --model d36 --rounds 24 --steps 10 --output experiments/01_native_cuda_checkpointing/results/model_scaling/d36
.\experiments\01_native_cuda_checkpointing\.venv\Scripts\python.exe experiments/01_native_cuda_checkpointing/analysis/plot.py --results experiments/01_native_cuda_checkpointing/results/model_scaling/d12
.\experiments\01_native_cuda_checkpointing\.venv\Scripts\python.exe experiments/01_native_cuda_checkpointing/analysis/plot.py --results experiments/01_native_cuda_checkpointing/results/model_scaling/d36
.\experiments\01_native_cuda_checkpointing\.venv\Scripts\python.exe experiments/01_native_cuda_checkpointing/analysis/plot.py --compare experiments/01_native_cuda_checkpointing/results/model_scaling/d12 experiments/01_native_cuda_checkpointing/results/model_scaling/d36 --results experiments/01_native_cuda_checkpointing/results/model_scaling
```

Each model directory contains summary.csv, samples.csv, validation.json, analysis.json, operation_windows.csv, bar_graph.png and phase_graph.png.

Follow-up: [kernel-level diagnosis](backward_diagnosis.md) separates actual backward execution time from gaps and tests late CPU submission.
