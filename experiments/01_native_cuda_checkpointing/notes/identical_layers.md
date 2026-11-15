# Identical-layer checkpoint experiment

Follow-up: [single-layer SM calibration and async partition comparisons](../results/identical_layers/sm_optimization/report.md), including two-layer prefetch and the 24-backward/12-forward allocation.

16 repeated Dense -> GELU layers, each mapping 2048 x 2048 to the same shape. Every layer has independent fixed weights of the same shape. All use the same forward function and backward function. There are no embedding, attention, normalization, bias, or output-head operations.

Baseline stores pre-GELU activations for every layer. Sync and async store odd-layer intermediates and recover even layers. All retain layer-boundary inputs. Two recovery buffers are protected by ready/consumed events. Both checkpoint modes execute the complete same forward computation for every discarded layer. Async overlaps recovery of an even layer with backward of the layer above it. Forward and backward streams have separate cuBLASLt handles and workspaces.

| Mode | Forward ms | Backward ms | Full iteration ms |
| --- | ---: | ---: | ---: |
| Baseline | 7.687 | 15.972 | 23.692 |
| Sync | 7.713 | 19.319 | 27.065 |
| Async | 7.734 | 19.120 | 26.888 |

Sync adds 3.347 ms backward time. Async removes 0.198 ms of that observed difference. Async is 0.65% faster than sync over the full iteration (paired-round 95% interval 0.61 to 0.70%). A negative saving means async was slower. Counts and timings alone do not establish which hardware resource is limiting.

The comparison uses 24 balanced rounds, 240 samples per mode, and ten warmup steps per mode. For three distinct inputs, all 67,108,864 parameter gradients and 4,194,304 final output elements matched baseline exactly. The objective is mean(final output), its terminal gradient is 1/element_count, and weights remain fixed. These checks validate scheduling against the same native kernels; they are not an independent gradient derivation. CUDA events measure forward and backward; synchronized wall time covers both and CPU submission overhead. Initialization, validation, input upload, and optimizer work are excluded.

[Bar graph](../results/identical_layers/bar_graph.png) | [Raw samples](../results/identical_layers/samples.csv) | [Analysis and intervals](../results/identical_layers/analysis.json)

Launch metadata confirms the same kernel names and configurations repeat across all 16 layers in a separate baseline capture. Forward and backward have different operations; each repeats consistently across layers. No profiler timings are used in the bar graph.

| Phase / kernel ordinal | Blocks | Threads/block | Total launched threads | Kernel residency waves |
| --- | ---: | ---: | ---: | ---: |
| forward / 0 | 512 | 128 | 65,536 | 7.11 |
| forward / 1 | 1024 | 512 | 524,288 | 9.48 |
| backward / 0 | 4096 | 128 | 524,288 | 9.48 |
| backward / 1 | 256 | 128 | 32,768 | 3.56 |
| backward / 2 | 512 | 128 | 65,536 | 7.11 |

[Full kernel names and resources](../results/identical_layers/kernel_launches.csv). Sums of sequential kernel launch counts are not concurrent occupancy. Use each actual launch to assess wave fitting and overlap.

Reproduce from the repository root:

```powershell
.\experiments\01_native_cuda_checkpointing\build.ps1 -Identical
.\experiments\01_native_cuda_checkpointing\build\identical_layers.exe
.\experiments\01_native_cuda_checkpointing\.venv\Scripts\python.exe experiments/01_native_cuda_checkpointing/analysis/analyze_identical.py --collect-launches
```

Use --width, --tokens, --layers and --output to configure this controlled workload. This initial run does not claim an optimal shape for overlap.
