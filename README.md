# Asynchronous Activation Checkpointing

Atharva Rasane and Nirajan Paudel

## Repository navigation

| Where to look | What it covers |
| --- | --- |
| [Project proposal](Project_Proposal.pdf) and [presentation](Presentation.pdf) | The original research question, approach, and goals |
| [LiteratureSurvey/Links.md](LiteratureSurvey/Links.md) | References and papers we consulted during the project |
| [Experiment 1 · Asynchronous checkpointing](experiments/experiment1/README.md) | Implements activation recomputation on a separate CUDA stream so it can overlap with backward computation. |
| [Experiment 2 · Checkmate scheduling](experiments/nirajan_experiments/02_checkmate_schedule/README.md) | Prepares Checkmate to decide which activations to save or recompute. Nirajan reorganized this original experiment. |
| [Experiment 3 · Kernel fusion](experiments/nirajan_experiments/03_pytorch_stream_overlap/README.md) | Explores overlap inside one fused CUDA kernel. Nirajan reorganized this original experiment. |
| [Experiment 4 · ZeRO-2 vs. ZeRO-3](experiments/experiment4/README.md) | Runs the main distributed comparison on Delta between Checkmate-optimized ZeRO-2 with synchronous activation checkpointing and a ZeRO-3 baseline. |
| [Experiment 5 · Weight prefetch](experiments/experiment5/README.md) | An untested follow-up that explores prefetching sharded model weights for activation recomputation. |
| [Nirajan's experiments](experiments/nirajan_experiments/README.md) | CPU reference, GPU simulation, checkpoint benchmarks, and ZeRO implementations. |

### Output files

- **Experiment 1 · Nsight Systems.** Open the raw captures in Nsight Systems to inspect the CUDA timelines. [Native overlap capture, 3.57 MiB](experiments/experiment1/results/nsight/native_overlap.nsys-rep) · [Overlap rerun capture, 569 KiB](experiments/experiment1/results/nsight/native_overlap_rerun.nsys-rep) · [GPT-2 774M backward capture, 16.35 MiB](experiments/experiment1/results/nsight/stretch_774m.nsys-rep) · [Extracted overlap measurements, 2.53 KiB](experiments/experiment1/results/analysis.json)
- **Experiment 4 · Delta.** The archive contains the experiment summary, per-rank iteration logs, memory and throughput metrics, network snapshots, Slurm accounting, and Checkmate plans. [Delta results archive, 18.52 MiB uncompressed](experiments/experiment4/results/delta-24806277/README.md)

## Project introduction

Activation checkpointing saves GPU memory by discarding some forward-pass activations and recomputing them during backpropagation. In a synchronous schedule, backward waits for those activations to be reconstructed. We set out to see whether the GPU could recompute an earlier segment while calculating gradients for a later one, reducing the cost of checkpointing while preserving its memory savings and gradient correctness.

PaReprop demonstrated this kind of overlap in reversible networks. Our proposal asked whether it could work in ordinary networks, where recomputation starts from a saved activation. The project explored CUDA streams and kernel fusion as ways to overlap the work, and prepared Checkmate to choose what to save and recompute under a memory budget. The distributed part of the project asked how checkpointed ZeRO-2 compares with ZeRO-3 in throughput and peak GPU memory. [Project proposal](Project_Proposal.pdf) · [Presentation](Presentation.pdf)

## Results

### Goal 1 · Implement and verify asynchronous activation checkpointing

#### Two-stream method

Async-Checkpoint studies how asynchronous execution can reduce gradient checkpointing overhead. We tested the same idea with two CUDA streams. One stream recomputed an earlier block’s activations while the other computed gradients for a later block. [Async-Checkpoint paper](https://dl.acm.org/doi/pdf/10.1145/3832810.3832892)

The diagram shows the two-stream overlap pattern we tested.

```mermaid
sequenceDiagram
    participant Replay as Stream 1 · Activation replay
    participant Backward as Stream 2 · Backward
    Replay->>Backward: Block 3 activations ready
    par While backward runs for block 3
        Replay->>Replay: Recompute block 2 from its saved checkpoint
    and
        Backward->>Backward: Compute block 3 gradients
    end
    Replay->>Backward: Block 2 activations ready
    par While backward runs for block 2
        Replay->>Replay: Recompute block 1 from its saved checkpoint
    and
        Backward->>Backward: Compute block 2 gradients
    end
    Replay->>Backward: Block 1 activations ready
    Backward->>Backward: Compute block 1 gradients
```

Backward for each block waits for both its recomputed activations and the gradients from the next block. The overlap helps only when running both streams together shortens the step.

We could not reproduce the paper’s exact implementation or make a one-to-one comparison. In our native CUDA tests, some smaller, narrower configurations showed modest speedups over synchronous checkpointing. The benefit generally diminished on the larger configurations we tested and was negligible in the 2,048-wide benchmark. We did not reproduce a meaningful speedup on that wider workload. [GPT-2 shape sweep](experiments/experiment1/notes/shape_fit.md) · [Wide-layer benchmark](experiments/experiment1/notes/identical_layers.md)

| Workload | Synchronous step | Asynchronous step | Reduction |
| --- | ---: | ---: | ---: |
| GPT-2, 6 layers, 128 tokens | 4.740 ms | 4.399 ms | 7.20% |
| GPT-2, 12 layers, 128 tokens | 9.474 ms | 8.896 ms | 6.11% |
| GPT-2, 24 layers, width 1,024, 128 tokens | 20.237 ms | 19.713 ms | 2.59% |
| 16 Dense → GELU layers, width 2,048 | 27.065 ms | 26.888 ms | 0.65% |

The GPT-2 sweep used 36 measured steps per mode. A separate confirmation of the smallest configuration had a confidence interval that included zero. The wide-layer benchmark used 240 measured steps per mode.

### Goal 2 · Adapt Checkmate for asynchronous recomputation

### Goal 3 · Compare ZeRO-2 with activation checkpointing against ZeRO-3
