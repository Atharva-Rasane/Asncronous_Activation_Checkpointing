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

Ma et al.’s Async-Checkpoint studies asynchronous execution as a way to reduce the overhead of gradient checkpointing. We tested the same broad idea in native CUDA on comparable workloads. We did not reproduce the paper’s experiments directly. A separate stream recomputes an earlier transformer block while the main stream computes gradients for a later block. Both checkpointed modes replay the same blocks. [Async-Checkpoint paper](https://dl.acm.org/doi/pdf/10.1145/3832810.3832892)

**The two-stream method worked, but the measured speedup was modest and workload-dependent.** In the controlled repeated-layer benchmark, overlap saved only **0.18 ms per step (0.65%)** over 240 measured steps per mode. Both modes replayed the same layers with the same kernels, and all tested gradients matched exactly. [Repeated-layer benchmark](experiments/experiment1/notes/identical_layers.md)

| Workload | Synchronous checkpointing | Asynchronous checkpointing | Lower step time with async |
| --- | ---: | ---: | ---: |
| GPT-2 124M, 128 tokens, alternating-block replay | 10.08 ms | 9.54 ms | 5.40% |
| GPT-2 774M, 128 tokens, alternating-block replay | 43.98 ms | 42.01 ms | 4.48% |
| 16 repeated 2,048-wide Dense → GELU layers, alternating-layer replay | 27.065 ms | 26.888 ms | 0.65% |

The GPT-2 runs recovered some of the checkpointing overhead. For example, the 124M run took **9.54 ms** with asynchronous checkpointing and **8.68 ms** with checkpointing disabled. In a separate 774M trace, backward kernels took longer while running alongside replay. That helps explain why seeing overlap in Nsight did not imply a comparable reduction in step time. [Experiment 1 timings](experiments/experiment1/README.md) · [Model scaling](experiments/experiment1/notes/model_scaling.md) · [Backward kernel analysis](experiments/experiment1/notes/backward_diagnosis.md)

### Goal 2 · Adapt Checkmate for asynchronous recomputation

### Goal 3 · Compare ZeRO-2 with activation checkpointing against ZeRO-3
