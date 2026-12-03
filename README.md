# Asynchronous Activation Checkpointing

Atharva Rasane and Nirajan Paudel

## Summary

We built and validated asynchronous activation checkpointing with two CUDA streams and demonstrated overlap inside a fused CUDA kernel. Some small workloads improved, but larger tests showed little or no speedup. We used the fallback specified in the presentation and tested synchronous Checkmate checkpointing in ZeRO-2 against uncheckpointed ZeRO-3 on 16 A40 GPUs. At the same microbatch, ZeRO-2 used **26% less peak allocated memory** and delivered **28% fewer tokens/s**. That memory headroom let ZeRO-2 double its microbatch and reach **5.3% higher throughput** than the ZeRO-3 baseline in a three-step trial.

## Proposal and presentation commitments

| Commitment | Outcome and evidence |
| --- | --- |
| [Goal 1 · Implement, verify, and characterize asynchronous checkpointing](Presentation.pdf#page=8) | Implemented replay on a dedicated CUDA stream with events and verified gradients against the uncheckpointed baseline. Measured modest gains on some small shapes, diminishing gains on wider workloads, and cases where async ran slower. The profiler captures show when kernels overlap and what happens to elapsed time. See [Goal 1 results](#goal-1--implement-and-verify-asynchronous-activation-checkpointing). |
| [Goal 2 · Adapt Checkmate for asynchronous scheduling](Presentation.pdf#page=11) | Integrated Checkmate and tested executing its fixed replay schedule asynchronously. The planned overlap-aware solver extension depended on useful speedups in Goal 1 and was left unfinished. See [Goal 2 results](#goal-2--adapt-checkmate-for-asynchronous-recomputation). |
| [Goal 3 · Compare checkpointed ZeRO-2 and ZeRO-3 on a cluster](Presentation.pdf#page=12) | Completed the [synchronous Checkmate fallback](Presentation.pdf#page=14) on Delta. The matched-microbatch comparison ran for 30 measured steps per configuration. The larger-microbatch result came from a three-step trial. See [Goal 3 results](#goal-3--compare-zero-2-with-activation-checkpointing-against-zero-3). |
| [Proposal · Compare four checkpointing modes and test a hierarchical model](Project_Proposal.pdf#page=2) | The main comparison covered no checkpointing, custom synchronous replay, and custom asynchronous replay. It used native CUDA and a separate PyTorch benchmark, with sweeps over width and token count. The plan also called for a PyTorch built-in checkpointing control and an end-to-end hierarchical architecture test. Those two comparisons remain open. |
| [Proposal · Explore overlap with multi-GPU communication, if time permits](Project_Proposal.pdf#page=2) | A separate four-A100 study compared async and sync replay with different weight prefetch depths. Async helped with on-demand weight gathers and became slower at two-block prefetch on the 805M and 2.4B workloads. See the [communication-overlap study](experiments/nirajan_experiments/08_zero_async/results/FINDINGS.md). |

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
| [Poster and print cutouts](poster/) | Printable figures, project overview, and text for each goal. |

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

![Synchronous checkpointing and the asynchronous dual-stream pipeline](LiteratureSurvey/reference-images/async-checkpoint-figure-2.png)

*Figure 2 from Ma et al., Async-Checkpoint (ICPP 2026).* The upper timeline shows serialized recomputation and gradient computation. The lower timeline shows recomputation and gradient computation overlapping on separate CUDA streams, with waiting time shaded gray. [Original paper](https://dl.acm.org/doi/pdf/10.1145/3832810.3832892)

We could not reproduce the paper’s exact implementation or make a one-to-one comparison. In our native CUDA tests, some smaller, narrower configurations showed modest speedups over synchronous checkpointing. The benefit generally diminished on the larger configurations we tested and was negligible in the 2,048-wide benchmark. We did not reproduce a meaningful speedup on that wider workload. [GPT-2 shape sweep](experiments/experiment1/notes/shape_fit.md) · [Wide-layer benchmark](experiments/experiment1/notes/identical_layers.md)

Several implementation attempts also ran slower with asynchronous checkpointing. In the native GPT-2 shape screen, the 6-layer model at 256 tokens was **2.96% slower** than synchronous replay. In separate tests that reserved GPU multiprocessors for each stream, both tested splits were slower than their synchronous controls (**6.87%** and **1.42%**). The rows below show configurations with a measured improvement. The full sweep shows how much the result varied with workload and scheduling. [GPT-2 shape sweep](experiments/experiment1/notes/shape_fit.md) · [SM partitioning results](experiments/experiment1/notes/sm_partitioning.md)

| Workload | Synchronous step | Asynchronous step | Reduction |
| --- | ---: | ---: | ---: |
| GPT-2, 6 layers, 128 tokens | 4.740 ms | 4.399 ms | 7.20% |
| GPT-2, 12 layers, 128 tokens | 9.474 ms | 8.896 ms | 6.11% |
| GPT-2, 24 layers, width 1,024, 128 tokens | 20.237 ms | 19.713 ms | 2.59% |
| 16 Dense → GELU layers, width 2,048 | 27.065 ms | 26.888 ms | 0.65% |

The GPT-2 sweep used 36 measured steps per mode. A separate confirmation of the smallest configuration had a confidence interval that included zero. The wide-layer benchmark used 240 measured steps per mode.

**Correctness and memory.** The native GPT-2 benchmark compared all three modes on three input batches. All **124,475,904 padded gradient elements** matched the uncheckpointed baseline exactly on each batch. Both checkpointing modes reduced the bytes tracked for mode-specific buffers from **129.0 MiB to 109.9 MiB**, a **14.8% reduction**. That accounting excludes shared weights and gradients. The native test used fixed weights and measured forward and backward with no optimizer step. [Benchmark procedure](experiments/experiment1/README.md) · [Gradient validation](experiments/experiment1/results/validation.json)

**Independent GPU benchmark.** In a 24-layer PyTorch MLP, async reduced step time by **3.88% on A100** and **3.30% on A40** at width 768 and 2,048 tokens. At width 2,048 and 16,384 tokens, the gains fell to **0.26%** and **0.19%**, hiding **3%** and **2%** of the synchronous checkpointing overhead. The benchmark estimates the hidden share as the time saved by async divided by the extra time that synchronous checkpointing adds over the uncheckpointed baseline. The largest tests matched the baseline gradients bitwise. [PyTorch checkpoint benchmarks](experiments/nirajan_experiments/07_checkpoint_bench/results/FINDINGS.md)

#### Why overlap saved little time

CUDA streams let independent kernels run concurrently when the GPU has resources available for both. In the ideal case, backward and recomputation keep their standalone speeds and finish sooner than the serial schedule. When backward already keeps the GPU busy, replay kernels can wait for resources, interleave with backward kernels, or run alongside them at reduced speed. Overlapping intervals on two streams can therefore produce little change in elapsed time.

![Actual Nsight kernels showing synchronous backward block 11, replay block 10, and backward block 10, compared with overlapping asynchronous execution](experiments/experiment1/results/nsight/two-stream-adjacent-blocks-actual.png)

*Actual GPU timestamps from the GPT-2 124M Nsight capture.* In the synchronous example, backward for block 11 finishes before replay for block 10 starts. In the asynchronous example, those two operations overlap for **161 µs**. Backward for block 10 starts after replay finishes in both examples. Both panels are aligned to the end of backward for block 10 at time zero and cropped at −1,250 µs. Some earlier asynchronous replay kernels fall outside the crop. The full 161 µs of overlap is visible. This is an example of the execution order. The timing table above reports measured performance across steps. [Scheduling schematic](experiments/experiment1/results/nsight/two-stream-adjacent-blocks.png) · [Raw 124M capture](experiments/experiment1/results/nsight/native_overlap.nsys-rep)

Across the 12 profiled GPT-2 774M steps per mode, asynchronous replay overlapped backward kernels for **5.34 ms per step** on average. All **18 recomputations** finished before their activations were needed, but matched backward kernel time increased from **22.66 ms** in the synchronous run to **25.36 ms** in the asynchronous run (**11.9% longer**). Gaps inside block backward also grew from **1.86 ms to 3.04 ms** even though the host had already submitted the next kernels. These are profiler measurements of block backward, separate from the whole-step results above. [Kernel-level analysis](experiments/experiment1/notes/backward_diagnosis.md) · [774M raw capture](experiments/experiment1/results/nsight/stretch_774m.nsys-rep)

This helps explain why the gain tapered off in the wider workloads above. As backward consumes more of the GPU resources replay also needs, a second stream has less opportunity to hide that work. The trace supports contention or device-side scheduling as an explanation. It does not identify which hardware resource was limiting, and it does not establish a model size at which overlap stops helping. [Kernel-level analysis](experiments/experiment1/notes/backward_diagnosis.md)

#### Why two streams offer limited speedup at training scale

**A single GEMM can already use most of the available matrix-compute throughput.** In the published benchmarks below, even a 4,096 × 4,096 multiply with a **32 MiB input operand** approaches the best measured throughput on several GPUs. When backward already runs near the throughput limit of the Tensor Core pipelines that replay also needs, a second stream has little room to hide that replay. The percentages use the benchmark maximum or the hardware peak as indicated in the legend. [Fasi et al., Figure 4.1](https://eprints.maths.manchester.ac.uk/2862/3/fhlm22-R1.pdf#page=11) · [Ambati and Diep, Figure 2](https://arxiv.org/pdf/2510.27583#page=3) · [Yadav et al., Table III](https://arxiv.org/pdf/2604.23466#page=5)

![Input memory and reported throughput percentages for seven square GEMM benchmarks](experiments/experiment1/results/square-gemm-throughput.png)

**Memory capacity has grown much faster than the number of Tensor Cores.** Across the selected NVIDIA SXM GPUs, memory rose from **32 GB on V100 to 288 GB on B300**, while both endpoints have **640 Tensor Cores**. That additional memory can be used to train larger models or process more tokens per GPU, increasing the work in each training step. Newer Tensor Cores also process more work per unit, so this graph compares memory capacity with physical core count. [NVIDIA hardware and memory specifications](LiteratureSurvey/Links.md#gpu-compute-and-kernel-concurrency)

![Normalized GPU memory capacity and total Tensor Core counts from V100 SXM2 to B300](experiments/experiment1/results/gpu-memory-vs-tensor-cores.png)

Together the graphs explain why we expect fewer opportunities for two-stream checkpointing in throughput-oriented training. Even relatively small GEMMs can keep the matrix pipelines busy. When we use the extra memory to scale up the per-GPU workload, larger backward GEMMs can leave less spare capacity for replay. The gains we saw on some smaller workloads may therefore disappear at scale. Our Nsight traces show the mechanism directly. Replay and backward can overlap on the timeline while individual backward kernels take longer, offsetting the time saved. [CUDA concurrent kernel execution](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-c-programming-guide/index.html#concurrent-kernel-execution) · [Experiment 1 backward diagnosis](experiments/experiment1/notes/backward_diagnosis.md)

#### Fused-kernel method · CUDA-core replay alongside Tensor Core backward

We also tested whether a **single CUDA kernel** could make better use of the SM by running two independent training operations on different execution units. Inside each 128-thread block, warps 0–1 recomputed an earlier layer’s preactivation on CUDA cores, while warps 2–3 computed the current layer’s input and weight gradients on Tensor Cores. The earlier layer’s backward still waited for the replayed activations. Related work uses the same hardware opportunity in two ways. CoTC-SpMM puts both types of cores to work on a sparse matrix multiplication, while Tacker fuses independent CUDA-core and Tensor Core kernels. Our two workloads were activation replay and gradient computation within one training step. [CoTC-SpMM, ICPP 2026](https://icpp2026.github.io/schedule/) · [Tacker](https://ieeexplore.ieee.org/document/9773253/) · [Fused kernel source](experiments/experiment1/src/fused_pair.cuh)

![Schematic of backward on Tensor Cores while CUDA-core warps recompute activations, with a replay tail after backward completes](experiments/experiment1/results/fp16_fused_pair_small_trace/fused-kernel-idea.png)

**The overlap was measurable.** On the RTX 4070 Laptop GPU, the eight-layer FP16 prototype used width 512 and 128 input rows. Nsight Systems recorded four fused launches per captured iteration. The warp clocks for one CUDA block show **239,000 SM cycles** of overlap, and the instrumented intervals overlapped in all **128 sampled blocks**. These measurements establish overlapping warp lifetimes inside the same SM. The clocks do not resolve which instructions issued in the same cycle. [Interactive timeline](experiments/experiment1/results/fp16_fused_pair_small_trace/fused_pair_timeline.html) · [Raw Nsight capture](experiments/experiment1/results/nsight/fp16_fused_pair_small_trace.nsys-rep) · [Warp-interval data](experiments/experiment1/results/fp16_fused_pair_small_trace/fused_warp_intervals.csv)

![Measured warp timing for CUDA-core replay and Tensor Core backward inside one CUDA block](poster/fused-recovery-backward.png)

**The CUDA-core replay tail dominated the fused kernel.** In this shape, the Tensor Core backward interval finished first and replay kept running. Moving replay to Tensor Cores cut the median fused launch from **1,059 µs to 84.8 µs**, about **12.5× for these two implementations and this shape**. We also tested a hybrid approach that gives CUDA cores a portion of the replay and leaves the remaining rows to Tensor Cores. Making the split practical was difficult. Both tasks need registers and shared memory on the same SM, and reducing tile size can lower the memory requirement while making replay slower. In the wider separate-kernel test, one backward GEMM requested **96 KiB** of shared memory per block and the default SIMT replay requested about **10 KiB**. Those two blocks alone exceed the test GPU’s **100 KiB** shared-memory capacity per SM. The literal fused demonstration used the smaller width-512 workload. [Fused prototype findings](experiments/experiment1/results/fp16_fused_pair_tensor_forward_small_trace/FINDING.md) · [Hybrid replay sweep](experiments/experiment1/results/hybrid_split_l24_w4096_summary.csv) · [Shared-memory measurements](experiments/experiment1/results/fp16_simt_recovery_trace/FINDING.md) · [SM resource limits](experiments/experiment1/notes/shape_fit.md)

**Optimizing replay itself delivered the larger benefit.** Switching the fused prototype from CUDA-core to Tensor Core replay reduced median total GPU time from **3.210 ms to 0.738 ms**, but ordinary synchronous Tensor Core replay completed in **0.522 ms**. A separate controlled test on the wider workload held the SIMT replay kernel fixed and changed only the scheduling. Overlap and serialization averaged **16.7559 ms** and **16.7565 ms** respectively over 30 rounds. The fused method demonstrated a way to overlap the work. For these implementations, a faster replay kernel with ordinary scheduling was the better choice for step time. [Small fused benchmark](experiments/experiment1/results/fp16_fused_pair_tensor_forward_small_trace/FINDING.md) · [Same-kernel overlap and serial control](experiments/experiment1/results/fp16_default_tile_schedule_ab_30/schedule_comparison.csv)

![Measured iteration times comparing fused CUDA-core replay, fused Tensor Core replay, and synchronous Tensor Core replay](experiments/experiment1/results/fp16_fused_pair_small_trace/fused-kernel-vs-serial.png)

### Goal 2 · Adapt Checkmate for asynchronous recomputation

Experiment 2 integrated Checkmate with the native GPT-2 774M benchmark. Checkmate selected **19 of 36 blocks** for replay. The runtime executed that fixed schedule serially and on a separate replay stream. The paired default-priority comparison measured a **1.53%** step-time reduction for async (95% confidence interval **1.03–1.94%**) with one extra activation slot. All **774,090,240** padded gradient elements matched the uncheckpointed baseline for three validation inputs. The solver chose what to replay under a memory budget. Coordinating the timing of replay and backward inside the solver was the planned Goal 2 extension, which we left unfinished after Goal 1 showed limited gains. [Experiment 2 results](experiments/nirajan_experiments/02_checkmate_schedule/README.md) · [Saved schedule](experiments/nirajan_experiments/02_checkmate_schedule/results/context_1024_d36_early_stop/schedule.json)

### Goal 3 · Compare ZeRO-2 with activation checkpointing against ZeRO-3

#### Why we chose the 50% cache budget

**Throughput gains flattened out above 50%.** In the microbatch-1 sweep, increasing the cache from 50% to 60% added **2.70 GiB** of peak allocated memory per GPU for just **34 tokens/s** more, about **0.24%** in the three-step trials. At 50% we kept nearly all the throughput observed at 60% while leaving more room to increase the microbatch. Each point used five warmup steps and three measured steps. [Short-trial results](experiments/experiment4/results/delta-24806277/delta/results/primary-4b-mb1.74rclss1/memory-trials.md)

![ZeRO-2 cache-budget sweep showing throughput leveling off near the selected 50% budget](experiments/experiment4/results/goal3-budget-sweep.png)

| Checkmate cache budget | Planned cache per GPU | Peak allocated per GPU | Aggregate tokens/s |
| --- | ---: | ---: | ---: |
| 0% | 0.00 GiB | 14.24 GiB | 13,286 |
| 15% | 4.15 GiB | 17.54 GiB | 13,765 |
| 35% | 9.69 GiB | 22.93 GiB | 14,152 |
| **50%** | **13.85 GiB** | **26.95 GiB** | **14,216** |
| 60% | 16.62 GiB | 29.65 GiB | 14,249 |

#### What we built

We built a distributed training benchmark on NCSA Delta to ask whether **synchronous, Checkmate-optimized ZeRO-2** can save enough memory to train at a larger microbatch and recover the throughput it loses to recomputation. ZeRO-2 replicates the model weights per GPU and shards gradients and optimizer state. ZeRO-3 also shards the weights, then gathers them as needed for computation. We used **ZeRO-3 with activation checkpointing disabled** as the baseline and **ZeRO-2 with synchronous selective replay** as the treatment. This was the fallback comparison from the project plan once Goal 1 failed to show a reliable asynchronous speedup. [Experiment 4 methodology](experiments/experiment4/README.md)

#### Data, model, and compute

**Data.** FineWeb-Edu is a collection of educational web pages filtered from FineWeb. We trained on a staged sample of approximately **56 million pretokenized IDs**. The trainer reads a flat array of token IDs and takes consecutive 4,096-token sequences. At a fixed microbatch, the iteration and rank determine the token slice, so both matched runs process the same inputs in the same order from the same starting weights. The objective is next-token prediction with the last position of each sequence excluded from the loss. Reported throughput counts input tokens. The repository archive records the token filename and settings. The preprocessing manifest and token array are outside the archive, so the exact source shard and tokenizer revision could not be verified from it. [FineWeb-Edu dataset card](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) · [Trainer](experiments/experiment4/train.py)

| Setting | Production workload |
| --- | --- |
| Model | Pretrained Qwen3-4B-Base, all 4.02 billion parameters trainable |
| Cluster | NCSA Delta, four nodes with four NVIDIA A40 GPUs each |
| Parallelism | 16 data-parallel ranks, one per GPU. Tensor and pipeline parallel sizes were both 1. |
| Precision and kernels | BF16, FlashAttention-2, and Liger fused linear cross-entropy |
| Optimizer | AdamW, learning rate 1e−5, CPU offload disabled |
| Sequence length and updates | 4,096 tokens per sequence and one microbatch per optimizer update |
| Global input tokens per step | 65,536 at microbatch 1, 131,072 at microbatch 2, and 196,608 at microbatch 3 |

#### How we profiled, solved, and measured

1. **Profile ZeRO-2 on Delta.** After ten warmup iterations and an uninstrumented memory-reference step, we collected three diagnostic samples per rank. The profiler recorded dependencies, output sizes, and forward operation times inside transformer blocks. The fully checkpointed run provided a reference peak for estimating how much extra memory was available for retained activation outputs.
2. **Solve on the workstation.** We ran the pinned upstream Checkmate solver locally. It chose which eligible outputs to retain and which to replay during backward, using forward operation time as a proxy for replay cost. The 50% target was half the profiled incremental activation-cache headroom for that microbatch. This was **13.85 GiB** at microbatch 1 and **13.30 GiB** at microbatch 2, where we solved again from a fresh profile. These values describe planned activation retention. The measured GPU peak also includes weights, gradients, optimizer state, and temporary buffers.
3. **Measure training on all 16 GPUs.** We ran the cache sweep first, then ran the matched microbatch-1 pair with five warmups and 30 measured steps per configuration. Throughput is the aggregate input token count across ranks divided by measured elapsed time. For memory we report the highest measured PyTorch peak across steps and ranks. Allocated memory is live PyTorch allocation. Reserved memory includes additional blocks retained by the allocator. [Profiling and solver details](experiments/experiment4/README.md#what-checkmate-optimizes) · [Archived profiles and plans](experiments/experiment4/results/delta-24806277/local-checkmate/)

#### Validation

A tiny Qwen smoke test on all 16 ranks passed ZeRO-3 training, ZeRO-2 profiling, solver handoff, and scheduled ZeRO-2 training. For the full runs, we checked that every rank logged five warmups and 30 measured steps and that all per-rank losses were finite. The largest absolute difference in rank-averaged loss at a matched measured step was **0.000551**. These checks verify the distributed execution path and short-run loss agreement. The benchmark did not test bitwise gradient equivalence or long-run convergence. [Smoke-test status](experiments/experiment4/results/delta-24806277/delta/smoke-results/job-24806277-pipeline.zjsRpShE/summary.tsv) · [Production run archive](experiments/experiment4/results/delta-24806277/README.md)

#### Results at matched and doubled microbatch

| Run | Microbatch per GPU | Warmup + measured steps | Aggregate tokens/s | Peak allocated per GPU | Peak reserved per GPU |
| --- | ---: | ---: | ---: | ---: | ---: |
| ZeRO-3, checkpointing off | 1 | 5 + 30 | 19,493 | 36.53 GiB | 43.31 GiB |
| ZeRO-2, Checkmate 50% | 1 | 5 + 30 | 14,036 | 26.95 GiB | 32.99 GiB |
| ZeRO-2, Checkmate 50%, capacity trial | 2 | 5 + 3 | 20,525 | 27.78 GiB | 34.38 GiB |
| ZeRO-2, checkpointing off, short control | 1 | 1 + 2 | 14,711 | 35.60 GiB | 41.67 GiB |

**At the same microbatch, ZeRO-3 was faster.** Over 30 measured steps at microbatch 1, ZeRO-3 reached **19,493 tokens/s**, while Checkmate ZeRO-2 reached **14,036 tokens/s**. ZeRO-2 used **26.95 GiB** peak allocated per GPU versus **36.53 GiB** for ZeRO-3, a **26.2% reduction**. Both runs used the same model, hardware, precision, sequence length, and token order. The ZeRO stage and activation checkpointing policy both changed.

**At double the microbatch, Checkmate ZeRO-2 was faster in the short trial.** With the same nominal 50% budget, it processed **131,072 tokens per step** at **20,525 tokens/s**, **5.3% higher** than the microbatch-1 ZeRO-3 full run. It used **27.78 GiB** peak allocated per GPU, about **0.84 GiB more** than its own microbatch-1 run. ZeRO-3 with checkpointing off ran out of memory at microbatches 2 and 3. The striped bars mark the three-step ZeRO-2 trial. Its separate 30-step attempt ended after three warmups, so sustained throughput at microbatch 2 remains unverified. [Delta results archive](experiments/experiment4/results/delta-24806277/README.md)

![Peak allocated and reserved memory per GPU for the two matched runs and the microbatch-2 trial](experiments/experiment4/results/goal3-peak-memory.png)

![Aggregate tokens per second for the two matched runs and the microbatch-2 trial](experiments/experiment4/results/goal3-throughput.png)

The short uncheckpointed ZeRO-2 control reached **14,711 tokens/s** and peaked at **35.60 GiB allocated per GPU**, within **0.93 GiB** of uncheckpointed ZeRO-3, over two measured steps. In the archived phase timings, ZeRO-3 spent more time in input and forward but less in backward and the optimizer step. Those phase timers include the work DeepSpeed does inside each phase. They cannot isolate communication from computation. The main benefit we measured from selective replay was making a larger microbatch fit. [Uncheckpointed ZeRO-2 metrics](experiments/experiment4/results/delta-24806277/delta/results/zero2-mb1-no-checkpoint.z0jsGTn0/metrics.json) · [ZeRO-3 metrics](experiments/experiment4/results/delta-24806277/delta/results/primary-4b-mb1.74rclss1/zero3-baseline-mb1-main/attempt-1/metrics.json)

## Verify the results

- **Single-GPU comparison.** Follow the [Experiment 1 build and run instructions](experiments/experiment1/README.md) and compare the [timing summary](experiments/experiment1/results/summary.csv) with the [gradient checks](experiments/experiment1/results/validation.json). Open the raw Nsight captures listed above to inspect which kernels ran at the same time.
- **Checkmate budget and solver.** The 50% plans record the memory limit and replay decisions. The solver reported an optimum for each profiled problem in **18.0 seconds** at microbatch 1 and **15.6 seconds** at microbatch 2. These times apply to the archived problem instances. [Microbatch 1 plan](experiments/experiment4/results/delta-24806277/local-checkmate/primary-4b-mb1.BhfEuJTI/50/plan.json) · [Microbatch 2 plan](experiments/experiment4/results/delta-24806277/local-checkmate/primary-4b-mb2.Xk0HgFLz/50/plan.json)
- **Distributed runs.** Check the measured step count, elapsed time, per-rank peaks, and losses in the [ZeRO-3 baseline](experiments/experiment4/results/delta-24806277/delta/results/primary-4b-mb1.74rclss1/zero3-baseline-mb1-main/attempt-1/metrics.json), [matched ZeRO-2 run](experiments/experiment4/results/delta-24806277/delta/results/primary-4b-mb1.74rclss1/zero2-optimized-mb1-target-50-main/attempt-1/metrics.json), and [doubled-microbatch trial](experiments/experiment4/results/delta-24806277/delta/results/primary-4b-mb2.XqngmFey/zero2-capacity-mb2-target50.RchooBsO/metrics.json). The [archive index](experiments/experiment4/results/delta-24806277/README.md) links to the per-rank logs and failed capacity tests. The [Experiment 4 runbook](experiments/experiment4/README.md) records how to prepare the data, stage the environment, profile, solve, and run the comparison.
