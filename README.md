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
| [Poster](poster/) | Poster panels, figures, and text cutouts |

### Output files

- **Experiment 1 · Nsight Systems.** Open the raw captures in Nsight Systems to inspect the CUDA timelines. [Native overlap capture, 3.57 MiB](experiments/experiment1/results/nsight/native_overlap.nsys-rep) · [Overlap rerun capture, 569 KiB](experiments/experiment1/results/nsight/native_overlap_rerun.nsys-rep) · [GPT-2 774M backward capture, 16.35 MiB](experiments/experiment1/results/nsight/stretch_774m.nsys-rep) · [Extracted overlap measurements, 2.53 KiB](experiments/experiment1/results/analysis.json)
- **Experiment 4 · Delta.** The archive contains the experiment summary, per-rank iteration logs, memory and throughput metrics, network snapshots, Slurm accounting, and Checkmate plans. [Delta results archive, 18.52 MiB uncompressed](experiments/experiment4/results/delta-24806277/README.md)

## Project introduction

Activation checkpointing saves GPU memory by discarding some forward-pass activations and recomputing them during backpropagation. In a synchronous schedule, backward waits for those activations to be reconstructed. We set out to see whether the GPU could recompute an earlier segment while calculating gradients for a later one, reducing the cost of checkpointing while preserving its memory savings and gradient correctness.

PaReprop demonstrated this kind of overlap in reversible networks. Our proposal asked whether it could work in ordinary networks, where recomputation starts from a saved activation. The project explored CUDA streams and kernel fusion as ways to overlap the work, and prepared Checkmate to choose what to save and recompute under a memory budget. The distributed part of the project asked how checkpointed ZeRO-2 compares with ZeRO-3 in throughput and peak GPU memory. [Project proposal](Project_Proposal.pdf) · [Presentation](Presentation.pdf)

## Project at a glance

### Goals and outcomes

| Goal | Status | Short answer |
| --- | --- | --- |
| 1 · Implement async checkpointing, verify it, and find the conditions under which it helps | Done; no reliable speedup | Gradients are bitwise identical to standard checkpointing. Async is often slightly faster than sync (**0.2–7%**), sometimes slower, and the gain shrinks as kernels grow. Recompute can only use GPU capacity that backward leaves idle. |
| 2 · Adapt Checkmate for async recomputation, and solve it faster | Not needed; solver speed tested | An async-aware scheduler only pays off if async hides a large share of the recompute. Async hid only 2–42% of the recompute, typically 10–20%, so an async-aware scheduler would have little to gain. Unmodified Checkmate plans did run under both schedules (24% less peak memory at 774M), and Qwen3-4B plans with about 2,100 operators solve to **optimal in 16–21 s**, compared with Checkmate's reported solve times of up to an hour. |
| 3 · Compare ZeRO-2 with checkpointing against ZeRO-3 | Done with synchronous checkpointing; async measured on ZeRO-3 | ZeRO-2 + Checkmate fits twice the microbatch and reaches **5.3% more throughput** than ZeRO-3 with **8.8 GiB less** memory per GPU (short trial). Async recompute on ZeRO-3 helps without weight prefetch but is **up to 2.2% slower** with it, because recompute competes with NCCL communication. |

### What we built, data, compute, and validation

All timing comparisons run the same work in every mode and differ only in scheduling. Single-GPU benchmarks use synthetic inputs, because step time does not depend on the data values. Experiment 4 trains a real model on real text.

| Experiment | What we built | Model and size | Data | Compute | Validation |
| --- | --- | --- | --- | --- | --- |
| [1 · Native CUDA async checkpointing](experiments/experiment1/README.md) | Two-stream recompute in llm.c's native CUDA GPT-2 (recovery stream, ready/consumed events, reusable slots), SM partitioning, and a fused CUDA-core + Tensor Core kernel | GPT-2 124M (12 layers), 6/24/36-layer variants up to 774M, 16 Dense → GELU layers at width 2,048, fused prototype at width 512 | Randomly initialized weights, deterministic synthetic token IDs, 128–1,024 tokens | RTX 4070 Laptop GPU (8 GB, 36 SMs) | Sync and async gradients bitwise identical to no checkpointing (124M and 774M, every element); 36–240 timed steps per mode; Nsight confirms kernel overlap |
| [02 · Checkmate schedule](experiments/nirajan_experiments/02_checkmate_schedule/README.md) | Checkmate MILP (HiGHS) plan executed by the native sync and async pipelines | GPT-2 774M (36 layers), 1,024 tokens, batch 1, BF16 | Synthetic token IDs, fixed weights | RTX 4070 Laptop GPU | All 774M gradient elements match bit for bit; 12 alternating paired rounds, 95% CI |
| [04 · CPU reference](experiments/nirajan_experiments/04_cpu_reference/README.md) | Same schedule as Experiment 1, with threads standing in for streams | GPT-2-style MLP blocks with a hand-written backward | Random tensors | Laptop CPU | 25 unit tests; negative control: removing the `consumed` wait corrupts gradients in 20 of 20 runs |
| [05 · GPU simulator](experiments/nirajan_experiments/05_gpu_simulator/README.md) | Discrete-event model of the 36-SM GPU running Experiments 1 and 02's exact schedules | Same as 1 and 02 | Measured kernel times | CPU | Predicts the measured 774M backward within 3% (124M is off by about 20%) |
| [06 · ZeRO from scratch](experiments/nirajan_experiments/06_zero_cpu/README.md) | ZeRO stages 0–3 on `torch.distributed` | Small model, float64 | Random tensors | CPU, 2–4 processes (gloo) | Weights match single-process training to 1e-14 |
| [07 · Async vs sync sweep](experiments/nirajan_experiments/07_checkpoint_bench/README.md) | PyTorch two-stream checkpointing benchmark with paired, interleaved timing | 24–48 GPT-2-style MLP blocks, width 768–2,048, 2k–16k tokens, BF16 | Random tensors | NCSA Delta: A100-SXM4-40GB and A40 (48 GB), one GPU per job | Sync and async bitwise identical to no checkpointing at full size; small copy within 8.3e-3 of FP32 autograd; 20 interleaved rounds, 95% CI |
| [08 · ZeRO + async recompute](experiments/nirajan_experiments/08_zero_async/README.md) | GPU ZeRO 0–3 trainer with weight prefetch and base/sync/async recompute | 100M, 805M, 2.4B parameters; BF16 compute, FP32 master weights and Adam | Random tensors | NCSA Delta: one node, 4 × A100-SXM4-40GB, NCCL | Weights within 3.5e-7 of single-process training on every rank; communication volume matches ZeRO theory; 3–4 shuffled repeat jobs, paired 95% CI; Nsight + NVTX |
| [4 · ZeRO-2 + Checkmate vs ZeRO-3](experiments/experiment4/README.md) | DeepSpeed training with Checkmate-planned selective checkpointing, profiled on Delta and solved on a workstation | Qwen3-4B-Base, 4.02B parameters, all trainable; BF16, FlashAttention-2, AdamW | FineWeb-Edu, about 56M pretokenized IDs in 4,096-token sequences, the same slices in both runs | NCSA Delta: 16 × A40 on 4 nodes, 16 data-parallel ranks | All-rank smoke test; finite losses on all ranks; matched-step loss difference at most 0.000551; 5 warmup + 30 measured steps |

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

#### Correctness: async gives exactly the same gradients

Running recompute on a second stream must not change the math. Sync and async gradients are **bitwise identical** to no checkpointing in every async implementation we built (Experiment 4 used synchronous DeepSpeed checkpointing and was validated by losses instead; see Goal 3):

- **Native CUDA (Experiment 1 and 02):** every gradient element at GPT-2 124M and 774M.
- **CPU reference (04):** 25 tests. A **negative control** shows the check is sensitive: removing the single `consumed` wait, which stops a slot from being overwritten before backward has read it, corrupts the gradients in 20 of 20 runs. [CPU reference](experiments/nirajan_experiments/04_cpu_reference/README.md)
- **PyTorch benchmark on Delta (07):** every reported config at full size, and a small copy within 8.3e-3 of FP32 autograd. The check also caught a real stream race in our own check code, which we fixed before taking any measurements. [Findings](experiments/nirajan_experiments/07_checkpoint_bench/results/FINDINGS.md)
- **ZeRO trainer (08):** weights within 3.5e-7 of single-process training on every rank and every variant. [Findings](experiments/nirajan_experiments/08_zero_async/results/FINDINGS.md)

#### Statistical sweep on A100 and A40: small gains that shrink with kernel size

To check that the single-GPU trend holds beyond one laptop GPU, we swept a PyTorch implementation on NCSA Delta (24 GPT-2-style MLP blocks, every other block checkpointed, 2 async slots, BF16). Each mode ran 20 interleaved timed rounds after 3 warmups. *Saves* is the median paired `(sync − async) / sync` with a bootstrap 95% CI. *Hidden* is the share of the recompute cost that async removed, `(sync − async) / (sync − no checkpointing)`.

| Width C | Tokens T | A100 saves | A100 hidden | A40 saves | A40 hidden |
| ---: | ---: | --- | ---: | --- | ---: |
| 768 | 2,048 | +3.88% (3.79 – 3.94) | 42% | +3.30% (3.05 – 3.61) | 30% |
| 1,024 | 8,192 | +1.96% (1.81 – 2.22) | 21% | +1.40% (1.30 – 1.54) | 14% |
| 1,600 | 8,192 | +1.30% (1.16 – 1.68) | 14% | **−0.33%** (−0.51 – −0.11) | −3% |
| 1,600 | 16,384 | +0.89% (0.77 – 1.10) | 10% | +0.27% (0.20 – 0.42) | 2% |
| 2,048 | 16,384 | +0.26% (0.14 – 0.54) | 3% | +0.19% (0.04 – 0.25) | 2% |

*Selected rows. The full table has 26 size × GPU configs plus 2 scheduling variants, with the CI above zero in 27 of 28.* [Full findings and raw data](experiments/nirajan_experiments/07_checkpoint_bench/results/FINDINGS.md)

- **The gain shrinks as each kernel grows.** At C=2,048 and T=16,384, every GEMM fills the GPU and async hides only 2–3% of the recompute.
- **Depth does not matter.** 48 blocks at C=1,600, T=8,192 save +1.25%, about the same as 24 blocks (+1.30%).
- **Giving the recovery stream priority hurts** (+1.34% instead of +1.96%), because backward is on the critical path. **Four slots instead of two help a little** (+2.26%) and cost 256 MiB more memory.
- This matches the native CUDA results above and on Experiment 02's 774M model: two independent implementations show the same trend.
- **How this fits the conclusion above.** In this benchmark the gain was usually statistically above zero, but it is small (mostly 0.2–2% at realistic sizes) and occasionally negative. Together with the slowdowns in the native GPT-2 shape screen and the SM-partitioning tests, that is why we do not call async a reliable speedup. It helps a little in some shapes and can hurt in others.

#### Why overlap saved little time

CUDA streams let independent kernels run concurrently when the GPU has resources available for both. In the ideal case, backward and recomputation keep their standalone speeds and finish sooner than the serial schedule. When backward already keeps the GPU busy, replay kernels can wait for resources, interleave with backward kernels, or run alongside them at reduced speed. Overlapping intervals on two streams can therefore produce little change in elapsed time.

![Actual Nsight kernels showing synchronous backward block 11, replay block 10, and backward block 10, compared with overlapping asynchronous execution](experiments/experiment1/results/nsight/two-stream-adjacent-blocks-actual.png)

*Actual GPU timestamps from the GPT-2 124M Nsight capture.* In the synchronous example, backward for block 11 finishes before replay for block 10 starts. In the asynchronous example, those two operations overlap for **161 µs**. Backward for block 10 starts after replay finishes in both examples. Both panels are aligned to the end of backward for block 10 at time zero and cropped at −1,250 µs. Some earlier asynchronous replay kernels fall outside the crop. The full 161 µs of overlap is visible. This is an example of the execution order. The timing table above reports measured performance across steps. [Scheduling schematic](experiments/experiment1/results/nsight/two-stream-adjacent-blocks.png) · [Raw 124M capture](experiments/experiment1/results/nsight/native_overlap.nsys-rep)

Across the 12 profiled steps per mode, asynchronous replay overlapped backward kernels for **5.34 ms per step** on average. All **18 recomputations** finished before their activations were needed, but matched backward kernel time increased from **22.66 ms** in the synchronous run to **25.36 ms** in the asynchronous run (**11.9% longer**). Gaps inside block backward also grew from **1.86 ms to 3.04 ms** even though the host had already submitted the next kernels. These are profiler measurements of block backward, separate from the whole-step results above. [Nsight capture](experiments/experiment1/results/nsight/stretch_774m.nsys-rep) · [Kernel-level analysis](experiments/experiment1/notes/backward_diagnosis.md) · [774M raw capture](experiments/experiment1/results/nsight/stretch_774m.nsys-rep)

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

#### How our results compare with the Async-Checkpoint paper

Our results support the paper's **mechanism** but not the **size** of its gains.

| | Async-Checkpoint (Ma et al., ICPP 2026) | This project |
| --- | --- | --- |
| Hardware and models | One RTX 3060 (12 GB), PyTorch 1.12; BERT, ResNet, U-Net, RRT-MVS | RTX 4070 Laptop, A100, A40; GPT-2 124M–774M, MLP stacks up to width 2,048, ZeRO models up to 2.4B |
| Share of recompute overhead removed | 53% (BERT), 63% (RRT-MVS) | 2–42%, typically 10–20% |
| Step-time gain over sync | About 10% (BERT), up to 1.14× (RRT-MVS) | 0.2–7% |
| Correctness evidence | Loss and accuracy curves | Bitwise-identical gradients and a negative control |
| Statistics | Single values | Paired 95% CIs over repeated, interleaved runs |
| Multi-GPU | Left as future work | Measured under ZeRO-3 (Goal 3): async can be slower when weight prefetch is on |

**Why the gains differ.** Async can only use GPU capacity that backward leaves idle. The paper reports its baseline GPU at about 52% utilization, while our larger GEMMs keep the GPU busy, as the A100/A40 sweep shows. Their synchronous overhead (20–31% of step time) was also larger than ours (about 10%), so there was more to hide. Their utilization figure comes from a monitoring tool that only shows whether *any* kernel is running. Our Nsight traces show that overlapping kernels slow each other down (774M backward kernels ran 11.9% longer), so the headroom such a tool suggests can be smaller in practice. [Async-Checkpoint paper](https://dl.acm.org/doi/pdf/10.1145/3832810.3832892)

### Goal 2 · Adapt Checkmate for asynchronous recomputation

Goal 1 demonstrated that asynchronous replay could overlap with backward, but it did not deliver a reliable speedup across workloads. We therefore did not adapt Checkmate to schedule asynchronous recomputation.

We did run Checkmate's plans under both schedules. We also measured how fast the solver is at our model sizes, since Checkmate reports solve times of up to an hour, which would limit its use for large models.

**Checkmate plan, sync vs async, GPT-2 774M (1,024 tokens, RTX 4070 Laptop).** The MILP (HiGHS) chose 19 of 36 blocks to replay under an 18-slot budget. Async received one extra lookahead slot. [Experiment 02](experiments/nirajan_experiments/02_checkmate_schedule/README.md)

| Mode | Peak tracked memory | Mean iteration |
| --- | ---: | ---: |
| No checkpointing | 6.055 GiB | 198.8 ms |
| Checkmate, sync | 4.617 GiB (−23.7%) | 226.1 ms |
| Checkmate, async | 4.693 GiB (−22.5%) | 221.1 ms |

Over 12 alternating paired rounds, async was **1.53% faster** than sync (95% CI 1.03–1.94%) and used 77.5 MiB more memory for the extra slot. All 774M gradient elements matched bit for bit.

**Solver speed at 4B scale.** For Experiment 4 we turned Qwen3-4B into operator graphs with 2,016–2,160 operators, 36 of them fused attention operators treated as opaque. All **14 plans** (microbatch 1–3, budgets 0–100%) solved to **optimal in 16–21 s each** on a workstation with the upstream Checkmate solver and HiGHS. [Solver logs](experiments/experiment4/results/delta-24806277/local-checkmate/)

**Why an async-aware Checkmate was not needed.** An async-aware cost model would let the solver treat hidden recompute as cheaper and choose to recompute more. But async hid only a small share of the recompute (Goal 1), and on Experiment 02's 774M plan async ran just 1.5% faster than sync. A cost model built on that small and workload-dependent saving would barely change the plans. It becomes worthwhile only on hardware or workloads that leave backward with substantial idle capacity.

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

**At the same microbatch, ZeRO-3 was faster.** Over 30 measured steps at microbatch 1, ZeRO-3 reached **19,493 tokens/s**, while Checkmate ZeRO-2 reached **14,036 tokens/s**. ZeRO-2 used **26.95 GiB** peak allocated per GPU versus **36.53 GiB** for ZeRO-3, a **26.2% reduction**. Both runs used the same model, hardware, precision, sequence length, and token order. The ZeRO stage and activation checkpointing policy both changed.

**At double the microbatch, Checkmate ZeRO-2 was faster in the short trial.** With the same nominal 50% budget, it processed **131,072 tokens per step** at **20,525 tokens/s**, **5.3% higher** than the microbatch-1 ZeRO-3 full run. It used **27.78 GiB** peak allocated per GPU, about **0.84 GiB more** than its own microbatch-1 run. ZeRO-3 with checkpointing off ran out of memory at microbatches 2 and 3. The striped bars mark the three-step ZeRO-2 trial. Its separate 30-step attempt ended after three warmups, so sustained throughput at microbatch 2 remains unverified. [Delta results archive](experiments/experiment4/results/delta-24806277/README.md)

![Peak allocated and reserved memory per GPU for the two matched runs and the microbatch-2 trial](experiments/experiment4/results/goal3-peak-memory.png)

![Aggregate tokens per second for the two matched runs and the microbatch-2 trial](experiments/experiment4/results/goal3-throughput.png)

The short uncheckpointed ZeRO-2 control adds context. At microbatch 1, it peaked at **35.60 GiB allocated per GPU**, within **0.93 GiB** of uncheckpointed ZeRO-3, over two measured steps. The practical advantage we measured came from using selective replay to make a larger microbatch fit. The matched-microbatch result still favors ZeRO-3 for throughput. [Uncheckpointed ZeRO-2 metrics](experiments/experiment4/results/delta-24806277/delta/results/zero2-mb1-no-checkpoint.z0jsGTn0/metrics.json)

**Why ZeRO-3 is faster at the same microbatch.** Per-step phase times (median over steps of the slowest rank) show where ZeRO-2's extra 1.3 s goes:

| Phase | ZeRO-3, no checkpointing | ZeRO-2 + Checkmate 50% |
| --- | ---: | ---: |
| Forward | 1.30 s | 0.68 s |
| Backward (incl. replay for ZeRO-2) | 1.93 s | 3.03 s |
| Optimizer step | 0.10 s | 0.93 s |

ZeRO-2's forward is faster because it does not gather weights. Its backward includes replay, and its optimizer step is about 0.83 s slower. That optimizer cost is the same at every microbatch, so doubling the microbatch spreads it over twice as many tokens. This is why microbatch 2 overtakes ZeRO-3. [ZeRO-3 metrics](experiments/experiment4/results/delta-24806277/delta/results/primary-4b-mb1.74rclss1/zero3-baseline-mb1-main/attempt-1/metrics.json) · [ZeRO-2 metrics](experiments/experiment4/results/delta-24806277/delta/results/primary-4b-mb1.74rclss1/zero2-optimized-mb1-target-50-main/attempt-1/metrics.json)

#### Async recompute under ZeRO-3: it competes with communication

Goal 3 also asks how ZeRO behaves with *async* checkpointing. We measured that on our own GPU ZeRO trainer on one Delta node (4 × A100-SXM4-40GB, NCCL). The table shows async vs sync recompute on ZeRO-3, paired per job with 95% CIs. **Negative means async is faster.** [Findings and raw data](experiments/nirajan_experiments/08_zero_async/results/FINDINGS.md)

| ZeRO-3 weight prefetch | 100M (3 jobs) | 805M (4 jobs) | 2.4B (3 jobs) |
| --- | --- | --- | --- |
| None | **−6.27% ± 1.23%** | **−1.79% ± 0.26%** | **−2.11% ± 0.35%** |
| 1 block ahead | −1.32% ± 0.73% | +0.46% ± 0.27% | +1.11% ± 0.45% |
| 2 blocks ahead | −1.04% ± 6.87% (noisy) | **+2.24% ± 0.22%** | **+2.21% ± 0.54%** |

- **Each optimization helps on its own.** Prefetching one block ahead makes ZeRO-3 3.6% faster at 805M and 6.9% faster at 2.4B. Without prefetch, async recompute is 1.8–6.3% faster than sync.
- **Together they interfere.** In an Nsight + NVTX capture (805M, prefetch 2), gradient reduce-scatter kernels took **921 µs** each with async recompute versus **454 µs** without it, and about half of their time overlapped recompute GEMMs. NCCL collectives are ordinary CUDA kernels that need SMs, and backward waits for every reduce-scatter, so the slowdown lands on the critical path.
- **Memory follows ZeRO theory.** At 805M, peak per GPU was 19.3 / 12.4 / 11.3 / 10.2 GiB for stages 0–3. At 2.4B, stage 0 ran out of memory.

**Pending:** a 9-job Delta run of ZeRO-2 vs ZeRO-3 × {none, sync, async} recompute × prefetch {0, 1, 2} on 4 × A100 was queued and is not in this repository yet.

## Summary

1. **Async checkpointing works and is correct, but it is bounded by idle GPU capacity.** Gradients are bitwise identical. On one GPU, async is typically 1–4% faster than sync and up to 7% on the smallest workloads. The gain falls toward zero as kernels grow and is occasionally negative.
2. **We reproduce the paper's mechanism, not its magnitude.** The paper removed 53–63% of the recompute overhead on an under-utilized GPU. We removed 2–42% on GPUs that backward already keeps busy.
3. **Checkmate solves fast enough to be practical.** 4B-scale plans solved to optimal in about 20 s, and a 774M plan cut peak memory by 24%. An async-aware cost model remains future work.
4. **With ZeRO, checkpointing pays off through the memory it frees, not through overlap.** ZeRO-2 + Checkmate fit twice the microbatch where ZeRO-3 ran out of memory, and was 5.3% faster in a short trial. Async recompute on ZeRO-3 competes with NCCL for SMs and can be up to 2.2% slower when prefetch is on.
