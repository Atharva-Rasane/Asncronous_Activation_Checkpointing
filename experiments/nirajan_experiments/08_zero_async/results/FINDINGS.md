# 08 findings: ZeRO stages, weight prefetch and async recompute on 4 × A100 (NCSA Delta)

## Summary (batches 2 and 3, 3–4 repeat jobs per size, 95% CIs)

On ZeRO-3 with 4 × A100, **async activation recompute and ZeRO-3 weight prefetch do not combine**. Each
helps alone; together, async recompute turns from a gain into a loss, and the deeper the prefetch, the larger
the loss. The pattern holds at 805M and 2.4B parameters; at 100M parameters async never loses.

Async recompute vs sync recompute, paired per job (negative = async faster); exposed communication async / sync:

| prefetch depth | small, 100M (3 jobs) | medium, 805M (4 jobs) | large, 2.4B (3 jobs) |
| --- | --- | --- | --- |
| 0 (gather on demand) | **−6.27% ± 1.23%** · 3.5 / 4.5 ms | **−1.79% ± 0.26%** · 21.1 / 25.7 ms | **−2.11% ± 0.35%** · 57.0 / 64.8 ms |
| 1 block ahead | **−1.32% ± 0.73%** · 2.0 / 1.6 ms | **+0.46% ± 0.27%** · 13.6 / 9.5 ms | **+1.11% ± 0.45%** · 35.9 / 23.0 ms |
| 2 blocks ahead | −1.04% ± 6.87% (noisy) · 2.7 / 1.7 ms | **+2.24% ± 0.22%** · 26.4 / 9.4 ms | **+2.21% ± 0.54%** · 51.4 / 23.0 ms |

With 2 blocks of prefetch, async recompute gives back most of the overlap that prefetch had won (medium:
exposed communication 9.4 → 26.4 ms, the no-prefetch level is 25.1). The small model's steps are ~22 ms and
partly launch-bound, so its job-to-job spread is large (its prefetch2 baseline ranged 20.0–24.1 ms).

**Mechanism, found with Nsight + NVTX (batch 4): async recompute slows down the *reduce-scatters*, which
backward waits for in full.** `comm_ms` ("exposed communication") counts every time the compute stream waits
for a collective, and the gradient reduce-scatter is synchronous: backward of block l waits for its whole
reduce-scatter. In `zero3+prefetch2`, GPU 0, per timed step:

| | reduce-scatter kernels | of which run alongside recompute | all-gather kernels | of which alongside recompute |
| --- | --- | ---: | --- | ---: |
| sync recompute | 10.9 ms (454 µs each) | 0.0 ms | 35.8 ms (746 µs) | 0.0 ms |
| async recompute | **22.1 ms (921 µs each)** | **11.0 ms** | 42.4 ms (884 µs) | 11.7 ms |

The reduce-scatters take twice as long when recompute kernels run beside them, and that +11 ms is directly
on the critical path. That is most of the +18 ms rise in exposed communication (9.6 → 27.6 ms in this job);
the rest is the waits for all-gathers that are slowed the same way. The all-gathers being slower matters less,
because prefetch hides them. Without prefetch, recompute on the recovery stream is gated by its own
on-demand gather, so it rarely coincides with a reduce-scatter (0.0 ms overlap; reduce-scatter 451 → 550 µs).
With prefetch, its weights are already there, and recompute runs exactly while backward's reduce-scatters do.

Why the kernels slow down: NCCL collectives are ordinary CUDA kernels that need SMs and memory bandwidth.
A recompute GEMM fills the SMs, so the NCCL kernel gets fewer of them and copies slower.

Also measured: prefetching 1 block ahead makes ZeRO-3 3.55% ± 0.30% faster (exposed communication 25 → 9.5 ms);
2 blocks ahead adds nothing. Checkpointing every other block saves 2.8 GiB of activations per GPU (6976 →
4160 MiB) and costs ~19 ms of recompute (+9.4% with prefetch 1, sync).

Nsight analysis: [`delta_2026-11-27/nsys_comm_overlap.py`](delta_2026-11-27/nsys_comm_overlap.py) and its
output [`delta_2026-11-27/nsys_comm_overlap.txt`](delta_2026-11-27/nsys_comm_overlap.txt).
Full tables: [`delta_2026-11-24/combo_aggregate.md`](delta_2026-11-24/combo_aggregate.md) (medium),
[`delta_2026-11-26/combo_small_aggregate.md`](delta_2026-11-26/combo_small_aggregate.md),
[`delta_2026-11-26/combo_large_aggregate.md`](delta_2026-11-26/combo_large_aggregate.md), paired numbers in
[`delta_2026-11-26/async_vs_sync_by_prefetch.txt`](delta_2026-11-26/async_vs_sync_by_prefetch.txt).

Raw data: one folder per SLURM job in [`delta_2026-11-18/`](delta_2026-11-18/) (`bench.log`, `rank*.log`,
`env.json`, `samples.jsonl`, `summary.*`, `slurm.out`), likewise `delta_2026-11-24/` and `delta_2026-11-26/`. One node, 4 × A100-SXM4-40GB, NCCL, bf16 compute with
fp32 master weights and fp32 Adam. `medium` = 24 blocks, width 2048 (805M parameters), 8192 tokens per GPU.

## Batch 1 (2026-11-18, code `2fbc926`): times later reproduced by batch 2

**Problem found afterwards: the training loss diverged to infinity in every real-size run** (the small check
job was finite). The default Adam learning rate 1e-3 is too large at width 2048: Adam moves every weight by
about `lr` per step and each output sums 2048 inputs, so the first updates blow the activations up (reproduced
on CPU: 4 blocks at width 2048 jump from loss 0.76 to 140 in one step; lr 1e-4 trains smoothly). The
correctness check did not catch it because it runs at width ≤ 128, where 1e-3 is stable.

What this does and does not affect:
- **Memory and communication volume are unaffected** (they depend on shapes, not values).
- **Times were unaffected**: batch 2, with finite losses, reproduced them (zero3 + async − sync: −3.8 / +0.6 /
  +5.4 ms for prefetch 0 / 1 / 2 in batch 1, −4.1 / +1.0 / +5.0 ms in batch 2).

Fixed: default `lr = 0.25 / width` (≈1e-3 at width 256, 1.2e-4 at 2048), and a variant whose loss becomes
non-finite is now marked `diverged` instead of timed.

### Memory: exactly the ZeRO accounting

| stage | state bytes/param (W + G + Adam incl. fp32 master) | peak GiB/GPU, medium | 2.4B model (`large`) |
| --- | --- | ---: | --- |
| 0 | 2 + 2 + 12 = 16 | 19.3 | **out of memory** (predicted: 39 GB) |
| 1 | 2 + 2 + 3 = 7 | 12.4 | fits, 22.9 GiB |
| 2 | 2 + 0.5 + 3 = 5.5 | 11.3 | fits, 19.6 GiB |
| 3 | 0.5 + 0.5 + 3 = 4 | 10.2 | fits, 16.3 GiB |

Communication per step matched the theory: all-reduce 1.0× model (stage 0); reduce-scatter 1.0 + all-gather
1.0 (stages 1–2); all-gather 2.0 + reduce-scatter 1.0 (stage 3).

### Time (provisional), medium

| variant | step ms | fwd / bwd / opt | exposed comm ms |
| --- | ---: | --- | ---: |
| zero0 | 242.96 | 59.1 / 123.2 / 60.7 | 14.7 |
| zero1 | 200.35 | 59.4 / 116.1 / 24.9 | 17.8 |
| zero2 | 200.41 | 59.5 / 116.0 / 24.9 | 17.6 |
| zero3 | 206.82 | 67.9 / 122.8 / 16.1 | 25.0 |
| zero3 + prefetch 1 | 197.01 | 64.5 / 116.4 / 16.1 | 9.1 |
| zero3 + prefetch 2 | 196.94 | 64.7 / 116.2 / 16.1 | 8.8 |

- Stages 1–2 are **faster** than stage 0: Adam runs on 1/4 of the weights per GPU (61 → 25 ms).
- Prefetching one block ahead cuts exposed communication 25 → 9 ms; two blocks ahead adds nothing.

### ZeRO-3 × prefetch × recompute (provisional), medium, one job

| | recompute sync | recompute async | async − sync |
| --- | ---: | ---: | ---: |
| no prefetch | 225.36 | 221.53 | −3.8 ms (−1.7%) |
| prefetch 1 | 218.97 | 219.52 | +0.6 ms |
| prefetch 2 | 219.01 | 224.36 | **+5.4 ms (+2.4%)**, exposed comm 10 → 28 ms |

Hypothesis from this single job: async recompute helps when communication is exposed anyway, but once
prefetch overlaps communication with backward, the recompute kernels and the NCCL kernels compete for the same
SMs, and async recompute stops helping or hurts. **Not established:** the same zero3 baseline varied by ~1.5%
between jobs (204.7 / 206.8 / 207.6 ms), comparable to these differences.

## Batch 2 (2026-11-23/24, code `16a2825`)

Raw data: [`delta_2026-11-24/`](delta_2026-11-24/). Jobs: check `24348667`, combo repeats `24348668`–`24348671`
(`--shuffle 1..4`, so each ran the 9 variants in a different order, on different nodes), medium `24348672`,
large `24348673`, prefetch `24348674`. Default lr is now `0.25 / width` (1.2e-4 at width 2048).

- Every correctness check passed (weights within 3.5e-7 of single-process training, every rank, every variant).
- Memory, communication volume and the stage-0 out-of-memory at 2.4B parameters reproduced exactly.
- Times reproduced batch 1 within ~2% (this batch's nodes ran ~2% slower overall: zero3 210.6 vs 206.8 ms).
- Repeat spread is small: ±1.6–2.0 ms (95% CI) on ~200 ms steps; paired differences ±0.2–0.6 ms.

### Known issue: the loss still rises during the timed steps

The losses are finite now, but at width 2048 with 24 blocks the loss grows from 1.26 to ~170 over 23 steps:
`0.25 / width` is still too large for 24 blocks (on CPU, 4 blocks at width 2048 trained fine with 1e-4). This
does not affect step time (the GPU does the same work for any finite values, and batch 1 with infinite losses
gave the same times), but the "training" is not a meaningful optimization. To fix: also scale the default lr by
depth, and check on a small GPU job that the loss decreases.

## Batch 3 (2026-11-25/26, code `db664b1`)

Raw data: [`delta_2026-11-26/`](delta_2026-11-26/). Jobs: Nsight `24478324`, small combo `24478325`–`24478327`,
large combo `24478328`–`24478330` (`--stages 3 --prefetch 0,1,2 --recompute base,sync,async --shuffle 1..3`).
All correctness checks passed (3.5e-7). `large` = 32 blocks, width 3072, 4096 tokens per GPU; stage 3 peaks at
~16.7 GiB/GPU with async recompute.

- **large, 2.4B:** same crossover as medium (table above). Prefetch 1 alone (no recompute): 359.4 → 334.6 ms
  (−6.9%), exposed communication 64 → 23 ms. Async recompute with prefetch 2 pushes it back to 51 ms.
- **small, 100M:** async helps at prefetch 0 and 1; prefetch 2 inconclusive (CI ±6.9%). Steps are short enough
  that kernel-launch overhead and noise dominate.
- **Nsight** (`NSYS=1`, medium, prefetch 2, sync then async, 2 warmup + 5 steps): numbers in the summary;
  queries in [`delta_2026-11-26/nsys_analysis.sql`](delta_2026-11-26/nsys_analysis.sql). The `.nsys-rep` (7 MB)
  stays out of git (Delta and the local `runs/`).

## Batch 4 (2026-11-27, code `79212cc`): Nsight with NVTX ranges

Raw data: [`delta_2026-11-27/`](delta_2026-11-27/). Job `24635171`: `NSYS=1`, medium, `--stages 3 --prefetch 0,2
--recompute sync,async --warmup 2 --rounds 5 --no-check --nvtx`. The timings reproduce the repeats: prefetch 2,
sync 224.9 vs async 230.0 ms, exposed communication 9.6 vs 27.6 ms. The `.nsys-rep` (14 MB) stays out of git.
NVTX ranges per block (`fwd bN`, `bwd bN`, `gather issue vV bN`, `gather wait vV bN <lane>`, `recompute bN`,
`reduce-scatter bN`) map every kernel to a block and a lane; the table in the summary comes from them.

## Next

1. **Test the mechanism with a fix that needs no code:** `TORCH_NCCL_HIGH_PRIORITY=1` puts NCCL's streams at
   high priority, so the GPU schedules collective kernels ahead of queued recompute kernels. If
   reduce-scatters go back to ~450 µs and async wins again with prefetch, the mechanism is confirmed.
2. Make the reduce-scatter asynchronous (`async_op=True`, waited before the optimizer), as FSDP does, so a slow
   reduce-scatter is no longer on backward's critical path.
3. Fix the default lr for depth (known issue above).
