# 08 findings: ZeRO stages, weight prefetch and async recompute on 4 × A100 (NCSA Delta)

## Summary (batch 2, 4 repeat jobs, 95% CIs)

On ZeRO-3 with 4 × A100 and an 805M-parameter model, **async activation recompute and ZeRO-3 weight prefetch
do not combine**. Each helps alone; together, async recompute turns from a gain into a loss, and the deeper
the prefetch, the larger the loss:

| prefetch depth | async recompute vs sync recompute (paired per job) | exposed communication, async |
| --- | --- | ---: |
| 0 (gather on demand) | **−1.79% ± 0.26%** (async faster) | 21.1 ms (sync: 25.7) |
| 1 block ahead | **+0.46% ± 0.27%** (async slower) | 13.6 ms (sync: 9.5) |
| 2 blocks ahead | **+2.24% ± 0.22%** (async slower) | 26.4 ms (sync: 9.4) |

With 2 blocks of prefetch, async recompute brings exposed communication back to where it was **without any
prefetch** (26.4 vs 25.1 ms): the overlap prefetch had won is lost. The likely mechanism is competition for SMs
between recompute kernels (recovery stream) and NCCL's all-gather kernels (NCCL's stream), which delays the
gathers that backward then waits for. **This is a hypothesis; the Nsight trace that would confirm it has not
been taken yet.**

Also measured: prefetching 1 block ahead makes ZeRO-3 3.55% ± 0.30% faster (exposed communication 25 → 9.5 ms);
2 blocks ahead adds nothing. Checkpointing every other block saves 2.8 GiB of activations per GPU (6976 →
4160 MiB) and costs ~19 ms of recompute (+9.4% with prefetch 1, sync).

Full table: [`delta_2026-11-24/combo_aggregate.md`](delta_2026-11-24/combo_aggregate.md).

Raw data: one folder per SLURM job in [`delta_2026-11-18/`](delta_2026-11-18/) (`bench.log`, `rank*.log`,
`env.json`, `samples.jsonl`, `summary.*`, `slurm.out`). One node, 4 × A100-SXM4-40GB, NCCL, bf16 compute with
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

## Next

1. Nsight Systems trace of `zero3+prefetch2+async` vs `zero3+prefetch2+sync` (`nsys profile` with NVTX
   ranges) to see whether recompute kernels actually delay the NCCL all-gathers.
2. Ways to make them cooperate: give the NCCL/compute stream priority over recompute, limit recompute to
   phases where no gather is in flight, or cap recompute's SM share.
3. A second model size, to see whether the crossover depends on the compute-to-communication ratio.
