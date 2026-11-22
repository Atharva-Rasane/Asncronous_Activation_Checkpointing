# 08 findings: ZeRO stages, weight prefetch and async recompute on 4 × A100 (NCSA Delta)

Raw data: one folder per SLURM job in [`delta_2026-11-18/`](delta_2026-11-18/) (`bench.log`, `rank*.log`,
`env.json`, `samples.jsonl`, `summary.*`, `slurm.out`). One node, 4 × A100-SXM4-40GB, NCCL, bf16 compute with
fp32 master weights and fp32 Adam. `medium` = 24 blocks, width 2048 (805M parameters), 8192 tokens per GPU.

## Batch 1 (2026-11-18, code `2fbc926`): valid for memory and communication, provisional for time

**Problem found afterwards: the training loss diverged to infinity in every real-size run** (the small check
job was finite). The default Adam learning rate 1e-3 is too large at width 2048: Adam moves every weight by
about `lr` per step and each output sums 2048 inputs, so the first updates blow the activations up (reproduced
on CPU: 4 blocks at width 2048 jump from loss 0.76 to 140 in one step; lr 1e-4 trains smoothly). The
correctness check did not catch it because it runs at width ≤ 128, where 1e-3 is stable.

What this does and does not affect:
- **Memory and communication volume are unaffected** (they depend on shapes, not values).
- **Times are probably unaffected** (GPU arithmetic and NCCL run at the same speed on inf/NaN), but this is not
  verified, so batch 1 timings are provisional until batch 2 reproduces them.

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

## Batch 2: repeats with the fixed learning rate

Submitted: `combo` × 4 repeat jobs with shuffled variant order (`--shuffle <seed>`), plus `medium`, `large` and
`prefetch` once more. Analysis: `aggregate.py` (mean over jobs ± 95% CI, paired per job). Results will be
added here.
