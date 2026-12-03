# 07 findings: async vs sync recompute on one GPU (NCSA Delta)

Raw data: one folder per SLURM job in [`delta_2026-11-18/`](delta_2026-11-18/), [`delta_2026-11-26/`](delta_2026-11-26/) and [`delta_2026-11-27/`](delta_2026-11-27/) (`bench.log`, `env.json`,
`samples.jsonl`, `summary.*`, `slurm.out`), merged in [`delta_2026-11-18/all_runs.csv`](delta_2026-11-18/all_runs.csv).
Code: commit `c4e326c`. All runs bf16, 24 GPT-2-style MLP blocks unless noted, every other block
checkpointed, 2 async slots, 3 warmup + 20 interleaved timed rounds per mode. Every reported config passed
the gradient check (sync and async bitwise identical to base).

## Batch 1 (2026-11-18): A100-SXM4-40GB (108 SMs) and A40 (84 SMs)

`saves` = median paired `(sync - async) / sync` with bootstrap 95% CI; `hidden` = `(sync - async) / (sync - base)`.

| width C | tokens T | A100 base / sync / async ms | A100 saves | A100 hidden | A40 saves | A40 hidden |
| ---: | ---: | --- | --- | ---: | --- | ---: |
| 768 | 2048 | 8.87 / 9.78 / 9.40 | +3.88% (3.79 .. 3.94) | 42% | +3.30% (3.05 .. 3.61) | 30% |
| 768 | 8192 | 31.56 / 35.51 / 34.64 | +2.32% (2.11 .. 2.50) | 22% | +2.41% (2.20 .. 2.54) | 22% |
| 768 | 16384 | 60.99 / 68.82 / 67.97 | +1.28% (1.12 .. 1.47) | 11% | +0.93% (0.71 .. 1.07) | 7% |
| 1024 | 2048 | 16.09 / 17.65 / 16.99 | +3.70% (3.60 .. 3.92) | 42% | +3.59% (3.23 .. 3.80) | 36% |
| 1024 | 8192 | 54.66 / 60.26 / 59.08 | +1.96% (1.81 .. 2.22) | 21% | +1.40% (1.30 .. 1.54) | 14% |
| 1024 | 16384 | 100.02 / 111.64 / 110.43 | +1.14% (0.85 .. 1.37) | 10% | +1.27% (1.20 .. 1.39) | 12% |
| 1600 | 2048 | 29.93 / 33.12 / 32.27 | +2.44% (2.42 .. 2.47) | 27% | +1.38% (1.18 .. 1.65) | 13% |
| 1600 | 8192 | 116.63 / 128.62 / 126.90 | +1.30% (1.16 .. 1.68) | 14% | **−0.33%** (−0.51 .. −0.11) | −3% |
| 2048 | 2048 | 47.94 / 52.58 / 52.02 | +1.06% (1.05 .. 1.06) | 12% | +1.37% (0.99 .. 1.52) | 15% |
| 2048 | 8192 | out of memory (benchmark bug) | | | +0.71% (0.56 .. 0.81) | 8% |
| 1600, 2048 | 16384 | out of memory (benchmark bug) | | | | |

Knobs, A100, C=1024 T=8192 (compare with +1.96% above):

| variant | saves | hidden | async activations |
| --- | --- | ---: | ---: |
| `--slots 4` | +2.26% (2.05 .. 2.39) | 25% | 2048 MiB (vs 1792 with 2 slots) |
| `--priority recovery-high` | +1.34% (0.98 .. 1.44) | 14% | 1792 MiB |

### What this says

1. **Async beats sync, reliably but modestly: +1% to +4%**, with confidence intervals above zero in 21 of
   the 22 measured configs (the exception is the A40 row below). It hides 10–42% of the recompute cost, never all of it.
2. **The benefit shrinks as the work per kernel grows** (larger C or T). Big GEMMs already occupy every SM,
   so the recovery stream has no idle capacity to use and mostly time-slices with backward.
3. **It agrees with the native CUDA results of experiments 01/02** (5.4% for GPT-2 124M at T=128; 1.5% for
   774M at T=1024): two independent implementations, same trend.
4. **The smaller A40 gains slightly less** and at one size async is measurably slower (−0.33%).
5. **More lookahead helps a little** (4 slots: +2.3% vs +2.0%) for 256 MiB more memory. **Prioritizing
   the recovery stream hurts** (+1.3%): it delays backward, which is on the critical path.

### Problems in this batch

- **Out of memory at large sizes was a benchmark bug, not a property of checkpointing.** The gradient check
  ran a full-size fp32 autograd copy of the model (≈25 GB) while all three modes' buffers were allocated.
  Fixed: the race check (sync/async vs base) still runs at full size, and the autograd check runs on a
  512-token copy. The `large` preset is now T=8192, since all three modes' buffers must coexist
  (T=16384 would need ~42 GB).

## Batch 2: rerun of the missing sizes

**Attempt 1 (2026-11-23) failed its check, which caught a real CUDA bug in the new check code.** Raw log:
[`delta_2026-11-23_failed_check/`](delta_2026-11-23_failed_check/). The full-size sync/async-vs-base check passed
bitwise, but the new small-copy check against autograd returned NaN for every mode. Cause: a stream race through
the caching allocator. The fp32 autograd reference ran on the default stream; Python returned while its kernels
were still queued; its freed memory went straight to the next Runner's buffers, which the Runner then wrote
from its own streams, which were not ordered after the default stream. The allocator only guarantees safe reuse
on the same stream. Batch 1 never hit it because all runners were built before any GPU work was queued, and
the CPU backend cannot have it.

Fix (`9847540`): every new CUDA stream first waits for the default stream (`wait_stream`), and the check
synchronizes before building each small runner. The 4 dependent jobs never ran (`afterok` dependency) and were
cancelled.

**Attempt 2 (2026-11-25/26, code `9847540`), raw data [`delta_2026-11-26/`](delta_2026-11-26/):** check
`24478095`, then `24478096`–`24478099`.

- **The race fix works on the GPU.** Every config that got through the check: sync and async bitwise identical
  to base at full size, and all modes match fp32 autograd on the small copy (no NaN).
- New measurements (same layout as the batch-1 table):

| GPU | width C | tokens T | base / sync / async ms | saves | hidden |
| --- | ---: | ---: | --- | --- | ---: |
| A100 | 768 (L12, check job) | 4096 | 8.28 / 9.29 / 9.00 | +3.16% (2.95 .. 4.17) | 29% |
| A100 | 2048 | 8192 | 175.33 / 193.23 / 192.01 | +0.59% (0.51 .. 0.74) | 7% |
| A100 | 1600 | 16384 | 231.03 / 254.72 / 252.34 | +0.89% (0.77 .. 1.10) | 10% |
| A40 | 1600 | 16384 | 494.88 / 546.29 / 545.22 | +0.27% (0.20 .. 0.42) | 2% |

  These continue the batch-1 trend: the bigger the kernels, the less async can hide (A40 at the largest size
  hides only 2%).
- **Still out of memory: C2048 × T16384 (A100 and A40) and `large` (L48 C1600 T8192).** All three failed inside
  the small-copy autograd check, not in the benchmark: the check made fp32 copies of *every* weight while the
  three full-size runners were resident. Fixed in `265fcc2`: the autograd check runs on the first 4 blocks only
  (a math bug shows up in any block); the full-size sync/async-vs-base race check is unchanged.

**Attempt 3 (2026-11-27, code `265fcc2`), raw data [`delta_2026-11-27/`](delta_2026-11-27/):** jobs `24635167`,
`24635169`, `24635170`, with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. All three fit and passed every
check (bitwise vs base at full size; within 8.3e-3 of fp32 autograd on L=4 T=512, limit 0.1).

| GPU | config | base / sync / async ms | saves | hidden |
| --- | --- | --- | --- | ---: |
| A100 | L24 C2048 T16384 | 347.85 / 382.34 / 381.15 | +0.26% (0.14 .. 0.54) | 3% |
| A40 | L24 C2048 T16384 | 782.86 / 862.01 / 860.47 | +0.19% (0.04 .. 0.25) | 2% |
| A100 | L48 C1600 T8192 (`large`) | 234.23 / 258.17 / 255.06 | +1.25% (1.10 .. 1.35) | 13% |

**The size sweep is now complete.** At the largest kernels (C2048, T16384) async hides only 2–3% of the
recompute: every GEMM fills the GPU, so the recovery stream has no idle SMs to use. Depth does not hurt the
way width and tokens do: 48 blocks at C1600 T8192 save +1.25%, about the same as 24 blocks (+1.30%,
batch 1), because what matters is the size of each kernel, not how many there are.

## Caveats

- MLP blocks only (no attention / LayerNorm); absolute times are not GPT-2 times, the comparison is fair
  because all modes run identical kernels.
- Each config was measured in one job on one node. Across-node variation was not measured in this batch.
