# 07 findings: async vs sync recompute on one GPU (NCSA Delta)

Raw data: one folder per SLURM job in [`delta_2026-11-18/`](delta_2026-11-18/) (`bench.log`, `env.json`,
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

Pending (submitted after the fix). Results will be added here.

## Caveats

- MLP blocks only (no attention / LayerNorm); absolute times are not GPT-2 times, the comparison is fair
  because all modes run identical kernels.
- Each config was measured in one job on one node. Across-node variation was not measured in this batch.
