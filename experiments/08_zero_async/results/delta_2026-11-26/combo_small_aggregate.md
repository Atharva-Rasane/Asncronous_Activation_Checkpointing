3 run(s): 20261125-221326_24478325_zero4_combo-small-r1, 20261126-002649_24478326_zero4_combo-small-r2, 20261126-002828_24478327_zero4_combo-small-r3

Mean over runs of each run's median, ± 95% CI half-width (Student t over runs).

| variant | runs | step_ms ms | backward_ms ms | comm_ms ms | recompute_ms ms |
|---|---:|---:|---:|---:|---:|
| zero3+prefetch1+async | 3 | 21.30 ± 0.11 | 13.30 ± 0.23 | 2.00 ± 0.22 | 0.02 ± 0.00 |
| zero3+prefetch2 | 3 | 21.31 ± 5.90 | 12.86 ± 3.83 | 1.73 ± 0.22 | 0.00 ± 0.00 |
| zero3+prefetch2+sync | 3 | 21.95 ± 0.76 | 13.84 ± 0.49 | 1.71 ± 0.02 | 1.75 ± 0.05 |
| zero3+prefetch1+sync | 3 | 21.58 ± 0.07 | 13.57 ± 0.13 | 1.61 ± 0.16 | 1.73 ± 0.04 |
| zero3+prefetch1 | 3 | 21.71 ± 3.83 | 13.31 ± 2.82 | 1.92 ± 0.79 | 0.00 ± 0.00 |
| zero3 | 3 | 21.88 ± 0.06 | 13.19 ± 0.03 | 4.40 ± 0.02 | 0.00 ± 0.00 |
| zero3+prefetch2+async | 3 | 21.71 ± 1.17 | 13.57 ± 0.87 | 2.74 ± 0.22 | 0.02 ± 0.00 |
| zero3+sync | 3 | 23.62 ± 0.47 | 14.77 ± 0.04 | 4.52 ± 0.27 | 1.53 ± 0.01 |
| zero3+async | 3 | 22.14 ± 0.17 | 13.35 ± 0.09 | 3.48 ± 0.20 | 0.02 ± 0.00 |

Paired difference in step time vs **zero3+sync**, per run then averaged (negative = faster than the baseline):

| variant | runs | Δ step ms | Δ step % | CI excludes 0? |
|---|---:|---:|---:|---|
| zero3+prefetch1+async | 3 | -2.33 ± 0.58 | -9.84 ± 2.23% | yes |
| zero3+prefetch2 | 3 | -2.31 ± 6.16 | -9.75 ± 26.02% | no |
| zero3+prefetch2+sync | 3 | -1.68 ± 0.37 | -7.10 ± 1.65% | yes |
| zero3+prefetch1+sync | 3 | -2.04 ± 0.42 | -8.63 ± 1.60% | yes |
| zero3+prefetch1 | 3 | -1.91 ± 4.25 | -8.05 ± 17.80% | no |
| zero3 | 3 | -1.74 ± 0.47 | -7.35 ± 1.82% | yes |
| zero3+prefetch2+async | 3 | -1.91 ± 1.48 | -8.07 ± 6.15% | yes |
| zero3+async | 3 | -1.48 ± 0.32 | -6.27 ± 1.23% | yes |
