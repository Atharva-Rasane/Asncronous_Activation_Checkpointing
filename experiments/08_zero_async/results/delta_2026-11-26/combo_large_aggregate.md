3 run(s): 20261126-002821_24478330_zero4_combo-large-r3, 20261126-002827_24478328_zero4_combo-large-r1, 20261126-002827_24478329_zero4_combo-large-r2

Mean over runs of each run's median, ± 95% CI half-width (Student t over runs).

| variant | runs | step_ms ms | backward_ms ms | comm_ms ms | recompute_ms ms |
|---|---:|---:|---:|---:|---:|
| zero3+sync | 3 | 384.90 ± 3.81 | 229.71 ± 2.77 | 64.82 ± 1.44 | 24.34 ± 0.46 |
| zero3+prefetch1+async | 3 | 365.71 ± 5.46 | 222.85 ± 3.75 | 35.95 ± 1.56 | 0.05 ± 0.00 |
| zero3+prefetch2 | 3 | 334.98 ± 3.90 | 191.94 ± 2.74 | 23.30 ± 3.40 | 0.00 ± 0.00 |
| zero3 | 3 | 359.36 ± 3.81 | 204.21 ± 2.47 | 64.19 ± 0.59 | 0.00 ± 0.00 |
| zero3+prefetch2+async | 3 | 369.54 ± 6.54 | 226.37 ± 4.88 | 51.44 ± 2.68 | 0.05 ± 0.00 |
| zero3+prefetch1+sync | 3 | 361.68 ± 4.87 | 218.89 ± 3.23 | 23.02 ± 2.28 | 27.26 ± 0.48 |
| zero3+prefetch2+sync | 3 | 361.54 ± 4.56 | 218.58 ± 2.84 | 23.02 ± 1.94 | 27.25 ± 0.41 |
| zero3+async | 3 | 376.76 ± 5.07 | 221.27 ± 3.68 | 56.96 ± 1.08 | 0.05 ± 0.00 |
| zero3+prefetch1 | 3 | 334.63 ± 3.71 | 192.00 ± 2.73 | 23.42 ± 3.76 | 0.00 ± 0.00 |

Paired difference in step time vs **zero3+sync**, per run then averaged (negative = faster than the baseline):

| variant | runs | Δ step ms | Δ step % | CI excludes 0? |
|---|---:|---:|---:|---|
| zero3+prefetch1+async | 3 | -19.19 ± 1.70 | -4.99 ± 0.49% | yes |
| zero3+prefetch2 | 3 | -49.92 ± 1.85 | -12.97 ± 0.47% | yes |
| zero3 | 3 | -25.54 ± 0.97 | -6.63 ± 0.25% | yes |
| zero3+prefetch2+async | 3 | -15.36 ± 2.79 | -3.99 ± 0.76% | yes |
| zero3+prefetch1+sync | 3 | -23.22 ± 1.38 | -6.03 ± 0.40% | yes |
| zero3+prefetch2+sync | 3 | -23.35 ± 1.14 | -6.07 ± 0.33% | yes |
| zero3+async | 3 | -8.13 ± 1.28 | -2.11 ± 0.35% | yes |
| zero3+prefetch1 | 3 | -50.27 ± 1.77 | -13.06 ± 0.44% | yes |
