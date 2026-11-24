4 run(s): 20261124-043455_24348668_zero4_combo-r1, 20261124-043749_24348669_zero4_combo-r2, 20261124-043749_24348670_zero4_combo-r3, 20261124-044315_24348671_zero4_combo-r4

Mean over runs of each run's median, ± 95% CI half-width (Student t over runs).

| variant | runs | step_ms ms | backward_ms ms | comm_ms ms | recompute_ms ms |
|---|---:|---:|---:|---:|---:|
| zero3+prefetch1+async | 4 | 223.14 ± 1.90 | 141.00 ± 1.19 | 13.61 ± 0.96 | 0.04 ± 0.00 |
| zero3+prefetch2 | 4 | 203.37 ± 1.97 | 121.33 ± 1.10 | 9.35 ± 0.75 | 0.00 ± 0.00 |
| zero3+prefetch2+sync | 4 | 222.18 ± 1.91 | 140.09 ± 1.53 | 9.37 ± 0.98 | 19.66 ± 0.11 |
| zero3+prefetch1+sync | 4 | 222.13 ± 1.73 | 140.31 ± 1.39 | 9.45 ± 0.88 | 19.67 ± 0.13 |
| zero3+prefetch1 | 4 | 203.10 ± 1.84 | 121.39 ± 1.50 | 9.53 ± 0.97 | 0.00 ± 0.00 |
| zero3 | 4 | 210.57 ± 1.61 | 125.90 ± 1.24 | 25.07 ± 0.84 | 0.00 ± 0.00 |
| zero3+prefetch2+async | 4 | 227.15 ± 1.90 | 144.96 ± 1.55 | 26.44 ± 1.38 | 0.04 ± 0.00 |
| zero3+sync | 4 | 229.11 ± 1.80 | 144.31 ± 1.39 | 25.68 ± 1.07 | 17.67 ± 0.15 |
| zero3+async | 4 | 225.01 ± 1.76 | 139.97 ± 1.32 | 21.12 ± 1.03 | 0.04 ± 0.00 |

Paired difference in step time vs **zero3+sync**, per run then averaged (negative = faster than the baseline):

| variant | runs | Δ step ms | Δ step % | CI excludes 0? |
|---|---:|---:|---:|---|
| zero3+prefetch1+async | 4 | -5.97 ± 0.47 | -2.61 ± 0.21% | yes |
| zero3+prefetch2 | 4 | -25.74 ± 0.57 | -11.23 ± 0.28% | yes |
| zero3+prefetch2+sync | 4 | -6.93 ± 0.56 | -3.03 ± 0.25% | yes |
| zero3+prefetch1+sync | 4 | -6.98 ± 0.17 | -3.05 ± 0.07% | yes |
| zero3+prefetch1 | 4 | -26.01 ± 0.35 | -11.35 ± 0.18% | yes |
| zero3 | 4 | -18.54 ± 0.38 | -8.09 ± 0.14% | yes |
| zero3+prefetch2+async | 4 | -1.96 ± 0.38 | -0.86 ± 0.17% | yes |
| zero3+async | 4 | -4.10 ± 0.61 | -1.79 ± 0.26% | yes |
