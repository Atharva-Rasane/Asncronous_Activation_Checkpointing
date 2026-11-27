| variant | step ms | fwd | bwd | opt | exposed comm | exposed recompute | activations MiB | peak MiB/GPU | state B/param (W+G+Adam) | comm per step (x model) | status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| zero3+prefetch1+async | 368.23 | 97.11 | 224.59 | 46.26 | 35.22 | 0.05 | 4272.0 | 14592 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+prefetch2 | 336.60 | 97.21 | 192.98 | 46.26 | 22.76 | 0.00 | 6960.0 | 16992 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+prefetch2+sync | 363.61 | 97.51 | 219.79 | 46.26 | 22.23 | 27.44 | 4080.0 | 14112 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+prefetch1+sync | 363.90 | 97.13 | 220.37 | 46.26 | 22.43 | 27.48 | 4080.0 | 13968 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+prefetch1 | 336.18 | 97.06 | 193.01 | 46.27 | 22.60 | 0.00 | 6960.0 | 16848 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3 | 361.06 | 109.32 | 205.34 | 46.25 | 63.93 | 0.00 | 6960.0 | 16704 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+prefetch2+async | 372.55 | 97.53 | 228.63 | 46.25 | 52.40 | 0.05 | 4272.0 | 14753 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+sync | 386.67 | 109.43 | 230.98 | 46.25 | 64.18 | 24.55 | 4080.0 | 13841 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+async | 379.12 | 109.78 | 222.99 | 46.27 | 56.47 | 0.05 | 4272.0 | 14481 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
