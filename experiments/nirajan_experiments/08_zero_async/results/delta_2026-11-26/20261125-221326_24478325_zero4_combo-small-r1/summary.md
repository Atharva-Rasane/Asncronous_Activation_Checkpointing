| variant | step ms | fwd | bwd | opt | exposed comm | exposed recompute | activations MiB | peak MiB/GPU | state B/param (W+G+Adam) | comm per step (x model) | status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| zero3+prefetch1+async | 21.25 | 6.66 | 13.21 | 1.37 | 1.90 | 0.02 | 624.0 | 1200 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+prefetch2 | 19.96 | 6.76 | 12.04 | 1.37 | 1.73 | 0.00 | 880.0 | 1424 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+prefetch2+sync | 22.28 | 6.82 | 14.07 | 1.37 | 1.71 | 1.76 | 560.0 | 1104 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+prefetch1+sync | 21.61 | 6.66 | 13.59 | 1.37 | 1.64 | 1.74 | 560.0 | 1088 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+prefetch1 | 20.20 | 6.71 | 12.16 | 1.38 | 1.74 | 0.00 | 880.0 | 1408 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3 | 21.89 | 7.33 | 13.18 | 1.37 | 4.40 | 0.00 | 880.0 | 1392 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+prefetch2+async | 21.44 | 6.77 | 13.37 | 1.38 | 2.71 | 0.02 | 624.0 | 1233 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+sync | 23.84 | 7.70 | 14.78 | 1.38 | 4.64 | 1.53 | 560.0 | 1089 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+async | 22.21 | 7.49 | 13.39 | 1.37 | 3.57 | 0.02 | 624.0 | 1217 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
