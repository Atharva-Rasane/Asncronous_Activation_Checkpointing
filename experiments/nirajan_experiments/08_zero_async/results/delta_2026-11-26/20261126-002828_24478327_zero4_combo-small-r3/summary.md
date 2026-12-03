| variant | step ms | fwd | bwd | opt | exposed comm | exposed recompute | activations MiB | peak MiB/GPU | state B/param (W+G+Adam) | comm per step (x model) | status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| zero3+sync | 23.52 | 7.38 | 14.79 | 1.38 | 4.48 | 1.53 | 560.0 | 1056 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+prefetch1+async | 21.31 | 6.73 | 13.38 | 1.37 | 2.08 | 0.02 | 624.0 | 1200 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+prefetch2 | 19.92 | 6.71 | 11.90 | 1.37 | 1.64 | 0.00 | 880.0 | 1424 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3 | 21.91 | 7.32 | 13.20 | 1.37 | 4.41 | 0.00 | 880.0 | 1392 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+prefetch2+async | 21.44 | 6.80 | 13.37 | 1.37 | 2.67 | 0.02 | 624.0 | 1233 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+prefetch1+sync | 21.56 | 6.66 | 13.51 | 1.38 | 1.54 | 1.73 | 560.0 | 1105 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+prefetch2+sync | 21.68 | 6.71 | 13.77 | 1.37 | 1.71 | 1.77 | 560.0 | 1121 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+async | 22.13 | 7.39 | 13.32 | 1.37 | 3.43 | 0.02 | 624.0 | 1217 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+prefetch1 | 21.65 | 6.84 | 13.35 | 1.37 | 2.28 | 0.00 | 880.0 | 1441 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
