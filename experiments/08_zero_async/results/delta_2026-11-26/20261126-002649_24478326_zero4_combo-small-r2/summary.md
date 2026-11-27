| variant | step ms | fwd | bwd | opt | exposed comm | exposed recompute | activations MiB | peak MiB/GPU | state B/param (W+G+Adam) | comm per step (x model) | status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| zero3+prefetch1 | 23.29 | 7.23 | 14.43 | 1.37 | 1.73 | 0.00 | 880.0 | 1392 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+prefetch2 | 24.05 | 7.01 | 14.64 | 1.37 | 1.81 | 0.00 | 880.0 | 1408 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+prefetch1+sync | 21.58 | 6.65 | 13.61 | 1.37 | 1.66 | 1.72 | 560.0 | 1072 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+prefetch1+async | 21.33 | 6.68 | 13.32 | 1.37 | 2.01 | 0.02 | 624.0 | 1200 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+prefetch2+sync | 21.88 | 6.87 | 13.70 | 1.37 | 1.72 | 1.73 | 560.0 | 1104 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+async | 22.08 | 7.39 | 13.33 | 1.37 | 3.44 | 0.02 | 624.0 | 1201 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+prefetch2+async | 22.26 | 6.82 | 13.98 | 1.37 | 2.84 | 0.02 | 624.0 | 1249 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+sync | 23.51 | 7.42 | 14.76 | 1.37 | 4.44 | 1.52 | 560.0 | 1105 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3 | 21.86 | 7.31 | 13.19 | 1.37 | 4.40 | 0.00 | 880.0 | 1425 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
