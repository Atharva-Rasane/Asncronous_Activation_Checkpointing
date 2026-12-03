| variant | step ms | fwd | bwd | opt | exposed comm | exposed recompute | activations MiB | peak MiB/GPU | state B/param (W+G+Adam) | comm per step (x model) | status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| zero0 | 30.87 | 6.98 | 15.76 | 8.13 | 2.72 | 0.00 | 880.0 | 2544 | 2.00 + 2.00 + 12.00 = 16.00 | all_reduce 1.00 | ok |
| zero1 | 24.92 | 6.98 | 14.51 | 3.39 | 3.45 | 0.00 | 880.0 | 1648 | 2.00 + 2.00 + 3.00 = 7.00 | reduce_scatter 1.00, all_gather 1.00 | ok |
| zero2 | 24.86 | 6.98 | 14.49 | 3.39 | 3.44 | 0.00 | 880.0 | 1504 | 2.00 + 0.50 + 3.00 = 5.50 | reduce_scatter 1.00, all_gather 1.00 | ok |
| zero3 | 26.59 | 8.80 | 16.15 | 1.63 | 4.99 | 0.00 | 880.0 | 1376 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
