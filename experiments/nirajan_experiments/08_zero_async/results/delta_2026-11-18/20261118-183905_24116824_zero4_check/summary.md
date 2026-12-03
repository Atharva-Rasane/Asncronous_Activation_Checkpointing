| variant | step ms | fwd | bwd | opt | exposed comm | exposed recompute | activations MiB | peak MiB/GPU | state B/param (W+G+Adam) | comm per step (x model) | status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| zero0 | 30.76 | 5.73 | 16.88 | 7.98 | 6.45 | 0.00 | 880.0 | 2544 | 2.00 + 2.00 + 12.00 = 16.00 | all_reduce 1.00 | ok |
| zero1 | 20.34 | 5.72 | 11.67 | 2.94 | 2.96 | 0.00 | 880.0 | 1648 | 2.00 + 2.00 + 3.00 = 7.00 | reduce_scatter 1.00, all_gather 1.00 | ok |
| zero2 | 20.23 | 5.72 | 11.61 | 2.89 | 2.90 | 0.00 | 880.0 | 1504 | 2.00 + 0.50 + 3.00 = 5.50 | reduce_scatter 1.00, all_gather 1.00 | ok |
| zero3 | 24.03 | 8.57 | 14.02 | 1.38 | 6.46 | 0.00 | 880.0 | 1376 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
