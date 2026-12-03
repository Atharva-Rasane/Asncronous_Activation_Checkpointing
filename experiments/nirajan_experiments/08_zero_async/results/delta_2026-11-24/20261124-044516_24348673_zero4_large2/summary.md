| variant | step ms | fwd | bwd | opt | exposed comm | exposed recompute | activations MiB | peak MiB/GPU | state B/param (W+G+Adam) | comm per step (x model) | status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| zero0 | - | - | - | - | - | - | - | - | - | - | oom |
| zero1 | 344.31 | 87.96 | 186.39 | 69.66 | 45.03 | 0.00 | 6960.0 | 23480 | 2.00 + 2.00 + 3.00 = 7.00 | reduce_scatter 1.00, all_gather 1.00 | ok |
| zero2 | 344.72 | 88.03 | 186.70 | 69.73 | 45.35 | 0.00 | 6960.0 | 20024 | 2.00 + 0.50 + 3.00 = 5.50 | reduce_scatter 1.00, all_gather 1.00 | ok |
| zero3 | 359.93 | 109.25 | 204.29 | 46.25 | 64.41 | 0.00 | 6960.0 | 16688 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
