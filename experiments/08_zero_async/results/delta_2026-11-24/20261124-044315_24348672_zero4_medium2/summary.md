| variant | step ms | fwd | bwd | opt | exposed comm | exposed recompute | activations MiB | peak MiB/GPU | state B/param (W+G+Adam) | comm per step (x model) | status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| zero0 | 247.23 | 59.51 | 127.02 | 60.58 | 15.96 | 0.00 | 6976.0 | 19752 | 2.00 + 2.00 + 12.00 = 16.00 | all_reduce 1.00 | ok |
| zero1 | 205.28 | 60.09 | 120.03 | 24.82 | 18.98 | 0.00 | 6976.0 | 12712 | 2.00 + 2.00 + 3.00 = 7.00 | reduce_scatter 1.00, all_gather 1.00 | ok |
| zero2 | 205.36 | 60.07 | 119.99 | 24.83 | 18.86 | 0.00 | 6976.0 | 11560 | 2.00 + 0.50 + 3.00 = 5.50 | reduce_scatter 1.00, all_gather 1.00 | ok |
| zero3 | 211.26 | 68.88 | 126.26 | 15.99 | 26.21 | 0.00 | 6976.0 | 10472 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
