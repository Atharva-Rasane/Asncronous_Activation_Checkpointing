| variant | step ms | fwd | bwd | opt | exposed comm | exposed recompute | activations MiB | peak MiB/GPU | state B/param (W+G+Adam) | comm per step (x model) | status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| zero0 | 242.96 | 59.06 | 123.17 | 60.69 | 14.67 | 0.00 | 6976.0 | 19752 | 2.00 + 2.00 + 12.00 = 16.00 | all_reduce 1.00 | ok |
| zero1 | 200.35 | 59.40 | 116.06 | 24.87 | 17.77 | 0.00 | 6976.0 | 12712 | 2.00 + 2.00 + 3.00 = 7.00 | reduce_scatter 1.00, all_gather 1.00 | ok |
| zero2 | 200.41 | 59.53 | 115.96 | 24.86 | 17.61 | 0.00 | 6976.0 | 11560 | 2.00 + 0.50 + 3.00 = 5.50 | reduce_scatter 1.00, all_gather 1.00 | ok |
| zero3 | 206.82 | 67.86 | 122.75 | 16.05 | 24.98 | 0.00 | 6976.0 | 10472 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
