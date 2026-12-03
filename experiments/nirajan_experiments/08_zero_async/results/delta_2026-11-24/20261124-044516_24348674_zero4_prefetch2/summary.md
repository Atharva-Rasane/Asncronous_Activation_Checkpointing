| variant | step ms | fwd | bwd | opt | exposed comm | exposed recompute | activations MiB | peak MiB/GPU | state B/param (W+G+Adam) | comm per step (x model) | status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| zero3 | 210.21 | 68.59 | 125.59 | 16.00 | 25.06 | 0.00 | 6976.0 | 10472 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+prefetch1 | 202.28 | 65.88 | 120.53 | 16.03 | 9.31 | 0.00 | 6976.0 | 10536 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+prefetch2 | 202.88 | 66.05 | 120.66 | 16.03 | 9.09 | 0.00 | 6976.0 | 10600 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
