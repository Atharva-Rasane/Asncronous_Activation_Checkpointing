| variant | step ms | fwd | bwd | opt | exposed comm | exposed recompute | activations MiB | peak MiB/GPU | state B/param (W+G+Adam) | comm per step (x model) | status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| zero3 | 204.67 | 67.35 | 121.17 | 16.05 | 24.45 | 0.00 | 6976.0 | 10472 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+prefetch1 | 197.01 | 64.47 | 116.42 | 16.06 | 9.07 | 0.00 | 6976.0 | 10536 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+prefetch2 | 196.94 | 64.69 | 116.21 | 16.07 | 8.81 | 0.00 | 6976.0 | 10600 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
