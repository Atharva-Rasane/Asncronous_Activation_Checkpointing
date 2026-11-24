| variant | step ms | fwd | bwd | opt | exposed comm | exposed recompute | activations MiB | peak MiB/GPU | state B/param (W+G+Adam) | comm per step (x model) | status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| zero3+prefetch1 | 202.44 | 65.64 | 120.81 | 16.02 | 9.24 | 0.00 | 6976.0 | 10536 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+prefetch2 | 202.74 | 65.75 | 121.03 | 16.02 | 9.20 | 0.00 | 6976.0 | 10600 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+prefetch1+sync | 221.54 | 65.54 | 139.69 | 16.00 | 9.21 | 19.64 | 4160.0 | 7720 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+prefetch1+async | 222.10 | 65.54 | 140.41 | 16.01 | 13.17 | 0.04 | 4416.0 | 8184 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+prefetch2+sync | 221.03 | 65.78 | 139.21 | 16.00 | 8.91 | 19.60 | 4160.0 | 7800 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+async | 223.89 | 68.78 | 139.13 | 16.02 | 20.79 | 0.04 | 4416.0 | 8137 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+prefetch2+async | 226.26 | 65.78 | 144.33 | 15.99 | 26.35 | 0.04 | 4416.0 | 8281 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+sync | 228.45 | 68.49 | 143.64 | 16.01 | 25.15 | 17.61 | 4160.0 | 7705 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3 | 209.77 | 68.34 | 125.31 | 15.98 | 24.86 | 0.00 | 6976.0 | 10521 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
