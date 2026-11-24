| variant | step ms | fwd | bwd | opt | exposed comm | exposed recompute | activations MiB | peak MiB/GPU | state B/param (W+G+Adam) | comm per step (x model) | status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| zero3+sync | 227.87 | 68.44 | 143.51 | 16.00 | 25.48 | 17.59 | 4160.0 | 7656 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+async | 224.24 | 68.80 | 139.39 | 16.02 | 20.70 | 0.04 | 4416.0 | 8120 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+prefetch2 | 202.10 | 65.51 | 120.52 | 16.02 | 9.14 | 0.00 | 6976.0 | 10616 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+prefetch2+sync | 221.26 | 65.72 | 139.29 | 16.00 | 9.16 | 19.62 | 4160.0 | 7800 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+prefetch2+async | 226.05 | 65.72 | 144.03 | 16.00 | 25.27 | 0.04 | 4416.0 | 8265 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+prefetch1+async | 222.10 | 65.51 | 140.36 | 16.01 | 13.25 | 0.04 | 4416.0 | 8217 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3 | 209.62 | 68.34 | 125.15 | 16.00 | 24.74 | 0.00 | 6976.0 | 10521 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+prefetch1+sync | 220.92 | 65.38 | 139.43 | 16.00 | 9.00 | 19.59 | 4160.0 | 7769 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+prefetch1 | 201.89 | 65.50 | 120.41 | 16.01 | 9.15 | 0.00 | 6976.0 | 10585 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
