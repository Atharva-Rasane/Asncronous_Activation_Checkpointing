| variant | step ms | fwd | bwd | opt | exposed comm | exposed recompute | activations MiB | peak MiB/GPU | state B/param (W+G+Adam) | comm per step (x model) | status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| zero3+sync | 229.88 | 68.74 | 144.83 | 16.00 | 26.67 | 17.67 | 4160.0 | 7656 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+prefetch1+async | 224.17 | 66.11 | 141.92 | 16.01 | 14.48 | 0.04 | 4416.0 | 8184 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+prefetch2 | 203.71 | 66.14 | 121.72 | 16.03 | 10.04 | 0.00 | 6976.0 | 10616 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3 | 211.43 | 68.74 | 126.54 | 16.00 | 25.85 | 0.00 | 6976.0 | 10488 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+prefetch2+async | 227.74 | 66.18 | 145.30 | 16.01 | 27.26 | 0.04 | 4416.0 | 8265 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+prefetch1+sync | 222.74 | 65.83 | 140.91 | 16.01 | 10.25 | 19.67 | 4160.0 | 7753 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+prefetch2+sync | 223.11 | 66.22 | 140.86 | 16.01 | 10.28 | 19.68 | 4160.0 | 7817 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+async | 225.81 | 69.14 | 140.69 | 16.00 | 22.09 | 0.04 | 4416.0 | 8153 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+prefetch1 | 203.59 | 65.62 | 121.89 | 16.02 | 10.44 | 0.00 | 6976.0 | 10585 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
