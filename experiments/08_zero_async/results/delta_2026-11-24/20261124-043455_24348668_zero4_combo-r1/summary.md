| variant | step ms | fwd | bwd | opt | exposed comm | exposed recompute | activations MiB | peak MiB/GPU | state B/param (W+G+Adam) | comm per step (x model) | status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| zero3+prefetch1+async | 224.18 | 66.26 | 141.30 | 16.03 | 13.52 | 0.04 | 4416.0 | 8184 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+prefetch2 | 204.94 | 66.39 | 122.06 | 16.04 | 9.01 | 0.00 | 6976.0 | 10616 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+prefetch2+sync | 223.32 | 66.18 | 140.98 | 16.03 | 9.14 | 19.76 | 4160.0 | 7800 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+prefetch1+sync | 223.30 | 66.10 | 141.19 | 16.03 | 9.36 | 19.79 | 4160.0 | 7736 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+prefetch1 | 204.47 | 66.10 | 122.45 | 16.04 | 9.31 | 0.00 | 6976.0 | 10552 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3 | 211.45 | 68.67 | 126.60 | 16.01 | 24.81 | 0.00 | 6976.0 | 10488 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+prefetch2+async | 228.54 | 66.27 | 146.17 | 16.00 | 26.88 | 0.04 | 4416.0 | 8265 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+sync | 230.23 | 68.91 | 145.27 | 16.01 | 25.43 | 17.80 | 4160.0 | 7689 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+async | 226.10 | 69.28 | 140.68 | 16.04 | 20.92 | 0.04 | 4416.0 | 8153 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
