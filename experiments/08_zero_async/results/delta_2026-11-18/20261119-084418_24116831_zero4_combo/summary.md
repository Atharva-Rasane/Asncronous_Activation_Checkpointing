| variant | step ms | fwd | bwd | opt | exposed comm | exposed recompute | activations MiB | peak MiB/GPU | state B/param (W+G+Adam) | comm per step (x model) | status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| zero3 | 207.61 | 68.13 | 123.35 | 16.06 | 26.03 | 0.00 | 6976.0 | 10472 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+sync | 225.36 | 67.99 | 140.94 | 16.07 | 26.52 | 17.24 | 4160.0 | 7656 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+async | 221.53 | 68.23 | 137.08 | 16.07 | 21.74 | 0.04 | 4416.0 | 8120 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+prefetch1 | 200.35 | 65.22 | 119.04 | 16.07 | 10.29 | 0.00 | 6976.0 | 10552 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+prefetch1+sync | 218.97 | 65.22 | 137.47 | 16.06 | 10.17 | 19.34 | 4160.0 | 7736 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+prefetch1+async | 219.52 | 65.29 | 138.09 | 16.08 | 13.89 | 0.04 | 4416.0 | 8201 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+prefetch2 | 200.49 | 65.45 | 118.91 | 16.07 | 10.28 | 0.00 | 6976.0 | 10633 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+prefetch2+sync | 219.01 | 65.45 | 137.34 | 16.06 | 10.36 | 19.30 | 4160.0 | 7817 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+prefetch2+async | 224.36 | 65.45 | 142.84 | 16.07 | 27.61 | 0.04 | 4416.0 | 8281 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
