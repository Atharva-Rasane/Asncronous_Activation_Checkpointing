| variant | step ms | fwd | bwd | opt | exposed comm | exposed recompute | activations MiB | peak MiB/GPU | state B/param (W+G+Adam) | comm per step (x model) | status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| zero3+sync | 231.81 | 69.67 | 145.60 | 16.16 | 26.55 | 17.79 | 4160.0 | 7656 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+async | 227.59 | 70.20 | 141.19 | 16.18 | 22.03 | 0.04 | 4416.0 | 8112 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+prefetch2+sync | 224.85 | 66.64 | 141.89 | 16.19 | 9.62 | 19.83 | 4160.0 | 7792 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+prefetch2+async | 229.95 | 66.46 | 147.38 | 16.17 | 27.60 | 0.04 | 4416.0 | 8248 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
