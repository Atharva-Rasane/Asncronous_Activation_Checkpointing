| variant | step ms | fwd | bwd | opt | exposed comm | exposed recompute | activations MiB | peak MiB/GPU | state B/param (W+G+Adam) | comm per step (x model) | status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| zero3+prefetch2+sync | 224.72 | 67.13 | 141.53 | 16.19 | 9.15 | 19.85 | 4160.0 | 7784 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+prefetch2+async | 229.98 | 67.15 | 147.00 | 16.17 | 27.22 | 0.04 | 4416.0 | 8240 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
