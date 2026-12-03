| variant | step ms | fwd | bwd | opt | exposed comm | exposed recompute | activations MiB | peak MiB/GPU | state B/param (W+G+Adam) | comm per step (x model) | status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| zero0 | - | - | - | - | - | - | - | - | - | - | oom |
| zero1 | 328.32 | 84.65 | 173.79 | 69.71 | 43.98 | 0.00 | 6960.0 | 23480 | 2.00 + 2.00 + 3.00 = 7.00 | reduce_scatter 1.00, all_gather 1.00 | ok |
| zero2 | 328.25 | 84.64 | 173.82 | 69.68 | 43.93 | 0.00 | 6960.0 | 20024 | 2.00 + 0.50 + 3.00 = 5.50 | reduce_scatter 1.00, all_gather 1.00 | ok |
| zero3 | 347.50 | 106.35 | 194.80 | 46.33 | 63.03 | 0.00 | 6960.0 | 16688 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
