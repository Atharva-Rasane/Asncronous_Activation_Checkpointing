| variant | step ms | fwd | bwd | opt | exposed comm | exposed recompute | activations MiB | peak MiB/GPU | state B/param (W+G+Adam) | comm per step (x model) | status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| zero3+sync | 384.04 | 108.59 | 229.20 | 46.25 | 64.98 | 24.26 | 4080.0 | 13808 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+prefetch1+async | 364.69 | 96.25 | 222.02 | 46.28 | 36.28 | 0.05 | 4272.0 | 14592 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+prefetch2 | 333.46 | 96.38 | 190.78 | 46.26 | 22.28 | 0.00 | 6960.0 | 16992 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3 | 358.92 | 108.68 | 203.82 | 46.25 | 64.25 | 0.00 | 6960.0 | 16704 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+prefetch2+async | 368.40 | 96.71 | 225.28 | 46.25 | 50.27 | 0.05 | 4272.0 | 14753 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+prefetch1+sync | 360.21 | 96.02 | 217.92 | 46.26 | 22.56 | 27.18 | 4080.0 | 13985 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+prefetch2+sync | 360.93 | 96.34 | 218.41 | 46.25 | 23.02 | 27.19 | 4080.0 | 14129 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+async | 375.52 | 108.79 | 220.40 | 46.24 | 57.32 | 0.05 | 4272.0 | 14481 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+prefetch1 | 333.20 | 95.94 | 190.83 | 46.25 | 22.49 | 0.00 | 6960.0 | 16881 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
