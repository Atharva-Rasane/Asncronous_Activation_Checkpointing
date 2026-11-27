| variant | step ms | fwd | bwd | opt | exposed comm | exposed recompute | activations MiB | peak MiB/GPU | state B/param (W+G+Adam) | comm per step (x model) | status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| zero3+prefetch1 | 334.51 | 96.19 | 192.16 | 46.25 | 25.16 | 0.00 | 6960.0 | 16832 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+prefetch2 | 334.87 | 96.47 | 192.05 | 46.24 | 24.85 | 0.00 | 6960.0 | 16976 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+prefetch1+sync | 360.93 | 95.98 | 218.39 | 46.24 | 24.08 | 27.13 | 4080.0 | 13952 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+prefetch1+async | 364.20 | 96.28 | 221.93 | 46.24 | 36.33 | 0.05 | 4272.0 | 14592 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+prefetch2+sync | 360.10 | 96.42 | 217.53 | 46.23 | 23.79 | 27.12 | 4080.0 | 14112 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+async | 375.65 | 108.78 | 220.44 | 46.24 | 57.08 | 0.05 | 4272.0 | 14465 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+prefetch2+async | 367.66 | 96.68 | 225.19 | 46.24 | 51.65 | 0.05 | 4272.0 | 14769 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3+sync | 383.98 | 108.66 | 228.94 | 46.23 | 65.31 | 24.21 | 4080.0 | 13857 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
| zero3 | 358.09 | 108.34 | 203.47 | 46.23 | 64.40 | 0.00 | 6960.0 | 16737 | 0.50 + 0.50 + 3.00 = 4.00 | all_gather 2.00, reduce_scatter 1.00 | ok |
