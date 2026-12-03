# Memory trials at microbatch 1

Memory is the maximum across ranks during measured steps. Deltas are trial minus the short ZeRO-3 baseline.
The frontier uses lower peak allocated memory and higher aggregate throughput among completed ZeRO-2 trials.

| Run | Status | Steps | Cache cap GiB | Planned cache GiB | Peak allocated GiB | Δ allocated GiB | Peak reserved GiB | Δ reserved GiB | Tokens/s | Δ throughput | Frontier |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| ZeRO-3 baseline | ok | 3 | — | — | 36.53 | — | 43.31 | — | 19,712.63 | — | — |
| ZeRO-2 target 0% | ok | 3 | 0.00 | 0.00 | 14.24 | -22.29 | 19.25 | -24.07 | 13,285.78 | -32.60% | Yes |
| ZeRO-2 target 15% | ok | 3 | 4.15 | 4.15 | 17.54 | -19.00 | 23.51 | -19.81 | 13,765.06 | -30.17% | Yes |
| ZeRO-2 target 35% | ok | 3 | 9.69 | 9.69 | 22.93 | -13.61 | 28.87 | -14.44 | 14,151.54 | -28.21% | Yes |
| ZeRO-2 target 50% | ok | 3 | 13.85 | 13.85 | 26.95 | -9.59 | 32.99 | -10.32 | 14,215.57 | -27.89% | Yes |
| ZeRO-2 target 60% | ok | 3 | 16.62 | 16.62 | 29.65 | -6.88 | 35.71 | -7.61 | 14,249.48 | -27.71% | Yes |
