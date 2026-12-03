# Memory trials at microbatch 1

Memory is the maximum across ranks during measured steps. Deltas are trial minus the short ZeRO-3 baseline.
The frontier uses lower peak allocated memory and higher aggregate throughput among completed ZeRO-2 trials.

| Run | Status | Steps | Cache cap GiB | Planned cache GiB | Peak allocated GiB | Δ allocated GiB | Peak reserved GiB | Δ reserved GiB | Tokens/s | Δ throughput | Frontier |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| ZeRO-3 baseline | ok | 2 | — | — | 1.08 | — | 1.18 | — | 17,587.81 | — | — |
| ZeRO-2 target 100% | ok | 2 | 40.87 | 0.00 | 1.07 | -0.01 | 1.09 | -0.09 | 8,214.22 | -53.30% | Yes |
