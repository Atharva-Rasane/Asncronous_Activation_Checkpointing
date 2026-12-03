# Delta Checkmate and ZeRO results

This archive records Experiment 4 from Delta allocation `24806277`. The production workload was Qwen3-4B-Base on 16 A40 GPUs, with BF16, 4,096 tokens per sequence, and gradient accumulation 1.

- `delta/results/` contains training, profiling, memory trials, network snapshots, logs, and failed or incomplete attempts.
- `delta/smoke-results/` contains the small-model pipeline checks.
- `local-checkmate/` contains workstation copies of measured profiles, memory-budget inputs, plans, and solver logs. The Checkmate revision is `6041c777422328bb8ceaf04b34e3f68575b76ea2`.

| Run | Microbatch per GPU | Measured steps | Aggregate tokens/s | Peak allocated per GPU | Peak reserved per GPU |
| --- | ---: | ---: | ---: | ---: | ---: |
| ZeRO-3, no activation checkpointing | 1 | 30 | 19,493 | 36.53 GiB | 43.31 GiB |
| ZeRO-2, Checkmate 50% | 1 | 30 | 14,036 | 26.95 GiB | 32.99 GiB |
| ZeRO-2, no activation checkpointing | 1 | 2 | 14,711 | 35.60 GiB | 41.67 GiB |
| ZeRO-2, Checkmate 50% | 2 | 3 | 20,525 | 27.78 GiB | 34.38 GiB |

Throughput excludes warmup iterations. Memory reports the maximum during measured steps across ranks. The microbatch-2 30-step run recorded only warmups. The microbatch-2 and microbatch-3 ZeRO-3 attempts ran out of memory with activation checkpointing disabled.
