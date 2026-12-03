# 08: ZeRO stages 0–3 on real GPUs (toward ZeRO-3 + async recompute)

The end goal is to measure what happens when **ZeRO-3 weight prefetching and async activation recompute
both try to hide behind the backward pass**, on a node with 4 GPUs. This folder builds that in steps:

| Step | What | Status |
| --- | --- | --- |
| **8a** | ZeRO stages 0–3 on GPUs (NCCL) or CPU processes (gloo); correctness check, timing, memory, logs, Delta script | **done** |
| **8b** | ZeRO-3 weight prefetch: `--prefetch k` keeps the next k blocks' all-gathers in flight (`async_op=True`) | **done** |
| **8c** | Combined with activation checkpointing: `--recompute base,sync,async` × `--prefetch 0,1,2` × stages | **done** |
| 8d | Delta sweeps and analysis | needs GPU hours |

The math is the same as [`06_zero_cpu`](../06_zero_cpu/README.md), which is the small, readable version
tested to 1e-14. This version is built for measurement on GPUs: bf16 compute with fp32 master weights and
fp32 Adam (like real mixed-precision training), buffers allocated up front, every phase and every collective timed.

## Run it

```bash
# laptop: 4 CPU processes play 4 GPUs (~2 s)
uv run python experiments/nirajan_experiments/08_zero_async/bench_zero.py --nproc 4 --preset smoke
uv run python experiments/nirajan_experiments/08_zero_async/bench_zero.py --nproc 4 --stages 3 --prefetch 0,1,2 --layers 8 --width 256 --tokens 256
uv run python experiments/nirajan_experiments/08_zero_async/bench_zero.py --nproc 4 --stages 3 --prefetch 0,1 --recompute base,sync,async --layers 8 --width 256 --tokens 256
uv run pytest experiments/nirajan_experiments/08_zero_async                   # 12 tests, incl. world size 3 (padded shards)

# NCSA Delta: one node, 4 x A100 (setup once with experiments/nirajan_experiments/07_checkpoint_bench/slurm/setup_delta.sh)
sbatch --account=bidb-delta-gpu experiments/nirajan_experiments/08_zero_async/slurm/delta_zero.sbatch --preset medium
sbatch --account=bidb-delta-gpu experiments/nirajan_experiments/08_zero_async/slurm/delta_zero.sbatch --preset large --tag large
sbatch --account=bidb-delta-gpu experiments/nirajan_experiments/08_zero_async/slurm/delta_zero.sbatch --preset medium --stages 3 --prefetch 0,1,2 --tag prefetch
# the main experiment: ZeRO-3 x prefetch x recompute, 9 variants in one job
sbatch --account=bidb-delta-gpu experiments/nirajan_experiments/08_zero_async/slurm/delta_zero.sbatch --preset medium --stages 3 \
       --prefetch 0,1,2 --recompute base,sync,async --tag combo
```

| Preset | Model | Parameters | Tokens per GPU | What to expect on 4 × A100-40GB |
| --- | --- | ---: | ---: | --- |
| smoke | L4 C64 | 131K | 32 | laptop test only |
| small | L12 C1024 | 101M | 4,096 | communication is small next to compute |
| medium | L24 C2048 | 805M | 8,192 | all stages fit; compare speed |
| large | L32 C3072 | 2.4B | 4,096 | **stage 0 runs out of memory** (16 B/param = 39 GB); stages 1–3 fit |

Flags: `--stages 0,3`, `--prefetch 0,1,2` (stage 3 only), `--recompute base,sync,async`, `--checkpoint even|all`,
`--slots N` (async buffers), `--recovery-priority equal|high`. Every combination of the comma lists is a
separate, separately checked variant, named like `zero3+prefetch1+async`. Also: `--layers/--width/--tokens`, `--dtype fp32|bf16`, `--tf32`, `--warmup`, `--rounds`,
`--tag`, `-v` (log every step). `--help` lists everything.

## Repeats and results

- `--shuffle SEED` runs the variants in a random order (identical on all ranks). Give each repeat job its own
  seed so order and drift effects average out.
- `aggregate.py <run dirs> --baseline zero3+sync` combines repeat jobs: mean of each job's median ± 95% CI
  over jobs, and paired per-job differences against the baseline.
- The default learning rate is `0.25 / width`: `1e-3` diverged to inf at width 2048 in the first Delta batch.
  A variant whose loss becomes non-finite is reported as `diverged`, not timed.
- Delta results and what they mean: [`results/FINDINGS.md`](results/FINDINGS.md).

## What one run reports, per stage

1. **Correctness.** On a small fp32 copy of the model, 2 Adam steps on N ranks must give the same weights
   as 1 process training on the whole global batch (relative error < 1e-5, every block, every rank).
   A planted bug (skipping the all-gather after the update in stages 1–2) fails this check with error 1e-2.
2. **Time per step**, split into forward / backward / optimizer, plus **exposed communication**: how long
   compute sat waiting for a collective. Communication hidden behind compute does not count, so this is
   the number prefetch should shrink. A step counts as long as its slowest rank.
3. **Exposed recompute**: in sync mode the recompute time; in async mode how long compute waited for a
   recompute to be `ready`. (GPU-only meaning: on CPU, async recompute runs inline and lands in "bwd".)
4. **Memory**: peak per GPU (measured), activation buffers, persistent state in bytes/param (exact), and
   the most gathered stage-3 blocks alive at once.
5. **Communication** per step, in multiples of the model size.

On the laptop with 4 processes and fp32 (`--preset smoke`):

| Stage | State bytes/param (W + G + Adam) | Communicated per step (× model) |
| --- | --- | --- |
| 0 | 4 + 4 + 8 = **16** | all-reduce 1 |
| 1 | 4 + 4 + 2 = **10** | reduce-scatter 1, all-gather 1 |
| 2 | 4 + 1 + 2 = **7** | reduce-scatter 1, all-gather 1 |
| 3 | 1 + 1 + 2 = **4** (= 16 / 4) | all-gather 2, reduce-scatter 1 |

With bf16 on GPU, W and G are 2 bytes and Adam is 12 (fp32 m, v and master copy): 16 B/param in stage 0
again, 4 B/param in stage 3. CPU timings are meaningless (processes share cores); GPU timings are the point.

## Output and debugging

Same layout as experiment 07, plus one log per rank:
`runs/<time>_<job>_zero<N>_<tag>/` holds `bench.log` (rank 0), `rank<r>.log`, `env.json` (every rank's host
and GPU, NCCL version, `nvidia-smi topo -m` = which GPUs talk over NVLink vs PCIe), `samples.jsonl`
(every step of every rank), and `summary.json/.md`.

| Symptom | Meaning |
| --- | --- |
| `check stage N ... -> FAIL` | ZeRO bug: weights differ from single-process training. Timing skipped |
| `stage N oom` | Did not fit. Expected for stage 0 with `--preset large`; other stages still run |
| `stage N failed on another rank` | Look in that rank's `rank<r>.log` for the real error |
| Job hangs, then a NCCL timeout error after 10 min | One rank died or ranks called different collectives. The watchdog (30 min per stage) also dumps stacks |
| Want NCCL's own view (rings, NVLink) | Uncomment `NCCL_DEBUG=INFO` in the sbatch script |

## How the stages work (short version)

- **all-reduce** = everyone ends with the sum. **reduce-scatter** = everyone ends with *their slice*
  of the sum. **all-gather** = everyone ends with everyone's slices concatenated. All-reduce costs the
  same as reduce-scatter + all-gather, which is why stages 1–2 save memory for no extra traffic.
- Gradients are reduced **block by block during backward**, as soon as each block's gradient exists,
  then the full-size gradient buffer is freed. That is what lets stage 2 keep only 1/N of the gradients.
- Stage 3 gathers each block's weights right before it is needed, **twice** per step (forward and
  backward), and frees them right after.

## Prefetch (8b)

Without prefetch, stage 3 does: *gather block l → wait → compute block l → gather block l+1 → wait → ...*,
so the GPU idles during every gather. With `--prefetch k`:

```
visit order:  F0 F1 ... F(L-1) B(L-1) ... B1 B0        (forward blocks, then backward blocks)
before visit i:  issue all_gather(async_op=True) for visits i .. i+k   (if not already in flight)
                 wait only for visit i, then compute
```

- `async_op=True` makes the collective return a **work handle** at once. `handle.wait()` is called just
  before the weights are used. On NCCL, `wait()` only makes the compute stream wait (the host keeps
  launching work); on gloo (CPU) the host blocks. Same "start early, wait late" pattern as CUDA events
  in async recompute.
- Gathers use a **second process group**. NCCL executes the collectives of one group in order on one
  internal stream, so with one group a prefetched gather would queue behind the backward pass's
  reduce-scatters. PyTorch FSDP uses separate streams for the same reason.
- Prefetch never crosses the optimizer step (the next step's weights do not exist yet), and it does
  not change what is computed or sent: tests check identical losses and communication volume.
- Cost: up to k extra gathered blocks in memory. That is the same memory-vs-overlap trade-off as
  `--slots` in async recompute, and the two will compete for memory in 8c.

On 4 CPU processes (L8 C256, 256 tokens/rank; CPU timings only show the mechanism, GPUs are the real test):

| Variant | Step ms | Exposed comm ms | Gathered blocks alive |
| --- | ---: | ---: | ---: |
| zero3 | 56.3 | 39.3 | 1 |
| zero3 + prefetch 1 | 40.5 | 22.5 | 2 |
| zero3 + prefetch 2 | 39.0 | 21.7 | 3 |

## ZeRO-3 + async recompute (8c)

Backward of a checkpointed block c needs three things in order: **c's weights** (all-gather, stage 3),
**c's activations** (recompute, which also needs c's weights), and then **the backward kernels**. With
`--recompute async` the recovery stream runs the first two ahead of time:

```
compute stream :  ... backward(c+1) ...... wait ready[s] -> backward(c) -> record consumed[s]
recovery stream:  wait consumed[s] -> wait all-gather(c) -> recompute(c) -> record ready[s]
gather group   :  all-gather(c) issued in visit order (by a prefetch or by the recompute, whichever asks first)
```

- The recovery stream **waits for c's gather itself**, then hands the gathered buffer to the compute
  stream through `ready[s]`; backward does not gather c again. So async recompute is also a weight
  prefetch for checkpointed blocks, and holds extra gathered blocks in memory.
- Cross-stream memory: the gathered buffer is allocated on the compute stream but read on the recovery
  stream, so it is marked with `tensor.record_stream(recovery)`. Without that, PyTorch's caching
  allocator could hand the memory to a new tensor while recompute is still reading it.
- All gathers are issued in visit order regardless of who asks, so every rank issues the same
  collectives in the same order (a mismatch would hang NCCL).

| `--recompute` | Activation memory | Where the recompute time goes |
| --- | --- | --- |
| base | every block keeps (u, h) | none |
| sync | non-checkpointed blocks + 1 slot | on the compute stream, right before each checkpointed backward |
| async | non-checkpointed blocks + `--slots` slots | on the recovery stream, overlapping earlier backward |

On 4 CPU processes (L8 C256, 256 tokens/rank) all variants match single-process training; activations are
18.5 / 12.5 / 14.5 MiB for base / sync / async. A planted bug (recomputing into the wrong slot) fails the
check with error 2e-2.

**What the CPU cannot test.** CPU has one thread, so "async" runs in host order and a *missing event
wait* would not show up there (experiment 04 tests that protocol with real threads). On GPU, the
correctness check runs with real streams, so a race shows up there as a FAIL.

**What to look for on Delta** (`--tag combo` job): does `zero3+prefetch1+async` approach `zero3+prefetch1`
(no checkpointing) in step time while using the memory of `+sync`? Do exposed comm and exposed recompute
both shrink, or does one grow when the other is hidden (they compete for the GPU and for memory bandwidth)?

