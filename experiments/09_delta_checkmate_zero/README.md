# Qwen3-4B-Base · Checkmate ZeRO-2 versus ZeRO-3

## Research question and success criteria

Can tensor-level activation replay let ZeRO-2 train Qwen3-4B-Base with
lower peak GPU memory than ZeRO-3 while delivering comparable or higher
throughput? ZeRO-2 keeps a full weight replica on each GPU and shards
gradients and optimizer state. ZeRO-3 also shards weights and gathers them
for computation. The hypothesis is that selective replay can offset the
extra persistent weight memory and that avoiding ZeRO-3's weight gathers
can offset replay time. Either advantage can fail independently.

The trial eligibility criterion is strictly lower **peak CUDA allocated
memory** than the matched ZeRO-3 trial. Strong experimental evidence is a
full-length matched run that preserves that memory advantage and matches
or exceeds ZeRO-3 throughput. No minimum memory improvement or throughput
tolerance is hard-coded. The user chooses which measured trade-off merits
the full comparison. Report both measured deltas, even if the full runs
reverse the short-trial result.

## Controlled workload

| Setting | Both configurations |
|---|---|
| Model and objective | Pretrained Qwen3-4B-Base, all parameters trainable, next-token causal language modeling |
| Hardware and parallelism | 16 NVIDIA A40s on four Delta nodes, DP16 / TP1 / PP1 |
| Precision and attention | BF16, FlashAttention-2 |
| Optimizer | AdamW, learning rate 1e-5, no CPU offload |
| Loss | Liger fused linear cross-entropy, with the final token position ignored |
| Data | Ordered, pretokenized FineWeb-Edu sample, 56 million IDs staged on Delta |
| Sequence and accumulation | 4,096 tokens per sequence, one microbatch per optimizer update |
| Candidate microbatches per GPU | 3, 2, 1, in that order |
| Global tokens processed per step | 196,608 at microbatch 3, 131,072 at 2, 65,536 at 1 |
| ZeRO-3 baseline | Activation checkpointing disabled |
| ZeRO-2 treatment | Synchronous selective operator replay within transformer blocks |

Each attempt loads the original pretrained weights. For a fixed microbatch,
rank and step number identify the same contiguous token slice in both
configurations. Throughput counts input tokens, including the final position
whose loss is masked. The [shared config](config.sh) records the defaults.
Review the run's resolved configuration and data provenance for actual settings.

## Experimental procedure

1. **Run the smoke test.** A tiny Qwen model on all 16 ranks exercises
   ZeRO-3, ZeRO-2 profiling, the local solver handoff, and scheduled replay.
   Smoke defaults are sequence length 128, microbatch 1, one warmup,
   and two measured trial steps, using one cache target. The default
   production launch requires a passing smoke.
2. **Measure short ZeRO-3 baseline.** Start at microbatch 3. Run two
   warmup steps and three measured steps by default. A recorded OOM moves
   the pipeline to a smaller microbatch.
3. **Profile fully checkpointed ZeRO-2.** Run ten warmup iterations and
   one uninstrumented measured iteration for the memory reference. Then
   collect three instrumented diagnostic iterations on every rank.
4. **Solve the memory targets on the workstation.** Use the same profile
   for all targets, with one concurrent CPU solve per target. The solver
   uses no Delta GPUs.
5. **Measure the ZeRO-2 policies.** Run the same short trial for each
   available plan on the 16 GPUs, sequentially. Record OOMs and missing
   results. If no policy beats the short ZeRO-3 memory peak, try the next
   smaller microbatch. The trials stop at the first viable microbatch.
6. **Wait for the user's choice.** Publish the trial report and expose
   only measured policies below the ZeRO-3 allocated-memory peak for
   approval. Both full-length runs require explicit approval for that
   target in that run.
7. **Measure the matched pair.** Run full ZeRO-3, then the selected
   ZeRO-2 policy. Each starts from the original weights and targets five
   logged warmup iterations followed by 30 measured iterations.

## What Checkmate optimizes

The profiler observes tensor-producing PyTorch operator calls inside
decoder blocks. It records dependencies between eligible calls,
output storage bytes, and CUDA elapsed time for the original forward
operation. The aggregated profile uses the maximum observed output size
and median time across ranks and diagnostic samples. Each individual
call can have a different cache decision. Views, mutation-sensitive
outputs, and resident block boundaries constrain eligibility. Fused
kernels are opaque at their PyTorch-visible boundary.

The workstation uses the pinned [upstream Checkmate solver](https://github.com/parasj/checkmate/tree/6041c777422328bb8ceaf04b34e3f68575b76ea2).
It substitutes the values fixed by PyTorch's selective replay rules into
the upstream constraints and solves the remaining decisions jointly
under one cache budget. All eligible outputs are considered for
each budget. The policy is shared across ranks and each GPU caches or
replays its own tensors.

For one fixed budget, the objective is to minimize the **sum of estimated
replay times**. Forward timings serve as the replay cost proxy. Gradient
calculations remain part of the measured training step. The solver does
not model communication overlap, the critical path of backward, or
choices inside fused kernels. The optimum is scoped to the supported
replay rules and measured cost model.

### Cache budget

Let **B3** be the maximum allocated-memory peak across ranks in the
short ZeRO-3 trial, **B2** the equivalent peak in the uninstrumented,
fully checkpointed ZeRO-2 profile step, **H** the minimum profiled
device headroom across ranks after the safety margin, and **M** the
configured margin, 2 GiB by default.

```text
reference cache cap = min(H, max(0, B3 − B2 − M))
target cache cap    = floor(reference cache cap × target / 100)
```

Default targets are **100%, 70%, 35%, and 0% of the reference cache cap**.
These percentages apply to additional eligible output storage. Total
GPU memory still includes weights, gradients, optimizer state, resident
activations, temporary replay and communication buffers, and allocator
behavior. Actual measured peaks govern eligibility. If the estimated cap
is zero, the target labels may produce equivalent policies.

The solver atomically saves feasible plans as it works and distinguishes
a proven optimum from a feasible incumbent. A restarted workstation
worker can recover a saved plan for the matching run, microbatch,
graph, and budget. These files contain cache decisions. Training retries
start from the original model and do not write model recovery checkpoints.

## Measurements and interpretation

| Metric | How to read it |
|---|---|
| Aggregate throughput | Total input tokens across 16 ranks divided by the slowest rank's measured elapsed time, including per-step input transfer, CUDA synchronization, and logging |
| Peak allocated memory | Maximum PyTorch CUDA allocation over measured steps and ranks, per GPU |
| Peak reserved memory | Maximum CUDA memory reserved by PyTorch's allocator over measured steps and ranks, per GPU |
| Retained activation bytes | Planned cache size for eligible outputs, separate from the measured peak |
| Phase and rank timings | Per-iteration input/forward, backward, optimizer, and timing spread across ranks |
| Loss and trace | Loss by iteration and a separate diagnostic rank-zero trace for GPU idle gaps and NCCL activity |

Use the same microbatch and measurement window for comparisons. Short
trials screen memory fit and rank candidate policies. Three measured
steps offer limited evidence about steady-state throughput. The report
marks the observed Pareto frontier among completed ZeRO-2 trials. A point is dominated when another
observed point uses at most as much allocated memory and achieves at
least as much throughput, with a strict advantage in at least one.
An approved choice can prioritize absolute memory savings or throughput.

Report both the absolute peaks and the peak-memory delta
`ZeRO-2 − ZeRO-3`, plus `ZeRO-2 tokens/s ÷ ZeRO-3 tokens/s`.
A negative memory delta and a throughput ratio above 1 indicate an
improvement on both metrics in that sample. Reserved memory helps
interpret allocator pressure. PyTorch peaks do not directly measure
every device allocation outside its allocator.

The full comparison evaluates the two training configurations together.
A causal estimate of Checkmate's contribution would require a full
ZeRO-2 control with a fixed checkpoint policy at the same memory target.
One selected run per configuration also leaves job-order effects and
run-to-run variance unmeasured. If the allocation expires, label any
comparison as partial and use only completed iterations from all ranks.

## Operation

The workstation starts the experiment against an existing four-node
Slurm allocation. It copies the trainer and common config separately
from the runtime and runs Checkmate locally. The initial 16-rank smoke
uses a tiny Qwen model and checks profiling, baseline training, schedule
delivery, and scheduled training. The short production trials start after the smoke passes.
The full production runs wait for explicit user approval.

The reusable Apptainer image, `qwen-runtime-v1.sif`, contains PyTorch,
Transformers, DeepSpeed, Liger, and the offline FlashAttention-2 build.
The [image recipe](container/runtime.def) and [build script](container/build-runtime.sh)
are only needed when the runtime changes. Code, configuration, Qwen
weights, and the 56 million FineWeb-Edu token IDs are on the shared
filesystem. If the bundled image has yet to publish, the launcher uses
the preceding base SIF with the already staged offline dependencies.
On Delta the launcher copies the model checkpoint once per node into
`/tmp/checkmate-model-$SLURM_JOB_ID`. Transformers reads the local
safetensors into host memory before DeepSpeed transfers the weights to
CUDA. Set `CHECKMATE_STAGE_MODEL_LOCAL=0` or
`CHECKMATE_DISABLE_MODEL_MMAP=0` on the Delta launcher to override
either setting.

```bash
bash experiments/09_delta_checkmate_zero/start-study.sh delta 24806277 \
  /scratch/bidb/arasane/checkmate-zero-24806277
```

Once the pipeline writes `memory-trials.md` and `ready-for-choice`,
present the measured options to the user. After they explicitly choose
a target, run `approve-memory-trial.sh DELTA_RUN_DIRECTORY TARGET_LABEL`
on Delta to select that policy. The approval is specific to the run.
Without a choice, the launcher waits and the allocation stays in place.

The coordinator prints the Delta results directory. To stop the current
experiment from a Delta login shell, run the following command using
that directory. The Slurm allocation remains in place.

```bash
bash /scratch/bidb/arasane/checkmate-zero-24806277/qwen-study/stop-run.sh \
  "$DELTA_RUN_DIRECTORY"
```

Each attempt has per-rank JSONL with UTC start and end times, loss,
throughput inputs, forward/backward/optimizer timings, and peak CUDA
allocated and reserved memory. Summary comparisons use the slowest rank
for aggregate timing. The selected main runs attempt a separate
rank-zero trace with GPU idle gaps and NCCL activity; the trace step is
outside the iteration summary.

To analyze one attempt, pass its directory to
`summarize_iterations.py`. Use `--first-iteration` and
`--last-iteration` for inclusive one-based bounds, or `--since` and
`--until` for ISO 8601 timestamps with a UTC offset. Add
`--include-warmup` or `--include-diagnostics` to include those records in a timestamp window. Only
iterations completed on all ranks contribute to the summary.

## Workstation checks

```bash
~/.cache/delta-checkmate-solver/bin/python -m unittest discover \
  -s experiments/09_delta_checkmate_zero/tests -v
```

## Run artifacts

| Artifact | Contents |
|---|---|
| `config.txt`, `slurm-job.txt`, `data-provenance.json` | Resolved settings, allocation metadata, and token provenance when available |
| `zero2-profile-mb*/profile.json` | Operator graph, measured costs, and headroom |
| `solver-cases.tsv`, `checkmate-mb*-*/plan.json` | Requested budgets and solver policies |
| `memory-trials.md`, `memory-trials.tsv` | Latest candidate microbatch report. Regenerate earlier reports with `summarize_memory_trials.py RUN --microbatch N`. |
| `ready-for-choice`, `choice`, `selected-target` | Approval gate, explicit choice, and selected policy |
| `summary.tsv`, `comparison.tsv` | Case statuses and full-run comparison when available |
| `attempt-*/iterations-rank*.jsonl`, `attempt-*/node-*.{log,err}` | Raw timestamps, diagnostics, and failures |
| `rank0-trace-summary.tsv` | Diagnostic idle and NCCL timing if trace events are available |

At documentation time, the workstation tests and mocked approval gate
had passed. The full distributed GPU benchmark was still unmeasured.

## Network measurements

For the two full runs, local rank 0 on each node reads Linux network
interface byte counters and Slingshot CXI NIC octet counters when
available. It takes one snapshot before the measurement barrier and one
after the last timed step, before metric reductions and the trace.
There is no polling inside the timed loop. The network interval includes
the startup barrier for the measured window. GPU/NIC topology is
captured before warmup when `nvidia-smi topo -m` is available.

`network-summary.tsv` reports transmit and receive bytes, bytes per
measured step, and decimal GB/s by node, interface, and attempt. Prefer
the `cxi:*` rows for physical fabric traffic. The counter scopes can
overlap and can include unrelated node traffic. Read Linux interface
and CXI rows separately. `rank0-nccl-collectives.tsv` splits visible
NCCL kernel events by collective on the separate diagnostic step.
Kernel event counts can differ from API call counts. Time without
other GPU activity is an overlap indicator.

## Optional high-activation preset

After the primary study exits, use `high-activation` on the same
allocation if time remains. It uses Qwen3-1.7B-Base at 4,096 tokens
and starts each stage at microbatch 8 per GPU. Each stage searches
independently, increasing by one after a pass or decreasing by one
after an initial OOM. Microbatch 8 processes
524,288 tokens across 16 ranks per step. Results go to
`qwen-study/high-activation-results`. After the primary study and its 4B capacity phase, the launcher starts
this preset automatically when at least five minutes can be verified.
Short probes run first. Full runs still require approval and enough time.

```bash
DELTA_SMOKE=0 bash experiments/09_delta_checkmate_zero/start-study.sh delta 24806277 \
  /scratch/bidb/arasane/checkmate-zero-24806277 high-activation
```

Use the command above after the primary smoke has passed. The staged
[model revision](https://huggingface.co/Qwen/Qwen3-1.7B-Base/tree/ea980cb0a6c2ae4b936e82123acc929f1cec04c1)
reuses the FineWeb-Edu token stream after checking tokenizer identity.

## Post-comparison capacity sweep

After both approved 30-step runs complete, short probes raise the
microbatch by one while at least five minutes remain at the start of
each pair. ZeRO-3 tests directly. ZeRO-2 profiles the new tensor sizes
and solves against measured device headroom before its fit check.
Each stage stops at its first unsuccessful probe. Read `capacity.tsv`
for outcomes and `capacity-summary.txt` for the largest verified sizes.
A time limit or missing plan leaves the maximum unverified beyond the
last passing size.

If a stage verifies a larger batch, the coordinator offers a separate
30-measured-iteration follow-up at that size, with the same five warmup
steps. Use `approve-capacity.sh RUN_DIRECTORY ZERO3_MICROBATCH ZERO2_MICROBATCH`
only after user approval. A zero in the reported pair means that stage
has no larger verified size. The launcher checks remaining wall time
against the observed short-trial step time before each follow-up.
The follow-up may use different microbatches and is a capacity result.
The primary comparison remains the matched-microbatch result.

The capacity report includes measured tokens/sec and peak allocated bytes.
The staged token stream supports a maximum microbatch of 24 for 35 steps
at 4,096 tokens. The largest verified size measures memory capacity. GPU
utilization and maximum throughput are separate measurements.
