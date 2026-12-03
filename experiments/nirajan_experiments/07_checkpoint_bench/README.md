# 07: Checkpointing benchmark (PyTorch, real CUDA streams, cluster-ready)

This benchmark answers one question: **how much time does async recompute save over sync recompute, and
what does it cost in memory**, on a real GPU. It runs on a laptop, on a Windows GPU box, and as a SLURM
job on NCSA Delta, and its logs are written so that a failed cluster job can be debugged afterwards.

The schedule is **the same code** as [`04_cpu_reference/runner.py`](../04_cpu_reference/runner.py), which
is already tested for bit-exact gradients and against a planted race. Only the stream backend changes:

| `--device` | streams are | used for |
| --- | --- | --- |
| `cpu` | worker threads ([`04_cpu_reference/streams.py`](../04_cpu_reference/streams.py)) | testing the whole pipeline on a Mac |
| `cuda` | real `torch.cuda.Stream`s ([`cuda_streams.py`](cuda_streams.py)) | measurements |

## Quick start

```bash
uv sync                                                         # once: .venv from uv.lock
uv run python experiments/nirajan_experiments/07_checkpoint_bench/bench.py --preset smoke     # Mac/CPU, ~1 s
uv run python experiments/nirajan_experiments/07_checkpoint_bench/bench.py --preset medium    # on a GPU
uv run pytest experiments/nirajan_experiments/07_checkpoint_bench                             # 8 tests (GPU test auto-skips)
```

On Windows (the original experiment machine), the same commands work. `uv sync` installs the CUDA 12.6
build of PyTorch there (see `[tool.uv.sources]` in `pyproject.toml`).

### Main flags

| Flag | Meaning | Default |
| --- | --- | --- |
| `--modes base,sync,async` | which schedules to run (any subset) | all three |
| `--layers / --width / --tokens` | model depth L, channels C, tokens per step T. **Comma lists sweep every combination** | preset `small` |
| `--preset smoke\|small\|medium\|large` | ready-made sizes (explicit flags override) | — |
| `--dtype auto\|fp32\|bf16\|fp16` | `auto` = bf16 on GPU, fp32 on CPU | auto |
| `--checkpoint even\|all\|0,3,5` | which blocks drop their activations | even (like exp 01) |
| `--slots N` | async recovery buffers = how far recompute runs ahead (memory vs overlap) | 2 |
| `--priority equal\|recovery-high\|compute-high` | CUDA stream priorities | equal |
| `--warmup / --rounds` | untimed / timed steps per mode | 3 / 20 |
| `--nvtx` | name every launch in Nsight Systems (`nsys profile ... bench.py --nvtx`) | off |
| `--tag text` | added to the run directory name | — |
| `-v` | print every timed step (the log file always has them) | off |

`uv run python experiments/nirajan_experiments/07_checkpoint_bench/bench.py --help` lists all flags.

## What one run does

For each config:

1. **Correctness gate.** Every gradient tensor (dW1 and dW2 of every block) is compared on its own,
   never pooled. (a) At full size, sync and async must match base: this catches stream races. On CPU fp32
   they are bitwise identical. (b) On a small copy (first 512 tokens, same weights), every mode must match
   plain fp32 PyTorch autograd: this catches math bugs. It runs small because an fp32 autograd graph of a
   big config needs more memory than the benchmark (the first Delta sweep ran out of memory there).
   If any check fails, the config is marked `failed` and **no timing is reported**.
2. **Memory.** Activation buffers per mode (exact), plus on CUDA the extra peak during a step.
3. **Timing.** Warmup, then `--rounds` rounds. Each round runs every mode once and rotates the order
   (base-sync-async, sync-async-base, ...) so clock and thermal drift affects all modes equally. Time is
   measured with CUDA events on the compute stream (forward and backward separately) and wall clock.
4. **Statistics.** Median per mode. `async saves vs sync` is the median of the **paired** per-round
   differences `(sync - async) / sync`, with a bootstrap 95% CI. `recompute hidden` = `(sync - async) / (sync - base)`:
   100% means recompute became free, 0% means async is no better than sync.

A config that fails (wrong gradients, out of memory, crash) is logged with its traceback and the sweep
**continues** with the next config. The exit code is 1 if any config failed.

## Output: one directory per run

`runs/<YYYYmmdd-HHMMSS>_<slurm job id or "local">_<tag>/` (git-ignored):

| File | Contents | Use it to |
| --- | --- | --- |
| `bench.log` | Every log line with a timestamp, including per-step timings and `nvidia-smi` at start | Debug: what happened, when |
| `env.json` | Host, GPU (name, SMs, memory), driver, torch/CUDA versions, git commit + dirty flag, SLURM variables, all arguments | Know *exactly* what produced a number |
| `samples.jsonl` | One JSON line per timed step | Re-analyse or plot distributions |
| `summary.json` / `summary.md` | Per-config statistics; `summary.json` is rewritten after every config | Results, even from a job killed halfway |

Combine many runs (e.g. A100 and A40 jobs) into one table:

```bash
uv run python experiments/nirajan_experiments/07_checkpoint_bench/summarize.py --csv all.csv
```

## Running on NCSA Delta

```bash
# once, on a login node, from your clone of the repo:
bash experiments/nirajan_experiments/07_checkpoint_bench/slurm/setup_delta.sh

# submit (from the repo root); everything after the script goes to bench.py:
sbatch --account=<acct>-delta-gpu experiments/nirajan_experiments/07_checkpoint_bench/slurm/delta.sbatch --preset medium
sbatch --account=<acct>-delta-gpu --partition=gpuA40x4 experiments/nirajan_experiments/07_checkpoint_bench/slurm/delta.sbatch \
       --layers 12,24,48 --width 1024,1600 --tokens 8192 --tag a40-sweep

squeue -u $USER                                                  # is it running?
tail -f experiments/nirajan_experiments/07_checkpoint_bench/runs/slurm-<job>.out     # live log
```

Your account name is shown by the `accounts` command on Delta. Partition names, the time limit and memory
can be overridden on the `sbatch` command line.

### Debugging a job from its logs

| Symptom in `slurm-<job>.out` / `bench.log` | Meaning |
| --- | --- |
| `GPU visible ... False` or `--device cuda but torch.cuda.is_available() is False` | No GPU in the job (missing `--gpus-per-node`) or a CPU-only torch; rerun `setup_delta.sh` |
| `check ... -> FAIL` | Gradients differ: a real bug (or race). Timing for that config was not taken |
| `FAILED (out of memory)` + memory summary | Config too big for this GPU; the sweep continued with the next one |
| `Timeout (0:30:00)!` + thread stacks | The watchdog fired: a config ran > `--watchdog-min` minutes (default 30). The main thread's stack shows where it waited. A hang in `synchronize` means an event that is never recorded |
| Stacks after `slurm ... CANCELLED DUE TO TIME LIMIT` | SLURM's SIGTERM; `summary.json` still holds every finished config |
| Need stacks from a running job | `scancel --signal=USR1 <job>` prints them without stopping the job |
| `git ... (dirty)` in the header | Results came from uncommitted code: commit before the real runs |

## What this measures, and what it does not

- Blocks are the GPT-2 **MLP** (`x + gelu(x W1ᵀ) W2ᵀ`), about 2/3 of a transformer block's FLOPs. There is no
  attention or LayerNorm yet, so absolute times are not GPT-2 times. The sync-vs-async *comparison* is fair
  because all three modes run identical kernels.
- Kernels are launched eagerly from Python. Experiment 03 found that small eager models are **launch-bound**:
  the GPU finishes before Python submits the next kernel, so streams cannot overlap anything. Quick test:
  if doubling `--tokens` barely changes base time, the config is launch-bound and says nothing about
  overlap. Start with `medium` / `large`; an `nsys` trace with `--nvtx` shows the gaps directly. CUDA
  graphs are the fix if this matters.
- On CPU, the threads compete for the same cores, so CPU timings only test the pipeline, not the method.
