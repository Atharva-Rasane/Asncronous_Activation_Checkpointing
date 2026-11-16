# Asynchronous Activation Checkpointing

**Question:** activation checkpointing saves memory by discarding activations in the forward pass
and recomputing them during backward. Can that recomputation run *concurrently* with the backward
of later layers, on a second CUDA stream, so that its cost is hidden?

## Contributors

- Atharva Rasane
- Nirajan Paudel

## Repository map

| Path | What it is | Needs |
| --- | --- | --- |
| [`experiments/01_native_cuda_checkpointing`](experiments/01_native_cuda_checkpointing/README.md) | Native CUDA (llm.c GPT-2 kernels): no checkpointing vs sync vs async replay. Also overlap profiling, model scaling, SM partitioning, and identical-layer / tiny-model variants | NVIDIA GPU, CUDA 12.4, MSVC (Windows build scripts) |
| [`experiments/02_checkmate_schedule`](experiments/02_checkmate_schedule/README.md) | Checkmate ILP chooses which blocks to replay for GPT-2 774M / 1024 tokens; sync vs async execution of that plan | Same as experiment 1, plus Python for `solve.py` |
| [`experiments/03_pytorch_stream_overlap`](experiments/03_pytorch_stream_overlap/README.md) | PyTorch two-stream overlap of independent forward/backward workloads across 7 model families | NVIDIA GPU, PyTorch |
| [`experiments/04_cpu_reference`](experiments/04_cpu_reference/README.md) | CPU re-implementation of the async schedule (threads as streams), with bit-exact gradient tests, a negative-control race test and a timing demo | Python only: `uv sync` |
| [`experiments/05_gpu_simulator`](experiments/05_gpu_simulator/README.md) | Discrete-event GPU model running the exact exp 01/02 schedules; calibrated on forward time, predicts 774M backward within 3%; shows SM idleness alone can't explain large-model overlap | Python only |
| [`experiments/06_zero_cpu`](experiments/06_zero_cpu/README.md) | ZeRO stages 0–3 from scratch on CPU processes (gloo); trains identically to single-process, memory and communication match the ZeRO formulas | Python only |
| [`experiments/07_checkpoint_bench`](experiments/07_checkpoint_bench/README.md) | The exp 04 schedule on real CUDA streams: base/sync/async via flags, size sweeps, correctness gate, paired timing stats, run logs, NCSA Delta SLURM scripts | NVIDIA GPU (or CPU for a smoke test) |
| [`experiments/08_zero_async`](experiments/08_zero_async/README.md) | ZeRO stages 0–3 on real GPUs (NCCL) or CPU processes; plus stage-3 weight prefetch and sync/async activation recompute in one trainer; every combination checked against single-process training; 4-GPU Delta script | 4 GPUs (or CPU processes for a smoke test) |
| [`docs/REVIEW.md`](docs/REVIEW.md) | Code review of experiments 1–3: verified-correct parts, open issues, methodology notes | — |
| [`third_party/`](third_party/README.md) | Vendored llm.c, cutlass and Checkmate (shared by experiments 1 and 2), their provenance, and our local llm.c patch | — |
| [`tools/check_paths.py`](tools/check_paths.py) | Static check that links, `#include`s, build-script paths and Python imports all resolve. Run after moving files | Python 3 only |
| [`LiteratureSurvey`](LiteratureSurvey/Links.md) | Papers we read, with summaries | — |
| [`Diary.md`](Diary.md), [`ToDo.md`](ToDo.md) | Project log and task list | — |

## Headline results so far

| Setting | Async vs sync | Async vs no checkpointing |
| --- | --- | --- |
| GPT-2 124M, T=128, every other block replayed (exp. 1) | 5.4% faster (95% CI 2.6–8.1%) | still slower |
| GPT-2 774M, T=1024, Checkmate plan (exp. 2) | 1.5% faster (95% CI 1.0–1.9%) | still slower |

Recovery and backward compete for the same SMs, so overlap only pays off when backward leaves
SMs idle. See `docs/REVIEW.md` for the caveats.

## Large files

Nsight profiler traces (`*.nsys-rep`, `*.sqlite`) and build outputs are git-ignored. Extracted
measurements are committed as CSV/JSON next to each experiment. The historical traces can be
restored from commit `5002cc2` (see `docs/REVIEW.md`).

## Literature Survey

The [literature survey](LiteratureSurvey/Links.md) lists the papers we read during this project. Each entry includes a summary of our understanding and key takeaways. It also includes papers that we found interesting and may explore further.
