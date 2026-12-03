# 04: CPU reference implementation (no GPU needed)

This is a from-scratch async activation checkpointing implementation that runs on a laptop CPU. Its schedule
mirrors [`01_native_cuda_checkpointing/src/benchmark.cu`](../../01_native_cuda_checkpointing/src/benchmark.cu)
one-to-one, so the CUDA design can be read, tested and modified without CUDA.

```bash
uv sync                                                  # once: creates .venv with Python 3.12 + torch (CPU)
uv run pytest                                            # 25 tests, ~3 s
uv run python experiments/nirajan_experiments/04_cpu_reference/demo.py       # timings + stream timeline, ~3 s
```

## How CUDA maps onto this code

| CUDA (`benchmark.cu`) | Here |
| --- | --- |
| stream | `streams.Stream`: a worker thread draining a FIFO queue |
| kernel launch on a stream | `stream.launch(fn)`: enqueue, return immediately |
| `cudaEventRecord` / `cudaStreamWaitEvent` | `stream.record(e)` / `stream.wait_event(e)`, with CUDA's "latest record at call time" rule |
| host thread enqueuing ahead of the GPU | the caller of `Runner.step()`: it only enqueues |
| `ready[slot]`, `consumed[slot]` | the same names in `runner.py` |
| `Runner::recover`, `Runner::step` | `Runner.recover`, `Runner.step` |
| SMs shared by two streams | CPU cores shared via `torch.set_num_threads` |

The model consists of GPT-2-style MLP blocks (`x + GELU(x W1ᵀ) W2ᵀ`) with a hand-written backward
pass (`model.py`, where the derivation is in the docstring). Even-numbered blocks are checkpointed: their
`u`, `h` activations (`[T, 4C]` each) are discarded and recomputed from the kept block input `x`.

## What the tests establish (`tests/`)

1. The hand-written backward matches `torch.autograd` to 1e-10 in float64. This is an independent
   reference, which the CUDA experiments lack.
2. sync and async give **bit-identical** loss and gradients to the baseline for several checkpoint sets and
   slot counts, and under 15 random timing perturbations of both streams.
3. Gradient buffers prefilled with NaN are fully overwritten (review finding #1).
4. **Negative control.** Removing the single `consumed` wait corrupts gradients in 20/20 runs, and the
   test suite catches it. So the tests can detect the class of bug they are meant to rule out.
5. Memory: sync needs 1 recovery slot and async 2, so async costs exactly one extra block (review finding #6).

## Result (Apple M4 Pro, 8 blocks, T=256, C=384, float32)

Median of 15 steps from one `demo.py --repeats 15` run. The last column gives the range over three
separate runs.

| Cores per stream | base | sync | async | async vs sync | range (3 runs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 (idle cores available) | 15.52 ms | 17.37 ms | 15.93 ms | **−8.3%** | −7.0 to −8.3% |
| 12 (streams compete for all cores) | 13.85 ms | 15.07 ms | 14.53 ms | **−3.6%** | −2.9 to −3.6% |

| Activation memory | base | sync | async |
| --- | ---: | ---: | ---: |
| MiB | 24.0 | 15.0 | 18.0 |

Async recovers most of sync's recompute cost when spare hardware exists, and much less when the
streams compete. This is the same pattern as the GPU results (5.4% at 124M, 1.5% at 774M), here
with a knob we control directly. CPU numbers are illustrative only: CPU threads are not SMs, and
Python-level enqueue overhead is far larger than a CUDA launch.

## Files

| File | Purpose |
| --- | --- |
| `streams.py` | `Stream`, `Event`, `Tracer`: the CUDA stream/event model |
| `model.py` | Block forward, hand-written backward, autograd reference |
| `runner.py` | base / sync / async schedules |
| `demo.py` | Timing comparison and ASCII stream timeline |
| `tests/` | Stream semantics and gradient correctness tests |
