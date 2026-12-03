# 06: ZeRO stages 0–3 from scratch (CPU, multi-process)

These are data-parallel training implementations of ZeRO ([Rajbhandari et al., 2020](https://arxiv.org/abs/1910.02054)) stages 0–3,
written from scratch on top of `torch.distributed` (gloo backend). Each process plays one GPU.

```bash
uv run python experiments/nirajan_experiments/06_zero_cpu/launch.py      # 4 processes, ~2 s
uv run pytest experiments/nirajan_experiments/06_zero_cpu                # worlds 2, 3, 4; ~4 s
```

## The idea

Plain data parallelism (stage 0, like DDP) keeps a **full copy** of weights, gradients and Adam state on
every worker, so N workers hold N identical copies. ZeRO splits ("shards") them so that each worker owns 1/N:

| Stage | Sharded | Communication per step | How it works here |
| --- | --- | --- | --- |
| 0 | nothing | all-reduce(G) | Each block's gradient is all-reduced as soon as backward produces it |
| 1 | Adam state | reduce-scatter(G) + all-gather(W) | Each rank updates only its slice of the weights, then everyone gathers the updated weights |
| 2 | + gradients | same | The full block gradient is reduce-scattered immediately and discarded; only the shard persists |
| 3 | + weights | all-gather(W) ×2 + reduce-scatter(G) | A block's weights are gathered just before its forward, freed, and gathered again for its backward |

An all-reduce is a reduce-scatter followed by an all-gather, so stages 1–2 cost **the same bandwidth as
DDP** and save memory for free. Stage 3 pays 1.5× the bandwidth to also shard the weights.

## Results (`launch.py`: 4 ranks, P = 131,072 parameters, float64, 5 Adam steps)

| Stage | max \|W − W_ref\| | Persistent bytes/param per rank (W + G + Adam) | Communicated per step (× full model size) |
| --- | ---: | --- | --- |
| 0 | 3.3e-14 | 8 + 8 + 16 = **32** | all-reduce 1.0 |
| 1 | 3.3e-14 | 8 + 8 + 4 = **20** | reduce-scatter 1.0, all-gather 1.0 |
| 2 | 3.3e-14 | 8 + 2 + 4 = **14** | reduce-scatter 1.0, all-gather 1.0 |
| 3 | 3.3e-14 | 2 + 2 + 4 = **8** (= 32 / 4) | all-gather 2.0, reduce-scatter 1.0 |

`W_ref` comes from one process training on the whole global batch. The 1e-14 differences are float64
rounding, because the ranks sum gradients in a different order. With fp32 weights and fp32 Adam,
every number in the memory column halves (16 B/param for stage 0, matching the paper's Ψ accounting
without mixed precision).

## What the tests check (`tests/test_zero.py`)

- Every stage on every rank ends with the reference weights (to 1e-12) and the same loss curve, for
  world sizes 2, 3 and 4. World size 3 forces padded shards.
- Persistent memory per rank equals the ZeRO formulas exactly.
- Communication volume per step matches the table.
- Peak memory decreases monotonically from stage 0 to stage 3.
- A planted bug (skipping the post-update all-gather in stages 1–2) makes the test suite fail.

## Connection to async checkpointing (next step)

In stage 3, block l's weights must be gathered **before** block l runs. Issuing that all-gather early on
a background channel (`async_op=True`, the communication analogue of a CUDA stream) and waiting just
before use is the same producer/consumer prefetch as async recompute in experiments 01/04. It has the same
memory-vs-overlap trade-off: each prefetched block costs one extra gathered-weight buffer. Combining
both (recompute *and* weight gathers overlapping backward) is where the two ideas meet.
