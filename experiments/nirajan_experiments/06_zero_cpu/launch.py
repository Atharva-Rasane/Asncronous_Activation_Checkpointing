"""Run ZeRO stages 0-3 on N CPU processes and compare them with single-process training.

    uv run python experiments/nirajan_experiments/06_zero_cpu/launch.py               # world 4, ~10 s
    uv run python experiments/nirajan_experiments/06_zero_cpu/launch.py --world 2 --layers 4 --width 64

Each worker is a separate OS process, like one GPU per process in real data parallelism. They talk
through torch.distributed's gloo backend over localhost TCP.
"""
from __future__ import annotations

import argparse
import os
import socket
import tempfile
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from zero import DTYPE, ZeroTrainer, make_data


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def train(stage, layers, width, data, tokens_per_rank, rank, lr):
    trainer = ZeroTrainer(stage, layers, width, lr=lr)
    losses = []
    for x, y in data:
        part = slice(rank * tokens_per_rank, (rank + 1) * tokens_per_rank)  # my micro-batch
        losses.append(trainer.step(x[part], y[part], global_tokens=x.shape[0]))
    comm = dict(trainer.meter.comm_bytes)  # snapshot before the inspection-only gather below
    peak = trainer.meter.peak_total
    weights = trainer.full_weights()
    return dict(losses=losses, weights=weights, persistent=trainer.persistent_bytes(), peak=peak, comm=comm)


def _worker(rank, world, port, cfg, out_dir):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.set_num_threads(1)  # N processes x 1 thread: gentle on the laptop
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        data = make_data(cfg["steps"], world, cfg["tokens"], cfg["width"])
        results = {s: train(s, cfg["layers"], cfg["width"], data, cfg["tokens"], rank, cfg["lr"])
                   for s in cfg["stages"]}
        torch.save(results, Path(out_dir) / f"rank{rank}.pt")
    finally:
        dist.destroy_process_group()


def run_distributed(world=4, layers=4, width=32, tokens=8, steps=3, stages=(0, 1, 2, 3), lr=1e-2):
    """Returns (per-rank results {rank: {stage: ...}}, single-process reference)."""
    cfg = dict(layers=layers, width=width, tokens=tokens, steps=steps, stages=list(stages), lr=lr)
    with tempfile.TemporaryDirectory() as out:
        mp.spawn(_worker, args=(world, free_port(), cfg, out), nprocs=world, join=True)
        ranks = {r: torch.load(Path(out) / f"rank{r}.pt") for r in range(world)}
    # Reference: ONE process, plain (stage 0) training on the whole global batch.
    data = make_data(steps, world, tokens, width)
    reference = train(0, layers, width, data, world * tokens, rank=0, lr=lr)
    return ranks, reference


def max_weight_diff(weights_a, weights_b) -> float:
    return max(float((a - b).abs().max()) for pa, pb in zip(weights_a, weights_b) for a, b in zip(pa, pb))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--world", type=int, default=4)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--tokens", type=int, default=16, help="tokens per rank per step")
    p.add_argument("--steps", type=int, default=5)
    args = p.parse_args()

    ranks, ref = run_distributed(args.world, args.layers, args.width, args.tokens, args.steps)
    P = args.layers * 8 * args.width ** 2
    print(f"{args.world} ranks, {args.layers} blocks, C={args.width}: P = {P:,} parameters "
          f"(float64 = {DTYPE.itemsize} B each), {args.steps} Adam steps\n")
    print(f"reference (1 process, full batch) loss: {ref['losses'][0]:.6f} -> {ref['losses'][-1]:.6f}\n")
    print("| stage | max |W - W_ref| | persistent B/param per rank (W + G + Adam) | peak KiB/rank | "
          "communicated per step (x P x 8 B) |")
    print("|---|---:|---|---:|---|")
    for stage in (0, 1, 2, 3):
        r0 = ranks[0][stage]
        diff = max(max_weight_diff(ranks[r][stage]["weights"], ref["weights"]) for r in ranks)
        per = {k: v / P for k, v in r0["persistent"].items()}
        persistent = f"{per['params']:.2f} + {per['grads']:.2f} + {per['optimizer']:.2f} = {sum(per.values()):.2f}"
        comm = ", ".join(f"{k} {v / args.steps / (P * DTYPE.itemsize):.2f}" for k, v in r0["comm"].items())
        print(f"| {stage} | {diff:.1e} | {persistent} | {r0['peak'] / 1024:.0f} | {comm} |")


if __name__ == "__main__":
    main()
