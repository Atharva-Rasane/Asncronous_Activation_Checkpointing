"""ZeRO stages 0-3 from scratch, data parallel over CPU processes (torch.distributed, gloo backend).

Model: the GPT-2-style MLP blocks of 04_cpu_reference with their hand-written backward, so gradients
appear one block at a time (last block first) and can be communicated immediately, as real ZeRO does.

Everything is float64 and Adam is written out by hand. Adam is elementwise, so updating 1/N of the
parameters on each rank is mathematically identical to updating all of them on one rank.

Stage  persistent per rank                 per-step communication (P = parameter count)
  0    W, G, Adam(m, v)    = 16 B/param     all_reduce(G)                      ~2P
  1    W, G, Adam/N                         reduce_scatter(G), all_gather(W)   ~2P
  2    W, G/N, Adam/N                       reduce_scatter(G), all_gather(W)   ~2P
  3    W/N, G/N, Adam/N    = 16/N B/param   all_gather(W) fwd + bwd, reduce_scatter(G)  ~3P
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "04_cpu_reference"))
from model import block_backward, block_output, block_state, init_params  # noqa: E402

DTYPE = torch.float64


# ----------------------------------------------------------------------------------------------
# Bookkeeping: memory per rank and communication volume
# ----------------------------------------------------------------------------------------------
@dataclass
class Meter:
    """Tracks bytes this rank holds (current and peak) by category, and bytes communicated."""

    live: dict[str, int] = field(default_factory=dict)
    peak_total: int = 0
    comm_bytes: dict[str, int] = field(default_factory=dict)

    def hold(self, category: str, nbytes: int) -> None:
        self.live[category] = self.live.get(category, 0) + nbytes
        self.peak_total = max(self.peak_total, sum(self.live.values()))

    def release(self, category: str, nbytes: int) -> None:
        self.live[category] -= nbytes

    def comm(self, op: str, nbytes: int) -> None:
        # Logical payload: the size of the full (unsharded) tensor involved. A ring implementation
        # moves 2(N-1)/N of that for all_reduce and (N-1)/N for all_gather / reduce_scatter.
        self.comm_bytes[op] = self.comm_bytes.get(op, 0) + nbytes


# ----------------------------------------------------------------------------------------------
# Flat, padded per-block parameters so that every block splits evenly into N shards
# ----------------------------------------------------------------------------------------------
class BlockLayout:
    """One block's (W1 [4C, C], W2 [C, 4C]) as a single flat vector padded to a multiple of N."""

    def __init__(self, width: int, world: int) -> None:
        self.C = width
        self.n1 = 4 * width * width
        self.numel = 2 * self.n1
        self.padded = math.ceil(self.numel / world) * world
        self.shard = self.padded // world

    def views(self, flat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        C = self.C
        return flat[: self.n1].view(4 * C, C), flat[self.n1: self.numel].view(C, 4 * C)

    def flatten(self, w1: torch.Tensor, w2: torch.Tensor) -> torch.Tensor:
        flat = torch.zeros(self.padded, dtype=DTYPE)
        flat[: self.n1] = w1.reshape(-1)
        flat[self.n1: self.numel] = w2.reshape(-1)
        return flat


class Adam:
    """Elementwise Adam on a list of flat tensors (full or shards; it cannot tell the difference)."""

    def __init__(self, params: list[torch.Tensor], meter: Meter, lr=1e-2, betas=(0.9, 0.999), eps=1e-8):
        self.params, self.lr, self.b1, self.b2, self.eps, self.t = params, lr, betas[0], betas[1], eps, 0
        self.m = [torch.zeros_like(p) for p in params]
        self.v = [torch.zeros_like(p) for p in params]
        meter.hold("optimizer", sum(2 * p.nbytes for p in params))

    def step(self, grads: list[torch.Tensor]) -> None:
        self.t += 1
        c1, c2 = 1 - self.b1 ** self.t, 1 - self.b2 ** self.t
        for p, g, m, v in zip(self.params, grads, self.m, self.v):
            m.mul_(self.b1).add_(g, alpha=1 - self.b1)
            v.mul_(self.b2).addcmul_(g, g, value=1 - self.b2)
            p.addcdiv_(m / c1, (v / c2).sqrt_().add_(self.eps), value=-self.lr)


# ----------------------------------------------------------------------------------------------
# The trainer
# ----------------------------------------------------------------------------------------------
class ZeroTrainer:
    def __init__(self, stage: int, layers: int, width: int, seed: int = 0, lr: float = 1e-2) -> None:
        assert stage in (0, 1, 2, 3)
        self.stage, self.L, self.C = stage, layers, width
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        self.world = dist.get_world_size() if dist.is_initialized() else 1
        self.layout = BlockLayout(width, self.world)
        self.meter = Meter()
        lay, r = self.layout, self.rank
        # Every rank builds the same initial weights (same seed), then keeps what its stage needs.
        full = [lay.flatten(w1, w2) for w1, w2 in init_params(layers, width, seed=seed, dtype=DTYPE)]
        self.mine = slice(r * lay.shard, (r + 1) * lay.shard)
        if stage == 3:
            self.params = [f[self.mine].clone() for f in full]  # only my shard of every block
        else:
            self.params = full
        self.meter.hold("params", sum(p.nbytes for p in self.params))
        # Gradients: full buffers for stages 0/1, shards for 2/3.
        gsize = lay.padded if stage <= 1 else lay.shard
        self.grads = [torch.zeros(gsize, dtype=DTYPE) for _ in range(layers)]
        self.meter.hold("grads", sum(g.nbytes for g in self.grads))
        # Optimizer state over full params (stage 0) or over my shard (1-3).
        if stage == 0:
            self.opt_params = self.params
        elif stage == 3:
            self.opt_params = self.params
        else:
            self.opt_params = [p[self.mine] for p in self.params]  # views into the full params
        self.opt = Adam(self.opt_params, self.meter, lr=lr)

    # -- communication helpers (each records its logical payload) --------------------------------
    def _all_gather_block(self, layer: int) -> torch.Tensor:
        """Stage 3: reassemble block `layer`'s full flat parameters from all ranks' shards."""
        full = torch.empty(self.layout.padded, dtype=DTYPE)
        self.meter.hold("gathered params", full.nbytes)
        if self.world > 1:
            dist.all_gather_into_tensor(full, self.params[layer])
        else:
            full.copy_(self.params[layer])
        self.meter.comm("all_gather", full.nbytes)
        return full

    def _reduce_grad(self, layer: int, full_grad: torch.Tensor) -> None:
        """Sum one block's gradient over ranks: whole (stage 0) or only my shard (stages 1-3)."""
        if self.stage == 0:
            if self.world > 1:
                dist.all_reduce(full_grad)
            self.meter.comm("all_reduce", full_grad.nbytes)
            self.grads[layer].copy_(full_grad)
        else:
            shard = torch.empty(self.layout.shard, dtype=DTYPE)
            if self.world > 1:
                dist.reduce_scatter_tensor(shard, full_grad)
            else:
                shard.copy_(full_grad)
            self.meter.comm("reduce_scatter", full_grad.nbytes)
            if self.stage == 1:
                self.grads[layer].zero_()
                self.grads[layer][self.mine] = shard  # full buffer kept; only my part is used
            else:
                self.grads[layer].copy_(shard)

    def _block_weights(self, layer: int):
        if self.stage == 3:
            return self.layout.views(self._all_gather_block(layer))
        return self.layout.views(self.params[layer])

    def _drop_gathered(self) -> None:
        if self.stage == 3:
            self.meter.release("gathered params", self.layout.padded * DTYPE.itemsize)

    # -- one training step ------------------------------------------------------------------------
    def step(self, x_local: torch.Tensor, target_local: torch.Tensor, global_tokens: int) -> float:
        """Forward + backward on this rank's micro-batch, gradient reduction, sharded Adam update.
        The loss is the mean over the *global* batch, so the summed gradients equal single-process ones."""
        T, C, L = x_local.shape[0], self.C, self.L
        acts = T * 4 * C * DTYPE.itemsize * 2
        xs = [x_local]
        saved = []
        for l in range(L):  # forward
            w1, w2 = self._block_weights(l)
            u, h, out = torch.empty(T, 4 * C, dtype=DTYPE), torch.empty(T, 4 * C, dtype=DTYPE), torch.empty(T, C, dtype=DTYPE)
            block_state(xs[l], w1, u, h)
            block_output(xs[l], h, w2, out)
            self.meter.hold("activations", acts)
            saved.append((u, h))
            xs.append(out)
            self._drop_gathered()
        diff = xs[L] - target_local
        local_loss = 0.5 * (diff * diff).sum() / (global_tokens * C)
        dresidual = diff / (global_tokens * C)

        for l in reversed(range(L)):  # backward, one block at a time
            w1, w2 = self._block_weights(l)  # stage 3 gathers again
            full_grad = torch.zeros(self.layout.padded, dtype=DTYPE)
            self.meter.hold("full block grad", full_grad.nbytes)
            dw1, dw2 = self.layout.views(full_grad)
            u, h = saved[l]
            block_backward(dresidual, xs[l], u, h, w1, w2, dw1, dw2)
            self.meter.release("activations", acts)
            self._drop_gathered()
            self._reduce_grad(l, full_grad)  # communicate as soon as the block's grad exists
            self.meter.release("full block grad", full_grad.nbytes)

        if self.stage == 0:
            self.opt.step(self.grads)
        else:
            self.opt.step([g[self.mine] if self.stage == 1 else g for g in self.grads])
        if self.stage in (1, 2):  # everyone needs the full updated weights for the next forward
            for p in self.params:
                if self.world > 1:
                    dist.all_gather_into_tensor(p, p[self.mine].clone())
                self.meter.comm("all_gather", p.nbytes)

        loss = local_loss.clone()
        if self.world > 1:
            dist.all_reduce(loss)
        return float(loss)

    # -- inspection -------------------------------------------------------------------------------
    def full_weights(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Reassembled weights (collective in stage 3: every rank must call it)."""
        out = []
        for l in range(self.L):
            flat = self._all_gather_block(l) if self.stage == 3 else self.params[l]
            w1, w2 = self.layout.views(flat)
            out.append((w1.clone(), w2.clone()))
            self._drop_gathered()
        return out

    def persistent_bytes(self) -> dict[str, int]:
        return {k: self.meter.live[k] for k in ("params", "grads", "optimizer")}


def make_data(steps: int, world: int, tokens_per_rank: int, width: int, seed: int = 1):
    """Deterministic global batches: x, and targets from a fixed random linear 'teacher'."""
    g = torch.Generator().manual_seed(seed)
    teacher = torch.randn(width, width, generator=g, dtype=DTYPE) / math.sqrt(width)
    data = []
    for _ in range(steps):
        x = torch.randn(world * tokens_per_rank, width, generator=g, dtype=DTYPE)
        data.append((x, torch.tanh(x @ teacher)))
    return data
