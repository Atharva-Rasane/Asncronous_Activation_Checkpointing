"""ZeRO stages 0-3 that run on real GPUs (NCCL) as well as CPU processes (gloo), with timing.

The math is the same as experiments/06_zero_cpu/zero.py, which is the readable, exactly-tested
reference. This version is built for measurement:

  * device and dtype are parameters (bf16 compute + fp32 master weights and Adam state, like real
    mixed-precision ZeRO; or plain fp32);
  * every activation buffer is allocated once, up front, so memory numbers are stable;
  * each step is split into timed phases (forward / backward / optimizer) and every collective is
    timed, which is what prefetching (next step) will try to hide.

Data parallel layout (P = parameters, N = world size), per rank:

  stage  weights  grads  fp32 Adam (m, v) [+ fp32 master if bf16]   communication per step
    0      P        P        P                                      all_reduce(G)
    1      P        P        P / N                                  reduce_scatter(G) + all_gather(W)
    2      P        P / N    P / N                                  reduce_scatter(G) + all_gather(W)
    3      P / N    P / N    P / N                                  all_gather(W) x2 + reduce_scatter(G)

Stage 3 prefetch (`prefetch=k`): blocks are visited in a fixed order (forward 0..L-1, then backward
L-1..0). Before using visit i, the all-gathers for visits i..i+k are already issued with async_op=True;
only visit i's is waited for. With k = 0 every gather is issued and immediately waited for: the
"no overlap" baseline. Prefetch costs up to k extra gathered-block buffers.

Gathers run on their own process group. NCCL runs all collectives of one group in order on one
internal stream, so with a single group a prefetched all-gather would queue behind the backward pass's
reduce-scatters (and vice versa). A second group gives the gathers their own stream, as FSDP does.

Timing: `comm_ms` is *exposed* communication: how long the compute stream (or, on CPU, the host) sat
waiting for a collective to finish. Communication that overlapped with compute is not counted.
"""
from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "04_cpu_reference"))
from model import block_backward, block_output, block_state, init_params  # noqa: E402


# ----------------------------------------------------------------------------------------------
# Timing that works on both devices
# ----------------------------------------------------------------------------------------------
class Clock:
    """`mark()` returns a CUDA event recorded on the current stream (GPU time) or a host timestamp.

    CUDA events measure when the *GPU* reaches that point, which is what matters when kernels are queued
    asynchronously. Read the results with `ms(a, b)` only after the device has been synchronized.
    """

    def __init__(self, device: torch.device) -> None:
        self.cuda = device.type == "cuda"

    def mark(self):
        if self.cuda:
            e = torch.cuda.Event(enable_timing=True)
            e.record()
            return e
        return time.perf_counter()

    def ms(self, a, b) -> float:
        return a.elapsed_time(b) if self.cuda else (b - a) * 1e3

    def sync(self) -> None:
        if self.cuda:
            torch.cuda.synchronize()


@dataclass
class StepStats:
    loss: float
    forward_ms: float
    backward_ms: float
    optimizer_ms: float
    comm_ms: float  # exposed communication: time compute waited for collectives (all phases)

    @property
    def step_ms(self) -> float:
        return self.forward_ms + self.backward_ms + self.optimizer_ms


@dataclass
class Layout:
    """One block's (W1 [4C, C], W2 [C, 4C]) as a flat vector padded to a multiple of N."""

    width: int
    world: int
    numel: int = field(init=False)
    padded: int = field(init=False)
    shard: int = field(init=False)

    def __post_init__(self) -> None:
        self.n1 = 4 * self.width * self.width
        self.numel = 2 * self.n1
        self.padded = math.ceil(self.numel / self.world) * self.world
        self.shard = self.padded // self.world

    def views(self, flat: torch.Tensor):
        C = self.width
        return flat[: self.n1].view(4 * C, C), flat[self.n1: self.numel].view(C, 4 * C)


_GATHER_GROUP = None


def gather_group():
    """A second process group, used only for weight all-gathers (created once, by every rank)."""
    global _GATHER_GROUP
    if _GATHER_GROUP is None:
        _GATHER_GROUP = dist.new_group(list(range(dist.get_world_size())))
    return _GATHER_GROUP


# ----------------------------------------------------------------------------------------------
class ZeroTrainer:
    def __init__(self, stage: int, layers: int, width: int, tokens: int, *, device: torch.device,
                 dtype: torch.dtype, distributed: bool = True, seed: int = 0, lr: float = 1e-3,
                 prefetch: int = 0) -> None:
        """tokens: this rank's micro-batch. distributed=False builds a single-process reference.
        prefetch: stage 3 only, how many block visits ahead to keep all-gathers in flight."""
        assert stage in (0, 1, 2, 3), stage
        assert prefetch >= 0 and (prefetch == 0 or stage == 3), "prefetch applies to stage 3 only"
        self.stage, self.L, self.C, self.T = stage, layers, width, tokens
        self.device, self.dtype, self.lr = device, dtype, lr
        self.comm_on = distributed and dist.is_initialized() and dist.get_world_size() > 1
        self.world = dist.get_world_size() if self.comm_on else 1
        self.rank = dist.get_rank() if self.comm_on else 0
        self.lay = lay = Layout(width, self.world)
        self.mine = slice(self.rank * lay.shard, (self.rank + 1) * lay.shard)
        self.clock = Clock(device)
        self.comm_bytes: dict[str, int] = {}
        self._comm_spans: list = []
        # Stage 3 visit order and the gathers currently in flight: visit -> (buffer, work handle).
        self.prefetch = prefetch
        self._order = [*range(layers), *reversed(range(layers))]
        self._inflight: dict[int, tuple[torch.Tensor, object]] = {}
        self.max_inflight = 0
        self._ag_group = gather_group() if (stage == 3 and self.comm_on) else None

        def flat(w1, w2):
            f = torch.zeros(lay.padded, dtype=dtype, device=device)
            a, b = lay.views(f)
            a.copy_(w1)
            b.copy_(w2)
            return f

        full = [flat(w1, w2) for w1, w2 in init_params(layers, width, seed=seed, dtype=torch.float32)]
        # Weights: full (0-2) or my shard (3). clone() so the full tensor can be freed.
        self.params = [f[self.mine].clone() for f in full] if stage == 3 else full
        del full
        # Gradient buffers: full (0-1) or shard (2-3).
        gsize = lay.padded if stage <= 1 else lay.shard
        self.grads = [torch.zeros(gsize, dtype=dtype, device=device) for _ in range(layers)]
        # The region of params/grads this rank's optimizer owns.
        if stage == 0:
            self.opt_p, self.opt_g = self.params, self.grads
        elif stage == 1:
            self.opt_p, self.opt_g = [p[self.mine] for p in self.params], [g[self.mine] for g in self.grads]
        elif stage == 2:
            self.opt_p, self.opt_g = [p[self.mine] for p in self.params], self.grads
        else:
            self.opt_p, self.opt_g = self.params, self.grads
        # fp32 Adam state, and fp32 master weights when training in bf16/fp16.
        self.m = [torch.zeros(p.shape, dtype=torch.float32, device=device) for p in self.opt_p]
        self.v = [torch.zeros(p.shape, dtype=torch.float32, device=device) for p in self.opt_p]
        self.master = None if dtype == torch.float32 else [p.float().clone() for p in self.opt_p]
        self.t = 0
        # Activations, all kept (no checkpointing yet): x_0..x_L and (u, h) per block.
        T, C = tokens, width
        self.x = [torch.empty(T, C, dtype=dtype, device=device) for _ in range(layers + 1)]
        self.u = [torch.empty(T, 4 * C, dtype=dtype, device=device) for _ in range(layers)]
        self.h = [torch.empty(T, 4 * C, dtype=dtype, device=device) for _ in range(layers)]
        self.dres = torch.empty(T, C, dtype=dtype, device=device)

    # -- accounting ----------------------------------------------------------------------------
    def persistent_bytes(self) -> dict[str, int]:
        nb = lambda ts: sum(t.nbytes for t in ts)
        return {
            "params": nb(self.params),
            "grads": nb(self.grads),
            "optimizer": nb(self.m) + nb(self.v) + (nb(self.master) if self.master else 0),
            "activations": nb(self.x) + nb(self.u) + nb(self.h) + self.dres.nbytes,
        }

    def _timed_comm(self, op: str, nbytes: int, fn) -> None:
        """Run one collective (or its single-process stand-in) and record its time and logical size."""
        a = self.clock.mark()
        fn()
        self._comm_spans.append((a, self.clock.mark()))
        self.comm_bytes[op] = self.comm_bytes.get(op, 0) + nbytes

    # -- communication -------------------------------------------------------------------------
    def _issue_gather(self, visit: int) -> None:
        """Stage 3: start gathering the block of `visit` (no waiting). No-op past the end of the step."""
        if visit >= len(self._order) or visit in self._inflight:
            return
        l = self._order[visit]
        full = torch.empty(self.lay.padded, dtype=self.dtype, device=self.device)
        work = None
        if self.comm_on:
            # async_op=True returns a handle immediately; the data is valid only after handle.wait().
            work = dist.all_gather_into_tensor(full, self.params[l], group=self._ag_group, async_op=True)
            self.comm_bytes["all_gather"] = self.comm_bytes.get("all_gather", 0) + full.nbytes
        else:
            full.copy_(self.params[l])
        self._inflight[visit] = (full, work)
        self.max_inflight = max(self.max_inflight, len(self._inflight))

    def _weights(self, l: int, visit: int):
        """(W1, W2) of block l for this visit. Stage 3: wait for its gather, after queueing the next ones."""
        if self.stage != 3:
            return self.lay.views(self.params[l])
        for v in range(visit, visit + self.prefetch + 1):
            self._issue_gather(v)
        full, work = self._inflight.pop(visit)
        assert self._order[visit] == l
        if work is not None:
            a = self.clock.mark()
            work.wait()  # NCCL: the compute stream waits (host does not). gloo: the host blocks.
            self._comm_spans.append((a, self.clock.mark()))
        return self.lay.views(full)  # the views keep the gathered buffer alive until dropped

    def _reduce_grad(self, l: int, full_grad: torch.Tensor) -> None:
        if self.stage == 0:
            if self.comm_on:
                self._timed_comm("all_reduce", full_grad.nbytes, lambda: dist.all_reduce(full_grad))
            self.grads[l].copy_(full_grad)
            return
        out = self.grads[l][self.mine] if self.stage == 1 else self.grads[l]  # contiguous either way
        if self.comm_on:
            self._timed_comm("reduce_scatter", full_grad.nbytes, lambda: dist.reduce_scatter_tensor(out, full_grad))
        else:
            out.copy_(full_grad[self.mine])

    def _optimizer(self) -> None:
        self.t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        c1, c2 = 1 - b1 ** self.t, 1 - b2 ** self.t
        for i, (p, g, m, v) in enumerate(zip(self.opt_p, self.opt_g, self.m, self.v)):
            g32 = g.float()
            m.mul_(b1).add_(g32, alpha=1 - b1)
            v.mul_(b2).addcmul_(g32, g32, value=1 - b2)
            target = self.master[i] if self.master else p
            target.addcdiv_(m / c1, (v / c2).sqrt_().add_(eps), value=-self.lr)
            if self.master:
                p.copy_(target)  # fp32 master -> bf16 working copy
        if self.stage in (1, 2) and self.comm_on:  # everyone needs the full updated weights
            for p in self.params:
                self._timed_comm("all_gather", p.nbytes,
                                 lambda p=p: dist.all_gather_into_tensor(p, p[self.mine].clone()))

    # -- one training step ---------------------------------------------------------------------
    def step(self, x_local: torch.Tensor, global_tokens: int) -> StepStats:
        """Loss = 0.5 * mean over the GLOBAL batch of y^2, so summed gradients equal single-process ones."""
        L, clk = self.L, self.clock
        self._comm_spans = []
        t0 = clk.mark()
        self.x[0].copy_(x_local)
        assert not self._inflight
        for l in range(L):
            w1, w2 = self._weights(l, visit=l)
            block_state(self.x[l], w1, self.u[l], self.h[l])
            block_output(self.x[l], self.h[l], w2, self.x[l + 1])
            del w1, w2  # stage 3: frees the gathered block
        scale = 1.0 / (global_tokens * self.C)
        y = self.x[L]
        loss = 0.5 * y.float().pow(2).sum() * scale
        self.dres.copy_(y).mul_(scale)
        t1 = clk.mark()
        for l in reversed(range(L)):
            w1, w2 = self._weights(l, visit=2 * L - 1 - l)  # stage 3 gathers again
            full_grad = torch.empty(self.lay.padded, dtype=self.dtype, device=self.device)
            full_grad[self.lay.numel:].zero_()  # padding
            dw1, dw2 = self.lay.views(full_grad)
            block_backward(self.dres, self.x[l], self.u[l], self.h[l], w1, w2, dw1, dw2)
            del w1, w2
            self._reduce_grad(l, full_grad)  # as soon as the block's gradient exists
        t2 = clk.mark()
        self._optimizer()
        t3 = clk.mark()
        if self.comm_on:
            dist.all_reduce(loss)  # bookkeeping only: not timed, not counted
        clk.sync()
        return StepStats(float(loss), clk.ms(t0, t1), clk.ms(t1, t2), clk.ms(t2, t3),
                         sum(clk.ms(a, b) for a, b in self._comm_spans))

    def full_weights(self) -> list[torch.Tensor]:
        """Every block's full flat weights (fp32 copies). Collective in stage 3: all ranks must call it."""
        out = []
        for l in range(self.L):
            if self.stage == 3:
                f = torch.empty(self.lay.padded, dtype=self.dtype, device=self.device)
                if self.comm_on:
                    dist.all_gather_into_tensor(f, self.params[l])
                else:
                    f.copy_(self.params[l])
            else:
                f = self.params[l]
            out.append(f[: self.lay.numel].float().cpu())
        return out
