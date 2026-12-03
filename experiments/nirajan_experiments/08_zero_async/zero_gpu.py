"""ZeRO stages 0-3 that run on real GPUs (NCCL) as well as CPU processes (gloo), with timing.

The math is the same as experiments/nirajan_experiments/06_zero_cpu/zero.py, which is the readable, exactly-tested
reference. This version is built for measurement:

  * device and dtype are parameters (bf16 compute + fp32 master weights and Adam state, like real
    mixed-precision ZeRO; or plain fp32);
  * every activation buffer is allocated once, up front, so memory numbers are stable;
  * each step is split into timed phases (forward / backward / optimizer) and every collective is
    timed, which is what prefetching and async recompute try to hide.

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

Activation checkpointing (`recompute=`), the schedule of experiments/nirajan_experiments/04_cpu_reference/runner.py:
  base   keep (u, h) of every block
  sync   checkpointed blocks drop (u, h) after forward; backward recomputes them on the compute stream
  async  a second "recovery" stream recomputes `slots` checkpoints ahead; per-slot events
         ready (recovery -> compute) and consumed (compute -> recovery) guard the buffers

ZeRO-3 + async recompute is where the two meet: recomputing block c needs c's gathered weights. The
recovery stream therefore waits for c's all-gather itself, recomputes, and hands the gathered buffer to
the compute stream, which uses it for c's backward without gathering again. So async recompute also
acts as a weight prefetch for checkpointed blocks, and the extra gathered buffers it holds are memory.

All gathers are issued in visit order, on the compute stream's timeline, whoever asks first (a backward
prefetch or a recompute). Every rank runs the same host code, so collectives match across ranks.

On CPU there is only one thread: "async" runs in host order, which is a valid serialization of the GPU
schedule. The CPU path checks the bookkeeping and the math; overlap is a GPU-only effect.

Timing: `comm_ms` is *exposed* communication: how long the compute stream (or, on CPU, the host) sat
waiting for a collective to finish. `recompute_ms` is exposed recompute: in sync mode the recompute
itself, in async mode how long compute waited for a `ready` event. Hidden work is not counted.
"""
from __future__ import annotations

import math
import sys
from contextlib import nullcontext
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "04_cpu_reference"))
from model import block_backward, block_output, block_state, init_params  # noqa: E402

# NVTX ranges name what the host is enqueuing ("bwd b11", "gather issue v30 b17", "recompute b10") so an
# Nsight Systems timeline shows which kernels belong to which block. Set by bench_zero.py --nvtx (CUDA only).
NVTX = False


def nvtx(name: str):
    """`with nvtx("fwd b3"):` pushes an NVTX range (no-op unless NVTX is on). Ranges are host-side; Nsight
    projects them onto the kernels launched inside them."""
    return torch.cuda.nvtx.range(name) if NVTX else nullcontext()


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
    recompute_ms: float = 0.0  # exposed recompute: sync = its duration, async = compute waiting on `ready`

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


RECOMPUTE_MODES = ("base", "sync", "async")


class Lanes:
    """The compute and recovery execution lanes. CUDA: two streams. CPU: both are the host thread."""

    def __init__(self, device: torch.device, recovery_priority: int = 0) -> None:
        self.cuda = device.type == "cuda"
        if self.cuda:
            self.compute = torch.cuda.current_stream(device)
            # Lower number = higher priority; 0 is the default. -1 lets recompute's blocks go first.
            self.recovery = torch.cuda.Stream(device, priority=recovery_priority)

    def on(self, lane: str):
        """Context manager: kernels (and NCCL waits) issued inside go to this lane."""
        if not self.cuda:
            return nullcontext()
        return torch.cuda.stream(self.compute if lane == "compute" else self.recovery)

    def event(self):
        return torch.cuda.Event() if self.cuda else None

    def record(self, event, lane: str) -> None:
        if event is not None:
            event.record(self.compute if lane == "compute" else self.recovery)

    def wait(self, lane: str, event) -> None:
        if event is not None:
            (self.compute if lane == "compute" else self.recovery).wait_event(event)

    def used_on(self, tensor: torch.Tensor, lane: str) -> None:
        """Tell the caching allocator `tensor` is read on `lane` too, so its memory is not reused for
        something else until that lane's work, as queued right now, has finished."""
        if self.cuda:
            tensor.record_stream(self.compute if lane == "compute" else self.recovery)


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
                 prefetch: int = 0, recompute: str = "base", slots: int | None = None,
                 checkpoint: str | list[int] = "even", recovery_priority: int = 0) -> None:
        """tokens: this rank's micro-batch. distributed=False builds a single-process reference.
        prefetch: stage 3 only, how many block visits ahead to keep all-gathers in flight.
        recompute: base / sync / async; checkpoint: "even" (blocks 0, 2, ...), "all", or block ids.
        slots: recompute buffers (default 1 for sync, 2 for async)."""
        assert stage in (0, 1, 2, 3), stage
        assert prefetch >= 0 and (prefetch == 0 or stage == 3), "prefetch applies to stage 3 only"
        assert recompute in RECOMPUTE_MODES, recompute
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
        # Stage 3 visit order; gathers issued but not yet waited for (visit -> (buffer, work handle));
        # buffers the recovery stream already waited for and handed over (visit -> buffer).
        self.prefetch = prefetch
        self._order = [*range(layers), *reversed(range(layers))]
        self._inflight: dict[int, tuple[torch.Tensor, object]] = {}
        self._held: dict[int, torch.Tensor] = {}
        self._next_issue = 0
        self.max_inflight = 0
        # Checkpointing: which blocks drop (u, h), in backward (= recovery) order.
        self.recompute = recompute
        if recompute == "base":
            ckpt: list[int] = []
        elif checkpoint == "even":
            ckpt = list(range(0, layers, 2))
        elif checkpoint == "all":
            ckpt = list(range(layers))
        else:
            ckpt = sorted(set(checkpoint))
            assert all(0 <= c < layers for c in ckpt), ckpt
        self.ckpt_order = sorted(ckpt, reverse=True)
        self.ckpt_index = {c: i for i, c in enumerate(self.ckpt_order)}
        self.n_slots = 0 if recompute == "base" else (slots or (1 if recompute == "sync" else 2))
        self.lanes = Lanes(device, recovery_priority)
        self.ready = [self.lanes.event() for _ in range(self.n_slots)]
        self.consumed = [self.lanes.event() for _ in range(self.n_slots)]
        self.forward_ready = self.lanes.event()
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
        # Activations: block inputs x_0..x_L always; (u, h) kept for non-checkpointed blocks, plus
        # `n_slots` shared buffers that checkpointed blocks are recomputed into.
        T, C = tokens, width
        new = lambda *shape: torch.empty(*shape, dtype=dtype, device=device)
        self.x = [new(T, C) for _ in range(layers + 1)]
        self.kept = {l: (new(T, 4 * C), new(T, 4 * C)) for l in range(layers) if l not in self.ckpt_index}
        self.slots = [(new(T, 4 * C), new(T, 4 * C)) for _ in range(self.n_slots)]
        self.dres = new(T, C)

    # -- accounting ----------------------------------------------------------------------------
    def persistent_bytes(self) -> dict[str, int]:
        nb = lambda ts: sum(t.nbytes for t in ts)
        return {
            "params": nb(self.params),
            "grads": nb(self.grads),
            "optimizer": nb(self.m) + nb(self.v) + (nb(self.master) if self.master else 0),
            "activations": nb(self.x) + nb([t for pair in [*self.kept.values(), *self.slots] for t in pair])
                           + self.dres.nbytes,
        }

    def _timed_comm(self, op: str, nbytes: int, fn) -> None:
        """Run one collective (or its single-process stand-in) and record its time and logical size."""
        a = self.clock.mark()
        fn()
        self._comm_spans.append((a, self.clock.mark()))
        self.comm_bytes[op] = self.comm_bytes.get(op, 0) + nbytes

    # -- communication -------------------------------------------------------------------------
    def _issue_upto(self, visit: int) -> None:
        """Stage 3: start (async) the gathers of every visit up to `visit`, in visit order."""
        last = min(visit, len(self._order) - 1)
        with self.lanes.on("compute"):  # buffers and NCCL ordering follow the compute stream
            while self._next_issue <= last:
                v, l = self._next_issue, self._order[self._next_issue]
                full = torch.empty(self.lay.padded, dtype=self.dtype, device=self.device)
                work = None
                if self.comm_on:
                    # async_op=True returns a handle at once; the data is valid only after handle.wait().
                    with nvtx(f"gather issue v{v} b{l}"):
                        work = dist.all_gather_into_tensor(full, self.params[l], group=self._ag_group, async_op=True)
                    self.comm_bytes["all_gather"] = self.comm_bytes.get("all_gather", 0) + full.nbytes
                else:
                    full.copy_(self.params[l])
                self._inflight[v] = (full, work)
                self._next_issue += 1
        self.max_inflight = max(self.max_inflight, len(self._inflight) + len(self._held))

    def _take(self, l: int, visit: int, lane: str = "compute") -> torch.Tensor:
        """Block l's full flat weights for `visit`, ready for use on `lane`."""
        if self.stage != 3:
            return self.params[l]
        assert self._order[visit] == l, (visit, l)
        if visit in self._held:  # the recovery stream already waited for it (async recompute)
            return self._held.pop(visit)
        self._issue_upto(visit + self.prefetch)
        full, work = self._inflight.pop(visit)
        if work is not None:
            with self.lanes.on(lane), nvtx(f"gather wait v{visit} b{l} {lane}"):
                a = self.clock.mark() if lane == "compute" else None
                work.wait()  # NCCL: this lane's stream waits (the host does not). gloo: the host blocks.
                if a is not None:
                    self._comm_spans.append((a, self.clock.mark()))
        return full

    def _recover(self, c: int) -> None:
        """Async: recompute (u, h) of checkpointed block c into its slot, on the recovery stream."""
        s = self.ckpt_index[c] % self.n_slots
        visit = 2 * self.L - 1 - c
        with self.lanes.on("recovery"), nvtx(f"recompute b{c}"):
            self.lanes.wait("recovery", self.consumed[s])  # do not overwrite a slot backward still reads
            full = self._take(c, visit, lane="recovery")
            if self.stage == 3:
                self.lanes.used_on(full, "recovery")  # allocated on compute, read here
                self._held[visit] = full               # backward of c will use it without regathering
                self.max_inflight = max(self.max_inflight, len(self._inflight) + len(self._held))
            w1, _ = self.lay.views(full)
            u, h = self.slots[s]
            block_state(self.x[c], w1, u, h)
            self.lanes.record(self.ready[s], "recovery")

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
        L, clk, lanes = self.L, self.clock, self.lanes
        self._comm_spans, recompute_spans = [], []
        assert not self._inflight and not self._held
        self._next_issue = 0
        t0 = clk.mark()
        for e in self.consumed:  # every slot starts out free
            lanes.record(e, "compute")
        self.x[0].copy_(x_local)
        for l in range(L):
            with nvtx(f"fwd b{l}"):
                w1, w2 = self.lay.views(self._take(l, visit=l))
                # Checkpointed blocks write (u, h) into slot 0 as throwaway scratch.
                u, h = self.kept[l] if l in self.kept else self.slots[0]
                block_state(self.x[l], w1, u, h)
                block_output(self.x[l], h, w2, self.x[l + 1])
                del w1, w2  # stage 3: frees the gathered block
        scale = 1.0 / (global_tokens * self.C)
        y = self.x[L]
        loss = 0.5 * y.float().pow(2).sum() * scale
        self.dres.copy_(y).mul_(scale)
        t1 = clk.mark()

        if self.recompute == "async":
            lanes.record(self.forward_ready, "compute")
            with lanes.on("recovery"):
                lanes.wait("recovery", self.forward_ready)  # x_l are written, slot 0 scratch is done
            for c in self.ckpt_order[: self.n_slots]:  # prime one recompute per free slot
                self._recover(c)

        for l in reversed(range(L)):
            visit = 2 * L - 1 - l
            bwd_range = nvtx(f"bwd b{l}")
            bwd_range.__enter__()
            if l in self.ckpt_index:
                s = self.ckpt_index[l] % self.n_slots
                u, h = self.slots[s]
                if self.recompute == "sync":
                    full = self._take(l, visit)
                    a = clk.mark()
                    block_state(self.x[l], self.lay.views(full)[0], u, h)
                    recompute_spans.append((a, clk.mark()))
                else:
                    a = clk.mark()
                    lanes.wait("compute", self.ready[s])
                    recompute_spans.append((a, clk.mark()))
                    full = self._take(l, visit)
            else:
                u, h = self.kept[l]
                full = self._take(l, visit)
            w1, w2 = self.lay.views(full)
            del full
            full_grad = torch.empty(self.lay.padded, dtype=self.dtype, device=self.device)
            full_grad[self.lay.numel:].zero_()  # padding
            dw1, dw2 = self.lay.views(full_grad)
            block_backward(self.dres, self.x[l], u, h, w1, w2, dw1, dw2)
            del w1, w2
            if self.recompute == "async" and l in self.ckpt_index:
                lanes.record(self.consumed[s], "compute")
                nxt = self.ckpt_index[l] + self.n_slots  # the checkpoint that reuses this slot
                if nxt < len(self.ckpt_order):
                    self._recover(self.ckpt_order[nxt])
            with nvtx(f"reduce-scatter b{l}"):
                self._reduce_grad(l, full_grad)  # as soon as the block's gradient exists
            bwd_range.__exit__(None, None, None)
        assert not self._inflight and not self._held
        t2 = clk.mark()
        with nvtx("optimizer"):
            self._optimizer()
        t3 = clk.mark()
        if self.comm_on:
            dist.all_reduce(loss)  # bookkeeping only: not timed, not counted
        clk.sync()
        return StepStats(float(loss), clk.ms(t0, t1), clk.ms(t1, t2), clk.ms(t2, t3),
                         sum(clk.ms(a, b) for a, b in self._comm_spans),
                         sum(clk.ms(a, b) for a, b in recompute_spans))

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
