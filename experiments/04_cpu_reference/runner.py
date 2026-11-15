"""Baseline / sync / async checkpointing schedules, mirroring experiments/01_native_cuda_checkpointing/src/benchmark.cu.

    base   keep every block's (u, h); no recomputation.
    sync   discard (u, h) of checkpointed blocks; recompute each one on the compute stream
           immediately before its backward. One recovery slot is enough.
    async  recompute on a separate recovery stream, `slots` checkpoints ahead, so recomputation
           overlaps the backward of other blocks. Each slot is guarded by two events:
             ready[s]    recovery -> compute   "slot s now holds the recomputed (u, h)"
             consumed[s] compute  -> recovery  "backward finished reading slot s, you may overwrite it"

The host (the calling thread) only enqueues work; see streams.py. A result is valid only after step()
synchronizes.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch

import streams as cpu_streams
from model import block_backward, block_output, block_state, loss_and_grad
from streams import Tracer

MODES = ("base", "sync", "async")


@dataclass
class StepResult:
    loss: float
    grads: list[tuple[torch.Tensor, torch.Tensor]]  # (dW1, dW2) per block


class Runner:
    def __init__(self, mode: str, params, tokens: int, checkpoint: str | Sequence[int] = "even", slots: int | None = None,
                 tracer: Tracer | None = None, jitter_s: float = 0.0, seed: int = 0,
                 unsafe_skip_consumed_wait: bool = False, backend=cpu_streams) -> None:
        """
        checkpoint: "even" (blocks 0, 2, 4, ... like the CUDA experiment) or an explicit list of block ids.
        slots:      recovery buffers. Default: 1 for sync, 2 for async (one extra for lookahead).
        unsafe_skip_consumed_wait: deliberately break the protocol (for the negative-control test).
        backend:    anything with `Event(name)` and `Stream(name, tracer, jitter_s, seed)` classes:
                    `streams` (CPU threads, default) or 07_gpu_bench's `cuda_streams` (real CUDA streams).
                    Buffers are allocated on the parameters' device.
        """
        assert mode in MODES, mode
        self.mode, self.params = mode, params
        self.L = len(params)
        self.C = params[0][0].shape[1]
        self.T = tokens
        dtype, device = params[0][0].dtype, params[0][0].device
        Event, Stream = backend.Event, backend.Stream
        self.unsafe_skip_consumed_wait = unsafe_skip_consumed_wait

        if mode == "base":
            ckpt: list[int] = []
        elif isinstance(checkpoint, str):
            assert checkpoint == "even", checkpoint
            ckpt = list(range(0, self.L, 2))
        else:
            ckpt = sorted(set(checkpoint))
        # Recovery order = backward order: highest block first.
        self.ckpt_order = sorted(ckpt, reverse=True)
        self.ckpt_index = {l: i for i, l in enumerate(self.ckpt_order)}
        self.slots_n = 0 if mode == "base" else (slots if slots is not None else (1 if mode == "sync" else 2))
        assert mode == "base" or self.slots_n >= 1

        T, C = self.T, self.C
        new = lambda *shape: torch.empty(*shape, dtype=dtype, device=device)
        # Activation storage: the part checkpointing changes.
        self.retained = {l: (new(T, 4 * C), new(T, 4 * C)) for l in range(self.L) if l not in self.ckpt_index}
        self.slots = [(new(T, 4 * C), new(T, 4 * C)) for _ in range(self.slots_n)]
        # Block-boundary residuals x_0..x_L are kept in every mode (like `residuals` in benchmark.cu).
        self.x = [new(T, C) for _ in range(self.L + 1)]
        self.dresidual = new(T, C)
        self.loss_buf = new(())
        self.grads = [(new(4 * C, C), new(C, 4 * C)) for _ in range(self.L)]

        self.ready = [Event(f"ready{s}") for s in range(self.slots_n)]
        self.consumed = [Event(f"consumed{s}") for s in range(self.slots_n)]
        self.forward_ready = Event("forward_ready")
        # Timing marks on the compute stream: step start, forward done (= forward_ready), step end.
        self.step_start, self.step_end = Event("step_start"), Event("step_end")
        self.tracer = tracer
        self.compute = Stream("compute", tracer, jitter_s, seed)
        # sync and base recompute on the compute stream itself: same queue, so order is automatic.
        self.recovery = Stream("recovery", tracer, jitter_s, seed + 1) if mode == "async" else self.compute

    # -- memory accounting ------------------------------------------------------------------------
    def activation_bytes(self) -> int:
        """Bytes of (u, h) storage: retained blocks + recovery slots. Boundaries are equal in all modes."""
        buffers = [t for pair in self.retained.values() for t in pair] + [t for pair in self.slots for t in pair]
        return sum(t.nbytes for t in buffers)

    # -- schedule -----------------------------------------------------------------------------------
    def slot_for(self, layer: int) -> int:
        return self.ckpt_index[layer] % self.slots_n

    def _storage(self, layer: int):
        return self.retained[layer] if layer in self.retained else self.slots[self.slot_for(layer)]

    def recover(self, layer: int) -> None:
        """Recompute (u, h) of a checkpointed block into its slot (benchmark.cu: Runner::recover)."""
        s = self.slot_for(layer)
        stream = self.recovery
        if self.mode == "async" and not self.unsafe_skip_consumed_wait:
            stream.wait_event(self.consumed[s])  # do not overwrite a slot backward is still reading
        u, h = self.slots[s]
        w1 = self.params[layer][0]
        stream.launch(lambda x=self.x[layer]: block_state(x, w1, u, h), f"R{layer}")
        stream.record(self.ready[s])

    def step(self, inp: torch.Tensor) -> StepResult:
        c, L = self.compute, self.L
        c.record(self.step_start)
        c.launch(lambda: self.x[0].copy_(inp), "in")
        for s in range(self.slots_n):  # every slot starts out free
            c.record(self.consumed[s])

        # Forward. Checkpointed blocks write (u, h) into slot 0 as throwaway scratch.
        for l in range(L):
            u, h = self.retained[l] if l in self.retained else self.slots[0]
            w1, w2 = self.params[l]
            c.launch(lambda l=l, u=u, h=h, w1=w1, w2=w2: (block_state(self.x[l], w1, u, h),
                                                          block_output(self.x[l], h, w2, self.x[l + 1])), f"F{l}")
        c.launch(lambda: self.loss_buf.copy_(loss_and_grad(self.x[L], self.dresidual)), "loss")
        c.record(self.forward_ready)

        if self.mode == "async":
            self.recovery.wait_event(self.forward_ready)  # recompute reads x_l and reuses slot 0
            for i in range(min(self.slots_n, len(self.ckpt_order))):  # prime: one per free slot
                self.recover(self.ckpt_order[i])

        # Backward, last block first.
        for l in reversed(range(L)):
            ckpt = l in self.ckpt_index
            if ckpt:
                if self.mode == "sync":
                    self.recover(l)
                c.wait_event(self.ready[self.slot_for(l)])
            u, h = self._storage(l)
            w1, w2 = self.params[l]
            dw1, dw2 = self.grads[l]
            c.launch(lambda l=l, u=u, h=h, w1=w1, w2=w2, dw1=dw1, dw2=dw2:
                     block_backward(self.dresidual, self.x[l], u, h, w1, w2, dw1, dw2), f"B{l}")
            if ckpt and self.mode == "async":
                c.record(self.consumed[self.slot_for(l)])
                nxt = self.ckpt_index[l] + self.slots_n  # the checkpoint that will reuse this slot
                if nxt < len(self.ckpt_order):
                    self.recover(self.ckpt_order[nxt])

        c.record(self.step_end)  # every recovery was waited on via ready[], so this ends the step
        c.synchronize()
        if self.recovery is not c:
            self.recovery.synchronize()
        return StepResult(float(self.loss_buf), self.grads)

    def phase_ms(self) -> tuple[float, float]:
        """(forward, backward) milliseconds of the last step, measured by events on the compute stream."""
        return (self.step_start.elapsed_ms(self.forward_ready), self.forward_ready.elapsed_ms(self.step_end))

    def close(self) -> None:
        self.compute.close()
        if self.recovery is not self.compute:
            self.recovery.close()
