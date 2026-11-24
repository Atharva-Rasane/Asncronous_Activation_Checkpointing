"""Real CUDA streams and events behind the same tiny API as 04_cpu_reference/streams.py.

The Runner in 04_cpu_reference only ever calls:

    stream.launch(fn, label)   run fn with this stream as the *current* stream (its kernels go there)
    stream.record(event)       cudaEventRecord(event, stream)
    stream.wait_event(event)   cudaStreamWaitEvent(stream, event)   (host does NOT block)
    stream.synchronize()       cudaStreamSynchronize(stream)       (host blocks)
    event.elapsed_ms(end)      cudaEventElapsedTime

so swapping this module in for the CPU one runs the identical schedule on a GPU.

PyTorch details worth knowing (common interview material):
  * `with torch.cuda.stream(s):` makes `s` the current stream; every op inside enqueues kernels on it
    and returns immediately. The host never waits unless something needs a value (`.item()`,
    `float(t)`, printing a tensor) or you call synchronize().
  * The caching allocator remembers which stream a block was allocated on. A temporary created and
    freed on one stream is safe to reuse on that stream. A tensor used on a *different* stream would
    need `t.record_stream(s)`. The Runner avoids that: all shared buffers are allocated once, up front,
    and each new stream first waits for the default stream (see Stream.__init__).
  * `torch.cuda.Stream(priority=-1)` is a high-priority stream: when both streams have blocks waiting,
    the block scheduler prefers it. Lower number = higher priority; 0 is the default (lowest).
"""
from __future__ import annotations

import torch

# Set by bench.py before Runners are built: {"compute": prio, "recovery": prio}.
PRIORITY: dict[str, int] = {}
# NVTX ranges make Nsight Systems timelines readable ("compute:B11", "recovery:R10"). Cheap but not free.
NVTX = False
# Only these events need timestamps; timing events are slightly more expensive to record.
TIMED = {"step_start", "forward_ready", "step_end"}


class Event:
    def __init__(self, name: str = "") -> None:
        self.name = name
        self._e = torch.cuda.Event(enable_timing=name in TIMED)

    def elapsed_ms(self, end: "Event") -> float:
        return self._e.elapsed_time(end._e)


class Stream:
    def __init__(self, name: str, tracer=None, jitter_s: float = 0.0, seed: int = 0) -> None:
        # tracer / jitter / seed exist for API compatibility with the CPU model; a GPU has real jitter.
        self.name = name
        self._s = torch.cuda.Stream(priority=PRIORITY.get(name, 0))
        # Order this stream after everything already queued on the current (default) stream. The Runner
        # allocates its buffers on the default stream just before creating its streams; the caching
        # allocator may hand it memory that queued default-stream kernels are still using (it only
        # guarantees safety for reuse on the SAME stream). Without this wait, the Runner's first writes
        # can race with those kernels. That race produced NaN gradients on an A100 (Delta job 24348662).
        self._s.wait_stream(torch.cuda.current_stream())

    def launch(self, fn, label: str = "") -> None:
        with torch.cuda.stream(self._s):
            if NVTX:
                torch.cuda.nvtx.range_push(f"{self.name}:{label}")
            fn()
            if NVTX:
                torch.cuda.nvtx.range_pop()

    def record(self, event: Event) -> None:
        event._e.record(self._s)

    def wait_event(self, event: Event) -> None:
        self._s.wait_event(event._e)  # no-op if the event was never recorded, as in CUDA

    def synchronize(self) -> None:
        self._s.synchronize()

    def close(self) -> None:
        pass
