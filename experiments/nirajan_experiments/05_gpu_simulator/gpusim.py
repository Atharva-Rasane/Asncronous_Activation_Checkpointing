"""A small discrete-event simulator of a GPU executing kernels from several CUDA streams.

Model
-----
* The GPU has `sms` streaming multiprocessors (SMs). Each SM has `CAPACITY` resource units.
  A kernel that can keep at most r blocks resident per SM (limited by registers, shared memory
  or threads; Nsight Compute reports it) uses ceil(CAPACITY / r) units per block.
* A kernel = `blocks` independent thread blocks, each running for `block_us` once placed.
  On an idle GPU this gives the classic "waves" behaviour: time = ceil(blocks / (sms*r)) * block_us.
* Streams are in-order queues: a kernel starts only after the previous op on its stream finished
  (plus `launch_gap_us`, the fixed per-kernel overhead/tail).
* The block scheduler places pending blocks of running kernels breadth-first across SMs, in
  order of (stream priority, kernel start time). Blocks of two streams share an SM if units allow.
  This is how a second stream fills SMs that a small kernel leaves idle.
* `interference` (>= 0) multiplies a block's duration by (1 + interference) when blocks of another
  stream are resident on the GPU at dispatch time. This is a crude stand-in for contention in
  shared resources the SM model ignores (DRAM bandwidth, L2, ...).

Events follow CUDA semantics exactly as in experiments/nirajan_experiments/04_cpu_reference/streams.py: `wait` captures
the latest record enqueued at call time, and waiting on a never-recorded event is a no-op.
"""
from __future__ import annotations

import heapq
import math
from collections import defaultdict
from dataclasses import dataclass, field

CAPACITY = 60  # resource units per SM; divisible by 1..6, 10, 12, 15, 20, 30, 60


@dataclass(frozen=True)
class Kernel:
    name: str
    blocks: int
    blocks_per_sm: int
    block_us: float
    tag: str = ""  # free-form label used in timelines, e.g. "F3", "B3", "R4"

    def units(self) -> int:
        return math.ceil(CAPACITY / max(1, self.blocks_per_sm))


@dataclass
class Span:
    stream: str
    tag: str
    name: str
    start: float
    end: float


class Program:
    """Host-side recording of what gets enqueued on which stream (the CUDA host API)."""

    def __init__(self) -> None:
        self.ops: dict[str, list[tuple]] = {}
        self.priority: dict[str, int] = {}
        self._records: dict[str, int] = defaultdict(int)

    def stream(self, name: str, priority: int = 0) -> str:
        self.ops.setdefault(name, [])
        self.priority[name] = priority
        return name

    def launch(self, stream: str, kernel: Kernel) -> None:
        self.ops[stream].append(("kernel", kernel))

    def launch_all(self, stream: str, kernels) -> None:
        for k in kernels:
            self.launch(stream, k)

    def record(self, stream: str, event: str) -> None:
        self._records[event] += 1
        self.ops[stream].append(("record", event, self._records[event]))

    def wait(self, stream: str, event: str) -> None:
        ticket = self._records[event]  # captured now: the CUDA rule
        if ticket:
            self.ops[stream].append(("wait", event, ticket))


@dataclass
class Result:
    makespan_us: float
    spans: list[Span]
    event_times: dict[str, list[float]] = field(default_factory=dict)  # completion time of each record

    def event_time(self, event: str, ticket: int = -1) -> float:
        return self.event_times[event][ticket]

    def busy_us(self, stream: str) -> float:
        return sum(s.end - s.start for s in self.spans if s.stream == stream)


@dataclass
class _Running:
    kernel: Kernel
    start: float
    pending: int
    outstanding: int = 0


def simulate(program: Program, sms: int = 36, launch_gap_us: float = 0.0, interference: float = 0.0) -> Result:
    streams = list(program.ops)
    idx = {s: 0 for s in streams}
    running: dict[str, _Running | None] = {s: None for s in streams}
    ready_at = {s: 0.0 for s in streams}
    completed: dict[str, int] = defaultdict(int)
    event_times: dict[str, list[float]] = defaultdict(list)
    free = [CAPACITY] * sms
    resident = defaultdict(int)  # blocks resident per stream
    heap: list[tuple] = []  # (time, seq, kind, payload)
    seq = 0
    spans: list[Span] = []
    t = 0.0

    def push(time, kind, payload):
        nonlocal seq
        heapq.heappush(heap, (time, seq, kind, payload))
        seq += 1

    def advance_streams():
        changed = True
        while changed:
            changed = False
            for s in streams:
                while running[s] is None and idx[s] < len(program.ops[s]):
                    op = program.ops[s][idx[s]]
                    if op[0] == "record":
                        _, ev, ticket = op
                        completed[ev] = max(completed[ev], ticket)
                        event_times[ev].append(t)
                        idx[s] += 1
                        changed = True
                    elif op[0] == "wait":
                        if completed[op[1]] < op[2]:
                            break
                        idx[s] += 1
                        changed = True
                    else:  # kernel
                        if t < ready_at[s]:
                            push(ready_at[s], "timer", None)
                            break
                        running[s] = _Running(op[1], t, op[1].blocks)
                        idx[s] += 1
                        changed = True

    def dispatch():
        active = {s: r for s, r in running.items() if r is not None and r.pending}
        for s in sorted(active, key=lambda s: (-program.priority[s], active[s].start)):
            r = active[s]
            units = r.kernel.units()
            others_active = any(resident[o] for o in streams if o != s)
            placed = True
            while r.pending and placed:  # breadth-first: one block per SM per round
                placed = False
                for sm in range(sms):
                    if r.pending and free[sm] >= units:
                        free[sm] -= units
                        r.pending -= 1
                        r.outstanding += 1
                        resident[s] += 1
                        slow = 1.0 + (interference if others_active else 0.0)
                        push(t + r.kernel.block_us * slow, "block", (s, sm, units))
                        placed = True

    advance_streams()
    dispatch()
    while heap:
        t = heap[0][0]
        while heap and heap[0][0] == t:
            _, _, kind, payload = heapq.heappop(heap)
            if kind == "block":
                s, sm, units = payload
                free[sm] += units
                resident[s] -= 1
                r = running[s]
                assert r is not None
                r.outstanding -= 1
                if r.pending == 0 and r.outstanding == 0:
                    spans.append(Span(s, r.kernel.tag, r.kernel.name, r.start, t))
                    running[s] = None
                    ready_at[s] = t + launch_gap_us
        advance_streams()
        dispatch()

    stuck = [s for s in streams if idx[s] < len(program.ops[s]) or running[s]]
    if stuck:
        raise RuntimeError(f"deadlock: streams {stuck} still have work (missing event record?)")
    return Result(t, spans, dict(event_times))


def ascii_timeline(spans: list[Span], width: int = 110, t0: float | None = None, t1: float | None = None) -> str:
    """One row per stream; each kernel is drawn with the first letter of its tag."""
    t0 = min(s.start for s in spans) if t0 is None else t0
    t1 = max(s.end for s in spans) if t1 is None else t1
    scale = width / max(t1 - t0, 1e-9)
    rows: dict[str, list[str]] = {}
    for s in spans:
        if s.end < t0 or s.start > t1:
            continue
        row = rows.setdefault(s.stream, [" "] * width)
        a = max(0, int((s.start - t0) * scale))
        b = min(width, max(a + 1, int((s.end - t0) * scale)))
        for i in range(a, b):
            row[i] = (s.tag or "?")[0]
    lines = [f"{name:>9} |{''.join(row)}|" for name, row in rows.items()]
    lines.append(f"{'':>10}{t0 / 1e3:<8.2f}ms{'':>{width - 18}}{t1 / 1e3:8.2f}ms")
    return "\n".join(lines)
