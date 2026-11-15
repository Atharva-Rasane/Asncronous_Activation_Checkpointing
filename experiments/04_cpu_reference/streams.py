"""A small CPU model of CUDA streams and events, so async schedules can run and be tested without a GPU.

    CUDA                                 here
    ----                                 ----
    stream (in-order GPU work queue)  -> Stream: a worker thread that drains a FIFO queue
    kernel<<<..., stream>>>(...)      -> stream.launch(fn): enqueue and return immediately
    cudaEventRecord(e, s)             -> s.record(e): e completes when s reaches this point
    cudaStreamWaitEvent(s, e)         -> s.wait_event(e): later work on s waits for e's latest record
    cudaStreamSynchronize(s)          -> s.synchronize(): the host blocks until s is drained

The calling (main) thread plays the CUDA *host*: it only enqueues work. That is what makes the model
faithful. The host runs ahead of the streams, so ordering between streams comes only from events,
and a missing wait becomes a real race that tests can catch.

One CUDA rule matters most: `wait_event` waits for the record that was most recently *enqueued at
the moment wait_event is called*. A record enqueued later does not count. Waiting on an event that
was never recorded is a no-op.
"""
from __future__ import annotations

import queue
import random
import threading
import time
from dataclasses import dataclass, field

DEFAULT_TIMEOUT_S = 30.0


class Event:
    """A CUDA-style event: a counter of enqueued records and a counter of completed records."""

    def __init__(self, name: str = "") -> None:
        self.name = name
        self._cv = threading.Condition()
        self._recorded = 0   # records enqueued so far (host side)
        self._completed = 0  # highest record the stream has actually reached
        self._time = None    # host clock when the latest record completed (for elapsed_ms)

    def _new_record(self) -> int:
        with self._cv:
            self._recorded += 1
            return self._recorded

    def _complete(self, ticket: int) -> None:
        with self._cv:
            self._completed = max(self._completed, ticket)
            self._time = time.perf_counter()
            self._cv.notify_all()

    def _latest_record(self) -> int:
        with self._cv:
            return self._recorded

    def elapsed_ms(self, end: "Event") -> float:
        """Like torch.cuda.Event.elapsed_time: milliseconds from this event's completion to `end`'s."""
        return (end._time - self._time) * 1e3

    def _block_until(self, ticket: int, timeout: float) -> None:
        with self._cv:
            if not self._cv.wait_for(lambda: self._completed >= ticket, timeout):
                raise TimeoutError(f"event {self.name!r} record #{ticket} never completed (deadlock?)")


@dataclass
class Span:
    stream: str
    label: str
    start: float
    end: float


@dataclass
class Tracer:
    """Collects (stream, label, start, end) for every launched job, so timelines can be drawn."""

    spans: list[Span] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def add(self, span: Span) -> None:
        with self._lock:
            self.spans.append(span)

    def clear(self) -> None:
        with self._lock:
            self.spans.clear()


class Stream:
    """An in-order work queue executed by one worker thread.

    `jitter_s` adds a random sleep before every job. Tests use it to shake the relative timing of
    streams and expose races, much like running the same CUDA program under different loads.
    """

    def __init__(self, name: str, tracer: Tracer | None = None, jitter_s: float = 0.0, seed: int = 0,
                 timeout_s: float = DEFAULT_TIMEOUT_S) -> None:
        self.name = name
        self.tracer = tracer
        self.jitter_s = jitter_s
        self.timeout_s = timeout_s
        self._rng = random.Random(seed)
        self._queue: queue.Queue = queue.Queue()
        self._error: BaseException | None = None
        self._thread = threading.Thread(target=self._run, name=f"stream-{name}", daemon=True)
        self._thread.start()

    # -- worker side --------------------------------------------------------------------------
    def _run(self) -> None:
        while True:
            job = self._queue.get()
            try:
                if job is None:
                    return
                if self._error is None:  # after a failure, skip remaining work (like a sticky CUDA error)
                    job()
            except BaseException as error:  # noqa: BLE001 - surfaced to the host in synchronize()
                self._error = error
            finally:
                self._queue.task_done()

    # -- host side ----------------------------------------------------------------------------
    def launch(self, fn, label: str = "") -> None:
        """Enqueue `fn` (like a kernel launch). Returns immediately; the result is not available yet."""
        def job():
            if self.jitter_s:
                time.sleep(self._rng.uniform(0, self.jitter_s))
            start = time.perf_counter()
            fn()
            if self.tracer is not None:
                self.tracer.add(Span(self.name, label, start, time.perf_counter()))
        self._queue.put(job)

    def record(self, event: Event) -> None:
        ticket = event._new_record()
        self._queue.put(lambda: event._complete(ticket))

    def wait_event(self, event: Event) -> None:
        ticket = event._latest_record()  # captured NOW, at enqueue time: the CUDA rule
        if ticket:
            self._queue.put(lambda: event._block_until(ticket, self.timeout_s))

    def synchronize(self) -> None:
        self._queue.join()
        if self._error is not None:
            error, self._error = self._error, None
            raise error

    def close(self) -> None:
        self._queue.put(None)
        self._thread.join(timeout=self.timeout_s)

    def __enter__(self) -> "Stream":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
