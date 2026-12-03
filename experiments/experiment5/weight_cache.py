"""Bound the gathered and in-flight weight groups for one replay sequence."""

from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass


@dataclass
class _Slot:
    ticket: object
    ready: bool = False


class WeightCache:
    """Prefetch the next distinct groups in an identical order on every rank.

    The backend supplies request(group), wait(ticket), and release(group, ticket).
    A slot owns its ticket from request through release, including a gather in flight.
    Group keys must be hashable. The caller supplies the order of replay consumers
    and keeps each use context open until it is safe to release the weights.
    """

    def __init__(self, request, wait, release, capacity=4):
        if not 1 <= capacity <= 4:
            raise ValueError("Weight cache capacity must be between one and four groups")
        self.request = request
        self.wait = wait
        self.release = release
        self.capacity = capacity
        self._remaining = deque()
        self._slots = {}
        self._using = False
        self.peak_slots = 0

    def begin(self, order):
        """Start a sequence and submit its first distinct groups without waiting."""
        if self._remaining or self._slots or self._using:
            raise RuntimeError("The previous replay sequence is still active")
        self._remaining.extend(order)
        self.peak_slots = 0
        self._refill()

    def _wait(self, slot):
        if not slot.ready:
            self.wait(slot.ticket)
            slot.ready = True

    def _evict(self, group):
        slot = self._slots[group]
        self._wait(slot)
        self.release(group, slot.ticket)
        del self._slots[group]

    def _refill(self):
        upcoming = {}
        for group in self._remaining:
            upcoming[group] = None
            if len(upcoming) == self.capacity:
                break

        for group in tuple(self._slots):
            if group not in upcoming:
                self._evict(group)
        for group in upcoming:
            if group not in self._slots:
                self._slots[group] = _Slot(self.request(group))
                self.peak_slots = max(self.peak_slots, len(self._slots))

    @contextmanager
    def use(self, group):
        """Wait for one group, hold it through the consumer, then prefetch further."""
        if self._using:
            raise RuntimeError("A weight group is already in use")
        if not self._remaining or self._remaining[0] != group:
            expected = self._remaining[0] if self._remaining else None
            raise RuntimeError(f"Unexpected replay group {group!r}; expected {expected!r}")

        self._wait(self._slots[group])
        self._using = True
        try:
            yield
        except BaseException:
            self._using = False
            self.close()
            raise
        self._using = False
        self._remaining.popleft()
        self._refill()

    def close(self):
        """Drain outstanding requests and release their groups before a weight update."""
        if self._using:
            raise RuntimeError("Cannot close while a replay consumer is using weights")
        self._remaining.clear()
        for group in tuple(self._slots):
            self._evict(group)
