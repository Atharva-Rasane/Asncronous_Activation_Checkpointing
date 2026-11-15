"""The stream/event model must follow CUDA's ordering rules, or the schedule tests prove nothing."""
import threading
import time

import pytest

from streams import Event, Stream


def test_launch_is_asynchronous_and_in_order():
    log = []
    with Stream("s") as s:
        for i in range(5):
            s.launch(lambda i=i: (time.sleep(0.002), log.append(i)))
        assert len(log) < 5  # the host returned before the work finished
        s.synchronize()
    assert log == [0, 1, 2, 3, 4]


def test_wait_event_orders_two_streams():
    log = []
    e = Event("e")
    with Stream("a") as a, Stream("b") as b:
        a.launch(lambda: (time.sleep(0.05), log.append("a")))
        a.record(e)
        b.wait_event(e)
        b.launch(lambda: log.append("b"))
        b.synchronize()
        a.synchronize()
    assert log == ["a", "b"]


def test_wait_on_never_recorded_event_is_noop():
    with Stream("s", timeout_s=0.5) as s:
        s.wait_event(Event("never"))
        s.launch(lambda: None)
        s.synchronize()  # would raise TimeoutError if it waited


def test_wait_captures_latest_record_at_call_time():
    """A record enqueued *after* wait_event must not be waited on (CUDA semantics)."""
    e = Event("e")
    gate = threading.Event()
    with Stream("a", timeout_s=5) as a, Stream("b", timeout_s=5) as b:
        a.record(e)                    # record #1 completes immediately
        b.wait_event(e)                # captures #1
        a.launch(lambda: gate.wait(5))  # a is now blocked...
        a.record(e)                    # ...so record #2 cannot complete yet
        done = []
        b.launch(lambda: done.append(True))
        b.synchronize()                # must not hang waiting for #2
        assert done == [True]
        gate.set()
        a.synchronize()


def test_errors_surface_on_synchronize_and_stop_later_work():
    ran = []
    with Stream("s") as s:
        s.launch(lambda: 1 / 0)
        s.launch(lambda: ran.append(True))
        with pytest.raises(ZeroDivisionError):
            s.synchronize()
    assert ran == []
