"""Engine tests with answers computable by hand."""
import pytest

from gpusim import Kernel, Program, simulate


def one_stream(*kernels, sms=4, **kw):
    p = Program()
    s = p.stream("a")
    p.launch_all(s, kernels)
    return simulate(p, sms=sms, **kw)


def test_waves():
    # 4 SMs, 1 block per SM: 8 blocks take 2 waves; 9 blocks take 3.
    assert one_stream(Kernel("k", 8, 1, 10.0)).makespan_us == 20.0
    assert one_stream(Kernel("k", 9, 1, 10.0)).makespan_us == 30.0


def test_residency_packs_more_blocks_per_sm():
    # 2 blocks fit per SM -> 8 blocks on 4 SMs finish in a single wave.
    assert one_stream(Kernel("k", 8, 2, 10.0)).makespan_us == 10.0


def test_same_stream_serializes_and_launch_gap_adds():
    k = Kernel("k", 2, 1, 10.0)
    assert one_stream(k, k).makespan_us == 20.0
    assert one_stream(k, k, launch_gap_us=1.0).makespan_us == 21.0


def test_two_streams_fill_idle_sms():
    # Each kernel uses half the GPU: on two streams they run side by side.
    p = Program()
    a, b = p.stream("a"), p.stream("b")
    p.launch(a, Kernel("x", 2, 1, 10.0))
    p.launch(b, Kernel("y", 2, 1, 10.0))
    assert simulate(p, sms=4).makespan_us == 10.0


def test_two_streams_gain_nothing_when_gpu_is_full():
    p = Program()
    a, b = p.stream("a"), p.stream("b")
    p.launch(a, Kernel("x", 4, 1, 10.0))
    p.launch(b, Kernel("y", 4, 1, 10.0))
    assert simulate(p, sms=4).makespan_us == 20.0


def test_event_orders_streams():
    p = Program()
    a, b = p.stream("a"), p.stream("b")
    p.launch(a, Kernel("x", 1, 1, 10.0))
    p.record(a, "e")
    p.wait(b, "e")
    p.launch(b, Kernel("y", 1, 1, 5.0))
    r = simulate(p, sms=4)
    y = next(s for s in r.spans if s.name == "y")
    assert y.start == 10.0 and r.makespan_us == 15.0


def test_wait_on_unrecorded_event_is_noop_and_missing_record_deadlocks():
    p = Program()
    b = p.stream("b")
    p.wait(b, "never")  # no record yet -> no-op
    p.launch(b, Kernel("y", 1, 1, 5.0))
    assert simulate(p).makespan_us == 5.0
    p2 = Program()
    a, b2 = p2.stream("a"), p2.stream("b")
    p2.record(a, "e")
    p2.ops[b2].append(("wait", "e", 2))  # waits for a record that never comes
    with pytest.raises(RuntimeError, match="deadlock"):
        simulate(p2)


def test_priority_stream_gets_sms_first():
    # Both kernels want the whole GPU at t=0; the high-priority one finishes first.
    p = Program()
    lo, hi = p.stream("lo", priority=0), p.stream("hi", priority=1)
    p.launch(lo, Kernel("x", 4, 1, 10.0))
    p.launch(hi, Kernel("y", 4, 1, 10.0))
    r = simulate(p, sms=4)
    assert next(s for s in r.spans if s.name == "y").end == 10.0
    assert next(s for s in r.spans if s.name == "x").end == 20.0


def test_interference_slows_corunning_blocks():
    p = Program()
    a, b = p.stream("a"), p.stream("b")
    p.launch(a, Kernel("x", 2, 1, 10.0))
    p.launch(b, Kernel("y", 2, 1, 10.0))
    # "a" dispatches first with nothing else resident; "b" sees "a" resident and runs 50% slower.
    assert simulate(p, sms=4, interference=0.5).makespan_us == 15.0
