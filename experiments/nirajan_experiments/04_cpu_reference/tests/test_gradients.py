"""Correctness of the three schedules.

1. The hand-written backward matches torch.autograd (an independent reference, in float64).
2. sync and async give bit-identical loss and gradients to the baseline, also under random timing jitter.
3. Gradient buffers are fully overwritten (review finding #1: stale gradients can hide skipped work).
4. Negative control: an async schedule with the `consumed` wait removed must be caught.
"""
import pytest
import torch

from model import autograd_reference, init_params
from runner import Runner


def make(layers=6, width=32, tokens=16, seed=0, dtype=torch.float64):
    params = init_params(layers, width, seed=seed, dtype=dtype)
    inp = torch.randn(tokens, width, generator=torch.Generator().manual_seed(seed + 100), dtype=dtype)
    return params, inp


def run(mode, params, inp, **kw):
    r = Runner(mode, params, inp.shape[0], **kw)
    try:
        res = r.step(inp)
        return res.loss, [(a.clone(), b.clone()) for a, b in res.grads], r.activation_bytes()
    finally:
        r.close()


def assert_bitwise_equal(grads_a, grads_b):
    for l, ((a1, a2), (b1, b2)) in enumerate(zip(grads_a, grads_b)):
        assert torch.equal(a1, b1) and torch.equal(a2, b2), f"block {l} gradients differ"


@pytest.mark.parametrize("layers", [1, 2, 5, 6])
def test_manual_backward_matches_autograd(layers):
    params, inp = make(layers=layers)
    loss, grads, _ = run("base", params, inp)
    ref_loss, ref_grads = autograd_reference(params, inp)
    assert loss == pytest.approx(ref_loss.item(), rel=1e-12)
    for (g1, g2), (r1, r2) in zip(grads, ref_grads):
        torch.testing.assert_close(g1, r1, rtol=1e-10, atol=1e-12)
        torch.testing.assert_close(g2, r2, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("layers,checkpoint,slots", [
    (6, "even", None), (5, "even", None), (8, [0, 1, 2, 5, 6], None), (8, "even", 3), (4, [3], None),
])
def test_checkpointed_schedules_are_bitwise_identical(mode, layers, checkpoint, slots):
    params, inp = make(layers=layers, dtype=torch.float32)
    base_loss, base_grads, _ = run("base", params, inp)
    loss, grads, _ = run(mode, params, inp, checkpoint=checkpoint, slots=slots)
    assert loss == base_loss
    assert_bitwise_equal(grads, base_grads)


def test_async_survives_random_timing():
    """Random sleeps on both streams explore many interleavings; results must never change."""
    params, inp = make(layers=8, dtype=torch.float32)
    _, base_grads, _ = run("base", params, inp)
    for trial in range(15):
        _, grads, _ = run("async", params, inp, jitter_s=0.002, seed=trial)
        assert_bitwise_equal(grads, base_grads)


@pytest.mark.parametrize("mode", ["base", "sync", "async"])
def test_gradients_fully_overwritten(mode):
    params, inp = make(layers=5)
    r = Runner(mode, params, inp.shape[0])
    try:
        for g1, g2 in r.grads:
            g1.fill_(float("nan")); g2.fill_(float("nan"))
        res = r.step(inp)
        for l, (g1, g2) in enumerate(res.grads):
            assert torch.isfinite(g1).all() and torch.isfinite(g2).all(), f"block {l} gradient never written"
    finally:
        r.close()


def test_negative_control_missing_consumed_wait_is_detected():
    """Remove the `consumed` wait: recovery may overwrite a slot that backward has not read yet.
    A test suite that cannot catch this planted bug would prove nothing about the real schedule."""
    params, inp = make(layers=10, dtype=torch.float32)
    _, base_grads, _ = run("base", params, inp)
    caught = 0
    for trial in range(8):
        r = Runner("async", params, inp.shape[0], unsafe_skip_consumed_wait=True, seed=trial)
        # Slow down only the compute stream, so recovery races ahead (as when backward is the bottleneck).
        r.compute.jitter_s = 0.003
        try:
            grads = r.step(inp).grads
            caught += any(not (torch.equal(a1, b1) and torch.equal(a2, b2))
                          for (a1, a2), (b1, b2) in zip(grads, base_grads))
        finally:
            r.close()
    assert caught > 0, "the planted race was never detected; the tests are too weak"


def test_memory_accounting():
    """sync needs 1 slot and async 2. Each slot is one block's (u, h), so async costs one extra block."""
    params, inp = make(layers=8, width=32, tokens=16)
    block = 2 * 16 * 4 * 32 * 8  # (u + h) x T x 4C x 8 bytes (float64)
    assert run("base", params, inp)[2] == 8 * block
    assert run("sync", params, inp)[2] == (4 + 1) * block   # 4 retained odd blocks + 1 slot
    assert run("async", params, inp)[2] == (4 + 2) * block  # 4 retained odd blocks + 2 slots
