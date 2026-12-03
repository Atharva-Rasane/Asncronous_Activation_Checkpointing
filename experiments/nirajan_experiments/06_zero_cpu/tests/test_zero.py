"""ZeRO stages must train exactly like single-process training while holding 1/N of the state.

Each test spawns real worker processes (gloo over localhost), so it runs in a few seconds.
"""
import pytest

from launch import max_weight_diff, run_distributed
from zero import DTYPE

LAYERS, WIDTH, TOKENS, STEPS = 3, 32, 8, 3
P = LAYERS * 8 * WIDTH ** 2


@pytest.fixture(scope="module", params=[2, 3, 4], ids=lambda w: f"world{w}")
def runs(request):
    # world 3 does not divide P evenly, which exercises shard padding.
    return request.param, *run_distributed(request.param, LAYERS, WIDTH, TOKENS, STEPS)


def test_all_stages_match_single_process_training(runs):
    world, ranks, ref = runs
    assert ref["losses"][-1] < ref["losses"][0]  # it actually trains
    for stage in (0, 1, 2, 3):
        for r in range(world):
            res = ranks[r][stage]
            assert max_weight_diff(res["weights"], ref["weights"]) < 1e-12, (stage, r)
            assert res["losses"] == pytest.approx(ref["losses"], rel=1e-12)


def test_persistent_memory_follows_zero_formulas(runs):
    world, ranks, _ = runs
    b = DTYPE.itemsize
    padded = -(-8 * WIDTH ** 2 // world) * world * LAYERS  # params rounded up to a multiple of world
    shard = padded // world
    expected = {  # (params, grads, optimizer) bytes per rank
        0: (padded * b, padded * b, 2 * padded * b),
        1: (padded * b, padded * b, 2 * shard * b),
        2: (padded * b, shard * b, 2 * shard * b),
        3: (shard * b, shard * b, 2 * shard * b),
    }
    for stage, (pw, pg, po) in expected.items():
        assert ranks[0][stage]["persistent"] == {"params": pw, "grads": pg, "optimizer": po}, stage


def test_communication_volume(runs):
    _, ranks, _ = runs
    per_step_full = lambda comm, op: comm.get(op, 0) / STEPS / (P * DTYPE.itemsize)
    c = {s: ranks[0][s]["comm"] for s in (0, 1, 2, 3)}
    # Payload sizes are of the padded full tensor, so allow the small padding excess.
    assert per_step_full(c[0], "all_reduce") == pytest.approx(1.0, rel=0.01)
    for s in (1, 2):
        assert per_step_full(c[s], "reduce_scatter") == pytest.approx(1.0, rel=0.01)
        assert per_step_full(c[s], "all_gather") == pytest.approx(1.0, rel=0.01)
    assert per_step_full(c[3], "all_gather") == pytest.approx(2.0, rel=0.01)  # forward + backward
    assert per_step_full(c[3], "reduce_scatter") == pytest.approx(1.0, rel=0.01)
    assert "all_reduce" not in c[1] and "all_reduce" not in c[3]


def test_stage3_peak_is_lowest(runs):
    _, ranks, _ = runs
    peaks = [ranks[0][s]["peak"] for s in (0, 1, 2, 3)]
    assert peaks == sorted(peaks, reverse=True)
