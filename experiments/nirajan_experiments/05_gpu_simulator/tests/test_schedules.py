"""The translated CUDA schedules run to completion and have the expected structure."""
from pathlib import Path

import pytest

from gpusim import simulate
from schedules import base_plan, even_blocks_program, plan_program, read_plan
from workload import Hardware, config

PLANS = Path(__file__).resolve().parents[2] / "02_checkmate_schedule/results/context_1024_d36_early_stop"


def backward_ms(result):
    return (result.makespan_us - result.event_time("forward_ready")) / 1e3


@pytest.mark.parametrize("model,tokens", [("d6", 128), ("d12", 256)])
def test_even_blocks_schedule(model, tokens):
    hw, c = Hardware(), config(model, tokens)
    res = {m: simulate(even_blocks_program(hw, c, m), launch_gap_us=2.0) for m in ("base", "sync", "async")}
    recoveries = {s.tag for s in res["async"].spans if s.tag.startswith("R")}
    assert recoveries == {f"R{l}" for l in range(0, c.layers, 2)}
    assert not any(s.tag.startswith("R") for s in res["base"].spans)
    assert all(s.stream == "compute" for s in res["sync"].spans)
    # Same forward everywhere; recompute costs time in sync, async recovers part of it.
    fwd = {m: r.event_time("forward_ready") for m, r in res.items()}
    assert fwd["base"] == fwd["sync"] == fwd["async"]
    assert backward_ms(res["base"]) < backward_ms(res["async"]) < backward_ms(res["sync"])


def test_checkmate_plans_replay_expected_blocks():
    hw, c = Hardware(), config("d36", 1024)
    count, tasks = read_plan(PLANS / "async.plan")
    replayed = {layer for kind, layer, _, replay in tasks if kind == "F" and replay}
    assert count == 18 and len(replayed) == 19  # 18 slots, 19 replayed blocks (experiment 02 README)
    r = simulate(plan_program(hw, c, (count, tasks), "async"), launch_gap_us=2.0)
    assert {s.tag for s in r.spans if s.stream == "recovery"} == {f"R{l}" for l in replayed}
    base = simulate(plan_program(hw, c, base_plan(36), "base"), launch_gap_us=2.0)
    assert backward_ms(base) < backward_ms(r)
