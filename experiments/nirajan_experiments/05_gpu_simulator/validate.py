"""Calibrate the simulator on measured baseline forward time, then compare its predictions with the
measured base/sync/async backward times of experiments 01 and 02.

    uv run python experiments/nirajan_experiments/05_gpu_simulator/validate.py

Only ONE number per configuration is fitted: `scale`, chosen so that simulated *base forward* time
equals the measured base forward time. Base backward, sync and async times are predictions.
"""
from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from gpusim import ascii_timeline, simulate
from schedules import base_plan, even_blocks_program, plan_program, read_plan
from workload import Hardware, config, with_scale

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
LAUNCH_GAP_US = 2.0  # fixed per-kernel launch/tail overhead (not scaled)


@dataclass
class Case:
    name: str
    model: str
    tokens: int
    measured: dict  # mode -> (forward_ms, backward_ms)
    programs: Callable  # (hw, config, mode, **kw) -> Program
    source: str


def exp01_case():
    # experiments/01_native_cuda_checkpointing/results/summary.csv (d12, T=128, full replay)
    return Case("exp01 GPT-2 124M (d12), T=128", "d12", 128,
                {"base": (2.590, 6.078), "sync": (2.611, 7.457), "async": (2.549, 6.973)},
                lambda hw, c, mode, **kw: even_blocks_program(hw, c, mode, **kw),
                "01_native_cuda_checkpointing/results/summary.csv")


def exp02_case():
    d = EXP / "02_checkmate_schedule/results/context_1024_d36_early_stop"
    plans = {"base": base_plan(36), "sync": read_plan(d / "sync.plan"), "async": read_plan(d / "async.plan")}
    return Case("exp02 GPT-2 774M (d36), T=1024, Checkmate", "d36", 1024,
                {"base": (65.931, 132.828), "sync": (66.108, 159.969), "async": (66.140, 154.950)},
                lambda hw, c, mode, **kw: plan_program(hw, c, plans[mode], mode, **kw),
                "02_checkmate_schedule/results/context_1024_d36_early_stop/*/summary.csv")


def run(case: Case, hw: Hardware, mode: str, interference=0.0, **kw):
    c = config(case.model, case.tokens)
    r = simulate(case.programs(hw, c, mode, **kw), sms=hw.sms, launch_gap_us=LAUNCH_GAP_US, interference=interference)
    fwd = r.event_time("forward_ready")
    return fwd / 1e3, (r.makespan_us - fwd) / 1e3, r


def calibrate(case: Case) -> Hardware:
    """Forward time is affine in scale (scaled block times + fixed launch gaps): solve, then verify."""
    hw = Hardware()
    f1 = run(case, with_scale(hw, 1.0), "base")[0]
    f2 = run(case, with_scale(hw, 0.5), "base")[0]
    slope = (f1 - f2) / 0.5
    scale = (case.measured["base"][0] - (f1 - slope)) / slope
    hw = with_scale(hw, scale)
    assert abs(run(case, hw, "base")[0] - case.measured["base"][0]) < 1e-3 * case.measured["base"][0]
    return hw


def hidden(base, sync, asyn):
    """Fraction of the recompute cost (sync - base) that async hid."""
    return (sync - asyn) / (sync - base)


def main():
    report = {}
    for case in (exp01_case(), exp02_case()):
        hw = calibrate(case)
        sim = {m: run(case, hw, m)[:2] for m in ("base", "sync", "async")}
        mb, ms, ma = (case.measured[m][1] for m in ("base", "sync", "async"))
        sb, ss, sa = (sim[m][1] for m in ("base", "sync", "async"))
        print(f"\n## {case.name}   (fitted scale = {hw.scale:.3f})\n")
        print(f"| backward ms | measured | simulated | error |\n|---|---:|---:|---:|")
        for m, meas, s in (("base", mb, sb), ("sync", ms, ss), ("async", ma, sa)):
            print(f"| {m} | {meas:.3f} | {s:.3f} | {100 * (s - meas) / meas:+.1f}% |")
        print(f"| **recompute hidden by async** | **{100 * hidden(mb, ms, ma):.0f}%** | **{100 * hidden(sb, ss, sa):.0f}%** | |")

        sweep = {}
        print("\nWhat-if (simulated recompute hidden):")
        for label, kw in (("equal priority", {}), ("backward high priority", {"compute_priority": 1}),
                          ("recovery high priority", {"recovery_priority": 1})):
            b, s, a = (run(case, hw, m, **kw)[1] for m in ("base", "sync", "async"))
            sweep[label] = hidden(b, s, a)
            print(f"  {label:<24} {100 * sweep[label]:5.1f}%")
        for alpha in (0.1, 0.25):
            b, s, a = (run(case, hw, m, interference=alpha)[1] for m in ("base", "sync", "async"))
            sweep[f"interference {alpha}"] = hidden(b, s, a)
            print(f"  {'interference ' + str(alpha):<24} {100 * sweep[f'interference {alpha}']:5.1f}%")

        report[case.name] = dict(scale=hw.scale, source=case.source,
                                 measured_backward_ms=dict(base=mb, sync=ms, asyn=ma),
                                 simulated_backward_ms=dict(base=sb, sync=ss, asyn=sa),
                                 hidden_measured=hidden(mb, ms, ma), hidden_simulated=hidden(sb, ss, sa),
                                 what_if_hidden=sweep)

    case = exp01_case()
    hw = calibrate(case)
    _, _, r = run(case, hw, "async")
    t0 = r.event_time("forward_ready")
    print("\nexp01 async, first 1.5 ms of backward (B backward, R recompute, D head backward):")
    print(ascii_timeline(r.spans, width=110, t0=t0, t1=t0 + 1500))

    out = HERE / "results" / "validation.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(f"\nwrote {out.relative_to(EXP.parent)}")


if __name__ == "__main__":
    main()
