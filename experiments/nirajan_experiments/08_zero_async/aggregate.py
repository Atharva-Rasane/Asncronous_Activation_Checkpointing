"""Combine repeated bench_zero.py jobs: mean step time per variant with a 95% confidence interval.

    uv run python experiments/nirajan_experiments/08_zero_async/aggregate.py results/delta_*/*combo*
    uv run python experiments/nirajan_experiments/08_zero_async/aggregate.py runs/*combo-r* --baseline zero3+sync

Why repeats: within one job, the 20 timed steps of a variant are very consistent (p10..p90 within ~1%), but
the same variant differs by ~1.5% between jobs (different node, GPU clocks, NCCL topology). A difference
between variants is only believable if it is larger than that job-to-job spread, so each job contributes
ONE number per variant (its median step) and the confidence interval is over jobs.

Comparisons are paired: "A vs B" is computed per job (both ran on the same node in the same job), then
averaged over jobs. Pairing removes node-to-node differences that hit A and B alike.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

# Two-sided 95% Student-t critical values, by degrees of freedom (n - 1).
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
       15: 2.131, 20: 2.086, 30: 2.042}


def t95(df: int) -> float:
    return T95.get(df) or T95[max(k for k in T95 if k <= df)]


def mean_ci(xs: list[float]) -> tuple[float, float]:
    """Mean and half-width of its 95% CI (nan half-width for a single value)."""
    m = statistics.fmean(xs)
    if len(xs) < 2:
        return m, math.nan
    return m, t95(len(xs) - 1) * statistics.stdev(xs) / math.sqrt(len(xs))


def load(run_dirs: list[Path]) -> dict[str, dict[str, dict]]:
    """{run name: {variant: summary}} for runs with a summary.json; only successful variants."""
    runs = {}
    for d in sorted(run_dirs):
        f = d / "summary.json"
        if not f.exists():
            print(f"skipping {d}: no summary.json", file=sys.stderr)
            continue
        runs[d.name] = {s["variant"]: s for s in json.loads(f.read_text()) if s.get("status") == "ok"}
    return runs


def fmt(m: float, h: float, unit: str = "") -> str:
    return f"{m:.2f}{unit}" if math.isnan(h) else f"{m:.2f} ± {h:.2f}{unit}"


def report(runs: dict, baseline: str | None, metrics: list[str]) -> str:
    variants = list(dict.fromkeys(v for r in runs.values() for v in r))
    lines = [f"{len(runs)} run(s): " + ", ".join(runs), "",
             "Mean over runs of each run's median, ± 95% CI half-width (Student t over runs).", "",
             "| variant | runs | " + " | ".join(f"{m} ms" for m in metrics) + " |",
             "|---|---:|" + "---:|" * len(metrics)]
    for v in variants:
        vals = {m: [r[v][m] for r in runs.values() if v in r] for m in metrics}
        n = len(vals[metrics[0]])
        lines.append(f"| {v} | {n} | " + " | ".join(fmt(*mean_ci(vals[m])) for m in metrics) + " |")
    if baseline:
        lines += ["", f"Paired difference in step time vs **{baseline}**, per run then averaged "
                      "(negative = faster than the baseline):", "",
                  "| variant | runs | Δ step ms | Δ step % | CI excludes 0? |", "|---|---:|---:|---:|---|"]
        for v in variants:
            pairs = [(r[v]["step_ms"], r[baseline]["step_ms"]) for r in runs.values() if v in r and baseline in r]
            if v == baseline or not pairs:
                continue
            dms = mean_ci([a - b for a, b in pairs])
            dpc = mean_ci([100 * (a - b) / b for a, b in pairs])
            sig = "-" if math.isnan(dms[1]) else ("yes" if abs(dms[0]) > dms[1] else "no")
            lines.append(f"| {v} | {len(pairs)} | {fmt(*dms)} | {fmt(*dpc, '%')} | {sig} |")
    return "\n".join(lines)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", type=Path, help="run directories of repeated jobs with the same variants")
    p.add_argument("--baseline", help="variant to compare every other variant against, e.g. zero3+sync")
    p.add_argument("--metrics", default="step_ms,backward_ms,comm_ms,recompute_ms",
                   help="summary fields to tabulate (comma list)")
    p.add_argument("--out", type=Path, help="also write the report to this markdown file")
    args = p.parse_args(argv)
    runs = load(args.runs)
    if not runs:
        print("no runs with results", file=sys.stderr)
        return 1
    text = report(runs, args.baseline, args.metrics.split(","))
    print(text)
    if args.out:
        args.out.write_text(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
