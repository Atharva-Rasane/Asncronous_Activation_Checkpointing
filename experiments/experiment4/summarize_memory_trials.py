#!/usr/bin/env python3
"""Compare matched short memory trials and mark nondominated ZeRO-2 policies."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
import io
import json
import math
import os
from pathlib import Path
import tempfile


GIB = 1024**3
MATCH_FIELDS = (
    "microbatch", "sequence_length", "world_size", "steps", "warmup",
    "model", "tokens", "parameters", "device", "attention", "loss_impl",
)


@dataclass
class Trial:
    case: str
    stage: int
    microbatch: int
    target_percent: int | None
    status: str
    steps: int | None = None
    activation_budget_bytes: int | None = None
    retained_activation_bytes: int | None = None
    peak_allocated_bytes_per_rank: int | None = None
    peak_reserved_bytes_per_rank: int | None = None
    tokens_per_second: float | None = None
    allocated_delta_bytes: int | None = None
    reserved_delta_bytes: int | None = None
    throughput_delta_tokens_per_second: float | None = None
    throughput_delta_percent: float | None = None
    pareto_frontier: bool | None = None
    note: str = ""


def load_object(path):
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path.name} must contain a JSON object")
    return value


def case_status(directory):
    try:
        case, state, exit_code = (directory / "status.tsv").read_text(encoding="utf-8").strip().split("\t")
        if case != directory.name or not state or (state == "ok" and int(exit_code) != 0):
            raise ValueError("case status and exit code disagree")
        return state
    except FileNotFoundError:
        return "pending" if directory.is_dir() else "unrun"
    except (OSError, ValueError):
        return "invalid_status"


def read_trial(directory, stage, batch, target=None):
    row = Trial(directory.name, stage, batch, target, case_status(directory))
    if row.status != "ok":
        return row, None
    try:
        metrics = load_object(directory / "metrics.json")
        if metrics["microbatch"] != batch or metrics["zero_stage"] != stage:
            raise ValueError("metrics identify a different microbatch or ZeRO stage")
        allocated = metrics["peak_allocated_bytes_per_rank"]
        reserved = metrics["peak_reserved_bytes_per_rank"]
        rate = metrics["tokens_per_second"]
        steps = metrics["steps"]
        if (
            type(allocated) is not int or type(reserved) is not int or not 0 < allocated <= reserved
            or type(rate) not in (int, float) or not math.isfinite(rate) or rate <= 0
            or type(steps) is not int or steps < 1
        ):
            raise ValueError("metrics contain invalid measured memory, throughput, or step count")
    except (OSError, KeyError, ValueError) as error:
        row.status = "invalid_metrics"
        row.note = str(error)
        return row, None
    row.steps = steps
    row.peak_allocated_bytes_per_rank = allocated
    row.peak_reserved_bytes_per_rank = reserved
    row.tokens_per_second = rate
    return row, metrics


def requested_budgets(run, batch):
    budgets = {}
    manifest = run / "solver-cases.tsv"
    if manifest.is_file():
        for line in manifest.read_text(encoding="utf-8").splitlines():
            fields = line.split("\t")
            if len(fields) == 3 and fields[0] == str(batch):
                target, budget = map(int, fields[1:])
                budgets[target] = budget
    return budgets


def discover_targets(run, batch, budgets):
    case_prefix = f"zero2-optimized-mb{batch}-target-"
    plan_prefix = f"checkmate-mb{batch}-"
    targets = set(budgets)
    for path in run.iterdir():
        if path.name.startswith(case_prefix) and path.name.endswith("-trial"):
            target = path.name.removeprefix(case_prefix).removesuffix("-trial")
        elif path.name.startswith(plan_prefix):
            target = path.name.removeprefix(plan_prefix)
        else:
            continue
        if target.isascii() and target.isdigit():
            targets.add(int(target))
    return sorted(targets, reverse=True)


def add_plan(row, directory, requested):
    row.activation_budget_bytes = requested
    path = directory / "plan.json"
    if not path.is_file():
        if row.status == "unrun":
            state = case_status(directory)
            if state not in {"unrun", "pending"}:
                row.status = f"solver_{state}"
        return
    try:
        plan = load_object(path)
        budget = plan["activation_budget_bytes"]
        retained = plan.get("retained_activation_bytes")
        if type(budget) is not int or (requested is not None and budget != requested):
            raise ValueError("plan budget differs from requested activation budget")
        if retained is not None and (type(retained) is not int or not 0 <= retained <= budget):
            raise ValueError("plan cache exceeds its activation budget")
        row.activation_budget_bytes = budget
        row.retained_activation_bytes = retained
        if row.status == "unrun" and plan["status"] == "infeasible":
            row.status = "solver_infeasible"
    except (OSError, KeyError, ValueError) as error:
        row.note = "; ".join(filter(None, (row.note, str(error))))


def summarize(run, batch, targets=None):
    budgets = requested_budgets(run, batch)
    targets = discover_targets(run, batch, budgets) if targets is None else targets
    baseline, baseline_metrics = read_trial(run / f"zero3-baseline-mb{batch}-trial", 3, batch)
    trials = []
    for target in targets:
        directory = run / f"zero2-optimized-mb{batch}-target-{target}-trial"
        row, metrics = read_trial(directory, 2, batch, target)
        add_plan(row, run / f"checkmate-mb{batch}-{target}", budgets.get(target))
        if metrics is not None and baseline_metrics is not None:
            mismatches = [field for field in MATCH_FIELDS if metrics.get(field) != baseline_metrics.get(field)]
            if mismatches:
                row.note = "; ".join(filter(None, (row.note, f"Baseline differs in {', '.join(mismatches)}")))
                row.status = "unmatched_baseline"
            else:
                row.allocated_delta_bytes = row.peak_allocated_bytes_per_rank - baseline.peak_allocated_bytes_per_rank
                row.reserved_delta_bytes = row.peak_reserved_bytes_per_rank - baseline.peak_reserved_bytes_per_rank
                row.throughput_delta_tokens_per_second = row.tokens_per_second - baseline.tokens_per_second
                row.throughput_delta_percent = 100 * row.throughput_delta_tokens_per_second / baseline.tokens_per_second
        trials.append(row)

    completed = [row for row in trials if row.status == "ok"]
    for row in completed:
        row.pareto_frontier = not any(
            other.peak_allocated_bytes_per_rank <= row.peak_allocated_bytes_per_rank
            and other.tokens_per_second >= row.tokens_per_second
            and (
                other.peak_allocated_bytes_per_rank < row.peak_allocated_bytes_per_rank
                or other.tokens_per_second > row.tokens_per_second
            )
            for other in completed
        )
    return [baseline, *trials]


def write_atomic(path, text):
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False,
    ) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(text)
            handle.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def tsv(rows):
    output = io.StringIO(newline="")
    records = [asdict(row) for row in rows]
    writer = csv.DictWriter(output, fieldnames=records[0], delimiter="\t", lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    return output.getvalue()


def markdown(rows):
    def number(value, scale=1, fmt=",.2f"):
        return format(value / scale, fmt) if value is not None else "—"

    lines = [
        f"# Memory trials at microbatch {rows[0].microbatch}",
        "",
        "Memory is the maximum across ranks during measured steps. Deltas are trial minus the short ZeRO-3 baseline.",
        "The frontier uses lower peak allocated memory and higher aggregate throughput among completed ZeRO-2 trials.",
        "",
        "| Run | Status | Steps | Cache cap GiB | Planned cache GiB | Peak allocated GiB | Δ allocated GiB | "
        "Peak reserved GiB | Δ reserved GiB | Tokens/s | Δ throughput | Frontier |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in rows:
        name = "ZeRO-3 baseline" if row.stage == 3 else f"ZeRO-2 target {row.target_percent}%"
        change = number(row.throughput_delta_percent, fmt="+.2f")
        fields = (
            name, row.status, str(row.steps or "—"), number(row.activation_budget_bytes, GIB),
            number(row.retained_activation_bytes, GIB), number(row.peak_allocated_bytes_per_rank, GIB),
            number(row.allocated_delta_bytes, GIB, "+.2f"), number(row.peak_reserved_bytes_per_rank, GIB),
            number(row.reserved_delta_bytes, GIB, "+.2f"), number(row.tokens_per_second),
            f"{change}%" if row.throughput_delta_percent is not None else change,
            "Yes" if row.pareto_frontier else "—",
        )
        lines.append("| " + " | ".join(fields) + " |")
    for row in rows:
        if row.note:
            lines.extend(("", f"- `{row.case}`  {row.note}"))
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--microbatch", type=int, required=True)
    parser.add_argument("--targets", nargs="+", type=int)
    args = parser.parse_args()
    if args.microbatch < 1 or not args.run.is_dir():
        parser.error("Provide an existing run directory and a positive microbatch")
    if args.targets and (len(args.targets) != len(set(args.targets)) or any(not 0 <= n <= 100 for n in args.targets)):
        parser.error("Targets must be unique percentages between 0 and 100")
    rows = summarize(args.run, args.microbatch, args.targets)
    write_atomic(args.run / "memory-trials.tsv", tsv(rows))
    write_atomic(args.run / "memory-trials.md", markdown(rows))


if __name__ == "__main__":
    main()
