"""Write the matched ZeRO-2 versus ZeRO-3 comparison for a pipeline run."""
import csv
import json
from pathlib import Path
import statistics
import sys


from summarize_network import write_summary


def nccl_collective_metrics(path):
    """Count named kernels and measure per-collective GPU timeline unions."""
    names = {
        "allgather": "all_gather", "reducescatter": "reduce_scatter",
        "allreduce": "all_reduce", "broadcast": "broadcast",
    }
    counts = {}
    markers = []
    for event in json.loads(path.read_text())["traceEvents"]:
        if event.get("cat") not in {"kernel", "gpu_memcpy", "gpu_memset"} or event.get("ph") != "X":
            continue
        name = event["name"].lower().replace("_", "")
        kind = "other_gpu_work"
        if "nccl" in name:
            kind = next((label for tag, label in names.items() if tag in name), "other_nccl")
            counts[kind] = counts.get(kind, 0) + 1
        markers.extend([(event["ts"], kind, 1), (event["ts"] + event["dur"], kind, -1)])

    active = dict.fromkeys((*counts, "other_gpu_work"), 0)
    durations = {kind: [0.0, 0.0] for kind in counts}
    previous = markers[0][0] if markers else 0
    for timestamp, kind, change in sorted(markers):
        for collective, duration in durations.items():
            if active[collective]:
                duration[0] += timestamp - previous
                if not active["other_gpu_work"]:
                    duration[1] += timestamp - previous
        active[kind] += change
        previous = timestamp
    return [
        (kind, counts[kind], total / 1000, exposed / 1000)
        for kind, (total, exposed) in sorted(durations.items())
    ]


def trace_metrics(path):
    if not path.is_file():
        return []
    events = json.loads(path.read_text())["traceEvents"]
    markers = []
    for event in events:
        if event.get("cat") not in {"kernel", "gpu_memcpy", "gpu_memset"} or event.get("ph") != "X":
            continue
        stream = int("nccl" in event["name"].lower())
        markers.extend([
            (event["ts"], stream, 1),
            (event["ts"] + event["dur"], stream, -1),
        ])
    if not markers:
        return []

    active = [0, 0]
    activity_us = [0.0, 0.0, 0.0]
    previous = min(marker[0] for marker in markers)
    for timestamp, stream, change in sorted(markers):
        elapsed = timestamp - previous
        if not any(active):
            activity_us[0] += elapsed
        if active[1]:
            activity_us[1] += elapsed
            if not active[0]:
                activity_us[2] += elapsed
        active[stream] += change
        previous = timestamp
    return [value / 1000 for value in activity_us]


def main(run):
    with (run / "summary.tsv").open() as handle:
        statuses = {
            row["case"]: row["status"] for row in csv.DictReader(handle, delimiter="\t")
        }
    target_path = run / "selected-target"
    target = target_path.read_text().strip() if target_path.is_file() else None

    with (run / "comparison.tsv").open("w") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow([
            "microbatch", "zero2_status", "zero3_status", "zero2_tokens_s",
            "zero3_tokens_s", "zero2_over_zero3", "zero2_peak_allocated_gib",
            "zero3_peak_allocated_gib", "zero2_saved_tensor_ops", "zero2_replay_tensor_ops",
            "checkmate_status", "checkmate_cache_gib",
            "zero2_peak_reserved_gib", "zero3_peak_reserved_gib",
            "zero2_median_rank_spread_ms", "zero3_median_rank_spread_ms",
        ])
        batches = [int(value) for value in (run / "microbatches.txt").read_text().split()]
        for batch in batches:
            names = (f"zero2-optimized-mb{batch}", f"zero3-baseline-mb{batch}")
            states = [statuses.get(name, "unrun") for name in names]
            rows = [
                json.loads((run / name / "metrics.json").read_text()) if state == "ok" else {}
                for state, name in zip(states, names)
            ]
            rates = [row.get("tokens_per_second") for row in rows]
            plan_case = f"checkmate-mb{batch}" if target is None else f"checkmate-mb{batch}-{target}"
            plan_path = run / plan_case / "plan.json"
            plan = json.loads(plan_path.read_text()) if rows[0] and plan_path.is_file() else {}
            writer.writerow([
                batch, *states, *rates,
                rates[0] / rates[1] if all(rates) else None,
                *(row["peak_allocated_bytes_per_rank"] / (1024**3) if row else None for row in rows),
                len(plan["save_keys"]) if plan.get("save_keys") is not None else None,
                len(plan["replay_keys"]) if plan.get("replay_keys") is not None else None,
                plan.get("status"),
                plan["retained_activation_bytes"] / (1024**3) if "retained_activation_bytes" in plan else None,
                *(row["peak_reserved_bytes_per_rank"] / (1024**3) if row else None for row in rows),
                *(statistics.median(row["rank_step_spread_ms"]) if row else None for row in rows),
            ])
    write_summary(run)
    trace_rows = []
    collective_rows = []
    selected = run / "selected-microbatch"
    batch = int(selected.read_text()) if selected.is_file() else None
    for name in (f"zero2-optimized-mb{batch}", f"zero3-baseline-mb{batch}") if batch else ():
        traces = sorted((run / name).glob("attempt-*/rank0-step-trace.json"))
        trace_rows.append((name, trace_metrics(traces[-1]) if traces else []))
        if traces:
            collective_rows.extend((name, *row) for row in nccl_collective_metrics(traces[-1]))
    with (run / "rank0-trace-summary.tsv").open("w") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["case", "trace_status", "gpu_idle_ms", "nccl_active_ms", "nccl_without_other_gpu_work_ms"])
        for name, metrics in trace_rows:
            writer.writerow([name, "ok" if metrics else "missing_gpu_events", *metrics])

    with (run / "rank0-nccl-collectives.tsv").open("w") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["case", "collective", "kernel_events", "active_ms", "without_non_nccl_gpu_work_ms"])
        writer.writerows(collective_rows)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
