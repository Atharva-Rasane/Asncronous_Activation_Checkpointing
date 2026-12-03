"""Summarize completed iterations from a single training attempt."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import statistics


def utc_ns(value):
    timestamp = datetime.fromisoformat(value)
    if timestamp.tzinfo is None:
        raise argparse.ArgumentTypeError("timestamps must include a UTC offset or Z")
    return int(timestamp.timestamp() * 1e9)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attempt", type=Path)
    parser.add_argument("--first-iteration", type=int)
    parser.add_argument("--last-iteration", type=int)
    parser.add_argument("--since", type=utc_ns, help="first start time, ISO 8601 with offset")
    parser.add_argument("--until", type=utc_ns, help="last end time, ISO 8601 with offset")
    parser.add_argument("--include-warmup", action="store_true")
    parser.add_argument("--include-diagnostics", action="store_true")
    args = parser.parse_args()
    explicit_iterations = args.first_iteration is not None or args.last_iteration is not None
    iterations = {}
    seen_world_sizes = set()
    for path in sorted(args.attempt.glob("iterations-rank*.jsonl")):
        lines = path.read_text().splitlines(keepends=True)
        for line in lines:
            if not line.endswith("\n"):
                continue
            row = json.loads(line)
            seen_world_sizes.add(row["world_size"])
            iterations.setdefault(row["iteration"], {})[row["rank"]] = row

    if len(seen_world_sizes) != 1:
        parser.error("expected logs from one run attempt with a consistent world size")
    world = seen_world_sizes.pop()
    window = []
    for iteration, records in sorted(iterations.items()):
        if sorted(records) != list(range(world)):
            continue
        rows = list(records.values())
        if rows[0]["warmup"] and not (args.include_warmup or explicit_iterations):
            continue
        if rows[0].get("phase") in {"solver_profile", "trace"} and not (args.include_diagnostics or explicit_iterations):
            continue
        if args.first_iteration is not None and iteration < args.first_iteration:
            continue
        if args.last_iteration is not None and iteration > args.last_iteration:
            continue
        if args.since is not None and min(row["started_unix_ns"] for row in rows) < args.since:
            continue
        if args.until is not None and max(row["ended_unix_ns"] for row in rows) > args.until:
            continue
        window.append((iteration, rows))
    if not window:
        parser.error("no complete iterations match the requested window")

    # Use each rank's own clock for elapsed time across the selected window.
    # This avoids magnifying inter-node clock offset into a throughput error.
    per_rank = zip(*(sorted(rows, key=lambda row: row["rank"]) for _, rows in window))
    elapsed = max(
        (rows[-1]["ended_monotonic_ns"] - rows[0]["started_monotonic_ns"]) / 1e9
        for rows in per_rank
    )
    rows = [row for _, records in window for row in records]
    spread = [
        max(row["gpu_step_ms"] for row in records) - min(row["gpu_step_ms"] for row in records)
        for _, records in window
    ]
    total_tokens = sum(row["tokens_per_rank"] for row in rows)
    print(json.dumps({
        "iterations": [iteration for iteration, _ in window],
        "ranks": world,
        "seconds": elapsed,
        "tokens": total_tokens,
        "tokens_per_second": total_tokens / elapsed,
        "peak_allocated_bytes_per_rank": max(row["peak_allocated_bytes"] for row in rows),
        "peak_reserved_bytes_per_rank": max(row["peak_reserved_bytes"] for row in rows),
        "median_rank_step_spread_ms": statistics.median(spread),
        "mean_loss": statistics.mean(row["loss"] for row in rows),
    }, indent=2))


if __name__ == "__main__":
    main()
