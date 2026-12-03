"""Summarize node-interface traffic from paired network counter snapshots."""

import argparse
import csv
import json
from pathlib import Path


FIELDS = (
    "case", "attempt", "hostname", "interface", "status", "seconds",
    "rx_bytes", "tx_bytes", "rx_GB_s", "tx_GB_s",
    "measured_steps", "rx_bytes_per_step", "tx_bytes_per_step",
)


def rows_for_snapshot(path):
    data = json.loads(path.read_text())
    seconds = (data["ended_monotonic_ns"] - data["started_monotonic_ns"]) / 1e9
    prefix = (path.parent.parent.name, path.parent.name, data["hostname"])
    steps = data.get("measured_steps")
    before, after = data["before"], data["after"]
    interfaces = before.keys() | after.keys()
    if not interfaces:
        yield (*prefix, "", "missing_counters", seconds, None, None, None, None, steps, None, None)
    for interface in sorted(interfaces):
        start, end = before.get(interface), after.get(interface)
        status = "ok"
        rx, tx = None, None
        if seconds <= 0:
            status = "invalid_window"
        elif start is None or end is None:
            status = "missing_snapshot"
        else:
            rx = end["rx_bytes"] - start["rx_bytes"]
            tx = end["tx_bytes"] - start["tx_bytes"]
            if rx < 0 or tx < 0:
                status = "counter_reset"
                rx, tx = None, None
        yield (
            *prefix, interface, status, seconds, rx, tx,
            rx / seconds / 1e9 if rx is not None else None,
            tx / seconds / 1e9 if tx is not None else None,
            steps,
            rx / steps if steps and rx is not None else None,
            tx / steps if steps and tx is not None else None,
        )


def write_summary(run):
    with (run / "network-summary.tsv").open("w") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(FIELDS)
        for path in sorted(run.glob("*/attempt-*/network-node-*.json")):
            writer.writerows(rows_for_snapshot(path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    write_summary(parser.parse_args().run_directory)
