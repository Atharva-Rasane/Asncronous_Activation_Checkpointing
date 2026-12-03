"""Offline checks for node traffic accounting and trace attribution."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compare import nccl_collective_metrics
from summarize_network import FIELDS, rows_for_snapshot, write_summary


class NetworkSummaryTest(unittest.TestCase):
    def test_interface_deltas_include_reset_and_missing_status(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary)
            attempt = run / "zero3-baseline-mb1" / "attempt-1"
            attempt.mkdir(parents=True)
            path = attempt / "network-node-node1.json"
            path.write_text(json.dumps({
                "hostname": "node1",
                "started_monotonic_ns": 10,
                "ended_monotonic_ns": 2_000_000_010,
                "measured_steps": 10,
                "before": {
                    "hsn0": {"rx_bytes": 1, "tx_bytes": 2},
                    "reset0": {"rx_bytes": 10, "tx_bytes": 10},
                    "lost0": {"rx_bytes": 1, "tx_bytes": 2},
                },
                "after": {
                    "hsn0": {"rx_bytes": 4_000_000_001, "tx_bytes": 2_000_000_002},
                    "reset0": {"rx_bytes": 5, "tx_bytes": 11},
                },
            }))
            by_iface = {}
            for row in rows_for_snapshot(path):
                record = dict(zip(FIELDS, row))
                by_iface[record["interface"]] = record
            fabric = by_iface["hsn0"]
            self.assertEqual(fabric["case"], "zero3-baseline-mb1")
            self.assertEqual((fabric["rx_GB_s"], fabric["tx_GB_s"]), (2, 1))
            self.assertEqual(fabric["rx_bytes_per_step"], 400_000_000)
            self.assertEqual(by_iface["lost0"]["status"], "missing_snapshot")
            self.assertEqual(by_iface["reset0"]["status"], "counter_reset")
            write_summary(run)
            self.assertEqual(len((run / "network-summary.tsv").read_text().splitlines()), 4)

    def test_collective_kernels_are_counted_and_timed_separately(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "trace.json"
            events = [
                {"cat": "kernel", "ph": "X", "name": name, "ts": start, "dur": duration}
                for name, start, duration in (
                    ("ncclDevKernel_AllGather_A", 0, 1000),
                    ("ncclDevKernel_AllGather_B", 200, 700),
                    ("gemm", 500, 1000),
                    ("ncclDevKernel_ReduceScatter", 1000, 1000),
                )
            ]
            path.write_text(json.dumps({"traceEvents": events}))
            self.assertEqual(nccl_collective_metrics(path), [
                ("all_gather", 2, 1, 0.5),
                ("reduce_scatter", 1, 1, 0.5),
            ])
