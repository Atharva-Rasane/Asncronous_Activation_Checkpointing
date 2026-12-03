"""Verify the measured-trial comparison and frontier without a GPU allocation."""

import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


EXPERIMENT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXPERIMENT))
from summarize_memory_trials import GIB, summarize


class MemoryTrialsTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.run = Path(temporary.name)

    def write_case(self, name, status="ok", **metrics):
        directory = self.run / name
        directory.mkdir()
        exit_code = 0 if status == "ok" else 1
        (directory / "status.tsv").write_text(f"{name}\t{status}\t{exit_code}\n")
        if metrics:
            (directory / "metrics.json").write_text(json.dumps(metrics))

    def write_metrics(self, target, allocated, rate, *, steps=3, reserved=None):
        name = "zero3-baseline-mb3-trial" if target is None else f"zero2-optimized-mb3-target-{target}-trial"
        self.write_case(
            name, zero_stage=3 if target is None else 2, microbatch=3,
            steps=steps, warmup=2, sequence_length=4096, world_size=16,
            peak_allocated_bytes_per_rank=allocated * GIB, tokens_per_second=rate,
            peak_reserved_bytes_per_rank=(reserved if reserved is not None else allocated + 1) * GIB,
        )

    def test_builds_report_and_keeps_failures_without_selecting(self):
        (self.run / "solver-cases.tsv").write_text(
            "3\t100\t8000\n3\t75\t6000\n3\t50\t4000\n3\t25\t2000\n3\t0\t0\n1\t42\t7000\n"
        )
        self.write_metrics(None, 38, 1000, reserved=44)
        self.write_metrics(100, 34, 1200, reserved=40)
        self.write_metrics(75, 35, 1150)
        self.write_metrics(50, 29, 1000)
        self.write_case("zero2-optimized-mb3-target-25-trial", "oom")
        directory = self.run / "checkmate-mb3-100"
        directory.mkdir()
        (directory / "plan.json").write_text(json.dumps({
            "status": "optimal", "activation_budget_bytes": 8000, "retained_activation_bytes": 7900,
        }))
        self.write_case("checkmate-mb3-0", "infeasible")

        subprocess.run(
            [sys.executable, str(EXPERIMENT / "summarize_memory_trials.py"), str(self.run), "--microbatch", "3"],
            check=True,
        )
        with (self.run / "memory-trials.tsv").open() as stream:
            rows = {row["target_percent"]: row for row in csv.DictReader(stream, delimiter="\t")}
        self.assertEqual(list(rows), ["", "100", "75", "50", "25", "0"])
        self.assertEqual(rows["100"]["allocated_delta_bytes"], str(-4 * GIB))
        self.assertEqual(rows["100"]["reserved_delta_bytes"], str(-4 * GIB))
        self.assertEqual(float(rows["100"]["throughput_delta_percent"]), 20)
        self.assertEqual(rows["100"]["retained_activation_bytes"], "7900")
        self.assertEqual([key for key, row in rows.items() if row["pareto_frontier"] == "True"], ["100", "50"])
        self.assertEqual(rows["25"]["status"], "oom")
        self.assertEqual(rows["0"]["status"], "solver_infeasible")
        self.assertFalse((self.run / "choice").exists())
        self.assertIn("20.00%", (self.run / "memory-trials.md").read_text())

    def test_unmatched_and_invalid_metrics_are_excluded(self):
        self.write_metrics(None, 38, 1000)
        self.write_metrics(100, 35, 1300, steps=4)
        self.write_metrics(75, 36, 1100, reserved=35)
        rows = summarize(self.run, 3)
        self.assertEqual([row.status for row in rows], ["ok", "unmatched_baseline", "invalid_metrics"])
        self.assertIn("steps", rows[1].note)
        self.assertIsNone(rows[1].allocated_delta_bytes)
        self.assertIsNone(rows[1].pareto_frontier)
        self.assertIsNone(rows[2].pareto_frontier)

    def test_unavailable_baseline_retains_trial_measurements_without_deltas(self):
        self.write_case("zero3-baseline-mb3-trial", "oom")
        self.write_metrics(50, 32, 800)
        baseline, optimized = summarize(self.run, 3, [50])
        self.assertEqual(baseline.status, "oom")
        self.assertEqual(optimized.peak_allocated_bytes_per_rank, 32 * GIB)
        self.assertIsNone(optimized.allocated_delta_bytes)
        self.assertIsNone(optimized.throughput_delta_percent)
        self.assertTrue(optimized.pareto_frontier)
