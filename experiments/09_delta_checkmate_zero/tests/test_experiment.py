"""Workstation checks for the Checkmate adapter and iteration summaries."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


EXPERIMENT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXPERIMENT))
from compare import trace_metrics
from solve_checkmate import CHECKMATE_COMMIT, solve


class CheckmateTest(unittest.TestCase):
    def test_upstream_schedule_retains_expensive_block(self):
        cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
        checkout = Path(os.environ.get("CHECKMATE_ROOT", cache / "delta-checkmate-upstream"))
        profile = {
            "microbatch": 1,
            "activation_budget_bytes": 4,
            "blocks": [
                {"layer": layer, "activation_bytes": 2, "replay_ms": cost}
                for layer, cost in enumerate((5, 1, 3))
            ],
        }
        plan = solve(profile, checkout)
        self.assertEqual(plan["checkmate_commit"], CHECKMATE_COMMIT)
        self.assertEqual(plan["replay_layers"], [1])
        self.assertEqual(plan["estimated_peak_activation_bytes"], 4)
        profile["activation_budget_bytes"] = 1
        self.assertEqual(solve(profile, checkout)["status"], "infeasible")


class MetricsTest(unittest.TestCase):
    def test_partial_run_iteration_summary(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            for rank in range(2):
                path = directory / f"iterations-rank{rank:02d}.jsonl"
                with path.open("w") as log:
                    for iteration in range(1, 5 - rank):
                        start = iteration * 10**9
                        record = {
                            "iteration": iteration, "rank": rank, "world_size": 2,
                            "phase": "warmup" if iteration == 1 else "measured",
                            "warmup": iteration == 1, "loss": 1.5, "tokens_per_rank": 100,
                            "started_unix_ns": start, "ended_unix_ns": start + 10**9,
                            "started_monotonic_ns": start, "ended_monotonic_ns": start + 10**9,
                            "peak_allocated_bytes": 512, "peak_reserved_bytes": 1024,
                            "gpu_step_ms": 10 + rank,
                        }
                        log.write(json.dumps(record) + "\n")
                    log.write('{"interrupted":')
            cli = [sys.executable, str(EXPERIMENT / "summarize_iterations.py"), str(directory)]
            summary = json.loads(subprocess.check_output(cli))
            self.assertEqual(summary["iterations"], [2, 3])
            self.assertEqual(summary["tokens_per_second"], 200)
            summary = json.loads(subprocess.check_output(cli + [
                "--first-iteration", "1", "--last-iteration", "1",
            ]))
            self.assertEqual(summary["iterations"], [1])

    def test_gpu_timeline_overlap(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "trace.json"
            events = [
                {"cat": "kernel", "ph": "X", "name": name, "ts": start, "dur": duration}
                for name, start, duration in (
                    ("compute", 0, 3000), ("ncclAllReduce", 1000, 4000), ("compute", 6000, 1000)
                )
            ]
            path.write_text(json.dumps({"traceEvents": events}))
            self.assertEqual(trace_metrics(path), [1, 4, 2])


if __name__ == "__main__":
    unittest.main()
