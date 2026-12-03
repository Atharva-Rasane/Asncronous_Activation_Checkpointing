"""Verify progress publication for the canonical upstream Checkmate solver."""

import json
import os
from pathlib import Path
from random import Random
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from solve_checkmate import write_plan
from solve_tensor_policy import solve_tensor_policy


CHECKOUT = Path(os.environ.get(
    "CHECKMATE_ROOT", Path.home() / ".cache" / "delta-checkmate-upstream",
))


def profile():
    nodes = []
    for index, (size, cost) in enumerate(((3, 5), (2, 3.2), (2, 3.2))):
        key = str(index)
        nodes.append({
            "id": key, "checkpoint_key": key, "layer": 0,
            "depends_on": [str(index - 1)] if index else [],
            "activation_bytes": size, "replay_ms": cost,
        })
    return {
        "microbatch": 1, "activation_budget_bytes": 4,
        "tensor_graph": {"nodes": nodes},
    }


class IncumbentTest(unittest.TestCase):
    def test_upstream_callback_improves_validated_seed(self):
        progress = []
        final = solve_tensor_policy(profile(), CHECKOUT, on_plan=progress.append)
        self.assertEqual(progress[0]["plan_source"], "validated_greedy_seed")
        self.assertEqual(progress[0]["save_keys"], ["0"])
        self.assertTrue(any(
            plan["plan_source"] == "highs" and plan["status"] == "feasible"
            and plan["save_keys"] == ["1", "2"] for plan in progress
        ))
        self.assertEqual(final["status"], "optimal")
        self.assertEqual(final["save_keys"], ["1", "2"])
        self.assertEqual(final["retained_activation_bytes"], 4)

    def test_preexisting_stop_marker_keeps_atomic_seed(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "plan.json"
            marker = Path(directory) / "stop"
            marker.touch()
            final = solve_tensor_policy(
                profile(), CHECKOUT, on_plan=lambda plan: write_plan(output, plan),
                stop_file=marker,
            )
            self.assertEqual(final["termination"], "interrupted")
            self.assertEqual(final["status"], "feasible")
            self.assertEqual(json.loads(output.read_text())["save_keys"], final["save_keys"])
            self.assertEqual({path.name for path in output.parent.iterdir()}, {"plan.json", "stop"})

    def test_timeout_keeps_a_feasible_plan(self):
        random = Random(107)
        nodes = [
            {
                "id": str(index), "checkpoint_key": str(index), "layer": 0,
                "depends_on": [str(index - 1)] if index else [],
                "activation_bytes": random.randrange(1, 25), "replay_ms": random.random(),
            }
            for index in range(40)
        ]
        candidate_profile = {
            "microbatch": 1, "activation_budget_bytes": 100,
            "tensor_graph": {"nodes": nodes},
        }
        final = solve_tensor_policy(candidate_profile, CHECKOUT, time_limit=1e-9)
        self.assertEqual(final["termination"], "time_limit")
        self.assertEqual(final["status"], "feasible")
        self.assertLessEqual(final["retained_activation_bytes"], 100)
        self.assertEqual(set(final["save_keys"] + final["replay_keys"]), {node["id"] for node in nodes})
