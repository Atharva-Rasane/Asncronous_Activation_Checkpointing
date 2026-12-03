"""Verify that projection preserves binding rows from the pinned Checkmate model."""

import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import cvxpy as cp


EXPERIMENT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXPERIMENT))
from solve_checkmate import load_upstream
import solve_tensor_policy as tensor_policy


CHECKOUT = Path(os.environ.get(
    "CHECKMATE_ROOT", Path.home() / ".cache" / "delta-checkmate-upstream",
))


def profile():
    return {
        "microbatch": 1,
        "activation_budget_bytes": 4,
        "tensor_graph": {
            "nodes": [
                {
                    "id": str(index), "checkpoint_key": str(index), "layer": 0,
                    "depends_on": [str(index - 1)] if index else [],
                    "activation_bytes": 2, "replay_ms": cost,
                }
                for index, cost in enumerate((5, 3, 1))
            ],
        },
    }


class ProjectionTest(unittest.TestCase):
    def test_retains_binding_inequality_and_rejects_seed_that_violates_it(self):
        graph_type, upstream = load_upstream(CHECKOUT)

        class Constrained(upstream):
            def make_constraints(self, budget):
                # Require the most expensive operator to replay. This row
                # becomes binding in the projected save variables.
                return super().make_constraints(budget) + [self.S[-1, 0] <= 0]

        canonical_policy = []
        original_project = tensor_policy.project

        def verify_against_full_model(problem, solver, saved, *args):
            constraints = [*problem.constraints, cp.sum(saved) <= 2]
            problem = cp.Problem(problem.objective, constraints)
            problem.solve(solver="SCIPY", scipy_options={"mip_rel_gap": 0.0})
            self.assertEqual(problem.status, "optimal")
            canonical_policy.extend(str(index) for index, value in enumerate(saved.value) if value > 0.5)
            return original_project(problem, solver, saved, *args)

        progress = []
        with (
            patch.object(tensor_policy, "load_upstream", return_value=(graph_type, Constrained)),
            patch.object(tensor_policy, "project", side_effect=verify_against_full_model),
        ):
            result = tensor_policy.solve_tensor_policy(profile(), CHECKOUT, on_plan=progress.append)
        self.assertEqual(result["status"], "optimal")
        self.assertEqual(result["save_keys"], ["1", "2"])
        self.assertEqual(result["save_keys"], canonical_policy)
        self.assertTrue(progress)
        self.assertTrue(all("0" not in plan["save_keys"] for plan in progress))

    def test_fails_closed_when_affine_elimination_cannot_verify_equalities(self):
        graph_type, upstream = load_upstream(CHECKOUT)

        class Constrained(upstream):
            def make_constraints(self, budget):
                return super().make_constraints(budget) + [self.S[-1, 0] == 0]

        progress = []
        with patch.object(tensor_policy, "load_upstream", return_value=(graph_type, Constrained)):
            with self.assertRaisesRegex(RuntimeError, "upstream Checkmate equalities"):
                tensor_policy.solve_tensor_policy(profile(), CHECKOUT, on_plan=progress.append)
        self.assertEqual(progress, [])
