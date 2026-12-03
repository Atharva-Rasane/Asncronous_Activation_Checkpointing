"""Verify operator-level checkpoint policy against executed CPU operations."""

from collections import Counter
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


EXPERIMENT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXPERIMENT))
HAS_TORCH = importlib.util.find_spec("torch") is not None
if HAS_TORCH:
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode

    from tensor_checkpoint import OperatorProfile, checkpoint_block

    class TwoMatmuls(torch.nn.Module):
        def __init__(self):
            super().__init__()
            generator = torch.Generator().manual_seed(7)
            self.first = torch.nn.Parameter(torch.randn(4, 5, generator=generator, dtype=torch.float64))
            self.second = torch.nn.Parameter(torch.randn(5, 6, generator=generator, dtype=torch.float64))

        def forward(self, value):
            hidden = torch.sigmoid(torch.mm(value, self.first))
            return torch.sin(torch.mm(hidden, self.second))

    class MatmulCounter(TorchDispatchMode):
        def __init__(self):
            self.calls = Counter()

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func is torch.ops.aten.mm.default:
                self.calls[tuple(tuple(value.shape) for value in args[:2])] += 1
            return func(*args, **(kwargs or {}))


@unittest.skipUnless(HAS_TORCH, "PyTorch is required for CPU checkpoint validation")
class OperatorCheckpointTest(unittest.TestCase):
    def setUp(self):
        self.layer = 0
        self.block = TwoMatmuls()
        generator = torch.Generator().manual_seed(13)
        self.value = torch.randn(3, 4, generator=generator, dtype=torch.float64, requires_grad=True)
        capture = OperatorProfile(
            self.layer, torch.device("cpu"), fixed=(self.value, list(self.block.parameters())),
        )
        output = checkpoint_block(self.block, self.layer, (self.value,), {}, profile=capture)
        self.nodes = capture.finish(output)
        matmuls = [node for node in self.nodes if node["operator"] == "aten.mm.default"]
        self.assertEqual(len(matmuls), 2)
        self.first, self.second = matmuls
        self.assertNotEqual(self.first["checkpoint_key"], self.second["checkpoint_key"])
        self.assertIsNotNone(self.first["checkpoint_key"])
        self.assertIsNotNone(self.second["checkpoint_key"])

    def assert_selective_replay(self, save_keys):
        original = self.block(self.value)
        inputs = (self.value, *self.block.parameters())
        original_gradients = torch.autograd.grad(original.square().sum(), inputs)
        # Repeat to catch occurrence counters persisting between checkpoints.
        for _ in range(2):
            optimized = checkpoint_block(self.block, self.layer, (self.value,), {}, save_keys=save_keys)
            with MatmulCounter() as counter:
                new_gradients = torch.autograd.grad(optimized.square().sum(), inputs)
            torch.testing.assert_close(original, optimized, rtol=0, atol=0)
            for expected, actual in zip(original_gradients, new_gradients):
                torch.testing.assert_close(expected, actual, rtol=0, atol=0)

            # These forward operand shapes do not occur in the gradient matmuls.
            self.assertEqual(counter.calls[((3, 4), (4, 5))], 0)
            self.assertEqual(counter.calls[((3, 5), (5, 6))], 1)

    def test_selects_individual_calls_with_the_same_operator(self):
        self.assert_selective_replay({self.first["checkpoint_key"]})

    def test_consumes_solver_plan_for_profiled_operators(self):
        cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
        checkout = Path(os.environ.get("CHECKMATE_ROOT", cache / "delta-checkmate-upstream"))
        profile = {
            "microbatch": 1,
            "activation_budget_bytes": self.first["activation_bytes"],
            "tensor_graph": {
                "nodes": [
                    # Preserve the measured byte counts and dependencies, with
                    # deterministic cost rankings for the CPU timing fixture.
                    dict(node, replay_ms=10 if node is self.first else 1)
                    for node in self.nodes
                ],
            },
        }
        with tempfile.TemporaryDirectory() as temporary:
            profile_path = Path(temporary) / "profile.json"
            plan_path = Path(temporary) / "plan.json"
            profile_path.write_text(json.dumps(profile), encoding="utf-8")
            subprocess.run(
                [
                    sys.executable, str(EXPERIMENT / "solve_checkmate.py"),
                    "--profile", str(profile_path), "--output", str(plan_path),
                    "--checkmate-root", str(checkout),
                ],
                check=True, capture_output=True, text=True,
            )
            plan = json.loads(plan_path.read_text(encoding="utf-8"))
        self.assertEqual(plan["status"], "optimal")
        self.assertEqual(plan["save_keys"], [self.first["checkpoint_key"]])
        self.assertIn(self.second["checkpoint_key"], plan["replay_keys"])
        self.assertEqual(plan["retained_activation_bytes"], profile["activation_budget_bytes"])
        self.assert_selective_replay(plan["save_keys"])

    def test_rejects_operator_missing_from_forward(self):
        with self.assertRaisesRegex(RuntimeError, "omitted planned operators"):
            checkpoint_block(
                self.block, self.layer, (self.value,), {},
                save_keys={f"{self.layer}:99:aten.mm.default"},
            )


if __name__ == "__main__":
    unittest.main()
