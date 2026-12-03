from pathlib import Path
from types import SimpleNamespace
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from replay_weights import ReplayWeights


class ReplayBridgeTest(unittest.TestCase):
    def test_prefetch_order_and_drain(self):
        class Param:
            def __init__(self, layer):
                self.layer = layer
                self.ds_active_sub_modules = set()

        order = (12, 27, 8, 19, 3)
        params = {layer: Param(layer) for layer in order}
        blocks = {layer: SimpleNamespace(parameters=lambda p=param: [p]) for layer, param in params.items()}
        registry = {}
        requested = []
        released = []

        def enqueue(group, forward):
            param = next(iter(group))
            requested.append(param.layer)
            registry[param] = SimpleNamespace(wait=lambda: None)

        coordinator = SimpleNamespace(fetch_sub_module=lambda module, forward: None,
                                      release_sub_module=lambda module, forward: None)
        prefix = "_PartitionedParameterCoordinator__"
        setattr(coordinator, prefix + "inflight_param_registry", registry)
        setattr(coordinator, prefix + "allgather_stream", "stock")
        setattr(coordinator, prefix + "all_gather_params", enqueue)
        setattr(coordinator, prefix + "release_param", lambda param: released.append(param.layer))
        replay = ReplayWeights(coordinator, blocks, order, "replay")
        with replay.backward():
            for index, layer in enumerate(order):
                coordinator.fetch_sub_module(blocks[layer], False)
                if index == 0:
                    self.assertEqual(requested, list(order[:4]))
                    self.assertEqual(len(registry), 3)
                coordinator.release_sub_module(blocks[layer], False)
        self.assertEqual(requested, list(order))
        self.assertEqual(released, list(order))
        self.assertEqual(replay.cache.peak_slots, 4)
        self.assertFalse(registry)
        self.assertTrue(all(not p.ds_active_sub_modules for p in params.values()))
