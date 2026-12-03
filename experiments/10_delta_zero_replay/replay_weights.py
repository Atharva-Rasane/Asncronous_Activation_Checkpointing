"""DeepSpeed 0.17.6 bridge for asynchronous decoder replay weight groups."""
from contextlib import contextmanager
import sys

from weight_cache import WeightCache


class ReplayWeights:
    def __init__(self, coordinator, blocks, order, stream):
        self.coordinator = coordinator
        self.groups = {layer: tuple(blocks[layer].parameters()) for layer in order}
        self.by_module = {id(blocks[layer]): layer for layer in order}
        self.order = order
        self.stream = stream
        self.cache = WeightCache(self.request, self.wait, self.release)
        self.owner = object()
        self.current = None
        self.active = False
        self.started = False
        self.completed = 0

        prefix = "_PartitionedParameterCoordinator__"
        self.stream_field = prefix + "allgather_stream"
        self.registry = getattr(coordinator, prefix + "inflight_param_registry")
        self.enqueue = getattr(coordinator, prefix + "all_gather_params")
        self.evict = getattr(coordinator, prefix + "release_param")
        getattr(coordinator, self.stream_field)

        self.fetch = coordinator.fetch_sub_module
        self.release_module = coordinator.release_sub_module
        coordinator.fetch_sub_module = self.fetch_hook
        coordinator.release_sub_module = self.release_hook

    def request(self, layer):
        params = self.groups[layer]
        for param in params:
            param.ds_active_sub_modules.add(self.owner)
        stock_stream = getattr(self.coordinator, self.stream_field)
        try:
            setattr(self.coordinator, self.stream_field, self.stream)
            self.enqueue(set(params), False)
        finally:
            setattr(self.coordinator, self.stream_field, stock_stream)
        return params

    def wait(self, params):
        # Join on the consumer stream. The ordinary coordinator stream stays
        # separate so its wait_stream call cannot join later replay prefetches.
        for param in params:
            handle = self.registry.pop(param, None)
            if handle is not None:
                handle.wait()

    def release(self, layer, params):
        for param in params:
            param.ds_active_sub_modules.discard(self.owner)
            self.evict(param)

    def fetch_hook(self, module, forward):
        layer = self.by_module.get(id(module))
        if self.active and not forward and layer is not None:
            if self.current is not None:
                raise RuntimeError("Nested ZeRO-3 replay group fetch")
            if not self.started:
                self.cache.begin(self.order)
                self.started = True
            context = self.cache.use(layer)
            context.__enter__()
            self.current = context
        self.fetch(module, forward)

    def release_hook(self, module, forward=False):
        self.release_module(module, forward)
        if self.active and not forward and id(module) in self.by_module:
            context, self.current = self.current, None
            if context is None:
                raise RuntimeError("ZeRO-3 released a replay group without fetching it")
            context.__exit__(None, None, None)
            self.completed += 1

    @contextmanager
    def backward(self):
        self.active = True
        self.started = False
        self.completed = 0
        try:
            yield
            if self.completed != len(self.order) or self.current is not None:
                raise RuntimeError("ZeRO-3 did not complete the expected replay hooks")
        finally:
            failure = sys.exc_info()
            self.active = False
            if self.current is not None:
                context, self.current = self.current, None
                context.__exit__(*failure)
            self.cache.close()
