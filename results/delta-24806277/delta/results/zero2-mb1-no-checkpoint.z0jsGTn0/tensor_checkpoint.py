"""Profile and apply the subset of Checkmate decisions expressible by SAC."""
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from time import perf_counter_ns
from weakref import ref

import torch
from torch.multiprocessing.reductions import StorageWeakRef
from torch.utils._pytree import tree_leaves
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.checkpoint import (
    SAC_IGNORED_OPS,
    CheckpointPolicy,
    checkpoint,
    create_selective_checkpoint_contexts,
    set_checkpoint_early_stop,
)


def tensors(value):
    return [leaf for leaf in tree_leaves(value) if isinstance(leaf, torch.Tensor)]


def storage_map(value, device_type):
    result = {}
    for tensor in tensors(value):
        if tensor.device.type == device_type and tensor.layout == torch.strided:
            storage = tensor.untyped_storage()
            if storage.nbytes():
                result[storage._cdata] = storage
    return result


def cacheable_operator(op):
    schema = getattr(op, "_schema", None)
    if schema is None or op in SAC_IGNORED_OPS or schema.is_mutable:
        return False
    if not schema.returns or any(result.alias_info is not None for result in schema.returns):
        return False
    if torch.Tag.nondeterministic_seeded in op.tags:
        return False
    # Factories with unspecified values need to be initialized again during replay.
    return not schema.name.split("::")[-1].startswith(("empty", "new_empty"))


def op_key(layer, index, op):
    return f"{layer}:{index}:{op}"


def fused_operator(op):
    name = str(op)
    return not name.startswith("aten.") or "attention" in name


@dataclass
class Candidate:
    key: str
    operator: str
    parents: frozenset
    storages: dict
    milliseconds: float
    opaque_fused: bool


class OperatorProfile(TorchDispatchMode):
    """Observe forward dispatch without retaining live activation tensors."""

    def __init__(self, layer, device, fixed=()):
        super().__init__()
        self.layer = layer
        self.device = torch.device(device)
        self.index = 0
        self.candidates = {}
        self.tensor_sources = {}
        self.storage_sources = {}
        self.unsafe = set()
        self.fixed = set(storage_map(fixed, self.device.type))

    def sources(self, inputs, storages):
        ancestors = set()
        for tensor in inputs:
            entry = self.tensor_sources.get(tensor._cdata)
            if entry is not None and entry[0]() is tensor:
                ancestors.update(entry[1])
            elif tensor.layout == torch.strided and tensor.device.type == self.device.type:
                storage = tensor.untyped_storage()
                source = self.storage_sources.get(storage._cdata)
                if source is not None:
                    ancestors.update(source[1])
        return frozenset(ancestors)

    def __torch_dispatch__(self, op, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        eligible = cacheable_operator(op)
        key = None
        if eligible:
            key = op_key(self.layer, self.index, op)
            self.index += 1
        inputs = tensors((args, kwargs))
        input_storage = storage_map(inputs, self.device.type)
        parents = self.sources(inputs, input_storage)
        schema = getattr(op, "_schema", None)
        if schema is not None and schema.is_mutable:
            for pointer in input_storage:
                source = self.storage_sources.get(pointer)
                if source is not None:
                    self.unsafe.update(source[1])

        if eligible and self.device.type == "cuda":
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
        else:
            start = perf_counter_ns()
        output = op(*args, **kwargs)
        if eligible and self.device.type == "cuda":
            end.record()
            milliseconds = (start, end)
        else:
            milliseconds = (perf_counter_ns() - start) / 1e6

        output_storage = storage_map(output, self.device.type)
        sources = parents
        if eligible and output_storage and not (set(output_storage) & (set(input_storage) | self.fixed)):
            self.candidates[key] = Candidate(
                key, str(op), parents,
                {pointer: storage.nbytes() for pointer, storage in output_storage.items()},
                milliseconds, fused_operator(op),
            )
            sources = frozenset((key,))
        for tensor in tensors(output):
            self.tensor_sources[tensor._cdata] = (ref(tensor), sources)
        for pointer, storage in output_storage.items():
            if pointer not in self.storage_sources:
                self.storage_sources[pointer] = (StorageWeakRef(storage), sources)
        return output

    def finish(self, output):
        """Return dependency and timing rows for the storage-owning candidates."""
        boundary = set(storage_map(output, self.device.type))
        eligible = {
            key for key, node in self.candidates.items()
            if key not in self.unsafe and not (boundary & node.storages.keys())
        }
        if self.device.type == "cuda":
            torch.cuda.current_stream(self.device).synchronize()
        ancestry = {}
        rows = []
        for key, node in self.candidates.items():
            parents = set().union(*(ancestry[parent] for parent in node.parents))
            ancestry[key] = {key} if key in eligible else parents
            if key not in eligible:
                continue
            elapsed = node.milliseconds
            if self.device.type == "cuda":
                elapsed = elapsed[0].elapsed_time(elapsed[1])
            rows.append({
                "id": key,
                "checkpoint_key": key,
                "operator": node.operator,
                "layer": self.layer,
                "depends_on": sorted(parents),
                "activation_bytes": sum(node.storages.values()),
                "replay_ms": elapsed,
                "opaque_fused": node.opaque_fused,
            })
        return rows


def selective_contexts(layer, save_keys):
    """Cache selected dispatch outputs and require every planned save to occur."""
    save_keys = frozenset(save_keys)
    positions = {False: 0, True: 0}
    seen = {False: set(), True: set()}

    def policy(ctx, op, *args, **kwargs):
        replay = ctx.is_recompute
        if cacheable_operator(op):
            key = op_key(layer, positions[replay], op)
            positions[replay] += 1
            if key in save_keys:
                seen[replay].add(key)
                return CheckpointPolicy.MUST_SAVE
        return CheckpointPolicy.PREFER_RECOMPUTE

    @contextmanager
    def verify(mode, replay):
        with mode:
            yield
        missing = save_keys - seen[replay]
        if missing:
            direction = "recompute" if replay else "forward"
            raise RuntimeError(f"SAC layer {layer} {direction} omitted planned operators: {sorted(missing)}")

    forward, recompute = create_selective_checkpoint_contexts(policy)
    return verify(forward, False), verify(recompute, True)


def checkpoint_block(forward, layer, args, kwargs, *, save_keys=(), profile=None):
    """Run a resident-boundary block with synchronous operator rematerialization."""
    if profile is not None:
        def context_fn():
            return profile, nullcontext()
    elif save_keys:
        def context_fn():
            return selective_contexts(layer, save_keys)
    else:
        def context_fn():
            return nullcontext(), nullcontext()

    with set_checkpoint_early_stop(False):
        return checkpoint(forward, *args, use_reentrant=False, context_fn=context_fn, **kwargs)
