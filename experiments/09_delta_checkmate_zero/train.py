"""Profile and compare synchronous Qwen3 rematerialization on Delta."""
import argparse
from datetime import datetime, timezone
from functools import wraps
import json
import os
import socket
import subprocess
from pathlib import Path
import time

import deepspeed
import numpy as np
import torch
import torch.distributed as dist
from transformers import AutoModelForCausalLM

from tensor_checkpoint import OperatorProfile, checkpoint_block


GIB = 1024**3


def install_checkpoint(block, layer, profiles, save_keys):
    original = block.forward

    @wraps(original)
    def forward(*args, **kwargs):
        capture = None
        if profiles is not None and profiles["enabled"]:
            capture = OperatorProfile(
                layer, torch.device("cuda", torch.cuda.current_device()),
                fixed=(args, kwargs, list(block.parameters()), list(block.buffers())),
            )
        output = checkpoint_block(
            original, layer, args, kwargs, save_keys=save_keys, profile=capture,
        )
        if capture is not None:
            profiles["blocks"][layer].append(capture.finish(output))
        return output

    block.forward = forward


def aggregate_operator_profiles(gathered):
    """Check graph identity across ranks and samples, then combine measurements."""
    rows = []
    for layer, samples in enumerate(gathered[0]):
        reference = samples[0]

        def structure(node):
            return {key: value for key, value in node.items() if key not in ("activation_bytes", "replay_ms")}

        structural_rows = [structure(node) for node in reference]
        all_samples = [sample for rank in gathered for sample in rank[layer]]
        if any([structure(node) for node in sample] != structural_rows for sample in all_samples):
            raise RuntimeError(f"Tensor dispatch graph differs across ranks or samples in layer {layer}")
        for index, node in enumerate(reference):
            sizes = [sample[index]["activation_bytes"] for sample in all_samples]
            times = [sample[index]["replay_ms"] for sample in all_samples]
            rows.append({
                **node,
                "activation_bytes": max(sizes),
                "replay_ms": float(np.median(times)),
            })
    if not rows:
        raise RuntimeError("Profiling captured no eligible activation tensors")
    return rows


def use_fused_loss(model):
    # Keep the projection inside lm_head.__call__ so ZeRO-3 can manage the
    # tied parameter with its ordinary module hooks.
    from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss

    fused_ce = LigerFusedLinearCrossEntropyLoss()
    head = model.lm_head
    decoder = model.model

    def head_forward(hidden, labels):
        return fused_ce(head.weight, hidden, labels)

    def model_forward(tokens):
        hidden = decoder(input_ids=tokens, use_cache=False).last_hidden_state
        labels = torch.nn.functional.pad(tokens, (0, 1), value=-100)[..., 1:]
        return head(hidden.flatten(0, 1), labels.reshape(-1))

    head.forward = head_forward
    model.forward = model_forward


def reduce_max(values, device):
    tensor = torch.tensor(values, dtype=torch.float64, device=device)
    dist.all_reduce(tensor, op=dist.ReduceOp.MAX)
    return tensor.tolist()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def measure_trace(step, index, rank, directory):
    """Capture a diagnostic step on rank zero outside the throughput window."""
    profiler = None
    if rank == 0:
        try:
            profiler = torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            )
            profiler.start()
        except RuntimeError as error:
            print(f"GPU trace initialization failed: {error}", flush=True)
            profiler = None
    step(index)
    torch.cuda.synchronize()
    if profiler is not None:
        try:
            profiler.stop()
            profiler.export_chrome_trace(str(directory / "rank0-step-trace.json"))
        except RuntimeError as error:
            print(f"GPU trace export failed: {error}", flush=True)


def network_snapshot():
    """Read host network counters and any exposed Slingshot NIC counters."""
    counters = {}
    try:
        rows = Path("/proc/net/dev").read_text().splitlines()[2:]
        for row in rows:
            name, values = row.split(":", 1)
            fields = values.split()
            name = name.strip()
            if name != "lo":
                counters[name] = {"rx_bytes": int(fields[0]), "tx_bytes": int(fields[8])}
    except (OSError, ValueError, IndexError) as error:
        print(f"Network counters unavailable: {error}", flush=True)
    for telemetry in Path("/sys/class/cxi").glob("*/device/telemetry"):
        try:
            counters[f"cxi:{telemetry.parent.parent.name}"] = {
                f"{direction}_bytes": int(
                    (telemetry / f"hni_sts_{direction}_ok_octets").read_text().split("@", 1)[0]
                )
                for direction in ("rx", "tx")
            }
        except (OSError, ValueError) as error:
            print(f"Slingshot counters unavailable at {telemetry}: {error}", flush=True)
    return counters


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=int, choices=(2, 3), required=True)
    parser.add_argument("--mode", choices=("profile", "baseline", "optimized"), required=True)
    parser.add_argument("--microbatch", type=int, required=True)
    for name in ("model", "tokens", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--schedule", type=Path)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--profile-samples", type=int, default=3)
    parser.add_argument("--sequence-length", type=int, default=4096)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--memory-margin-gib", type=float, default=2)
    args = parser.parse_args()
    if min(args.steps, args.warmup, args.microbatch, args.profile_samples) < 1 or args.sequence_length < 2:
        parser.error("steps, warmup and microbatch must be positive, and sequence length at least two")
    if not (0 < args.learning_rate < float("inf") and 0 <= args.memory_margin_gib < float("inf")):
        parser.error("learning rate must be positive and the GPU memory margin nonnegative")
    if (args.stage == 3) != (args.mode == "baseline"):
        parser.error("baseline uses ZeRO-3 and profile/optimized use ZeRO-2")
    if (args.schedule is not None) != (args.mode == "optimized"):
        parser.error("a schedule is required for optimized mode")
    tokens = np.load(args.tokens, mmap_mode="r", allow_pickle=False)
    seq = args.sequence_length
    diagnostic_steps = args.profile_samples if args.mode == "profile" else 0
    required = (args.steps + args.warmup + diagnostic_steps) * 16 * args.microbatch * seq
    if tokens.ndim != 1 or tokens.dtype.kind not in "iu" or tokens.size < required:
        raise ValueError(f"Expected a flat integer token array with at least {required:,} tokens")

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    deepspeed.init_distributed(dist_backend="nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    if world != 16:
        raise RuntimeError(f"Expected 16 data-parallel ranks, got {world}")
    torch.manual_seed(42)
    load_options = {}
    if os.environ.get("CHECKMATE_DISABLE_MODEL_MMAP") == "1":
        load_options["disable_mmap"] = True
    if rank == 0:
        print("Loading model weights", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, local_files_only=True,
        attn_implementation=os.environ.get("CHECKMATE_ATTENTION", "flash_attention_2"),
        **load_options,
    )
    if rank == 0:
        print(f"Model weights loaded on {next(model.parameters()).device}", flush=True)
    attention = model.config._attn_implementation
    if "flash_attention_2" not in attention and "flash-attn2" not in attention:
        raise RuntimeError(f"Expected FlashAttention-2, got {attention}")
    parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if any(not p.requires_grad for p in model.parameters()):
        raise RuntimeError("The benchmark requires all model parameters to be trainable")
    use_fused_loss(model)

    blocks = model.model.layers
    profiles = {"enabled": False, "blocks": [[] for _ in blocks]} if args.mode == "profile" else None
    save_keys = set()
    replay_keys = set()
    plan = None
    if args.mode == "optimized":
        plan = json.loads(args.schedule.read_text())
        if plan["status"] not in {"optimal", "feasible"} or plan["microbatch"] != args.microbatch:
            raise ValueError("Checkmate plan must be feasible and match this microbatch")
        if plan.get("policy_kind") != "pytorch_selective_checkpoint":
            raise ValueError("Expected a tensor-level Checkmate policy")
        if not 0 <= plan["retained_activation_bytes"] <= plan["activation_budget_bytes"]:
            raise ValueError("Checkmate policy exceeds the activation cache budget")
        if "save_keys" not in plan or "replay_keys" not in plan:
            raise ValueError("Expected tensor-level Checkmate save and replay decisions")
        save_keys = set(plan["save_keys"])
        replay_keys = set(plan["replay_keys"])
        if save_keys & replay_keys or len(save_keys) != len(plan["save_keys"]) or len(replay_keys) != len(plan["replay_keys"]):
            raise ValueError("Tensor-level Checkmate decisions must have unique, disjoint operator keys")

    saves_by_layer = [[] for _ in blocks]
    replay_layers = set()
    for key in save_keys | replay_keys:
        layer_text, index, operator = key.split(":", 2)
        layer = int(layer_text)
        if layer not in range(len(blocks)) or not index.isdigit() or not operator:
            raise ValueError(f"Invalid tensor checkpoint key: {key}")
        if key in save_keys:
            saves_by_layer[layer].append(key)
        else:
            replay_layers.add(layer)

    if args.mode != "baseline":
        for layer, block in enumerate(blocks):
            install_checkpoint(block, layer, profiles, saves_by_layer[layer])

    config = {
        "train_micro_batch_size_per_gpu": args.microbatch,
        "gradient_accumulation_steps": 1,
        "bf16": {"enabled": True},
        "optimizer": {
            "type": "AdamW",
            "params": {"lr": args.learning_rate, "torch_adam": True, "fused": False},
        },
        "zero_optimization": {"stage": args.stage},
        "steps_per_print": 1000000,
    }
    import faulthandler

    print(f"Rank {rank}: entering DeepSpeed initialization", flush=True)
    faulthandler.dump_traceback_later(50)
    try:
        engine, _, _, _ = deepspeed.initialize(model=model, config=config)
    finally:
        faulthandler.cancel_dump_traceback_later()
    print(f"Rank {rank}: DeepSpeed initialization finished", flush=True)
    engine.train()

    def step(index, events=None):
        count = args.microbatch * seq
        start = (index * world + rank) * count
        data = np.array(tokens[start:start + count], dtype=np.int64)
        batch = torch.from_numpy(data).view(args.microbatch, seq).to(engine.device)
        loss = engine(batch)
        if events:
            events[1].record()
        engine.backward(loss)
        if events:
            events[2].record()
        engine.step()
        return loss.detach().float()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    event_names = ("input_and_forward", "backward", "optimizer")
    iteration_log = args.output.parent / f"iterations-rank{rank:02d}.jsonl"

    def record_step(index, phase, log, token_index=None):
        torch.cuda.reset_peak_memory_stats()
        events = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
        start_ns = time.time_ns()
        started = time.perf_counter_ns()
        events[0].record()
        loss = step(index if token_index is None else token_index, events)
        events[3].record()
        torch.cuda.synchronize()
        ended = time.perf_counter_ns()
        end_ns = time.time_ns()
        record = {
            "iteration": index + 1,
            "warmup": phase == "warmup",
            "phase": phase,
            "started_utc": datetime.fromtimestamp(start_ns / 1e9, timezone.utc).isoformat(),
            "ended_utc": datetime.fromtimestamp(end_ns / 1e9, timezone.utc).isoformat(),
            "started_unix_ns": start_ns,
            "ended_unix_ns": end_ns,
            "started_monotonic_ns": started,
            "ended_monotonic_ns": ended,
            "seconds": (ended - started) / 1e9,
            "gpu_step_ms": events[0].elapsed_time(events[-1]),
            "phase_ms": {
                name: events[i].elapsed_time(events[i + 1])
                for i, name in enumerate(event_names)
            },
            "loss": loss.item(),
            "rank": rank,
            "world_size": world,
            "tokens_per_rank": args.microbatch * seq,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        }
        log.write(json.dumps(record) + "\n")
        return record

    measured = []
    capture_network = os.environ.get("CHECKMATE_NETWORK") == "1" and os.environ.get("LOCAL_RANK") == "0"
    if capture_network:
        try:
            topology = subprocess.run(
                ["nvidia-smi", "topo", "-m"], capture_output=True, text=True, timeout=5,
            )
            (args.output.parent / f"network-topology-{socket.gethostname()}.txt").write_text(
                topology.stdout + topology.stderr
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            print(f"GPU/NIC topology unavailable: {error}", flush=True)
    network_before = {}
    network_start_ns = 0
    with iteration_log.open("x", buffering=1) as log:
        for index in range(args.warmup + args.steps):
            if index == args.warmup:
                if capture_network:
                    network_before = network_snapshot()
                    network_start_ns = time.perf_counter_ns()
                dist.barrier()
                measured_start = time.perf_counter()
            phase = "warmup" if index < args.warmup else "measured"
            record = record_step(index, phase, log)
            if phase == "measured":
                measured.append(record)
                elapsed = time.perf_counter() - measured_start
    if capture_network:
        network_end_ns = time.perf_counter_ns()
        network_after = network_snapshot()
        hostname = socket.gethostname()
        try:
            write_json(args.output.parent / f"network-node-{hostname}.json", {
                "hostname": hostname,
                "started_monotonic_ns": network_start_ns,
                "ended_monotonic_ns": network_end_ns,
                "measured_steps": args.steps,
                "before": network_before,
                "after": network_after,
            })
        except OSError as error:
            print(f"Could not save network counters: {error}", flush=True)
    free, total = torch.cuda.mem_get_info()
    external = max(0, total - free - torch.cuda.memory_reserved())
    peak_alloc = max(row["peak_allocated_bytes"] for row in measured)
    peak_reserve = max(row["peak_reserved_bytes"] for row in measured)
    memory_headroom = max(0, total - external - peak_alloc - int(args.memory_margin_gib * GIB))
    headroom = torch.tensor(memory_headroom, dtype=torch.int64, device=engine.device)
    dist.all_reduce(headroom, op=dist.ReduceOp.MIN)

    elapsed, allocated, reserved, external = reduce_max(
        [elapsed, peak_alloc, peak_reserve, external], engine.device,
    )
    step_ms = [row["gpu_step_ms"] for row in measured]
    max_step_ms = reduce_max(step_ms, engine.device)
    min_step_ms = [-value for value in reduce_max([-value for value in step_ms], engine.device)]
    phase_ms = {
        name: reduce_max(
            [row["phase_ms"][name] for row in measured],
            engine.device,
        )
        for name in event_names
    }
    loss = torch.tensor([row["loss"] for row in measured], dtype=torch.float64, device=engine.device)
    dist.all_reduce(loss)
    if not torch.isfinite(loss).all().item():
        raise RuntimeError("Non-finite measured loss")

    profile_rows = None
    if profiles is not None:
        profiles["enabled"] = True
        first_sample = args.warmup + args.steps
        with iteration_log.open("a", buffering=1) as log:
            for sample in range(first_sample, first_sample + args.profile_samples):
                record_step(sample, "solver_profile", log)
        profiles["enabled"] = False
        gathered = [None] * world if rank == 0 else None
        dist.gather_object(profiles["blocks"], gathered, dst=0)
        if rank == 0:
            profile_rows = aggregate_operator_profiles(gathered)

    if rank == 0:
        result = {
            "mode": args.mode, "zero_stage": engine.zero_optimization_stage(),
            "microbatch": args.microbatch, "sequence_length": seq, "world_size": world,
            "model": str(args.model), "tokens": str(args.tokens), "parameters": parameters,
            "attention": attention, "loss_impl": "liger_fused_linear_cross_entropy",
            "replay_layers": sorted(replay_layers), "steps": args.steps, "warmup": args.warmup,
            "saved_operator_count": len(save_keys),
            "replayed_candidate_count": len(replay_keys),
            "checkmate_plan_status": plan["status"] if plan else None,
            "checkmate_retained_activation_bytes": plan["retained_activation_bytes"] if plan else None,
            "checkpoint_granularity": "operator_output" if args.mode != "baseline" else "disabled",
            "seconds": elapsed, "tokens_per_second": world * args.microbatch * seq * args.steps / elapsed,
            "peak_allocated_bytes_per_rank": int(allocated),
            "peak_reserved_bytes_per_rank": int(reserved),
            "end_external_cuda_bytes_per_rank": int(external),
            "device": torch.cuda.get_device_name(), "device_memory_bytes": total,
            "max_rank_step_ms": max_step_ms,
            "rank_step_spread_ms": [a - b for a, b in zip(max_step_ms, min_step_ms)],
            "max_rank_phase_ms": phase_ms,
            "loss_by_step": (loss / world).tolist(),
            "torch_version": torch.__version__, "deepspeed_version": deepspeed.__version__,
        }
        if profile_rows is not None:
            result["tensor_graph"] = {
                "nodes": profile_rows,
                "scope": "block-internal dispatched operators with owned output storage",
            }
            result["profile_samples_per_rank"] = args.profile_samples
            result["first_profile_sample_iteration"] = args.warmup + args.steps + 1
            result["incremental_activation_headroom_bytes"] = int(headroom.item())
            result["activation_budget_bytes"] = int(headroom.item())
        write_json(args.output, result)
        print(f"{args.mode} ZeRO-{args.stage} mb{args.microbatch}: {result['tokens_per_second']:.1f} tokens/s", flush=True)
    if args.mode != "profile" and os.environ.get("CHECKMATE_TRACE", "1") == "1":
        dist.barrier()
        with iteration_log.open("a", buffering=1) as log:
            def trace_step(index):
                record_step(index + 1, "trace", log, token_index=index)

            measure_trace(trace_step, args.warmup + args.steps - 1, rank, args.output.parent)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
