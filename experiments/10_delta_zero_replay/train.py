"""Apply the optional weight residency policy to the shared Qwen workload."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkmate-plan", type=Path, required=True)
    parser.add_argument("--prefetch-replay", action="store_true")
    args, trainer_args = parser.parse_known_args()
    plan = json.loads(args.checkmate_plan.read_text())
    if (plan.get("status") not in {"feasible", "optimal"}
            or plan.get("policy_kind") != "pytorch_selective_checkpoint"
            or not 0 <= plan["retained_activation_bytes"] <= plan["activation_budget_bytes"]):
        parser.error("Expected a feasible tensor-level Checkmate plan")

    shared = Path(__file__).resolve().parents[1] / "09_delta_checkmate_zero"
    sys.path.insert(0, str(shared))
    import train as workload

    from importlib.metadata import version

    from deepspeed.utils import set_z3_leaf_modules
    import torch

    from replay_weights import ReplayWeights

    output_parser = argparse.ArgumentParser(add_help=False)
    output_parser.add_argument("--output", type=Path, required=True)
    output, _ = output_parser.parse_known_args(trainer_args)
    args_policy_output = output.output.parent / "resolved-weight-policy.json"
    args_policy_output.parent.mkdir(parents=True, exist_ok=True)

    backend = workload.deepspeed
    if version("deepspeed") != "0.17.6":
        parser.error("The Experiment 5 coordinator bridge requires DeepSpeed 0.17.6")

    def initialize(*, model, config):
        if config["zero_optimization"]["stage"] != 3:
            raise ValueError("This experiment requires ZeRO-3")
        if plan["microbatch"] != config["train_micro_batch_size_per_gpu"]:
            parser.error("Checkmate plan must match the trial microbatch")
        blocks = model.model.layers
        saves = [[] for _ in blocks]
        replay_layers = set()
        seen = set()
        for field in ("save_keys", "replay_keys"):
            for key in plan[field]:
                layer_text, index, operator = key.split(":", 2)
                layer = int(layer_text)
                if layer not in range(len(blocks)) or not index.isdigit() or not operator or key in seen:
                    parser.error(f"Invalid or duplicate Checkmate operator key: {key}")
                seen.add(key)
                if field == "save_keys":
                    saves[layer].append(key)
                else:
                    replay_layers.add(layer)
        order = tuple(sorted(replay_layers, reverse=True))
        config["zero_optimization"].update(
            stage3_prefetch_bucket_size=0, stage3_max_reuse_distance=0,
            stage3_param_persistence_threshold=0,
        )
        set_z3_leaf_modules(model, [type(blocks[0])])
        for layer, block in enumerate(blocks):
            workload.install_checkpoint(block, layer, None, saves[layer])
        result = backend.initialize(model=model, config=config)
        engine = result[0]
        if args.prefetch_replay and order:
            coordinator = engine.optimizer.parameter_offload.get_param_coordinator()
            replay = ReplayWeights(coordinator, blocks, order, torch.cuda.Stream())
            original = engine.backward

            def backward(*args, **kwargs):
                with replay.backward():
                    return original(*args, **kwargs)

            engine.backward = backward
        if torch.distributed.get_rank() == 0:
            with args_policy_output.open("w") as handle:
                json.dump({"replay_order": order, "max_prefetched_groups": 4 if args.prefetch_replay else 0,
                           "checkmate_plan": str(args.checkmate_plan),
                           "zero_optimization": config["zero_optimization"]}, handle, indent=2)
        return result

    # Adapt only this process's workload reference.
    workload.deepspeed = SimpleNamespace(
        initialize=initialize, init_distributed=backend.init_distributed, __version__=backend.__version__,
    )
    sys.argv = [sys.argv[0], *trainer_args, "--mode", "baseline", "--stage", "3"]
    workload.main()


if __name__ == "__main__":
    main()
