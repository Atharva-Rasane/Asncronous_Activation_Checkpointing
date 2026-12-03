"""Constrain upstream Checkmate to PyTorch selective checkpoint execution."""

from collections import defaultdict
import hashlib
import json
import math
from time import perf_counter

import cvxpy as cp
import numpy as np
from scipy.sparse import coo_matrix

from checkmate_projection import project
from solve_checkmate import CHECKMATE_COMMIT, load_upstream


def read_graph(profile):
    microbatch = profile["microbatch"]
    budget = profile["activation_budget_bytes"]
    graph = profile.get("tensor_graph")
    if type(microbatch) is not int or microbatch < 1:
        raise ValueError("microbatch must be a positive integer")
    if type(budget) is not int:
        raise ValueError("activation_budget_bytes must be an integer")
    if not isinstance(graph, dict) or not isinstance(graph.get("nodes"), list) or not graph["nodes"]:
        raise ValueError("Expected a nonempty tensor_graph.nodes profile for selective checkpointing")

    layers = defaultdict(list)
    by_id = {}
    checkpoint_keys = set()
    edges = 0
    cross_layer_edges = 0
    for node in graph["nodes"]:
        identifier = node["id"]
        checkpoint_key = node["checkpoint_key"]
        layer = node["layer"]
        dependencies = node["depends_on"]
        size = node["activation_bytes"]
        duration = node["replay_ms"]
        if not isinstance(identifier, str) or not identifier or identifier in by_id:
            raise ValueError(f"Expected a unique operator ID, got {identifier!r}")
        if not isinstance(checkpoint_key, str) or not checkpoint_key or checkpoint_key in checkpoint_keys:
            raise ValueError(f"Expected a unique checkpoint key for operator {identifier!r}")
        if type(layer) is not int or layer < 0:
            raise ValueError(f"Invalid layer for operator {identifier!r}")
        if not isinstance(dependencies, list) or any(
            not isinstance(source, str) or source not in by_id for source in dependencies
        ) or len(set(dependencies)) != len(dependencies):
            raise ValueError(f"Dependencies must be distinct earlier operator IDs for {identifier!r}")
        if type(size) is not int or size < 0:
            raise ValueError(f"Invalid activation byte count for operator {identifier!r}")
        if type(duration) not in (int, float) or not math.isfinite(duration) or duration < 0:
            raise ValueError(f"Invalid replay duration for operator {identifier!r}")
        if any(by_id[source]["layer"] > layer for source in dependencies):
            raise ValueError(f"Operator {identifier!r} depends on a later layer")

        by_id[identifier] = node
        checkpoint_keys.add(checkpoint_key)
        layers[layer].append(node)
        edges += len(dependencies)
        cross_layer_edges += sum(by_id[source]["layer"] != layer for source in dependencies)
    return microbatch, budget, graph, layers, edges, cross_layer_edges


def layer_problem(nodes, unit, graph_type, solver_type):
    """Build the real Checkmate constraints for one replay context.

    Each block has fixed input/output boundaries. Operator outputs remain live
    through their forward consumers. Saved outputs persist to block replay,
    where uncached operators execute again in the original order.
    """
    live_ops = len(nodes)
    total_ops = live_ops + 1
    positions = {node["id"]: index for index, node in enumerate(nodes)}
    dependencies = {}
    last_consumer = list(range(live_ops))
    for index, node in enumerate(nodes):
        producers = [positions[source] for source in node["depends_on"] if source in positions]
        dependencies[index] = producers
        for producer in producers:
            last_consumer[producer] = index

    # Selective checkpoint replays the whole block body. This synthetic sink
    # requires each eligible output to be present, either cached or replayed.
    dependencies[live_ops] = list(range(live_ops))
    sizes = [node["activation_bytes"] // unit for node in nodes]
    graph = graph_type(
        args=dependencies,
        v=range(total_ops),
        backward_nodes=[live_ops],
        cost_cpu={index: node["replay_ms"] for index, node in enumerate(nodes)} | {live_ops: 0},
        cost_ram=dict(enumerate([*sizes, 0])),
    )
    # All-recompute memory is measured on the GPU. This per-block bound
    # models its full set of eligible live outputs; the joint constraint
    # separately limits caches to the additional measured GPU headroom.
    checkmate = solver_type(graph, sum(sizes))
    saved = cp.Variable(live_ops, boolean=True, name=f"save_layer_{nodes[0]['layer']}")
    diagonal = np.eye(total_ops).ravel(order="F")
    replay_rows = [live_ops + total_ops * index for index in range(live_ops)]
    replay_map = coo_matrix(
        (np.ones(live_ops), (replay_rows, range(live_ops))),
        shape=(total_ops * total_ops, live_ops),
    ).tocsc()
    always_live = np.zeros(total_ops * total_ops)
    save_rows = []
    save_columns = []
    for index, consumer in enumerate(last_consumer):
        column = total_ops * index
        always_live[column + index + 1 : column + consumer + 1] = 1
        for stage in range(consumer + 1, total_ops):
            save_rows.append(column + stage)
            save_columns.append(index)
    save_map = coo_matrix(
        (np.ones(len(save_rows)), (save_rows, save_columns)),
        shape=(total_ops * total_ops, live_ops),
    ).tocsc()

    constraints = list(checkmate.problem.constraints)
    constraints.extend([
        cp.vec(checkmate.R, order="F") == diagonal + replay_map @ (1 - saved),
        cp.vec(checkmate.S, order="F") == always_live + save_map @ saved,
        # No within-stage frees are needed for the conservative block bound.
        checkmate.Free_E == 0,
    ])
    canonical = cp.Problem(checkmate.problem.objective, constraints)
    costs, rows, limits = project(
        canonical, checkmate, saved, -replay_map,
        diagonal + np.asarray(replay_map.sum(axis=1)).ravel(),
        save_map, always_live, [*sizes, 0],
    )
    return saved, costs, rows, limits, sizes


def solve_tensor_policy(profile, checkout, *, on_plan=None, time_limit=None, stop_file=None):
    from checkmate_highs import solve_highs

    microbatch, budget, graph, layers, edges, boundary_edges = read_graph(profile)
    graph_type, solver_type = load_upstream(checkout)
    started = perf_counter()
    candidates = graph["nodes"]
    metadata = {
        "microbatch": microbatch,
        "activation_budget_bytes": budget,
        "solver": "Upstream Checkmate ILPSolverCVXPY with binary selective checkpoint choices and HiGHS",
        "presolve": "Exact affine elimination of fixed selective-checkpoint schedule variables",
        "checkmate_commit": CHECKMATE_COMMIT,
        "policy_kind": "pytorch_selective_checkpoint",
        "model": "Operator DAGs with resident block boundaries and whole-body selective replay",
        "tensor_graph_sha256": hashlib.sha256(
            json.dumps(graph, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        ).hexdigest(),
        "layers": len(layers),
        "operator_count": len(candidates),
        "operator_dependency_count": edges,
        "resident_boundary_dependency_count": boundary_edges,
        "opaque_fused_operator_count": sum(bool(node.get("opaque_fused")) for node in candidates),
    }
    by_id = {node["id"]: index for index, node in enumerate(candidates)}
    layer_positions = [by_id[node["id"]] for nodes in layers.values() for node in nodes]
    best = None

    def publish(selection, status, source):
        nonlocal best
        if len(selection) != len(candidates):
            raise RuntimeError("Incomplete Checkmate decision vector")
        retained = np.empty(len(candidates), dtype=bool)
        retained[layer_positions] = selection
        saved = [node for node, keep in zip(candidates, retained) if keep]
        replayed = [node for node, keep in zip(candidates, retained) if not keep]
        retained_bytes = sum(node["activation_bytes"] for node in saved)
        if retained_bytes > budget:
            raise RuntimeError(f"Checkmate tensor plan exceeds budget by {retained_bytes - budget} bytes")
        cost = math.fsum(node["replay_ms"] for node in replayed)
        if best is not None and cost > best["estimated_replay_ms"]:
            if status == "optimal":
                raise RuntimeError("Optimal Checkmate replay cost exceeds the incumbent")
            return
        if best is not None and cost == best["estimated_replay_ms"]:
            previous_bytes = best["retained_activation_bytes"]
            if status == "optimal" and retained_bytes > previous_bytes:
                # The current optimal solution certifies the equal-cost
                # incumbent; keep that already-validated smaller policy.
                best = {**best, "status": status, "solve_seconds": perf_counter() - started}
                if on_plan is not None:
                    on_plan(best)
                return
            if status != "optimal" and (
                retained_bytes > previous_bytes
                or (retained_bytes == previous_bytes and source == best["plan_source"])
            ):
                return
        best = {
            **metadata,
            "status": status,
            "plan_source": source,
            "termination": None,
            "solve_seconds": perf_counter() - started,
            "save_keys": [node["checkpoint_key"] for node in saved],
            "replay_keys": [node["checkpoint_key"] for node in replayed],
            "retained_activation_bytes": retained_bytes,
            "estimated_replay_ms": cost,
        }
        if on_plan is not None:
            on_plan(best)

    if budget < 0:
        return {
            **metadata,
            "status": "infeasible",
            "save_keys": None,
            "replay_keys": None,
            "reason": "A negative incremental activation budget admits no selective policy",
            "solve_seconds": perf_counter() - started,
        }

    # A complete policy is feasible before compilation: each candidate is
    # either saved or recomputed, every dependency precedes its consumer,
    # and per-layer live bytes can never exceed that layer's size sum.
    # This leaves the global cache budget as the only binding seed check.
    seed = np.zeros(len(candidates), dtype=bool)
    remaining = budget
    ranked = sorted(
        enumerate(candidates),
        key=lambda item: -item[1]["replay_ms"] / max(1, item[1]["activation_bytes"]),
    )
    for index, node in ranked:
        size = node["activation_bytes"]
        if size <= remaining:
            seed[index] = True
            remaining -= size
    seed = seed[layer_positions]

    unit = math.gcd(*(node["activation_bytes"] for node in candidates)) or 1
    choices = []
    costs = []
    constraints = []
    memory = []
    start = 0
    seed_feasible = True
    for nodes in layers.values():
        saved, coefficients, rows, limits, sizes = layer_problem(nodes, unit, graph_type, solver_type)
        choices.append(saved)
        costs.append(coefficients @ saved)
        memory.append(np.asarray(sizes) @ saved)
        end = start + saved.size
        if rows.shape[0]:
            constraints.append(rows @ saved <= limits)
            seed_feasible &= bool(np.all(rows @ seed[start:end] <= limits))
        start = end

    constraints.append(cp.sum(memory) <= budget // unit)
    if seed_feasible:
        publish(seed, "feasible", "validated_greedy_seed")
    else:
        seed = None
    if stop_file is not None and stop_file.exists():
        if best is None:
            raise RuntimeError("Interrupted before finding a feasible Checkmate policy")
        return {**best, "termination": "interrupted"}
    problem = cp.Problem(cp.Minimize(cp.sum(costs)), constraints)
    termination = solve_highs(problem, choices, seed, publish, time_limit, stop_file)
    if termination == "infeasible":
        if seed_feasible:
            raise RuntimeError("Canonical Checkmate model rejected a validated feasible seed")
        return {
            **metadata,
            "status": "infeasible",
            "save_keys": None,
            "replay_keys": None,
            "reason": "The upstream Checkmate rows allow no policy within the activation budget",
            "solve_seconds": perf_counter() - started,
        }
    if best is None:
        raise RuntimeError("HiGHS returned no feasible Checkmate policy")
    return {**best, "termination": termination, "solve_seconds": perf_counter() - started}
