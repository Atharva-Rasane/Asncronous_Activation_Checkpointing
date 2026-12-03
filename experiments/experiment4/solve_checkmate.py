"""Solve the selective replay policy with pinned upstream Checkmate."""

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter

import cvxpy as cp
import numpy as np
from scipy.sparse import coo_matrix


CHECKMATE_COMMIT = "6041c777422328bb8ceaf04b34e3f68575b76ea2"
DEFAULT_CHECKOUT = Path("/tmp/delta-checkmate-upstream")


def load_upstream(checkout):
    """Import the verified upstream Checkmate graph and CVXPY solver."""
    checkout = Path(checkout).resolve()
    revision = subprocess.check_output(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != CHECKMATE_COMMIT:
        raise ValueError(f"{checkout} must be at Checkmate commit {CHECKMATE_COMMIT}")
    subprocess.run(
        ["git", "-C", str(checkout), "diff", "--quiet", "HEAD", "--", "checkmate"],
        check=True,
    )
    # Checkmate's 2020 solver module references the removed np.int alias.
    needs_numpy_alias = not hasattr(np, "int")
    if needs_numpy_alias:
        np.int = int
    sys.path.insert(0, str(checkout))
    try:
        from checkmate.core.dfgraph import DFGraph
        from checkmate.core.solvers.cvxpy_solver import ILPSolverCVXPY
    finally:
        sys.path.pop(0)
        if needs_numpy_alias:
            del np.int
    if not Path(sys.modules[ILPSolverCVXPY.__module__].__file__).is_relative_to(checkout):
        raise RuntimeError(f"Imported Checkmate from outside {checkout}")
    return DFGraph, ILPSolverCVXPY


def upstream_solver(checkout, sizes, costs, budget):
    """Build and solve the pinned upstream Checkmate CVXPY model."""
    DFGraph, ILPSolverCVXPY = load_upstream(checkout)
    layers = len(sizes)
    total_ops = 2 * layers + 1
    # Residual boundaries are resident, so forward block interiors have no
    # activation edges between them. The loss is the first backward dependency.
    dependencies = {
        op: [2 * layers - op, op - 1] for op in range(layers + 1, total_ops)
    }
    unit = math.gcd(*sizes) or 1
    graph = DFGraph(
        args=dependencies,
        v=range(total_ops),
        backward_nodes=range(layers, total_ops),
        cost_cpu={op: costs[op] if op < layers else 0 for op in range(total_ops)},
        cost_ram={op: sizes[op] // unit if op < layers else 0 for op in range(total_ops)},
    )
    solver = ILPSolverCVXPY(graph, budget // unit)
    replay = cp.Variable(layers, boolean=True, name="replay_block")
    # Use Checkmate's R and S with only the runtime's supported choices.
    # Each forward interior is either replayed at its own backward stage
    # or held continuously between its initial forward and that backward.
    replay_rows = [2 * layers - layer + total_ops * layer for layer in range(layers)]
    replay_map = coo_matrix(
        (np.ones(layers), (replay_rows, range(layers))),
        shape=(total_ops * total_ops, layers),
    ).tocsc()
    save_rows = []
    save_layers = []
    for layer in range(layers):
        for stage in range(layer + 1, 2 * layers - layer + 1):
            save_rows.append(stage + total_ops * layer)
            save_layers.append(layer)
    save_map = coo_matrix(
        (np.ones(len(save_rows)), (save_rows, save_layers)),
        shape=(total_ops * total_ops, layers),
    ).tocsc()
    diagonal = np.eye(total_ops).ravel(order="F")
    saved_dependencies = np.zeros(total_ops * total_ops)
    for op in range(layers, total_ops - 1):
        # Backward consumes the previous gradient (or the loss seed), whose
        # bytes are included in the fixed memory outside the activation pool.
        saved_dependencies[op + 1 + total_ops * op] = 1
    constraints = list(solver.problem.constraints)
    constraints.extend([
        cp.vec(solver.R, order="F") == diagonal + replay_map @ replay,
        cp.vec(solver.S, order="F") == saved_dependencies + save_map @ (1 - replay),
    ])
    for edge_index, (producer, consumer) in enumerate(graph.edge_list):
        # Exclude phantom frees of unscheduled consumers or absent tensors.
        freed = solver.Free_E[:, edge_index]
        constraints.extend([
            freed <= solver.R[:, consumer],
            freed <= solver.R[:, producer] + solver.S[:, producer],
        ])
    solver.problem = cp.Problem(solver.problem.objective, constraints)
    solver.problem.solve(solver="SCIPY", scipy_options={"mip_rel_gap": 0.0})
    if solver.problem.status == cp.INFEASIBLE:
        return None
    if solver.problem.status != cp.OPTIMAL:
        raise RuntimeError(f"Checkmate solver status: {solver.problem.status}")
    return [selected < 0.5 for selected in replay.value]


def solve(profile, checkout=DEFAULT_CHECKOUT):
    """Minimize replay cost subject to the profiled activation memory budget.

    The input/output boundaries of every block are resident. Each block's
    intermediates are either retained from forward until backward or replayed
    immediately before its backward. In either direction, at block i the
    activation pool holds that block and whichever earlier blocks were retained.
    Those legal runtime choices constrain the upstream Checkmate R/S model.
    """
    microbatch = profile["microbatch"]
    budget = profile["activation_budget_bytes"]
    blocks = profile["blocks"]
    if type(microbatch) is not int or microbatch < 1:
        raise ValueError("microbatch must be a positive integer")
    if type(budget) is not int:
        raise ValueError("activation_budget_bytes must be an integer")
    if not isinstance(blocks, list) or not blocks:
        raise ValueError("blocks must be a nonempty list")

    ordered_blocks = sorted(blocks, key=lambda block: block["layer"])
    sizes = [block["activation_bytes"] for block in ordered_blocks]
    costs = [block["replay_ms"] for block in ordered_blocks]
    for layer, block in enumerate(ordered_blocks):
        if type(block["layer"]) is not int or block["layer"] != layer:
            raise ValueError("layers must have unique, consecutive indices from zero")
    if any(type(size) is not int or size < 0 for size in sizes):
        raise ValueError("activation_bytes must be a nonnegative integer for each block")
    if any(type(cost) not in (int, float) or not math.isfinite(cost) or cost < 0 for cost in costs):
        raise ValueError("replay_ms must be finite and nonnegative for each block")

    metadata = {
        "microbatch": microbatch,
        "activation_budget_bytes": budget,
        "minimum_activation_bytes": max(sizes),
        "layers": len(blocks),
        "solver": "Upstream Checkmate ILPSolverCVXPY with binary replay decisions and SciPy HiGHS",
        "checkmate_commit": CHECKMATE_COMMIT,
        "model": "Checkmate with fixed resident block boundaries and just-in-time block replay",
    }
    started = perf_counter()
    retained = upstream_solver(checkout, sizes, costs, max(budget, 0))
    if retained is None or budget < 0:
        return {
            **metadata,
            "status": "infeasible",
            "replay_layers": None,
            "reason": "The Checkmate model cannot fit a single active block within the budget",
            "solve_seconds": perf_counter() - started,
        }

    retained_bytes = 0
    peak_bytes = 0
    for keep, size in zip(retained, sizes):
        peak_bytes = max(peak_bytes, retained_bytes + size)
        if keep:
            retained_bytes += size
    if peak_bytes > budget:
        raise RuntimeError(f"Checkmate MILP plan exceeds budget by {peak_bytes - budget} bytes")

    replay_layers = [layer for layer, keep in enumerate(retained) if not keep]
    return {
        **metadata,
        "status": "optimal",
        "replay_layers": replay_layers,
        "estimated_replay_ms": sum(costs[layer] for layer in replay_layers),
        "estimated_peak_activation_bytes": peak_bytes,
        "retained_activation_bytes": retained_bytes,
        "solve_seconds": perf_counter() - started,
    }


def write_plan(path, plan):
    """Atomically publish a complete plan for the coordinator."""
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", prefix=f".{path.name}.", dir=path.parent, delete=False,
    ) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(plan, handle, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
            temporary.replace(path)
            directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        finally:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--time-limit", type=float, help="HiGHS solve limit in seconds, after compilation")
    parser.add_argument("--stop-file", "--finish-file", type=Path, help="finish as soon as possible with the current plan")
    parser.add_argument("--block", action="store_true", help="explicitly solve a legacy whole-block profile")
    parser.add_argument(
        "--checkmate-root", type=Path, default=Path(os.environ.get("CHECKMATE_ROOT", DEFAULT_CHECKOUT))
    )
    args = parser.parse_args()
    if args.time_limit is not None and not (0 < args.time_limit < math.inf):
        parser.error("--time-limit must be a positive finite number")
    if args.block and (args.time_limit is not None or args.stop_file is not None):
        parser.error("--time-limit and --stop-file require tensor mode")
    profile = json.loads(args.profile.read_text(encoding="utf-8"))
    if args.block:
        plan = solve(profile, args.checkmate_root)
    else:
        from solve_tensor_policy import solve_tensor_policy

        plan = solve_tensor_policy(
            profile, args.checkmate_root,
            on_plan=lambda incumbent: write_plan(args.output, incumbent),
            time_limit=args.time_limit, stop_file=args.stop_file,
        )
    write_plan(args.output, plan)
    print(json.dumps(plan))
    return 0 if plan["status"] in {"optimal", "feasible"} else 2


if __name__ == "__main__":
    raise SystemExit(main())
