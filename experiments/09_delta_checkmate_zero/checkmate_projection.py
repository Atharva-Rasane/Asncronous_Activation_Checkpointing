"""Eliminate Checkmate variables fixed by the selective checkpoint runtime."""

import numpy as np
from scipy.sparse import coo_matrix, eye, vstack


def project(problem, solver, saved, replay_matrix, replay_offset, save_matrix, save_offset, sizes):
    """Substitute the runtime's affine R/S/Free_E/U into every upstream row."""
    data, _, _ = problem.get_problem_data("SCIPY")
    offsets = data["param_prob"].var_id_to_col
    columns = len(data["c"])
    decision_offset = offsets[saved.id]
    if (
        set(data["bool_vars_idx"]) != set(range(decision_offset, decision_offset + saved.size))
        or data["int_vars_idx"]
        or columns != sum(var.size for var in (saved, solver.R, solver.S, solver.Free_E, solver.U))
    ):
        raise RuntimeError("Unexpected columns in the canonical Checkmate layer")
    constant = np.zeros(columns)
    coefficient_parts = []
    row_parts = []
    column_parts = []

    def assign(variable, offset, coefficient):
        column = offsets[variable.id]
        constant[column:column + variable.size] = offset
        if coefficient is not None:
            part = coo_matrix(coefficient)
            coefficient_parts.append(part.data)
            row_parts.append(part.row + column)
            column_parts.append(part.col)

    assign(saved, 0, eye(saved.size))
    assign(solver.R, replay_offset, replay_matrix)
    assign(solver.S, save_offset, save_matrix)
    assign(solver.Free_E, 0, None)

    # Free_E is zero. U starts with the bytes of S and accumulates the
    # original Checkmate recurrence for R as columns are executed.
    stages = saved.size + 1
    weights = np.asarray(sizes)

    def live_bytes(replay, stored):
        weight_shape = (1, stages) + (1,) * (replay.ndim - 2)
        stage_weights = weights.reshape(weight_shape)
        return np.cumsum(replay * stage_weights, axis=1) + (stored * stage_weights).sum(axis=1, keepdims=True)

    usage_offset = live_bytes(
        replay_offset.reshape((stages, stages), order="F"),
        save_offset.reshape((stages, stages), order="F"),
    ).ravel(order="F")
    usage_matrix = live_bytes(
        replay_matrix.toarray().reshape((stages, stages, saved.size), order="F"),
        save_matrix.toarray().reshape((stages, stages, saved.size), order="F"),
    ).reshape((stages * stages, saved.size), order="F")
    assign(solver.U, usage_offset, usage_matrix)

    substitution = coo_matrix(
        (np.concatenate(coefficient_parts), (np.concatenate(row_parts), np.concatenate(column_parts))),
        shape=(columns, saved.size),
    ).tocsc()
    equality = data["A"] @ substitution
    equality.eliminate_zeros()
    if equality.nnz or np.any(data["A"] @ constant != data["b"]):
        raise RuntimeError("The fixed selective runtime does not satisfy the upstream Checkmate equalities")

    inequalities = [data["G"] @ substitution]
    limits = [data["h"] - data["G"] @ constant]
    for bound_name, sign in (("lower_bounds", -1), ("upper_bounds", 1)):
        bound = data[bound_name]
        if bound is not None:
            finite = np.isfinite(bound)
            inequalities.append(sign * substitution[finite])
            limits.append(sign * (bound[finite] - constant[finite]))
    inequalities = vstack(inequalities, format="csr")
    upper = np.concatenate(limits)
    # For 0 <= save <= 1, the exact unrestricted row maximum is the
    # sum of its positive coefficients. Keep any row that can bind.
    maximum = np.asarray(inequalities.maximum(0).sum(axis=1)).ravel()
    active = maximum > upper
    rows = inequalities[active]
    limits = upper[active]
    costs = np.asarray(data["c"] @ substitution).ravel()
    return costs, rows, limits
