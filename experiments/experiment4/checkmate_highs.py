"""Run the canonical upstream CVXPY model through HiGHS with callbacks."""

import numpy as np
from scipy.sparse import csr_array, vstack


def solve_highs(problem, decisions, seed, publish, time_limit, stop_file):
    import highspy as hi

    data, _, inverse = problem.get_problem_data("SCIPY")
    costs = data["c"]
    columns = len(costs)
    equality = data["A"] if data["A"] is not None else csr_array((0, columns))
    inequality = data["G"] if data["G"] is not None else csr_array((0, columns))
    equal_rhs = data["b"] if data["b"] is not None else np.empty(0)
    upper_rhs = data["h"] if data["h"] is not None else np.empty(0)
    matrix = vstack((equality, inequality), format="csr")
    row_min = np.concatenate((equal_rhs, np.full(len(upper_rhs), -np.inf)))
    row_max = np.concatenate((equal_rhs, upper_rhs))
    lower = data["lower_bounds"]
    upper = data["upper_bounds"]
    lower = np.full(columns, -np.inf) if lower is None else lower.copy()
    upper = np.full(columns, np.inf) if upper is None else upper.copy()
    integer = np.asarray(data["bool_vars_idx"], dtype=np.int32)
    lower[integer] = 0
    upper[integer] = 1

    offsets = inverse[-2].var_offsets
    save_indices = np.concatenate([
        np.arange(offsets[var.id], offsets[var.id] + var.size, dtype=np.int32)
        for var in decisions
    ])
    if set(save_indices) != set(integer) or data["int_vars_idx"]:
        raise RuntimeError("Unexpected integer variables in canonical Checkmate model")

    highs = hi.Highs()

    def check(status):
        if status != hi.HighsStatus.kOk:
            raise RuntimeError(f"HiGHS rejected the Checkmate model or a solver option: {status}")

    check(highs.setOptionValue("output_flag", False))
    check(highs.setOptionValue("mip_rel_gap", 0.0))
    check(highs.setOptionValue("mip_abs_gap", 0.0))
    if time_limit is not None:
        check(highs.setOptionValue("time_limit", time_limit))
    check(highs.addCols(columns, costs, lower, upper, 0, [], [], []))
    check(highs.addRows(matrix.shape[0], row_min, row_max, matrix.nnz, matrix.indptr, matrix.indices, matrix.data))
    check(highs.changeColsIntegrality(
        len(integer), integer, np.full(len(integer), int(hi.HighsVarType.kInteger), dtype=np.uint8),
    ))

    def accept(solution, status):
        vector = np.asarray(solution)
        if vector.shape != (columns,) or not np.isfinite(vector).all():
            raise RuntimeError("HiGHS returned an invalid Checkmate primal vector")
        selection = np.rint(vector[save_indices])
        if not np.allclose(selection, vector[save_indices], rtol=0, atol=1e-6):
            raise RuntimeError("HiGHS returned nonbinary checkpoint decisions")
        values = matrix @ vector
        tolerance = 1e-6
        if (
            np.any(vector < lower - tolerance)
            or np.any(vector > upper + tolerance)
            or np.any(values < row_min - tolerance)
            or np.any(values > row_max + tolerance)
        ):
            raise RuntimeError("HiGHS solution violates the canonical Checkmate constraints")
        publish(selection.astype(bool), status, "highs")

    callback_errors = []

    def interrupted(event):
        if callback_errors or (stop_file is not None and stop_file.exists()):
            event.interrupt()

    def improved(event):
        try:
            accept(event.data_out.mip_solution, "feasible")
        except Exception as error:
            callback_errors.append(error)

    highs.cbMipImprovingSolution += improved
    highs.cbMipInterrupt += interrupted
    if seed is not None:
        check(highs.setSolution(len(save_indices), save_indices, seed.astype(float)))
    if stop_file is not None and stop_file.exists():
        return "interrupted"
    result = highs.run()
    if callback_errors:
        raise callback_errors[0]
    state = highs.getModelStatus()
    if state == hi.HighsModelStatus.kOptimal:
        accept(highs.getSolution().col_value, "optimal")
        return "optimal"
    if state == hi.HighsModelStatus.kInfeasible:
        return "infeasible"
    if state == hi.HighsModelStatus.kTimeLimit:
        status = "time_limit"
    elif state in (hi.HighsModelStatus.kInterrupt, hi.HighsModelStatus.kHighsInterrupt):
        status = "interrupted"
    else:
        raise RuntimeError(f"HiGHS Checkmate solve failed: {result}, {state}")

    solution = highs.getSolution()
    if solution.value_valid and highs.getInfo().primal_solution_status == int(hi.SolutionStatus.kSolutionStatusFeasible):
        accept(solution.col_value, "feasible")
    return status
