"""Solve Checkmate's R/S model for native GPT-2 block intermediates."""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

os.environ['DEBUG_SCHEDULER_RAM'] = '1'
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'third_party' / 'checkmate'))
import numpy as np
# Local compatibility shim for the pinned Checkmate checkout's NumPy 1.19 API.
np.int = int
import cvxpy as cp
from checkmate.core.dfgraph import DFGraph
from checkmate.core.solvers.cvxpy_solver import ILPSolverCVXPY
from checkmate.core.utils.scheduler import schedule_from_rs
from checkmate.core.schedule import OperatorEvaluation


def assign_slots(tasks):
    """Assign physical activation slots from the emitted register lifetimes."""
    last = {}
    for i, task in enumerate(tasks):
        if task['kind'] in ('F', 'B'):
            last[task['reg']] = i
    free, active, count, result = [], {}, 0, []
    for i, task in enumerate(tasks):
        slot = -1
        if task['kind'] == 'F':
            assert task['reg'] not in active
            if free:
                slot = free.pop()
            else:
                slot = count
                count += 1
            active[task['reg']] = slot
        elif task['kind'] == 'B':
            slot = active[task['reg']]
        result.append(dict(task, slot=slot))
        for reg in list(active):
            if last[reg] == i:
                free.append(active.pop(reg))
    assert not active
    return count, result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--costs', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path(__file__).parent.parent/'results'/'native')
    parser.add_argument('--activation-fraction', type=float, default=0.5)
    parser.add_argument('--pool-slots',type=int,help='Explicit total slot limit, including one async prefetch slot')
    parser.add_argument('--separate-pools',action='store_true',help='Provision each policy with its actual minimum slot count')
    parser.add_argument('--prefetch-distance',type=int,default=1,help='Backward layers of async lookahead, reserved inside the slot budget')
    parser.add_argument('--checkpoint-layout',choices=['optimal','spread'],default='optimal',help='Optionally constrain the retained set to distribute replays across backward')
    args = parser.parse_args()
    costs = list(csv.DictReader(args.costs.open()))
    forwards = {int(r['layer']):max(1, round(float(r['ms'])*1000)) for r in costs if r['kind']=='F'}
    backwards = {int(r['layer']):max(1, round(float(r['ms'])*1000)) for r in costs if r['kind']=='B'}
    layers = len(forwards)
    size = 2*layers+1
    # Residual boundaries, output head, parameter gradients and backward scratch
    # already have fixed native allocations. Only block intermediates are decisions.
    graph_args = {i:[] for i in range(size)}
    for node in range(layers+1,size):
        layer = 2*layers-node
        graph_args[node] = [layer,node-1]
    cpu = {i:forwards[i] for i in range(layers)}
    cpu[layers] = max(1,round(sum(float(r['ms']) for r in costs if r['kind'] in ('H','D'))*1000))
    cpu.update({i:backwards[2*layers-i] for i in range(layers+1,size)})
    graph = DFGraph(args=graph_args,v=range(size),backward_nodes=range(layers,size),
                    cost_cpu=cpu,cost_ram={i:int(i<layers) for i in range(size)})
    pool_budget = args.pool_slots if args.pool_slots is not None else int(layers*args.activation_fraction)
    if args.prefetch_distance<1:
        raise ValueError('Prefetch distance must be positive')
    serial_budget = pool_budget-args.prefetch_distance
    if serial_budget<1:
        raise ValueError('Budget must allow a live block and an async prefetch block')
    solver = ILPSolverCVXPY(graph,serial_budget)
    # The upstream CVXPY implementation supplies the Checkmate constraints but
    # relaxes integrality. Restore binary R/S/free decisions and solve with HiGHS.
    constraints = list(solver.problem.constraints)
    constraints += [solver.R == cp.Variable(solver.R.shape,boolean=True),
                    solver.S == cp.Variable(solver.S.shape,boolean=True),
                    solver.Free_E == cp.Variable(solver.Free_E.shape,boolean=True)]
    for node in range(layers,size):
        for stage in range(size):
            if stage!=node:
                constraints.append(solver.R[stage,node] == 0)
    # Forward ordering and recompute scope match the native implementation.
    for stage in range(layers+1):
        for node in range(layers):
            if stage!=node:
                constraints.append(solver.R[stage,node] == 0)
    if args.checkpoint_layout=='spread':
        replay_count=layers-serial_budget
        replay_layers=list(range(0,layers,2))[:replay_count]
        replay_layers+=list(range(1,layers,2))[:replay_count-len(replay_layers)]
        for node in range(layers):
            constraints.append(cp.sum(solver.R[layers+1:,node]) == int(node in replay_layers))
    # Strengthen upstream Free_E constraints: free only a live predecessor
    # at an actually executed consumer. Otherwise phantom frees undercount RAM.
    for e,(u,v) in enumerate(graph.edge_list):
        constraints += [solver.Free_E[:,e] <= solver.R[:,v],
                        solver.Free_E[:,e] <= solver.R[:,u]+solver.S[:,u]]
    solver.problem = cp.Problem(solver.problem.objective,constraints)
    started=time.perf_counter()
    solver.problem.solve(solver='SCIPY', scipy_options={'time_limit':120, 'mip_rel_gap':0.0})
    elapsed=time.perf_counter()-started
    if solver.problem.status!='optimal':
        raise RuntimeError(f'Checkmate solve status: {solver.problem.status}')
    r=np.rint(solver.R.value).astype(int)
    s=np.rint(solver.S.value).astype(int)
    schedule,aux=schedule_from_rs(graph,r,s)
    tasks=[]
    seen=set()
    for op in schedule:
        if not isinstance(op,OperatorEvaluation):
            continue
        if op.id<layers:
            tasks.append(dict(kind='F',layer=op.id,reg=op.out_register,replay=int(op.id in seen)))
            seen.add(op.id)
        elif op.id==layers:
            tasks.extend([dict(kind='H',layer=-1),dict(kind='D',layer=-1)])
        else:
            layer=2*layers-op.id
            tasks.append(dict(kind='B',layer=layer,reg=op.arg_regs[layer]))
    assert [t['layer'] for t in tasks if t['kind']=='B']==list(reversed(range(layers)))
    assert [t['layer'] for t in tasks if t['kind']=='F' and not t['replay']]==list(range(layers))
    # Mirror the native double-buffered pipeline: prime the next-to-be-needed
    # replay before its consumer's immediately preceding backward layer. Replay
    # inputs are fixed residual boundaries, so the blocks can be prefetched in
    # descending layer order independently of Checkmate's serial memory order.
    # Reassign slots after reordering and verify the physical pool budget.
    replays=sorted((t for t in tasks if t['kind']=='F' and t['replay']),
                   key=lambda t:t['layer'],reverse=True)
    async_tasks=[t for t in tasks if not (t['kind']=='F' and t['replay'])]
    for task in replays:
        preceding_layer=min(layers-1,task['layer']+args.prefetch_distance)
        position=next(i for i,t in enumerate(async_tasks)
                      if t['kind']=='B' and t['layer']==preceding_layer)
        async_tasks.insert(position,task)
    plans={}
    args.output.mkdir(parents=True,exist_ok=True)
    for name,operations in [('sync',tasks),('async',async_tasks)]:
        slots,physical=assign_slots(operations)
        assert slots<=pool_budget,(name,slots,pool_budget)
        provisioned=slots if args.separate_pools else pool_budget
        plans[name]=dict(needed_slots=slots,provisioned_slots=provisioned,tasks=physical)
        # Equal provisioned memory for both checkpoint execution policies.
        with (args.output/f'{name}.plan').open('w') as handle:
            handle.write(f'{provisioned}\n')
            for task in physical:
                handle.write(f"{task['kind']} {task['layer']} {task['slot']} {task.get('replay',0)}\n")
    payload=dict(solver='Checkmate ILPSolverCVXPY constraints + binary decisions; SciPy HiGHS MILP',
                 status=solver.problem.status,objective_us=solver.problem.value,solve_seconds=elapsed,
                 layers=layers,activation_fraction=pool_budget/layers,pool_budget_slots=pool_budget,
                 serial_solver_budget_slots=serial_budget,reserved_async_slots=args.prefetch_distance,
                 checkpoint_layout=args.checkpoint_layout,prefetch_distance=args.prefetch_distance,
                 scope='whole-block intermediate tensors; all block residual boundaries fixed in memory; no tensor-level optimization',
                 async_policy=f'replays ordered by descending layer and prefetched {args.prefetch_distance} backward layer(s) before their consumer; per-slot ready/consumed CUDA events guard reuse',
                 native_costs_us=cpu,R=r.tolist(),S=s.tolist(),plans=plans,
                 recomputed_blocks=[t['layer'] for t in tasks if t['kind']=='F' and t['replay']],
                 checkmate_schedule=[dict(type=type(op).__name__,fields=op._asdict()) for op in schedule],
                 checkmate_note='upstream CVXPY LP promoted to binary MILP; strengthened free liveness; backward recomputation forbidden')
    (args.output/'schedule.json').write_text(json.dumps(payload,indent=2))
    print(json.dumps({k:v for k,v in payload.items() if k not in ('R','S','plans','checkmate_schedule','native_costs_us')}),flush=True)


if __name__=='__main__':
    main()
