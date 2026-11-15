"""Combine native measurements and inspect actual cross-stream kernel overlap."""
import argparse
import bisect
import csv
import json
import sqlite3
from pathlib import Path


def union(intervals):
    result=[]
    for a,b in sorted(intervals):
        if result and a<=result[-1][1]:
            result[-1]=(result[-1][0],max(b,result[-1][1]))
        else:
            result.append((a,b))
    return result


def overlap(path,mode):
    with sqlite3.connect(f'file:{path.resolve().as_posix()}?mode=ro',uri=True) as con:
        kernels=con.execute('''SELECT k.start,k.end,k.streamId,r.start FROM CUPTI_ACTIVITY_KIND_KERNEL k
            JOIN CUPTI_ACTIVITY_KIND_RUNTIME r ON k.correlationId=r.correlationId ORDER BY k.start''').fetchall()
        ranges=con.execute("SELECT start,end,text FROM NVTX_EVENTS WHERE text LIKE 'Recovery %' OR text LIKE 'Backward %' ORDER BY start").fetchall()
        steps=con.execute('SELECT start,end FROM NVTX_EVENTS WHERE text=? ORDER BY start',(mode,)).fetchall()
    starts=[a for a,b,name in ranges]
    classified=[]
    for a,b,stream,launch in kernels:
        i=bisect.bisect_right(starts,launch)-1
        if i>=0 and launch<=ranges[i][1]:
            classified.append((a,b,stream,'recovery' if ranges[i][2].startswith('Recovery') else 'backward'))
    result=[]
    for low,high in steps:
        active=[(a,b,s,kind) for a,b,s,kind in classified if low<=a and b<=high]
        recovery=union([(a,b) for a,b,s,k in active if k=='recovery'])
        backward=union([(a,b) for a,b,s,k in active if k=='backward'])
        # Sync recovery is on the backward stream; serial execution implies zero.
        amount=sum(max(0,min(b,d)-max(a,c)) for a,b in recovery for c,d in backward)
        result.append(dict(recovery_active_ms=sum(b-a for a,b in recovery)/1e6,
                           backward_active_ms=sum(b-a for a,b in backward)/1e6,
                           physical_overlap_ms=amount/1e6,
                           recovery_streams=sorted({s for a,b,s,k in active if k=='recovery'}),
                           backward_streams=sorted({s for a,b,s,k in active if k=='backward'})))
    if len(steps)!=2 or not all(r['recovery_active_ms']>0 and r['backward_active_ms']>0 for r in result):
        raise AssertionError('Incomplete GPU profile')
    return dict(source=str(path),kernel_count=len(kernels),steps=result,
                method='CUDA correlation IDs map launches into Recovery/Backward NVTX ranges; unions of actual GPU kernel intervals are intersected')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--results',type=Path,default=Path(__file__).parent.parent/'results'/'native')
    parser.add_argument('--traces',type=Path,help='Explicit directory of matching captures; omitted to avoid attaching historical traces')
    args=parser.parse_args()
    summaries,samples=[],[]
    for mode in ('base','sync','async'):
        with (args.results/mode/'summary.csv').open() as handle:
            summary=next(csv.DictReader(handle))
        summary['peak_allocated_mib']=float(summary['peak_allocated_bytes'])/2**20
        summary['block_activation_mib']=float(summary['block_activation_bytes'])/2**20
        summaries.append(summary)
        with (args.results/mode/'samples.csv').open() as handle:
            rows=list(csv.DictReader(handle))
        assert len(rows)==int(summary['iterations'])
        assert abs(sum(float(r['wall_ms']) for r in rows)-float(summary['sum_iteration_ms']))<1e-4
        samples.extend(rows)
        checks=json.loads((args.results/mode/'validation.json').read_text())['checks']
        assert len(checks)==3 and all(c['max_abs_error']==0 for c in checks)
        final_check_path=args.results/mode/'postrun_validation.json'
        if final_check_path.exists():
            final_check=json.loads(final_check_path.read_text())
            assert final_check['exact_mismatches']==0 and final_check['loss_exact']
            assert final_check['iterations']==int(summary['iterations'])
    for filename,rows in [('summary.csv',summaries),('samples.csv',samples)]:
        with (args.results/filename).open('w',newline='') as handle:
            writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    profiles={}
    if args.traces is not None:
        for mode in ('sync','async'):
            path=args.traces/f'{mode}_overlap.sqlite'
            if path.exists():
                profiles[mode]=overlap(path,mode)
    schedule=json.loads((args.results/'schedule.json').read_text())
    configuration_path=args.results/'base'/'configuration.json'
    configuration=json.loads(configuration_path.read_text()) if configuration_path.exists() else {}
    sequence_length=configuration.get('sequence_length',128)
    model=configuration.get('model_descriptor','d12')
    block_reductions={s['mode']:100*(1-int(s['block_activation_bytes'])/int(summaries[0]['block_activation_bytes'])) for s in summaries[1:]}
    sync,async_=map(lambda s:float(s['mean_iteration_ms']),summaries[1:])
    analysis=dict(async_speedup_vs_sync_percent=100*(1-async_/sync),
                  memory='Peak live bytes from every explicit native cudaMalloc/cudaFree call; includes weights, gradients, activations and explicit workspaces; excludes context/driver and internal library allocations',
                  allocation_policy='Fixed pools preallocated before training; high-water counter reset after warmup; one mode per process; validation baseline destroyed before target measurements',
                  activation_budget=dict(total_slot_limit=schedule['pool_budget_slots'],serial_solver_slots=schedule['serial_solver_budget_slots'],
                                         provisioned_slots={s['mode']:int(s['pool_slots']) for s in summaries},
                                         block_memory_reduction_percent=block_reductions),
                  execution=f"Experiment 1 CUDA kernels, BF16, batch 1, sequence {sequence_length}, model {model}; {'CUDA Graphs' if configuration.get('cuda_graphs') else 'eager'}; fixed random weights; no optimizer",
                  replay='Rebuild intermediates through GELU; omit the final projection and residual output' if configuration.get('replay_early_stop') else 'Full block forward replay',
                  measurement=f"{summaries[0]['iterations']} sequential iterations per mode; ten warmups; loop wall time includes gradient clearing and CSV bookkeeping; individual iteration timing excludes clearing",
                  backward='CUDA event interval after forward through backward, recomputation, embedding gradients and loss reduction/transfer; all work joined before timing ends',
                  limitations='One sequential run per mode, no statistical significance claim; block-level Checkmate graph with fixed boundary residuals, not full tensor-level optimization',
                  configuration=configuration,profiles=profiles)
    if configuration:
        analysis['weights_and_gradients_floor_mib']=2*configuration['parameter_bytes']/2**20
        analysis['allocation_breakdown']={}
        for mode in ('base','sync','async'):
            with (args.results/mode/'memory_breakdown.csv').open() as handle:
                categories=list(csv.DictReader(handle))
            assert sum(int(c['bytes']) for c in categories)==int(next(s for s in summaries if s['mode']==mode)['peak_allocated_bytes'])
            analysis['allocation_breakdown'][mode]=categories
    analysis['postrun_checks']={mode:json.loads((args.results/mode/'postrun_validation.json').read_text())
                               for mode in ('base','sync','async') if (args.results/mode/'postrun_validation.json').exists()}
    (args.results/'analysis.json').write_text(json.dumps(analysis,indent=2))
    print(json.dumps(dict(samples=len(samples),summary=summaries,profiles=profiles),indent=2))


if __name__=='__main__':
    main()
