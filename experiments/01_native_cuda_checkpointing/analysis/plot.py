"""Draw the native CUDA comparison after correctness validation has passed."""
import csv
import argparse
import json
import bisect
import sqlite3
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parents[1]
RESULTS = HERE / 'results'


def kernel_overlap(source):
    """Intersect actual kernel intervals, classifying launches using their host NVTX ranges."""
    connection = sqlite3.connect(f'file:{source.as_posix()}?mode=ro', uri=True)
    try:
        kernels = connection.execute('''SELECT k.start,k.end,k.streamId,r.start
            FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN CUPTI_ACTIVITY_KIND_RUNTIME r
            ON k.correlationId=r.correlationId ORDER BY k.start''').fetchall()
        ranges = connection.execute("SELECT start,end,text FROM NVTX_EVENTS WHERE text LIKE 'Backward %' OR text LIKE 'Recovery %' ORDER BY start").fetchall()
    finally:
        connection.close()
    streams = sorted({k[2] for k in kernels}, key=lambda s: sum(k[2] == s for k in kernels), reverse=True)
    assert len(streams) == 2, f'Expected the main and recovery streams, found {streams}'
    main_stream, recovery_stream = streams
    backward = [(a, b) for a, b, text in ranges if text.startswith('Backward ')]
    recovery = [(a, b, text) for a, b, text in ranges if text.startswith('Recovery ')]
    backward_starts = [a for a, b in backward]
    recovery_starts = [a for a, b, text in recovery]
    backward_kernels = []
    recovery_kernels = []
    for start, end, stream, launch in kernels:
        if stream == main_stream:
            index = bisect.bisect_right(backward_starts, launch) - 1
            if index >= 0 and launch <= backward[index][1]:
                backward_kernels.append((start, end))
        else:
            index = bisect.bisect_right(recovery_starts, launch) - 1
            assert index >= 0 and launch <= recovery[index][1], 'Unattributed recovery-stream kernel'
            recovery_kernels.append((start, end, index))

    def union(intervals):
        merged = []
        for a, b in sorted(intervals):
            if merged and a <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
            else:
                merged.append((a, b))
        return merged

    active_backward = union(backward_kernels)
    # Each step starts with Recovery 10 and contains six recoveries. Sync ranges
    # have no kernels on the recovery stream, so they are excluded automatically.
    top=max(int(text.split()[-1]) for _,_,text in recovery)
    starts = [i for i, (_, _, text) in enumerate(recovery) if text == f'Recovery {top}']
    per_step = []
    for low, high in zip(starts, starts[1:] + [len(recovery)]):
        active = union([(a, b) for a, b, i in recovery_kernels if low <= i < high])
        if not active:
            continue
        overlap = sum(max(0, min(b, d) - max(a, c)) for a, b in active for c, d in active_backward
                      if c < b and a < d)
        per_step.append(dict(recovery_kernel_active_ms=sum(b-a for a, b in active)/1e6,
                             recovery_backward_kernel_overlap_ms=overlap/1e6))
    assert per_step and all(s['recovery_backward_kernel_overlap_ms'] > 0 for s in per_step)
    return dict(source=str(source), main_stream=main_stream, recovery_stream=recovery_stream,
                profiled_async_steps=len(per_step), steps=per_step,
                method='Nsight Systems CUDA kernel intervals intersected across streams. '
                       'Kernel correlation IDs map launches to Recovery/Backward NVTX ranges. '
                       'This separate profiling run is not used for bar-chart timing.')


def compare_models(directories, destination):
    datasets=[]
    for directory in directories:
        metadata=json.loads((directory/'validation.json').read_text())
        with (directory/'summary.csv').open(newline='') as handle:
            rows={r['mode']:r for r in csv.DictReader(handle)}
        with (directory/'samples.csv').open(newline='') as handle:
            samples=list(csv.DictReader(handle))
        datasets.append((metadata,rows,samples))
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    positions=np.arange(len(datasets))
    width=0.24
    for axis,metric,title in zip(axes,('wall_ms','backward_ms'),('Whole-step wall time','Backward including recovery')):
        highest=0
        for index,(mode,color,label) in enumerate(zip(('base','sync','async'),('#64748b','#e9a23b','#238b83'),('No checkpointing','Sync','Async'))):
            means=[float(rows[mode][metric]) for meta,rows,samples in datasets]
            errors=[np.std([float(r[metric]) for r in samples if r['mode']==mode],ddof=1) for meta,rows,samples in datasets]
            x=positions+(index-1)*width
            axis.bar(x,means,width,yerr=errors,capsize=3,color=color,label=label)
            for location,mean,error in zip(x,means,errors):
                axis.annotate(f'{mean:.2f}',(location,mean+error),xytext=(0,4),textcoords='offset points',ha='center',fontsize=8)
            highest=max(highest,max(m+e for m,e in zip(means,errors)))
        axis.set(xticks=positions,xticklabels=[f"{meta['parameter_elements']/1e6:.0f}M parameters" for meta,rows,samples in datasets],
                 title=title,ylabel='Time (ms)',ylim=(0,highest*1.2))
        axis.set_axisbelow(True); axis.grid(axis='y',alpha=0.2)
        axis.spines[['top','right']].set_visible(False)
    axes[0].legend(loc='upper left',fontsize=8)
    fig.suptitle('Native CUDA checkpointing: model size comparison')
    counts=sorted({int(row['samples']) for metadata,rows,samples in datasets for row in rows.values()})
    count_label='/'.join(map(str,counts))
    fig.text(0.5,0.025,'RTX 4070 Laptop | BF16 | batch 1 | sequence 128 | fixed random weights | no optimizer\n'
             f'{count_label} samples per mode/model | error bars: sample SD | backward uses CUDA timeline intervals',ha='center',fontsize=8)
    fig.tight_layout(rect=(0,0.09,1,0.95))
    destination.mkdir(parents=True,exist_ok=True)
    fig.savefig(destination/'model_comparison.png',dpi=180)
    plt.close(fig)
    print('Saved '+str(destination/'model_comparison.png'))


def compare_partitions(directories,destination):
    datasets=[]
    for directory in directories:
        metadata=json.loads((directory/'validation.json').read_text())
        with (directory/'summary.csv').open(newline='') as handle:
            rows={r['mode']:r for r in csv.DictReader(handle)}
        datasets.append((metadata,rows))
    fig,axis=plt.subplots(figsize=(10,5))
    x=np.arange(len(datasets));width=0.24
    highest=0
    for offset,mode,color,label in zip((-width,0,width),('base','sync','async'),('#64748b','#e9a23b','#238b83'),('Baseline: full GPU','Sync: full GPU','Async')):
        means=[float(rows[mode]['wall_ms']) for metadata,rows in datasets]
        errors=[float(rows[mode]['wall_std_ms']) for metadata,rows in datasets]
        axis.bar(x+offset,means,width,yerr=errors,capsize=3,color=color,label=label)
        for location,mean,error in zip(x+offset,means,errors):
            axis.annotate(f'{mean:.2f}',(location,mean+error),xytext=(0,4),textcoords='offset points',ha='center',fontsize=9)
        highest=max(highest,max(m+e for m,e in zip(means,errors)))
    def allocation_label(metadata):
        policy=metadata.get('sm_policy','disjoint' if metadata.get('recovery_sms') else 'shared')
        if policy=='hybrid':
            return f"Hybrid: {metadata['backward_sms']} shared\n+ {metadata['reserved_recovery_sms']} recovery-only"
        if policy=='priority':
            return 'Shared 36 SMs\nbackward priority'
        if policy=='disjoint':
            return f"Disjoint: {metadata['backward_sms']} backward\n+ {metadata['recovery_sms']} recovery"
        return 'Shared 36 SMs\nequal priority'
    labels=[allocation_label(metadata) for metadata,rows in datasets]
    axis.set(xticks=x,xticklabels=labels,ylabel='Whole-step wall time (ms)',
             title='774M CUDA: SM allocation and backward priority',ylim=(0,highest*1.2))
    axis.legend(loc='upper left',fontsize=8)
    axis.set_axisbelow(True);axis.grid(axis='y',alpha=0.2)
    axis.spines[['top','right']].set_visible(False)
    fig.text(0.5,0.02,'Forward always uses the full GPU. Only async backward/recovery are partitioned.\n'
             'Same model, BF16, batch 1, sequence 128, recovery work and no optimizer. Error bars: sample SD.',ha='center',fontsize=8)
    fig.tight_layout(rect=(0,0.09,1,1))
    destination.mkdir(parents=True,exist_ok=True)
    fig.savefig(destination/'sm_comparison.png',dpi=180);plt.close(fig)
    print('Saved '+str(destination/'sm_comparison.png'))


def main():
    global RESULTS
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,default=RESULTS)
    parser.add_argument('--trace',type=Path)
    parser.add_argument('--compare',nargs='+',type=Path)
    parser.add_argument('--compare-partitions',nargs='+',type=Path)
    args=parser.parse_args()
    RESULTS=args.results
    if args.compare_partitions:
        compare_partitions(args.compare_partitions,RESULTS)
        return
    if args.compare:
        compare_models(args.compare,RESULTS)
        return
    validation = json.loads((RESULTS / 'validation.json').read_text())
    parameters=validation.get('parameter_elements',124475904)
    label=f"GPT-2 {parameters/1e6:.0f}M"
    checkpoint_count=(validation.get('layers',12)+1)//2
    if validation.get('sm_policy')=='hybrid':
        partition_note=f"Hybrid: {validation['backward_sms']} shared SMs + {validation['reserved_recovery_sms']} recovery-only; backward priority."
    elif validation.get('sm_policy')=='priority':
        partition_note='Shared 36 SMs; backward high priority, recovery low priority.'
    else:
        partition_note=(f"Async backward: {validation['backward_sms']} SMs; recovery: {validation['recovery_sms']} disjoint SMs."
                        if validation.get('recovery_sms',0)>0 else 'Shared-SM streams; no SM partition.')
    assert len(validation['checks']) == 9, 'Expected three validated batches for each mode'
    with (RESULTS / 'summary.csv').open(newline='') as handle:
        summary = {row['mode']: row for row in csv.DictReader(handle)}
    with (RESULTS / 'samples.csv').open(newline='') as handle:
        samples = list(csv.DictReader(handle))
    modes = ('base', 'sync', 'async')
    total_measured_ms={mode:sum(float(row['wall_ms']) for row in samples if row['mode']==mode)
                       for mode in modes}
    for mode in modes:
        summary[mode]['total_measured_iteration_ms']=total_measured_ms[mode]
    with (RESULTS/'summary.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(summary['base']))
        writer.writeheader();writer.writerows(summary[mode] for mode in modes)
    means = [float(summary[mode]['wall_ms']) for mode in modes]
    errors = [float(summary[mode]['wall_std_ms']) for mode in modes]
    rounds = sorted({int(row['round']) for row in samples})
    round_means = {mode: np.array([np.mean([float(row['wall_ms']) for row in samples
                         if row['mode'] == mode and int(row['round']) == r]) for r in rounds]) for mode in modes}
    rng = np.random.default_rng(42)
    indexes = rng.integers(0, len(rounds), size=(10000, len(rounds)))
    ratio = (round_means['async'][indexes].mean(axis=1) / round_means['sync'][indexes].mean(axis=1) - 1) * 100
    analysis = {'total_measured_iteration_time_ms':total_measured_ms,
                'total_timing_note':'Sum of the 120 measured synchronized iteration wall times per mode; excludes setup, validation and warmup.',
                'async_vs_sync_percent': (means[2] / means[1] - 1) * 100,
                'paired_round_bootstrap_95_percent': np.percentile(ratio, [2.5, 97.5]).tolist(),
                'rounds': len(rounds), 'samples_per_mode': int(summary['base']['samples']),
                'method': 'Ratio of mean async to mean sync, paired-round bootstrap, 10000 resamples, seed 42. '
                          'Negative means async is faster. Error bars on the plot are sample standard deviations.'}
    analysis['model']={'parameters':parameters,'layers':validation.get('layers',12),
                       'descriptor':validation.get('model_descriptor','d12')}
    if 'forward_ms' in summary['base']:
        analysis['phase_means_ms']={m:{key:float(summary[m][key]) for key in ('forward_ms','backward_ms')} for m in modes}
        backward_rounds={mode:np.array([np.mean([float(row['backward_ms']) for row in samples
                         if row['mode']==mode and int(row['round'])==r]) for r in rounds]) for mode in ('sync','async')}
        backward_ratio=(backward_rounds['async'][indexes].mean(1)/backward_rounds['sync'][indexes].mean(1)-1)*100
        analysis['backward_async_vs_sync_percent']=(float(summary['async']['backward_ms'])/float(summary['sync']['backward_ms'])-1)*100
        analysis['backward_paired_round_bootstrap_95_percent']=np.percentile(backward_ratio,[2.5,97.5]).tolist()
        analysis['phase_note']='CUDA-event critical-path intervals, including submission gaps, with no intermediate host synchronization. Backward includes recovery and loss reduction/transfer; primary timing remains synchronized wall time.'
    with (RESULTS / 'operation_windows.csv').open(newline='') as handle:
        windows = list(csv.DictReader(handle))
    analysis['operation_window_overlap_ms'] = {}
    for mode in ('sync', 'async'):
        recovery = [(float(r['start_ms']), float(r['end_ms'])) for r in windows
                    if r['mode'] == mode and r['kind'] == 'recovery']
        backward = [(float(r['start_ms']), float(r['end_ms'])) for r in windows
                    if r['mode'] == mode and r['kind'] == 'backward']
        analysis['operation_window_overlap_ms'][mode] = sum(max(0, min(b, d) - max(a, c))
                                                            for a, b in recovery for c, d in backward)
    analysis['overlap_note'] = 'CUDA event operation-window overlap includes host submission gaps; it is not proof of simultaneous GPU kernels.'
    # Never attach the old 124M trace to a new model/measurement run.
    trace = args.trace
    if trace is None and 'model_descriptor' not in validation:
        trace = HERE / 'build' / 'native_overlap.sqlite'
    if trace is not None and trace.exists():
        analysis['gpu_kernel_overlap'] = kernel_overlap(trace)
    (RESULTS / 'analysis.json').write_text(json.dumps(analysis, indent=2), encoding='utf-8')
    fig, axis = plt.subplots(figsize=(8, 5))
    bars = axis.bar(['No checkpointing', 'Synchronous', 'Asynchronous'], means,
                    yerr=errors, capsize=5, color=['#64748b', '#e9a23b', '#238b83'])
    # Place labels above the error caps to keep large timing deviations readable.
    for bar, mean, error in zip(bars, means, errors):
        axis.text(bar.get_x() + bar.get_width()/2, mean + error + max(means)*0.035,
                  f'{mean:.2f} ms', ha='center', fontsize=11)
    axis.set(title='Experiment 1: native CUDA checkpointing',
             ylabel='Forward + backward time (ms) - lower is better',
             ylim=(0, max(m + e for m, e in zip(means, errors)) * 1.20))
    axis.grid(axis='y', alpha=0.2)
    axis.set_axisbelow(True)
    axis.spines[['top', 'right']].set_visible(False)
    fig.text(0.5, 0.02, f'RTX 4070 Laptop | random {label} | batch 1 | sequence 128\n'
             + f"Native CUDA / cuBLASLt | BF16 | {summary['base']['samples']} samples per mode | error bars: +/-1 SD\n"
             + f'Same {checkpoint_count} checkpoint recoveries. {partition_note}',
             ha='center', fontsize=8)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(RESULTS / 'bar_graph.png', dpi=180)
    plt.close(fig)
    if 'forward_ms' in summary['base']:
        forward=[float(summary[m]['forward_ms']) for m in modes]
        backward=[float(summary[m]['backward_ms']) for m in modes]
        fig,axis=plt.subplots(figsize=(8,5))
        x=np.arange(3)
        a=axis.bar(x,forward,color='#64748b',label='Forward + loss')
        b=axis.bar(x,backward,bottom=forward,color='#238b83',label='Backward including recovery')
        axis.bar_label(a,fmt='%.2f ms',label_type='center',color='white')
        axis.bar_label(b,fmt='%.2f ms',label_type='center',color='white')
        axis.set(xticks=x,xticklabels=['No checkpointing','Synchronous','Asynchronous'],
                 ylabel='CUDA timeline interval (ms)',title=f'{label}: forward and backward',
                 ylim=(0,max(f+b for f,b in zip(forward,backward))*1.25))
        axis.legend(loc='upper left',fontsize=9)
        axis.set_axisbelow(True); axis.grid(axis='y',alpha=0.2)
        fig.text(0.5,0.02,'Phase events do not synchronize between phases. Intervals include host submission gaps.\n'
                 'Backward includes checkpoint recovery, embedding bookkeeping and loss reduction/transfer.',
                 ha='center',fontsize=8)
        fig.tight_layout(rect=(0,0.09,1,1))
        fig.savefig(RESULTS/'phase_graph.png',dpi=180)
        plt.close(fig)
    print(json.dumps(analysis, indent=2))
    print('Saved ' + str(RESULTS / 'bar_graph.png'))


if __name__ == '__main__':
    main()
