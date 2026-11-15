"""Attribute native CUDA backward stretching to kernel duration and launch gaps."""
import argparse
import bisect
import csv
import json
import sqlite3
import statistics
from collections import defaultdict
from pathlib import Path


def union(intervals):
    result=[]
    for a,b in sorted(intervals):
        if result and a<=result[-1][1]:
            result[-1]=(result[-1][0],max(b,result[-1][1]))
        else:
            result.append((a,b))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace',type=Path)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parents[1]/'results'/'backward_diagnosis')
    args=parser.parse_args()
    metadata=json.loads((args.run/'validation.json').read_text())
    layers=metadata['layers']
    connection=sqlite3.connect(f'file:{args.trace.resolve().as_posix()}?mode=ro',uri=True)
    strings=dict(connection.execute('SELECT id,value FROM StringIds'))
    ranges=connection.execute("SELECT start,end,text FROM NVTX_EVENTS WHERE end IS NOT NULL AND (text LIKE 'Backward %' OR text LIKE 'Recovery %') ORDER BY start").fetchall()
    kernels=connection.execute('''SELECT k.start,k.end,k.streamId,k.demangledName,
        k.gridX,k.gridY,k.gridZ,k.blockX,k.blockY,k.blockZ,r.start,r.end
        FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN CUPTI_ACTIVITY_KIND_RUNTIME r
        ON k.correlationId=r.correlationId ORDER BY r.start''').fetchall()
    connection.close()
    backward=[r for r in ranges if r[2].startswith('Backward ')]
    assert len(backward)%layers==0
    groups=[]
    range_group={}
    for offset in range(0,len(backward),layers):
        items=backward[offset:offset+layers]
        assert [int(r[2].split()[-1]) for r in items]==list(reversed(range(layers)))
        index=len(groups)
        groups.append(dict(ranges=items,backward=[],recovery=[]))
        for r in items:
            range_group[r[0]]=index
    starts=[r[0] for r in ranges]
    group_ends=[g['ranges'][-1][1] for g in groups]
    for k in kernels:
        launch=k[-2]
        index=bisect.bisect_right(starts,launch)-1
        if index<0 or launch>ranges[index][1]:
            continue
        a,b,label=ranges[index]
        layer=int(label.split()[-1])
        if label.startswith('Backward '):
            group=range_group[a]
            groups[group]['backward'].append((layer,k))
        else:
            group=bisect.bisect_left(group_ends,a)
            assert group<len(groups)
            groups[group]['recovery'].append((layer,k))
    for g in groups:
        main={k[2] for layer,k in g['backward']}
        assert len(main)==1
        main=next(iter(main))
        g['mode']='base' if not g['recovery'] else ('sync' if all(k[2]==main for layer,k in g['recovery']) else 'async')
    with (args.run/'samples.csv').open(newline='') as handle:
        samples=list(csv.DictReader(handle))
    # The executable ends with two diagnostic steps after the measured samples.
    measured=groups[-len(samples)-2:-2]
    assert len(measured)==len(samples)
    assert [g['mode'] for g in measured]==[s['mode'] for s in samples], 'NVTX steps do not match recorded sample order'
    matched=defaultdict(lambda:defaultdict(list))
    per_step=[]
    for group,sample in zip(measured,samples):
        recovery=union([(k[0],k[1]) for layer,k in group['recovery']])
        by_layer=defaultdict(list)
        for layer,k in group['backward']:
            by_layer[layer].append(k)
        assert len(by_layer)==layers
        active=span=gaps=late=late_upper=overlap_ns=0
        for layer,values in by_layer.items():
            values.sort(key=lambda k:k[-2])
            active+=sum(k[1]-k[0] for k in values)
            span+=values[-1][1]-values[0][0]
            for previous,current in zip(values,values[1:]):
                gap=max(0,current[0]-previous[1])
                gaps+=gap
                # No launch can be submitted before its runtime API begins.
                late+=max(0,min(current[0],current[-2])-previous[1])
                late_upper+=max(0,min(current[0],current[-1])-previous[1])
            for ordinal,k in enumerate(values):
                overlap=sum(max(0,min(k[1],b)-max(k[0],a)) for a,b in recovery if a<k[1] and k[0]<b)
                if group['mode']=='async':
                    overlap_ns+=overlap
                key=(layer,ordinal,k[3],*k[4:10])
                matched[key][group['mode']].append((k[1]-k[0],overlap))
        per_step.append(dict(mode=group['mode'],round=int(sample['round']),
                             sample=int(sample['sample']),backward_kernel_ms=active/1e6,
                             backward_block_spans_ms=span/1e6,internal_gap_ms=gaps/1e6,
                             late_host_launch_gap_lower_bound_ms=late/1e6,
                             late_host_launch_gap_upper_bound_ms=late_upper/1e6,
                             recovery_kernel_ms=sum(b-a for a,b in recovery)/1e6,
                             recovery_backward_kernel_overlap_ms=overlap_ns/1e6))
    modes=('base','sync','async')
    counts={m:sum(s['mode']==m for s in samples) for m in modes}
    for key,values in matched.items():
        assert set(values)==set(modes)
        assert all(len(values[m])==counts[m] for m in modes), 'Kernel sequences differ between modes'
    summaries={m:{field:statistics.mean(s[field] for s in per_step if s['mode']==m)
                  for field in per_step[0] if field not in ('mode','round','sample')} for m in modes}
    import numpy as np
    rounds=sorted({s['round'] for s in per_step})
    round_means={m:np.array([statistics.mean(s['backward_kernel_ms'] for s in per_step if s['mode']==m and s['round']==r)
                            for r in rounds]) for m in ('sync','async')}
    indices=np.random.default_rng(42).integers(0,len(rounds),size=(10000,len(rounds)))
    stretch=(round_means['async'][indices].mean(1)/round_means['sync'][indices].mean(1)-1)*100
    args.output.mkdir(parents=True,exist_ok=True)
    rows=[]
    for key,values in matched.items():
        row=dict(layer=key[0],kernel_ordinal=key[1],kernel=strings[key[2]],
                 grid='x'.join(map(str,key[3:6])),block='x'.join(map(str,key[6:9])))
        for m in modes:
            row[m+'_mean_us']=statistics.mean(v[0] for v in values[m])/1000
        row['async_vs_sync_percent']=(row['async_mean_us']/row['sync_mean_us']-1)*100
        row['async_overlap_fraction']=sum(v[1] for v in values['async'])/sum(v[0] for v in values['async'])
        rows.append(row)
    with (args.output/'matched_kernels.csv').open('w',newline='',encoding='utf-8') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    with (args.output/'steps.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(per_step[0]));writer.writeheader();writer.writerows(per_step)
    result=dict(model=metadata['model'],parameters=metadata['parameter_elements'],
                source=str(args.trace),samples_per_mode=counts,matched_kernel_positions=len(matched),
                summary_ms=summaries,
                async_backward_kernel_stretch_percent=(summaries['async']['backward_kernel_ms']/summaries['sync']['backward_kernel_ms']-1)*100,
                async_minus_sync_kernel_ms=summaries['async']['backward_kernel_ms']-summaries['sync']['backward_kernel_ms'],
                async_minus_sync_internal_gap_ms=summaries['async']['internal_gap_ms']-summaries['sync']['internal_gap_ms'],
                paired_round_kernel_stretch_95_percent=np.percentile(stretch,[2.5,97.5]).tolist(),
                note='Separate Nsight Systems diagnostic run. Kernel duration is actual device start/end time, '
                     'not an NVTX or CUDA-event window. Per-layer kernel sequences, shapes and launch configurations '
                     'are matched exactly across modes. Internal gaps exclude recovery intervals between blocks. '
                     'Late host-launch time is a lower bound based on launch API start; other gaps may include '
                     'driver/scheduling delay. Observed kernel stretching does not identify a specific hardware resource bottleneck.')
    result['matched_groups']={}
    for label,predicate in (('overlap_fraction_above_10_percent',lambda r:r['async_overlap_fraction']>0.1),
                            ('zero_overlap',lambda r:r['async_overlap_fraction']==0)):
        selected=[r for r in rows if predicate(r)]
        serial=sum(r['sync_mean_us'] for r in selected)/1000
        parallel=sum(r['async_mean_us'] for r in selected)/1000
        result['matched_groups'][label]=dict(kernel_positions=len(selected),sync_kernel_ms=serial,
                                            async_kernel_ms=parallel,stretch_percent=(parallel/serial-1)*100)
    (args.output/'analysis.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    labels=['Baseline','Sync','Async']
    active=[summaries[m]['backward_kernel_ms'] for m in modes]
    idle=[summaries[m]['internal_gap_ms'] for m in modes]
    fig,axis=plt.subplots(figsize=(8,5))
    a=axis.bar(labels,active,label='Actual block-backward kernel time',color='#238b83')
    b=axis.bar(labels,idle,bottom=active,label='Gaps inside block backward',color='#e9a23b')
    axis.bar_label(a,fmt='%.2f ms',label_type='center',color='white')
    axis.bar_label(b,fmt='%.2f ms',label_type='center')
    axis.set(title='774M CUDA: why backward stretches',ylabel='Sum across transformer blocks (ms)',
             ylim=(0,max(a+b for a,b in zip(active,idle))*1.2))
    axis.legend(loc='upper left',fontsize=9)
    axis.grid(axis='y',alpha=0.2);axis.set_axisbelow(True)
    fig.text(0.5,0.02,'Matched kernel names, layer positions and launch shapes | separate Nsight diagnostic run\n'
             'Excludes output head, embedding backward and between-block recovery/waits.',ha='center',fontsize=8)
    fig.tight_layout(rect=(0,0.09,1,1));fig.savefig(args.output/'backward_stretch.png',dpi=180);plt.close(fig)


if __name__=='__main__':
    main()
