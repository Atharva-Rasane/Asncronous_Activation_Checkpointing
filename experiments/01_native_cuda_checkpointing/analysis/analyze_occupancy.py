"""Summarize occupancy counters and distinguish temporal gaps from spatial occupancy."""
import argparse
import bisect
import csv
import json
import sqlite3
import statistics
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parents[1]


def union(intervals):
    result=[]
    for a,b in sorted(intervals):
        if result and a<=result[-1][1]:
            result[-1]=(result[-1][0],max(b,result[-1][1]))
        else:
            result.append((a,b))
    return result


def clipped(intervals,start,end):
    return union([(max(a,start),min(b,end)) for a,b in intervals if a<end and start<b])


def intersection(left,right):
    return sum(max(0,min(b,d)-max(a,c)) for a,b in union(left) for c,d in union(right) if a<d and c<b)


def timeline(trace,run):
    connection=sqlite3.connect(f'file:{trace.resolve().as_posix()}?mode=ro',uri=True)
    strings=dict(connection.execute('SELECT id,value FROM StringIds'))
    ranges=connection.execute('SELECT start,end,text FROM NVTX_EVENTS WHERE end IS NOT NULL AND text IS NOT NULL ORDER BY start').fetchall()
    runtime=connection.execute('SELECT start,end,correlationId,nameId FROM CUPTI_ACTIVITY_KIND_RUNTIME ORDER BY start').fetchall()
    kernels=connection.execute('SELECT start,end,streamId,correlationId FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start').fetchall()
    copies=connection.execute('SELECT start,end,correlationId FROM CUPTI_ACTIVITY_KIND_MEMCPY').fetchall()
    memsets=connection.execute('SELECT start,end,correlationId FROM CUPTI_ACTIVITY_KIND_MEMSET').fetchall()
    connection.close()
    launches={cid:a for a,b,cid,name in runtime}
    encoders=[r for r in ranges if r[2]=='encoder_forward']
    classifiers=[r for r in ranges if r[2]=='fused_classifier']
    recoveries=[r for r in ranges if r[2].startswith('Recovery ')]
    syncs=[r[0] for r in runtime if strings[r[3]].startswith('cudaDeviceSynchronize')]
    steps=[]
    for encoder in encoders:
        begin=encoder[0]
        end=syncs[bisect.bisect_right(syncs,begin)]
        group=[k for k in kernels if begin<=launches.get(k[3],-1)<=end]
        classifier=[r for r in classifiers if begin<=r[0]<=end]
        assert len(classifier)==1
        c=classifier[0]
        f_end=max(k[1] for k in group if c[0]<=launches.get(k[3],-1)<=c[1])
        intervals=[(k[0],k[1]) for k in group]
        mem=[(a,b) for a,b,cid in copies+memsets if begin<=launches.get(cid,-1)<=end]
        f_start=min(a for a,b in intervals)
        b_end=max(b for a,b in intervals+mem)
        rec=[r for r in recoveries if begin<=r[0]<=end]
        if not rec:
            mode='base'
        else:
            rec_streams={k[2] for k in group if any(a<=launches.get(k[3],-1)<=b for a,b,text in rec)}
            mode='sync' if len({k[2] for k in group})==1 else 'async'
        result=dict(mode=mode)
        for phase,a,b in [('forward',f_start,f_end),('backward',f_end,b_end)]:
            active=clipped(intervals,a,b)
            busy=clipped(intervals+mem,a,b)
            result[phase+'_span_ms']=(b-a)/1e6
            result[phase+'_kernel_active_ms']=sum(y-x for x,y in active)/1e6
            result[phase+'_no_kernel_ms']=((b-a)-sum(y-x for x,y in active))/1e6
            result[phase+'_gpu_idle_ms']=((b-a)-sum(y-x for x,y in busy))/1e6
            result[phase+'_gpu_idle_percent']=result[phase+'_gpu_idle_ms']/result[phase+'_span_ms']*100
        if mode=='async':
            main=max({k[2] for k in group},key=lambda stream:sum(k[2]==stream for k in group))
            rec_intervals=[(k[0],k[1]) for k in group if k[2]!=main]
            main_backward=clipped([(k[0],k[1]) for k in group if k[2]==main],f_end,b_end)
            result['recovery_kernel_active_ms']=sum(b-a for a,b in union(rec_intervals))/1e6
            result['recovery_any_backward_kernel_overlap_ms']=intersection(rec_intervals,main_backward)/1e6
        steps.append(result)
    with (run/'samples.csv').open(newline='') as handle:
        samples=list(csv.DictReader(handle))
    selected=steps[-len(samples)-2:-2]
    assert [r['mode'] for r in selected]==[r['mode'] for r in samples]
    summary={}
    for mode in ('base','sync','async'):
        values=[r for r in selected if r['mode']==mode]
        summary[mode]={key:statistics.mean(r[key] for r in values) for key in values[0] if key!='mode'}
    return dict(source=str(trace),samples_per_mode={m:sum(r['mode']==m for r in selected) for m in summary},
                summary=summary,steps=selected,
                method='Existing unmodified shared-SM Nsight Systems run. Phases are kernel-bounded: encoder to classifier end; classifier end to final loss transfer. GPU idle means no kernel, memcpy or memset active in this process. Other processes are not measured. Measured sample order is validated; warmups and correctness checks excluded.')


def number(row,key):
    value=row.get(key)
    if value is None:
        raise ValueError('Missing '+key)
    return value


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,default=HERE/'results'/'occupancy')
    parser.add_argument('--trace',type=Path,default=HERE/'build'/'stretch_774m.sqlite')
    parser.add_argument('--run',type=Path,default=HERE/'build'/'stretch_774m_run')
    args=parser.parse_args()
    args.results.mkdir(parents=True,exist_ok=True)
    t=timeline(args.trace,args.run)
    (args.results/'timeline.json').write_text(json.dumps(t,indent=2),encoding='utf-8')
    print(json.dumps({'timeline':t['summary']},indent=2))
    counter_file=args.results/'counters.json'
    if not counter_file.exists():
        return
    data=json.loads(counter_file.read_text())
    fields={
        'occupancy_active_pct':'sm__warps_active.avg.pct_of_peak_sustained_active',
        'occupancy_elapsed_pct':'sm__warps_active.avg.pct_of_peak_sustained_elapsed',
        'sm_busy_pct':'sm__cycles_active.avg.pct_of_peak_sustained_elapsed',
        'sm_sol_pct':'sm__throughput.avg.pct_of_peak_sustained_elapsed',
        'tensor_active_pct':'sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed',
        'dram_sol_pct':'gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed',
        'l2_sol_pct':'lts__throughput.avg.pct_of_peak_sustained_elapsed',
    }
    phases={}
    for name,case in data.items():
        if case['kernel_replay']:
            continue
        row=case['metrics'][0]
        phases[name]={label:number(row,metric) for label,metric in fields.items()}
        phases[name]['profile_range_ms']=number(row,'gpu__time_duration.sum')/1e6
    result=dict(phase_counters=phases,timeline=t['summary'],
                interpretation='Active warp occupancy is not free compute capacity. SM busy is elapsed-cycle duty, SM/DRAM/L2 SOL are pipeline throughput metrics, and tensor activity is a cycle metric. Percentages have different denominators and cannot be added or subtracted to predict overlap. Application-range replay preserves concurrency; block-kernel replay profiles isolated launches.')
    kernels={}
    for name in ('forward_kernels','backward_kernels'):
        if name not in data:
            continue
        rows=data[name]['metrics']
        duration=sum(r['gpu__time_duration.sum'] for r in rows)
        kernels[name]={label:sum(r[metric]*r['gpu__time_duration.sum'] for r in rows)/duration for label,metric in fields.items()}
        kernels[name]['theoretical_occupancy_pct']=sum(r['sm__maximum_warps_per_active_cycle_pct']*r['gpu__time_duration.sum'] for r in rows)/duration
        kernels[name]['kernel_count']=len(rows)
        kernels[name]['serialized_profile_kernel_ms']=duration/1e6
    result['middle_block_kernel_weighted_metrics']=kernels
    limits_file=args.results/'device_limits.json'
    if len(kernels)==2 and limits_file.exists():
        limits=json.loads(limits_file.read_text())
        pair_rows=[]
        forward=data['forward_kernels']['metrics'];backward=data['backward_kernels']['metrics']
        for fi,f in enumerate(forward):
            for bi,b in enumerate(backward):
                shared=sum(r['launch__shared_mem_per_block_static']+r['launch__shared_mem_per_block_dynamic'] for r in (f,b))
                registers=sum(r['launch__registers_per_thread']*r['launch__block_size'] for r in (f,b))
                threads=f['launch__block_size']+b['launch__block_size']
                pair_rows.append(dict(forward_ordinal=fi,backward_ordinal=bi,
                                      shared_bytes=shared,registers_lower_bound=registers,threads=threads,
                                      shared_exceeds_sm=shared>limits['max_shared_memory_bytes_per_sm'],
                                      registers_exceed_sm=registers>limits['max_registers_per_sm'],
                                      threads_exceed_sm=threads>limits['max_threads_per_sm']))
        for row in pair_rows:
            row['impossible_even_with_one_block_each']=any(row[k] for k in ('shared_exceeds_sm','registers_exceed_sm','threads_exceed_sm'))
        with (args.results/'co_residency_bounds.csv').open('w',newline='') as handle:
            writer=csv.DictWriter(handle,fieldnames=list(pair_rows[0]));writer.writeheader();writer.writerows(pair_rows)
        result['co_residency_necessary_bounds']=dict(device_limits=limits,total_kernel_pairs=len(pair_rows),
                shared_memory_impossible_pairs=sum(r['shared_exceeds_sm'] for r in pair_rows),
                resource_impossible_pairs=sum(r['impossible_even_with_one_block_each'] for r in pair_rows),
                note='Optimistic necessary test for one block of each kernel on the same SM. Ignores register/shared-memory allocation rounding and driver-reserved shared memory. Passing is not a guarantee of co-residency; failing proves this pairing cannot co-reside on one SM under these limits. Counts are not time fractions.')
    (args.results/'analysis.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({'phase_counters':phases,'middle_block_kernel_weighted_metrics':kernels},indent=2))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    if phases:
        fig,axis=plt.subplots(figsize=(11,5))
        names=list(phases)
        x=np.arange(len(names))
        keys=['occupancy_active_pct','sm_busy_pct','tensor_active_pct','dram_sol_pct','l2_sol_pct']
        labels=['Active-warp occupancy','SM busy cycles','Tensor pipe active','DRAM throughput','L2 throughput']
        colors=['#64748b','#238b83','#8b5cf6','#e9a23b','#df6275']
        for i,(key,label,color) in enumerate(zip(keys,labels,colors)):
            y=[phases[n][key] for n in names]
            bars=axis.bar(x+(i-2)*0.15,y,0.15,label=label,color=color)
            axis.bar_label(bars,fmt='%.0f',padding=2,fontsize=7)
        axis.set(xticks=x,xticklabels=[n.replace('_','\n') for n in names],ylabel='Percent (metric-specific denominator)',
                 title='774M CUDA: instrumented range counters',ylim=(0,115))
        axis.legend(loc='upper left',fontsize=8,ncol=3)
        axis.set_axisbelow(True);axis.grid(axis='y',alpha=0.2)
        fig.text(0.5,0.02,'Elapsed-cycle percentages include profiler-induced gaps; use the separate timeline for real idle fractions.\n'
                 'These metrics have different denominators; 100 minus occupancy is not available compute capacity.',ha='center',fontsize=8)
        fig.tight_layout(rect=(0,0.09,1,1));fig.savefig(args.results/'occupancy.png',dpi=180);plt.close(fig)
    if len(kernels)==2:
        fig,axes=plt.subplots(2,2,figsize=(12,7))
        for column,name in enumerate(('forward_kernels','backward_kernels')):
            rows=data[name]['metrics'];x=np.arange(len(rows))
            axes[0,column].plot(x,[r[fields['occupancy_active_pct']] for r in rows],'o-',label='Achieved occupancy')
            axes[0,column].plot(x,[r['sm__maximum_warps_per_active_cycle_pct'] for r in rows],'s--',label='Theoretical occupancy')
            axes[0,column].set(title=name.replace('_',' '),ylabel='Active warp occupancy (%)',ylim=(0,105))
            for key,label in [('sm_busy_pct','SM busy'),('tensor_active_pct','Tensor active'),('dram_sol_pct','DRAM'),('l2_sol_pct','L2')]:
                axes[1,column].plot(x,[r[fields[key]] for r in rows],'.-',label=label)
            axes[1,column].set(xlabel='Kernel ordinal in transformer block 18',ylabel='Percent (metric-specific)',ylim=(0,105))
            for axis in axes[:,column]:
                axis.legend(fontsize=8);axis.grid(alpha=0.2)
        fig.suptitle('Representative block: isolated forward versus backward kernels')
        fig.text(0.5,0.01,'Kernel replay serializes launches. These plots describe isolated kernels, not concurrent occupancy.',ha='center',fontsize=9)
        fig.tight_layout(rect=(0,0.04,1,0.96));fig.savefig(args.results/'kernel_occupancy.png',dpi=180);plt.close(fig)


if __name__=='__main__':
    main()
