"""Collect phase occupancy without serializing overlap, plus isolated block kernels."""
import argparse
import csv
import io
import json
import shutil
import subprocess
from pathlib import Path

HERE=Path(__file__).resolve().parents[1]
PHASE_METRICS=[
    'gpu__time_duration.sum',
    'sm__warps_active.avg.pct_of_peak_sustained_active',
    'sm__warps_active.avg.pct_of_peak_sustained_elapsed',
    'sm__cycles_active.avg.pct_of_peak_sustained_elapsed',
    'sm__throughput.avg.pct_of_peak_sustained_elapsed',
    'sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed',
    'gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed',
    'lts__throughput.avg.pct_of_peak_sustained_elapsed',
    'dram__bytes_read.sum','dram__bytes_write.sum']
KERNEL_METRICS=PHASE_METRICS+[
    'launch__registers_per_thread','launch__shared_mem_per_block_static',
    'launch__shared_mem_per_block_dynamic','launch__block_size','launch__grid_size',
    'launch__waves_per_multiprocessor','launch__occupancy_limit_registers',
    'launch__occupancy_limit_shared_mem','launch__occupancy_limit_warps',
    'launch__occupancy_limit_blocks','sm__maximum_warps_per_active_cycle_pct']
CASES={
    'forward':('forward','base',False),
    'backward':('backward','base',False),
    'concurrent_backward':('backward','async',False),
    'hybrid_backward':('backward','async',True),
    'forward_kernels':('forward','base',False),
    'backward_kernels':('backward','base',False),
}


def parse_csv(report,metrics):
    lines=report.splitlines()
    index=next((i for i,line in enumerate(lines) if line.startswith('"ID","Process ID"')),None)
    if index is None:
        raise RuntimeError('No metric CSV header: '+report[-2000:])
    table=list(csv.DictReader(io.StringIO('\n'.join(lines[index:]))))
    rows=[]
    for row in table:
        if not row.get('ID','').isdigit():
            continue
        result={'id':int(row['ID']),'kernel':row['Kernel Name']}
        for metric in metrics:
            value=row.get(metric,'').replace(',','')
            if value in ('','n/a','nan'):
                result[metric]=None
            else:
                result[metric]=float(value)
        rows.append(result)
    if not rows:
        raise RuntimeError('No profiled rows')
    for row in rows:
        missing=[m for m in metrics if row[m] is None]
        if missing:
            raise RuntimeError('Missing metrics: '+str(missing))
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases',nargs='+',choices=CASES,default=list(CASES))
    parser.add_argument('--output',type=Path,default=HERE/'results'/'occupancy')
    parser.add_argument('--ncu',default=shutil.which('ncu'))
    args=parser.parse_args()
    if not args.ncu:
        raise RuntimeError('Nsight Compute is required')
    args.output.mkdir(parents=True,exist_ok=True)
    destination=args.output/'counters.json'
    data=json.loads(destination.read_text()) if destination.exists() else {}
    for name in args.cases:
        phase,mode,hybrid=CASES[name]
        kernel_case=name.endswith('_kernels')
        run_directory=args.output/'runs'/name
        metrics=KERNEL_METRICS if kernel_case else PHASE_METRICS
        command=[args.ncu,'--replay-mode','kernel' if kernel_case else 'app-range',
                 '--metrics',','.join(metrics),'--clock-control','none','--cache-control','none',
                 '--csv','--page','raw','--print-units','base']
        if kernel_case:
            label='Forward 18/' if phase=='forward' else 'Backward 18/'
            command+=['--profile-from-start','off','--nvtx','--nvtx-include',label]
        command+=[str((HERE/'build'/'benchmark.exe').resolve()),'--model','d36',
                  '--profile-phase',phase,'--profile-mode',mode,'--output',str(run_directory)]
        if hybrid:
            command+=['--sm-policy','hybrid','--recovery-sms','4']
        print('Collecting '+name,flush=True)
        raw_path=args.output/(name+'_raw.txt')
        with raw_path.open('wb') as handle:
            result=subprocess.run(command,stdout=handle,stderr=subprocess.STDOUT)
        report=raw_path.read_text(encoding='utf-8',errors='replace')
        if result.returncode or '==ERROR==' in report:
            raise RuntimeError(report[-4000:])
        actual_directory=run_directory/'hybrid_4' if hybrid else run_directory
        validation=json.loads((actual_directory/'profile_validation.json').read_text())
        assert validation['exact_gradient_mismatches']==0
        rows=parse_csv(report,metrics)
        if not kernel_case:
            assert len(rows)==1
        data[name]={'phase':phase,'mode':mode,'hybrid':hybrid,'kernel_replay':kernel_case,
                    'metrics':rows,'profile_validation':validation,'command':command}
        destination.write_text(json.dumps(data,indent=2),encoding='utf-8')
        print(name+': '+str(len(rows))+' metric rows; exact profile gradients passed',flush=True)
        if not kernel_case:
            print(json.dumps(rows[0]),flush=True)


if __name__=='__main__':
    main()
