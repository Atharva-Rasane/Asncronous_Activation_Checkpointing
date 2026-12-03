"""Measure recovery/backward kernel overlap in a tiny_async Nsight Systems trace."""
import argparse
import json
import sqlite3
from pathlib import Path


def union(intervals):
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def intersection(a, b):
    return sum(max(0, min(y, v)-max(x, u)) for x, y in union(a)
               for u, v in union(b) if x < v and u < y)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', type=Path)
    parser.add_argument('--results', type=Path, default=Path(__file__).resolve().parents[1]/'results'/'tiny_async')
    args = parser.parse_args()
    config = json.loads((args.results/'validation.json').read_text())
    db = sqlite3.connect(f'file:{args.trace.resolve().as_posix()}?mode=ro', uri=True)
    strings = dict(db.execute('SELECT id,value FROM StringIds'))
    ranges = db.execute("SELECT start,end,text FROM NVTX_EVENTS WHERE end IS NOT NULL AND text LIKE 'Iteration %' ORDER BY start").fetchall()
    kernels = [dict(start=a, end=b, stream=stream, name=strings[name]) for a, b, stream, name in
               db.execute('SELECT start,end,streamId,demangledName FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start')]
    db.close()
    assert len(ranges) == config['iterations'], (len(ranges), config['iterations'])
    results = []
    for start, end, label in ranges:
        group = [k for k in kernels if start <= k['start'] and k['end'] <= end]
        gelu = [k for k in group if 'gelu_forward_kernel' in k['name']]
        assert len(gelu) == config['layers']+config['checkpointed_layers'], (label, len(gelu))
        forward_end = gelu[config['layers']-1]['end']
        recovery = [k for k in group if k['start'] >= forward_end and
                    any(name in k['name'] for name in ['quantize_fp8(', 'e4m3', 'gelu_forward_kernel'])]
        backward = [k for k in group if k['start'] >= forward_end and
                    ('gelu_backward' in k['name'] or ('gemm' in k['name'].lower() and 'e4m3' not in k['name']))]
        assert recovery and backward
        rec_intervals = [(k['start'], k['end']) for k in recovery]
        back_intervals = [(k['start'], k['end']) for k in backward]
        gemm_overlap = intersection([(k['start'], k['end']) for k in recovery if 'e4m3' in k['name']],
                                    [(k['start'], k['end']) for k in backward if 'gemm' in k['name'].lower()])
        results.append(dict(iteration=int(label.split()[-1]), kernels=len(group),
                            recovery_kernel_active_us=sum(b-a for a, b in union(rec_intervals))/1000,
                            backward_kernel_active_us=sum(b-a for a, b in union(back_intervals))/1000,
                            physical_recovery_backward_overlap_us=intersection(rec_intervals, back_intervals)/1000,
                            fp8_fp16_gemm_overlap_us=gemm_overlap/1000,
                            observed_stream_ids=sorted({k['stream'] for k in group})))
    summary = dict(iterations=len(results),
                   iterations_with_physical_overlap=sum(r['physical_recovery_backward_overlap_us'] > 0 for r in results),
                   iterations_with_gemm_overlap=sum(r['fp8_fp16_gemm_overlap_us'] > 0 for r in results),
                   mean_physical_overlap_us=sum(r['physical_recovery_backward_overlap_us'] for r in results)/len(results),
                   mean_fp8_fp16_gemm_overlap_us=sum(r['fp8_fp16_gemm_overlap_us'] for r in results)/len(results),
                   minimum_physical_overlap_us=min(r['physical_recovery_backward_overlap_us'] for r in results))
    data = dict(trace=str(args.trace.resolve()), summary=summary, iterations=results,
                method='Intersection of unions of actual GPU kernel timestamps. Recovery begins after the last initial-forward GELU kernel. Backward includes only GELU derivative and FP16 GEMMs; terminal-gradient initialization is excluded. These are profiled concurrency measurements, not a speedup estimate.')
    (args.results/'overlap.json').write_text(json.dumps(data, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
