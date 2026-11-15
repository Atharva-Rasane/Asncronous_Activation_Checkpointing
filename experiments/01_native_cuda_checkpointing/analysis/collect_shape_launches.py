"""Collect launch metadata for one block; no hardware-counter metrics or phase replay."""
import argparse
import json
import shutil
import subprocess
from pathlib import Path

from measure_occupancy import parse_csv

HERE = Path(__file__).resolve().parents[1]
METRICS = ['launch__registers_per_thread', 'launch__shared_mem_per_block_static',
           'launch__shared_mem_per_block_dynamic', 'launch__block_size',
           'launch__grid_size', 'launch__waves_per_multiprocessor',
           'launch__occupancy_limit_registers', 'launch__occupancy_limit_shared_mem',
           'launch__occupancy_limit_warps', 'launch__occupancy_limit_blocks']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default='d6')
    parser.add_argument('--sequence-length', type=int, default=128)
    parser.add_argument('--output', type=Path, default=HERE/'results'/'shape_sweep'/'launches')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    data = dict(model=args.model, sequence_length=args.sequence_length,
                note='Isolated launch metadata. Waves use kernel-specific residency; these are not concurrent occupancy measurements.', phases={})
    layer = int(args.model[1:])//2
    for phase in ('forward', 'backward'):
        command = [shutil.which('ncu'), '--profile-from-start', 'off', '--nvtx',
                   '--nvtx-include', f'{phase.title()} {layer}/',
                   '--metrics', ','.join(METRICS), '--clock-control', 'none',
                   '--cache-control', 'none', '--csv', '--page', 'raw', '--print-units', 'base',
                   str(HERE/'build'/'benchmark.exe'), '--model', args.model,
                   '--sequence-length', str(args.sequence_length), '--profile-phase', phase,
                   '--profile-mode', 'base', '--output', str(args.output/phase)]
        print(f'Collecting {phase} launch metadata only', flush=True)
        path = args.output/f'{phase}_raw.txt'
        with path.open('w') as handle:
            subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT, check=True)
        rows = parse_csv(path.read_text(), METRICS)
        validation = json.loads((args.output/phase/'profile_validation.json').read_text())
        assert validation['exact_gradient_mismatches'] == 0
        data['phases'][phase] = dict(kernels=rows, validation=validation, command=command)
        (args.output/'launches.json').write_text(json.dumps(data, indent=2))
        print(f'{phase}: {len(rows)} launches', flush=True)


if __name__ == '__main__':
    main()
