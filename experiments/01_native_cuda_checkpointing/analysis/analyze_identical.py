"""Plot the identical-layer benchmark and verify that launch configurations repeat."""
import argparse
import csv
import json
import shutil
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from measure_occupancy import parse_csv

HERE = Path(__file__).resolve().parents[1]
METRICS = ['launch__grid_size', 'launch__block_size', 'launch__registers_per_thread',
           'launch__shared_mem_per_block_static', 'launch__shared_mem_per_block_dynamic',
           'launch__waves_per_multiprocessor', 'launch__occupancy_limit_registers',
           'launch__occupancy_limit_shared_mem', 'launch__occupancy_limit_warps',
           'launch__occupancy_limit_blocks']


def collect(directory, validation, executable=None):
    command = [shutil.which('ncu'), '--profile-from-start', 'off', '--metrics', ','.join(METRICS),
               '--clock-control', 'none', '--cache-control', 'none',
               '--csv', '--page', 'raw', '--print-units', 'base',
               str(executable or HERE/'build'/'identical_layers.exe'), '--profile-launches',
               '--layers', str(validation['layers']), '--width', str(validation['width']),
               '--tokens', str(validation['tokens']), '--output', str(directory/'launch_check')]
    (directory/'launch_command.json').write_text(json.dumps(command, indent=2))
    print('Collecting launch metadata for one baseline step', flush=True)
    raw_path = directory/'launches_raw.txt'
    with raw_path.open('w') as handle:
        subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT, check=True)
    rows = parse_csv(raw_path.read_text(), METRICS)
    separator = [i for i, r in enumerate(rows) if 'fill_terminal_gradient' in r['kernel']]
    assert len(separator) == 1
    cut = separator[0]
    phases = {'forward': rows[:cut], 'backward': rows[cut+1:]}
    record = []
    for phase, group in phases.items():
        assert len(group) % validation['layers'] == 0
        count = len(group)//validation['layers']
        assert count > 0
        first = [{k: v for k, v in r.items() if k != 'id'} for r in group[:count]]
        for layer in range(validation['layers']):
            actual = [{k: v for k, v in r.items() if k != 'id'} for r in group[layer*count:(layer+1)*count]]
            assert actual == first, f'{phase} layer {layer}: launch configuration differs'
        for index, row in enumerate(group[:count]):
            record.append(dict(phase=phase, kernel_index=index, kernel=row['kernel'],
                               blocks=int(row['launch__grid_size']),
                               threads_per_block=int(row['launch__block_size']),
                               launched_threads=int(row['launch__grid_size']*row['launch__block_size']),
                               registers_per_thread=int(row['launch__registers_per_thread']),
                               shared_bytes_per_block=int(row['launch__shared_mem_per_block_static']+
                                                          row['launch__shared_mem_per_block_dynamic']),
                               waves=row['launch__waves_per_multiprocessor']))
    with (directory/'kernel_launches.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(record[0]))
        writer.writeheader()
        writer.writerows(record)
    (directory/'launches.json').write_text(json.dumps(
        dict(note='Launch metadata only. Identical kernel names and configurations verified in every layer of one baseline step.',
             layers_verified=validation['layers'], representative_kernels=record, raw_rows=rows), indent=2))
    print(f'Verified launch configurations repeat across all {validation["layers"]} layers', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=HERE/'results'/'identical_layers')
    parser.add_argument('--collect-launches', action='store_true')
    args = parser.parse_args()
    p = args.results
    validation = json.loads((p/'validation.json').read_text())
    assert all(c['exact_mismatches'] == 0 for c in validation['checks'])
    if args.collect_launches:
        collect(p, validation)
    with (p/'summary.csv').open() as handle:
        summary = {r['mode']: {k: float(v) for k, v in r.items() if k != 'mode'}
                   for r in csv.DictReader(handle)}
    with (p/'samples.csv').open() as handle:
        samples = list(csv.DictReader(handle))
    rounds = sorted({int(r['round']) for r in samples})
    means = {mode: {field: np.array([np.mean([float(r[field]) for r in samples
                                            if r['mode'] == mode and int(r['round']) == index])
                                    for index in rounds])
                    for field in ['wall_ms', 'forward_ms', 'backward_ms']}
             for mode in summary}
    rng = np.random.default_rng(42)
    indices = rng.integers(0, len(rounds), (10000, len(rounds)))
    b = {m: means[m]['backward_ms'][indices].mean(axis=1) for m in means}
    wall = {m: means[m]['wall_ms'][indices].mean(axis=1) for m in means}
    base, sync, asynchronous = (summary[m] for m in ['base', 'sync', 'async'])
    extra = sync['backward_ms']-base['backward_ms']
    saved = sync['backward_ms']-asynchronous['backward_ms']
    result = dict(summary=summary, layers=validation['layers'], width=validation['width'],
                  tokens=validation['tokens'], rounds=len(rounds),
                  sync_extra_backward_ms=extra,
                  sync_extra_backward_ci_ms=np.quantile(b['sync']-b['base'], [.025, .975]).tolist(),
                  async_saved_backward_ms=saved,
                  async_saved_backward_ci_ms=np.quantile(b['sync']-b['async'], [.025, .975]).tolist(),
                  observed_extra_backward_removed_fraction=saved/extra if extra > 0 else None,
                  async_step_speedup_pct=100*(1-asynchronous['wall_ms']/sync['wall_ms']),
                  async_step_speedup_ci_pct=np.quantile(100*(1-wall['async']/wall['sync']), [.025, .975]).tolist(),
                  ideal_sync_backward_ms=base['backward_ms']+.5*base['forward_ms'],
                  note='Intervals resample paired rounds. Layer shapes repeat, with independent fixed weights. This is an overlap microbenchmark, not GPT-2 or a paper reproduction.')
    (p/'analysis.json').write_text(json.dumps(result, indent=2))
    modes, labels = ['base', 'sync', 'async'], ['Baseline', 'Sync', 'Async']
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.7))
    for ax, field, title in zip(axes, ['wall_ms', 'backward_ms'], ['Full forward + backward', 'Backward including recovery']):
        values = [summary[m][field] for m in modes]
        ax.bar(labels, values, color=['#777d82', '#d58b37', '#3b83bd'])
        for i, value in enumerate(values):
            ax.text(i, value+max(values)*.018, f'{value:.3f}', ha='center')
        ax.set_ylim(0, max(values)*1.20)
        ax.set_ylabel('Mean time (ms)')
        ax.set_title(title)
    axes[1].axhline(result['ideal_sync_backward_ms'], linestyle='--', color='#855c91',
                    label='Baseline backward + 0.5 x forward')
    axes[1].legend(fontsize=7, loc='upper left')
    fig.suptitle(f'{validation["layers"]} identical Dense -> GELU layers; {validation["tokens"]} rows x {validation["width"]} width')
    fig.text(.5, .01, f'{int(base["samples"])} samples/mode; balanced mode orders; BF16 tensors and FP32 GEMM accumulation',
             ha='center', fontsize=8)
    fig.tight_layout(rect=(0, .03, 1, .96))
    fig.savefig(p/'bar_graph.png', dpi=170)
    plt.close(fig)
    lines = ['# Identical-layer checkpoint experiment', '',
             f'{validation["layers"]} repeated Dense -> GELU layers, each mapping '
             f'{validation["tokens"]} x {validation["width"]} to the same shape. '
             'Every layer has independent fixed weights of the same shape. All use the same forward function and backward function. '
             'There are no embedding, attention, normalization, bias, or output-head operations.', '',
             'Baseline stores pre-GELU activations for every layer. Sync and async store odd-layer intermediates and recover even layers. '
             'All retain layer-boundary inputs. Two recovery buffers are protected by ready/consumed events. '
             'Both checkpoint modes execute the complete same forward computation for every discarded layer. '
             'Async overlaps recovery of an even layer with backward of the layer above it. '
             'Forward and backward streams have separate cuBLASLt handles and workspaces.', '',
             '| Mode | Forward ms | Backward ms | Full iteration ms |',
             '| --- | ---: | ---: | ---: |']
    for m, label in zip(modes, labels):
        r = summary[m]
        lines.append(f'| {label} | {r["forward_ms"]:.3f} | {r["backward_ms"]:.3f} | {r["wall_ms"]:.3f} |')
    lines += ['', f'Sync adds {extra:.3f} ms backward time. Async removes {saved:.3f} ms of that observed difference. '
              f'Async is {result["async_step_speedup_pct"]:.2f}% faster than sync over the full iteration '
              f'(paired-round 95% interval {result["async_step_speedup_ci_pct"][0]:.2f} to {result["async_step_speedup_ci_pct"][1]:.2f}%). '
              'A negative saving means async was slower. Counts and timings alone do not establish which hardware resource is limiting.', '',
              f'The comparison uses {len(rounds)} balanced rounds, {int(base["samples"])} samples per mode, and ten warmup steps per mode. '
              f'For three distinct inputs, all {validation["parameters"]:,} parameter gradients and '
              f'{validation["tokens"]*validation["width"]:,} final output elements matched baseline exactly. '
              'The objective is mean(final output), its terminal gradient is 1/element_count, and weights remain fixed. '
              'These checks validate scheduling against the same native kernels; they are not an independent gradient derivation. '
              'CUDA events measure forward and backward; synchronized wall time covers both and CPU submission overhead. '
              'Initialization, validation, input upload, and optimizer work are excluded.', '',
              '[Bar graph](results/identical_layers/bar_graph.png) | [Raw samples](results/identical_layers/samples.csv) | '
              '[Analysis and intervals](results/identical_layers/analysis.json)', '']
    if (p/'launches.json').exists():
        launch_data = json.loads((p/'launches.json').read_text())
        lines += [f'Launch metadata confirms the same kernel names and configurations repeat across all {launch_data["layers_verified"]} layers '
                  'in a separate baseline capture. Forward and backward have different operations; each repeats consistently across layers. '
                  'No profiler timings are used in the bar graph.', '',
                  '| Phase / kernel ordinal | Blocks | Threads/block | Total launched threads | Kernel residency waves |',
                  '| --- | ---: | ---: | ---: | ---: |']
        for k in launch_data['representative_kernels']:
            lines.append(f'| {k["phase"]} / {k["kernel_index"]} | {k["blocks"]} | {k["threads_per_block"]} | {k["launched_threads"]:,} | {k["waves"]:.2f} |')
        lines += ['', '[Full kernel names and resources](results/identical_layers/kernel_launches.csv). '
                  'Sums of sequential kernel launch counts are not concurrent occupancy. '
                  'Use each actual launch to assess wave fitting and overlap.', '']
    fence = chr(96)*3
    lines += ['Reproduce from the repository root:', '', fence+'powershell',
              r'.\experiments\01_native_cuda_checkpointing\build.ps1 -Identical',
              r'.\experiments\01_native_cuda_checkpointing\build\identical_layers.exe',
              r'.\experiments\01_native_cuda_checkpointing\.venv\Scripts\python.exe experiments/01_native_cuda_checkpointing/analysis/analyze_identical.py --collect-launches',
              fence, '', 'Use --width, --tokens, --layers and --output to configure this controlled workload. '
              'This initial run does not claim an optimal shape for overlap.']
    (HERE/'identical_layers.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
