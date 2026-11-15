"""Compare SM budgets by measured async iteration time, including slower backward."""
import argparse
import csv
import json
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parents[1]
EXE = HERE/'build'/'identical_layers.exe'


def stats(directory):
    validation = json.loads((directory/'validation.json').read_text())
    assert len(validation['checks']) == 9
    assert all(c['exact_mismatches'] == 0 for c in validation['checks'])
    with (directory/'summary.csv').open() as handle:
        summary = {r['mode']: {k: float(v) for k, v in r.items() if k != 'mode'}
                   for r in csv.DictReader(handle)}
    with (directory/'samples.csv').open() as handle:
        samples = list(csv.DictReader(handle))
    rounds = sorted({int(r['round']) for r in samples})
    means = {m: {field: np.array([np.mean([float(r[field]) for r in samples
                                         if r['mode'] == m and int(r['round']) == trial])
                                 for trial in rounds]) for field in ['wall_ms', 'backward_ms']}
             for m in summary}
    rng = np.random.default_rng(42)
    indices = rng.integers(0, len(rounds), (10000, len(rounds)))
    boot = {m: {f: a[indices].mean(axis=1) for f, a in fields.items()} for m, fields in means.items()}
    base, sync, asynchronous = (summary[m] for m in ['base', 'sync', 'async'])
    ratio = asynchronous['wall_ms']/base['wall_ms']
    speedup = 100*(1-asynchronous['wall_ms']/sync['wall_ms'])
    extra = sync['backward_ms']-base['backward_ms']
    saved = sync['backward_ms']-asynchronous['backward_ms']
    return dict(status='valid', directory=str(directory.relative_to(HERE)),
                backward_sms=validation['async_backward_sms'], recovery_sms=validation['async_recovery_sms'],
                disjoint=validation['disjoint_sm_layout_verified'], lookahead=validation['async_lookahead'],
                layers=validation['layers'], width=validation['width'], tokens=validation['tokens'],
                summary=summary, async_base_step_ratio=ratio,
                async_base_step_ratio_ci=np.quantile(boot['async']['wall_ms']/boot['base']['wall_ms'], [.025, .975]).tolist(),
                async_speedup_vs_sync_pct=speedup,
                async_speedup_vs_sync_ci_pct=np.quantile(100*(1-boot['async']['wall_ms']/boot['sync']['wall_ms']), [.025, .975]).tolist(),
                async_extra_backward_pct=100*(asynchronous['backward_ms']/base['backward_ms']-1),
                sync_extra_backward_ms=extra, async_removed_backward_ms=saved,
                fraction_of_observed_extra_backward_removed=saved/extra if extra > 0 else None)


def run(directory, args, recovery, lookahead, rounds, steps):
    directory.mkdir(parents=True, exist_ok=True)
    command = [str(EXE), '--width', str(args.width), '--tokens', str(args.tokens),
               '--layers', str(args.layers), '--recovery-sms', str(recovery),
               '--lookahead', str(lookahead), '--rounds', str(rounds), '--steps', str(steps),
               '--output', str(directory)]
    (directory/'command.json').write_text(json.dumps(command, indent=2))
    print(f'Measuring recovery SMs={recovery or "shared"}, lookahead={lookahead}, {rounds*steps} samples/mode', flush=True)
    with (directory/'run.log').open('w') as handle:
        result = subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT)
    if result.returncode:
        failure = dict(status='failed', directory=str(directory), recovery_sms=recovery, lookahead=lookahead,
                       reason=(directory/'run.log').read_text().splitlines()[-1])
        print(failure['reason'], flush=True)
        return failure
    record = stats(directory)
    print(f'  async/sync speedup {record["async_speedup_vs_sync_pct"]:+.2f}%; '
          f'async backward vs base {record["async_extra_backward_pct"]:+.2f}%; '
          f'async/base iteration ratio {record["async_base_step_ratio"]:.4f}', flush=True)
    return record


def report(output, screen, confirmations):
    valid = [r for r in screen if r['status'] == 'valid']
    def label(r):
        return f'{r["backward_sms"]}B/{r["recovery_sms"]}F' if r['disjoint'] else 'Shared'
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    x = np.arange(len(valid))
    y = [100*(r['async_base_step_ratio']-1) for r in valid]
    colors = ['#3b83bd' if r['disjoint'] else '#777d82' for r in valid]
    axes[0].bar(x, y, color=colors)
    axes[0].set_xticks(x, [label(r)+f'\nlookahead {r["lookahead"]}' for r in valid], rotation=25, ha='right')
    axes[0].set_ylabel('Async iteration overhead above own baseline (%)')
    axes[0].set_title('Screening: accept backward slowdown if total improves')
    if confirmations:
        centers = np.arange(len(confirmations))
        max_value = max(r['summary'][m]['backward_ms'] for r in confirmations for m in ['base','sync','async'])
        for offset, mode, color in [(-.25,'base','#777d82'),(0,'sync','#d58b37'),(.25,'async','#3b83bd')]:
            values = [r['summary'][mode]['backward_ms'] for r in confirmations]
            axes[1].bar(centers+offset, values, .24, color=color, label=mode)
            for i, y_value in enumerate(values):
                axes[1].text(i+offset, y_value+max_value*.02, f'{y_value:.2f}', ha='center', fontsize=8)
        axes[1].set_xticks(centers, [label(r)+f'\nlookahead {r["lookahead"]}' for r in confirmations])
        axes[1].set_ylim(0, max_value*1.20)
        axes[1].set_ylabel('Backward including recovery (ms)')
        axes[1].set_title('Separate 240-sample confirmations')
        axes[1].legend(fontsize=8)
    fig.suptitle('Identical-layer SM allocation: screening gains did not confirm')
    fig.tight_layout()
    fig.savefig(output/'sm_comparison.png', dpi=170)
    plt.close(fig)
    config = confirmations[0] if confirmations else valid[0]
    lines = ['# Calibrated SM allocation for identical layers', '',
             'Backward may slow down if that improves total async time. Single-layer calibration guides the tested allocations; '
             'screening selection minimizes measured async iteration time divided by its own full-device baseline. '
             'Both mode timings are measured within each run to reduce sensitivity to drift between runs.', '',
             f'Network: {config["layers"]} identical Dense -> GELU layers, width {config["width"]}, '
             f'{config["tokens"]} input rows. The GPU has 36 SMs. '
             'Baseline and sync use all 36 SMs. Only async backward/recovery use the disjoint partitions. '
             'Every initial forward uses all 36 SMs. All modes execute the same forward/backward functions and the same recovery work.', '',
             'Lookahead 1 primes one discarded layer. Lookahead 2 primes two discarded layers using the same two buffers, '
             'then refills a buffer when its prior backward has consumed it. It can hide recovery across two backward layers in steady state. '
             'Ready/consumed events protect every buffer. Recovery remains serial within its own stream.', '',
             '| Async allocation | Lookahead | Async iteration ms | Async overhead vs baseline % | Async faster than sync % |',
             '| --- | ---: | ---: | ---: | ---: |']
    for r in valid:
        lines.append(f'| {label(r)} | {r["lookahead"]} | {r["summary"]["async"]["wall_ms"]:.3f} | '
                     f'{100*(r["async_base_step_ratio"]-1):.2f} | {r["async_speedup_vs_sync_pct"]:.2f} |')
    lines += ['', 'Each screen uses six balanced rounds and 36 samples/mode. Configurations run sequentially; '
              'their screening differences are exploratory, not paired causal estimates across allocations.', '',
              '## Separate confirmations', '']
    for r in confirmations:
        lines += [f'### {label(r)}, lookahead {r["lookahead"]}', '',
                  '| Mode | Forward ms | Backward ms | Full iteration ms |',
                  '| --- | ---: | ---: | ---: |']
        for mode in ['base', 'sync', 'async']:
            v = r['summary'][mode]
            lines.append(f'| {mode} | {v["forward_ms"]:.3f} | {v["backward_ms"]:.3f} | {v["wall_ms"]:.3f} |')
        ci = r['async_speedup_vs_sync_ci_pct']
        ratio_ci = r['async_base_step_ratio_ci']
        lines += ['', f'Async speedup vs sync: {r["async_speedup_vs_sync_pct"]:.2f}% '
                  f'(paired-round 95% interval {ci[0]:.2f} to {ci[1]:.2f}%). '
                  f'Async iteration overhead vs baseline: {100*(r["async_base_step_ratio"]-1):.2f}% '
                  f'({100*(ratio_ci[0]-1):.2f} to {100*(ratio_ci[1]-1):.2f}%). '
                  f'Async backward remains {r["async_extra_backward_pct"]:.2f}% above baseline. '
                  f'It removes {100*r["fraction_of_observed_extra_backward_removed"]:.1f}% of the observed extra sync backward time. '
                  'Each confirmation uses 24 balanced rounds and 240 samples per mode.', '']
    lines += ['## Interpretation', '',
              'Full hiding was not achieved. The apparent shared-stream screening gain did not reproduce in the separate confirmation. '
              'Both confirmation intervals for async speedup versus sync include zero, so these runs do not establish a reliable speed advantage. '
              'In both confirmations async iteration time remains clearly above baseline. '
              'The 24-backward/12-forward proposal was tested with both lookahead settings and was slower than its sync control in screening. '
              'The results apply to the tested dimensions, kernels and Windows GPU driver, and do not establish an optimum over all shapes or schedules.', '',
              '[Comparison graph](sm_comparison.png) | [Screening data](screening.json) | [Confirmation data](confirmation.json) | '
              '[Single-layer calibration curve](../sm_calibration/width1024_rows128/calibration.png) | '
              '[Calibration data](../sm_calibration/width1024_rows128/calibration.json)', '',
              'Every valid run checked all parameter gradients and final outputs exactly for three inputs before timing. '
              'Physical SM-ID probes verified every partition count and that forward/backward SM sets were disjoint. '
              'No gradient tolerances were relaxed. Partitioning SMs does not isolate cache or DRAM bandwidth.', '',
              'The single-layer calibration repeatedly reuses one layer and can benefit from warm caches. '
              'Four randomized trials bracket every allocation with full-device measurements. '
              'Calibration input gradients, parameter gradients and output are checked exactly for every allocation. '
              'Latency curves and raw calibration data are saved alongside this experiment.', '',
              'This experiment measures end-to-end timing and readiness through dependency events. It does not by itself quantify '
              'physical kernel overlap percentages or identify which shared hardware resource limits any remaining slowdown.', '',
              'References: [CUDA 12.4 Green Contexts](https://docs.nvidia.com/cuda/archive/12.4.0/cuda-driver-api/group__CUDA__GREEN__CONTEXTS.html).', '']
    fence = chr(96)*3
    lines += ['Reproduce:', '', fence+'powershell', r'.\experiments\01_native_cuda_checkpointing\build.ps1 -Identical',
              r'.\experiments\01_native_cuda_checkpointing\.venv\Scripts\python.exe experiments/01_native_cuda_checkpointing/analysis/calibrate_identical.py --width 1024 --tokens 128 --layers 64 --output experiments/01_native_cuda_checkpointing/results/identical_layers/sm_calibration/width1024_rows128',
              r'.\experiments\01_native_cuda_checkpointing\.venv\Scripts\python.exe experiments/01_native_cuda_checkpointing/analysis/optimize_identical_sms.py',
              fence]
    (output/'report.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--width', type=int, default=1024)
    parser.add_argument('--tokens', type=int, default=128)
    parser.add_argument('--layers', type=int, default=64)
    parser.add_argument('--output', type=Path, default=HERE/'results'/'identical_layers'/'sm_optimization')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cases = [(12,2), (0,1), (0,2), (4,2), (6,2), (8,2), (16,2), (12,1)]
    screen = []
    for recovery, lookahead in cases:
        name = f'forward{recovery}_ahead{lookahead}' if recovery else f'shared_ahead{lookahead}'
        directory = args.output/'screen'/name
        if args.resume and (directory/'summary.csv').exists():
            result = stats(directory)
        else:
            result = run(directory, args, recovery, lookahead, 6, 6)
        screen.append(result)
        (args.output/'screening.json').write_text(json.dumps(screen, indent=2))
    valid = [r for r in screen if r['status'] == 'valid']
    winner = min(valid, key=lambda r: r['async_base_step_ratio'])
    comparison = min([r for r in valid if r['disjoint'] != winner['disjoint']],
                     key=lambda r: r['async_base_step_ratio'])
    confirmations = []
    for name, candidate in [('winner', winner), ('comparison', comparison)]:
        recovery = candidate['recovery_sms'] if candidate['disjoint'] else 0
        result = run(args.output/'confirmation'/name, args, recovery, candidate['lookahead'], 24, 10)
        if result['status'] != 'valid':
            raise RuntimeError('Confirmation failed: '+str(result))
        confirmations.append(result)
        (args.output/'confirmation.json').write_text(json.dumps(confirmations, indent=2))
    report(args.output, screen, confirmations)


if __name__ == '__main__':
    main()
