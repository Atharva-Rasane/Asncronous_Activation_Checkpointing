"""Find the smallest SM budget preserving isolated backward speed, then measure async."""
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


def execute(command, directory):
    directory.mkdir(parents=True, exist_ok=True)
    (directory/'command.json').write_text(json.dumps(command, indent=2))
    with (directory/'run.log').open('w') as handle:
        subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT, check=True)


def analyze(directory, tolerance):
    config = json.loads((directory/'calibration_config.json').read_text())
    with (directory/'calibration_samples.csv').open() as handle:
        samples = list(csv.DictReader(handle))
    with (directory/'calibration_validation.csv').open() as handle:
        checks = list(csv.DictReader(handle))
    assert all(int(r['exact_mismatches']) == 0 for r in checks)
    counts = sorted({int(r['actual_sms']) for r in samples if r['role'] == 'target'})
    trials = sorted({int(r['trial']) for r in samples})
    rng = np.random.default_rng(42)
    indices = rng.integers(0, len(trials), (10000, len(trials)))
    records = []
    for phase in ['forward', 'backward']:
        for sms in counts:
            means, ratios = [], []
            for trial in trials:
                target = [r for r in samples if r['phase'] == phase and r['role'] == 'target'
                          and int(r['trial']) == trial and int(r['actual_sms']) == sms]
                positions = sorted({int(r['position']) for r in target})
                local_means, local_ratios = [], []
                for position in positions:
                    group = [float(r['ms']) for r in target if int(r['position']) == position]
                    full = [float(r['ms']) for r in samples if r['phase'] == phase and r['role'] != 'target'
                            and int(r['trial']) == trial and int(r['position']) == position]
                    local_means.append(np.mean(group))
                    local_ratios.append(np.mean(group)/np.mean(full))
                means.append(float(np.mean(local_means)))
                ratios.append(float(np.mean(local_ratios)))
            means, ratios = np.array(means), np.array(ratios)
            if sms == config['device_sms']:
                ratios = np.ones_like(ratios)  # Full GPU is the reference by definition.
            boot = ratios[indices].mean(axis=1)
            interval = np.quantile(boot, [.025, .975]).tolist()
            records.append(dict(phase=phase, sms=sms, mean_ms=float(means.mean()),
                                mean_ms_by_trial=means.tolist(), relative_latency=float(ratios.mean()),
                                relative_latency_ci=interval,
                                preserves_speed=interval[1] <= 1+tolerance/100))
    minimum = {phase: min(r['sms'] for r in records if r['phase'] == phase and r['preserves_speed'])
               for phase in ['forward', 'backward']}
    backward_sms = minimum['backward']
    remaining = config['device_sms']-backward_sms
    b = next(r for r in records if r['phase'] == 'backward' and r['sms'] == backward_sms)
    f = next((r for r in records if r['phase'] == 'forward' and r['sms'] == remaining), None)
    result = dict(config=config, speed_tolerance_pct=tolerance,
                  selection='Smallest backward SM count whose upper paired-trial 95% relative latency bound is within tolerance of full GPU.',
                  minimum_sms=minimum, backward_sms=backward_sms, remaining_sms=remaining,
                  forward_on_remaining_ms=f['mean_ms'] if f else None,
                  backward_on_selected_ms=b['mean_ms'],
                  one_backward_window_can_cover_recovery=(f['mean_ms'] <= b['mean_ms']) if f else False,
                  two_backward_throughput_can_cover_recovery=(f['mean_ms'] <= 2*b['mean_ms']) if f else False,
                  note='Isolated single-layer calibration uses repeated layer-0 weights and inputs, including warm cache effects. A full network is measured separately. Shared DRAM/cache and green-context scheduling can still change concurrent speed.',
                  measurements=records)
    (directory/'calibration.json').write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k not in ['measurements', 'note', 'selection']}, indent=2), flush=True)
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for phase, color in [('forward', '#d58b37'), ('backward', '#3b83bd')]:
        rows = [r for r in records if r['phase'] == phase]
        x = [r['sms'] for r in rows]
        y = [r['relative_latency'] for r in rows]
        ax.plot(x, y, 'o-', color=color, label=phase.title())
    ax.axhline(1+tolerance/100, color='#777777', linestyle='--', label=f'Within {tolerance:g}% of full GPU')
    ax.set(xlabel='SMs available to the isolated layer', ylabel='Latency / full-GPU latency',
           title=f'Single Dense -> GELU layer, {config["tokens"]} rows x {config["width"]} width')
    ax.set_xticks(counts)
    ax.set_yscale('log')
    ax.set_ylim(.8, max(r['relative_latency'] for r in records)*1.05)
    ax.grid(alpha=.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(directory/'calibration.png', dpi=170)
    plt.close(fig)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--width', type=int, default=2048)
    parser.add_argument('--tokens', type=int, default=2048)
    parser.add_argument('--layers', type=int, default=16)
    parser.add_argument('--tolerance-pct', type=float, default=3)
    parser.add_argument('--output', type=Path, default=HERE/'results'/'identical_layers'/'sm_calibration')
    parser.add_argument('--analyze-only', action='store_true')
    parser.add_argument('--measure-network', action='store_true')
    args = parser.parse_args()
    if not args.analyze_only:
        print(f'Calibrating width={args.width}, rows={args.tokens}', flush=True)
        execute([str(EXE), '--calibrate-sms', '--width', str(args.width),
                 '--tokens', str(args.tokens), '--output', str(args.output)], args.output)
    result = analyze(args.output, args.tolerance_pct)
    if args.measure_network:
        if result['remaining_sms'] < 4:
            print('No disjoint split preserves backward speed with at least four SMs left for forward.', flush=True)
            return
        for name, recovery_sms in [('shared', 0), ('calibrated_split', result['remaining_sms'])]:
            directory = args.output/name
            print(f'Measuring network: {name}, {recovery_sms} reserved recovery SMs', flush=True)
            execute([str(EXE), '--width', str(args.width), '--tokens', str(args.tokens),
                     '--layers', str(args.layers), '--recovery-sms', str(recovery_sms),
                     '--rounds', '24', '--steps', '10', '--output', str(directory)], directory)


if __name__ == '__main__':
    main()
