"""Screen model/token shapes for async checkpoint speed, using paired mode orders."""
import argparse
import csv
import json
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]


def comparison(directory):
    with (directory / 'summary.csv').open() as handle:
        summary = {r['mode']: {k: float(v) for k, v in r.items() if k != 'mode'}
                   for r in csv.DictReader(handle)}
    with (directory / 'samples.csv').open() as handle:
        samples = list(csv.DictReader(handle))
    rounds = sorted({int(r['round']) for r in samples})
    means = {mode: np.array([np.mean([float(r['wall_ms']) for r in samples
                                     if r['mode'] == mode and int(r['round']) == index])
                            for index in rounds]) for mode in summary}
    rng = np.random.default_rng(42)
    indices = rng.integers(0, len(rounds), (10000, len(rounds)))
    boot = 100 * (1 - means['async'][indices].mean(axis=1) / means['sync'][indices].mean(axis=1))
    backward = {mode: np.array([np.mean([float(r['backward_ms']) for r in samples
                                       if r['mode'] == mode and int(r['round']) == index])
                               for index in rounds]) for mode in summary}
    boot_b = {m: values[indices].mean(axis=1) for m, values in backward.items()}
    base, sync, asynchronous = (summary[m] for m in ('base', 'sync', 'async'))
    extra = sync['backward_ms'] - base['backward_ms']
    validation = json.loads((directory / 'validation.json').read_text())
    return dict(status='valid', model=validation['model_descriptor'], channels=validation['channels'],
                layers=validation['layers'], parameters=validation['parameter_elements'],
                batch=validation['batch_size'], sequence=validation['sequence_length'],
                samples_per_mode=int(base['samples']), summary=summary,
                async_speedup_vs_sync_pct=100*(1-asynchronous['wall_ms']/sync['wall_ms']),
                async_speedup_ci_pct=np.quantile(boot, [.025, .975]).tolist(),
                sync_extra_backward_ms=extra,
                sync_extra_backward_ci_ms=np.quantile(boot_b['sync']-boot_b['base'], [.025, .975]).tolist(),
                async_saved_backward_ms=sync['backward_ms']-asynchronous['backward_ms'],
                async_saved_backward_ci_ms=np.quantile(boot_b['sync']-boot_b['async'], [.025, .975]).tolist(),
                async_backward_over_base_pct=100*(asynchronous['backward_ms']/base['backward_ms']-1),
                sync_backward_over_base_pct=100*(sync['backward_ms']/base['backward_ms']-1),
                fraction_of_sync_extra_backward_removed=(sync['backward_ms']-asynchronous['backward_ms'])/extra if extra > 0 else None,
                max_gradient_error=max(c['max_abs_gradient_error'] for c in validation['checks']),
                directory=str(directory.relative_to(HERE)))


def run(model, sequence, rounds, steps, directory):
    directory.mkdir(parents=True, exist_ok=True)
    command = [str(HERE/'build'/'benchmark.exe'), '--model', model,
               '--sequence-length', str(sequence), '--rounds', str(rounds),
               '--steps', str(steps), '--output', str(directory)]
    (directory/'command.json').write_text(json.dumps(command, indent=2))
    print(f'Running {model}, T={sequence}, {rounds*steps} samples/mode', flush=True)
    with (directory/'run.log').open('w') as handle:
        completed = subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT)
    if completed.returncode:
        failure = dict(status='rejected', model=model, sequence=sequence,
                       directory=str(directory.relative_to(HERE)),
                       reason=(directory/'run.log').read_text().splitlines()[-1])
        print('  REJECTED: '+failure['reason'], flush=True)
        return failure
    result = comparison(directory)
    print(f"  async vs sync {result['async_speedup_vs_sync_pct']:.2f}%; "
          f"async backward vs base {result['async_backward_over_base_pct']:+.2f}%; "
          f"gradient max error {result['max_gradient_error']}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', nargs='+', default=['d6', 'd12', 'd24'])
    parser.add_argument('--lengths', nargs='+', type=int, default=[64, 128, 256])
    parser.add_argument('--output', type=Path, default=HERE/'results'/'shape_sweep')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--min-recompute-ms', type=float, default=1.0,
                        help='Require a measurable base/sync backward gap before selecting a shape.')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    failure_file = args.output/'validation_failures.json'
    failures = json.loads(failure_file.read_text()) if failure_file.exists() else []
    results = []
    for model in args.models:
        for sequence in args.lengths:
            directory = args.output/f'{model}_t{sequence}'
            if args.resume and (directory/'summary.csv').exists():
                result = comparison(directory)
                print(f'Reusing completed {model}, T={sequence}', flush=True)
            else:
                result = run(model, sequence, 6, 6, directory)
            if result['status'] == 'rejected':
                failures.append(result)
                failure_file.write_text(json.dumps(failures, indent=2))
            if any(f['model'] == model and f['sequence'] == sequence for f in failures):
                result['status'] = 'excluded_validation_failure_observed'
            results.append(result)
            (args.output/'screening.json').write_text(json.dumps(results, indent=2))
    # Confirmation is a separate measurement, since selecting the best screening
    # outcome would otherwise exaggerate evidence of an improvement.
    valid = [r for r in results if r['status'] == 'valid']
    eligible = [r for r in valid if r['sync_extra_backward_ms'] >= args.min_recompute_ms
                and r['sync_extra_backward_ci_ms'][0] > 0]
    if not eligible:
        raise RuntimeError('No shape has the requested measurable recomputation gap. See screening.json.')
    best = max(eligible, key=lambda r: r['async_saved_backward_ms'])
    confirmed = run(best['model'], best['sequence'], 24, 10, args.output/'measurable_confirmation')
    (args.output/'measurable_confirmation.json').write_text(json.dumps(confirmed, indent=2))


if __name__ == '__main__':
    main()
