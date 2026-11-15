"""Summarize the measured tuning candidates and balanced sync/async rounds."""
import argparse
import csv
import json
import random
import statistics
from pathlib import Path


def summarize(path):
    summary = next(csv.DictReader((path / 'summary.csv').open()))
    result = dict(path=str(path), configuration=json.loads((path / 'configuration.json').read_text()),
                  measured_iterations=int(summary['iterations']),
                  mean_iteration_ms=float(summary['mean_iteration_ms']),
                  mean_backward_ms=float(summary['mean_backward_ms']),
                  total_training_ms=float(summary['total_training_ms']))
    post = json.loads((path / 'postrun_validation.json').read_text())
    assert post['exact_mismatches'] == 0 and post['loss_exact']
    result['postrun_validation'] = post
    if not (path / 'paired_samples.csv').exists():
        return result
    rows = list(csv.DictReader((path / 'paired_samples.csv').open()))
    checks = json.loads((path / 'paired_validation.json').read_text())
    assert len(checks['checks']) == 4
    assert all(c['exact_mismatches'] == 0 and c['loss_exact'] for c in checks['checks'])
    by_round = {}
    for row in rows:
        by_round.setdefault(int(row['round']), {}).setdefault(row['mode'], []).append(row)
    assert len(by_round) == 12
    pairs = []
    means = {}
    for mode in ('sync', 'async'):
        samples = [r for r in rows if r['mode'] == mode]
        assert len(samples) == 120
        means[mode] = dict(iterations=len(samples),
                          mean_iteration_ms=statistics.mean(float(r['wall_ms']) for r in samples),
                          mean_backward_ms=statistics.mean(float(r['backward_ms']) for r in samples))
    for round_rows in by_round.values():
        assert set(round_rows) == {'sync', 'async'}
        assert all(len(v) == 10 for v in round_rows.values())
        pairs.append(tuple(statistics.mean(float(r['wall_ms']) for r in round_rows[m])
                           for m in ('sync', 'async')))
    rng = random.Random(42)
    boot = []
    for _ in range(10000):
        sample = rng.choices(pairs, k=len(pairs))
        boot.append(100 * (1 - sum(a for s, a in sample) / sum(s for s, a in sample)))
    boot.sort()
    result['paired'] = dict(means=means, rounds=len(pairs),
                            async_speedup_percent=100 * (1 - means['async']['mean_iteration_ms'] / means['sync']['mean_iteration_ms']),
                            bootstrap_95_percent_interval=[boot[249], boot[9749]],
                            validation=checks,
                            method='12 rounds, 10 samples per policy; alternate policy order each round; two warmups per switch; one shared physical pool; paired-round bootstrap, 10000 samples, seed 42')
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', action='append', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    results = [summarize(path) for path in args.run]
    args.output.write_text(json.dumps(results, indent=2))
    for result in results:
        print(result['path'], json.dumps(result.get('paired', {})))


if __name__ == '__main__':
    main()
