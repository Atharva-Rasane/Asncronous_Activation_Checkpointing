"""Report exact launch thread counts, a thread-wave screen, and paired timings."""
import csv
import ctypes
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from sweep_shapes import comparison

HERE = Path(__file__).resolve().parents[1]
OUT = HERE/'results'/'shape_sweep'


def save_csv(path, rows):
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    driver = ctypes.WinDLL('nvcuda.dll')
    assert driver.cuInit(0) == 0
    limits = {}
    for name, attribute in [('sms', 16), ('threads_per_sm', 39), ('registers_per_sm', 82),
                            ('shared_bytes_per_sm', 81)]:
        result = ctypes.c_int()
        assert driver.cuDeviceGetAttribute(ctypes.byref(result), attribute, 0) == 0
        limits[name] = result.value
    capacity = limits['sms']*limits['threads_per_sm']
    limits['gpu_resident_thread_limit'] = capacity
    (OUT/'device_limits.json').write_text(json.dumps(limits, indent=2))

    cases = []
    failures = json.loads((OUT/'validation_failures.json').read_text())
    for directory in OUT.glob('d*_t*'):
        if not (directory/'summary.csv').exists():
            continue
        result = comparison(directory)
        if any(f['model'] == result['model'] and f['sequence'] == result['sequence'] for f in failures):
            result['status'] = 'excluded_validation_failure_observed'
        cases.append(result)
    cases.sort(key=lambda r: (r['channels'], r['sequence']))
    (OUT/'screening.json').write_text(json.dumps(cases, indent=2))
    confirmation = comparison(OUT/'measurable_confirmation')
    (OUT/'measurable_confirmation.json').write_text(json.dumps(confirmation, indent=2))

    launches = []
    pairs = []
    for folder in ('launches', 'launches_d6_t256', 'launches_d24_t256'):
        report = json.loads((OUT/folder/'launches.json').read_text())
        phases = {}
        for phase, case in report['phases'].items():
            phases[phase] = []
            for index, k in enumerate(case['kernels']):
                grid = int(k['launch__grid_size'])
                block = int(k['launch__block_size'])
                resident_blocks = int(min(k['launch__occupancy_limit_'+suffix]
                                         for suffix in ('registers', 'shared_mem', 'warps', 'blocks')))
                row = dict(model=report['model'], sequence=report['sequence_length'], phase=phase,
                           kernel_index=index, kernel=k['kernel'], blocks=grid, threads_per_block=block,
                           launched_threads=grid*block, launched_threads_pct_gpu_limit=100*grid*block/capacity,
                           thread_only_waves=grid*block/capacity,
                           registers_per_thread=int(k['launch__registers_per_thread']),
                           shared_bytes_per_block=int(k['launch__shared_mem_per_block_static']+
                                                      k['launch__shared_mem_per_block_dynamic']),
                           kernel_resident_blocks_per_sm=resident_blocks,
                           kernel_residency_waves=grid/(limits['sms']*resident_blocks),
                           ncu_reported_waves=k['launch__waves_per_multiprocessor'])
                phases[phase].append(row)
                launches.append(row)
        for b in phases['backward']:
            for f in phases['forward']:
                if 'gemm' not in b['kernel'].lower() or 'gemm' not in f['kernel'].lower():
                    continue
                b_waves = math.ceil(b['launched_threads']/capacity)
                bf_waves = math.ceil((b['launched_threads']+f['launched_threads'])/capacity)
                shared = b['shared_bytes_per_block']+f['shared_bytes_per_block']
                regs = sum(r['registers_per_thread']*r['threads_per_block'] for r in (b,f))
                threads = b['threads_per_block']+f['threads_per_block']
                pairs.append(dict(model=b['model'], sequence=b['sequence'], backward_kernel_index=b['kernel_index'],
                                  forward_kernel_index=f['kernel_index'], backward_launched_threads=b['launched_threads'],
                                  forward_launched_threads=f['launched_threads'], thread_only_backward_waves=b_waves,
                                  thread_only_combined_waves=bf_waves, passes_thread_wave_condition=bf_waves == b_waves,
                                  one_block_each_shared_bytes=shared, one_block_each_registers_lower_bound=regs,
                                  one_block_each_threads=threads,
                                  impossible_on_same_sm=(shared > limits['shared_bytes_per_sm'] or
                                                         regs > limits['registers_per_sm'] or
                                                         threads > limits['threads_per_sm'])))
    save_csv(OUT/'kernel_launches.csv', launches)
    save_csv(OUT/'gemm_pair_thread_screen.csv', pairs)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    valid = [r for r in cases if r['status'] == 'valid']
    x = np.arange(len(valid))
    for offset, mode, label, color in [(-.18, 'sync', 'Sync backward', '#d48837'),
                                       (.18, 'async', 'Async backward', '#3b83bd')]:
        y = [100*(r['summary'][mode]['backward_ms']/r['summary']['base']['backward_ms']-1) for r in valid]
        axes[0].bar(x+offset, y, .35, label=label, color=color)
    axes[0].axhline(0, color='black', linewidth=.8)
    axes[0].set_xticks(x, [f"{r['model']}\nT{r['sequence']}" for r in valid])
    axes[0].set_ylabel('Backward overhead above own baseline (%)')
    axes[0].set_title('Shape screening: 36 samples per mode')
    axes[0].legend(fontsize=8)
    base = confirmation['summary']['base']['backward_ms']
    sync = confirmation['summary']['sync']['backward_ms']
    asynchronous = confirmation['summary']['async']['backward_ms']
    axes[1].bar(['Baseline', 'Sync', 'Async'], [base, sync, asynchronous], color=['#6f7478', '#d48837', '#3b83bd'])
    for i, y in enumerate([base, sync, asynchronous]):
        axes[1].text(i, y+.13, f'{y:.3f}', ha='center')
    axes[1].set_ylim(0, sync*1.15)
    axes[1].set_ylabel('Backward time (ms)')
    axes[1].set_title('350M, T256: separate 240-sample confirmation')
    fig.suptitle('Require a measurable recomputation cost before assessing overlap')
    fig.tight_layout()
    fig.savefig(OUT/'shape_comparison.png', dpi=170)
    plt.close(fig)

    counts = [r for r in launches if r['model'] == 'd24']
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharey=True)
    for ax, phase in zip(axes, ['forward', 'backward']):
        rows = [r for r in counts if r['phase'] == phase]
        ax.bar([r['kernel_index'] for r in rows], [r['launched_threads'] for r in rows], color='#3b83bd')
        ax.axhline(capacity, color='#b64c3c', linestyle='--', label=f'GPU resident thread limit = {capacity:,}')
        ax.set_title(f'{phase.title()}: launched threads in each kernel')
        ax.set_ylabel('Grid blocks × block threads')
        ax.set_xticks([r['kernel_index'] for r in rows])
        ax.legend(fontsize=8)
    axes[-1].set_xlabel('Kernel launch ordinal within representative transformer block (0 based)')
    fig.suptitle('350M, batch 1, 256 tokens — exact launch counts, not achieved occupancy')
    fig.tight_layout()
    fig.savefig(OUT/'launched_threads.png', dpi=170)
    plt.close(fig)

    gap = confirmation['sync_extra_backward_ms']
    saved = confirmation['async_saved_backward_ms']
    ci_gap = confirmation['sync_extra_backward_ci_ms']
    ci_saved = confirmation['async_saved_backward_ci_ms']
    ci_speed = confirmation['async_speedup_ci_pct']
    lines = [
        '# Kernel launch counts and measurable checkpoint overhead', '',
        'The requested shape screen is: backward plus recovery should fit in the same number of waves as backward alone. '
        'A large enough baseline/sync gap is also required so removing recomputation would be measurable.', '',
        f'This GPU has {limits["sms"]} SMs × {limits["threads_per_sm"]:,} resident threads/SM = {capacity:,} resident threads. '
        'That is a hardware thread ceiling, not the residency capacity of every kernel.', '',
        '```text',
        'N_B = backward grid blocks × threads/block',
        'N_F = recovery-forward grid blocks × threads/block',
        'C   = GPU resident thread ceiling',
        'thread-count screen: ceil((N_B + N_F) / C) == ceil(N_B / C)',
        '```', '',
        'This is a useful hypothetical packing test under equal-duration waves and thread-only residency limits. '
        'Actual launches are sequences of different kernels. Registers, shared memory, block granularity, dependencies '
        'and execution duration determine whether the predicted packing can happen. A pass is not a concurrency guarantee.', '',
        '## Confirmation with a measurable recomputation cost', '',
        'Model: GPT-2 d24, 354,871,296 padded parameter elements, width 1024, 24 layers, batch 1, 256 tokens, BF16. '
        'Alternating checkpoint layers and identical full recovery work in sync and async. GPU was otherwise idle before the sweep.', '',
        '| Backward | Mean ms |', '| --- | ---: |', f'| Baseline | {base:.3f} |', f'| Sync | {sync:.3f} |',
        f'| Async | {asynchronous:.3f} |', '',
        f'Sync adds **{gap:.3f} ms** (paired-round 95% interval {ci_gap[0]:.3f}–{ci_gap[1]:.3f} ms). '
        f'Async removes **{saved:.3f} ms** ({ci_saved[0]:.3f}–{ci_saved[1]:.3f} ms), '
        f'about {100*saved/gap:.1f}% of that observed extra backward cost. Async backward remains '
        f'{confirmation["async_backward_over_base_pct"]:.2f}% above baseline. This demonstrates partial hiding, with no claim of full hiding.', '',
        f'Whole-step async speedup over sync: {confirmation["async_speedup_vs_sync_pct"]:.2f}% '
        f'(95% interval {ci_speed[0]:.2f}–{ci_speed[1]:.2f}%). '
        '240 samples per mode in 24 balanced rounds, with all six mode orders repeated. '
        'Intervals resample paired rounds, not individual kernels. The confirmation is separate from shape selection. '
        'All padded gradients matched exactly across all three modes for three validation inputs before timing.', '',
        '## Every actual launch', '',
        '[Thread-count plot](results/shape_sweep/launched_threads.png) | '
        '[Every kernel and resource count](results/shape_sweep/kernel_launches.csv) | '
        '[Every GEMM pair and the requested thread-wave test](results/shape_sweep/gemm_pair_thread_screen.csv)', '',
        'Launch counts come from one forward and one backward block per shape, filtered with NVTX and CUDA profiler boundaries. '
        'Nsight Compute collected launch metadata only; these captures were not used for timings. '
        'Its reported waves include kernel-specific occupancy limits. The CSV also gives raw thread-only waves so the two can be compared. '
        'The same-SM exclusion column checks one block each against physical register/shared-memory/thread ceilings. '
        'It is an optimistic necessary check: passing does not guarantee residency; failing excludes that pair on a single SM. '
        'Separate SMs and partial waves can still permit overlap.', '',
        'In the confirmed d24/T256 shape, a backward weight GEMM launches **256 x 128 = 32,768 threads**, '
        'and forward QKV launches **144 x 128 = 18,432 threads**. Together, **51,200 threads** fit below the raw 55,296-thread ceiling. '
        'However, they use 234 and 240 registers/thread. Each is limited to two 128-thread blocks per SM. '
        'For these GEMMs, a full resident wave is **36 x 2 x 128 = 9,216 threads**. '
        'Backward needs 3.56 such waves; the added forward grid needs two. In a simplified equal-duration block-packing model, '
        'their combined grids require six waves rather than the four for backward alone. '
        'Thus the raw thread-count condition passes for this pair, while the kernel-specific capacity condition does not. '
        'These arithmetic slot counts do not predict elapsed time for different-duration kernels.', '',
        'For example, in d6/T128 both the forward QKV GEMM and one backward weight GEMM launch 36 blocks × 128 threads = 4,608 threads. '
        f'Together their 9,216 threads are below {capacity:,}, so the raw thread test passes. '
        'But each block uses 80 KiB shared memory; an SM has 100 KiB. A block of each cannot co-reside on an SM. '
        'Each of those isolated launches is one full SM wave with one block per SM, despite its small total thread count. '
        'This is a direct example of the additional condition a selected shape must satisfy.', '',
        '## Screened shapes', '',
        '| Model | Tokens | Sync extra backward ms | Async saved backward ms | Async vs sync whole step % | Status |',
        '| --- | ---: | ---: | ---: | ---: | --- |',
    ]
    for r in cases:
        lines.append(f'| {r["model"]} | {r["sequence"]} | {r["sync_extra_backward_ms"]:.3f} | '
                     f'{r["async_saved_backward_ms"]:.3f} | {r["async_speedup_vs_sync_pct"]:.2f} | {r["status"]} |')
    lines += ['', 'Each screen used 36 samples/mode in six balanced rounds. These are exploratory estimates. '
              'The d6/T128 confirmation had a whole-step interval including zero; its small timing gain is inconclusive. '
              'd24/T64 failed its first async gradient comparison; a later run passed. It remains excluded until the intermittent failure is understood. '
              'The recorded failure is in validation_failures.json. No validation tolerance was relaxed.', '',
              '[Timing comparison](results/shape_sweep/shape_comparison.png) | '
              '[Confirmation data and intervals](results/shape_sweep/measurable_confirmation.json)', '',
              'CUDA residency references: [NVIDIA occupancy API](https://developer.nvidia.com/blog/cuda-pro-tip-occupancy-api-simplifies-launch-configuration/) '
              'and [CUDA Best Practices: occupancy](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#occupancy).', '',
              'Reproduce from the repository root:', '', '```powershell',
              r'.\experiments\01_native_cuda_checkpointing\build.ps1',
              r'.\experiments\01_native_cuda_checkpointing\.venv\Scripts\python.exe experiments/01_native_cuda_checkpointing/analysis/sweep_shapes.py',
              r'.\experiments\01_native_cuda_checkpointing\.venv\Scripts\python.exe experiments/01_native_cuda_checkpointing/analysis/collect_shape_launches.py --model d24 --sequence-length 256 --output experiments/01_native_cuda_checkpointing/results/shape_sweep/launches_d24_t256',
              r'.\experiments\01_native_cuda_checkpointing\.venv\Scripts\python.exe experiments/01_native_cuda_checkpointing/analysis/analyze_shape_fit.py',
              '```', '', 'The thread CSVs above also include d6/T128 and d6/T256 launch captures. '
              'Use collect_shape_launches.py with those shapes and their recorded output directories to reproduce them.']
    (HERE/'shape_fit.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print(json.dumps(dict(device=limits, confirmation=confirmation), indent=2))


if __name__ == '__main__':
    main()
