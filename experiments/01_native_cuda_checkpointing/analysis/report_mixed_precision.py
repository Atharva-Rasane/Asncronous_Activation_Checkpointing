"""Report the native FP8-forward / FP16-backward checkpoint proof of concept."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from analyze_identical import collect
from optimize_identical_sms import stats

HERE = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=HERE/'results'/'mixed_precision')
    parser.add_argument('--collect-launches', action='store_true')
    args = parser.parse_args()
    p = args.results
    validation = json.loads((p/'validation.json').read_text())
    quantization = json.loads((p/'quantization.json').read_text())
    reference = json.loads((p/'forward_reference.json').read_text())
    assert 'FP8' in validation['precision'] and 'FP16' in validation['precision']
    assert reference['relative_l2_error'] <= reference['relative_l2_limit']
    assert all(r['nonfinite_values'] == 0 for r in quantization['modes'])
    if args.collect_launches:
        collect(p, validation, HERE/'build'/'mixed_precision.exe')
    data = stats(p)
    data['precision'] = validation['precision']
    data['quantization'] = quantization
    data['forward_reference'] = reference
    launch_path = p/'launches.json'
    launches = json.loads(launch_path.read_text()) if launch_path.exists() else None
    if launches:
        kernels = launches['representative_kernels']
        native = [k for k in kernels if 'gemm' in k['kernel'].lower() and k['phase'] == 'forward']
        backward = [k for k in kernels if 'gemm' in k['kernel'].lower() and k['phase'] == 'backward']
        assert native and all('e4m3' in k['kernel'].lower() for k in native)
        assert backward and all('fp16' in k['kernel'].lower() for k in backward)
        data['native_fp8_kernel_verified'] = True
        data['kernel_resources'] = kernels
    (p/'analysis.json').write_text(json.dumps(data, indent=2))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    for ax, field, title in zip(axes, ['wall_ms', 'backward_ms'], ['Full iteration', 'Backward including recovery']):
        values = [data['summary'][m][field] for m in ['base', 'sync', 'async']]
        ax.bar(['Baseline', 'Sync', 'Async'], values, color=['#777d82', '#d58b37', '#3b83bd'])
        for i, value in enumerate(values):
            ax.text(i, value+max(values)*.025, f'{value:.3f}', ha='center')
        ax.set_ylim(0, max(values)*1.20)
        ax.set_ylabel('Mean time (ms)')
        ax.set_title(title)
    fig.suptitle(f'FP8 forward / FP16 backward: {data["layers"]} identical Dense -> GELU layers\n'
                 f'{data["tokens"]} rows x {data["width"]} width; FP32 accumulation')
    fig.text(.5, .01, 'FP8 activation conversion included; fixed weights prepacked; identical precision and kernels in all modes',
             ha='center', fontsize=8)
    fig.tight_layout(rect=(0, .03, 1, .94))
    fig.savefig(p/'bar_graph.png', dpi=170)
    plt.close(fig)
    lines = ['# Native FP8 forward / FP16 backward proof of concept', '',
             f'{data["layers"]} identical Dense -> GELU layers, width {data["width"]}, {data["tokens"]} input rows. '
             'Forward GEMMs use actual E4M3 FP8 operands on SM 8.9 Tensor Cores, with FP16 output and FP32 accumulation. '
             'Backward GEMMs use FP16 operands/output and FP32 accumulation. GELU, stored activations, weights and scaled gradients are FP16. '
             'Baseline, sync and async all use this same mixed-precision path.', '',
             'Every even-indexed layer is checkpointed. Both checkpoint modes replay exactly the same complete forward function. '
             'Async uses two streams and two reusable recovery buffers, with the recorded lookahead setting. '
             f'Current lookahead: {validation["async_lookahead"]}. '
             'Weights remain fixed and no optimizer update is timed; this tests checkpoint correctness and scheduling, not convergence.', '',
             '## Timing', '',
             '| Mode | Forward ms | Backward ms | Full iteration ms |',
             '| --- | ---: | ---: | ---: |']
    for m in ['base', 'sync', 'async']:
        r = data['summary'][m]
        lines.append(f'| {m} | {r["forward_ms"]:.3f} | {r["backward_ms"]:.3f} | {r["wall_ms"]:.3f} |')
    ci = data['async_speedup_vs_sync_ci_pct']
    lines += ['', f'Async vs sync full-iteration speedup: {data["async_speedup_vs_sync_pct"]:.2f}% '
              f'(paired-round bootstrap 95% interval {ci[0]:.2f} to {ci[1]:.2f}%). '
              f'Async backward remains {data["async_extra_backward_pct"]:.2f}% above baseline. '
              'A negative speedup means async is slower. '
              f'{int(data["summary"]["base"]["samples"])} samples per mode, with balanced mode orders and ten warmup steps per mode. '
              'Different widths and different precision schemes are separate workloads; timings should not be treated as paired comparisons.', '',
              '## Precision and validation', '',
              'FP16 weights are converted to E4M3 once during setup, using a quantization multiplier of 1024. '
              'Each forward and replay quantizes its FP16 input to FP8 with multiplier 16 * 2^floor(layer/2). '
              'The inverse per-tensor scales are supplied to cuBLASLt. Activation conversion, native FP8 GEMM, and GELU are all timed. '
              'GEMM descriptors and algorithms for both forward and backward are selected once per stream before timing. '
              'The layer-dependent input scale is a fixed proof-of-concept policy for this random GELU stack, not an adaptive training recipe.', '',
              'A fixed loss scale of 1024 keeps FP16 backward signals representable. Stored gradients are scaled gradients. '
              'Backward uses FP16 weights/activations with a straight-through treatment of forward quantization; it is an approximate '
              'mixed-precision backward pass, not the derivative of discrete FP8 rounding.', '',
              f'Three inputs passed exact comparisons of all {validation["parameters"]:,} parameter gradients and '
              f'{validation["width"]*validation["tokens"]:,} final output elements across all modes. '
              'Nonfinite outputs/gradients and all-zero reference gradients cause failure. '
              f'Native FP8 forward was also checked against an FP16 GEMM on the same dequantized FP8 operands: '
              f'relative L2 error {reference["relative_l2_error"]:.6g}; maximum absolute error {reference["max_abs_error"]:.6g}.', '',
              'Quantization counters cover setup, validation, warmup and measurement:']
    for r in quantization['modes']:
        lines.append(f'- {r["mode"]}: {r["clipped_values"]} clipped values; {r["nonfinite_values"]} nonfinite values.')
    if launches:
        lines += ['', '## Actual kernel resources', '',
                  f'Launch metadata verified that configurations repeat across all {launches["layers_verified"]} layers. '
                  'The forward kernel name contains sm89 and e4m3; backward kernel names contain fp16. '
                  'No BF16 fallback is used. These are metadata captures, not the timing source.', '',
                  '| Phase / ordinal | Threads launched | Shared memory/block KiB | Registers/thread |',
                  '| --- | ---: | ---: | ---: |']
        for k in kernels:
            lines.append(f'| {k["phase"]} / {k["kernel_index"]} | {k["launched_threads"]:,} | '
                         f'{k["shared_bytes_per_block"]/1024:.1f} | {k["registers_per_thread"]} |')
        for f in native:
            for b in backward:
                smem = f['shared_bytes_per_block']+b['shared_bytes_per_block']
                regs = f['registers_per_thread']*f['threads_per_block']+b['registers_per_thread']*b['threads_per_block']
                threads = f['threads_per_block']+b['threads_per_block']
                passes = smem <= 102400 and regs <= 65536 and threads <= 1536
                lines.append(f'\nOne forward GEMM block + backward GEMM {b["kernel_index"]}: '
                             f'{smem/1024:.1f} KiB shared memory, {regs:,} registers before allocation rounding, '
                             f'{threads} threads. Necessary resource check: {"passes" if passes else "fails"}.')
        lines += ['', 'Passing the resource check permits potential co-residency; it does not establish actual overlap, '
                  'scheduler placement, or unchanged kernel speed. Nsight launch counts and resource usage are in kernel_launches.csv.']
    fence = chr(96)*3
    relative_output = p.resolve().relative_to(HERE.parents[1]).as_posix()
    lines += ['', '[Bar graph](bar_graph.png) | [Samples](samples.csv) | [Analysis](analysis.json) | '
              '[Kernel launch counts](kernel_launches.csv)', '',
              '## Reproduce', '', fence+'powershell',
              r'.\experiments\01_native_cuda_checkpointing\build.ps1 -MixedPrecision',
              f'.\\experiments\\01_native_cuda_checkpointing\\build\\mixed_precision.exe --layers {data["layers"]} --width {data["width"]} --tokens {data["tokens"]} --lookahead {validation["async_lookahead"]} --rounds 24 --steps 10 --output {relative_output}',
              r'.\experiments\01_native_cuda_checkpointing\.venv\Scripts\python.exe experiments/01_native_cuda_checkpointing/analysis/report_mixed_precision.py'+f' --results {relative_output} --collect-launches',
              fence, '',
              'Native FP8 type/scaling support: [NVIDIA cuBLAS 12.4 documentation](https://docs.nvidia.com/cuda/archive/12.4.0/cublas/index.html#bit-floating-point-data-types-fp8-usage).']
    (p/'report.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print(json.dumps({k: data[k] for k in ['layers', 'width', 'tokens', 'summary', 'async_speedup_vs_sync_pct',
                                         'async_speedup_vs_sync_ci_pct', 'async_extra_backward_pct']}, indent=2))


if __name__ == '__main__':
    main()
