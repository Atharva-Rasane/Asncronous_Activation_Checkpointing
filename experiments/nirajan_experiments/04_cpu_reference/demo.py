"""Time base / sync / async on CPU and draw the async stream timeline.

    uv run python experiments/nirajan_experiments/04_cpu_reference/demo.py            # about 10 s, light on the machine
    uv run python experiments/nirajan_experiments/04_cpu_reference/demo.py --help

CPU cores play the role of GPU SMs. With `--threads 1`, each stream uses one core, so the recovery
stream runs on otherwise idle hardware, like a small model on a big GPU. With all cores per stream,
the two streams compete for the same cores, like a large model that saturates the GPU. This is the
same mechanism behind the 5.4% (124M) vs 1.5% (774M) results of experiments 01/02.
"""
from __future__ import annotations

import argparse
import os
import statistics
import time

import torch

from model import init_params
from runner import MODES, Runner
from streams import Tracer


def time_mode(mode, params, inp, repeats, warmup=2):
    r = Runner(mode, params, inp.shape[0])
    try:
        for _ in range(warmup):
            r.step(inp)
        samples = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            r.step(inp)
            samples.append((time.perf_counter() - t0) * 1e3)
        return statistics.median(samples), r.activation_bytes()
    finally:
        r.close()


def ascii_timeline(spans, width=100):
    t0 = min(s.start for s in spans)
    t1 = max(s.end for s in spans)
    scale = width / (t1 - t0)
    rows = {}
    for s in spans:
        row = rows.setdefault(s.stream, [" "] * width)
        a, b = int((s.start - t0) * scale), max(int((s.start - t0) * scale) + 1, int((s.end - t0) * scale))
        ch = s.label[0] if s.label[:1] in "FBR" else "."
        for i in range(a, min(b, width)):
            row[i] = ch
    lines = [f"{name:>9} |{''.join(row)}|" for name, row in rows.items()]
    lines.append(f"{'':>9}  0 ms{'':>{width - 12}}{(t1 - t0) * 1e3:6.1f} ms")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--layers", type=int, default=8)
    p.add_argument("--width", type=int, default=384, help="C; hidden layer is 4C")
    p.add_argument("--tokens", type=int, default=256)
    p.add_argument("--repeats", type=int, default=9)
    p.add_argument("--threads", type=int, nargs="*", default=[1, os.cpu_count() or 1],
                   help="intra-op threads per stream to compare (the 'SM budget')")
    args = p.parse_args()

    params = init_params(args.layers, args.width, seed=0)
    inp = torch.randn(args.tokens, args.width, generator=torch.Generator().manual_seed(1))
    print(f"{args.layers} MLP blocks, T={args.tokens}, C={args.width} (hidden {4 * args.width}), float32, "
          f"every even block checkpointed\n")

    for threads in args.threads:
        torch.set_num_threads(threads)
        results = {m: time_mode(m, params, inp, args.repeats) for m in MODES}
        base_ms, sync_ms = results["base"][0], results["sync"][0]
        print(f"threads per stream = {threads}")
        print(f"  {'mode':<6} {'median ms':>10} {'vs base':>9} {'vs sync':>9} {'activation MiB':>15}")
        for m, (ms, nbytes) in results.items():
            vs_sync = f"{100 * (ms - sync_ms) / sync_ms:+.1f}%" if m == "async" else ""
            print(f"  {m:<6} {ms:10.2f} {100 * (ms - base_ms) / base_ms:+8.1f}% {vs_sync:>9} {nbytes / 2**20:15.2f}")
        print()

    torch.set_num_threads(args.threads[0])
    tracer = Tracer()
    r = Runner("async", params, args.tokens, tracer=tracer)
    r.step(inp)
    tracer.clear()
    r.step(inp)
    r.close()
    print(f"async timeline, threads per stream = {args.threads[0]}  (F forward, B backward, R recompute; digits omitted)")
    print(ascii_timeline(tracer.spans))
    print("\nRead it: every R on the recovery row should sit under B work on the compute row (overlap),")
    print("and each R for block l must finish before B for block l starts (the `ready` event).")


if __name__ == "__main__":
    main()
