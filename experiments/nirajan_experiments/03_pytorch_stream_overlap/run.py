"""Two-stream PyTorch forward/backward overlap experiment.

Run: python experiments/nirajan_experiments/03_pytorch_stream_overlap/run.py
"""
import argparse
import csv
import ctypes
import html
import json
import random
import statistics
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from torch import nn


class MLP(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(*sum(([nn.Linear(width, width), nn.GELU()] for _ in range(4)), []))

    def forward(self, x):
        return self.net(x)


class CNN(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, width, 3, padding=1), nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1), nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1), nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1), nn.GELU(),
        )

    def forward(self, x):
        return self.net(x)


class DepthwiseCNN(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, width, 1), nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1, groups=width), nn.GELU(),
            nn.Conv2d(width, width, 1), nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1, groups=width), nn.GELU(),
            nn.Conv2d(width, width, 1), nn.GELU(),
        )

    def forward(self, x):
        return self.net(x)


class Conv1D(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(width, width, 5, padding=2), nn.GELU(),
            nn.Conv1d(width, width, 5, padding=2), nn.GELU(),
            nn.Conv1d(width, width, 5, padding=2), nn.GELU(),
        )

    def forward(self, x):
        return self.net(x)


class Recurrent(nn.Module):
    def __init__(self, width, cell):
        super().__init__()
        self.net = cell(width, width, num_layers=2, batch_first=True)

    def forward(self, x):
        return self.net(x)[0]


class LSTM(Recurrent):
    def __init__(self, width):
        super().__init__(width, nn.LSTM)


class GRU(Recurrent):
    def __init__(self, width):
        super().__init__(width, nn.GRU)


class Transformer(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(width, 8, width * 4, batch_first=True, dropout=0),
            num_layers=2,
            enable_nested_tensor=False,
        )

    def forward(self, x):
        return self.net(x)


CASES = {
    "MLP": [(512, (128, 512)), (1024, (256, 1024)), (2048, (256, 2048))],
    "CNN": [(32, (8, 3, 64, 64)), (64, (8, 3, 64, 64)), (96, (8, 3, 64, 64))],
    "DepthwiseCNN": [(32, (8, 3, 64, 64)), (64, (8, 3, 64, 64)), (96, (8, 3, 64, 64))],
    "Conv1D": [(64, (16, 64, 256)), (128, (16, 128, 256)), (256, (16, 256, 256))],
    "LSTM": [(128, (16, 64, 128)), (256, (16, 64, 256)), (384, (16, 64, 384))],
    "GRU": [(128, (16, 64, 128)), (256, (16, 64, 256)), (384, (16, 64, 384))],
    "Transformer": [(256, (8, 128, 256)), (512, (8, 128, 512)), (768, (8, 128, 768))],
}
BUILDERS = {"MLP": MLP, "CNN": CNN, "DepthwiseCNN": DepthwiseCNN,
            "Conv1D": Conv1D, "LSTM": LSTM, "GRU": GRU, "Transformer": Transformer}


class NvtxAttributes(ctypes.Structure):
    _fields_ = [("version", ctypes.c_uint16), ("size", ctypes.c_uint16),
                ("category", ctypes.c_uint32), ("colorType", ctypes.c_int32),
                ("color", ctypes.c_uint32), ("payloadType", ctypes.c_int32),
                ("reserved0", ctypes.c_int32), ("payload", ctypes.c_uint64),
                ("messageType", ctypes.c_int32), ("message", ctypes.c_char_p)]


_nvtx = None


def colored_range_push(label, color):
    if sys.platform != "win32":
        torch.cuda.nvtx.range_push(label)
        return
    global _nvtx
    if _nvtx is None:
        _nvtx = ctypes.CDLL(str(Path(torch.__file__).parent / "lib" / "nvToolsExt64_1.dll"))
        _nvtx.nvtxRangePushEx.argtypes = [ctypes.POINTER(NvtxAttributes)]
        _nvtx.nvtxRangePushEx.restype = ctypes.c_int
        _nvtx.nvtxRangePop.argtypes = []
        _nvtx.nvtxRangePop.restype = ctypes.c_int
    attr = NvtxAttributes()
    attr.version = 2
    attr.size = ctypes.sizeof(NvtxAttributes)
    attr.colorType = 1
    attr.color = color
    attr.messageType = 1
    attr.message = label.encode("ascii")
    _nvtx.nvtxRangePushEx(ctypes.byref(attr))


def colored_range_pop():
    if sys.platform == "win32":
        _nvtx.nvtxRangePop()
    else:
        torch.cuda.nvtx.range_pop()


def elapsed_ms(a, b):
    return a.elapsed_time(b)


def one_measure(forward_model, x_f, backward_loss, forward_stream, backward_stream, mode, label=None, workers=None):
    # The backward graph was built separately from the forward workload. The
    # two streams share no tensors or parameters during this measurement.
    origin = torch.cuda.Event(enable_timing=True)
    fs = torch.cuda.Event(enable_timing=True)
    fe = torch.cuda.Event(enable_timing=True)
    bs = torch.cuda.Event(enable_timing=True)
    be = torch.cuda.Event(enable_timing=True)
    with torch.cuda.stream(torch.cuda.default_stream()):
        origin.record()
    forward_stream.wait_event(origin)
    backward_stream.wait_event(origin)

    def forward():
        if label:
            colored_range_push(label + " | FORWARD launches", 0xFF2D6CDF)
        with torch.cuda.stream(forward_stream), torch.no_grad():
            fs.record()
            y = forward_model(x_f)
            fe.record()
        if label:
            colored_range_pop()
        return y

    def backward():
        if label:
            colored_range_push(label + " | BACKWARD launches", 0xFFFF8A24)
        with torch.cuda.stream(backward_stream):
            bs.record()
            backward_loss.backward(retain_graph=True)
            be.record()
        if label:
            colored_range_pop()

    if label:
        colored_range_push(label, 0xFF8A50C7)
    if mode == "concurrent" and workers is not None:
        barrier = threading.Barrier(3)
        def submit_forward():
            torch.cuda.set_device(x_f.device)
            barrier.wait(timeout=30)
            return forward()
        def submit_backward():
            torch.cuda.set_device(x_f.device)
            barrier.wait(timeout=30)
            backward()
        ff = workers.submit(submit_forward)
        bf = workers.submit(submit_backward)
        barrier.wait(timeout=30)
        y = ff.result()
        bf.result()
    elif mode == "concurrent":
        y = forward()
        backward()
    elif mode == "concurrent_backward_first":
        backward()
        y = forward()
    else:
        y = forward()
        backward_stream.wait_event(fe)
        backward()
    torch.cuda.synchronize()
    if label:
        colored_range_pop()
    del y
    f0, f1 = elapsed_ms(origin, fs), elapsed_ms(origin, fe)
    b0, b1 = elapsed_ms(origin, bs), elapsed_ms(origin, be)
    union = max(f1, b1) - min(f0, b0)
    overlap = max(0.0, min(f1, b1) - max(f0, b0))
    return {"forward_ms": f1 - f0, "backward_ms": b1 - b0,
            "pair_ms": union, "window_overlap_ms": overlap}


def median(rows, key):
    return statistics.median(row[key] for row in rows)


def bootstrap_median_ci(values, seed):
    rng = random.Random(seed)
    estimates = sorted(statistics.median(rng.choices(values, k=len(values))) for _ in range(500))
    return estimates[12], estimates[487]


def run_case(forward_kind, backward_kind, size_index, warmup, repeats, workers=None):
    torch.cuda.empty_cache()
    f_width, f_shape = CASES[forward_kind][size_index]
    b_width, b_shape = CASES[backward_kind][size_index]
    forward_model = BUILDERS[forward_kind](f_width).cuda().to(dtype=torch.float16)
    backward_model = BUILDERS[backward_kind](b_width).cuda().to(dtype=torch.float16)
    x_f = torch.randn(f_shape, device="cuda", dtype=torch.float16)
    x_b = torch.randn(b_shape, device="cuda", dtype=torch.float16)
    fs, bs = torch.cuda.Stream(), torch.cuda.Stream()
    with torch.cuda.stream(bs):
        backward_loss = backward_model(x_b).float().square().mean()
    torch.cuda.synchronize()
    # Initialize CUDA libraries and kernels before measuring either order.
    for _ in range(warmup):
        one_measure(forward_model, x_f, backward_loss, fs, bs, "serial", workers=workers)
        one_measure(forward_model, x_f, backward_loss, fs, bs, "concurrent", workers=workers)
    serial, concurrent = [], []
    for i in range(repeats):
        order = ("serial", "concurrent") if i % 2 == 0 else ("concurrent", "serial")
        for mode in order:
            item = one_measure(forward_model, x_f, backward_loss, fs, bs, mode, workers=workers)
            (serial if mode == "serial" else concurrent).append(item)
    f = median(serial, "forward_ms")
    b = median(serial, "backward_ms")
    s = median(serial, "pair_ms")
    c = median(concurrent, "pair_ms")
    window = median(concurrent, "window_overlap_ms")
    paired_delta_ms = [a["pair_ms"] - q["pair_ms"] for a, q in zip(concurrent, serial)]
    paired_delta_pct = [100 * (a["pair_ms"] - q["pair_ms"]) / q["pair_ms"] for a, q in zip(concurrent, serial)]
    seed = 1000 * size_index + 100 * list(CASES).index(forward_kind) + list(CASES).index(backward_kind)
    low_ms, high_ms = bootstrap_median_ci(paired_delta_ms, seed)
    low_pct, high_pct = bootstrap_median_ci(paired_delta_pct, seed + 10000)
    observed = 100 * window / min(median(concurrent, "forward_ms"), median(concurrent, "backward_ms"))
    return {"forward_model": forward_kind, "backward_model": backward_kind,
            "size": ["Small", "Medium", "Large"][size_index],
            "forward_width": f_width, "backward_width": b_width,
            "forward_shape": str(f_shape), "backward_shape": str(b_shape), "forward_ms": f,
            "backward_ms": b, "serial_ms": s, "concurrent_ms": c,
            "window_overlap_pct": observed,
            "async_minus_serial_ms": statistics.median(paired_delta_ms),
            "async_minus_serial_pct": statistics.median(paired_delta_pct),
            "delta_ms_ci_low": low_ms, "delta_ms_ci_high": high_ms,
            "delta_pct_ci_low": low_pct, "delta_pct_ci_high": high_pct,
            "async_faster_fraction": sum(v < 0 for v in paired_delta_ms) / repeats,
            "paired_delta_ms_samples": paired_delta_ms, "paired_delta_pct_samples": paired_delta_pct,
            "serial_samples": serial, "concurrent_samples": concurrent}


def render(rows, path):
    def color(v):
        v = max(-100, min(100, v))
        return f"hsl({max(0, v) * 1.2:.0f} 65% {max(38, 88 - abs(v) * .45):.0f}%)" if v >= 0 else "#f9b7b7"

    kinds = list(CASES)
    sizes = ["Small", "Medium", "Large"]

    def pair_table(title, key, size, fmt, heat=False):
        out = [f"<h2>{title} — {size}</h2><table><tr><th>Forward ↓ / Backward →</th>" +
               "".join(f"<th>{k}</th>" for k in kinds) + "</tr>"]
        for fk in kinds:
            out.append(f"<tr><th>{fk}</th>")
            for bk in kinds:
                row = next(r for r in rows if r["size"] == size and r["forward_model"] == fk and r["backward_model"] == bk)
                value = row[key]
                if key.startswith("async_minus_serial"):
                    suffix = "pct" if key.endswith("pct") else "ms"
                    low, high = row[f"delta_{suffix}_ci_low"], row[f"delta_{suffix}_ci_high"]
                    background = "#d9f2df" if high < 0 else ("#f9b7b7" if low > 0 else "#edf2f7")
                    style = f' style="background:{background}"'
                    unit = "%" if suffix == "pct" else " ms"
                    cell = f"{fmt.format(value)}<br><small>95% CI [{low:+.2f}, {high:+.2f}]{unit}</small>"
                else:
                    style = f' style="background:{color(value)}"' if heat else ""
                    cell = fmt.format(value)
                tooltip = html.escape(f"{fk} FORWARD {row['forward_shape']} + {bk} BACKWARD {row['backward_shape']}")
                out.append(f"<td{style} title='{tooltip}'>{cell}</td>")
            out.append("</tr>")
        return "".join(out) + "</table>"

    def timing_table(title, key, model_key, width_key):
        out = [f"<h2>{title}</h2><table><tr><th>Model</th>" +
               "".join(f"<th>{s}</th>" for s in sizes) + "</tr>"]
        for kind in kinds:
            out.append(f"<tr><th>{kind}</th>")
            for size in sizes:
                values = [r[key] for r in rows if r[model_key] == kind and r["size"] == size]
                width = next(r[width_key] for r in rows if r[model_key] == kind and r["size"] == size)
                out.append(f"<td><small>width {width}</small><br>{statistics.median(values):.3f}</td>")
            out.append("</tr>")
        return "".join(out) + "</table>"

    body = "<p><strong>Rows = forward model; columns = backward model.</strong> "
    body += "Async minus serial: negative means async is faster. Green cells have a bootstrap 95% "
    body += "confidence interval entirely below zero; red entirely above zero; gray crosses zero.</p>"
    body += "".join(pair_table("Async minus serial (% of serial time)", "async_minus_serial_pct", s, "{:+.1f}%", True) for s in sizes)
    body += "".join(pair_table("Async minus serial (ms)", "async_minus_serial_ms", s, "{:+.3f} ms", True) for s in sizes)
    body += timing_table("Forward time (ms)", "forward_ms", "forward_model", "forward_width")
    body += timing_table("Backward time (ms)", "backward_ms", "backward_model", "backward_width")
    body += "<p class='caption'>Timing tables use the median across all pairings for each model and size.</p>"
    body += "".join(pair_table("GPU stream window overlap (%)", "window_overlap_pct", s, "{:.1f}%", True) for s in sizes)
    body += "".join(pair_table("Serial pair time (ms)", "serial_ms", s, "{:.3f}") for s in sizes)
    body += "".join(pair_table("Concurrent pair time (ms)", "concurrent_ms", s, "{:.3f}") for s in sizes)
    path.write_text("<!doctype html><html><head><meta charset='utf-8'><title>Experiment 3</title>"
        "<style>body{font:16px system-ui;max-width:950px;margin:40px auto;color:#172332}"
        "table{border-collapse:collapse;width:100%;margin-top:12px}th,td{border:1px solid #cbd5e1;padding:12px;text-align:right}"
        "th:first-child{text-align:left}h2{margin-top:36px}.caption{color:#536275;font-size:13px}</style></head><body>"
        "<h1>Experiment 3: two PyTorch CUDA streams</h1><p>FP16; independent forward and backward workloads. "
        "<a href='FUSED_MLP_FINDING.md'>Read the fused MLP layer prototype comparison</a>. "
        "Backward reuses a prepared autograd graph so its timing excludes forward graph construction. "
        "Timing comparison = asynchronous pair time minus serial pair time. Negative means async is faster. "
        f"Each cell uses {len(rows[0]['serial_samples'])} paired repetitions, alternating measurement order. "
        "Intervals are bootstrap 95% confidence intervals for the median paired difference. "
        "Stream window overlap measures coincident "
        "CUDA event intervals; it does not prove individual kernels ran at the same instant.</p>"
        + body + "</body></html>", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=51)
    parser.add_argument("--two-workers", action="store_true")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "results")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU required")
    torch.manual_seed(3)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    workers = ThreadPoolExecutor(max_workers=2, thread_name_prefix="cuda-submit") if args.two_workers else None
    for size_index in range(3):
        for forward_kind in CASES:
            for backward_kind in CASES:
                print(f"Running {['Small', 'Medium', 'Large'][size_index]}: {forward_kind} forward + {backward_kind} backward", flush=True)
                row = run_case(forward_kind, backward_kind, size_index, args.warmup, args.repeats, workers)
                rows.append(row)
                print(f"  async minus serial {row['async_minus_serial_ms']:+.3f} ms ({row['async_minus_serial_pct']:+.1f}%)", flush=True)
                (args.output / "raw.json").write_text(json.dumps({"gpu": torch.cuda.get_device_name(), "rows": rows}, indent=2))
    render(rows, args.output / "report.html")
    if workers:
        workers.shutdown()
    keys = ["forward_model", "backward_model", "size", "forward_width", "backward_width", "forward_shape", "backward_shape", "forward_ms", "backward_ms", "serial_ms", "concurrent_ms", "async_minus_serial_ms", "delta_ms_ci_low", "delta_ms_ci_high", "async_minus_serial_pct", "delta_pct_ci_low", "delta_pct_ci_high", "async_faster_fraction", "window_overlap_pct"]
    with (args.output / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows({k: row[k] for k in keys} for row in rows)


if __name__ == "__main__":
    main()
