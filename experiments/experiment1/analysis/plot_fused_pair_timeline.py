"""Show the small fused-pair experiment's GPU timeline and in-block warp intervals."""
import argparse
import csv
import sqlite3
from pathlib import Path

import plotly.graph_objects as go
from plotly.subplots import make_subplots


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--database", type=Path, default=root / "build/fp16_fused_pair_small_trace.sqlite")
    parser.add_argument("--intervals", type=Path, default=root / "results/fp16_fused_pair_small_trace/fused_warp_intervals.csv")
    parser.add_argument("--output", type=Path, default=root / "results/fp16_fused_pair_small_trace/fused_pair_timeline.html")
    parser.add_argument("--tensor-forward", action="store_true")
    args = parser.parse_args()

    db = sqlite3.connect(args.database)
    kernels = db.execute("""
        SELECT k.start,k.end,k.streamId,s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k
        JOIN StringIds s ON s.id=k.demangledName ORDER BY k.start
    """).fetchall()
    origin = kernels[0][0]
    fig = make_subplots(rows=3, cols=1, vertical_spacing=0.1,
                        row_heights=[0.34, 0.33, 0.33],
                        subplot_titles=("Measured GPU kernels", "Sampled GPU activity",
                                        "Inside one CTA of a fused pair (same SM clock)"))
    categories = {
        "Fused recovery + backward": "#845ec2",
        "Initial forward": "#8ecae6",
        "Even-layer backward": "#d62828",
        "Other kernels": "#a7a7a7",
    }
    forward_stream = kernels[0][2]
    for label, color in categories.items():
        xs, ys, names = [], [], []
        for start, end, stream, name in kernels:
            is_fused = "fp16_fused_recovery_backward_pair" in name
            is_gemm = "gemm" in name.lower() or "xmma" in name.lower()
            role = ("Fused recovery + backward" if is_fused else
                    "Initial forward" if is_gemm and stream == forward_stream else
                    "Even-layer backward" if is_gemm else "Other kernels")
            if role != label:
                continue
            xs.extend(((start-origin)/1e6, (end-origin)/1e6, None))
            ys.extend((label, label, None))
            names.extend((name, name, None))
        fig.add_trace(go.Scatter(x=xs, y=ys, customdata=names, mode="lines", name=label,
                                 line=dict(color=color, width=15),
                                 hovertemplate="%{customdata}<br>%{x:.3f} ms<extra></extra>"), row=1, col=1)

    for term, label, color in (("Tensor Active", "Tensor pipe active %", "#d62828"),
                                ("SM Issue", "SM issue %", "#023047"),
                                ("Compute Warps in Flight", "Compute warps in flight %", "#008b8b")):
        metric = db.execute("SELECT metricId FROM TARGET_INFO_GPU_METRICS WHERE metricName LIKE ? LIMIT 1",
                            (term + " [Throughput %]",)).fetchone()[0]
        values = db.execute("SELECT timestamp,value FROM GPU_METRICS WHERE metricId=? ORDER BY timestamp",
                            (metric,)).fetchall()
        fig.add_trace(go.Scatter(x=[(t-origin)/1e6 for t, _ in values],
                                 y=[v for _, v in values], mode="lines", name=label,
                                 line=dict(color=color, width=1.5)), row=2, col=1)

    with args.intervals.open(newline="") as file:
        interval = next(csv.DictReader(file))
    base = int(interval["simt_start_clock"])
    for label, key, color in ((("Recovery Tensor Core warps 0–1" if args.tensor_forward else "Recovery SIMT warps 0–1"), "simt", "#fb8500"),
                               ("Backward tensor warps 2–3", "tensor", "#d62828")):
        start = (int(interval[f"{key}_start_clock"])-base)/1e6
        end = (int(interval[f"{key}_end_clock"])-base)/1e6
        fig.add_trace(go.Scatter(x=[start,end], y=[label,label], mode="lines+markers", name=label,
                                 line=dict(color=color,width=16), marker=dict(size=6),
                                 hovertemplate="%{x:.3f} million SM cycles<extra></extra>"), row=3, col=1)
    fig.update_layout(title="FP16 fused pair: " + ("Tensor Core" if args.tensor_forward else "SIMT") + " recovery and tensor backward in one CUDA block", height=900,
                      hovermode="closest", legend=dict(orientation="h",y=1.08),
                      annotations=[dict(text="Warp interval overlap shows concurrent lifetimes; sampled counters do not establish same-cycle instruction issue.",
                                        x=0.5,y=-0.1,xref="paper",yref="paper",showarrow=False,font=dict(size=12))])
    fig.update_yaxes(title_text="Kernel role", row=1,col=1, type="category")
    fig.update_yaxes(title_text="Sampled activity %", row=2,col=1,range=[0,100])
    fig.update_yaxes(title_text="Warps", row=3,col=1,type="category")
    fig.update_xaxes(title_text="GPU time since first kernel (ms)", row=1,col=1)
    fig.update_xaxes(title_text="GPU time since first kernel (ms)", row=2,col=1)
    fig.update_xaxes(title_text="SM clock since recovery starts (millions of cycles)", row=3,col=1)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    fig.write_html(args.output,include_plotlyjs=True)
    print(args.output)


if __name__ == "__main__":
    main()
