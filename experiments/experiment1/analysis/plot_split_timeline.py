"""Visualize CUDA-core recovery against tensor-core backward from an Nsight Systems export."""
import argparse
import sqlite3
from pathlib import Path

import plotly.graph_objects as go
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[1]
DATABASE = ROOT / "build/tiny_simt_async_split_metrics.sqlite"
OUTPUT = ROOT / "results/tiny_simt_async_split_metrics/split_timeline.html"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fp32-tf32", action="store_true", help="Use the FP32 forward / TF32 backward capture")
    parser.add_argument("--fp16-simt", action="store_true", help="Use FP16 CUDA-core recovery / FP16 tensor-core backward labels")
    parser.add_argument("--pair-boundary", action="store_true", help="Use the corrected paired scheduling capture")
    parser.add_argument("--database", type=Path, help="Override the Nsight Systems SQLite export")
    parser.add_argument("--output", type=Path, help="Override the HTML output path")
    args = parser.parse_args()
    database = args.database or (ROOT / "build/tiny_fp32_tf32_backward_worker_pair_boundary.sqlite" if args.pair_boundary else ROOT / "build/tiny_fp32_tf32_backward_async.sqlite" if args.fp32_tf32 else DATABASE)
    output = args.output or (ROOT / "results/fp32_tf32_backward_worker_pair_boundary_trace/split_timeline.html" if args.pair_boundary else ROOT / "results/fp32_tf32_backward_async/split_timeline.html" if args.fp32_tf32 else OUTPUT)
    db = sqlite3.connect(database)
    launches = db.execute("""
        SELECT k.start,k.end,k.streamId,s.value,k.registersPerThread
        FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.demangledName
        ORDER BY k.start
    """).fetchall()
    origin = launches[0][0]
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True,
                        row_heights=[0.58, 0.23, 0.19], vertical_spacing=0.07,
                        subplot_titles=("Actual GPU kernels by role and stream",
                                        "Measured tensor activity and compute warps in flight",
                                        "GEMMs running at the same time"))
    roles = {
        18: ("Initial forward · CUDA cores" if args.fp32_tf32 or args.pair_boundary else "Initial forward · tensor cores", "#8ecae6"),
        19: ("Recovery forward · CUDA cores", "#fb8500"),
        20: ("Backward · TF32 tensor cores" if args.fp32_tf32 or args.pair_boundary else "Backward · FP16 tensor cores", "#d62828"),
    }
    for stream, (label, color) in roles.items():
        x, y, detail = [], [], []
        for start, end, sid, name, registers in launches:
            if sid != stream:
                continue
            x.extend(((start-origin)/1e6, (end-origin)/1e6, None))
            y.extend((label, label, None))
            detail.extend(((name, registers, (end-start)/1e3),)*2 + (None,))
        fig.add_trace(go.Scatter(x=x, y=y, customdata=detail, mode="lines", name=label,
                                 line=dict(color=color, width=16),
                                 hovertemplate="%{customdata[0]}<br>%{y}<br>Registers/thread %{customdata[1]}"
                                               "<br>Duration %{customdata[2]:.1f} µs<extra></extra>"), row=1, col=1)
    has_metrics = db.execute("SELECT 1 FROM sqlite_master WHERE name='GPU_METRICS'").fetchone()
    if has_metrics:
        for metric, label, color in [(16,"Tensor pipe active (%)","#d62828"),
                                     (23,"Compute warps in flight (%)","#023047")]:
            samples = db.execute("SELECT timestamp,value FROM GPU_METRICS WHERE metricId=? ORDER BY timestamp",
                                 (metric,)).fetchall()
            fig.add_trace(go.Scatter(x=[(t-origin)/1e6 for t,v in samples],
                                     y=[v for t,v in samples], mode="lines", name=label,
                                     line=dict(color=color, width=2)), row=2, col=1)
    else:
        fig.add_annotation(text="GPU metrics were not collected in this capture", xref="x2 domain",
                           yref="y2 domain", x=0.5, y=0.5, showarrow=False)
    events = []
    for start, end, stream, name, _ in launches:
        if "gemm" in name.lower() or "xmma" in name.lower():
            events.extend(((start,stream,1), (end,stream,-1)))
    counts = {19:0,20:0}
    points = {19:[],20:[]}
    for time,stream,delta in sorted(events):
        if stream not in counts:
            continue
        counts[stream] += delta
        for sid in counts:
            points[sid].append(((time-origin)/1e6,counts[sid]))
    for stream,color in [(19,"#fb8500"),(20,"#d62828")]:
        fig.add_trace(go.Scatter(x=[x for x,y in points[stream]],y=[y for x,y in points[stream]],
                                 name=roles[stream][0]+" GEMMs", mode="lines",line_shape="hv",
                                 line=dict(color=color,width=2)),row=3,col=1)
    fig.update_layout(title="FP16 storage: CUDA-core recovery and FP16 tensor-core backward" if args.fp16_simt else "FP32 storage: CUDA-core forward and TF32 tensor-core backward (paired schedule)" if args.pair_boundary else "FP32 storage: CUDA-core forward and TF32 tensor-core backward" if args.fp32_tf32 else "Mixed precision: CUDA-core recovery and tensor-core backward",
                      height=900,hovermode="x unified",legend=dict(orientation="h",y=1.08))
    fig.update_yaxes(title_text="GPU stream",row=1,col=1,type="category")
    fig.update_yaxes(title_text="Sampled activity (%)",row=2,col=1,range=[0,100])
    fig.update_yaxes(title_text="Active GEMMs",row=3,col=1,range=[0,2],dtick=1)
    fig.update_xaxes(title_text="Time since first captured GPU kernel (ms)",row=3,col=1)
    output.parent.mkdir(parents=True,exist_ok=True)
    fig.write_html(output,include_plotlyjs=True)
    print(output)


if __name__ == "__main__":
    main()
