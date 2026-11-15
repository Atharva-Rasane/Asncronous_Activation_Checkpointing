"""Build an interactive kernel/register timeline from the Nsight Systems SQLite export."""
import argparse
import math
import sqlite3
from pathlib import Path

import plotly.graph_objects as go
from plotly.subplots import make_subplots


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[1]
    parser.add_argument("--sqlite", type=Path, default=root / "build/tiny_fp32_async_measured_occupancy.sqlite")
    parser.add_argument("--output", type=Path, default=root / "results/fp32_async_register_focus_nodes/register_timeline.html")
    args = parser.parse_args()
    db = sqlite3.connect(args.sqlite)
    launches = db.execute("""
        SELECT k.start, k.end, k.streamId, s.value, k.registersPerThread,
               k.blockX*k.blockY*k.blockZ, k.staticSharedMemory+k.dynamicSharedMemory,
               k.localMemoryPerThread
        FROM CUPTI_ACTIVITY_KIND_KERNEL k
        JOIN StringIds s ON s.id=k.demangledName ORDER BY k.start
    """).fetchall()
    iterations = db.execute("""
        SELECT n.start, n.end, COALESCE(n.text,s.value)
        FROM NVTX_EVENTS n LEFT JOIN StringIds s ON s.id=n.textId
        WHERE COALESCE(n.text,s.value) LIKE 'Iteration %' AND n.end IS NOT NULL
        ORDER BY n.start
    """).fetchall()
    if not launches:
        raise SystemExit("No CUDA kernel launches found")
    registers_per_sm, warps_per_sm, blocks_per_sm, shared_per_sm, warp_size = db.execute("""
        SELECT maxRegistersPerSm,maxWarpsPerSm,maxBlocksPerSm,maxShmemPerSm,threadsPerWarp
        FROM TARGET_INFO_GPU WHERE id=0
    """).fetchone()
    origin = launches[0][0]
    fig = make_subplots(rows=6, cols=1, shared_xaxes=True,
                        row_heights=[0.36, 0.15, 0.15, 0.12, 0.14, 0.08], vertical_spacing=0.038,
                        subplot_titles=("CUDA kernel launches by stream",
                                        "Measured compute warps in flight (% of SM warp slots)",
                                        "Measured SM issue and DRAM interface activity",
                                        "Calculated solo occupancy ceiling",
                                        "GEMM duration: whether another GEMM was active at launch",
                                        "Concurrent GEMM kernels"))
    palette = {16: "#84a9c0", 22: "#54b6a4", 122: "#ee9b00", 126: "#ae2012"}
    by_regs = {}
    by_ceiling = {}
    gemm_events = []
    for start, end, stream, name, regs, threads, shared, local in launches:
        record = (start, end, stream, name, regs, threads, shared, local)
        by_regs.setdefault(regs, []).append(record)
        warps_per_block = math.ceil(threads / warp_size)
        register_blocks = registers_per_sm // (regs * threads)
        warp_blocks = warps_per_sm // warps_per_block
        shared_blocks = shared_per_sm // shared if shared else blocks_per_sm
        resident_blocks = min(register_blocks, warp_blocks, shared_blocks, blocks_per_sm)
        ceiling = 100 * resident_blocks * warps_per_block / warps_per_sm
        by_ceiling.setdefault((round(ceiling, 2), register_blocks <= min(warp_blocks, shared_blocks, blocks_per_sm)), []).append(record)
        if "gemm" in name.lower():
            gemm_events.extend(((start, 1), (end, -1)))
    for regs, records in sorted(by_regs.items()):
        x, y, custom = [], [], []
        for start, end, stream, name, _, threads, shared, local in records:
            x.extend(((start-origin)/1e6, (end-origin)/1e6, None))
            y.extend((str(stream), str(stream), None))
            custom.extend(((name, regs, threads, shared, local, (end-start)/1e3),)*2 + (None,))
        fig.add_trace(go.Scatter(x=x, y=y, customdata=custom, mode="lines",
            name=f"{regs} registers/thread", line=dict(color=palette.get(regs, "#666"), width=13),
            hovertemplate="%{customdata[0]}<br>Stream %{y}<br>Start %{x:.3f} ms"
                          "<br>Registers/thread %{customdata[1]}<br>Threads/block %{customdata[2]}"
                          "<br>Shared memory/block %{customdata[3]} B"
                          "<br>Local memory/thread %{customdata[4]} B"
                          "<br>Duration %{customdata[5]:.2f} us<extra></extra>"), row=1, col=1)
    for (ceiling, register_limited), records in sorted(by_ceiling.items()):
        x, y, custom = [], [], []
        for start, end, stream, name, regs, threads, shared, local in records:
            x.extend(((start-origin)/1e6, (end-origin)/1e6, None))
            y.extend((ceiling, ceiling, None))
            custom.extend(((name, regs, threads, stream, shared),)*2 + (None,))
        fig.add_trace(go.Scatter(x=x, y=y, customdata=custom, mode="lines",
            name=f"{ceiling:g}% ceiling" + (" (register limited)" if register_limited else ""),
            line=dict(color="#ae2012" if register_limited else "#54b6a4", width=9),
            hovertemplate="%{customdata[0]}<br>Solo occupancy ceiling %{y:.1f}%"
                          "<br>Registers/thread %{customdata[1]}<br>Threads/block %{customdata[2]}"
                          "<br>Stream %{customdata[3]}<br>Shared memory/block %{customdata[4]} B"
                          "<extra></extra>"), row=4, col=1)
    samples = db.execute("""
        SELECT timestamp,value FROM GPU_METRICS WHERE metricId=23 ORDER BY timestamp
    """).fetchall()
    if not samples:
        raise SystemExit("No sampled compute-warp occupancy metric found")
    fig.add_trace(go.Scatter(x=[(t-origin)/1e6 for t,v in samples],
                             y=[v for t,v in samples], mode="lines",
                             line=dict(color="#005f73", width=2),
                             name="Measured compute warp occupancy",
                             hovertemplate="%{x:.3f} ms: %{y:.1f}% compute warp occupancy<extra></extra>"),
                  row=2, col=1)
    for metric_id, name, color in [
        (15, "SM issue", "#ca6702"),
        (29, "DRAM read interface active", "#7b2cbf"),
        (30, "DRAM write interface active", "#5a189a"),
    ]:
        values = db.execute("SELECT timestamp,value FROM GPU_METRICS WHERE metricId=? ORDER BY timestamp",
                            (metric_id,)).fetchall()
        fig.add_trace(go.Scatter(x=[(t-origin)/1e6 for t,v in values],
                                 y=[v for t,v in values], mode="lines",
                                 line=dict(color=color, width=1.7), name=name,
                                 hovertemplate=f"{name}: %{{y:.1f}}% at %{{x:.3f}} ms<extra></extra>"),
                      row=3, col=1)
    gemms = [launch for launch in launches if "gemm" in launch[3].lower()]
    for kernel_name in sorted(set(launch[3] for launch in gemms)):
        for overlaps in (False, True):
            records = []
            for start, end, stream, name, regs, threads, shared, local in gemms:
                if name != kernel_name:
                    continue
                active_at_launch = any(other_start < start < other_end
                                       for other_start, other_end, *_ in gemms)
                if active_at_launch == overlaps:
                    records.append((start, end))
            if records:
                short_name = kernel_name.replace("ampere_sgemm_", "")
                fig.add_trace(go.Scatter(
                    x=[((start+end)/2-origin)/1e6 for start,end in records],
                    y=[(end-start)/1e3 for start,end in records], mode="markers",
                    marker=dict(color="#ae2012" if overlaps else "#005f73", size=8,
                                symbol={"128x64_tn":"circle", "64x64_nt":"square", "64x64_nn":"diamond"}.get(short_name,"circle")),
                    name=f"{short_name}: {'overlap' if overlaps else 'solo'} at launch",
                    hovertemplate=f"{kernel_name}<br>%{{x:.3f}} ms<br>%{{y:.1f}} µs"
                                  f"<br>Another GEMM active at launch: {overlaps}<extra></extra>"),
                              row=5, col=1)
    count, xs, ys = 0, [], []
    for timestamp, delta in sorted(gemm_events, key=lambda pair: (pair[0], pair[1])):
        count += delta
        xs.append((timestamp-origin)/1e6)
        ys.append(count)
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line_shape="hv",
                             line=dict(color="#005f73", width=2),
                             name="GEMMs in flight", hovertemplate="%{x:.3f} ms: %{y} GEMMs<extra></extra>"),
                  row=6, col=1)
    for start, end, name in iterations:
        fig.add_vrect(x0=(start-origin)/1e6, x1=(end-origin)/1e6,
                      fillcolor="#94d2bd", opacity=0.06, line_width=0,
                      annotation_text=name, annotation_position="top left", row=1, col=1)
    fig.update_layout(title="FP32 async: registers, occupancy, SM issue and DRAM activity",
                      height=1400, hovermode="closest", legend=dict(orientation="h", y=1.08),
                      annotations=[*fig.layout.annotations,
                                   dict(text=f"Measured counters sampled at 10 kHz. DRAM curves show interface-active throughput %, not bytes/sec or a proof of memory stalls. Register ceiling uses {registers_per_sm:,} registers and {warps_per_sm} warp slots per SM and applies to isolated kernels.",
                                        x=0, y=-0.13, xref="paper", yref="paper", showarrow=False, align="left")])
    fig.update_xaxes(range=[0, (max(row[1] for row in launches)-origin)/1e6],
                     title_text="Time since first captured GPU kernel (ms)", row=6, col=1)
    fig.update_yaxes(title_text="CUDA stream ID", row=1, col=1, type="category")
    fig.update_yaxes(title_text="Measured (%)", row=2, col=1, range=[0, 100])
    fig.update_yaxes(title_text="Activity (%)", row=3, col=1, range=[0, 100])
    fig.update_yaxes(title_text="Solo ceiling (%)", row=4, col=1, range=[0, 110])
    fig.update_yaxes(title_text="Duration (µs)", row=5, col=1, rangemode="tozero")
    fig.update_yaxes(title_text="Count", row=6, col=1, rangemode="tozero", dtick=1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(args.output, include_plotlyjs=True)
    print(args.output)


if __name__ == "__main__":
    main()
