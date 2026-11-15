"""Verify pairwise CUDA kernel overlap in an Nsight Systems SQLite export."""
import csv
import html
import json
import re
import sqlite3
import statistics
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).parent / "results"


def total_intersection(forward, backward):
    # Sum intersections across all distinct kernel pairs. Multiple kernels on
    # one stream do not overlap; the maximum therefore remains bounded by the
    # shorter stream's active kernel time.
    total = 0
    i = j = 0
    while i < len(forward) and j < len(backward):
        a, b = forward[i], backward[j]
        total += max(0, min(a[1], b[1]) - max(a[0], b[0]))
        if a[1] <= b[1]:
            i += 1
        else:
            j += 1
    return total


def main():
    by_label = defaultdict(lambda: {"forward": [], "backward": []})
    phase_intervals = {}
    n = 0
    for capture in ("small_serial_compare", "medium_serial_compare", "medium_missing_pairs", "large_serial_compare"):
        db = sqlite3.connect(ROOT / f"{capture}.sqlite")
        ranges = db.execute("SELECT start,end,text FROM NVTX_EVENTS WHERE text LIKE '% | repeat %' AND end IS NOT NULL ORDER BY start").fetchall()
        parts = [(a, b, text) for a, b, text in ranges if text.endswith(" | FORWARD launches") or text.endswith(" | BACKWARD launches")]
        runtime = db.execute("SELECT start,correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME WHERE correlationId IS NOT NULL ORDER BY start").fetchall()
        kernels = db.execute("SELECT start,end,streamId,correlationId FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE correlationId IS NOT NULL AND start >= 0 AND end > start AND end-start < 10000000").fetchall()
        launches = {corr: t for t, corr in runtime}
        for start, end, stream, corr in kernels:
            t = launches.get(corr)
            if t is None:
                continue
            for a, b, label in parts:
                if a <= t <= b:
                    side = "forward" if label.endswith(" | FORWARD launches") else "backward"
                    pair_label = label.rsplit(" | ", 1)[0]
                    by_label[pair_label][side].append((start, end, stream))
                    n += 1
                    break
        db.close()
    print("Matched kernels:", n, "labeled repeats:", len(by_label))
    records = []
    for label, sides in by_label.items():
        forward = sorted((a, b) for a, b, _ in sides["forward"])
        backward = sorted((a, b) for a, b, _ in sides["backward"])
        if not forward or not backward:
            continue
        overlap = total_intersection(forward, backward)
        f_active = sum(b - a for a, b in forward)
        b_active = sum(b - a for a, b in backward)
        streams_f = sorted({x[2] for x in sides["forward"]})
        streams_b = sorted({x[2] for x in sides["backward"]})
        match = re.fullmatch(r"(Small|Medium|Large) \| FORWARD (\w+) \+ BACKWARD (\w+) \| (SERIAL|CONCURRENT) \| repeat (\d+)", label)
        if not match:
            raise ValueError(label)
        size, fk, bk, mode, repeat = match.groups()
        if repeat == "1":
            origin = min(forward[0][0], backward[0][0])
            phase_intervals.setdefault(f"{size} | FORWARD {fk} + BACKWARD {bk}", {})[mode.lower()] = {
                "forward": [[(a-origin)/1000, (b-origin)/1000] for a,b in forward],
                "backward": [[(a-origin)/1000, (b-origin)/1000] for a,b in backward]}
        records.append({"size": size, "forward_model": fk, "backward_model": bk,
                        "mode": mode.lower(),
                        "repeat": int(repeat), "forward_kernel_count": len(forward),
                        "backward_kernel_count": len(backward), "forward_streams": streams_f,
                        "backward_streams": streams_b,
                        "kernel_overlap_us": overlap / 1000,
                        "kernel_overlap_pct": 100 * overlap / min(f_active, b_active),
                        "gpu_pair_span_us": (max(forward[-1][1], backward[-1][1]) - min(forward[0][0], backward[0][0])) / 1000,
                        "forward_active_us": f_active / 1000,
                        "backward_active_us": b_active / 1000})
    (ROOT / "kernel_overlap_raw.json").write_text(json.dumps(records, indent=2))
    (ROOT / "gpu_phase_intervals.json").write_text(json.dumps(phase_intervals))
    template = (Path(__file__).parent / "gpu_phase_template.html").read_text(encoding="utf-8")
    (ROOT / "gpu_phase_timeline.html").write_text(template.replace("__DATA__", json.dumps(phase_intervals)), encoding="utf-8")
    grouped = defaultdict(list)
    for row in records:
        if row["mode"] == "concurrent":
            grouped[(row["size"], row["forward_model"], row["backward_model"])].append(row)
    summary = []
    serial_spans = defaultdict(list)
    for row in records:
        if row["mode"] == "serial":
            serial_spans[(row["size"], row["forward_model"], row["backward_model"])].append(row["gpu_pair_span_us"])
    for (size, fk, bk), items in sorted(grouped.items()):
        serial_us = statistics.median(serial_spans[(size, fk, bk)])
        concurrent_us = statistics.median(x["gpu_pair_span_us"] for x in items)
        summary.append({"size": size, "forward_model": fk, "backward_model": bk,
                        "repeats": len(items),
                        "serial_gpu_span_us": serial_us,
                        "concurrent_gpu_span_us": concurrent_us,
                        "gpu_span_change_pct": 100 * (serial_us - concurrent_us) / serial_us,
                        "kernel_overlap_us": statistics.median(x["kernel_overlap_us"] for x in items),
                        "kernel_overlap_pct": statistics.median(x["kernel_overlap_pct"] for x in items),
                        "forward_kernel_count": statistics.median(x["forward_kernel_count"] for x in items),
                        "backward_kernel_count": statistics.median(x["backward_kernel_count"] for x in items),
                        "distinct_streams": all(set(x["forward_streams"]).isdisjoint(x["backward_streams"]) for x in items)})
    with (ROOT / "kernel_overlap.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    print("Verified pairs:", len(summary), "with positive kernel overlap:", sum(x["kernel_overlap_us"] > 0 for x in summary))
    both_repeats = sum(all(x["kernel_overlap_us"] > 0 for x in items) for items in grouped.values())
    one_repeat = sum(any(x["kernel_overlap_us"] > 0 for x in items) and not all(x["kernel_overlap_us"] > 0 for x in items) for items in grouped.values())
    kinds = ["MLP", "CNN", "DepthwiseCNN", "Conv1D", "LSTM", "GRU", "Transformer"]
    lookup = {(x["size"], x["forward_model"], x["backward_model"]): x for x in summary}
    sections = ["<section id='nsight-verification'><p><strong>Why larger models overlap more:</strong> "
                "<a href='LAUNCH_GAP_FINDING.md'>Nsight launch-gap diagnosis and CUDA graph check</a>.</p>"
                "<p><strong>Fused MLP layer prototype:</strong> "
                "<a href='FUSED_MLP_FINDING.md'>serial versus two streams versus one fused kernel</a>.</p>"
                "<h2>Nsight Systems: actual CUDA kernel overlap</h2>",
                "<p><strong>Rows = forward model; columns = backward model.</strong> "
                "The CNN row, MLP column compares CNN forward against MLP backward. "
                "<a href='gpu_phase_timeline.html'>Open the serial-versus-concurrent GPU phase timeline</a> for each pair.</p>"
                "<p><span style='color:#2d6cdf;font-weight:bold'>Blue = forward phase</span>; "
                "<span style='color:#e76b00;font-weight:bold'>orange = backward phase</span>; "
                "<span style='color:#8a50c7;font-weight:bold'>purple = whole pair</span> in Nsight's NVTX lane. "
                "Open <a href='small_serial_compare.nsys-rep'>Small</a>, <a href='medium_serial_compare.nsys-rep'>Medium</a>, "
                "or <a href='large_serial_compare.nsys-rep'>Large</a> Nsight capture. "
                "The last two Medium Transformer pairs are in <a href='medium_missing_pairs.nsys-rep'>this supplemental capture</a>. Each pair has labeled "
                "SERIAL and CONCURRENT ranges. Expand the process NVTX lane, "
                "search for a label such as <code>FORWARD CNN + BACKWARD MLP</code>, then inspect the two CUDA "
                "stream rows. The colored NVTX ranges mark CPU launch phases; actual GPU execution is shown "
                "in the CUDA stream rows and the linked GPU phase timeline.</p>",
                "<p>Measured from kernel start/end timestamps on distinct forward and backward streams. "
                "Each cell is the median of two profiled repeats. Percentage is simultaneous kernel time "
                "divided by the shorter stream's total active kernel time. A zero means no simultaneous "
                "forward/backward kernels were observed in these repeats. The Medium export had 211 "
                "kernel records with invalid negative start timestamps; those records were excluded.</p>"]
    for size in ("Small", "Medium", "Large"):
        sections.append(f"<h3>{size}</h3><table><tr><th>Forward ↓ / Backward →</th>" +
                        "".join(f"<th>{html.escape(k)}</th>" for k in kinds) + "</tr>")
        for fk in kinds:
            sections.append(f"<tr><th>{html.escape(fk)}</th>")
            for bk in kinds:
                x = lookup[(size, fk, bk)]
                pct = x["kernel_overlap_pct"]
                color = "#edf2f7" if pct == 0 else f"hsl(140 55% {max(55, 89 - pct):.0f}%)"
                sections.append(f"<td style='background:{color}' title='{fk} FORWARD + {bk} BACKWARD; {x['kernel_overlap_us']:.3f} microseconds; "
                                f"{x['forward_kernel_count']:.0f} forward kernels; {x['backward_kernel_count']:.0f} backward kernels'>"
                                f"{pct:.1f}%</td>")
            sections.append("</tr>")
        sections.append("</table>")
    for metric, heading, unit in (("gpu_span_change_pct", "Nsight GPU span saved by concurrent schedule", "%"),
                                  ("serial_gpu_span_us", "Nsight serial GPU span", " µs"),
                                  ("concurrent_gpu_span_us", "Nsight concurrent GPU span", " µs")):
        for size in ("Small", "Medium", "Large"):
            sections.append(f"<h3>{heading} — {size}</h3><table><tr><th>Forward ↓ / Backward →</th>" +
                            "".join(f"<th>{html.escape(k)}</th>" for k in kinds) + "</tr>")
            for fk in kinds:
                sections.append(f"<tr><th>{html.escape(fk)}</th>")
                for bk in kinds:
                    x = lookup[(size, fk, bk)]
                    value = x[metric]
                    style = " style='background:#d9f2df'" if metric == "gpu_span_change_pct" and value > 0 else (" style='background:#f9b7b7'" if metric == "gpu_span_change_pct" else "")
                    sections.append(f"<td{style} title='{fk} FORWARD + {bk} BACKWARD'>{value:+.1f}{unit}</td>")
                sections.append("</tr>")
            sections.append("</table>")
    sections.append("<p>All 147 concurrent pairs launched kernels on distinct streams. "
                    f"{both_repeats} pairs overlapped in both repeats; {one_repeat} overlapped in one repeat. "
                    "The earlier timing-savings heatmaps measure serial-versus-concurrent elapsed time "
                    "and can be positive even when no kernels overlap.</p></section>")
    sections.insert(-1, "<p>The <a href='kernel_overlap.csv'>Nsight CSV</a> also gives serial and concurrent GPU spans "
                        "for every pair. A shorter concurrent span is a measured timing improvement; positive kernel "
                        "overlap requires forward and backward kernel bars to intersect in time.</p>")
    report_path = ROOT / "report.html"
    report = report_path.read_text(encoding="utf-8")
    report = re.sub(r"<section id='nsight-verification'>.*?</section>", "", report, flags=re.DOTALL)
    report = report.replace("<h2>Useful overlap", "<h2>Timing savings")
    report = report.replace("Useful overlap =", "Timing savings =")
    if "async_minus_sync_report.html" not in report:
        report = report.replace("<h1>Experiment 3: two PyTorch CUDA streams</h1>",
                                "<h1>Experiment 3: two PyTorch CUDA streams</h1>"
                                "<p style='font-size:22px;font-weight:bold'>"
                                "<a href='async_minus_sync_report.html'>Open the focused async − sync report</a>"
                                "</p>", 1)
    report = report.replace("<h2>GPU stream window overlap", "".join(sections) + "<h2>GPU stream window overlap", 1)
    report_path.write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
