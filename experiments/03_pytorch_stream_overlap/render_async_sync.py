"""Render the paired 51-repeat async-minus-sync comparison from summary.csv."""
import csv
import argparse
import html
from pathlib import Path


ROOT = Path(__file__).parent / "results"
KINDS = ("MLP", "CNN", "DepthwiseCNN", "Conv1D", "LSTM", "GRU", "Transformer")
SIZES = ("Small", "Medium", "Large")


def main():
    global ROOT
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    ROOT = args.output
    rows = list(csv.DictReader((ROOT / "summary.csv").open(newline="")))
    lookup = {(r["size"], r["forward_model"], r["backward_model"]): r for r in rows}
    if len(lookup) != 147:
        raise ValueError(f"Expected 147 pair results, found {len(lookup)}")
    parts = ["""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Experiment 3 | Async minus sync</title>
<style>
body{font:16px/1.45 system-ui,sans-serif;max-width:1250px;margin:30px auto;padding:0 18px;color:#172332}
h1{margin-bottom:4px}h2{margin-top:42px}p{max-width:1000px}.lead{font-size:20px}
.legend{display:flex;gap:14px;flex-wrap:wrap;margin:16px 0}.tag{padding:7px 12px;border-radius:8px;font-weight:650}
.fast{background:#ccefd7}.slow{background:#f8d0d0}.uncertain{background:#e7edf3}
.scroll{overflow-x:auto}table{border-collapse:separate;border-spacing:0;width:100%;min-width:950px}
th,td{border:1px solid #d3dce7;padding:9px;text-align:center;vertical-align:middle}
th{background:#172332;color:white;position:sticky;top:0}th:first-child{text-align:left;position:sticky;left:0;z-index:2}
td strong{font-size:17px}td small{font-size:11px;color:#3d4d5e;display:block;margin-top:4px}
.caption{font-size:13px;color:#56667a}.links a{margin-right:15px}
</style></head><body>
<h1>Experiment 3: async − sync</h1>
<p class="lead">Negative = async faster. Positive = async slower.</p>
<p><strong>Sync</strong> is the serial forward-then-backward schedule. <strong>Async</strong> runs the same independent forward and backward jobs on two CUDA streams. Every cell uses 51 paired timing rounds with alternating order. The large number is the median paired difference; the small number is its bootstrap 95% confidence interval.</p>
<div class="legend"><span class="tag fast">Green: async reliably faster</span>
<span class="tag slow">Red: async reliably slower</span>
<span class="tag uncertain">Gray: interval includes zero</span></div>
<p class="links"><a href="report.html">Full report and Nsight kernel overlap</a>
<a href="gpu_phase_timeline.html">Serial versus async GPU timeline</a>
<a href="summary.csv">Download timing CSV</a></p>
<p><strong>How to read a cell:</strong> CNN row × MLP column means CNN <em>forward</em> versus MLP <em>backward</em>.</p>
"""]

    for size in SIZES:
        parts.append(f"<h2>{size}: async − sync</h2><div class='scroll'><table><tr><th>Forward ↓ / Backward →</th>")
        parts.extend(f"<th>{html.escape(k)}</th>" for k in KINDS)
        parts.append("</tr>")
        for fk in KINDS:
            parts.append(f"<tr><th>{html.escape(fk)}</th>")
            for bk in KINDS:
                r = lookup[(size, fk, bk)]
                delta = float(r["async_minus_serial_ms"])
                pct = float(r["async_minus_serial_pct"])
                lo, hi = float(r["delta_ms_ci_low"]), float(r["delta_ms_ci_high"])
                css = "fast" if hi < 0 else "slow" if lo > 0 else "uncertain"
                title = html.escape(f"{fk} forward {r['forward_shape']} + {bk} backward {r['backward_shape']}; sync {float(r['serial_ms']):.3f} ms; async {float(r['concurrent_ms']):.3f} ms")
                parts.append(f"<td class='{css}' title='{title}'><strong>{delta:+.3f} ms</strong>"
                             f"<small>{pct:+.1f}% of sync</small>"
                             f"<small>95% CI [{lo:+.3f}, {hi:+.3f}] ms</small></td>")
            parts.append("</tr>")
        parts.append("</table></div><p class='caption'>Hover a cell for the model shapes and individual sync/async median times.</p>")
    faster = sum(float(r["delta_ms_ci_high"]) < 0 for r in rows)
    slower = sum(float(r["delta_ms_ci_low"]) > 0 for r in rows)
    parts.append(f"<p><strong>Summary:</strong> {faster} of 147 pairs favored async, {slower} favored sync, and {147-faster-slower} were inconclusive by this interval rule. Timing difference alone does not prove CUDA kernels overlapped; see the linked Nsight analysis.</p></body></html>")
    document = "".join(parts)
    if ROOT.name == "two_workers":
        document = document.replace("<h1>Experiment 3: async − sync</h1>",
            "<h1>Experiment 3: two CPU workers, async − sync</h1>"
            "<p>Two persistent CPU threads submit forward and backward on separate CUDA streams after a common CPU barrier. "
            "Python and driver scheduling may still introduce launch skew. "
            "<a href='../async_minus_sync_report.html'>Original single CPU thread results</a></p>")
        document = document.replace('<a href="gpu_phase_timeline.html">Serial versus async GPU timeline</a>', '')
    (ROOT / "async_minus_sync_report.html").write_text(document, encoding="utf-8")


if __name__ == "__main__":
    main()
