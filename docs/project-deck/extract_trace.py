"""Cut a short window of backward out of the Nsight trace (job 24635171, GPU 0) for the timeline figure.

    python3 extract_trace.py nsys_24635171.sqlite > trace_windows.json

Each kernel -> [start_ms, end_ms, stream lane, kind, block], times relative to the first backward kernel of the step.
kind: bwd / fwd / rec (recompute) / rs (reduce-scatter) / ag (all-gather) / opt. A kernel's kind comes from the NVTX
range its launch fell in (CPU side), so sync recompute on the compute stream is still tagged 'rec'.
"""
import json, re, sqlite3, sys

db = sqlite3.connect(sys.argv[1]); q = lambda s: db.execute(s).fetchall()
ker = q("""SELECT k.start, k.end, k.streamId, s.value, r.start, k.globalPid>>24 FROM CUPTI_ACTIVITY_KIND_KERNEL k
           JOIN StringIds s ON s.id=k.shortName JOIN CUPTI_ACTIVITY_KIND_RUNTIME r
           ON r.correlationId=k.correlationId AND (r.globalTid>>24)=(k.globalPid>>24) WHERE k.deviceId=0""")
pid = ker[0][5]
nv = q("""SELECT n.start, n.end, COALESCE(n.text, s.value), n.globalTid>>24 FROM NVTX_EVENTS n
          LEFT JOIN StringIds s ON s.id=n.textId WHERE n.eventType IN (59,60) AND n.end IS NOT NULL""")
nv = [(a, b, n) for a, b, n, p in nv if p == pid]
work = [(a, b, n) for a, b, n in nv if re.match(r"(fwd|bwd|recompute|optimizer) ?", n)]

def kind_of(k):
    if "ReduceScatter" in k[3]: return "rs", None
    if "AllGather" in k[3]: return "ag", None
    hits = [(b - a, n) for a, b, n in work if a <= k[4] <= b]
    if not hits: return "other", None
    n = min(hits)[1]  # innermost range
    m = re.search(r"b(\d+)", n)
    return {"fwd": "fwd", "bwd": "bwd", "recompute": "rec", "optimizer": "opt"}[n.split()[0]], (int(m.group(1)) if m else None)

lane = lambda s: {7: "compute", 27: "prefetch"}.get(s, "recovery")
out = {}
for variant in sys.argv[2:] or ["zero3+prefetch2+sync", "zero3+prefetch2+async", "zero3+sync", "zero3+async"]:
    s0, s1, _ = next(x for x in nv if x[2] == f"step {variant} 2")
    ks = sorted(k for k in ker if s0 <= k[4] <= s1)
    tagged = [(k, *kind_of(k)) for k in ks]
    t0 = min(k[0] for k, kd, _ in tagged if kd == "bwd")
    rows = [[round((k[0] - t0) / 1e6, 4), round((k[1] - t0) / 1e6, 4), lane(k[2]), kd, b] for k, kd, b in tagged]
    rs = [r[1] - r[0] for r in rows if r[3] == "rs"]
    out[variant] = {"kernels": [r for r in rows if -2 <= r[0] <= 40],
                    "rs_mean_us": round(1e3 * sum(rs) / len(rs)), "step_ms": round((max(k[1] for k in ks) - min(k[0] for k in ks)) / 1e6, 1)}
json.dump(out, sys.stdout)
