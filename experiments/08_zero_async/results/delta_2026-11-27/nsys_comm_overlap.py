"""Nsight (bench_zero.py --nvtx, nsys export --type sqlite): per timed step on GPU 0, reduce-scatter and all-gather
kernel time and how much of it ran concurrently with recompute kernels.

    python3 nsys_comm_overlap.py nsys_24635171.sqlite
"""
import sqlite3, sys, statistics as st
db = sqlite3.connect(sys.argv[1]); q = lambda s: db.execute(s).fetchall()
ker = q("""SELECT k.start, k.end, k.streamId, s.value, r.start, r.globalTid>>24 FROM CUPTI_ACTIVITY_KIND_KERNEL k
           JOIN StringIds s ON s.id=k.shortName JOIN CUPTI_ACTIVITY_KIND_RUNTIME r
           ON r.correlationId=k.correlationId AND (r.globalTid>>24)=(k.globalPid>>24) WHERE k.deviceId=0""")
pid = ker[0][5]
nv = q("""SELECT n.start, n.end, COALESCE(n.text, s.value), n.globalTid>>24 FROM NVTX_EVENTS n LEFT JOIN StringIds s ON s.id=n.textId
          WHERE n.eventType IN (59,60) AND n.end IS NOT NULL""")
nv = [x for x in nv if x[3] == pid]
rec = [(a, b) for a, b, n, _ in nv if n.startswith("recompute b")]
rec_streams = {k[2] for k in ker if not k[3].startswith("nccl") and any(a <= k[4] <= b for a, b in rec)}
def overlap(k, others):
    return sum(max(0, min(k[1], o[1]) - max(k[0], o[0])) for o in others)
out = {}
for s0, s1, name, _ in sorted(x for x in nv if x[2].startswith("step ")):
    v = name.split()[1]
    ks = [k for k in ker if s0 <= k[4] <= s1]
    recs = [k for k in ks if k[2] in rec_streams and not k[3].startswith("nccl")]
    for kind in ("ReduceScatter", "AllGather"):
        kk = [k for k in ks if kind in k[3]]
        d = out.setdefault((v, kind), [[], [], []])
        d[0].append(sum(k[1] - k[0] for k in kk) / 1e6); d[1].append(overlap_sum := sum(overlap(k, recs) for k in kk) / 1e6); d[2].append(len(kk))
for (v, kind), (t, o, n) in out.items():
    print(f"{v:24s} {kind:13s} n/step {st.mean(n):4.0f}  kernel ms/step {st.mean(t):5.1f}  overlapped by recompute {st.mean(o):5.1f}  avg us {1e3*st.mean(t)/st.mean(n):5.0f}")
