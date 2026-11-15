"""Classify missing small/large overlap using the labeled Nsight exports."""
import sqlite3
from pathlib import Path
from collections import defaultdict
import statistics

ROOT = Path(__file__).parent / "results"
CAPTURES = ("small_serial_compare", "medium_serial_compare", "medium_missing_pairs", "large_serial_compare")


def main():
    data = {}
    for capture in CAPTURES:
        db = sqlite3.connect(ROOT / f"{capture}.sqlite")
        ranges = db.execute("SELECT start,end,text FROM NVTX_EVENTS WHERE text LIKE '% | CONCURRENT | repeat 1%' AND end IS NOT NULL").fetchall()
        runtime = {corr: start for start, corr in db.execute("SELECT start,correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME WHERE correlationId IS NOT NULL")}
        kernels = db.execute("SELECT start,end,correlationId FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE correlationId IS NOT NULL AND start >= 0 AND end > start AND end-start < 10000000").fetchall()
        for a,b,label in ranges:
            if not label.endswith(" | FORWARD launches"):
                continue
            base = label.rsplit(" | ",1)[0]
            back = next(((x,y) for x,y,t in ranges if t == base+" | BACKWARD launches"), None)
            if back is None:
                continue
            ba,bb = back
            f = [(s,e) for s,e,c in kernels if c in runtime and a <= runtime[c] <= b]
            g = [(s,e) for s,e,c in kernels if c in runtime and ba <= runtime[c] <= bb]
            if not f or not g:
                continue
            f0,f1=min(x[0] for x in f),max(x[1] for x in f)
            g0,g1=min(x[0] for x in g),max(x[1] for x in g)
            key=base.rsplit(" | CONCURRENT",1)[0]
            data[key]={"forward_gpu_us":(f1-f0)/1000,
                       "backward_cpu_start_minus_forward_gpu_end_us":(ba-f1)/1000,
                       "backward_gpu_start_minus_forward_gpu_end_us":(g0-f1)/1000,
                       "forward_enqueue_cpu_us":(b-a)/1000,
                       "forward_gpu_start_minus_cpu_start_us":(f0-a)/1000,
                       "first_backward_gpu_start_minus_cpu_start_us":(g0-ba)/1000,
                       "gpu_window_overlap_us":max(0,min(f1,g1)-max(f0,g0))/1000}
        db.close()
    for size in ("Small","Medium","Large"):
        rows=[v for k,v in data.items() if k.startswith(size+" |")]
        no=[v for v in rows if v["gpu_window_overlap_us"]==0]
        late=sum(v["backward_cpu_start_minus_forward_gpu_end_us"]>=0 for v in no)
        print(size,"pairs",len(rows),"no_window_overlap",len(no),"backward_CPU_started_after_forward_GPU_end",late)
        for field in ("forward_gpu_us","forward_enqueue_cpu_us","backward_cpu_start_minus_forward_gpu_end_us","backward_gpu_start_minus_forward_gpu_end_us"):
            print(" ",field,"median",round(statistics.median(v[field] for v in rows),1))
    for key in ("Small | FORWARD MLP + BACKWARD MLP","Medium | FORWARD MLP + BACKWARD MLP","Large | FORWARD MLP + BACKWARD MLP"):
        print(key,data.get(key))


if __name__ == "__main__":
    main()
