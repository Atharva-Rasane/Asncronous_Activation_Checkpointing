"""Inspect GPU kernel overlap in the small MLP graph-order Nsight capture."""
import sqlite3
from pathlib import Path


def overlap(a,b):
    return sum(max(0,min(x[1],y[1])-max(x[0],y[0])) for x in a for y in b)


db=sqlite3.connect(Path(__file__).parent/'results'/'mlp_graph_order_small_nodes.sqlite')
ranges=db.execute("select start,end,text from NVTX_EVENTS where text like 'Small % repeat %' and end is not null order by start").fetchall()
kernels=db.execute("select start,end,streamId from CUPTI_ACTIVITY_KIND_KERNEL where start>=0 and end>start").fetchall()
for a,b,label in ranges:
    rows=[(s,e,stream) for s,e,stream in kernels if a<=s and e<=b]
    streams={stream for _,_,stream in rows}
    if len(streams)!=2:
        print(label,'streams',streams,'kernels',len(rows))
        continue
    sides=[sorted((s,e) for s,e,stream in rows if stream==sid) for sid in sorted(streams)]
    print(label,'streams',sorted(streams),'kernels',[len(v) for v in sides],
          'kernel_overlap_us',round(overlap(*sides)/1000,3))
