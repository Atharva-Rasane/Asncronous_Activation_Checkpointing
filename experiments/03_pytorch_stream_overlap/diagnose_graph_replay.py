"""Compare eager versus per-workload CUDA-graph replay for independent MLP pairs."""
import argparse
import statistics

import torch

from run import BUILDERS, CASES, one_measure


def graph_measure(gf, gb, fs, bs, backward_first=False):
    origin = torch.cuda.Event(enable_timing=True)
    f0 = torch.cuda.Event(enable_timing=True)
    f1 = torch.cuda.Event(enable_timing=True)
    b0 = torch.cuda.Event(enable_timing=True)
    b1 = torch.cuda.Event(enable_timing=True)
    origin.record()
    fs.wait_event(origin)
    bs.wait_event(origin)
    def forward():
        with torch.cuda.stream(fs):
            f0.record()
            gf.replay()
            f1.record()
    def backward():
        with torch.cuda.stream(bs):
            b0.record()
            gb.replay()
            b1.record()
    if backward_first:
        backward();forward()
    else:
        forward();backward()
    torch.cuda.synchronize()
    a0,a1=origin.elapsed_time(f0),origin.elapsed_time(f1)
    c0,c1=origin.elapsed_time(b0),origin.elapsed_time(b1)
    return {"pair_ms":max(a1,c1)-min(a0,c0),
            "forward_ms":a1-a0,"backward_ms":c1-c0,
            "backward_start_minus_forward_end_ms":c0-a1,
            "window_overlap_ms":max(0,min(a1,c1)-max(a0,c0))}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--size",choices=("Small","Medium","Large"))
    parser.add_argument("--repeats",type=int,default=51)
    parser.add_argument("--profile",action="store_true")
    args=parser.parse_args()
    torch.manual_seed(3)
    for size_index,size in enumerate(("Small","Medium","Large")):
        if args.size and size!=args.size:
            continue
        width,shape=CASES["MLP"][size_index]
        f=BUILDERS["MLP"](width).cuda().half()
        b=BUILDERS["MLP"](width).cuda().half()
        xf=torch.randn(shape,device="cuda",dtype=torch.float16)
        xb=torch.randn(shape,device="cuda",dtype=torch.float16)
        fs,bs=torch.cuda.Stream(),torch.cuda.Stream()
        with torch.cuda.stream(bs):
            loss=b(xb).float().square().mean()
        torch.cuda.synchronize()
        for _ in range(10):
            one_measure(f,xf,loss,fs,bs,"concurrent")
        gf,gb=torch.cuda.CUDAGraph(),torch.cuda.CUDAGraph()
        with torch.cuda.graph(gf,stream=fs):
            with torch.no_grad():
                static_forward=f(xf)
        with torch.cuda.graph(gb,stream=bs):
            loss.backward(retain_graph=True)
        torch.cuda.synchronize()
        eager=[];graphed=[];reverse=[]
        for i in range(args.repeats):
            modes=("eager","graph","reverse") if i%2==0 else ("reverse","graph","eager")
            for mode in modes:
                if args.profile: torch.cuda.nvtx.range_push(f"{size} {mode} repeat {i+1}")
                (eager if mode=="eager" else graphed if mode=="graph" else reverse).append(
                    one_measure(f,xf,loss,fs,bs,"concurrent") if mode=="eager" else graph_measure(gf,gb,fs,bs,mode=="reverse"))
                if args.profile: torch.cuda.nvtx.range_pop()
        print(size)
        for name,rows in (("eager",eager),("graph",graphed),("graph_backward_first",reverse)):
            print(name,"median_pair_ms",round(statistics.median(x["pair_ms"] for x in rows),3),
                  "median_forward_ms",round(statistics.median(x["forward_ms"] for x in rows),3) if name!="eager" else "-",
                  "median_backward_start_minus_forward_end_ms",round(statistics.median(x["backward_start_minus_forward_end_ms"] for x in rows),3) if name!="eager" else "-",
                  "median_window_overlap_ms",round(statistics.median(x["window_overlap_ms"] for x in rows),3),
                  "positive_window_repeats",sum(x["window_overlap_ms"]>0 for x in rows),f"/{args.repeats}")
        del static_forward


if __name__=="__main__":
    main()
