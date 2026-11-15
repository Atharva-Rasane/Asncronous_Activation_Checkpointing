"""Check whether Python submission order explains short-workload nonoverlap."""
import statistics

import torch

from run import BUILDERS, CASES, one_measure


def main():
    torch.manual_seed(3)
    torch.backends.cudnn.benchmark = True
    for size_index, size in enumerate(("Small", "Medium", "Large")):
        width, shape = CASES["MLP"][size_index]
        f = BUILDERS["MLP"](width).cuda().half()
        b = BUILDERS["MLP"](width).cuda().half()
        xf = torch.randn(shape, device="cuda", dtype=torch.float16)
        xb = torch.randn(shape, device="cuda", dtype=torch.float16)
        sf,sb = torch.cuda.Stream(),torch.cuda.Stream()
        with torch.cuda.stream(sb):
            loss = b(xb).float().square().mean()
        torch.cuda.synchronize()
        modes=("concurrent","concurrent_backward_first")
        for _ in range(10):
            for mode in modes:
                one_measure(f,xf,loss,sf,sb,mode)
        results={mode:[] for mode in modes}
        for i in range(51):
            for mode in (modes if i%2==0 else modes[::-1]):
                results[mode].append(one_measure(f,xf,loss,sf,sb,mode))
        print(size)
        for mode in modes:
            rows=results[mode]
            print(mode,"median_pair_ms",round(statistics.median(x["pair_ms"] for x in rows),3),
                  "median_window_overlap_ms",round(statistics.median(x["window_overlap_ms"] for x in rows),3),
                  "positive_window_repeats",sum(x["window_overlap_ms"]>0 for x in rows),"/51")


if __name__ == "__main__":
    main()
