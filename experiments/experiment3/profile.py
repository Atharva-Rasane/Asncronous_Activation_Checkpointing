"""Generate an NVTX-labeled Nsight Systems capture for all experiment 3 pairs."""
import argparse

import torch

from run import BUILDERS, CASES, one_measure


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--size", choices=("Small", "Medium", "Large"))
    parser.add_argument("--forward", choices=tuple(CASES))
    parser.add_argument("--backward", help="Comma-separated backward model names")
    args = parser.parse_args()
    torch.manual_seed(3)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    for size_index, size in enumerate(("Small", "Medium", "Large")):
        if args.size and size != args.size:
            continue
        for forward_kind in CASES:
            if args.forward and forward_kind != args.forward:
                continue
            for backward_kind in CASES:
                if args.backward and backward_kind not in args.backward.split(","):
                    continue
                f_width, f_shape = CASES[forward_kind][size_index]
                b_width, b_shape = CASES[backward_kind][size_index]
                forward_model = BUILDERS[forward_kind](f_width).cuda().half()
                backward_model = BUILDERS[backward_kind](b_width).cuda().half()
                x_f = torch.randn(f_shape, device="cuda", dtype=torch.float16)
                x_b = torch.randn(b_shape, device="cuda", dtype=torch.float16)
                forward_stream, backward_stream = torch.cuda.Stream(), torch.cuda.Stream()
                with torch.cuda.stream(backward_stream):
                    loss = backward_model(x_b).float().square().mean()
                torch.cuda.synchronize()
                one_measure(forward_model, x_f, loss, forward_stream, backward_stream, "serial")
                one_measure(forward_model, x_f, loss, forward_stream, backward_stream, "concurrent")
                for repeat in range(args.repeats):
                    for mode in (("serial", "concurrent") if repeat % 2 == 0 else ("concurrent", "serial")):
                        label = f"{size} | FORWARD {forward_kind} + BACKWARD {backward_kind} | {mode.upper()} | repeat {repeat + 1}"
                        one_measure(forward_model, x_f, loss, forward_stream, backward_stream, mode, label)
                torch.cuda.synchronize()
                del forward_model, backward_model, x_f, x_b, loss
                torch.cuda.empty_cache()
                print(f"Profiled {size}: {forward_kind} + {backward_kind}", flush=True)


if __name__ == "__main__":
    main()
