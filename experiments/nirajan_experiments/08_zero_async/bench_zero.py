"""Benchmark ZeRO stages 0-3 on N processes: GPUs (NCCL) on a cluster, CPU processes (gloo) on a laptop.

    # laptop: 4 CPU processes, tiny model (~5 s)
    uv run python experiments/nirajan_experiments/08_zero_async/bench_zero.py --nproc 4 --preset smoke

    # one node with 4 GPUs (what slurm/delta_zero.sbatch runs)
    uv run torchrun --standalone --nproc-per-node 4 experiments/nirajan_experiments/08_zero_async/bench_zero.py --preset medium

    # stage 3 with and without weight prefetch (1 and 2 blocks ahead)
    uv run python experiments/nirajan_experiments/08_zero_async/bench_zero.py --nproc 4 --stages 3 --prefetch 0,1,2

For each variant (a stage, plus a prefetch depth for stage 3) it:
  1. checks correctness on a small copy of the model: after 2 Adam steps, every rank's weights must
     equal single-process training on the whole global batch (fp32, per-tensor comparison);
  2. builds the real-size model, measures memory, runs --warmup + --rounds timed steps;
  3. reports per-step time split into forward / backward / optimizer, exposed communication time,
     peak memory per GPU, and bytes communicated.

Output directory (same scheme as experiment 07):
  runs/<time>_<job>_<tag>/  bench.log (rank 0) + rank<r>.log, env.json, samples.jsonl, summary.json/.md
Exit code: 0 ok, 1 a stage failed, 2 bad arguments.
"""
from __future__ import annotations

import argparse
import faulthandler
import json
import logging
import math
import os
import platform
import random
import signal
import socket
import statistics
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import torch
import torch.distributed as dist

import zero_gpu
from zero_gpu import ZeroTrainer

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
log = logging.getLogger("zero")

PRESETS = {  # layers, width, tokens per rank, warmup, rounds
    "smoke": (4, 64, 32, 1, 3),
    "small": (12, 1024, 4096, 3, 20),
    "medium": (24, 2048, 8192, 3, 20),
    # 2.4B parameters. bf16 W + G (4 B) and fp32 Adam m, v + master (12 B) = 16 B/param = 39 GB per GPU
    # in stage 0, plus 7 GB of activations: out of memory on a 40 GB A100. Stage 3 needs 4 B/param
    # (10 GB) with 4 GPUs and fits. Seeing that OOM go away is the point of ZeRO.
    "large": (32, 3072, 4096, 2, 10),
}
DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}
CHECK_TOL = 1e-5  # relative L2 error per weight tensor, fp32, after 2 steps


# ----------------------------------------------------------------------------------------------
def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preset", choices=PRESETS, default="smoke")
    p.add_argument("--stages", default="0,1,2,3", help="comma list of ZeRO stages")
    p.add_argument("--prefetch", default="0", help="stage 3: comma list of prefetch depths (0 = gather on demand)")
    p.add_argument("--recompute", default="base", help="comma list from base,sync,async (activation checkpointing)")
    p.add_argument("--checkpoint", default="even", choices=["even", "all"], help="which blocks drop activations")
    p.add_argument("--slots", type=int, default=2, help="async recompute buffers (sync always uses 1)")
    p.add_argument("--recovery-priority", default="equal", choices=["equal", "high"],
                   help="CUDA priority of the recompute stream relative to compute")
    p.add_argument("--layers", type=int)
    p.add_argument("--width", type=int)
    p.add_argument("--tokens", type=int, help="tokens per rank per step")
    p.add_argument("--warmup", type=int)
    p.add_argument("--rounds", type=int, help="timed steps per stage")
    p.add_argument("--dtype", default="auto", choices=["auto", *DTYPES], help="auto: bf16 on GPU, fp32 on CPU")
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--tf32", action="store_true", help="allow TF32 matmuls (fp32 runs on Ampere+)")
    p.add_argument("--lr", type=float, default=None,
                   help="Adam learning rate (default: 0.25 / width, e.g. 1.2e-4 at width 2048; see README)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-check", action="store_true", help="skip the correctness check")
    p.add_argument("--nproc", type=int, default=1, help="without torchrun: spawn this many local processes")
    p.add_argument("--out", type=Path, default=HERE / "runs")
    p.add_argument("--tag", default="")
    p.add_argument("--watchdog-min", type=float, default=30, help="per stage; dump stacks and exit if exceeded")
    p.add_argument("--shuffle", type=int, default=None, metavar="SEED",
                   help="run the variants in a random order (same on every rank); use a different SEED per repeat "
                        "job so that order and drift effects average out across repeats")
    p.add_argument("--nvtx", action="store_true", help="CUDA: NVTX ranges per block/gather/recompute for nsys")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args(argv)
    preset = PRESETS[args.preset]
    for i, key in enumerate(("layers", "width", "tokens", "warmup", "rounds")):
        if getattr(args, key) is None:
            setattr(args, key, preset[i])
    if args.lr is None:
        # Adam moves every weight by ~lr per step, and a layer's output sums `width` inputs, so the same lr
        # shakes wider layers harder. lr=1e-3 made width 2048 diverge to inf in bf16 (first Delta batch);
        # 1/width scaling (as in muP) keeps every preset stable: ~1e-3 at width 256.
        args.lr = 0.25 / args.width
    try:
        args.stages = sorted({int(s) for s in args.stages.split(",")})
    except ValueError:
        p.error("--stages must be a comma list of integers")
    if not args.stages or any(s not in (0, 1, 2, 3) for s in args.stages):
        p.error("--stages must come from 0,1,2,3")
    try:
        args.prefetch = sorted({int(k) for k in args.prefetch.split(",")})
    except ValueError:
        p.error("--prefetch must be a comma list of integers")
    if any(k < 0 for k in args.prefetch):
        p.error("--prefetch depths must be >= 0")
    args.recompute = [m.strip() for m in args.recompute.split(",") if m.strip()]
    if not args.recompute or any(m not in ("base", "sync", "async") for m in args.recompute):
        p.error("--recompute must be a comma list from base,sync,async")
    if args.slots < 1:
        p.error("--slots must be >= 1")
    # Prefetch only exists in stage 3; other stages run once per recompute mode.
    args.variants = [(s, k, m) for s in args.stages for k in (args.prefetch if s == 3 else [0])
                     for m in args.recompute]
    if args.shuffle is not None:
        random.Random(args.shuffle).shuffle(args.variants)
    if args.rounds < 1 or args.warmup < 0 or args.nproc < 1:
        p.error("--rounds and --nproc must be >= 1, --warmup >= 0")
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.dtype == "auto":
        args.dtype = "bf16" if args.device == "cuda" else "fp32"
    return args


# ----------------------------------------------------------------------------------------------
# Process group, logging, environment
# ----------------------------------------------------------------------------------------------
def init_distributed(args) -> tuple[int, int, torch.device]:
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    local = int(os.environ.get("LOCAL_RANK", 0))
    if args.device == "cuda":
        if local >= torch.cuda.device_count():
            raise RuntimeError(f"local rank {local} but only {torch.cuda.device_count()} GPU(s) visible")
        torch.cuda.set_device(local)
        device = torch.device("cuda", local)
    else:
        device = torch.device("cpu")
    if world > 1:
        # A rank that dies leaves the others waiting inside a collective; the timeout turns that hang
        # into an error with a message instead of a job that sits idle until its time limit.
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo", rank=rank, world_size=world,
                                timeout=timedelta(minutes=10), device_id=device if device.type == "cuda" else None)
    return rank, world, device


def shared_run_dir(args, rank: int, world: int) -> Path:
    """Rank 0 picks the directory name and tells everyone else."""
    name: list[str | None] = [None]
    if rank == 0:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        job = os.environ.get("SLURM_JOB_ID", "local")
        name[0] = "_".join(x for x in (stamp, job, f"zero{world}", args.tag) if x)
        (args.out / name[0]).mkdir(parents=True, exist_ok=False)
    if world > 1:
        dist.broadcast_object_list(name, src=0)
    assert name[0] is not None
    return args.out / name[0]


def setup_logging(run_dir: Path, rank: int, verbose: bool) -> None:
    host = socket.gethostname().split(".")[0]
    fmt = logging.Formatter(f"%(asctime)s.%(msecs)03d %(levelname)-5s [{host} r{rank}] %(message)s",
                            "%Y-%m-%d %H:%M:%S")
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(logging.DEBUG)
    handlers: list[logging.Handler] = [logging.FileHandler(run_dir / ("bench.log" if rank == 0 else f"rank{rank}.log"))]
    handlers[0].setLevel(logging.DEBUG)
    console = logging.StreamHandler(sys.stderr)
    # Rank 0 narrates; other ranks only speak up on problems, so the SLURM .out stays readable.
    console.setLevel((logging.DEBUG if verbose else logging.INFO) if rank == 0 else logging.WARNING)
    handlers.append(console)
    for h in handlers:
        h.setFormatter(fmt)
        root.addHandler(h)


def install_crash_handlers() -> None:
    """Thread stacks on crash, on `scancel --signal=USR1`, and on SLURM's SIGTERM (see experiment 07)."""
    err = sys.__stderr__
    assert err is not None
    faulthandler.enable(file=err, all_threads=True)
    if hasattr(signal, "SIGUSR1"):
        faulthandler.register(signal.SIGUSR1, file=err, all_threads=True)
        faulthandler.register(signal.SIGTERM, file=err, all_threads=True, chain=True)


def arm_watchdog(minutes: float) -> None:
    faulthandler.cancel_dump_traceback_later()
    if minutes > 0:
        assert sys.__stderr__ is not None
        faulthandler.dump_traceback_later(minutes * 60, exit=True, file=sys.__stderr__)


def _run(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=20, cwd=REPO).stdout.strip()
    except Exception as error:  # noqa: BLE001
        return f"<unavailable: {error}>"


def gather_objects(obj, world: int) -> list:
    if world == 1:
        return [obj]
    out = [None] * world
    dist.all_gather_object(out, obj)
    return out


def capture_env(args, rank, world, device) -> dict:
    me = {"rank": rank, "host": socket.gethostname(), "pid": os.getpid(), "device": str(device)}
    if device.type == "cuda":
        prop = torch.cuda.get_device_properties(device)
        me.update(gpu=prop.name, sms=prop.multi_processor_count, memory_gib=round(prop.total_memory / 2**30, 1))
    ranks = gather_objects(me, world)
    if rank != 0:
        return {}
    env = {
        "argv": sys.argv, "world_size": world, "ranks": ranks,
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "platform": platform.platform(), "python": sys.version.split()[0],
        "torch": torch.__version__, "torch_cuda": torch.version.cuda,
        "nccl": ".".join(map(str, torch.cuda.nccl.version())) if device.type == "cuda" else None,
        "git_commit": _run(["git", "rev-parse", "HEAD"]),
        "git_branch": _run(["git", "rev-parse", "--abbrev-ref", "HEAD"]),
        "git_dirty": bool(_run(["git", "status", "--porcelain", "--untracked-files=no"])),
        "slurm": {k: v for k, v in os.environ.items() if k.startswith("SLURM_")},
    }
    if device.type == "cuda":
        env["nvidia_smi"] = _run(["nvidia-smi"])
        env["gpu_topology"] = _run(["nvidia-smi", "topo", "-m"])  # NVLink vs PCIe between the GPUs
    return env


# ----------------------------------------------------------------------------------------------
# Correctness and timing
# ----------------------------------------------------------------------------------------------
def global_batch(steps: int, world: int, tokens: int, width: int, seed: int) -> list[torch.Tensor]:
    g = torch.Generator().manual_seed(seed + 1)
    return [torch.randn(world * tokens, width, generator=g) for _ in range(steps)]


def trainer_kwargs(recompute: str, args) -> dict:
    return dict(recompute=recompute, checkpoint=args.checkpoint, slots=args.slots if recompute == "async" else None,
                recovery_priority=-1 if args.recovery_priority == "high" else 0)


def check_stage(stage: int, prefetch: int, recompute: str, args, rank: int, world: int, device) -> dict:
    """Small fp32 copy of the model: 2 steps on N ranks vs 1 process on the whole batch.

    Up to 6 layers, so that with the default even checkpoints (0, 2, 4) and 2 async slots, a slot is
    reused: that exercises the consumed -> recover path, not only the first two recomputes."""
    L, C, T = min(args.layers, 6), min(args.width, 128), min(args.tokens, 64)
    tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False  # TF32 rounding would differ between batch splits
    try:
        data = global_batch(2, world, T, C, args.seed)
        # Fixed lr=1e-3 (stable at width <= 128): a larger update makes a wrong update easier to detect.
        kw = dict(device=device, dtype=torch.float32, seed=args.seed, lr=1e-3)
        trainer = ZeroTrainer(stage, L, C, T, prefetch=prefetch, **trainer_kwargs(recompute, args), **kw)
        reference = ZeroTrainer(0, L, C, world * T, distributed=False, **kw)  # every rank computes it locally
        losses, ref_losses = [], []
        for x in data:
            losses.append(trainer.step(x[rank * T:(rank + 1) * T].to(device), world * T).loss)
            ref_losses.append(reference.step(x.to(device), world * T).loss)
        ours, ref = trainer.full_weights(), reference.full_weights()
        errs = [float((a - b).norm() / b.norm()) for a, b in zip(ours, ref)]
        worst = max(range(L), key=lambda i: errs[i])
        loss_err = max(abs(a - b) / abs(b) for a, b in zip(losses, ref_losses))
        ok = errs[worst] <= CHECK_TOL and loss_err <= CHECK_TOL
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32
    # Every rank must pass; collect the worst result.
    results = gather_objects(dict(rank=rank, ok=ok, err=errs[worst], block=worst, loss_err=loss_err), world)
    worst_rank = max(results, key=lambda r: r["err"])
    all_ok = all(r["ok"] for r in results)
    (log.info if all_ok else log.error)(
        "  check %s (L%d C%d T%d x %d ranks, fp32, 2 steps): worst weight rel err %.1e (rank %d block %d), "
        "loss rel err %.1e, limit %.0e -> %s", variant_name(stage, prefetch, recompute), L, C, T, world, worst_rank["err"], worst_rank["rank"],
        worst_rank["block"], max(r["loss_err"] for r in results), CHECK_TOL, "PASS" if all_ok else "FAIL")
    return dict(ok=all_ok, worst_rel_err=worst_rank["err"], ranks=results)


def time_stage(stage: int, prefetch: int, recompute: str, args, rank: int, world: int, device, samples_file) -> dict:
    dtype = DTYPES[args.dtype]
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    trainer = ZeroTrainer(stage, args.layers, args.width, args.tokens, device=device, dtype=dtype,
                          seed=args.seed, lr=args.lr, prefetch=prefetch, **trainer_kwargs(recompute, args))
    x = global_batch(1, world, args.tokens, args.width, args.seed)[0][rank * args.tokens:(rank + 1) * args.tokens]
    x = x.to(dtype).to(device)
    gt = world * args.tokens
    name = variant_name(stage, prefetch, recompute)
    for w in range(args.warmup):
        with zero_gpu.nvtx(f"warmup {name} {w}"):
            trainer.step(x, gt)
    comm_before = dict(trainer.comm_bytes)
    stats = []
    for r in range(args.rounds):
        with zero_gpu.nvtx(f"step {name} {r}"):  # nsys: one range per timed step, labelled by variant
            s = trainer.step(x, gt)
        stats.append(s)
        log.debug("  %s step %2d: %.3f ms = fwd %.3f + bwd %.3f + opt %.3f (exposed comm %.3f, recompute %.3f)",
                  variant_name(stage, prefetch, recompute), r, s.step_ms, s.forward_ms, s.backward_ms,
                  s.optimizer_ms, s.comm_ms, s.recompute_ms)
    mine = dict(
        rank=rank, steps=[s.__dict__ | {"step_ms": s.step_ms} for s in stats],
        persistent=trainer.persistent_bytes(),
        peak_mib=torch.cuda.max_memory_allocated(device) / 2**20 if cuda else None,
        comm_per_step={k: (v - comm_before.get(k, 0)) / args.rounds for k, v in trainer.comm_bytes.items()},
        loss=stats[-1].loss, loss_first=stats[0].loss,
        max_inflight=trainer.max_inflight,
    )
    del trainer
    # The loss is all-reduced, so every rank sees the same values and raises together (no hung collective).
    bad = [i for i, s in enumerate(stats) if not math.isfinite(s.loss)]
    if bad:
        raise RuntimeError(f"diverged: loss non-finite from timed step {bad[0]} (first {stats[0].loss:.4g}, "
                           f"last {stats[-1].loss:.4g}); lower --lr (now {args.lr:g})")
    per_rank = gather_objects(mine, world)
    if rank != 0:
        return {}
    for pr in per_rank:
        for i, s in enumerate(pr["steps"]):
            samples_file.write(json.dumps(dict(variant=variant_name(stage, prefetch, recompute), stage=stage,
                                               prefetch=prefetch, recompute=recompute,
                                               rank=pr["rank"], round=i, **s)) + "\n")
    samples_file.flush()
    # A data-parallel step is as slow as its slowest rank: take the max over ranks, per round.
    step = [max(pr["steps"][i]["step_ms"] for pr in per_rank) for i in range(args.rounds)]
    med = lambda key: statistics.median(statistics.median(s[key] for s in pr["steps"]) for pr in per_rank)
    P = args.layers * 8 * args.width ** 2
    pers = per_rank[0]["persistent"]
    return dict(
        variant=variant_name(stage, prefetch, recompute), stage=stage, prefetch=prefetch, recompute=recompute,
        gathered_buffers_max=per_rank[0]["max_inflight"], status="ok",
        step_ms=statistics.median(step), step_p10=min(step), step_p90=max(step),
        forward_ms=med("forward_ms"), backward_ms=med("backward_ms"), optimizer_ms=med("optimizer_ms"),
        comm_ms=med("comm_ms"), recompute_ms=med("recompute_ms"),
        peak_mib=max(pr["peak_mib"] for pr in per_rank) if cuda else None,
        bytes_per_param={k: v / P for k, v in pers.items() if k != "activations"},
        activations_mib=pers["activations"] / 2**20,
        comm_x_model={k: v / (P * torch.empty((), dtype=dtype).element_size())
                      for k, v in per_rank[0]["comm_per_step"].items()},
        loss=per_rank[0]["loss"], loss_first=per_rank[0]["loss_first"], lr=args.lr,
    )


def variant_name(stage: int, prefetch: int, recompute: str = "base") -> str:
    return f"zero{stage}" + (f"+prefetch{prefetch}" if prefetch else "") + ("" if recompute == "base" else f"+{recompute}")


def agree_failed(failed: bool, world: int, device) -> bool:
    """True if ANY rank failed, so that every rank skips the same stage and collectives stay in step."""
    if world == 1:
        return failed
    flag = torch.tensor([1.0 if failed else 0.0], device=device)
    dist.all_reduce(flag, op=dist.ReduceOp.MAX)
    return bool(flag.item())


def markdown(summaries: list[dict], args, world: int) -> str:
    rows = [f"| variant | step ms | fwd | bwd | opt | exposed comm | exposed recompute | activations MiB | "
            f"peak MiB/GPU | state B/param (W+G+Adam) | comm per step (x model) | status |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|"]
    for s in summaries:
        if s["status"] != "ok":
            rows.append(f"| {s['variant']} | - | - | - | - | - | - | - | - | - | - | {s['status']} |")
            continue
        bpp = s["bytes_per_param"]
        state = f"{bpp['params']:.2f} + {bpp['grads']:.2f} + {bpp['optimizer']:.2f} = {sum(bpp.values()):.2f}"
        comm = ", ".join(f"{k} {v:.2f}" for k, v in s["comm_x_model"].items()) or "-"
        peak = "-" if s["peak_mib"] is None else f"{s['peak_mib']:.0f}"
        rows.append(f"| {s['variant']} | {s['step_ms']:.2f} | {s['forward_ms']:.2f} | {s['backward_ms']:.2f} | "
                    f"{s['optimizer_ms']:.2f} | {s['comm_ms']:.2f} | {s['recompute_ms']:.2f} | {s['activations_mib']:.1f} | {peak} | {state} | {comm} | ok |")
    return "\n".join(rows)


# ----------------------------------------------------------------------------------------------
def run(args) -> int:
    rank, world, device = init_distributed(args)
    try:
        run_dir = shared_run_dir(args, rank, world)
        setup_logging(run_dir, rank, args.verbose)
        install_crash_handlers()
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = args.tf32
            zero_gpu.NVTX = args.nvtx
        env = capture_env(args, rank, world, device)
        if rank == 0:
            (run_dir / "env.json").write_text(json.dumps(env, indent=2))
            r0 = env["ranks"][0]
            log.info("run directory %s", run_dir)
            log.info("%d ranks on %s | %s | torch %s (CUDA %s, NCCL %s) | git %s%s on %s | SLURM job %s",
                     world, ", ".join(sorted({r["host"].split(".")[0] for r in env["ranks"]})),
                     r0.get("gpu", "cpu"), env["torch"], env["torch_cuda"], env["nccl"], env["git_commit"][:10],
                     " (dirty)" if env["git_dirty"] else "", env["git_branch"], env["slurm"].get("SLURM_JOB_ID", "-"))
            P = args.layers * 8 * args.width ** 2
            log.info("model L%d C%d: %s parameters; %d tokens per rank (%d global); dtype %s; checkpoint %s; "
                     "slots %d; recovery priority %s; warmup %d, rounds %d", args.layers, args.width, f"{P:,}",
                     args.tokens, world * args.tokens, args.dtype, args.checkpoint, args.slots,
                     args.recovery_priority, args.warmup, args.rounds)
            log.info("%d variants: %s", len(args.variants), ", ".join(variant_name(*v) for v in args.variants))
            if "gpu_topology" in env:
                log.debug("GPU topology:\n%s", env["gpu_topology"])

        summaries, failed_any = [], False
        samples_file = open(run_dir / "samples.jsonl", "w") if rank == 0 else None  # noqa: SIM115
        for stage, prefetch, recompute in args.variants:
            name = variant_name(stage, prefetch, recompute)
            arm_watchdog(args.watchdog_min)
            log.info("=== %s", name)
            status, error = "ok", None
            try:
                check = None if args.no_check else check_stage(stage, prefetch, recompute, args, rank, world, device)
                if check is not None and not check["ok"]:
                    status = "check failed"
            except Exception as e:  # noqa: BLE001 - reported below, after all ranks agree
                status, error = "failed", e
            if agree_failed(status != "ok", world, device):
                status = status if status != "ok" else "failed on another rank"
            summary = None
            if status == "ok":
                try:
                    summary = time_stage(stage, prefetch, recompute, args, rank, world, device, samples_file)
                except Exception as e:  # noqa: BLE001
                    msg = str(e).lower()
                    status = "oom" if "out of memory" in msg else "diverged" if msg.startswith("diverged") else "failed"
                    error = e
                if agree_failed(status != "ok", world, device) and status == "ok":
                    status = "failed on another rank"
            if error is not None:
                log.error("%s %s: %s", name, status, error, exc_info=error)
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            if status != "ok":
                failed_any = True
                summary = dict(variant=name, stage=stage, prefetch=prefetch, recompute=recompute, status=status, error=str(error)[:500] if error else None)
            elif rank == 0:
                summary["check"] = check
                log.info("  step %.2f ms (p10 %.2f, p90 %.2f) = fwd %.2f + bwd %.2f + opt %.2f; "
                         "exposed comm %.2f ms, exposed recompute %.2f ms; loss %.4g -> %.4g",
                         summary["step_ms"], summary["step_p10"], summary["step_p90"], summary["forward_ms"],
                         summary["backward_ms"], summary["optimizer_ms"], summary["comm_ms"], summary["recompute_ms"],
                         summary["loss_first"], summary["loss"])
                peak = f"peak {summary['peak_mib']:.0f} MiB/GPU, " if summary["peak_mib"] is not None else ""
                log.info("  memory: %sstate %.2f B/param, activations %.1f MiB, up to %d gathered block(s) at once",
                         peak, sum(summary["bytes_per_param"].values()), summary["activations_mib"],
                         summary["gathered_buffers_max"])
            if rank == 0:
                summaries.append(summary)
                (run_dir / "summary.json").write_text(json.dumps(summaries, indent=2))
        faulthandler.cancel_dump_traceback_later()
        if rank == 0:
            samples_file.close()
            table = markdown(summaries, args, world)
            (run_dir / "summary.md").write_text(table + "\n")
            log.info("summary (%d ranks, L%d C%d, %d tokens/rank, %s):\n%s", world, args.layers, args.width,
                     args.tokens, args.dtype, table)
            log.info("results in %s", run_dir)
        return 1 if failed_any else 0
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _spawned(local_rank: int, world: int, port: int, argv: list[str]) -> None:
    os.environ.update(RANK=str(local_rank), LOCAL_RANK=str(local_rank), WORLD_SIZE=str(world),
                      MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.set_num_threads(1)  # N processes x 1 thread each: gentle on a laptop
    code = run(parse_args(argv))
    if code:
        sys.exit(code)


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    args = parse_args(argv)
    if args.nproc > 1 and "RANK" not in os.environ:  # no torchrun: launch the processes ourselves
        import torch.multiprocessing as mp
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        try:
            mp.spawn(_spawned, args=(args.nproc, port, argv), nprocs=args.nproc, join=True)
        except mp.ProcessExitedException as e:
            return e.exit_code or 1
        return 0
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
