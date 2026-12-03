"""Benchmark base / sync / async activation checkpointing on a GPU (or the CPU stream model).

    # laptop smoke test (CPU threads play the streams; checks correctness + the whole pipeline)
    uv run python experiments/nirajan_experiments/07_checkpoint_bench/bench.py --preset smoke

    # one GPU config
    uv run python experiments/nirajan_experiments/07_checkpoint_bench/bench.py --layers 24 --width 1024 --tokens 8192

    # a sweep: every comma-separated value is crossed with the others
    uv run python experiments/nirajan_experiments/07_checkpoint_bench/bench.py --layers 12,24 --width 768,1600 --tokens 4096,16384

Modes (same schedule code as experiments/nirajan_experiments/04_cpu_reference/runner.py):
    base   keep all activations, no recompute         fastest, most memory
    sync   recompute each checkpointed block right before its backward, same stream
    async  recompute on a second stream, `--slots` blocks ahead, overlapping backward

Every run writes a directory  <out>/<timestamp>_<job>_<tag>/  containing
    bench.log       everything printed, with timestamps (also streamed to stderr = the SLURM .out file)
    env.json        host, GPU, driver, torch/CUDA versions, git commit, SLURM variables, arguments
    samples.jsonl   one line per timed step: config, mode, round, wall/forward/backward ms
    summary.json    per-config statistics (also printed as a markdown table, summary.md)
Exit code: 0 ok, 1 a config failed (wrong gradients, OOM, crash), 2 bad arguments.
"""
from __future__ import annotations

import argparse
import faulthandler
import itertools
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
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE.parent / "04_cpu_reference"))
import streams as cpu_streams  # noqa: E402
from model import autograd_reference, init_params  # noqa: E402
from runner import MODES, Runner  # noqa: E402

log = logging.getLogger("bench")

PRESETS = {
    # name: (layers, width, tokens, warmup, rounds)
    "smoke": ("4", "64", "64", 1, 3),         # seconds on a laptop CPU
    "small": ("12", "768", "4096", 3, 20),     # GPT-2 small width, 4 x 1024 tokens
    "medium": ("24", "1024", "8192", 3, 20),
    # GPT-2 XL width and depth. All three modes' buffers live at once (modes interleave every round):
    # base 10 GB + sync 5 GB + async 5.5 GB of activations in bf16. T=16384 would need ~42 GB.
    "large": ("48", "1600", "8192", 3, 20),
}
DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}
# Gradient check tolerance (relative L2 error of EACH tensor vs base mode, never pooled).
TOLERANCE = {torch.float32: 1e-5, torch.bfloat16: 2e-2, torch.float16: 1e-2}


@dataclass(frozen=True)
class Config:
    layers: int
    width: int
    tokens: int

    @property
    def name(self) -> str:
        return f"L{self.layers}_C{self.width}_T{self.tokens}"


class ConfigFailed(RuntimeError):
    pass


# ----------------------------------------------------------------------------------------------
# Setup: arguments, logging, environment capture
# ----------------------------------------------------------------------------------------------
def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preset", choices=PRESETS, help="sets --layers/--width/--tokens/--warmup/--rounds (flags given explicitly win)")
    p.add_argument("--modes", default="base,sync,async", help="comma list from: base,sync,async")
    p.add_argument("--layers", help="comma list, e.g. 12,24")
    p.add_argument("--width", help="channels C, comma list")
    p.add_argument("--tokens", help="tokens per step T = batch x sequence length, comma list")
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--dtype", default="auto", choices=["auto", *DTYPES], help="auto: bf16 on cuda, fp32 on cpu")
    p.add_argument("--checkpoint", default="even", help="'even' (blocks 0,2,4,... like exp01), 'all', or a comma list of block ids")
    p.add_argument("--slots", type=int, default=2, help="async recovery buffers = how far recompute may run ahead")
    p.add_argument("--priority", default="equal", choices=["equal", "recovery-high", "compute-high"],
                   help="CUDA stream priorities for the two streams (async only)")
    p.add_argument("--warmup", type=int, help="untimed steps per mode (default 3)")
    p.add_argument("--rounds", type=int, help="timed steps per mode (default 20); modes interleave each round")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tf32", action="store_true", help="allow TF32 matmuls for fp32 on Ampere+")
    p.add_argument("--threads", type=int, default=0, help="CPU only: torch threads (0 = all cores)")
    p.add_argument("--nvtx", action="store_true", help="emit NVTX ranges for Nsight Systems")
    p.add_argument("--no-check", action="store_true", help="skip the gradient correctness gate (not recommended)")
    p.add_argument("--out", type=Path, default=HERE / "runs", help="parent directory for the run directory")
    p.add_argument("--tag", default="", help="free text added to the run directory name")
    p.add_argument("--watchdog-min", type=float, default=30,
                   help="per config: dump all thread stacks and exit if one config takes longer (catches deadlocks); 0 = off")
    p.add_argument("-v", "--verbose", action="store_true", help="log every timed step, not just summaries")
    args = p.parse_args(argv)

    preset = PRESETS.get(args.preset, ("12", "768", "4096", 3, 20))
    for i, key in enumerate(("layers", "width", "tokens", "warmup", "rounds")):
        if getattr(args, key) is None:
            setattr(args, key, preset[i])
    args.modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    if not args.modes or any(m not in MODES for m in args.modes):
        p.error(f"--modes must be a comma list from {MODES}")
    try:
        lists = [[int(v) for v in str(getattr(args, k)).split(",")] for k in ("layers", "width", "tokens")]
    except ValueError:
        p.error("--layers/--width/--tokens must be integers or comma lists of integers")
    args.configs = [Config(*c) for c in itertools.product(*lists)]
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.device == "cuda" and not torch.cuda.is_available():
        p.error("--device cuda but torch.cuda.is_available() is False (CPU-only torch build or no GPU visible)")
    if args.dtype == "auto":
        args.dtype = "bf16" if args.device == "cuda" else "fp32"
    if args.slots < 1 or args.rounds < 1 or args.warmup < 0:
        p.error("--slots and --rounds must be >= 1, --warmup >= 0")
    return args


def make_run_dir(args) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    job = os.environ.get("SLURM_JOB_ID", "local")
    name = "_".join(x for x in (stamp, job, args.tag) if x)
    run_dir = args.out / name
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def setup_logging(run_dir: Path, verbose: bool) -> None:
    host = socket.gethostname().split(".")[0]
    fmt = logging.Formatter(f"%(asctime)s.%(msecs)03d %(levelname)-5s [{host}] %(message)s", "%Y-%m-%d %H:%M:%S")
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(logging.DEBUG)
    file_handler = logging.FileHandler(run_dir / "bench.log")
    file_handler.setLevel(logging.DEBUG)  # the file always has everything
    console = logging.StreamHandler(sys.stderr)
    console.setLevel(logging.DEBUG if verbose else logging.INFO)
    for h in (file_handler, console):
        h.setFormatter(fmt)
        root.addHandler(h)


def install_crash_handlers() -> None:
    """Make hangs and kills debuggable from the log alone.

    * faulthandler prints every Python thread's stack on a segfault / abort.
    * `scancel --signal=USR1 <job>` (or `kill -USR1 <pid>`) prints the stacks without stopping the run.
    * SLURM sends SIGTERM shortly before a time-limit kill; we print the stacks then too.
    * A per-config watchdog (arm_watchdog) prints the stacks and exits if one config exceeds
      --watchdog-min, which is what an event deadlock looks like: the GPU idles and the host waits forever.
    Stacks go to the process's real stderr, which under SLURM is the job's .out file.
    Signals are POSIX-only; on Windows only the crash handler is installed.
    """
    err = sys.__stderr__  # the real file descriptor, even if something (e.g. pytest) replaced sys.stderr
    faulthandler.enable(file=err, all_threads=True)
    if hasattr(signal, "SIGUSR1"):
        faulthandler.register(signal.SIGUSR1, file=err, all_threads=True)
        faulthandler.register(signal.SIGTERM, file=err, all_threads=True, chain=True)


def arm_watchdog(minutes: float) -> None:
    faulthandler.cancel_dump_traceback_later()
    if minutes > 0:
        faulthandler.dump_traceback_later(minutes * 60, exit=True, file=sys.__stderr__)


def _run(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=20, cwd=REPO).stdout.strip()
    except Exception as error:  # noqa: BLE001 - environment capture must never crash the run
        return f"<unavailable: {error}>"


def capture_env(args) -> dict:
    env = {
        "argv": sys.argv,
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items() if k != "configs"},
        "configs": [asdict(c) for c in args.configs],
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cpu_count": os.cpu_count(),
        "git_commit": _run(["git", "rev-parse", "HEAD"]),
        "git_branch": _run(["git", "rev-parse", "--abbrev-ref", "HEAD"]),
        "git_dirty": bool(_run(["git", "status", "--porcelain", "--untracked-files=no"])),
        "slurm": {k: v for k, v in os.environ.items() if k.startswith("SLURM_")},
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    if args.device == "cuda":
        prop = torch.cuda.get_device_properties(0)
        env["gpu"] = {
            "name": prop.name,
            "capability": f"{prop.major}.{prop.minor}",
            "sms": prop.multi_processor_count,
            "memory_gib": round(prop.total_memory / 2**30, 1),
            "cudnn": torch.backends.cudnn.version(),
        }
        env["nvidia_smi"] = _run(["nvidia-smi"])
        env["nvidia_smi_clocks"] = _run(["nvidia-smi", "--query-gpu=clocks.sm,clocks.max.sm,clocks.mem,"
                                         "temperature.gpu,power.draw,power.limit", "--format=csv"])
    return env


# ----------------------------------------------------------------------------------------------
# Measurement
# ----------------------------------------------------------------------------------------------
def sync(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()


def build_runner(mode: str, params, cfg: Config, args) -> Runner:
    if args.checkpoint == "even":
        ckpt = "even"
    elif args.checkpoint == "all":
        ckpt = list(range(cfg.layers))
    else:
        ckpt = [int(v) for v in args.checkpoint.split(",")]
        if any(not 0 <= l < cfg.layers for l in ckpt):
            raise ConfigFailed(f"--checkpoint ids must be in [0, {cfg.layers})")
    backend = cuda_backend() if args.device == "cuda" else cpu_streams
    return Runner(mode, params, cfg.tokens, checkpoint=ckpt, slots=args.slots if mode == "async" else None,
                  seed=args.seed, backend=backend)


def cuda_backend():
    import cuda_streams
    return cuda_streams


def rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.double(), b.double()
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


CHECK_TOKENS = 512  # token count of the small copy that is compared with plain autograd
# Block count of that copy (its first CHECK_LAYERS blocks). A math bug shows up in every block, so a few are
# enough; all blocks would need fp32 copies of every weight and gradient (7.8 GB for L48 C1600), which ran out of
# memory next to the full-size runners in Delta jobs 24478096/98/99.
CHECK_LAYERS = 4


def _compare(grads, target, limit):
    errs = [(l, k, rel_err(g, t)) for l, (pair, tpair) in enumerate(zip(grads, target))
            for k, g, t in zip(("dW1", "dW2"), pair, tpair)]
    worst = max(errs, key=lambda e: e[2])
    ok = worst[2] <= limit and all(e[2] == e[2] for e in errs)  # e == e is False for NaN
    return worst, ok


def check_gradients(runners: dict, inp: torch.Tensor, params, dtype, cfg: Config, args) -> dict:
    """Every gradient tensor is compared on its own, so one wrong layer cannot hide in a pooled average.

    1. Full size: sync and async must reproduce base (same dtype, same kernels). This is the check that
       catches stream races, so it runs on the real configuration.
       Without base, sync and async must match each other bitwise instead.
    2. Small copy (first CHECK_LAYERS blocks and CHECK_TOKENS tokens, same weights): every mode against
       plain fp32 torch.autograd. This catches math bugs. It runs small because an fp32 autograd copy of a
       big config needs more memory than the benchmark itself (Delta ran out of memory there twice).
    """
    tol = TOLERANCE[dtype]
    loose = tol if dtype == torch.float32 else 5 * tol  # bf16/fp16 vs fp32 autograd differ by rounding
    results = {m: r.step(inp) for m, r in runners.items()}
    report = {m: dict(loss=res.loss) for m, res in results.items()}
    ref_mode = "base" if "base" in results else ("sync" if {"sync", "async"} <= results.keys() else None)
    if ref_mode:
        ref = results[ref_mode].grads
        for m, res in results.items():
            if m == ref_mode:
                continue
            worst, ok = _compare(res.grads, ref, tol)
            bitwise = all(torch.equal(g, t) for pair, tpair in zip(res.grads, ref) for g, t in zip(pair, tpair))
            report[m].update(reference=ref_mode, vs_base_rel_err=worst[2], vs_base_worst=f"block{worst[0]}.{worst[1]}",
                             vs_base_limit=tol, bitwise_equal=bitwise, ok=ok)
            (log.info if ok else log.error)(
                "  check %-5s vs %-5s    (full size)  worst rel err %.2e at block%d.%s (limit %.0e)%s -> %s",
                m, ref_mode, worst[2], worst[0], worst[1], tol, ", bitwise identical" if bitwise else "", "PASS" if ok else "FAIL")

    del results  # the grads are the runners' own buffers; nothing to free, but keep no extra references

    layers = cfg.layers
    explicit = args.checkpoint not in ("even", "all")
    if not explicit or all(int(v) < CHECK_LAYERS for v in args.checkpoint.split(",")):
        layers = min(cfg.layers, CHECK_LAYERS)
    small = Config(layers, cfg.width, min(cfg.tokens, CHECK_TOKENS))
    small_params = params[:layers]
    x_small = inp[: small.tokens].contiguous()
    auto = autograd_reference([(w1.float(), w2.float()) for w1, w2 in small_params], x_small.float())[1]
    for m in runners:
        sync(args.device)  # belt and braces: nothing queued may still use memory the new runner receives
        r = build_runner(m, small_params, small, args)
        try:
            worst, ok = _compare(r.step(x_small).grads, auto, loose)
        finally:
            r.close()
        report[m].update(vs_autograd_rel_err=worst[2], vs_autograd_worst=f"block{worst[0]}.{worst[1]}",
                         vs_autograd_limit=loose, vs_autograd_tokens=small.tokens, vs_autograd_layers=layers, ok=report[m].get("ok", True) and ok)
        (log.info if ok else log.error)(
            "  check %-5s vs autograd (L=%d T=%-5d) worst rel err %.2e at block%d.%s (limit %.0e) -> %s",
            m, layers, small.tokens, worst[2], worst[0], worst[1], loose, "PASS" if ok else "FAIL")
    del auto
    return report


def time_modes(runners: dict, inp: torch.Tensor, args, cfg: Config, samples_file) -> dict[str, list[dict]]:
    """Interleave modes every round, rotating the order, so clock/thermal drift hits all modes equally."""
    modes = list(runners)
    for _ in range(args.warmup):
        for m in modes:
            runners[m].step(inp)
    log.debug("  warmup done (%d steps per mode)", args.warmup)
    samples: dict[str, list[dict]] = {m: [] for m in modes}
    for r in range(args.rounds):
        order = modes[r % len(modes):] + modes[: r % len(modes)]
        line = []
        for m in order:
            sync(args.device)
            t0 = time.perf_counter()
            res = runners[m].step(inp)  # ends with synchronize, so wall time is complete
            wall = (time.perf_counter() - t0) * 1e3
            fwd, bwd = runners[m].phase_ms()
            s = dict(config=cfg.name, mode=m, round=r, position=order.index(m), wall_ms=wall,
                     gpu_ms=fwd + bwd, forward_ms=fwd, backward_ms=bwd, loss=res.loss)
            samples[m].append(s)
            samples_file.write(json.dumps(s) + "\n")
            line.append(f"{m} {fwd + bwd:8.3f}")
            if not math.isfinite(res.loss):
                raise ConfigFailed(f"loss is {res.loss} in mode {m}, round {r}")
        samples_file.flush()
        log.debug("  round %3d/%d  %s ms", r + 1, args.rounds, "  ".join(line))
    return samples


def quantile(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    i = q * (len(xs) - 1)
    lo = int(i)
    return xs[lo] + (xs[min(lo + 1, len(xs) - 1)] - xs[lo]) * (i - lo)


def bootstrap_ci(xs: list[float], seed: int = 0, n: int = 2000) -> tuple[float, float]:
    """95% bootstrap confidence interval of the median."""
    rng = random.Random(seed)
    meds = sorted(statistics.median(rng.choices(xs, k=len(xs))) for _ in range(n))
    return meds[int(0.025 * n)], meds[int(0.975 * n) - 1]


def summarize(cfg: Config, samples: dict, memory: dict, check: dict, args) -> dict:
    out = dict(config=cfg.name, **asdict(cfg), dtype=args.dtype, device=args.device, slots=args.slots,
               checkpoint=args.checkpoint, priority=args.priority, status="ok", check=check, modes={})
    for m, ss in samples.items():
        gpu = [s["gpu_ms"] for s in ss]
        out["modes"][m] = dict(
            median_ms=statistics.median(gpu), p10_ms=quantile(gpu, 0.1), p90_ms=quantile(gpu, 0.9),
            forward_ms=statistics.median(s["forward_ms"] for s in ss),
            backward_ms=statistics.median(s["backward_ms"] for s in ss),
            wall_ms=statistics.median(s["wall_ms"] for s in ss), **memory.get(m, {}))
    # Paired comparisons: sample i of each mode comes from the same round, so pair them.
    def paired(a, b):
        return [(x["gpu_ms"] - y["gpu_ms"]) / x["gpu_ms"] for x, y in zip(samples[a], samples[b])]
    if "sync" in samples and "async" in samples:
        rel = paired("sync", "async")
        lo, hi = bootstrap_ci(rel, args.seed)
        out["async_saving_vs_sync"] = dict(median=statistics.median(rel), ci95=[lo, hi])
    if "base" in samples and "sync" in samples:
        rel = [-r for r in paired("base", "sync")]  # (sync - base) / base
        out["sync_overhead_vs_base"] = dict(median=statistics.median(rel), ci95=list(bootstrap_ci(rel, args.seed)))
    if {"base", "sync", "async"} <= samples.keys():
        md = {m: out["modes"][m]["median_ms"] for m in ("base", "sync", "async")}
        cost = md["sync"] - md["base"]
        # Fraction of the recompute cost that async hides: 1 = free recompute, 0 = no better than sync.
        out["hidden_fraction"] = (md["sync"] - md["async"]) / cost if cost > 0 else None
    return out


def measure_memory(runners: dict, inp: torch.Tensor, device: str) -> dict:
    """Activation buffers (exact, from the Runner) and, on CUDA, the extra peak during one step."""
    mem = {}
    for m, r in runners.items():
        entry = {"activation_mib": r.activation_bytes() / 2**20}
        if device == "cuda":
            sync(device)
            before = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            r.step(inp)
            entry["step_transient_peak_mib"] = (torch.cuda.max_memory_allocated() - before) / 2**20
        mem[m] = entry
    return mem


def run_config(cfg: Config, args, samples_file) -> dict:
    dtype, device = DTYPES[args.dtype], args.device
    log.info("=== config %s  (dtype %s, device %s, modes %s)", cfg.name, args.dtype, device, ",".join(args.modes))
    params = [(w1.to(device), w2.to(device)) for w1, w2 in init_params(cfg.layers, cfg.width, args.seed, dtype)]
    g = torch.Generator().manual_seed(args.seed + 1)
    inp = torch.randn(cfg.tokens, cfg.width, generator=g, dtype=torch.float64).to(dtype).to(device)
    n_params = cfg.layers * 8 * cfg.width ** 2
    log.info("  %s parameters, base activations %.1f MiB", f"{n_params:,}",
             cfg.layers * 2 * cfg.tokens * 4 * cfg.width * inp.element_size() / 2**20)
    runners = {m: build_runner(m, params, cfg, args) for m in args.modes}
    try:
        check = {} if args.no_check else check_gradients(runners, inp, params, dtype, cfg, args)
        if any(not c["ok"] for c in check.values()):
            raise ConfigFailed("gradient check failed: " + ", ".join(m for m, c in check.items() if not c["ok"]))
        memory = measure_memory(runners, inp, device)
        for m, e in memory.items():
            log.info("  memory %-5s activations %9.1f MiB%s", m, e["activation_mib"],
                     f", step transient peak {e['step_transient_peak_mib']:.1f} MiB" if "step_transient_peak_mib" in e else "")
        t0 = time.perf_counter()
        samples = time_modes(runners, inp, args, cfg, samples_file)
        log.info("  timed %d rounds x %d modes in %.1f s", args.rounds, len(runners), time.perf_counter() - t0)
        summary = summarize(cfg, samples, memory, check, args)
        for m, s in summary["modes"].items():
            log.info("  %-5s median %8.3f ms (p10 %8.3f, p90 %8.3f) = forward %8.3f + backward %8.3f",
                     m, s["median_ms"], s["p10_ms"], s["p90_ms"], s["forward_ms"], s["backward_ms"])
        if "async_saving_vs_sync" in summary:
            a = summary["async_saving_vs_sync"]
            log.info("  async vs sync: %+.2f%% time saved (95%% CI %+.2f%% .. %+.2f%%)",
                     100 * a["median"], 100 * a["ci95"][0], 100 * a["ci95"][1])
        if summary.get("hidden_fraction") is not None:
            log.info("  recompute hidden by async: %.0f%% of the sync-over-base cost", 100 * summary["hidden_fraction"])
        return summary
    finally:
        for r in runners.values():
            r.close()


def markdown_table(summaries: list[dict]) -> str:
    rows = ["| config | dtype | base ms | sync ms | async ms | async saves vs sync (95% CI) | recompute hidden | "
            "act MiB base / sync / async | status |",
            "|---|---|---:|---:|---:|---|---:|---|---|"]
    fmt = lambda s, m, k: f"{s['modes'][m][k]:.2f}" if m in s.get("modes", {}) else "-"
    for s in summaries:
        save = s.get("async_saving_vs_sync")
        save_txt = f"{100 * save['median']:+.2f}% ({100 * save['ci95'][0]:+.2f} .. {100 * save['ci95'][1]:+.2f})" if save else "-"
        hidden = s.get("hidden_fraction")
        mem = " / ".join(fmt(s, m, "activation_mib") for m in ("base", "sync", "async"))
        rows.append(f"| {s['config']} | {s.get('dtype', '-')} | {fmt(s, 'base', 'median_ms')} | {fmt(s, 'sync', 'median_ms')} | "
                    f"{fmt(s, 'async', 'median_ms')} | {save_txt} | {'-' if hidden is None else f'{100 * hidden:.0f}%'} | "
                    f"{mem} | {s['status']} |")
    return "\n".join(rows)


# ----------------------------------------------------------------------------------------------
def main(argv=None) -> int:
    args = parse_args(argv)
    run_dir = make_run_dir(args)
    setup_logging(run_dir, args.verbose)
    install_crash_handlers()
    log.info("run directory %s", run_dir)

    if args.device == "cpu" and args.threads:
        torch.set_num_threads(args.threads)
    if args.device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = args.tf32
        import cuda_streams
        cuda_streams.NVTX = args.nvtx
        cuda_streams.PRIORITY = {"equal": {}, "recovery-high": {"recovery": -1},
                                 "compute-high": {"compute": -1}}[args.priority]

    env = capture_env(args)
    (run_dir / "env.json").write_text(json.dumps(env, indent=2))
    gpu = env.get("gpu")
    log.info("host %s | torch %s (CUDA %s) | git %s%s on %s | SLURM job %s",
             env["host"], env["torch"], env["torch_cuda"], env["git_commit"][:10], " (dirty)" if env["git_dirty"] else "",
             env["git_branch"], env["slurm"].get("SLURM_JOB_ID", "-"))
    log.info("device %s", f"{gpu['name']} (sm_{gpu['capability'].replace('.', '')}, {gpu['sms']} SMs, "
                          f"{gpu['memory_gib']} GiB)" if gpu else f"cpu, {torch.get_num_threads()} threads")
    log.info("%d config(s); modes %s; checkpoint %s; slots %d; priority %s; warmup %d; rounds %d",
             len(args.configs), ",".join(args.modes), args.checkpoint, args.slots, args.priority, args.warmup, args.rounds)
    if "nvidia_smi" in env:
        log.debug("nvidia-smi at start:\n%s", env["nvidia_smi"])

    summaries, failed = [], 0
    with open(run_dir / "samples.jsonl", "w") as samples_file:
        for i, cfg in enumerate(args.configs, 1):
            log.info("[%d/%d]", i, len(args.configs))
            arm_watchdog(args.watchdog_min)
            try:
                summaries.append(run_config(cfg, args, samples_file))
            except (ConfigFailed, torch.cuda.OutOfMemoryError, RuntimeError) as error:
                failed += 1
                oom = isinstance(error, torch.cuda.OutOfMemoryError) or "out of memory" in str(error)
                log.exception("config %s FAILED (%s)", cfg.name, "out of memory" if oom else type(error).__name__)
                if oom and args.device == "cuda":
                    log.error("memory summary:\n%s", torch.cuda.memory_summary(abbreviated=True))
                summaries.append(dict(config=cfg.name, **asdict(cfg), dtype=args.dtype,
                                      status="oom" if oom else "failed", error=str(error)[:500]))
            finally:
                if args.device == "cuda":
                    torch.cuda.empty_cache()
            (run_dir / "summary.json").write_text(json.dumps(summaries, indent=2))  # partial results survive a kill

    table = markdown_table(summaries)
    (run_dir / "summary.md").write_text(table + "\n")
    log.info("summary (%d ok, %d failed):\n%s", len(summaries) - failed, failed, table)
    log.info("results in %s", run_dir)
    faulthandler.cancel_dump_traceback_later()
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
