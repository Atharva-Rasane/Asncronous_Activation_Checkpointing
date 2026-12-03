"""Figures for the project deck (docs/project-deck). All numbers are copied from
experiments/nirajan_experiments/07_checkpoint_bench/results/FINDINGS.md and experiments/nirajan_experiments/08_zero_async/results/ (FINDINGS.md, the
aggregate tables, the per-job summary.md files); the trace figure reads trace_windows.json (extract_trace.py).

    uv run --no-project --with matplotlib --with numpy python make_figures.py

Every figure is drawn at the size it is placed on the slide, so its font sizes are real slide points.
"""
import glob, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "figures")
os.makedirs(OUT, exist_ok=True)
for f in glob.glob(os.path.expanduser("~/Library/Fonts/FiraSans-*.ttf")):
    fm.fontManager.addfont(f)

# One color = one meaning, on every slide.
INK, SUB, MUT, GRID, FAINT = "#16181D", "#555B69", "#8A909C", "#E4E6EB", "#F4F5F8"
SLATE, SLATE_M, SLATE_L, SLATE_XL = "#3F4659", "#7D8597", "#B4BAC6", "#DCDFE5"   # forward / backward / neutral
VIO, VIO_L, VIO_XL = "#6A4CE2", "#B7A8F3", "#ECE8FC"                            # recompute, async
ORG, ORG_L, ORG_XL = "#E8590C", "#F5A66E", "#FDEEE5"                            # NCCL communication
AQUA = "#00A88A"
SYNC = "#A0A6B1"

plt.rcParams.update({
    "font.family": "Fira Sans", "font.size": 13, "text.color": INK,
    "axes.edgecolor": SLATE_L, "axes.labelcolor": SUB, "axes.labelsize": 13, "axes.titlesize": 14,
    "axes.titleweight": 500, "axes.titlecolor": INK, "axes.titlelocation": "left", "axes.titlepad": 12,
    "xtick.color": SUB, "ytick.color": SUB, "xtick.labelsize": 12, "ytick.labelsize": 12,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 1.0,
    "xtick.major.size": 0, "ytick.major.size": 0, "xtick.major.pad": 6, "ytick.major.pad": 6,
    "legend.frameon": False, "legend.fontsize": 12, "savefig.facecolor": "white", "figure.facecolor": "white",
})
DPI = 250


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=DPI)
    plt.close(fig)
    print("wrote", name)


def box(ax, x, y, w, h, fc, ec="none", lw=0, r=0.06, ls="-", z=2, hatch=None, alpha=1):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, ls=ls,
                       zorder=z, hatch=hatch, alpha=alpha, mutation_aspect=1)
    ax.add_patch(p)
    return p


def arrow(ax, x0, y0, x1, y1, color=SUB, lw=1.4, style="-|>", ls="-", ms=12, rad=0.0, z=3):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=ms, color=color, lw=lw,
                                 ls=ls, connectionstyle=f"arc3,rad={rad}", zorder=z, shrinkA=0, shrinkB=0))


def ygrid(ax):
    ax.yaxis.grid(True, color=GRID, lw=1)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------------------------------------------------
# 1. Activation checkpointing: what stays in memory (top) and what it costs in backward (bottom)
def fig_ckpt_concept():
    fig, ax = plt.subplots(figsize=(7.9, 4.75))
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    ax.set_xlim(0, 11.75); ax.set_ylim(0.1, 7.05); ax.axis("off")
    ax.text(0, 6.95, "FORWARD · what each block leaves in memory", fontsize=11, color=SUB, weight=600, va="top")
    bw, gap, x0 = 1.56, 0.44, 0.1
    for i in range(6):
        x = x0 + i * (bw + gap)
        ck = i % 2 == 0
        box(ax, x, 2.95, bw, 0.85, SLATE if not ck else "white", ec=SLATE, lw=1.6, r=0.12)
        ax.text(x + bw / 2, 3.375, f"block {i}", ha="center", va="center", fontsize=12,
                color="white" if not ck else SLATE, weight=500)
        # the block's input x_l is always kept (small chip)
        box(ax, x + 0.08, 4.05, bw - 0.16, 0.42, SLATE_L, r=0.08)
        ax.text(x + bw / 2, 4.26, "input", ha="center", va="center", fontsize=10.5, color=INK)
        # internal activations u = x W1, h = gelu(u): 8x larger than the input (two T x 4C tensors)
        for j, lab in enumerate(["u = x·W₁", "h = gelu(u)"]):
            yy = 4.6 + j * 0.92
            if ck:
                box(ax, x + 0.08, yy, bw - 0.16, 0.8, "white", ec=VIO, lw=1.3, ls=(0, (3, 2)), r=0.08)
                ax.text(x + bw / 2, yy + 0.4, "dropped", ha="center", va="center", fontsize=10.5, color=VIO,
                        style="italic")
            else:
                box(ax, x + 0.08, yy, bw - 0.16, 0.8, SLATE_M, r=0.08)
                ax.text(x + bw / 2, yy + 0.4, lab, ha="center", va="center", fontsize=10, color="white")
        if i < 5:
            arrow(ax, x + bw + 0.06, 3.375, x + bw + gap - 0.06, 3.375, color=SLATE_M, lw=1.4, ms=10)
    # backward timeline
    ax.text(0, 2.3, "BACKWARD · time →", fontsize=11, color=SUB, weight=600, va="top")
    seq = []
    for i in range(5, -1, -1):
        if i % 2 == 0:
            seq.append(("rec", i))
        seq.append(("bwd", i))
    W = {"bwd": 1.5, "rec": 0.5}
    x = x0
    for kind, i in seq:
        w = W[kind]
        if kind == "bwd":
            box(ax, x, 0.75, w - 0.04, 0.85, SLATE, r=0.1)
            ax.text(x + w / 2 - 0.02, 1.175, f"grad {i}", ha="center", va="center", fontsize=11.5, color="white")
        else:
            box(ax, x, 0.75, w - 0.04, 0.85, VIO, r=0.1)
            ax.text(x + w / 2 - 0.02, 1.175, "re", ha="center", va="center", fontsize=11, color="white", weight=600)
        x += w
    ax.text(x0, 0.32, "re = recompute u, h of a dropped block from its saved input, just before its gradient",
            fontsize=11, color=VIO, va="center")
    save(fig, "f01_ckpt_concept.png")


# ---------------------------------------------------------------------------------------------------------
# 2. Sync vs async recompute, schematic timelines (units: one backward block = 1.0)
def fig_sync_async():
    fig, ax = plt.subplots(figsize=(12.1, 3.75))
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    ax.set_xlim(-1.93, 7.75); ax.set_ylim(-0.25, 4.4); ax.axis("off")
    H = 0.62

    def blk(x0, x1, y, kind, label, hatch=None):
        fc = {"bwd": SLATE, "rec": VIO}[kind]
        box(ax, x0 + 0.015, y, x1 - x0 - 0.03, H, fc, r=0.07)
        if hatch:
            ax.add_patch(Rectangle((hatch[0] + 0.015, y), hatch[1] - hatch[0] - 0.03, H, fc="none", ec="white",
                                   lw=0, hatch="////", alpha=0.35, zorder=3))
        ax.text((x0 + x1) / 2, y + H / 2, label, ha="center", va="center", color="white", fontsize=11.5,
                weight=500, zorder=4)

    # SYNC: one stream, recompute inline
    ys = 3.25
    ax.text(-1.85, ys + H + 0.22, "SYNC", fontsize=12, weight=700, color=INK)
    ax.text(-1.85, ys + H / 2, "compute stream", fontsize=11.5, color=SUB, va="center")
    t = 0.0; R = 0.36
    for kind, i in [("bwd", 5), ("rec", 4), ("bwd", 4), ("bwd", 3), ("rec", 2), ("bwd", 2), ("bwd", 1), ("rec", 0),
                    ("bwd", 0)]:
        w = 1.0 if kind == "bwd" else R
        blk(t, t + w, ys, kind, f"grad {i}" if kind == "bwd" else "re")
        t += w
    t_sync = t
    # ASYNC: two streams; concurrent kernels share SMs, so they stretch (hatched)
    yc, yr = 1.45, 0.45
    ax.text(-1.85, yc + H + 0.22, "ASYNC", fontsize=12, weight=700, color=VIO)
    ax.text(-1.85, yc + H / 2, "compute stream", fontsize=11.5, color=SUB, va="center")
    ax.text(-1.85, yr + H / 2, "recovery stream", fontsize=11.5, color=SUB, va="center")
    blk(0.0, 1.5, yc, "bwd", "grad 5", hatch=(0.0, 1.2))
    blk(1.5, 2.5, yc, "bwd", "grad 4")
    blk(2.5, 3.75, yc, "bwd", "grad 3", hatch=(2.5, 3.1))
    blk(3.75, 4.75, yc, "bwd", "grad 2")
    blk(4.75, 5.75, yc, "bwd", "grad 1")
    blk(5.75, 6.75, yc, "bwd", "grad 0")
    blk(0.0, 0.6, yr, "rec", "re 4")
    blk(0.6, 1.2, yr, "rec", "re 2")
    blk(2.5, 3.1, yr, "rec", "re 0")
    for x0, x1, lab in [(0.0, 0.6, "slot 0"), (0.6, 1.2, "slot 1"), (2.5, 3.1, "slot 0")]:
        ax.text((x0 + x1) / 2, yr - 0.17, lab, ha="center", va="center", fontsize=10, color=VIO)
    # events
    arrow(ax, 0.6, yr + H + 0.02, 1.5, yc - 0.02, color=VIO, lw=1.3, ls=(0, (3, 2)), ms=10, rad=-0.15)
    ax.text(1.12, 1.2, "ready", fontsize=10, color=VIO, ha="left", va="center")
    arrow(ax, 2.5, yc - 0.02, 2.5, yr + H + 0.02, color=SUB, lw=1.3, ls=(0, (3, 2)), ms=10)
    ax.text(2.4, 1.24, "slot free", fontsize=10, color=SUB, ha="right", va="center")
    ax.text(1.27, yc + H + 0.13, "sharing SMs → slower", fontsize=10, color=SUB, ha="center")
    # saved bracket
    ax.plot([t_sync, t_sync], [yc - 0.05, ys + H], color=SLATE_L, lw=1, ls=":", zorder=1)
    ax.plot([6.75, 6.75], [yc - 0.05, yc + H + 0.45], color=SLATE_L, lw=1, ls=":", zorder=1)
    arrow(ax, t_sync, yc + H + 0.3, 6.75, yc + H + 0.3, color=VIO, lw=1.6, style="<|-|>", ms=9)
    ax.text(t_sync + 0.08, yc + H + 0.3, "saved", fontsize=11.5, color=VIO, weight=600, va="center", ha="left")
    save(fig, "f02_sync_async.png")


# ---------------------------------------------------------------------------------------------------------
# 3. Single-GPU sweep: saving and hidden share vs work per GEMM
E07 = {  # (C, T): (saves %, lo, hi, hidden %); A100 then A40. L24 unless noted.
    "A100": [(768, 2048, 3.88, 3.79, 3.94, 42), (768, 8192, 2.32, 2.11, 2.50, 22), (768, 16384, 1.28, 1.12, 1.47, 11),
             (1024, 2048, 3.70, 3.60, 3.92, 42), (1024, 8192, 1.96, 1.81, 2.22, 21), (1024, 16384, 1.14, 0.85, 1.37, 10),
             (1600, 2048, 2.44, 2.42, 2.47, 27), (1600, 8192, 1.30, 1.16, 1.68, 14), (1600, 16384, 0.89, 0.77, 1.10, 10),
             (2048, 2048, 1.06, 1.05, 1.06, 12), (2048, 8192, 0.59, 0.51, 0.74, 7), (2048, 16384, 0.26, 0.14, 0.54, 3)],
    "A40": [(768, 2048, 3.30, 3.05, 3.61, 30), (768, 8192, 2.41, 2.20, 2.54, 22), (768, 16384, 0.93, 0.71, 1.07, 7),
            (1024, 2048, 3.59, 3.23, 3.80, 36), (1024, 8192, 1.40, 1.30, 1.54, 14), (1024, 16384, 1.27, 1.20, 1.39, 12),
            (1600, 2048, 1.38, 1.18, 1.65, 13), (1600, 8192, -0.33, -0.51, -0.11, -3), (1600, 16384, 0.27, 0.20, 0.42, 2),
            (2048, 2048, 1.37, 0.99, 1.52, 15), (2048, 8192, 0.71, 0.56, 0.81, 8), (2048, 16384, 0.19, 0.04, 0.25, 2)],
}
L48 = (1600, 8192, 1.25, 1.10, 1.35, 13)  # A100, 48 blocks


def gflop(C, T):
    return 8 * T * C * C / 1e9  # one MLP GEMM: [T x C] @ [C x 4C]


def fig_sweep():
    fig, axs = plt.subplots(1, 2, figsize=(12.1, 4.45), gridspec_kw={"wspace": 0.2})
    fig.subplots_adjust(left=0.045, right=0.99, top=0.9, bottom=0.15)
    style = {"A100": dict(color=VIO, marker="o", label="A100 · 108 SMs"),
             "A40": dict(color=AQUA, marker="s", label="A40 · 84 SMs")}
    for gpu, rows in E07.items():
        r = np.array(rows, float)
        x = gflop(r[:, 0], r[:, 1])
        st = style[gpu]
        for k, ax in enumerate(axs):
            y = r[:, 2] if k == 0 else r[:, 5]
            if k == 0:
                ax.errorbar(x, y, yerr=[y - r[:, 3], r[:, 4] - y], fmt="none", ecolor=st["color"], elinewidth=1.4,
                            alpha=0.55, capsize=0, zorder=2)
            ax.scatter(x, y, s=52, color=st["color"], marker=st["marker"], edgecolor="white", linewidth=1.2, zorder=3)
            b = np.polyfit(np.log10(x), y, 1)
            xx = np.logspace(np.log10(8), np.log10(620), 50)
            ax.plot(xx, np.polyval(b, np.log10(xx)), color=st["color"], lw=2, alpha=0.35, zorder=1)
    for k, ax in enumerate(axs):
        y = L48[2] if k == 0 else L48[5]
        ax.scatter([gflop(L48[0], L48[1])], [y], s=70, marker="D", facecolor="white", edgecolor=VIO, linewidth=1.8,
                   zorder=4)
        ax.annotate("48 blocks", (gflop(L48[0], L48[1]), y), xytext=(10, 10 if k == 0 else 8),
                    textcoords="offset points", fontsize=11, color=VIO)
        ax.set_xscale("log")
        ax.set_xlim(7, 700)
        ax.set_xticks([10, 30, 100, 300])
        ax.set_xticklabels(["10", "30", "100", "300"])
        ax.set_xlabel("work per GEMM (GFLOP, log scale)  →  bigger kernels")
        ax.axhline(0, color=SLATE_M, lw=1)
        ygrid(ax)
    axs[0].set_title("Step time saved by async vs sync (%, 95% CI)")
    axs[0].set_ylim(-0.8, 4.6)
    axs[1].set_title("Share of the recompute cost hidden (%)")
    axs[1].set_ylim(-6, 48)
    axs[0].annotate("C=768, T=2k", (gflop(768, 2048), 3.88), xytext=(8, 4), textcoords="offset points", fontsize=11,
                    color=SUB)
    axs[0].annotate("C=2048, T=16k", (gflop(2048, 16384), 0.19), xytext=(-14, -24), textcoords="offset points",
                    fontsize=11, color=SUB, ha="right", arrowprops=dict(arrowstyle="-", color=MUT, lw=0.8))
    hs = [Line2D([], [], color=style[g]["color"], marker=style[g]["marker"], lw=0, markersize=8,
                 markeredgecolor="white", label=style[g]["label"]) for g in style]
    axs[1].legend(handles=hs, loc="upper right", handletextpad=0.3)
    save(fig, "f03_sweep.png")


# ---------------------------------------------------------------------------------------------------------
# 4. Why: idle SMs (schematic) + knobs (measured)
def fig_why():
    fig = plt.figure(figsize=(12.1, 4.3))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.3, 1], hspace=0.75, wspace=0.45, left=0.05, right=0.985,
                          top=0.9, bottom=0.12)
    rng = np.random.default_rng(3)
    for row, (title, small) in enumerate([("Small kernels: idle SMs", True),
                                          ("Large kernels: every SM busy", False)]):
        ax = fig.add_subplot(gs[row, 0])
        ax.set_xlim(0, 10); ax.set_ylim(0, 1.05)
        ax.set_yticks([0, 1]); ax.set_yticklabels(["0", "all\nSMs"], fontsize=10.5)
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
        ax.set_title(title, fontsize=13, pad=8)
        t = np.linspace(0, 10, 2000)
        if small:
            occ = np.zeros_like(t)
            x = 0.0
            while x < 10:
                w = rng.uniform(0.45, 0.9); lvl = rng.choice([0.55, 0.7, 0.85, 0.4])
                occ[(t >= x) & (t < x + w)] = lvl
                x += w + rng.uniform(0.08, 0.2)  # launch gap / tail
            rec = np.clip(1 - occ, 0, None) * (((t > 1.2) & (t < 4.0)) | ((t > 6.0) & (t < 8.4)))
        else:
            turns = ((t > 2.0) & (t < 2.6)) | ((t > 5.2) & (t < 5.8)) | ((t > 8.3) & (t < 8.9))
            occ = np.where(turns, 0.0, 1.0)
            rec = np.where(turns, 1.0, 0.0)
        ax.fill_between(t, 0, occ, step="mid", color=SLATE_L, lw=0)
        ax.fill_between(t, occ, occ + rec, step="mid", color=VIO, lw=0, alpha=0.9)
        if small:
            ax.text(9.95, 1.0, "recompute fills the holes", fontsize=11, color=VIO, ha="right", va="bottom")
        else:
            ax.text(9.95, 1.0, "recompute can only take turns", fontsize=11, color=VIO, ha="right", va="bottom")
    fig.text(0.02, 0.03, "schematic · grey = backward kernels, violet = recompute kernels", fontsize=10.5, color=MUT)
    # knobs
    ax = fig.add_subplot(gs[:, 1])
    lab = ["2 recompute slots\n(default)", "4 slots\n(+256 MiB)", "2 slots, recovery\nstream high priority"]
    v = np.array([1.96, 2.26, 1.34]); lo = np.array([1.81, 2.05, 0.98]); hi = np.array([2.22, 2.39, 1.44])
    yy = np.arange(3)[::-1]
    ax.barh(yy, v, height=0.52, color=[VIO, VIO, SYNC], zorder=2)
    ax.errorbar(v, yy, xerr=[v - lo, hi - v], fmt="none", ecolor=INK, elinewidth=1.2, capsize=3, zorder=3)
    for y_, v_, h_ in zip(yy, v, hi):
        ax.text(h_ + 0.07, y_, f"+{v_:.2f}%", va="center", fontsize=12, color=INK)
    ax.set_yticks(yy); ax.set_yticklabels(lab, fontsize=11.5)
    ax.set_xlim(0, 3.0); ax.set_xticks([0, 1, 2, 3]); ax.set_xticklabels(["0", "1", "2", "3%"])
    ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.set_title("Knobs, A100, C=1024 T=8192: step time saved", fontsize=13, pad=8)
    save(fig, "f04_why.png")


# ---------------------------------------------------------------------------------------------------------
# 5. ZeRO stages: bytes per parameter on each of 4 GPUs
def fig_zero_stages():
    fig, axs = plt.subplots(1, 4, figsize=(12.1, 4.2), sharey=True, gridspec_kw={"wspace": 0.08})
    parts = [("Adam state, fp32 (master W, m, v)", 12, SLATE_XL), ("gradients, bf16", 2, SLATE_M),
             ("weights, bf16", 2, SLATE)]
    sharded = [set(), {0}, {0, 1}, {0, 1, 2}]
    names = ["Stage 0 · plain data parallel", "Stage 1 · shard Adam", "Stage 2 · + shard grads", "Stage 3 · + shard weights"]
    comm = ["all-reduce grads", "reduce-scatter grads\n+ all-gather weights", "reduce-scatter grads\n+ all-gather weights",
            "all-gather weights ×2 (fwd, bwd)\n+ reduce-scatter grads"]
    for s, ax in enumerate(axs):
        total = sum(b / 4 if k in sharded[s] else b for k, (_, b, _) in enumerate(parts))
        for g in range(4):
            x = g * 1.0
            ax.add_patch(Rectangle((x + 0.1, 0), 0.8, 16, fc="none", ec=SLATE_XL, lw=1, ls=(0, (2, 2))))
            y = 0
            for k, (_, b, c) in enumerate(parts):
                h = b / 4 if k in sharded[s] else b
                ax.add_patch(Rectangle((x + 0.1, y), 0.8, h, fc=c, ec="white", lw=1.2))
                y += h
            ax.text(x + 0.5, -0.9, f"GPU {g}", ha="center", va="top", fontsize=10.5, color=SUB)
        ax.text(2.0, 17.0, f"{total:g} B / param", ha="center", fontsize=15, weight=600, color=INK)
        ax.text(2.0, 19.3, names[s], ha="center", fontsize=12.5, color=SUB, weight=500)
        ax.text(2.0, -3.0, comm[s], ha="center", va="top", fontsize=11, color=ORG, linespacing=1.3)
        ax.set_xlim(-0.05, 4.05); ax.set_ylim(-6.6, 20.4); ax.axis("off")
    # direct labels on stage 0
    ax = axs[0]
    for y, txt in [(6, "Adam state\nfp32 · 12 B"), (13, "grads · 2 B"), (15, "weights · 2 B")]:
        ax.text(-0.15, y, txt, ha="right", va="center", fontsize=10.5, color=SUB, linespacing=1.15)
    fig.subplots_adjust(left=0.085, right=0.995, top=0.99, bottom=0.01)
    save(fig, "f05_zero_stages.png")


# ---------------------------------------------------------------------------------------------------------
# 6. ZeRO memory: measured peak = formula state + activations + small rest
def fig_zero_memory():
    GiB = 2 ** 30
    P = {"805M": 24 * 8 * 2048 ** 2, "2.4B": 32 * 8 * 3072 ** 2}
    peak = {"805M": [19752, 12712, 11560, 10472], "2.4B": [None, 23480, 20024, 16688]}  # MiB, measured
    act = {"805M": 6976, "2.4B": 6960}  # MiB, measured
    bpp = [16, 7, 5.5, 4]
    fig, axs = plt.subplots(1, 2, figsize=(8.1, 4.75), sharey=True, gridspec_kw={"wspace": 0.1})
    for ax, m in zip(axs, ["805M", "2.4B"]):
        for s in range(4):
            state = bpp[s] * P[m] / GiB
            a = act[m] / 1024
            if peak[m][s] is None:
                pred = state + a + 0.4
                ax.add_patch(Rectangle((s - 0.3, 0), 0.6, pred, fc="white", ec=ORG, lw=1.5, ls=(0, (3, 2))))
                ax.text(s, pred + 0.8, "out of\nmemory", ha="center", fontsize=11, color=ORG, weight=600,
                        linespacing=1.1)
                ax.text(s, state / 2, f"{state:.0f}\nGiB\nstate", ha="center", va="center", fontsize=10.5,
                        color=ORG, linespacing=1.1)
                continue
            pk = peak[m][s] / 1024
            ax.bar(s, state, width=0.6, color=SLATE, zorder=2)
            ax.bar(s, a, bottom=state, width=0.6, color=SLATE_L, zorder=2)
            ax.bar(s, pk - state - a, bottom=state + a, width=0.6, color=SLATE_XL, zorder=2)
            ax.text(s, pk + 0.6, f"{pk:.1f}", ha="center", fontsize=12, color=INK, weight=500)
        ax.axhline(39.6, color=INK, lw=1.2, ls=(0, (4, 3)))
        ax.set_xticks(range(4)); ax.set_xticklabels([f"stage {s}" for s in range(4)])
        ax.set_title(f"{m} parameters", loc="left")
        ax.set_ylim(0, 48)
        ygrid(ax)
    axs[0].set_ylabel("peak memory per GPU (GiB)")
    axs[1].text(3.42, 40.4, "A100 · 40 GB", ha="right", fontsize=11, color=INK)
    hs = [Rectangle((0, 0), 1, 1, fc=c) for c in (SLATE, SLATE_L, SLATE_XL)]
    axs[0].legend(hs, ["state = bytes/param × params", "activations (measured)", "rest"], loc="upper right",
                  bbox_to_anchor=(1.02, 0.79), fontsize=11, handlelength=1.0, handleheight=1.0)
    fig.subplots_adjust(left=0.1, right=0.99, top=0.9, bottom=0.08)
    save(fig, "f06_zero_memory.png")


# ---------------------------------------------------------------------------------------------------------
# 7. ZeRO step time breakdown, 805M (stage sweep job 24348672, prefetch job 24348674)
def fig_zero_time():
    rows = [("stage 0", 59.51, 127.02, 60.58, 15.96), ("stage 1", 60.09, 120.03, 24.82, 18.98),
            ("stage 2", 60.07, 119.99, 24.83, 18.86), ("stage 3", 68.88, 126.26, 15.99, 26.21),
            ("stage 3 + prefetch 1", 65.88, 120.53, 16.03, 9.31), ("stage 3 + prefetch 2", 66.05, 120.66, 16.03, 9.09)]
    fig, ax = plt.subplots(figsize=(8.1, 4.75))
    yy = np.arange(len(rows))[::-1]
    for y, (lab, f, b, o, c) in zip(yy, rows):
        comp = f + b - c
        ax.barh(y, comp, height=0.6, color=SLATE_L, edgecolor="white", lw=1.5)
        ax.barh(y, c, left=comp, height=0.6, color=ORG, edgecolor="white", lw=1.5)
        ax.barh(y, o, left=comp + c, height=0.6, color=SLATE, edgecolor="white", lw=1.5)
        ax.text(comp + c + o + 3, y, f"{comp + c + o:.0f} ms", va="center", fontsize=12, color=INK, weight=500)
        ax.text(comp + c / 2, y - 0.47, f"{c:.0f}", ha="center", va="center", fontsize=10.5, color=ORG)
        ax.text(comp + c + o / 2, y, f"{o:.0f}", ha="center", va="center", fontsize=10.5, color="white")
    ax.set_yticks(yy); ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlim(0, 285); ax.set_xlabel("time per training step (ms)")
    ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-0.75, len(rows) - 0.1)
    hs = [Rectangle((0, 0), 1, 1, fc=c) for c in (SLATE_L, ORG, SLATE)]
    ax.legend(hs, ["forward + backward compute", "exposed communication", "optimizer (Adam)"],
              loc="upper right", bbox_to_anchor=(1.0, 1.13), ncol=3, fontsize=11, handlelength=1.0,
              handleheight=1.0, columnspacing=1.0, handletextpad=0.4)
    fig.subplots_adjust(left=0.24, right=0.98, top=0.88, bottom=0.12)
    save(fig, "f07_zero_time.png")


# ---------------------------------------------------------------------------------------------------------
# 8. ZeRO-3 backward with prefetch and async recompute: three streams (schematic)
def fig_zero3_streams():
    fig, ax = plt.subplots(figsize=(12.1, 3.7))
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    ax.set_xlim(-2.08, 10.3); ax.set_ylim(-0.35, 3.55); ax.axis("off")
    H = 0.55
    lanes = {"compute": 2.3, "gather": 1.3, "recovery": 0.3}
    names = {"compute": "compute stream", "gather": "NCCL gather stream", "recovery": "recovery stream"}
    for k, y in lanes.items():
        ax.text(-2.0, y + H / 2, names[k], fontsize=11.5, color=SUB, va="center")
        ax.plot([-0.1, 10.2], [y + H / 2] * 2, color=FAINT, lw=8, zorder=0, solid_capstyle="round")

    def b(lane, x0, x1, fc, label, tc="white", ec="none", ls="-"):
        y = lanes[lane]
        box(ax, x0 + 0.02, y, x1 - x0 - 0.04, H, fc, ec=ec, lw=1.4, ls=ls, r=0.07)
        ax.text((x0 + x1) / 2, y + H / 2, label, ha="center", va="center", fontsize=11, color=tc, weight=500)

    b("compute", 0.0, 2.6, SLATE, "grad block 23")
    b("compute", 2.6, 3.35, ORG, "RS 23")
    b("compute", 3.35, 5.95, SLATE, "grad block 22")
    b("compute", 5.95, 6.95, ORG, "RS 22")
    b("compute", 6.95, 9.55, SLATE, "grad block 21")
    b("gather", 0.15, 1.0, ORG_L, "AG 21", tc=INK)
    b("gather", 3.5, 4.35, ORG_L, "AG 20", tc=INK)
    b("gather", 7.1, 7.95, ORG_L, "AG 19", tc=INK)
    b("recovery", 0.15, 1.85, VIO, "recompute 22")
    b("recovery", 5.6, 7.3, VIO, "recompute 20")
    # collision zone
    ax.add_patch(Rectangle((5.95, -0.05), 1.0, 3.2, fc=ORG_XL, ec="none", zorder=0.5))
    ax.text(6.45, 3.25, "collision", ha="center", fontsize=11.5, color=ORG, weight=600)
    # callouts
    ax.text(4.5, lanes["gather"] + H / 2, "← prefetched early", fontsize=10.5,
            color=SUB, va="center", ha="left")
    ax.annotate("RS = reduce-scatter of this block's grads.\nThe next gradient waits for it.",
                (3.0, lanes["compute"] + H), xytext=(0.0, 3.15), fontsize=10.5, color=SUB, va="center",
                arrowprops=dict(arrowstyle="-", color=MUT, lw=0.8))
    ax.text(7.45, 0.3 + H / 2, "weights already here → runs right away,\nexactly while RS 22 runs",
            fontsize=10.5, color=VIO, va="center")
    save(fig, "f08_zero3_streams.png")


# ---------------------------------------------------------------------------------------------------------
# 9. The crossover: async - sync by prefetch depth, three model sizes (3-4 jobs each, Student-t 95% CI)
def fig_crossover():
    data = {"100M parameters\n12 blocks · width 1024": [(-6.27, 1.23), (-1.32, 0.73), (-1.04, 6.87)],
            "805M parameters\n24 blocks · width 2048": [(-1.79, 0.26), (0.46, 0.27), (2.24, 0.22)],
            "2.4B parameters\n32 blocks · width 3072": [(-2.11, 0.35), (1.11, 0.45), (2.21, 0.54)]}
    fig, axs = plt.subplots(1, 3, figsize=(12.1, 4.3), sharey=True, gridspec_kw={"wspace": 0.12})
    lo, hi = -8.2, 4.2
    for ax, (name, pts) in zip(axs, data.items()):
        ax.axhspan(0, hi, color=ORG_XL, zorder=0)
        ax.axhline(0, color=SLATE_M, lw=1.1)
        x = np.arange(3)
        for xi, (m, ci) in zip(x, pts):
            sig = abs(m) > ci
            top = min(m + ci, hi - 0.15)
            ax.plot([xi, xi], [max(m - ci, lo + 0.1), top], color=VIO, lw=2, solid_capstyle="round", zorder=2)
            if m + ci > hi:
                ax.annotate("", (xi, hi - 0.05), (xi, hi - 0.6), arrowprops=dict(arrowstyle="-|>", color=VIO, lw=1.5))
            ax.scatter([xi], [m], s=90, zorder=3, color=VIO if sig else "white", edgecolor=VIO, linewidth=2)
            txt = f"{m:+.2f}%" if sig else f"{m:+.2f}%\n(±{ci:.1f}, noisy)"
            ax.text(xi + 0.12, m, txt, va="center", fontsize=12, color=INK if sig else SUB, weight=500 if sig else 400)
        ax.set_xticks(x); ax.set_xticklabels(["no prefetch", "prefetch 1", "prefetch 2"])
        ax.set_xlim(-0.4, 2.75); ax.set_ylim(lo, hi)
        ax.set_title(name, fontsize=13, loc="left", linespacing=1.3)
        ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    axs[0].set_ylabel("async vs sync step time (%)")
    axs[0].text(-0.3, 3.6, "async slower", fontsize=11, color=ORG, weight=600, va="center")
    axs[0].text(0.3, -7.6, "async faster", fontsize=11, color=VIO, weight=600, va="center")
    fig.subplots_adjust(left=0.07, right=0.995, top=0.83, bottom=0.09)
    save(fig, "f09_crossover.png")


# ---------------------------------------------------------------------------------------------------------
# 10. Exposed communication by prefetch depth, sync vs async recompute
def fig_exposed():
    data = {"805M parameters": ([25.7, 9.5, 9.4], [21.1, 13.6, 26.4]),
            "2.4B parameters": ([64.8, 23.0, 23.0], [57.0, 35.9, 51.4])}
    fig, axs = plt.subplots(1, 2, figsize=(8.1, 4.6), gridspec_kw={"wspace": 0.28})
    for ax, (name, (s, a)) in zip(axs, data.items()):
        x = np.arange(3)
        ax.bar(x - 0.19, s, width=0.36, color=SYNC, zorder=2)
        ax.bar(x + 0.19, a, width=0.36, color=VIO, zorder=2)
        top = max(s + a)
        for xi, v in zip(x, s):
            ax.text(xi - 0.19, v + top * 0.02, f"{v:.1f}", ha="center", fontsize=11, color=SUB)
        for xi, v in zip(x, a):
            ax.text(xi + 0.19, v + top * 0.02, f"{v:.1f}", ha="center", fontsize=11, color=VIO, weight=600)
        ax.set_xticks(x); ax.set_xticklabels(["no\nprefetch", "prefetch\n1", "prefetch\n2"])
        ax.set_ylim(0, top * 1.18)
        ax.set_title(name)
        ygrid(ax)
    axs[0].set_ylabel("exposed communication (ms per step)")
    hs = [Rectangle((0, 0), 1, 1, fc=c) for c in (SYNC, VIO)]
    axs[1].legend(hs, ["sync recompute", "async recompute"], loc="upper right", fontsize=11, handlelength=1.0,
                  handleheight=1.0)
    fig.subplots_adjust(left=0.11, right=0.99, top=0.9, bottom=0.14)
    save(fig, "f10_exposed.png")


# ---------------------------------------------------------------------------------------------------------
# 11. The trace: GPU 0 kernels, first ~25 ms of backward, ZeRO-3 + prefetch 2, sync vs async
def fig_trace():
    d = json.load(open(os.path.join(HERE, "trace_windows.json")))
    W = 25.0
    fig, axs = plt.subplots(2, 1, figsize=(12.1, 4.75), sharex=True, gridspec_kw={"hspace": 0.42})
    lanes = {"compute": 2, "recovery": 1, "prefetch": 0}
    lane_name = {"compute": "compute stream", "recovery": "recovery stream", "prefetch": "NCCL gather stream"}
    for ax, (v, title) in zip(axs, [("zero3+prefetch2+sync", "SYNC recompute"), ("zero3+prefetch2+async", "ASYNC recompute")]):
        ks = d[v]["kernels"]
        # sync recompute runs on the compute stream inside the gradient range of a checkpointed (even) block:
        # its first two kernels (u = x W1, h = gelu(u)) are the recompute
        seen = {}
        tagged = []
        for k in ks:
            s, e, lane, kind, blk = k
            if v.endswith("+sync") and kind == "bwd" and blk is not None and blk % 2 == 0:
                seen[blk] = seen.get(blk, 0) + 1
                if seen[blk] <= 2:
                    kind = "rec"
            tagged.append((s, e, lane, kind, blk))
        for s, e, lane, kind, blk in tagged:
            if e < 0 or s > W:
                continue
            s, e = max(s, 0), min(e, W)
            y = lanes[lane]
            c = {"bwd": SLATE_L, "fwd": SLATE_L, "rec": VIO, "rs": ORG, "ag": ORG_L, "opt": SLATE_L, "other": SLATE_XL}[kind]
            ax.add_patch(Rectangle((s, y - 0.32), max(e - s, 0.02), 0.64, fc=c, ec="white", lw=0.6))
            if kind == "rs" and e - s > 0.2:
                ax.text((s + e) / 2, y + 0.42, f"{1000 * (e - s):.0f} µs", ha="center", va="bottom", fontsize=10.5,
                        color=ORG, weight=600)
        ax.set_ylim(-0.6, 2.85)
        ax.set_yticks(list(lanes.values())); ax.set_yticklabels([lane_name[k] for k in lanes], fontsize=11)
        ax.spines["left"].set_visible(False)
        ax.set_xlim(0, W)
        ax.set_title(f"{title} · mean reduce-scatter over the whole step: {d[v]['rs_mean_us']} µs", fontsize=13,
                     color=VIO if "ASYNC" in title else INK, pad=6)
        ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    axs[1].set_xlabel("ms since the first gradient kernel of the step (GPU 0)")
    hs = [Rectangle((0, 0), 1, 1, fc=c) for c in (SLATE_L, VIO, ORG, ORG_L)]
    fig.legend(hs, ["gradient kernels", "recompute", "reduce-scatter", "all-gather"], loc="upper right", ncol=4,
               fontsize=11, handlelength=1.0, handleheight=1.0, bbox_to_anchor=(0.995, 1.0), columnspacing=1.0)
    fig.subplots_adjust(left=0.13, right=0.995, top=0.88, bottom=0.12)
    save(fig, "f11_trace.png")


# ---------------------------------------------------------------------------------------------------------
# 12. Reduce-scatter kernel time per step and how much of it ran next to recompute (Nsight, GPU 0, 5 steps)
def fig_rs():
    rows = [("no prefetch · sync", 10.8, 0.0, 451), ("no prefetch · async", 13.2, 0.0, 550),
            ("prefetch 2 · sync", 10.9, 0.0, 454), ("prefetch 2 · async", 22.1, 11.0, 921)]
    fig, ax = plt.subplots(figsize=(7.4, 4.5))
    yy = np.array([3.4, 2.4, 1.0, 0.0])
    for y, (lab, tot, ov, us) in zip(yy, rows):
        ax.barh(y, tot - ov, height=0.6, color=ORG, zorder=2)
        if ov:
            ax.barh(y, ov, left=tot - ov, height=0.6, color=ORG_L, hatch="///", edgecolor=VIO, lw=0, zorder=2)
        ax.text(tot + 0.4, y, f"{tot:.1f} ms", va="center", fontsize=12.5, color=INK, weight=600)
        ax.text(tot + 0.4, y - 0.36, f"{us} µs each", va="center", fontsize=10.5, color=SUB)
    ax.set_yticks(yy); ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlim(0, 28); ax.set_xlabel("reduce-scatter kernel time per step (ms, 24 calls)")
    ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.annotate("11.0 ms of it ran\nalongside recompute", (16.6, 0.3), xytext=(18.4, 1.45), fontsize=11, color=VIO,
                arrowprops=dict(arrowstyle="-", color=VIO, lw=0.9))
    fig.subplots_adjust(left=0.27, right=0.98, top=0.97, bottom=0.14)
    save(fig, "f12_rs.png")


if __name__ == "__main__":
    for f in [fig_ckpt_concept, fig_sync_async, fig_sweep, fig_why, fig_zero_stages, fig_zero_memory, fig_zero_time,
              fig_zero3_streams, fig_crossover, fig_exposed, fig_trace, fig_rs]:
        f()
