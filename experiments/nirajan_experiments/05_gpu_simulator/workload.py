"""Kernels of llm.c's GPT-2 forward/backward, sized from tensor shapes.

This is an analytic model. Kernel order and kinds follow the Nsight Compute launch lists in
experiments/01_native_cuda_checkpointing/results/shape_sweep/kernel_launches.csv. Sizes are
approximations:

* GEMM: cuBLASLt picks a tile. We take the largest of 128x128, 128x64, 64x64 that still yields at
  least one block per SM, else the 32x32 WMMA kernel. Residency: 1 block/SM for the big tiles and
  8 for 32x32 (from the Nsight data). Block time = max(tile FLOPs / per-SM FLOP rate,
  tile bytes / per-SM DRAM share).
* Elementwise / row kernels: ~1024 elements (or 8 rows) per block, 6 blocks/SM, DRAM-bound.
* Every block time is multiplied by `Hardware.scale`, a single calibration factor fitted so the
  simulated *baseline forward* time matches the measured one. Everything else is then a prediction.

Kernels with very many blocks are coarsened to at most `max_waves` waves (fewer, longer blocks,
same total work) to keep the simulation fast. This affects only the tail of long kernels.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

from gpusim import Kernel

TILES = [(128, 128, 1), (128, 64, 1), (64, 64, 1)]
SMALL_TILE = (32, 32, 8)
BF16 = 2


@dataclass(frozen=True)
class Hardware:
    sms: int = 36                # RTX 4070 Laptop (device_limits.json)
    peak_tflops: float = 40.0    # BF16 tensor-core peak, rough; absorbed by `scale`
    dram_gbps: float = 256.0     # 128-bit GDDR6 @ 16 Gbps
    scale: float = 1.0           # calibration factor on every block time
    max_waves: int = 2

    def flop_us(self, flops: float) -> float:        # per-SM compute time
        return flops / (self.peak_tflops * 1e12 / self.sms) * 1e6

    def byte_us(self, nbytes: float) -> float:       # per-SM share of DRAM bandwidth
        return nbytes / (self.dram_gbps * 1e9 / self.sms) * 1e6


@dataclass(frozen=True)
class Config:
    name: str
    layers: int
    channels: int
    heads: int
    tokens: int          # B*T with B=1
    vocab: int = 50304   # padded vocabulary


GPT2 = {
    "d6": dict(layers=6, channels=384, heads=6),
    "d12": dict(layers=12, channels=768, heads=12),
    "d24": dict(layers=24, channels=1024, heads=16),
    "d36": dict(layers=36, channels=1280, heads=20),
}


def config(model: str, tokens: int) -> Config:
    return Config(f"{model}/T{tokens}", tokens=tokens, **GPT2[model])


def _kernel(hw: Hardware, name: str, blocks: int, res: int, block_us: float, tag: str) -> Kernel:
    cap = hw.sms * res * hw.max_waves
    if blocks > cap:
        block_us *= blocks / cap
        blocks = cap
    return Kernel(name, max(1, blocks), res, block_us * hw.scale, tag)


def gemm(hw, name, m, n, k, tag, batch=1) -> Kernel:
    for tm, tn, res in TILES:
        blocks = batch * math.ceil(m / tm) * math.ceil(n / tn)
        if blocks >= hw.sms:
            break
    else:
        tm, tn, res = SMALL_TILE
        blocks = batch * math.ceil(m / tm) * math.ceil(n / tn)
    t = max(hw.flop_us(2 * tm * tn * k), hw.byte_us(BF16 * (tm * k + tn * k + tm * tn)))
    return _kernel(hw, name, blocks, res, t, tag)


def elementwise(hw, name, elems, bytes_per_elem, tag) -> Kernel:
    blocks = math.ceil(elems / 1024)
    return _kernel(hw, name, blocks, 6, hw.byte_us(elems * bytes_per_elem / blocks), tag)


def rows(hw, name, nrows, width, bytes_per_elem, tag) -> Kernel:
    blocks = math.ceil(nrows / 8)
    return _kernel(hw, name, blocks, 6, hw.byte_us(nrows * width * bytes_per_elem / blocks), tag)


def block_forward(hw: Hardware, c: Config, tag: str, early_stop: bool = False) -> list[Kernel]:
    T, C, H = c.tokens, c.channels, c.heads
    hs, n = C // H, c.tokens * C
    ks = [
        rows(hw, "layernorm1", T, C, 2 * BF16, tag),
        gemm(hw, "qkv", T, 3 * C, C, tag),
        elementwise(hw, "permute", 3 * n, 2 * BF16, tag),
        gemm(hw, "att_qk", T, T, hs, tag, batch=H),
        elementwise(hw, "softmax", H * T * T, 2 * BF16, tag),
        gemm(hw, "att_v", T, hs, T, tag, batch=H),
        elementwise(hw, "unpermute", n, 2 * BF16, tag),
        gemm(hw, "attproj", T, C, C, tag),
        rows(hw, "residual_layernorm2", T, C, 4 * BF16, tag),
        gemm(hw, "fc", T, 4 * C, C, tag),
        elementwise(hw, "gelu", 4 * n, 2 * BF16, tag),
    ]
    if not early_stop:
        ks += [gemm(hw, "fcproj", T, C, 4 * C, tag),
               elementwise(hw, "residual", n, 3 * BF16, tag)]
    return ks


def block_backward(hw: Hardware, c: Config, tag: str) -> list[Kernel]:
    T, C, H = c.tokens, c.channels, c.heads
    hs, n = C // H, c.tokens * C
    return [
        elementwise(hw, "fcproj_dbias", n, BF16, tag),
        gemm(hw, "fcproj_dx", T, 4 * C, C, tag),
        gemm(hw, "fcproj_dw", C, 4 * C, T, tag),
        elementwise(hw, "gelu_backward", 4 * n, 3 * BF16, tag),
        elementwise(hw, "fc_dbias", 4 * n, BF16, tag),
        gemm(hw, "fc_dx", T, C, 4 * C, tag),
        gemm(hw, "fc_dw", 4 * C, C, T, tag),
        rows(hw, "layernorm2_backward", T, C, 3 * BF16, tag),
        elementwise(hw, "attproj_dbias", n, BF16, tag),
        gemm(hw, "attproj_dx", T, C, C, tag),
        gemm(hw, "attproj_dw", C, C, T, tag),
        elementwise(hw, "unpermute_backward", n, 2 * BF16, tag),
        gemm(hw, "att_dv", T, hs, T, tag, batch=H),
        gemm(hw, "att_datt", T, T, hs, tag, batch=H),
        elementwise(hw, "softmax_backward", H * T * T, 3 * BF16, tag),
        gemm(hw, "att_dq", T, hs, T, tag, batch=H),
        gemm(hw, "att_dk", T, hs, T, tag, batch=H),
        elementwise(hw, "permute_backward", 3 * n, 2 * BF16, tag),
        elementwise(hw, "qkv_dbias", 3 * n, BF16, tag),
        gemm(hw, "qkv_dx", T, C, 3 * C, tag),
        gemm(hw, "qkv_dw", 3 * C, C, T, tag),
        rows(hw, "layernorm1_backward", T, C, 3 * BF16, tag),
    ]


def head_forward(hw: Hardware, c: Config) -> list[Kernel]:
    T, C, V = c.tokens, c.channels, c.vocab
    return [rows(hw, "layernorm_final", T, C, 2 * BF16, "H"),
            gemm(hw, "lm_head", T, V, C, "H"),
            elementwise(hw, "fused_classifier", T * V, 2 * BF16, "H")]


def head_backward(hw: Hardware, c: Config) -> list[Kernel]:
    T, C, V = c.tokens, c.channels, c.vocab
    return [gemm(hw, "lm_head_dx", T, C, V, "D"),
            gemm(hw, "lm_head_dw", V, C, T, "D"),
            rows(hw, "layernorm_final_backward", T, C, 3 * BF16, "D")]


def encoder_forward(hw, c):
    return [elementwise(hw, "encoder", c.tokens * c.channels, 3 * BF16, "E")]


def encoder_backward(hw, c):
    return [elementwise(hw, "encoder_backward", c.tokens * c.channels, 4 * BF16, "E")]


def with_scale(hw: Hardware, scale: float) -> Hardware:
    return replace(hw, scale=scale)
