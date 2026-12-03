"""GPT-2-style MLP blocks with a hand-written backward pass.

One block (T tokens, C channels; weights stored as [out_features, in_features] like nn.Linear):

    u   = x @ W1.T        [T, 4C]   pre-activation        <- saved for backward
    h   = gelu(u)         [T, 4C]   activation            <- saved for backward
    out = x + h @ W2.T    [T, C]    residual output (the next block's input)

Backward, given dout = dL/dout [T, C]:

    dW2 = dout.T @ h              [C, 4C]
    dh  = dout @ W2               [T, 4C]
    du  = dh * gelu'(u)           [T, 4C]   (elementwise)
    dW1 = du.T @ x                [4C, C]
    dx  = du @ W1 + dout          [T, C]    (+ dout: gradient flowing through the residual)

So backward of block l needs x_l (its input), u_l and h_l. Checkpointing keeps x_l (small, [T, C])
and discards u_l and h_l (each [T, 4C], 8x larger together). It recomputes them from x_l when
needed. Recomputing never needs the final projection, so `block_state` stops after GELU (the same
"early stop" as experiment 02).
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

INV_SQRT2 = 1.0 / math.sqrt(2.0)
INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)


def init_params(layers: int, width: int, seed: int = 0, dtype=torch.float32) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Random (W1 [4C, C], W2 [C, 4C]) per block. Scaled so activations stay O(1) through depth."""
    g = torch.Generator().manual_seed(seed)
    params = []
    for _ in range(layers):
        w1 = torch.randn(4 * width, width, generator=g, dtype=torch.float64) / math.sqrt(width)
        w2 = torch.randn(width, 4 * width, generator=g, dtype=torch.float64) / math.sqrt(4 * width * layers)
        params.append((w1.to(dtype), w2.to(dtype)))
    return params


def gelu_grad(u: torch.Tensor) -> torch.Tensor:
    """d/du [u * Phi(u)] = Phi(u) + u * phi(u), for exact (erf) GELU, F.gelu's default."""
    cdf = 0.5 * (1.0 + torch.erf(u * INV_SQRT2))
    pdf = torch.exp(-0.5 * u * u) * INV_SQRT_2PI
    return cdf + u * pdf


def block_state(x: torch.Tensor, w1: torch.Tensor, u_out: torch.Tensor, h_out: torch.Tensor) -> None:
    """Compute the saved intermediates u, h of one block into preallocated buffers."""
    torch.matmul(x, w1.t(), out=u_out)
    h_out.copy_(F.gelu(u_out))


def block_output(x: torch.Tensor, h: torch.Tensor, w2: torch.Tensor, out: torch.Tensor) -> None:
    """out = x + h @ W2.T  (addmm computes beta*input + alpha*(m1 @ m2) in one call)."""
    torch.addmm(x, h, w2.t(), out=out)


def block_backward(dout: torch.Tensor, x: torch.Tensor, u: torch.Tensor, h: torch.Tensor,
                   w1: torch.Tensor, w2: torch.Tensor, dw1: torch.Tensor, dw2: torch.Tensor) -> None:
    """Write dW1, dW2 (overwriting, not accumulating) and replace `dout` in place with dx."""
    torch.matmul(dout.t(), h, out=dw2)
    du = torch.ops.aten.gelu_backward(dout @ w2, u)  # = (dout @ W2) * gelu_grad(u), one fused kernel
    torch.matmul(du.t(), x, out=dw1)
    dout.add_(du @ w1)  # dx = dout + du @ W1, written into the same buffer


def loss_and_grad(y: torch.Tensor, dy_out: torch.Tensor) -> torch.Tensor:
    """L = 0.5 * mean(y^2); dL/dy = y / numel. Returns L as a 0-d tensor."""
    dy_out.copy_(y).div_(y.numel())
    return 0.5 * (y * y).mean()


def autograd_reference(params, inp: torch.Tensor):
    """Independent check: the same network written with ordinary torch ops and torch.autograd."""
    leaves = [(w1.clone().requires_grad_(), w2.clone().requires_grad_()) for w1, w2 in params]
    x = inp
    for w1, w2 in leaves:
        x = x + F.gelu(x @ w1.t()) @ w2.t()
    loss = 0.5 * (x * x).mean()
    loss.backward()
    return loss.detach(), [(w1.grad, w2.grad) for w1, w2 in leaves]
