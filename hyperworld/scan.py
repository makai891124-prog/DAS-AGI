"""Associative prefix scans over the time axis (dim 1).

``order="left"`` computes P_t = a_t * a_{t-1} * ... * a_1 (token actions applied on the left,
world-frame convention); ``order="right"`` computes P_t = a_1 * ... * a_t (body-frame
increments).  Both use Hillis-Steele doubling: ceil(log2 T) rounds of one batched product, so
the depth is logarithmic while the result equals the sequential fold up to float rounding.
"""

from __future__ import annotations

from typing import Callable

import torch

Mul = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


def prefix_scan(a: torch.Tensor, mul: Mul, order: str = "left") -> torch.Tensor:
    if order not in ("left", "right"):
        raise ValueError("order must be 'left' or 'right'")
    T = a.shape[1]
    d = 1
    while d < T:
        later, earlier = a[:, d:], a[:, :-d]
        comb = mul(later, earlier) if order == "left" else mul(earlier, later)
        a = torch.cat((a[:, :d], comb), dim=1)
        d *= 2
    return a


def sequential_scan(a: torch.Tensor, mul: Mul, order: str = "left") -> torch.Tensor:
    outs = [a[:, 0]]
    for t in range(1, a.shape[1]):
        outs.append(mul(a[:, t], outs[-1]) if order == "left" else mul(outs[-1], a[:, t]))
    return torch.stack(outs, dim=1)


def chunked_scan(a: torch.Tensor, mul: Mul, order: str = "left", chunk: int = 256) -> torch.Tensor:
    """Parallel scan inside chunks, sequential carry across chunks (streaming / long sequences)."""
    out = []
    carry = None
    for s in range(0, a.shape[1], chunk):
        p = prefix_scan(a[:, s : s + chunk], mul, order)
        if carry is not None:
            c = carry.unsqueeze(1).expand_as(p)
            p = mul(p, c) if order == "left" else mul(c, p)
        out.append(p)
        carry = p[:, -1]
    return torch.cat(out, dim=1)


def make_affine_quat_mul(qmul: Mul) -> Mul:
    """Elements (lam, g, b) acting as h -> lam * g h + b (lam scalar, g unit quaternion, b quaternion).

    Composition "second after first": (lam2 lam1, g2 g1, lam2 g2 b1 + b2).  With lam = 0 the map is a
    constant (a Krohn-Rhodes reset); with lam = 1, b = 0 it is the exact group action.
    Packed layout on the last dim: [lam, g(4), b(4)] -> 9 numbers.
    """

    def mul(second: torch.Tensor, first: torch.Tensor) -> torch.Tensor:
        l2, g2, b2 = second[..., :1], second[..., 1:5], second[..., 5:9]
        l1 = first[..., :1]
        # g2 g1 and g2 b1 in one batched product
        gb = qmul(g2.unsqueeze(-2), first[..., 1:9].unflatten(-1, (2, 4)))
        return torch.cat((l2 * l1, gb[..., 0, :], l2 * gb[..., 1, :] + b2), dim=-1)

    return mul
