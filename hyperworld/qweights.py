"""Hypercomplex weight parameterisations for the dense layers of the HyperWorld models.

Three ways of constraining a real ``out x in`` matrix to quaternion / octonion structure, after the
quaternion-network and parameterised-hypercomplex-multiplication (PHM) literature:

``QLinear``    block (o, i) is the 4x4 left-multiplication matrix L(w_oi) of a learned quaternion, so
               ``y_o = sum_i w_oi x_i`` (Hamilton product).  1/4 of the dense parameters.  Because the
               Hamilton product is associative the layer commutes with right multiplication of every
               quaternion unit, ``Q(x r) = Q(x) r`` -- a built-in SU(2) equivariance (``right_equivariance_error``).
``PHMLinear``  W = sum_k S_k (x) A_k (Kronecker sum, n = 4), the learned-algebra generalisation: when the
               ``A_k`` are the Hamilton structure matrices it is exactly ``QLinear``; otherwise the
               multiplication rule itself is trained (``in*out/n + n^3`` parameters).
``OLinear``    the same with octonions (8x8 blocks L(w_oi), 1/8 of the dense parameters).  Octonion
               multiplication is not associative, so ``O(x r) != O(x) r``: the equivariance of the quaternion
               layer is *lost*, which is measured, not assumed.

``convert_linears`` swaps the matching ``nn.Linear`` layers of an existing model and leaves the
recurrent control path (generators, gates, anchors) and the vocabulary head dense.
"""

from __future__ import annotations

import math
import re

import torch
import torch.nn as nn
import torch.nn.functional as F

from .algebra import _LIDX, _LSGN, _const, qmul
from .octonion import lmat, omul

DEFAULT_SKIP = r"(^|\.)(head|gen|sign_gen|keep|anchor)$"


def hamilton_matrix(w: torch.Tensor) -> torch.Tensor:
    """(O, I, 4) quaternions -> (4O, 4I) real matrix whose (o, i) block is L(w_oi)."""
    O, I, _ = w.shape
    blocks = w[..., _const("lidx", _LIDX, w.device)] * _const("lsgn", _LSGN, w.device, w.dtype)  # (O, I, 4, 4)
    return blocks.permute(0, 2, 1, 3).reshape(4 * O, 4 * I)


def octonion_matrix(w: torch.Tensor) -> torch.Tensor:
    """(O, I, 8) octonions -> (8O, 8I) real matrix whose (o, i) block is L(w_oi)."""
    O, I, _ = w.shape
    return lmat(w).permute(0, 2, 1, 3).reshape(8 * O, 8 * I)


def _polar_init_(w: torch.Tensor, fan_in: int, fan_out: int) -> None:
    """Unit-direction polar initialisation (Parcollet et al.): w = |w| (cos t + u sin t), |w| Rayleigh.

    Scaled so the dense equivalent has the Glorot variance 2 / (fan_in + fan_out) per entry; the same
    recipe is used for octonions with a random unit pure direction u in R^7.
    """
    n = w.shape[-1]
    var = 2.0 / (fan_in + fan_out)
    scale = math.sqrt(n * var / 2.0)  # Rayleigh scale s with E|w|^2 = 2 s^2 = n * var
    with torch.no_grad():
        r = scale * torch.sqrt(-2.0 * torch.log(torch.rand(w.shape[:-1], device=w.device).clamp_min(1e-12)))
        theta = (torch.rand_like(r) * 2 - 1) * math.pi
        u = F.normalize(torch.randn(*w.shape[:-1], n - 1, device=w.device), dim=-1)
        w.copy_(torch.cat(((r * torch.cos(theta)).unsqueeze(-1), (r * torch.sin(theta)).unsqueeze(-1) * u), -1))


class _HyperLinear(nn.Module):
    n = 0

    def __init__(self, in_features: int, out_features: int, bias: bool = True, init: str = "polar"):
        super().__init__()
        if in_features % self.n or out_features % self.n:
            raise ValueError(f"{type(self).__name__} needs in/out divisible by {self.n}, got {in_features}x{out_features}")
        self.in_features, self.out_features = in_features, out_features
        self.weight = nn.Parameter(torch.empty(out_features // self.n, in_features // self.n, self.n))
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None
        if init == "polar":
            _polar_init_(self.weight, in_features, out_features)
        elif init == "glorot":
            bound = math.sqrt(6.0 / (in_features + out_features))
            nn.init.uniform_(self.weight, -bound, bound)
        else:
            raise ValueError(init)

    def dense_weight(self) -> torch.Tensor:
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.dense_weight(), self.bias)

    def extra_repr(self) -> str:
        return f"in={self.in_features}, out={self.out_features}, bias={self.bias is not None}"


class QLinear(_HyperLinear):
    n = 4

    def dense_weight(self):
        return hamilton_matrix(self.weight)


class OLinear(_HyperLinear):
    n = 8

    def dense_weight(self):
        return octonion_matrix(self.weight)


class PHMLinear(nn.Module):
    """Parameterised hypercomplex multiplication, W = sum_k S_k (x) A_k with n = 4 (see ``dense_weight``)."""

    def __init__(self, in_features: int, out_features: int, bias: bool = True, n: int = 4, algebra_init: str = "hamilton"):
        super().__init__()
        if in_features % n or out_features % n:
            raise ValueError(f"PHMLinear needs in/out divisible by {n}")
        self.in_features, self.out_features, self.n = in_features, out_features, n
        self.S = nn.Parameter(torch.empty(n, out_features // n, in_features // n))
        bound = math.sqrt(6.0 / (in_features + out_features))
        nn.init.uniform_(self.S, -bound, bound)
        if algebra_init == "hamilton" and n == 4:
            basis = torch.eye(4)
            A = torch.stack([hamilton_matrix(basis[k].view(1, 1, 4)) for k in range(4)])  # L(e_k)
        else:
            A = torch.randn(n, n, n) / math.sqrt(n)
        self.A = nn.Parameter(A)
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None

    def dense_weight(self):
        # sum_k kron(S_k, A_k): the algebra index is the inner one, so every group of n features is one
        # hypercomplex number exactly as in QLinear (a fixed permutation of the A (x) S layout of the PHM paper)
        W = torch.einsum("kab,koi->oaib", self.A, self.S)
        return W.reshape(self.out_features, self.in_features)

    def forward(self, x):
        return F.linear(x, self.dense_weight(), self.bias)

    def extra_repr(self) -> str:
        return f"in={self.in_features}, out={self.out_features}, n={self.n}"


MODES = {"dense": None, "qlinear": QLinear, "phm4": PHMLinear, "olinear": OLinear}


def convert_linears(model: nn.Module, mode: str, skip: str = DEFAULT_SKIP, init: str = "polar") -> dict:
    """Replace eligible ``nn.Linear`` layers in place; returns a small report (layer names, parameter counts)."""
    if mode not in MODES:
        raise ValueError(mode)
    before = sum(p.numel() for p in model.parameters())
    cls, done, kept = MODES[mode], [], []
    if cls is not None:
        pat = re.compile(skip)
        for name, mod in list(model.named_modules()):
            for cname, child in list(mod.named_children()):
                full = f"{name}.{cname}" if name else cname
                if not isinstance(child, nn.Linear) or pat.search(full):
                    continue
                n = 8 if mode == "olinear" else 4
                if child.in_features % n or child.out_features % n:
                    kept.append(full)
                    continue
                kw = {"init": init} if mode in ("qlinear", "olinear") else {}
                new = cls(child.in_features, child.out_features, bias=child.bias is not None, **kw)
                setattr(mod, cname, new)
                done.append(full)
    return {
        "mode": mode,
        "converted": done,
        "kept_dense": kept,
        "params_before": before,
        "params_after": sum(p.numel() for p in model.parameters()),
    }


def right_equivariance_error(layer: nn.Module, rng_seed: int = 0, batch: int = 32) -> float:
    """Relative error of Q(x r) vs Q(x) r for a random unit quaternion/octonion r acting on every block of x."""
    g = torch.Generator().manual_seed(rng_seed)
    n = 8 if isinstance(layer, OLinear) else 4
    x = torch.randn(batch, layer.in_features, generator=g)
    r = F.normalize(torch.randn(n, generator=g), dim=0)
    mul = omul if n == 8 else qmul

    def rmul(v):  # v (..., k*n) blocks, multiply each block on the right by r
        b = v.reshape(*v.shape[:-1], -1, n)
        return mul(b, r.expand_as(b)).reshape(v.shape)

    bias, layer.bias = layer.bias, None
    try:
        with torch.no_grad():
            a, b = layer(rmul(x)), rmul(layer(x))
    finally:
        layer.bias = bias
    return float((a - b).norm() / b.norm().clamp_min(1e-12))
