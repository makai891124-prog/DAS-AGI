"""Differentiable logic gate networks (Petersen et al. 2022/2024) with hard collapse to ``.btec``.

Training relaxes each gate to a softmax mixture over the 16 two-input Boolean
functions, written in multilinear form ``k0 + k1*a + k2*b + k3*a*b``.  Export
takes the argmax function of every gate (100% hard collapse) and emits fixed
64-bit frames; ``hard=True`` in ``forward`` is the exact Boolean model.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import btecfmt

# f(a, b) = k0 + k1 a + k2 b + k3 ab for the 16 Boolean functions of two inputs.
GATES = [
    ("FALSE", (0, 0, 0, 0)), ("AND", (0, 0, 0, 1)), ("A_AND_NOT_B", (0, 1, 0, -1)), ("A", (0, 1, 0, 0)),
    ("NOT_A_AND_B", (0, 0, 1, -1)), ("B", (0, 0, 1, 0)), ("XOR", (0, 1, 1, -2)), ("OR", (0, 1, 1, -1)),
    ("NOR", (1, -1, -1, 1)), ("XNOR", (1, -1, -1, 2)), ("NOT_B", (1, 0, -1, 0)), ("A_OR_NOT_B", (1, 0, -1, 1)),
    ("NOT_A", (1, -1, 0, 0)), ("NOT_A_OR_B", (1, -1, 0, 1)), ("NAND", (1, 0, 0, -1)), ("TRUE", (1, 0, 0, 0)),
]
COEF = torch.tensor([g[1] for g in GATES], dtype=torch.float32)
PASS_A = 3


def lut8(gate: int) -> int:
    """LUT8 (index a | b<<1 | c<<2) of a two-input gate; independent of c."""
    k = GATES[gate][1]
    lut4 = sum(((k[0] + k[1] * a + k[2] * b + k[3] * a * b) & 1) << (a | b << 1) for a in (0, 1) for b in (0, 1))
    return lut4 | lut4 << 4


LUT8 = np.array([lut8(i) for i in range(16)], dtype=np.int64)


NOISE = {"gumbel": 0.0}  # training-only Gumbel scale on gate logits (set by BTECNet.train)


def _coef(w: torch.Tensor, hard: bool) -> torch.Tensor:
    c = COEF.to(w.device)
    if hard:
        return c[w.argmax(-1)]
    if NOISE["gumbel"]:
        u = torch.rand_like(w).clamp_(1e-6, 1 - 1e-6)
        w = w - NOISE["gumbel"] * torch.log(-torch.log(u))
    return torch.softmax(w, -1) @ c


def _gate(k, a, b):
    return k[..., 0] + k[..., 1] * a + k[..., 2] * b + k[..., 3] * a * b


def _init(shape, gen, residual_z):
    w = torch.randn(*shape, 16, generator=gen)
    if residual_z:
        w[..., PASS_A] += residual_z
    return nn.Parameter(w)


def _pairs(n_in: int, n_out: int, gen) -> tuple[torch.Tensor, torch.Tensor]:
    c = torch.randperm(2 * n_out, generator=gen) % n_in
    c = torch.randperm(n_in, generator=gen)[c].reshape(2, n_out)
    return c[0].clone(), c[1].clone()


class LogicFC(nn.Module):
    def __init__(self, n_in, n_out, gen, residual_z=0.0):
        super().__init__()
        a, b = _pairs(n_in, n_out, gen)
        self.register_buffer("a", a)
        self.register_buffer("b", b)
        self.w = _init((n_out,), gen, residual_z)

    def forward(self, x, hard=False):
        k = _coef(self.w, hard)
        return _gate(k, x[:, self.a], x[:, self.b])


class LogicConvTree(nn.Module):
    """Weight-shared logic tree kernels over (planes x field) receptive fields."""

    def __init__(self, in_planes, kernels, depth, field, gen, residual_z=0.0):
        super().__init__()
        if field > 64:
            raise ValueError("receptive field must fit the 6-bit shift")
        n_leaf, cand = 2 ** depth, in_planes * field
        rows = [torch.randperm(cand, generator=gen)[:n_leaf] if cand >= n_leaf
                else torch.randint(cand, (n_leaf,), generator=gen) for _ in range(kernels)]
        leaves = torch.stack(rows)
        self.register_buffer("leaf_plane", leaves % in_planes)
        self.register_buffer("leaf_shift", leaves // in_planes)
        self.kernels, self.depth, self.field = kernels, depth, field
        self.ws = nn.ParameterList([_init((kernels, 2 ** (depth - 1 - l)), gen, residual_z if l else 0.0)
                                    for l in range(depth)])

    def forward(self, x, hard=False):  # (B, P, L) -> (B, K, L)
        u = F.pad(x, (0, self.field - 1)).unfold(2, self.field, 1)  # (B, P, L, field)
        h = u[:, self.leaf_plane, :, self.leaf_shift]                 # (K, n_leaf, B, L)
        for w in self.ws:
            k = _coef(w, hard)[:, :, None, None, :]
            h = _gate(k, h[:, 0::2], h[:, 1::2])
        return h[:, 0].permute(1, 0, 2)


class BTECNet(nn.Module):
    """conv-tree layers -> OR pooling -> FC logic layers -> GroupSum (or FC only)."""

    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = dict(cfg)
        gen = torch.Generator().manual_seed(int(cfg.get("seed", 0)))
        rz = float(cfg.get("residual_z", 0.0))
        self.planes = int(cfg.get("planes", 0))
        self.convs = nn.ModuleList()
        width = self.planes
        for spec in cfg.get("conv", []):
            self.convs.append(LogicConvTree(width, spec["kernels"], spec["depth"], spec["field"], gen, rz))
            width = spec["kernels"]
        if self.planes:
            pool = cfg["pool"]
            self.windows = [(s, pool["window"]) for s in range(0, btecfmt.POSITIONS - pool["window"] + 1,
                                                                pool["stride"])]
            n_in = width * len(self.windows)
        else:
            self.windows = []
            n_in = int(cfg["scalar_inputs"])
        self.fcs = nn.ModuleList()
        for n_out in cfg["fc"]:
            self.fcs.append(LogicFC(n_in, n_out, gen, rz if self.fcs else float(cfg.get("residual_first", 0.0))))
            n_in = n_out
        self.classes = int(cfg["classes"])
        if n_in % self.classes:
            raise ValueError("last FC width must be a multiple of classes")
        self.group = n_in // self.classes
        self.tau = float(cfg.get("tau", max(1.0, self.group / 20)))

    def bits_to_input(self, bits: torch.Tensor) -> torch.Tensor:
        """(B, input_bits) uint8 -> float model input (planes de-interleaved for conv models)."""
        x = bits.float()
        if self.planes:
            return x[:, : btecfmt.POSITIONS * self.planes].reshape(-1, btecfmt.POSITIONS, self.planes).transpose(1, 2)
        return x[:, : self.cfg["scalar_inputs"]]

    def counts(self, x, hard=False):
        if self.planes:
            for conv in self.convs:
                x = conv(x, hard)
            stride = self.cfg["pool"]["stride"]
            x = F.max_pool1d(x, self.cfg["pool"]["window"], stride)[:, :, : len(self.windows)].flatten(1)
        for fc in self.fcs:
            x = fc(x, hard)
        return x.view(x.shape[0], self.classes, self.group).sum(-1)

    def forward(self, x, hard=False):
        NOISE["gumbel"] = float(self.cfg.get("gumbel", 0.0)) if self.training and not hard else 0.0
        try:
            return self.counts(x, hard) / self.tau
        finally:
            NOISE["gumbel"] = 0.0

    @torch.no_grad()
    def gate_histogram(self) -> dict:
        ids = [w.argmax(-1).flatten().cpu() for conv in self.convs for w in conv.ws]
        ids += [fc.w.argmax(-1).cpu() for fc in self.fcs]
        h = torch.bincount(torch.cat(ids), minlength=16).tolist()
        return {GATES[i][0]: h[i] for i in range(16) if h[i]}

    @torch.no_grad()
    def to_program(self, schema: str = "", input_bits: int | None = None) -> btecfmt.Program:
        """Hard argmax collapse -> canonical ``.btec`` v2 program."""
        vec, pool, scal = [], [], []
        plane_ids = list(range(self.planes))
        next_vec = self.planes
        for conv in self.convs:
            lp, ls = conv.leaf_plane.cpu().numpy(), conv.leaf_shift.cpu().numpy()
            prev = None
            for level, w in enumerate(conv.ws):
                g = w.argmax(-1).cpu().numpy()  # (K, n)
                cur = np.zeros(g.shape, dtype=np.int64)
                for k in range(conv.kernels):
                    for j in range(g.shape[1]):
                        if level == 0:
                            a = (plane_ids[lp[k, 2 * j]], int(ls[k, 2 * j]))
                            b = (plane_ids[lp[k, 2 * j + 1]], int(ls[k, 2 * j + 1]))
                        else:
                            a, b = (int(prev[k, 2 * j]), 0), (int(prev[k, 2 * j + 1]), 0)
                        vec.append((LUT8[g[k, j]], a[0], a[1], b[0], b[1], a[0], a[1]))
                        cur[k, j] = next_vec
                        next_vec += 1
                prev = cur
            plane_ids = [int(i) for i in prev[:, 0]]
        for k in plane_ids if self.planes else []:
            for start, length in self.windows:
                pool.append((k, start, length))
        scalar_inputs = 0 if self.planes else int(self.cfg["scalar_inputs"])
        base = scalar_inputs + len(pool)
        prev_base = 0 if not self.planes else scalar_inputs
        for fc in self.fcs:
            g = fc.w.argmax(-1).cpu().numpy()
            a, b = fc.a.cpu().numpy(), fc.b.cpu().numpy()
            for j in range(len(g)):
                scal.append((LUT8[g[j]], prev_base + a[j], prev_base + b[j], prev_base + a[j]))
            prev_base, base = base, base + len(g)
        bits = int(input_bits or (self.planes * btecfmt.POSITIONS if self.planes else scalar_inputs))
        return btecfmt.Program(bits, self.classes, self.group, self.planes, scalar_inputs, 2, schema,
                               np.array(vec, np.int64).reshape(-1, 7), np.array(pool, np.int64).reshape(-1, 3),
                               np.array(scal, np.int64).reshape(-1, 4)).validate()
