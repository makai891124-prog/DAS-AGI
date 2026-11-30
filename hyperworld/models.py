"""Sequence models for the HyperWorld benchmarks.

``HyperWorldSeq`` is the R+- -> H cascade of the paper (Prop. 2): a sign channel (exact +-1 in
the forward pass) beneath quaternion channels whose generator depends on (token, previous sign);
quaternion transitions are exact Lie exponentials composed by an associative parallel scan, and
the readout uses the sign-invariant quadratic features q q^T.  Baselines share the input/output
interface: a Mamba-3-style complex diagonal SSM and an LSTM.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import cuda as hwc
from .algebra import qconj, qexp, qidentity, qmul, quad_features, sign_ste
from .scan import make_affine_quat_mul, prefix_scan


def _shift_prev(x: torch.Tensor, first: torch.Tensor) -> torch.Tensor:
    """x_{t-1} along dim 1 with ``first`` at t = 0."""
    return torch.cat((first.expand(x.shape[0], 1, *x.shape[2:]), x[:, :-1]), dim=1)


class HyperWorldSeq(nn.Module):
    def __init__(
        self,
        d_in: int,
        n_classes: int,
        sign_channels: int = 1,
        quat_channels: int = 1,
        readout: str = "quad",
        reset: bool = False,
        init_scale: float = 1.0,
        backend: str = "torch",
        transition: str = "left",
    ):
        super().__init__()
        if readout not in ("quad", "raw", "both"):
            raise ValueError(readout)
        if backend not in ("torch", "cuda"):
            raise ValueError(backend)
        if transition not in ("left", "two_sided"):
            raise ValueError(transition)
        if transition == "two_sided" and reset:
            raise ValueError("the two-sided SO(4) transition has no keep/reset variant")
        self.backend = backend  # "cuda": fused scan / exp / feature kernels from hyperworld.cuda
        # "two_sided": x_t = p_t x_{t-1} conj(q_t) in SO(4) = (S3 x S3)/+-1, tracked as the two independent
        # left products P_t, Q_t (x_t = P_t conj(Q_t)); the 16 products P_i Q_j are the matrix entries of the element
        self.ns = 2 if transition == "two_sided" else 1
        self.ks, self.kq, self.readout, self.reset = sign_channels, quat_channels, readout, reset
        q_in = d_in * (1 + sign_channels)
        if sign_channels:
            self.sign_gen = nn.Linear(d_in, sign_channels)
            nn.init.normal_(self.sign_gen.weight, 0.0, 1.5)
            nn.init.zeros_(self.sign_gen.bias)
        self.quat_gen = nn.Linear(q_in, quat_channels * 3 * self.ns)
        nn.init.normal_(self.quat_gen.weight, 0.0, init_scale)
        nn.init.zeros_(self.quat_gen.bias)
        if reset:
            self.keep = nn.Linear(d_in, quat_channels)
            nn.init.zeros_(self.keep.weight)
            nn.init.constant_(self.keep.bias, 4.0)
            self.anchor = nn.Linear(d_in, quat_channels * 4)
        fq = {"quad": 10 if self.ns == 1 else 16, "raw": 4, "both": 14 if self.ns == 1 else 20}[readout]
        self.feat_dim = quat_channels * fq * (1 + sign_channels)
        self.head = nn.Linear(self.feat_dim, n_classes) if n_classes else None

    def states(self, u: torch.Tensor, mask: torch.Tensor):
        B, T, _ = u.shape
        live = mask[..., None]
        fast = self.backend == "cuda"
        if self.ks:
            sig = sign_ste(self.sign_gen(u))
            sig = torch.where(live, sig, torch.ones_like(sig))
            # the sign channel only holds +-1, so a parity count is exactly the group scan
            s = hwc.sign_cumprod(sig) if fast else prefix_scan(sig, lambda a, b: a * b)
            s_prev = _shift_prev(s, s.new_ones(1, 1, self.ks))
            inp = (u.unsqueeze(-1) * torch.cat((torch.ones_like(s_prev[..., :1]), s_prev), -1).unsqueeze(-2))
            inp = inp.flatten(2)
        else:
            s, inp = None, u
        g = self.quat_gen(inp).view(B, T, self.kq * self.ns, 3)
        if fast:
            a = hwc.qexp(g, mask, self.kq * self.ns)
        else:
            a = qexp(g)
            ident = qidentity((B, T, self.kq * self.ns), a.dtype, a.device)
            a = torch.where(live[..., None], a, ident)
        if not self.reset:
            q = hwc.prefix_product(a) if fast else prefix_scan(a, qmul)
        else:
            lam = torch.sigmoid(self.keep(u)).unsqueeze(-1)
            lam = torch.where(live[..., None], lam, torch.ones_like(lam))
            c = F.normalize(self.anchor(u).view(B, T, self.kq, 4), dim=-1)
            if fast:
                q = hwc.reset_scan(a, lam, c)
            else:
                ident = qidentity((B, T, self.kq), a.dtype, a.device)
                el = torch.cat((lam, a, (1 - lam) * c), dim=-1)
                # the initial state x_0 = 1 is folded in as an extra leading element
                x0 = torch.cat((torch.zeros_like(lam[:, :1]), ident[:, :1], ident[:, :1]), dim=-1)
                el = torch.cat((x0, el), dim=1)
                q = prefix_scan(el, make_affine_quat_mul(qmul))[:, 1:, ..., 5:9]
        if self.ns == 2:
            q = q.view(B, T, self.kq, 2, 4)
        return s, q

    def features(self, u: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        s, q = self.states(u, mask)
        if self.ns == 2:
            P, Q = q[..., 0, :], q[..., 1, :]
            q = qmul(P, qconj(Q))  # x_t = P_t conj(Q_t)
            quad = lambda _: (P.unsqueeze(-1) * Q.unsqueeze(-2)).flatten(-2)
        else:
            quad = hwc.quad_features if self.backend == "cuda" else quad_features
        if self.readout == "quad":
            f = quad(q)
        elif self.readout == "raw":
            f = q
        else:
            f = torch.cat((quad(q), q), -1)
        f = f.flatten(2)
        if self.ks:
            low = torch.cat((torch.ones_like(s[..., :1]), s), -1)
            f = (f.unsqueeze(-1) * low.unsqueeze(-2)).flatten(2)
        return f

    def forward(self, u: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(u, mask))


class ComplexDiagSSM(nn.Module):
    """Mamba-3-style complex diagonal recurrence with input-dependent rotation, decay and input term.

    h_t = exp(-softplus(a(u_t))) * exp(i theta(u_t)) * h_{t-1} + B(u_t),  computed by an affine scan.
    """

    def __init__(self, d_in: int, n_classes: int, channels: int = 64, hidden: int = 128, decay: bool = True):
        super().__init__()
        self.k, self.decay = channels, decay
        self.theta = nn.Linear(d_in, channels)
        nn.init.uniform_(self.theta.weight, 0, 2 * math.pi)
        self.rate = nn.Linear(d_in, channels)
        nn.init.zeros_(self.rate.weight)
        nn.init.constant_(self.rate.bias, -4.0)
        self.inp = nn.Linear(d_in, channels * 2)
        self.head = nn.Sequential(nn.Linear(channels * 2, hidden), nn.GELU(), nn.Linear(hidden, n_classes)) if n_classes else None
        self.feat_dim = channels * 2

    @staticmethod
    def _cmul(a, b):
        return torch.stack((a[..., 0] * b[..., 0] - a[..., 1] * b[..., 1], a[..., 0] * b[..., 1] + a[..., 1] * b[..., 0]), -1)

    def features(self, u, mask):
        live = mask[..., None, None]
        th = self.theta(u)
        r = torch.exp(-F.softplus(self.rate(u))) if self.decay else torch.ones_like(th)
        A = torch.stack((r * torch.cos(th), r * torch.sin(th)), -1)
        A = torch.where(live, A, torch.stack((torch.ones_like(th), torch.zeros_like(th)), -1))
        b = self.inp(u).view(*u.shape[:2], self.k, 2) * live

        def mul(second, first):
            A2, b2 = second[..., :2], second[..., 2:]
            A1, b1 = first[..., :2], first[..., 2:]
            return torch.cat((self._cmul(A2, A1), self._cmul(A2, b1) + b2), -1)

        h = prefix_scan(torch.cat((A, b), -1), mul)[..., 2:]
        return h.flatten(2)

    def forward(self, u, mask):
        return self.head(self.features(u, mask))


class LSTMSeq(nn.Module):
    def __init__(self, d_in: int, n_classes: int, hidden: int = 128):
        super().__init__()
        self.lstm = nn.LSTM(d_in, hidden, batch_first=True)
        self.head = nn.Linear(hidden, n_classes) if n_classes else None
        self.feat_dim = hidden

    def features(self, u, mask):
        return self.lstm(u)[0]

    def forward(self, u, mask):
        return self.head(self.features(u, mask))


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def build_group_model(kind: str, vocab: int, n_classes: int) -> nn.Module:
    if kind == "R+H":
        return HyperWorldSeq(vocab, n_classes, sign_channels=1, quat_channels=1)
    if kind == "H":
        return HyperWorldSeq(vocab, n_classes, sign_channels=0, quat_channels=1)
    if kind == "H-raw":
        return HyperWorldSeq(vocab, n_classes, sign_channels=0, quat_channels=1, readout="raw")
    if kind == "C64":
        return ComplexDiagSSM(vocab, n_classes, channels=64)
    if kind == "LSTM128":
        return LSTMSeq(vocab, n_classes, hidden=128)
    raise ValueError(kind)
