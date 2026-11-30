"""Byte-level streaming models for the M0-M6 ablation (benchmark 3).

The base model M0 is a small CPU-scale analogue of H2Q-MicroStream (f5be546, MIT):
  * a causal local mixer (depthwise conv; stands in for MicroStream's Mahler difference layer),
  * STA-style binary attention: sign codes against fixed random addressing planes, Hamming
    similarity (computed as a +-1 inner product, which equals K - 2*Hamming exactly, i.e. the
    packbits/popcount kernel without the bit packing), causal softmax routing, Rank-8 value and
    output projections; the sign uses a straight-through estimator so the inputs still receive
    gradient (upstream evolves the planes without gradient instead),
  * a GELU MLP.
Optional pieces switched on by the variant:
  * ``ungs``  -- MicroStream's UNGS block (N(h) = -h + Rank8(h), fuse([h, N, h*N]), LayerNorm,
    closure/encapsulation/self-ref auxiliary losses with upstream weights 0.05/0.03/0.02),
    applied once after the embedding as upstream does;
  * ``mixer`` -- one recurrent channel group per layer: ``complex`` (Mamba-3-style complex
    diagonal with input-dependent decay and rotation), ``H`` (exact quaternion Lie exponential +
    parallel scan + q q^T readout), ``RH`` (sign channel below H, HyperSSM cascade), and
    ``RH-reset`` (RH with a learned Krohn-Rhodes keep/reset gate on both the sign and the
    quaternion state, computed by the affine associative scan), and ``RH-hardreset`` (the same
    gate binarised to {0, 1} in the forward pass with a straight-through sigmoid gradient, so the
    state stays exactly on the unit sphere between resets), and ``RH-oraclereset`` (an upper-bound
    diagnostic, not a deployable model: keep = 0 exactly at the delimiter byte '#' and 1 elsewhere).
    A ``-local`` suffix feeds the generator, sign, gate and anchor with the raw byte embedding instead
    of the contextualised residual stream, so the transition is a function of the current symbol only
    (h_t = rho(x_t) h_{t-1}, the representation condition of HyperSSM's Definition 1).
"""

from __future__ import annotations

import functools
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import cuda as hwc
from .algebra import qexp, qidentity, qmul_mat, quad_features, sign_ste
from .scan import make_affine_quat_mul, prefix_scan

VARIANTS = {
    "M0": dict(ungs=False, mixer=None),
    "M1": dict(ungs=True, mixer=None),
    "M2": dict(ungs=False, mixer="complex"),
    "M3": dict(ungs=False, mixer="H"),
    "M4": dict(ungs=False, mixer="RH"),
    "M5": dict(ungs=False, mixer="RH-reset"),
    "M5h": dict(ungs=False, mixer="RH-hardreset"),
    "M5o": dict(ungs=False, mixer="RH-oraclereset"),
    "M5L": dict(ungs=False, mixer="RH-reset-local"),
    "M5Lo": dict(ungs=False, mixer="RH-oraclereset-local"),
    "M6": dict(ungs=True, mixer="RH-reset"),
    "M5L-pure": dict(ungs=False, mixer="RH-reset-local", pure=True),
    "M5Lo-pure": dict(ungs=False, mixer="RH-oraclereset-local", pure=True),
}
VARIANT_DESC = {
    "M0": "STA baseline (local mixer + binary Hamming attention + Rank-8 + MLP)",
    "M1": "M0 + UNGS (fixed LR, de-confounded)",
    "M2": "M0 + complex diagonal SSM (Mamba-3-style)",
    "M3": "M0 + H (quaternion Lie-exp scan, qq^T)",
    "M4": "M0 + R+-->H cascade",
    "M5": "M4 + keep/reset gate (affine scan)",
    "M5h": "M5 with the gate binarised (straight-through hard reset)",
    "M5o": "M5 with an oracle reset at '#' (upper bound for the reset-word stream)",
    "M5L": "M5 with token-local generator/gate/anchor (transition depends on the current byte only)",
    "M5Lo": "M5L with an oracle reset at '#'",
    "M6": "M5 + UNGS (full HyperWorld)",
    "M5L-pure": "M5L without the causal conv and STA attention (the scan is the only sequence path)",
    "M5Lo-pure": "M5Lo without the causal conv and STA attention",
}


class Rank8(nn.Module):
    def __init__(self, dim: int, rank: int = 8):
        super().__init__()
        self.a = nn.Linear(dim, rank, bias=False)
        self.b = nn.Linear(rank, dim, bias=False)

    def forward(self, x):
        return self.b(self.a(x))


class CausalLocal(nn.Module):
    def __init__(self, dim: int, k: int = 4):
        super().__init__()
        self.k = k
        self.conv = nn.Conv1d(dim, dim, k, groups=dim)
        self.out = nn.Linear(dim, dim)

    def forward(self, x):
        y = F.pad(x.transpose(1, 2), (self.k - 1, 0))
        return self.out(F.gelu(self.conv(y).transpose(1, 2)))


class BinarySTA(nn.Module):
    def __init__(self, dim: int, planes: int = 64):
        super().__init__()
        self.register_buffer("planes", F.normalize(torch.randn(planes, dim), dim=-1))
        self.temp = nn.Parameter(torch.tensor(4.0))
        self.v = Rank8(dim)
        self.o = Rank8(dim)

    def forward(self, x):
        T = x.shape[1]
        code = sign_ste(x @ self.planes.t())
        sim = code @ code.transpose(1, 2) / code.shape[-1]  # = 1 - 2 * Hamming / K
        mask = torch.ones(T, T, dtype=torch.bool, device=x.device).triu(1)
        w = torch.softmax((self.temp * sim).masked_fill(mask, float("-inf")), dim=-1)
        return self.o(w @ self.v(x))


class UNGS(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.neg = Rank8(dim)
        self.fuse = nn.Linear(3 * dim, dim)
        self.rec = nn.Linear(dim, dim)
        self.mem_proj = nn.Linear(dim, dim)
        self.memory = nn.Parameter(torch.zeros(dim))
        self.norm = nn.LayerNorm(dim)
        for lin in (self.fuse, self.rec, self.mem_proj):
            nn.init.normal_(lin.weight, std=0.02)
            nn.init.zeros_(lin.bias)

    def forward(self, h):
        n1 = -h + self.neg(h)
        enc = self.fuse(torch.cat((h, n1, h * n1), -1))
        mem = self.mem_proj(self.memory).view(1, 1, -1)
        out = self.norm(h + enc + mem)
        n2 = -n1 + self.neg(n1)
        aux = (
            0.05 * F.mse_loss(n2, -h)
            + 0.03 * F.mse_loss(self.rec(enc), h)
            + 0.02 * F.mse_loss(out.mean((0, 1)), mem.view(-1))
        )
        return out, aux


def _affine_scalar_mul(second, first):
    # elements (lam, b): s -> lam * s + b ; real or complex
    l2, b2 = second[..., 0], second[..., 1]
    l1, b1 = first[..., 0], first[..., 1]
    return torch.stack((l2 * l1, l2 * b1 + b2), -1)


class ComplexMixer(nn.Module):
    def __init__(self, dim: int, channels: int = 32):
        super().__init__()
        self.c = channels
        self.decay = nn.Linear(dim, channels)
        self.theta = nn.Linear(dim, channels)
        self.inp = nn.Linear(dim, 2 * channels)
        self.out = nn.Linear(2 * channels, dim)
        nn.init.constant_(self.decay.bias, -2.0)

    def forward(self, x):
        lam = torch.exp(-F.softplus(self.decay(x)) + 1j * self.theta(x))
        b = torch.view_as_complex(self.inp(x).view(*x.shape[:2], self.c, 2).contiguous())
        h = prefix_scan(torch.stack((lam, b), -1), _affine_scalar_mul)[..., 1]
        return self.out(torch.cat((h.real, h.imag), -1))


class QuatMixer(nn.Module):
    """H, R+- -> H, or R+- -> H with keep/reset, all via exact Lie exponentials and associative scans."""

    def __init__(self, dim: int, kind: str, quat: int = 8, signs: int = 1, backend: str = "torch"):
        super().__init__()
        if backend not in ("torch", "cuda"):
            raise ValueError(backend)
        self.backend = backend
        self.token_local = kind.endswith("-local")
        kind = kind.removesuffix("-local")
        self.hard = kind == "RH-hardreset"
        self.oracle = kind == "RH-oraclereset"
        kind = "RH-reset" if self.hard or self.oracle else kind
        self.kind, self.kq = kind, quat
        self.ks = signs if kind in ("RH", "RH-reset") else 0
        if self.ks:
            self.sign_gen = nn.Linear(dim, self.ks)
        self.gen = nn.Linear(dim * (1 + self.ks), 3 * quat)
        if kind == "RH-reset":
            self.keep = nn.Linear(dim, quat + self.ks)
            nn.init.zeros_(self.keep.weight)
            nn.init.constant_(self.keep.bias, 4.0)
            self.anchor = nn.Linear(dim, 4 * quat)
        self.out = nn.Linear(10 * quat * (1 + self.ks), dim)

    def forward(self, x, delim=None, tok=None):
        B, T, _ = x.shape
        fast = self.backend == "cuda"
        if self.token_local:
            x = tok
        reset = self.kind == "RH-reset"
        if reset and self.oracle:
            keep = (~delim).to(x.dtype).unsqueeze(-1).expand(B, T, self.kq + self.ks)
        elif reset:
            keep = torch.sigmoid(self.keep(x))
            if self.hard:  # Krohn-Rhodes flip-flop: keep in {0, 1} forward, sigmoid gradient backward
                keep = keep + ((keep > 0.5).to(keep.dtype) - keep).detach()
        if reset:
            keep_q, keep_s = keep[..., : self.kq], keep[..., self.kq :]
        if self.ks:
            sig = sign_ste(self.sign_gen(x))
            if reset:
                # s_t = keep * sig * s_{t-1} + (1 - keep) * (+1)
                if fast:
                    s = hwc.scalar_affine_scan(keep_s * sig, 1 - keep_s)
                else:
                    el = torch.stack((keep_s * sig, 1 - keep_s), -1)
                    x0 = torch.stack((torch.zeros_like(sig[:, :1]), torch.ones_like(sig[:, :1])), -1)
                    s = prefix_scan(torch.cat((x0, el), 1), _affine_scalar_mul)[:, 1:, ..., 1]
            else:
                s = hwc.sign_cumprod(sig) if fast else prefix_scan(sig, lambda a, b: a * b)
            s_prev = torch.cat((torch.ones_like(s[:, :1]), s[:, :-1]), 1)
            low = torch.cat((torch.ones_like(s_prev[..., :1]), s_prev), -1)
            inp = (x.unsqueeze(-1) * low.unsqueeze(-2)).flatten(2)
        else:
            inp = x
        a = (hwc.qexp if fast else qexp)(self.gen(inp).view(B, T, self.kq, 3))
        if reset:
            lam = keep_q.unsqueeze(-1)
            anchor = F.normalize(self.anchor(x).view(B, T, self.kq, 4), dim=-1)
            if fast:
                q = hwc.reset_scan(a, lam, anchor)
            else:
                el = torch.cat((lam, a, (1 - lam) * anchor), -1)
                ident = qidentity((B, 1, self.kq), a.dtype, a.device)
                x0 = torch.cat((torch.zeros_like(lam[:, :1]), ident, ident), -1)
                q = prefix_scan(torch.cat((x0, el), 1), make_affine_quat_mul(qmul_mat))[:, 1:, ..., 5:9]
        else:
            q = hwc.prefix_product(a) if fast else prefix_scan(a, qmul_mat)
        f = (hwc.quad_features if fast else quad_features)(q).flatten(2)
        if self.ks:
            low = torch.cat((torch.ones_like(s[..., :1]), s), -1)
            f = (f.unsqueeze(-1) * low.unsqueeze(-2)).flatten(2)
        return self.out(f)


class Layer(nn.Module):
    def __init__(self, dim: int, mixer: str | None, planes: int, pure: bool = False, backend: str = "torch"):
        super().__init__()
        self.pure = pure
        if not pure:  # pure: no conv / attention, so the recurrent mixer is the only path across time
            self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.n3 = nn.LayerNorm(dim)
        if not pure:
            self.local = CausalLocal(dim)
            self.sta = BinarySTA(dim, planes)
        self.mlp = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))
        self.mixer = None
        if mixer == "complex":
            self.mixer = ComplexMixer(dim)
        elif mixer is not None:
            self.mixer = QuatMixer(dim, mixer, backend=backend)
        if self.mixer is not None:
            self.nm = nn.LayerNorm(dim)

    def forward(self, x, **ctx):
        if not self.pure:
            x = x + self.local(self.n1(x))
            x = x + self.sta(self.n2(x))
        if self.mixer is not None:
            x = x + self.mixer(self.nm(x), **ctx)
        return x + self.mlp(self.n3(x))


class ByteLM(nn.Module):
    def __init__(self, variant: str, dim: int = 64, layers: int = 2, planes: int = 64, backend: str = "torch"):
        super().__init__()
        cfg = VARIANTS[variant]
        self.emb = nn.Embedding(256, dim)
        self.ungs = UNGS(dim) if cfg["ungs"] else None
        self.layers = nn.ModuleList(
            Layer(dim, cfg["mixer"], planes, cfg.get("pure", False), backend) for _ in range(layers)
        )
        mixer = cfg["mixer"] or ""
        self.oracle = mixer.startswith("RH-oraclereset")
        self.token_local = mixer.endswith("-local")
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, 256)

    def forward(self, idx):
        h = self.emb(idx)
        aux = h.new_zeros(())
        if self.ungs is not None:
            h, aux = self.ungs(h)
        ctx = {}
        if self.oracle:
            ctx["delim"] = idx == ord("#")
        if self.token_local:
            ctx["tok"] = self.emb(idx)
        for layer in self.layers:
            h = layer(h, **ctx)
        return self.head(self.norm(h)), aux


# ---------------------------------------------------------------- code-trace task (S5 in Python)

VARS = "abcde"
HEADER = "a,b,c,d,e=0,1,2,3,4\n"


def make_program(rng, n_stmt: int) -> tuple[str, list[tuple[int, int]]]:
    """A valid Python program of ``n_stmt`` swap statements, each followed by a true assert.

    Returns the text and (byte offset of the asserted digit, digit) pairs.  The value state is a
    permutation of {0..4}; transpositions are odd, so tracking it needs S5 (sign + A5 part).
    """
    vals = list(range(5))
    text, answers = HEADER, []
    for _ in range(n_stmt):
        x, y = rng.choice(5, 2, replace=False)
        z = int(rng.integers(5))
        vals[x], vals[y] = vals[y], vals[x]
        line = f"{VARS[x]},{VARS[y]}={VARS[y]},{VARS[x]};assert {VARS[z]}=="
        answers.append((len(text) + len(line), vals[z]))
        text += line + f"{vals[z]}\n"
    return text, answers


def program_stream(rng, n_bytes: int, lo: int = 2, hi: int = 12, maker=None) -> tuple[bytes, torch.Tensor]:
    """Concatenated programs (or other ``maker`` segments); returns bytes and a mask of answer bytes."""
    maker = maker or make_program
    parts, mask_pos, total = [], [], 0
    while total < n_bytes:
        t, ans = maker(rng, int(rng.integers(lo, hi + 1)))
        mask_pos.extend(total + p for p, _ in ans)
        parts.append(t)
        total += len(t)
    data = "".join(parts).encode()
    mask = torch.zeros(len(data), dtype=torch.bool)
    mask[torch.tensor(mask_pos)] = True
    return data, mask


def exec_check(text: str) -> None:
    """Every generated program must actually run (all asserts hold)."""
    exec(compile(text, "<trace>", "exec"), {})


# ---------------------------------------------------------------- reset word stream (S5 acting on 5 points)

LETTERS = "abcdefgh"


@functools.lru_cache(maxsize=None)
def _group_table(group: str):
    from .tasks import parse_task

    return parse_task(group)


def make_perm_segment(rng, n_letters: int, group: str = "S5_8") -> tuple[str, list[tuple[int, int]]]:
    """``#`` + generator letters + ``=`` + sigma(0) + newline, sigma = g_L ... g_1 (left action).

    Tracking the image of one point is a 5-state automaton whose transition group is S5 itself
    (non-solvable), so this isolates byte-level state tracking *with resets at '#'* from the
    parsing and query-routing difficulties of the code trace.
    """
    wp = _group_table(group)
    cur = wp.identity
    ks = rng.integers(0, len(wp.gens), n_letters)
    for k in ks:
        cur = wp.mul[wp.gens[k], cur]
    body = "#" + "".join(LETTERS[k] for k in ks) + "="
    return body + f"{wp.elems[cur][0]}\n", [(len(body), int(wp.elems[cur][0]))]
