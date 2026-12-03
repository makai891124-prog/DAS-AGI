"""Reference + reformulated H2Q core in PyTorch (CPU/GPU), parameter-compatible with H2Q-Transformer main.py.

Source of the architecture: https://github.com/makai891124-prog/H2Q-Transformer (MIT).  Names of parameters follow the
original so that its ``state_dict`` loads here (``load_original_state``).

What is switchable (each switch isolates one property found when reading/measuring the original):

  linear    'einsum'  the original dataflow: two einsums with an (R, N, S, f) intermediate
            'dense'   exactly the same function, W = sum_r H_r (x) B_r is materialised once per call and applied by one
                      GEMM (q, k, v fused into one GEMM in the attention)
  structure 'hamilton' H_r is the real 4s x 4s representation of an s x s quaternion matrix (original)
            'free'     H_r is an unconstrained 4s x 4s matrix (same shape, no quaternion structure)
            'dense'    plain nn.Linear weights (no Kronecker structure at all)
  layout    'orig'     the original reshape(B,H,T,-1) of a (B,T,H,.) tensor *without a transpose* (see
                       ``run_h2q_probe_receptive.py``: tokens only see their own T/H-token block)
            'heads'    the intended head split (transpose)
  gate      'adjacent' normalise adjacent 4-tuples (original); 'component' normalise the 4 Hamilton component blocks the
            linear layer actually produces; 'none'
  shared_bank  one structure bank (the A factors) for the whole network (original) or one per layer
"""
from __future__ import annotations

import dataclasses
import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as ckpt


@dataclasses.dataclass
class H2QConfig:
    vocab: int = 256
    dim: int = 768
    factor: int = 32
    rank: int = 8
    depth: int = 12
    seq_len: int = 128
    heads: int = 8
    dropout: float = 0.1
    axiom_lambda: float = 0.1
    linear: str = "dense"
    structure: str = "hamilton"
    layout: str = "orig"
    gate: str = "adjacent"
    shared_bank: bool = True
    sdpa: bool = True
    checkpoint: bool = False
    # ---- cell-network extensions (defaults reproduce the original model exactly)
    mixer: str = "attn"  # 'attn' | 'qscan' (quaternion scan replaces attention) | 'both' (attention + scan) | 'hscan' (Householder scan) | 'qhscan' (both scans)
    scan_quats: int = 8  # quaternion channels of the scan (channels of the Householder scan for 'hscan')
    house_k: int = 4  # Householder reflections per token and channel ('hscan' / 'qhscan')
    house_gate: str = "ste"  # 'ste': each reflection is switched on/off per token (hard 0/2 forward, sigmoid gradient), so a token can have odd parity; 'none': always K reflections (determinant +1)
    scan_backend: str = "torch"  # 'torch' associative scan | 'cuda' extension
    pos: bool = True  # learned position embedding (False: position-free, needed for length extrapolation)
    out_vocab: int | None = None  # head width when it differs from the token vocabulary
    rounds: int = 1  # weight-tied propagation rounds: the layer stack is applied `rounds` times

    @property
    def half(self) -> int:
        return self.dim // 2

    @property
    def sub_blocks(self) -> int:
        return self.half // self.factor // 4

    def check(self):
        assert self.dim % 2 == 0 and self.half % (4 * self.factor) == 0, "dim/2 must be a multiple of 4*factor"
        assert self.half % (self.heads * 4) == 0, "head_dim must be a multiple of 4"
        assert self.mixer in ("attn", "qscan", "both", "hscan", "qhscan"), self.mixer


# block (row, col) of the 4x4 left-multiplication pattern [[r,-i,-j,-k],[i,r,-k,j],[j,k,r,-i],[k,-j,i,r]]
_HAM_IDX = [0, 1, 2, 3, 1, 0, 3, 2, 2, 3, 0, 1, 3, 2, 1, 0]
_HAM_SGN = [1, -1, -1, -1, 1, 1, -1, 1, 1, 1, 1, -1, 1, -1, 1, 1]


def hamilton_matrix(a: torch.Tensor) -> torch.Tensor:
    """(R,4,s,s) quaternion-matrix components -> (R,4s,4s) real left-multiplication matrix (as in the original).

    One gather + sign instead of 16 slices and 4 concatenations (those dominated the step time of the original)."""
    R, _, s, _ = a.shape
    idx = torch.tensor(_HAM_IDX, device=a.device)
    sgn = torch.tensor(_HAM_SGN, device=a.device, dtype=a.dtype).view(1, 16, 1, 1)
    g = a.index_select(1, idx) * sgn  # (R,16,s,s)
    return g.view(R, 4, 4, s, s).permute(0, 1, 3, 2, 4).reshape(R, 4 * s, 4 * s)


class Bank(nn.Module):
    """The structure bank: the R left factors H_r (the 'genome' shared by all layers in the original)."""

    def __init__(self, cfg: H2QConfig):
        super().__init__()
        s, R = cfg.sub_blocks, cfg.rank
        self.structure = cfg.structure
        if cfg.structure == "hamilton":
            a = torch.zeros(R, 4, s, s)
            for r in range(R):
                comps = torch.randn(4, s, s)
                for c in range(4):
                    nn.init.orthogonal_(comps[c])
                a[r] = comps * (r + 1) ** -0.5
        else:  # free
            a = torch.zeros(R, 4 * s, 4 * s)
            for r in range(R):
                m = torch.randn(4 * s, 4 * s)
                nn.init.orthogonal_(m)
                a[r] = m * (r + 1) ** -0.5
        self.factors_A = nn.Parameter(a)
        self._cache = None

    def refresh(self):
        """Build H once per forward pass; every layer that shares this bank reuses the same graph node."""
        self._cache = hamilton_matrix(self.factors_A) if self.structure == "hamilton" else self.factors_A

    def release(self):
        self._cache = None

    def H(self) -> torch.Tensor:
        if self._cache is not None:
            return self._cache
        return hamilton_matrix(self.factors_A) if self.structure == "hamilton" else self.factors_A


class HKL(nn.Module):
    """Hamilton-Kronecker layer: y = (sum_r H_r (x) B_r) x + bias, applied to a half_dim vector."""

    def __init__(self, cfg: H2QConfig, bank: Bank | None):
        super().__init__()
        self.cfg = cfg
        self.dim = cfg.half
        self.f, self.R, self.s = cfg.factor, cfg.rank, cfg.sub_blocks
        self._bank = [bank]  # not registered: the owner (model or this layer) registers it once
        self._pre = None  # (W, bias) materialised for all layers at once by H2QLM.materialize
        if bank is not None and not cfg.shared_bank:
            self.own_bank = bank
        if cfg.structure == "dense":
            self.lin = nn.Linear(self.dim, self.dim)
            return
        b = torch.zeros(self.R, self.f, self.f)
        for r in range(self.R):
            m = torch.randn(self.f, self.f)
            nn.init.orthogonal_(m)
            b[r] = m * (r + 1) ** -0.5
        self.factors_B = nn.Parameter(b)
        self.bias = nn.Parameter(torch.zeros(self.dim))

    @property
    def bank(self) -> Bank:
        return self._bank[0]

    def weight(self) -> torch.Tensor:
        """(D, D) with W[(k,j),(s,i)] = sum_r H_r[k,s] B_r[j,i]."""
        if self.cfg.structure == "dense":
            return self.lin.weight
        if self._pre is not None:
            return self._pre[0]
        with torch.autocast(device_type=self.factors_B.device.type, enabled=False):
            H = self.bank.H().float()
            W = torch.einsum("rks,rji->kjsi", H, self.factors_B.float())
        return W.reshape(self.dim, self.dim)

    def bias_(self) -> torch.Tensor:
        if self._pre is not None:
            return self._pre[1]
        return self.lin.bias if self.cfg.structure == "dense" else self.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.cfg.structure == "dense":
            return self.lin(x)
        if self.cfg.linear == "dense":
            return F.linear(x, self.weight(), self.bias_())
        # original dataflow
        Bt, T, D = x.shape
        x_flat = x.reshape(-1, 4 * self.s, self.f)
        H = self.bank.H().to(dtype=x.dtype)
        Bs = self.factors_B.to(dtype=x.dtype)
        wave_mod = torch.einsum("nsi, rji -> rnsj", x_flat, Bs)
        wave_out = torch.einsum("rnsj, rks -> nkj", wave_mod, H)
        return wave_out.reshape(Bt, T, D) + self.bias

    def ortho_loss(self) -> torch.Tensor:
        if self.cfg.structure == "dense":
            return self.lin.weight.new_zeros(())
        B = self.factors_B.float()
        g = torch.bmm(B.transpose(1, 2), B) - torch.eye(self.f, device=B.device)
        return g.flatten(1).norm(dim=1).sum()


class ScanMix(nn.Module):
    """Token propagation by an exact quaternion scan: unit-quaternion transitions exp(g(x_t)), prefix product, q q^T readout
    (``hyperworld.stream.QuatMixer``, kind 'H').  The scan always runs in float32, also under autocast."""

    def __init__(self, cfg: H2QConfig):
        super().__init__()
        from .stream import QuatMixer

        self.mix = QuatMixer(cfg.half, "H", quat=cfg.scan_quats, backend=cfg.scan_backend)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=x.device.type, enabled=False):
            y = self.mix(x if x.dtype == torch.float64 else x.float())
        return y.to(x.dtype)


class HouseMix(nn.Module):
    """Token propagation by products of Householder reflections.  The state of a channel is an orthogonal 4x4 matrix,
    S_t = H_{t,K} ... H_{t,1} S_{t-1} with H = I - 2 u u^T (u a unit vector from the token).  A reflection has determinant -1,
    so parity and every group generated by transpositions (S_n in its (n-1)-dimensional standard representation, hence S5 in
    4 dimensions) are tracked exactly, which a unit-quaternion state (SU(2) -> SO(3)) cannot do.  Always float32 / float64."""

    def __init__(self, cfg: H2QConfig):
        super().__init__()
        self.ch, self.k, self.gate_mode = cfg.scan_quats, cfg.house_k, cfg.house_gate
        self.u = nn.Linear(cfg.half, self.ch * self.k * 4)
        if self.gate_mode != "none":
            self.gate = nn.Linear(cfg.half, self.ch * self.k)
        self.out = nn.Linear(self.ch * 16, cfg.half)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        from .scan import prefix_scan

        B, T, _ = x.shape
        with torch.autocast(device_type=x.device.type, enabled=False):
            xf = x if x.dtype == torch.float64 else x.float()
            u = F.normalize(self.u(xf).view(B, T, self.ch, self.k, 4), dim=-1, eps=1e-6)
            beta = 2.0
            if self.gate_mode != "none":
                g = torch.sigmoid(self.gate(xf)).view(B, T, self.ch, self.k, 1, 1)
                beta = 2.0 * (g + ((g > 0.5).to(g.dtype) - g).detach())
            eye = torch.eye(4, dtype=u.dtype, device=u.device)
            refl = eye - beta * u.unsqueeze(-1) * u.unsqueeze(-2)
            m = refl[..., 0, :, :]
            for j in range(1, self.k):
                m = refl[..., j, :, :] @ m
            s = prefix_scan(m, lambda later, earlier: later @ earlier)
            y = self.out(s.flatten(2))
        return y.to(x.dtype)


class QAttn(nn.Module):
    """The F map of a cell: ``o_proj(gate(attention(qkv(x))))``, with the attention replaced by (``qscan``) or joined to
    (``both``) a quaternion scan, or by a Householder scan (``hscan``, ``qhscan`` = both scans)."""

    def __init__(self, cfg: H2QConfig, bank: Bank | None):
        super().__init__()
        self.cfg = cfg
        self.H = cfg.heads
        self.hd = cfg.half // cfg.heads
        self.has_attn = cfg.mixer in ("attn", "both")
        if self.has_attn:
            self.q_proj, self.k_proj, self.v_proj = (HKL(cfg, bank) for _ in range(3))
        self.o_proj = HKL(cfg, bank)
        if cfg.mixer in ("qscan", "both", "qhscan"):
            self.scan = ScanMix(cfg)
        if cfg.mixer in ("hscan", "qhscan"):
            self.hscan = HouseMix(cfg)
        self.scale = self.hd**-0.5
        self._qkv = None  # (W (3D,D), bias (3D)) materialised by H2QLM.materialize

    def _split(self, t: torch.Tensor) -> torch.Tensor:
        B, T, C = t.shape
        if self.cfg.layout == "orig":
            return t.reshape(B, self.H, T, -1)  # no transpose: the original behaviour
        return t.view(B, T, self.H, self.hd).transpose(1, 2)

    def _merge(self, y: torch.Tensor, T: int) -> torch.Tensor:
        B = y.shape[0]
        if self.cfg.layout == "orig":
            return y.reshape(B, T, -1)
        return y.transpose(1, 2).reshape(B, T, -1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        y = None
        if self.has_attn:
            y = self._attend(x, B, T)
        for name in ("scan", "hscan"):
            if hasattr(self, name):
                s = getattr(self, name)(x)
                y = s if y is None else y + s
        return self.o_proj(y)

    def _attend(self, x: torch.Tensor, B: int, T: int) -> torch.Tensor:
        if self._qkv is not None:
            q, k, v = F.linear(x, *self._qkv).chunk(3, dim=-1)
        elif self.cfg.linear == "dense" and self.cfg.structure != "dense":
            W = torch.cat([self.q_proj.weight(), self.k_proj.weight(), self.v_proj.weight()], dim=0)
            bias = torch.cat([self.q_proj.bias, self.k_proj.bias, self.v_proj.bias])
            q, k, v = F.linear(x, W, bias).chunk(3, dim=-1)
        else:
            q, k, v = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        qh, kh, vh = self._split(q), self._split(k), self._split(v)
        if self.cfg.sdpa:
            y = F.scaled_dot_product_attention(qh, kh, vh, is_causal=True, scale=self.scale)
        else:
            s = (qh @ kh.transpose(-2, -1)) * self.scale
            mask = torch.triu(torch.ones(T, T, device=x.device) * float("-inf"), diagonal=1)
            y = F.softmax(s + mask, dim=-1) @ vh
        return self.gate(self._merge(y, T))

    def gate(self, y: torch.Tensor) -> torch.Tensor:
        mode = self.cfg.gate
        if mode == "none":
            return y
        B, T, C = y.shape
        if mode == "tanh_norm":
            g = y.reshape(B, T, C // 4, 4)
            n = torch.sqrt((g * g).sum(-1, keepdim=True) + 1e-6)
            return (g / n * torch.tanh(n)).reshape(B, T, C)
        if mode == "adjacent":
            g = y.reshape(B, T, C // 4, 4)
            r = g[..., 0:1]
            n = torch.sqrt((g * g).sum(-1, keepdim=True) + 1e-6)
            return (g / n * r).reshape(B, T, C)
        g = y.reshape(B, T, 4, C // 4)  # component-major, as the Hamilton layer lays out its output
        r = g[:, :, 0:1]
        n = torch.sqrt((g * g).sum(2, keepdim=True) + 1e-6)
        return (g / n * r).reshape(B, T, C)

    def ortho_loss(self):
        projs = [self.o_proj] + ([self.q_proj, self.k_proj, self.v_proj] if self.has_attn else [])
        return sum(p.ortho_loss() for p in projs)


class Block(nn.Module):
    def __init__(self, cfg: H2QConfig, bank: Bank | None):
        super().__init__()
        self.cfg = cfg
        h = cfg.half
        self.norm1 = nn.LayerNorm(h)
        self.attn = QAttn(cfg, bank)
        self.norm2 = nn.LayerNorm(h)
        self.ffn_1 = HKL(cfg, bank)
        self.act = nn.GELU()
        self.ffn_2 = HKL(cfg, bank)

    def f_block(self, x):
        return self.attn(self.norm1(x))

    def g_block(self, x):
        return self.ffn_2(self.act(self.ffn_1(self.norm2(x))))

    # Under checkpointing the weights materialised by H2QLM.materialize are passed to the checkpointed function as
    # arguments: the model releases them after the forward pass, but the recomputation in backward must see the same ones.
    def _f_weights(self):
        a = self.attn
        if a.o_proj._pre is None:
            return ()
        return (*a._qkv, *a.o_proj._pre) if a.has_attn else tuple(a.o_proj._pre)

    def _g_weights(self):
        return () if self.ffn_1._pre is None else (*self.ffn_1._pre, *self.ffn_2._pre)

    def _f_ckpt(self, x, *w):
        a = self.attn
        if not w:
            return self.f_block(x)
        if a.has_attn:
            a._qkv, a.o_proj._pre = w[:2], w[2:]
        else:
            a.o_proj._pre = w
        try:
            return self.f_block(x)
        finally:
            a._qkv, a.o_proj._pre = None, None

    def _g_ckpt(self, x, *w):
        if not w:
            return self.g_block(x)
        self.ffn_1._pre, self.ffn_2._pre = w[:2], w[2:]
        try:
            return self.g_block(x)
        finally:
            self.ffn_1._pre, self.ffn_2._pre = None, None

    def forward(self, x):
        x1, x2 = torch.chunk(x, 2, dim=-1)
        if self.cfg.checkpoint:
            y1 = x1 + ckpt.checkpoint(self._f_ckpt, x2, *self._f_weights(), use_reentrant=False)
            y2 = x2 + ckpt.checkpoint(self._g_ckpt, y1, *self._g_weights(), use_reentrant=False)
        else:
            y1 = x1 + self.f_block(x2)
            y2 = x2 + self.g_block(y1)
        return torch.cat([y1, y2], dim=-1)

    def ortho_loss(self):
        return self.attn.ortho_loss() + self.ffn_1.ortho_loss() + self.ffn_2.ortho_loss()


class H2QLM(nn.Module):
    def __init__(self, cfg: H2QConfig):
        super().__init__()
        cfg.check()
        self.cfg = cfg
        self.structure_bank = Bank(cfg) if (cfg.shared_bank and cfg.structure != "dense") else None
        self.token_emb = nn.Embedding(cfg.vocab, cfg.dim)
        if cfg.pos:
            self.pos_emb = nn.Parameter(torch.randn(1, cfg.seq_len, cfg.dim) * 0.02)
        self.drop = nn.Dropout(cfg.dropout)
        blocks = []
        for _ in range(cfg.depth):
            bank = self.structure_bank
            if bank is None and cfg.structure != "dense":
                bank = Bank(cfg)
            blocks.append(Block(cfg, bank))
        self.layers = nn.ModuleList(blocks)
        self.head = nn.Linear(cfg.dim, cfg.out_vocab or cfg.vocab)

    @property
    def fast(self) -> bool:
        return self.cfg.linear == "dense" and self.cfg.structure != "dense"

    def materialize(self, device_type: str) -> torch.Tensor | None:
        """Build every layer's W = sum_r H_r (x) B_r in a few batched ops (one einsum per projection kind), cast it once
        for autocast, and hand each layer its slice through ``unbind`` (whose backward is a single stack, unlike indexing).
        Returns the orthogonality term of the same stacked factors."""
        cfg, L, D = self.cfg, len(self.layers), self.cfg.half
        R, f = cfg.rank, cfg.factor
        attn = [layer.attn for layer in self.layers]
        groups = {}
        if cfg.mixer in ("attn", "both"):
            groups["qkv"] = [getattr(a, n) for a in attn for n in ("q_proj", "k_proj", "v_proj")]
        groups["o"] = [a.o_proj for a in attn]
        groups["f1"] = [layer.ffn_1 for layer in self.layers]
        groups["f2"] = [layer.ffn_2 for layer in self.layers]
        cast = torch.get_autocast_dtype(device_type) if torch.is_autocast_enabled(device_type) else None
        if cfg.shared_bank:
            Hs = [self.structure_bank.H().float()] * 4
        else:
            Hs = None
        ortho = 0.0
        out = {}
        with torch.autocast(device_type=device_type, enabled=False):
            for gi, (name, hk) in enumerate(groups.items()):
                per = len(hk) // L
                Bs = torch.stack([m.factors_B for m in hk]).float()  # (L*per,R,f,f)
                bs = torch.stack([m.bias for m in hk]).view(L, per * D)
                if cfg.shared_bank:
                    W = torch.einsum("rks,nrji->nkjsi", Hs[gi], Bs)
                else:
                    Hl = torch.stack([layer.attn.o_proj.bank.H().float() for layer in self.layers])
                    W = torch.einsum("lrks,lprji->lpkjsi", Hl, Bs.view(L, per, R, f, f))
                W = W.reshape(L, per * D, D)
                if cast is not None:
                    W, bs = W.to(cast), bs.to(cast)
                out[name] = (W.unbind(0), bs.unbind(0))
                flat = Bs.reshape(-1, f, f)
                g = torch.bmm(flat.transpose(1, 2), flat) - torch.eye(f, device=flat.device)
                ortho = ortho + g.flatten(1).norm(dim=1).sum()
        for li, layer in enumerate(self.layers):
            if "qkv" in out:
                layer.attn._qkv = (out["qkv"][0][li], out["qkv"][1][li])
            layer.attn.o_proj._pre = (out["o"][0][li], out["o"][1][li])
            layer.ffn_1._pre = (out["f1"][0][li], out["f1"][1][li])
            layer.ffn_2._pre = (out["f2"][0][li], out["f2"][1][li])
        return ortho

    def release_materialized(self):
        for layer in self.layers:
            layer.attn._qkv = None
            for m in (layer.attn.o_proj, layer.ffn_1, layer.ffn_2):
                m._pre = None

    def forward(self, x, targets=None):
        B, T = x.shape
        fast = self.fast
        banks = [m for m in self.modules() if isinstance(m, Bank)]
        if not fast and not self.cfg.checkpoint:  # recomputation under checkpointing would otherwise reuse a stale graph node
            for b in banks:
                b.refresh()
        ortho = None
        if fast:
            ortho = self.materialize(x.device.type)
        h = self.token_emb(x)
        if self.cfg.pos:
            h = h + self.pos_emb[:, :T]
        h = self.drop(h)
        ortho = h.new_zeros((), dtype=torch.float32) if ortho is None else ortho
        slow = not fast
        for rnd in range(self.cfg.rounds):
            for layer in self.layers:
                h = layer(h)
                if slow and rnd == 0:
                    ortho = ortho + layer.ortho_loss()
        for b in banks:
            b.release()
        if fast:
            self.release_materialized()
        energy = h.norm(dim=-1).mean()
        logits = self.head(h)
        loss = None
        if targets is not None:
            ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
            loss = ce + self.cfg.axiom_lambda * ortho * 0.01
            self.last_ce = ce.detach()
        return logits, loss, energy

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


def config_from_original(orig_cfg: dict, **over) -> H2QConfig:
    c = H2QConfig(
        vocab=256,
        dim=orig_cfg["dim"],
        factor=orig_cfg["factor_size"],
        rank=orig_cfg["fixed_rank"],
        depth=orig_cfg["depth"],
        seq_len=orig_cfg["seq_len"],
        dropout=orig_cfg["dropout_rate"],
        axiom_lambda=orig_cfg["axiom_lambda"],
    )
    return dataclasses.replace(c, **over)


def load_original_state(model: H2QLM, orig_model: nn.Module) -> None:
    """Copy the weights of an instance of main.py's H2Q_Transformer_Stream into ``model`` (same parameter names)."""
    sd = {k: v for k, v in orig_model.state_dict().items() if "structure_bank" not in k or k == "structure_bank.factors_A"}
    mine = model.state_dict()
    missing = [k for k in mine if k not in sd]
    extra = [k for k in sd if k not in mine]
    assert not missing and not extra, (missing[:3], extra[:3])
    model.load_state_dict({k: v.to(mine[k].device) for k, v in sd.items()})


# ---------------------------------------------------------------- data


def load_text_bytes(path: str) -> np.ndarray:
    """The original loader's mapping: characters with ord < 256 keep their code, everything else becomes 0."""
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    a = np.fromiter((ord(c) for c in text), dtype=np.int64, count=len(text))
    a[a >= 256] = 0
    return a.astype(np.uint8)


class Stream:
    """The original SequentialLoader: B parallel contiguous streams read block by block."""

    def __init__(self, data: np.ndarray, block: int, batch: int, device):
        n = len(data) // batch
        self.data = torch.from_numpy(data[: n * batch].astype(np.int64)).view(batch, n).to(device)
        self.block, self.n, self.i = block, n, 0

    def next_batch(self):
        if self.i + self.block + 1 > self.n:
            self.i = 0
        x = self.data[:, self.i : self.i + self.block]
        y = self.data[:, self.i + 1 : self.i + self.block + 1]
        self.i += self.block
        return x, y


def default_data_dir() -> str:
    return os.environ.get("H2Q_DATA", r"D:\manhua\H2Q-Transformer\data_wikitext")
