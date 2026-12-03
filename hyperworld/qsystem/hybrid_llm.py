"""Neuro-Algebraic Hybrid LLM (Causal Transformer + SO(2n) x H Parallel-Scan Core).

Integrated from `hyperssm_massive_qsim/llm_neuro_algebraic_wrapper.py` using `hyperworld`'s native
quaternion associative scan (`hyperworld.algebra.qmul`, `hyperworld.scan.prefix_scan`) and
`hyperworld.qsystem.so2n_fast`.
"""

from __future__ import annotations

import math
from typing import List, Tuple

import torch
import torch.nn as nn

from hyperworld.algebra import qmul
from hyperworld.scan import prefix_scan

from .so2n_fast import (
    apply_rxx_chain_so2n,
    apply_ryy_chain_so2n,
    apply_rz_layer_so2n,
    covariance_from_so2n,
    parallel_so2n_scan,
    polar_zero_point_reset,
    readout_z_from_so2n,
)


def build_4q_circuit_vocab() -> List[Tuple[str, int, float]]:
    """16 tokenized quantum operations spanning the full non-abelian SO(8) Lie group on 4 qubits."""
    return [
        ("rz", 0, 0.55), ("rz", 1, -0.48), ("rz", 2, 0.62), ("rz", 3, -0.51),
        ("rz", 0, -0.43), ("rz", 1, 0.57), ("rz", 2, -0.39), ("rz", 3, 0.46),
        ("rxx", 0, 0.52), ("rxx", 1, -0.49), ("rxx", 2, 0.58),
        ("ryy", 0, 0.44), ("ryy", 1, -0.53), ("ryy", 2, 0.47),
        ("rxx", 0, -0.37), ("ryy", 2, -0.41),
    ]


@torch.no_grad()
def generate_4q_token_labels_all_t(tokens: torch.Tensor, vocab: List[Tuple[str, int, float]]) -> torch.Tensor:
    """Exact <Z_0..Z_3> expectation targets at every prefix t=1..T, shape (B, T, 4)."""
    B, T = tokens.shape
    dev = tokens.device
    n = 4
    th_table = torch.zeros((len(vocab), n), dtype=torch.float64, device=dev)
    ph_table = torch.zeros((len(vocab), n - 1), dtype=torch.float64, device=dev)
    ps_table = torch.zeros((len(vocab), n - 1), dtype=torch.float64, device=dev)
    for tid, (kind, idx, ang) in enumerate(vocab):
        if kind == "rz":
            th_table[tid, idx] = ang
        elif kind == "rxx":
            ph_table[tid, idx] = ang
        elif kind == "ryy":
            ps_table[tid, idx] = ang
    eye = torch.eye(2 * n, dtype=torch.float64, device=dev).view(1, 1, 2 * n, 2 * n).expand(B, T, -1, -1)
    A = apply_rz_layer_so2n(eye, th_table[tokens])
    A = apply_rxx_chain_so2n(A, ph_table[tokens])
    A = apply_ryy_chain_so2n(A, ps_table[tokens])
    R_seq = parallel_so2n_scan(A)
    return readout_z_from_so2n(R_seq).to(torch.float32)


def _quat_exp(v: torch.Tensor) -> torch.Tensor:
    a = torch.sqrt((v * v).sum(dim=-1, keepdim=True) + 1e-30)
    small = a < 1e-6
    s = torch.where(small, 0.5 - a * a / 48.0, torch.sin(a * 0.5) / a)
    return torch.cat((torch.cos(a * 0.5), s * v), dim=-1)


def _quat_quad_features(q: torch.Tensor) -> torch.Tensor:
    """Sign-invariant upper-triangle of q q^T (10 features per quaternion)."""
    iu = torch.triu_indices(4, 4, device=q.device)
    outer = q.unsqueeze(-1) * q.unsqueeze(-2)
    return outer[..., iu[0], iu[1]]


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1), :]


class StandardCausalTransformerLLM(nn.Module):
    """4-layer Standard Causal Transformer baseline predicting <Z_0..Z_3> from circuit tokens."""

    def __init__(self, vocab_size: int = 16, d_model: int = 64, nhead: int = 4, num_layers: int = 4):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model)
        self.pos = SinusoidalPositionalEncoding(d_model, max_len=512)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=4 * d_model,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 4)

    def forward(self, tokens: torch.Tensor, return_all_t: bool = False) -> torch.Tensor:
        T = tokens.size(1)
        mask = nn.Transformer.generate_square_subsequent_mask(T, device=tokens.device)
        h = self.transformer(self.pos(self.emb(tokens)), mask=mask, is_causal=True)
        if return_all_t:
            return self.head(self.norm(h))
        return self.head(self.norm(h[:, -1, :]))


class _BaseAlgebraicHybridLLM(nn.Module):
    """Shared Causal Sliding-Window Transformer + SO(2n) x H Parallel-Scan Core."""

    def __init__(self, vocab_size: int = 16, n_qubits: int = 4, d_model: int = 64, window: int = 4):
        super().__init__()
        self.n_qubits = n_qubits
        self.window = window
        self.emb = nn.Embedding(vocab_size, d_model)
        self.attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=4, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 2 * d_model),
            nn.GELU(),
            nn.Linear(2 * d_model, d_model),
        )
        self.ctx_gate = nn.Parameter(torch.tensor(0.0))

        two_n = 2 * n_qubits
        iu_r, iu_c = torch.triu_indices(two_n, two_n, offset=1)
        self.n_skew = int(iu_r.numel())
        self.register_buffer("iu_r", iu_r)
        self.register_buffer("iu_c", iu_c)

        self.to_quat_gen = nn.Linear(d_model, 3, bias=False)
        nn.init.normal_(self.to_quat_gen.weight, std=0.02)
        self.readout = nn.Linear(self.n_skew + 10, n_qubits)

    def _local_causal_mask(self, T: int, device: torch.device) -> torch.Tensor:
        idx = torch.arange(T, device=device)
        diff = idx.unsqueeze(1) - idx.unsqueeze(0)
        allowed = (diff >= 0) & (diff < self.window)
        mask = torch.full((T, T), float("-inf"), device=device)
        return mask.masked_fill(allowed, 0.0)

    def _encode_context(self, tokens: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T = tokens.shape
        x_local = self.emb(tokens)
        attn_mask = self._local_causal_mask(T, tokens.device)
        x_ctx, _ = self.attn(
            self.norm1(x_local),
            self.norm1(x_local),
            self.norm1(x_local),
            attn_mask=attn_mask,
            need_weights=False,
        )
        x_ctx = x_ctx + self.ffn(x_local + x_ctx)
        h = x_local + self.ctx_gate * x_ctx
        return x_local, x_ctx, h

    def _run_algebraic_core(
        self,
        V: torch.Tensor,
        h: torch.Tensor,
        return_all_t: bool = False,
        chunk_reset: int = 0,
    ) -> torch.Tensor:
        A = torch.matrix_exp(V)
        if chunk_reset > 0:
            T = A.size(1)
            chunks = []
            carry = None
            for s in range(0, T, chunk_reset):
                e = min(s + chunk_reset, T)
                chunk_R = parallel_so2n_scan(A[:, s:e])
                if carry is not None:
                    chunk_R = torch.matmul(chunk_R, carry.unsqueeze(1))
                chunks.append(chunk_R)
                carry = polar_zero_point_reset(chunk_R[:, -1], iters=2)
            R_seq = torch.cat(chunks, dim=1)
        else:
            R_seq = parallel_so2n_scan(A)

        q_seq = prefix_scan(_quat_exp(self.to_quat_gen(h)), qmul)
        if return_all_t:
            M_seq = covariance_from_so2n(R_seq)
            m_feats = M_seq[:, :, self.iu_r, self.iu_c]
            q_feats = _quat_quad_features(q_seq)
        else:
            M_last = covariance_from_so2n(R_seq[:, -1])
            m_feats = M_last[:, self.iu_r, self.iu_c]
            q_feats = _quat_quad_features(q_seq[:, -1])
        return self.readout(torch.cat([m_feats, q_feats], dim=-1))


class NeuroAlgebraicHybridLLM(_BaseAlgebraicHybridLLM):
    """Hybrid LLM: Causal Sliding-Window Transformer Front-End -> Complete so(2n) x H Parallel-Scan Core."""

    def __init__(self, vocab_size: int = 16, n_qubits: int = 4, d_model: int = 64, window: int = 4):
        super().__init__(vocab_size=vocab_size, n_qubits=n_qubits, d_model=d_model, window=window)
        two_n = 2 * n_qubits
        basis = torch.zeros(self.n_skew, two_n, two_n, dtype=torch.float32)
        for idx in range(self.n_skew):
            r, c = int(self.iu_r[idx].item()), int(self.iu_c[idx].item())
            basis[idx, r, c] = 1.0
            basis[idx, c, r] = -1.0
        self.register_buffer("skew_basis", basis)

        self.base_skew = nn.Embedding(vocab_size, self.n_skew)
        nn.init.normal_(self.base_skew.weight, std=0.1)
        self.to_so2n_skew = nn.Linear(d_model, self.n_skew, bias=False)
        nn.init.normal_(self.to_so2n_skew.weight, std=0.015)

    def forward(self, tokens: torch.Tensor, return_all_t: bool = False, chunk_reset: int = 0) -> torch.Tensor:
        _, x_ctx, h = self._encode_context(tokens)
        skew_coeffs = self.base_skew(tokens) + self.ctx_gate * self.to_so2n_skew(x_ctx)
        V = torch.einsum("btd,dij->btij", skew_coeffs, self.skew_basis)
        return self._run_algebraic_core(V, h, return_all_t=return_all_t, chunk_reset=chunk_reset)


class GaugeObstructed10GenHybrid(_BaseAlgebraicHybridLLM):
    """Gauge-obstructed 10-generator ablation: retains Rz + Rxx + wrong-parity cross terms,
    omitting the Ryy generators `(0,3),(2,5),(4,7)` and remaining 15 adjoint commutators.
    """

    def __init__(self, vocab_size: int = 16, n_qubits: int = 4, d_model: int = 64, window: int = 4):
        super().__init__(vocab_size=vocab_size, n_qubits=n_qubits, d_model=d_model, window=window)
        two_n = 2 * n_qubits
        if n_qubits == 4:
            pairs = [(0, 1), (2, 3), (4, 5), (6, 7), (1, 2), (3, 4), (5, 6), (0, 2), (2, 4), (4, 6)]
        else:
            pairs = [(int(self.iu_r[i].item()), int(self.iu_c[i].item())) for i in range(min(10, self.n_skew))]
        self.n_sub_gen = len(pairs)
        basis = torch.zeros(self.n_sub_gen, two_n, two_n, dtype=torch.float32)
        for idx, (r, c) in enumerate(pairs):
            basis[idx, r, c] = 1.0
            basis[idx, c, r] = -1.0
        self.register_buffer("skew_basis", basis)

        self.base_skew = nn.Embedding(vocab_size, self.n_sub_gen)
        nn.init.normal_(self.base_skew.weight, std=0.1)
        self.to_so2n_skew = nn.Linear(d_model, self.n_sub_gen, bias=False)
        nn.init.normal_(self.to_so2n_skew.weight, std=0.015)

    def forward(self, tokens: torch.Tensor, return_all_t: bool = False, chunk_reset: int = 0) -> torch.Tensor:
        _, x_ctx, h = self._encode_context(tokens)
        skew_coeffs = self.base_skew(tokens) + self.ctx_gate * self.to_so2n_skew(x_ctx)
        V = torch.einsum("btd,dij->btij", skew_coeffs, self.skew_basis)
        return self._run_algebraic_core(V, h, return_all_t=return_all_t, chunk_reset=chunk_reset)


class H2QRank8SkewHybridLLM(_BaseAlgebraicHybridLLM):
    """H2Q-Transformer integration: factors so(8) Lie generators via Rank-8 Structure Bank."""

    def __init__(self, vocab_size: int = 16, n_qubits: int = 4, d_model: int = 64, rank: int = 8, window: int = 4):
        super().__init__(vocab_size=vocab_size, n_qubits=n_qubits, d_model=d_model, window=window)
        self.rank = rank
        two_n = 2 * n_qubits
        basis = torch.zeros(self.n_skew, two_n, two_n, dtype=torch.float32)
        for idx in range(self.n_skew):
            r, c = int(self.iu_r[idx].item()), int(self.iu_c[idx].item())
            basis[idx, r, c] = 1.0
            basis[idx, c, r] = -1.0
        self.register_buffer("skew_basis", basis)

        self.tok_coords = nn.Embedding(vocab_size, rank)
        self.to_rank = nn.Linear(d_model, rank, bias=False)
        self.structure_bank = nn.Parameter(torch.empty(rank, self.n_skew))
        nn.init.normal_(self.tok_coords.weight, std=0.1)
        nn.init.normal_(self.to_rank.weight, std=0.02)
        nn.init.normal_(self.structure_bank, std=0.25)

    def forward(self, tokens: torch.Tensor, return_all_t: bool = False, chunk_reset: int = 0) -> torch.Tensor:
        _, x_ctx, h = self._encode_context(tokens)
        rank_latents = self.tok_coords(tokens) + self.ctx_gate * self.to_rank(x_ctx)
        skew_coeffs = rank_latents @ self.structure_bank
        V = torch.einsum("btd,dij->btij", skew_coeffs, self.skew_basis)
        return self._run_algebraic_core(V, h, return_all_t=return_all_t, chunk_reset=chunk_reset)
