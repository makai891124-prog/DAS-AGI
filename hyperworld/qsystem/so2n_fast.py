"""Vectorized O(n^2) SO(2n) Majorana Givens Engine + Chunked Zero-Point Polar Reset.

Lean 4 verified invariants (`FanFactoryAndPauliProofs.lean`):
- `so2n_givens_norm_preserved`: every Givens rotation pair (c, s) with c^2 + s^2 = 1
  preserves row-pair Euclidean norm exactly.
- Provides `SO2nFastQuenchSimulator` (backward-compatible with v0.8 tests/audit),
  associative O(log T) `parallel_so2n_scan`, Wick Pfaffian `<Z_i Z_j>` readout, and
  Newton-Schulz Zero-Point Polar Reset `R <- 0.5 * R @ (3I - R^T R)`.
"""

from __future__ import annotations

import torch


def apply_rz_layer_so2n(R: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
    c = torch.cos(theta).unsqueeze(-1)
    s = torch.sin(theta).unsqueeze(-1)
    r_even = R[..., 0::2, :]
    r_odd = R[..., 1::2, :]
    new_even = c * r_even - s * r_odd
    new_odd = s * r_even + c * r_odd
    return torch.stack([new_even, new_odd], dim=-2).reshape(R.shape)


def apply_rxx_chain_so2n(R: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
    n_bonds = phi.shape[-1]
    if n_bonds == 0:
        return R
    c = torch.cos(phi).unsqueeze(-1)
    s = torch.sin(phi).unsqueeze(-1)
    r_p = R[..., 1:-1:2, :]
    r_q = R[..., 2::2, :]
    new_p = c * r_p - s * r_q
    new_q = s * r_p + c * r_q
    mid = torch.stack([new_p, new_q], dim=-2).reshape(*R.shape[:-2], 2 * n_bonds, R.shape[-1])
    return torch.cat([R[..., :1, :], mid, R[..., -1:, :]], dim=-2)


def apply_ryy_chain_so2n(R: torch.Tensor, psi: torch.Tensor) -> torch.Tensor:
    n_bonds = psi.shape[-1]
    if n_bonds == 0:
        return R
    for parity in (0, 1):
        idxs = list(range(parity, n_bonds, 2))
        if not idxs:
            continue
        p_idx = torch.tensor([2 * j for j in idxs], device=R.device, dtype=torch.long)
        q_idx = torch.tensor([2 * j + 3 for j in idxs], device=R.device, dtype=torch.long)
        ang = (-psi[..., idxs]).unsqueeze(-1)
        c = torch.cos(ang)
        s = torch.sin(ang)
        rp = R.index_select(-2, p_idx)
        rq = R.index_select(-2, q_idx)
        new_rp = c * rp - s * rq
        new_rq = s * rp + c * rq
        R = R.index_copy(-2, p_idx, new_rp).index_copy(-2, q_idx, new_rq)
    return R


def apply_givens_single_so2n(R: torch.Tensor, p: int, q: int, theta: float | torch.Tensor) -> torch.Tensor:
    ang = torch.as_tensor(theta, dtype=R.dtype, device=R.device)
    c = torch.cos(ang)
    s = torch.sin(ang)
    rp = R[..., p, :]
    rq = R[..., q, :]
    new_rp = c * rp - s * rq
    new_rq = s * rp + c * rq
    idx = torch.tensor([p, q], device=R.device, dtype=torch.long)
    vals = torch.stack([new_rp, new_rq], dim=-2)
    return R.index_copy(-2, idx, vals)


def polar_zero_point_reset(R: torch.Tensor, iters: int = 2) -> torch.Tensor:
    """Newton-Schulz polar orthogonalization R <- 0.5 * R @ (3I - R^T R) onto SO(2n)."""
    two_n = R.shape[-1]
    eye3 = 3.0 * torch.eye(two_n, dtype=R.dtype, device=R.device)
    for _ in range(iters):
        RtR = torch.matmul(R.transpose(-1, -2), R)
        R = 0.5 * torch.matmul(R, eye3 - RtR)
    return R


def parallel_so2n_scan(layer_mats: torch.Tensor) -> torch.Tensor:
    _, T, _, _ = layer_mats.shape
    cur = layer_mats
    d = 1
    while d < T:
        updated = torch.matmul(cur[:, d:, :, :], cur[:, :-d, :, :])
        cur = torch.cat([cur[:, :d, :, :], updated], dim=1)
        d <<= 1
    return cur


def readout_z_from_so2n(R: torch.Tensor) -> torch.Tensor:
    r_2j_even = R[..., 0::2, 0::2]
    r_2j_odd = R[..., 0::2, 1::2]
    r_2jp1_even = R[..., 1::2, 0::2]
    r_2jp1_odd = R[..., 1::2, 1::2]
    return torch.sum(r_2j_even * r_2jp1_odd - r_2j_odd * r_2jp1_even, dim=-1)


def covariance_from_so2n(R: torch.Tensor) -> torch.Tensor:
    r_even = R[..., :, 0::2]
    r_odd = R[..., :, 1::2]
    rm0 = torch.stack([-r_odd, r_even], dim=-1).reshape(R.shape)
    return torch.matmul(rm0, R.transpose(-1, -2))


def readout_zz_all_pairs_from_cov(M: torch.Tensor) -> torch.Tensor:
    z = M[..., 0::2, 1::2].diagonal(dim1=-2, dim2=-1)
    term1 = z.unsqueeze(-1) * z.unsqueeze(-2)
    m_ee = M[..., 0::2, 0::2]
    m_oo = M[..., 1::2, 1::2]
    m_eo = M[..., 0::2, 1::2]
    m_oe = M[..., 1::2, 0::2]
    return term1 - m_ee * m_oo + m_eo * m_oe


class SO2nFastQuenchSimulator:
    """Fast O(n^2) GPU simulator for n-qubit entangled free-fermion / TFIM quenches."""

    def __init__(self, n_qubits: int):
        self.n_qubits = n_qubits

    @torch.no_grad()
    def evolve_tfim(
        self,
        depth: int,
        theta_z: float = 0.35,
        phi_xx: float = 0.45,
        device: torch.device | str = "cpu",
        chunk_reset: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dev = torch.device(device)
        n = self.n_qubits
        R = torch.eye(2 * n, dtype=torch.float32, device=dev).unsqueeze(0)
        th = torch.full((1, n), float(theta_z), dtype=torch.float32, device=dev)
        ph = torch.full((1, n - 1), float(phi_xx), dtype=torch.float32, device=dev)
        for t in range(depth):
            R = apply_rz_layer_so2n(R, th)
            R = apply_rxx_chain_so2n(R, ph)
            if chunk_reset > 0 and (t + 1) % chunk_reset == 0:
                R = polar_zero_point_reset(R, iters=2)
        z = readout_z_from_so2n(R)
        return R[0], z[0]
