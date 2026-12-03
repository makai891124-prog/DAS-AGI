"""Exact cyclotomic dyadic ring Z[omega, 1/sqrt(2)] encoded associative engine.

Directly implements the algebraic lifting chain verified in Lean 4
(`hyperworld_lean/HyperWorld/FieldChainControl.lean`):

    Z  -->  Z[sqrt(2)]  -->  Z[omega]  -->  Z[omega, 1/sqrt(2)]  -->  M_{2^m}(Z[omega, 1/sqrt(2)])

where omega = exp(i*pi/4), omega^4 = -1, i = omega^2, and sqrt(2) = omega - omega^3.

Every universal Clifford+T gate (I, X, Y, Z, H, S, T, Tdg, CNOT, CZ, SWAP) lives EXACTLY in this
ring. Converting direct floating-point circuits to this encoded associative representation eliminates
floating-point drift completely (unitarity defect U^dagger U - I == 0 at arbitrary depth T),
while supporting prime-valuation cancellation (`reduce()` dividing out factors of sqrt(2)) and
GPU-parallel batched associative prefix scans.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch

from hyperworld import cuda as hwc
from hyperworld import qubit as qb
from hyperworld.algebra import qmul
from hyperworld.scan import prefix_scan

SQRT2 = math.sqrt(2.0)
INV_SQRT2 = 1.0 / SQRT2


@dataclass(frozen=True)
class ZSqrt2:
    """Exact element a + b*sqrt(2) in Z[sqrt(2)]."""

    a: int
    b: int

    def __add__(self, other: "ZSqrt2") -> "ZSqrt2":
        return ZSqrt2(self.a + other.a, self.b + other.b)

    def __sub__(self, other: "ZSqrt2") -> "ZSqrt2":
        return ZSqrt2(self.a - other.a, self.b - other.b)

    def __neg__(self) -> "ZSqrt2":
        return ZSqrt2(-self.a, -self.b)

    def __mul__(self, other: "ZSqrt2") -> "ZSqrt2":
        return ZSqrt2(self.a * other.a + 2 * self.b * other.b, self.a * other.b + self.b * other.a)

    def to_float(self) -> float:
        return self.a + self.b * SQRT2


@dataclass(frozen=True)
class ZOmega:
    """Exact element c0 + c1*omega + c2*omega^2 + c3*omega^3 in Z[omega], omega = exp(i*pi/4)."""

    c0: int
    c1: int
    c2: int
    c3: int

    def __add__(self, other: "ZOmega") -> "ZOmega":
        return ZOmega(self.c0 + other.c0, self.c1 + other.c1, self.c2 + other.c2, self.c3 + other.c3)

    def __sub__(self, other: "ZOmega") -> "ZOmega":
        return ZOmega(self.c0 - other.c0, self.c1 - other.c1, self.c2 - other.c2, self.c3 - other.c3)

    def __neg__(self) -> "ZOmega":
        return ZOmega(-self.c0, -self.c1, -self.c2, -self.c3)

    def __mul__(self, other: "ZOmega") -> "ZOmega":
        a0, a1, a2, a3 = self.c0, self.c1, self.c2, self.c3
        b0, b1, b2, b3 = other.c0, other.c1, other.c2, other.c3
        return ZOmega(
            a0 * b0 - a1 * b3 - a2 * b2 - a3 * b1,
            a0 * b1 + a1 * b0 - a2 * b3 - a3 * b2,
            a0 * b2 + a1 * b1 + a2 * b0 - a3 * b3,
            a0 * b3 + a1 * b2 + a2 * b1 + a3 * b0,
        )

    def conj(self) -> "ZOmega":
        return ZOmega(self.c0, -self.c3, -self.c2, -self.c1)

    def abs_sq_zsqrt2(self) -> ZSqrt2:
        """Exact |x|^2 in Z[sqrt(2)] (proved in Lean: FieldChainControl.ZOmega.mul_conj_eq_lift_absSq)."""
        c0, c1, c2, c3 = self.c0, self.c1, self.c2, self.c3
        return ZSqrt2(
            c0 * c0 + c1 * c1 + c2 * c2 + c3 * c3,
            c0 * c1 + c1 * c2 + c2 * c3 - c3 * c0,
        )

    def is_zero(self) -> bool:
        return self.c0 == 0 and self.c1 == 0 and self.c2 == 0 and self.c3 == 0

    def is_divisible_by_sqrt2(self) -> bool:
        """Exact (sqrt(2))-valuation divisibility test in Z[omega]."""
        return ((self.c0 + self.c2) & 1) == 0 and ((self.c1 + self.c3) & 1) == 0

    def div_sqrt2(self) -> "ZOmega":
        """Exact division by sqrt(2) = omega - omega^3 (proved in Lean: ZOmega.sqrt2_mul_divSqrt2)."""
        assert self.is_divisible_by_sqrt2()
        return ZOmega(
            (self.c1 - self.c3) >> 1,
            (self.c0 + self.c2) >> 1,
            (self.c1 + self.c3) >> 1,
            (self.c2 - self.c0) >> 1,
        )

    def mul_sqrt2(self) -> "ZOmega":
        """Exact multiplication by sqrt(2) = omega - omega^3 (matches Lean ZOmega.mul)."""
        return ZOmega(
            self.c1 - self.c3,
            self.c0 + self.c2,
            self.c1 + self.c3,
            self.c2 - self.c0,
        )

    def to_complex(self) -> complex:
        # omega = (1 + i)/sqrt(2), omega^2 = i, omega^3 = (-1 + i)/sqrt(2)
        re = self.c0 + (self.c1 - self.c3) * INV_SQRT2
        im = self.c2 + (self.c1 + self.c3) * INV_SQRT2
        return complex(re, im)


Z_ZERO = ZOmega(0, 0, 0, 0)
Z_ONE = ZOmega(1, 0, 0, 0)
Z_OMEGA = ZOmega(0, 1, 0, 0)
Z_I = ZOmega(0, 0, 1, 0)
Z_SQRT2 = ZOmega(0, 1, 0, -1)


@dataclass(frozen=True)
class DyadicZOmega:
    """Exact element `val / (sqrt(2))^k` in Z[omega, 1/sqrt(2)] with canonical prime-valuation reduction."""

    val: ZOmega
    k: int = 0

    def reduce(self) -> "DyadicZOmega":
        if self.val.is_zero():
            return DyadicZOmega(Z_ZERO, 0)
        v = self.val
        k = self.k
        while k > 0 and v.is_divisible_by_sqrt2():
            v = v.div_sqrt2()
            k -= 1
        return DyadicZOmega(v, k)

    def _align(self, other: "DyadicZOmega") -> tuple[ZOmega, ZOmega, int]:
        if self.k == other.k:
            return self.val, other.val, self.k
        if self.k < other.k:
            v = self.val
            for _ in range(other.k - self.k):
                v = v.mul_sqrt2()
            return v, other.val, other.k
        v = other.val
        for _ in range(self.k - other.k):
            v = v.mul_sqrt2()
        return self.val, v, self.k

    def __add__(self, other: "DyadicZOmega") -> "DyadicZOmega":
        a, b, k = self._align(other)
        return DyadicZOmega(a + b, k).reduce()

    def __sub__(self, other: "DyadicZOmega") -> "DyadicZOmega":
        a, b, k = self._align(other)
        return DyadicZOmega(a - b, k).reduce()

    def __neg__(self) -> "DyadicZOmega":
        return DyadicZOmega(-self.val, self.k)

    def __mul__(self, other: "DyadicZOmega") -> "DyadicZOmega":
        if self.val.is_zero() or other.val.is_zero():
            return DyadicZOmega(Z_ZERO, 0)
        return DyadicZOmega(self.val * other.val, self.k + other.k).reduce()

    def conj(self) -> "DyadicZOmega":
        return DyadicZOmega(self.val.conj(), self.k)

    def abs_sq_float(self) -> float:
        sq = self.val.abs_sq_zsqrt2().to_float()
        return sq / (2.0 ** self.k)

    def to_complex(self) -> complex:
        return self.val.to_complex() / (SQRT2 ** self.k)

    @property
    def bit_width(self) -> int:
        return max(
            self.val.c0.bit_length(),
            self.val.c1.bit_length(),
            self.val.c2.bit_length(),
            self.val.c3.bit_length(),
        )


D_ZERO = DyadicZOmega(Z_ZERO, 0)
D_ONE = DyadicZOmega(Z_ONE, 0)
D_NEG1 = DyadicZOmega(ZOmega(-1, 0, 0, 0), 0)
D_I = DyadicZOmega(Z_I, 0)
D_NEG_I = DyadicZOmega(-Z_I, 0)
D_OMEGA = DyadicZOmega(Z_OMEGA, 0)
D_OMEGA_CONJ = DyadicZOmega(Z_OMEGA.conj(), 0)
D_INV_SQRT2 = DyadicZOmega(Z_ONE, 1)
D_NEG_INV_SQRT2 = DyadicZOmega(ZOmega(-1, 0, 0, 0), 1)


class EncodedUnitaryMatrix:
    """Exact d x d unitary matrix over Z[omega, 1/sqrt(2)] with guaranteed 0 conformal norm defect."""

    def __init__(self, entries: list[list[DyadicZOmega]]):
        self.d = len(entries)
        self.entries = entries

    @classmethod
    def identity(cls, d: int) -> "EncodedUnitaryMatrix":
        return cls([[D_ONE if i == j else D_ZERO for j in range(d)] for i in range(d)])

    def __matmul__(self, other: "EncodedUnitaryMatrix") -> "EncodedUnitaryMatrix":
        assert self.d == other.d
        d = self.d
        out = []
        for i in range(d):
            row = []
            for j in range(d):
                acc = D_ZERO
                for m in range(d):
                    a = self.entries[i][m]
                    b = other.entries[m][j]
                    if not a.val.is_zero() and not b.val.is_zero():
                        acc = acc + (a * b)
                row.append(acc.reduce())
            out.append(row)
        return EncodedUnitaryMatrix(out)

    def dagger(self) -> "EncodedUnitaryMatrix":
        return EncodedUnitaryMatrix([[self.entries[j][i].conj() for j in range(self.d)] for i in range(self.d)])

    def is_exact_unitary(self) -> bool:
        """Exact algebraic check: U^dagger @ U == I with zero tolerance."""
        prod = self.dagger() @ self
        for i in range(self.d):
            for j in range(self.d):
                target = D_ONE if i == j else D_ZERO
                if prod.entries[i][j].reduce() != target:
                    return False
        return True

    def unitarity_defect_float(self) -> float:
        """Floating-point Frobenius norm of U^dagger U - I (exact 0.0 when algebraic check holds)."""
        if self.is_exact_unitary():
            return 0.0
        M = self.to_complex_numpy()
        return float(np.linalg.norm(M.conj().T @ M - np.eye(self.d)))

    def max_valuation_k(self) -> int:
        return max(e.k for row in self.entries for e in row)

    def max_coeff_bits(self) -> int:
        return max(e.bit_width for row in self.entries for e in row)

    def to_complex_numpy(self) -> np.ndarray:
        out = np.zeros((self.d, self.d), dtype=np.complex128)
        for i in range(self.d):
            for j in range(self.d):
                out[i, j] = self.entries[i][j].to_complex()
        return out

    def born_probs_from_zero(self) -> np.ndarray:
        """Exact Born probabilities P(x) = |U_{x,0}|^2 for initial state |0...0>."""
        return np.array([self.entries[i][0].abs_sq_float() for i in range(self.d)], dtype=np.float64)

    @classmethod
    def kron(cls, A: "EncodedUnitaryMatrix", B: "EncodedUnitaryMatrix") -> "EncodedUnitaryMatrix":
        dA, dB = A.d, B.d
        out = [[D_ZERO for _ in range(dA * dB)] for _ in range(dA * dB)]
        for i in range(dA):
            for j in range(dA):
                a = A.entries[i][j]
                if a.val.is_zero():
                    continue
                for p in range(dB):
                    for q in range(dB):
                        b = B.entries[p][q]
                        if not b.val.is_zero():
                            out[i * dB + p][j * dB + q] = (a * b).reduce()
        return cls(out)


def encoded_gate_1q(name: str) -> EncodedUnitaryMatrix:
    """Exact 2x2 Clifford+T gate in M_2(Z[omega, 1/sqrt(2)])."""
    if name == "I":
        return EncodedUnitaryMatrix.identity(2)
    if name == "X":
        return EncodedUnitaryMatrix([[D_ZERO, D_ONE], [D_ONE, D_ZERO]])
    if name == "Y":
        return EncodedUnitaryMatrix([[D_ZERO, D_NEG_I], [D_I, D_ZERO]])
    if name == "Z":
        return EncodedUnitaryMatrix([[D_ONE, D_ZERO], [D_ZERO, D_NEG1]])
    if name == "H":
        return EncodedUnitaryMatrix([[D_INV_SQRT2, D_INV_SQRT2], [D_INV_SQRT2, D_NEG_INV_SQRT2]])
    if name == "S":
        return EncodedUnitaryMatrix([[D_ONE, D_ZERO], [D_ZERO, D_I]])
    if name == "Sdg":
        return EncodedUnitaryMatrix([[D_ONE, D_ZERO], [D_ZERO, D_NEG_I]])
    if name == "T":
        return EncodedUnitaryMatrix([[D_ONE, D_ZERO], [D_ZERO, D_OMEGA]])
    if name == "Tdg":
        return EncodedUnitaryMatrix([[D_ONE, D_ZERO], [D_ZERO, D_OMEGA_CONJ]])
    raise ValueError(f"Unknown 1-qubit Clifford+T gate: {name}")


def encoded_gate_2q(name: str) -> EncodedUnitaryMatrix:
    """Exact 4x4 2-qubit Clifford+T gate in M_4(Z[omega, 1/sqrt(2)])."""
    I1 = encoded_gate_1q("I")
    if name == "CNOT":
        return EncodedUnitaryMatrix([
            [D_ONE, D_ZERO, D_ZERO, D_ZERO],
            [D_ZERO, D_ONE, D_ZERO, D_ZERO],
            [D_ZERO, D_ZERO, D_ZERO, D_ONE],
            [D_ZERO, D_ZERO, D_ONE, D_ZERO],
        ])
    if name == "CZ":
        return EncodedUnitaryMatrix([
            [D_ONE, D_ZERO, D_ZERO, D_ZERO],
            [D_ZERO, D_ONE, D_ZERO, D_ZERO],
            [D_ZERO, D_ZERO, D_ONE, D_ZERO],
            [D_ZERO, D_ZERO, D_ZERO, D_NEG1],
        ])
    if name == "SWAP":
        return EncodedUnitaryMatrix([
            [D_ONE, D_ZERO, D_ZERO, D_ZERO],
            [D_ZERO, D_ZERO, D_ONE, D_ZERO],
            [D_ZERO, D_ONE, D_ZERO, D_ZERO],
            [D_ZERO, D_ZERO, D_ZERO, D_ONE],
        ])
    if name.endswith("0"):
        return EncodedUnitaryMatrix.kron(encoded_gate_1q(name[:-1]), I1)
    if name.endswith("1"):
        return EncodedUnitaryMatrix.kron(I1, encoded_gate_1q(name[:-1]))
    raise ValueError(f"Unknown 2-qubit gate: {name}")


def associative_tree_reduce_encoded(gates: Sequence[EncodedUnitaryMatrix]) -> EncodedUnitaryMatrix:
    """Exact O(log T)-depth binary-tree associative reduction of encoded unitaries: U_T ... U_1.

    Uses left-action convention (later @ earlier), matching `hyperworld.scan.prefix_scan`.
    """
    if not gates:
        raise ValueError("Empty gate sequence")
    level = list(gates)
    while len(level) > 1:
        nxt = []
        i = 0
        while i + 1 < len(level):
            nxt.append(level[i + 1] @ level[i])
            i += 2
        if i < len(level):
            nxt.append(level[i])
        level = nxt
    return level[0]


# ==============================================================================
# Float <-> Encoded Ring Converter & GPU Batched Conformal Bridge
# ==============================================================================
class FloatToEncodedBridge:
    """Bridges direct floating-point CUDA quaternion/unitary engines into exact encoded algebraic form.

    Two operational modes:
    1. **Exact Clifford+T Encoded Mode (`encode_word_1q` / `encode_word_2q`)**:
       Replaces float32/float64 matrix products with exact `Z[omega, 1/sqrt(2)]` binary-tree
       associative reduction — guaranteed 0.0 conformal unitarity defect at every depth T.
    2. **CUDA Chunk-Snapped Conformal Mode (`cuda_conformal_scan_1q`)**:
       Runs the fused RTX CUDA quaternion scan (`hyperworld.cuda.prefix_product`) inside chunks of
       size `c` (where `c * chord(eps) < r`, the Lean-verified `FieldChainControl.chunk_snap_zero_control`
       regime), and snaps/projects states onto the exact zero-defect lattice (`2O` Clifford or exact
       unit-norm `S^3`) at every chunk boundary so drift never accumulates over T = 16,384+ steps.
    """

    def __init__(self, device: torch.device | str | None = None):
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        G_cliff = qb.clifford_group()
        self._cliff_protos_np = G_cliff.elems[G_cliff.classes()[1]]
        self._cliff_protos_t = torch.as_tensor(self._cliff_protos_np, dtype=torch.float32, device=self.device)
        self.clifford_radius_r = qb.chord_radius(G_cliff)

    @staticmethod
    def _zomega_int64_mul_batch(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Vectorized GPU/CPU Z[omega] multiplication on int64 tensors of shape (..., 4)."""
        a0, a1, a2, a3 = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
        b0, b1, b2, b3 = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
        return torch.stack(
            (
                a0 * b0 - a1 * b3 - a2 * b2 - a3 * b1,
                a0 * b1 + a1 * b0 - a2 * b3 - a3 * b2,
                a0 * b2 + a1 * b1 + a2 * b0 - a3 * b3,
                a0 * b3 + a1 * b2 + a2 * b1 + a3 * b0,
            ),
            dim=-1,
        )

    def gpu_encoded_zomega_matmul_2x2(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        """Exact int64 GPU batched 2x2 matrix multiply over Z[omega]: shape (..., 2, 2, 4)."""
        out = torch.zeros_like(A)
        for i in range(2):
            for j in range(2):
                out[..., i, j, :] = (
                    self._zomega_int64_mul_batch(A[..., i, 0, :], B[..., 0, j, :])
                    + self._zomega_int64_mul_batch(A[..., i, 1, :], B[..., 1, j, :])
                )
        return out

    def gpu_encoded_scan_1q_exact_chunked(
        self, gate_names: Sequence[str], chunk_size: int = 8
    ) -> tuple[EncodedUnitaryMatrix, dict]:
        """Hybrid GPU int64 Z[omega] intra-chunk scan + exact arbitrary-precision inter-chunk reduction.

        Within each chunk of `chunk_size` gates (<= 8), exact int64 Z[omega] arithmetic cannot overflow
        (max coefficient <= 2^12 << 2^62), enabling massively parallel GPU execution; across chunks,
        prime-valuation cancellation (`reduce()`) keeps arbitrary-depth circuits strictly exact!
        """
        # Build lookup table for int64 Z[omega] (numerator) and sqrt(2)-exponent k
        # H has k=1, all others have k=0.
        lut_num = {}
        lut_k = {}
        for g in ("I", "X", "Y", "Z", "H", "S", "Sdg", "T", "Tdg"):
            mat = encoded_gate_1q(g)
            k_max = mat.max_valuation_k()
            arr = np.zeros((2, 2, 4), dtype=np.int64)
            for i in range(2):
                for j in range(2):
                    e = mat.entries[i][j]
                    v = e.val
                    for _ in range(k_max - e.k):
                        v = v.mul_sqrt2()
                    arr[i, j] = [v.c0, v.c1, v.c2, v.c3]
            lut_num[g] = arr
            lut_k[g] = k_max

        T = len(gate_names)
        n_chunks = (T + chunk_size - 1) // chunk_size
        pad = n_chunks * chunk_size - T
        padded = list(gate_names) + ["I"] * pad

        num_np = np.stack([lut_num[g] for g in padded], axis=0).reshape(n_chunks, chunk_size, 2, 2, 4)
        k_np = np.array([lut_k[g] for g in padded], dtype=np.int64).reshape(n_chunks, chunk_size)
        chunk_k = k_np.sum(axis=1)

        # Batched GPU int64 parallel tree reduction inside ALL chunks simultaneously
        cur = torch.as_tensor(num_np, dtype=torch.int64, device=self.device)  # (n_chunks, c, 2, 2, 4)
        while cur.shape[1] > 1:
            if cur.shape[1] % 2 == 1:
                ident = torch.zeros((cur.shape[0], 1, 2, 2, 4), dtype=torch.int64, device=self.device)
                ident[:, 0, 0, 0, 0] = 1
                ident[:, 0, 1, 1, 0] = 1
                cur = torch.cat([cur, ident], dim=1)
            cur = self.gpu_encoded_zomega_matmul_2x2(cur[:, 1::2], cur[:, 0::2])
        chunk_mats_np = cur[:, 0].cpu().numpy()  # (n_chunks, 2, 2, 4)

        # Lift GPU chunk matrices into arbitrary-precision DyadicZOmega with valuation reduction
        enc_chunks = []
        for idx in range(n_chunks):
            ck = int(chunk_k[idx])
            rows = []
            for i in range(2):
                row = []
                for j in range(2):
                    c0, c1, c2, c3 = (int(v) for v in chunk_mats_np[idx, i, j])
                    row.append(DyadicZOmega(ZOmega(c0, c1, c2, c3), ck).reduce())
                rows.append(row)
            enc_chunks.append(EncodedUnitaryMatrix(rows))

        final_U = associative_tree_reduce_encoded(enc_chunks)
        info = {
            "depth_T": T,
            "gpu_int64_chunks": n_chunks,
            "exact_unitary": final_U.is_exact_unitary(),
            "unitarity_defect": final_U.unitarity_defect_float(),
            "final_sqrt2_valuation_k": final_U.max_valuation_k(),
            "max_coeff_bits": final_U.max_coeff_bits(),
        }
        return final_U, info

    def cuda_conformal_scan_1q(
        self,
        q_gates: torch.Tensor,
        chunk_size: int = 32,
        snap_mode: str = "unit",
    ) -> tuple[torch.Tensor, dict]:
        """Run fused CUDA quaternion scan with FieldChain Zero-Point Control at every chunk boundary.

        Args:
            q_gates: (B, T, 4) float32 unit-quaternion gate sequence on `self.device`.
            chunk_size: chunk length `c` between conformal zero-point resets.
            snap_mode:
                - 'clifford_2O': snaps to exact 2O Clifford lattice (zero error whenever c * chord < r).
                - 'unit': re-projects onto exact unit sphere S^3 (`|normSq - 1| -> 0`) for universal SU(2).
        Returns:
            final_states: (B, 4) final unit quaternions.
            telemetry: conformal defect before/after control and snap count.
        """
        B, T, _ = q_gates.shape
        use_cuda_ext = self.device.type == "cuda" and hwc.available()
        state = torch.zeros((B, 4), dtype=torch.float32, device=self.device)
        state[:, 0] = 1.0

        max_defect_pre_snap = 0.0
        max_defect_post_snap = 0.0
        snaps = 0

        for start in range(0, T, chunk_size):
            seg = q_gates[:, start : start + chunk_size]
            if use_cuda_ext:
                prod = hwc.prefix_product(seg.unsqueeze(2)).squeeze(2)[:, -1]
            else:
                prod = prefix_scan(seg, qmul)[:, -1]
            state = qmul(prod, state)
            pre_def = float((state.pow(2).sum(dim=-1) - 1.0).abs().max().item())
            max_defect_pre_snap = max(max_defect_pre_snap, pre_def)

            if snap_mode == "clifford_2O":
                # Project onto exact 2O lattice (guaranteed exact when c * chord(eps) < r)
                idx = (state @ self._cliff_protos_t.T).abs().argmax(dim=-1)
                state = self._cliff_protos_t[idx]
            else:
                # Re-project strictly onto zero-defect sphere S^3
                state = state / state.norm(dim=-1, keepdim=True).clamp_min(1e-12)

            post_def = float((state.pow(2).sum(dim=-1) - 1.0).abs().max().item())
            max_defect_post_snap = max(max_defect_post_snap, post_def)
            snaps += 1

        return state, {
            "backend": "hyperworld.cuda.prefix_product" if use_cuda_ext else "hyperworld.scan.prefix_scan",
            "snap_mode": snap_mode,
            "chunk_size": chunk_size,
            "num_snaps": snaps,
            "max_norm_defect_pre_snap": max_defect_pre_snap,
            "max_norm_defect_post_snap": max_defect_post_snap,
        }
