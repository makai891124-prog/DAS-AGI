"""Algebraic-structure-aware multi-substrate quantum-classical router.

Automatically inspects a circuit specification and dispatches to the mathematically optimal
substrate across @makai891124-prog's open-source primitives:

  1. SU2_CUDA          : 1-qubit fused CUDA quaternion scan (`hyperworld.cuda`, ~9B gates/s)
  2. ENCODED_ZOMEGA    : 1- or 2-qubit exact Z[omega, 1/sqrt(2)] encoded ring (0.0 unitarity defect)
  3. SO8_OCTONION      : 2-qubit exact U(4) -> SO(8) GPU associative matrix scan (`hyperworld.scan`)
  4. SO2N_MATCHGATE    : n-qubit free-fermion Spin(2n) -> SO(2n) polynomial GPU scan (`das_agi.clifford`)
  5. F2_CLIFFORD       : n-qubit (up to 1024+) float-free 64-bit bit-sliced F_2 stabilizer (`btec` style)
  6. MPS_ADAPTIVE      : dynamic-rank mixed-canonical MPS (`H2Q` Rank-8 + `QRLM-CUDA` Dynamic Rank Growth)
  7. GPU_STATEVECTOR   : exact fallback for small high-entanglement non-Clifford cores (n <= 26)
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np
import torch

from hyperworld import cuda as hwc
from hyperworld import qubit as qb
from hyperworld.algebra import qmul
from hyperworld.scan import prefix_scan

from .encoded_ring import (
    EncodedUnitaryMatrix,
    FloatToEncodedBridge,
    associative_tree_reduce_encoded,
    encoded_gate_1q,
    encoded_gate_2q,
)
from .pauli_propagator import PauliPropagationEngine
from .so2n_fast import apply_givens_single_so2n, polar_zero_point_reset, readout_z_from_so2n

CLIFFORD_GATES = frozenset({"I", "X", "Y", "Z", "H", "S", "Sdg", "CNOT", "CZ", "SWAP"})
CLIFFORD_T_GATES = CLIFFORD_GATES | frozenset({"T", "Tdg"})
CONTINUOUS_PAULI_GATES = frozenset({"RX", "RY", "RZ", "RXX", "RYY", "RZZ", "DEPOL_1Q", "DEPOL_ALL"})


class Substrate(str, Enum):
    SU2_CUDA = "SU2_CUDA"
    ENCODED_ZOMEGA = "ENCODED_ZOMEGA"
    SO8_OCTONION = "SO8_OCTONION"
    SO2N_MATCHGATE = "SO2N_MATCHGATE"
    F2_CLIFFORD = "F2_CLIFFORD"
    PAULI_PROP = "PAULI_PROP"
    MPS_ADAPTIVE = "MPS_ADAPTIVE"
    GPU_STATEVECTOR = "GPU_STATEVECTOR"


@dataclass
class CircuitSpec:
    """Declarative quantum circuit description for automatic substrate routing.

    Each gate tuple is:
      - (name, (q,)) for 1-qubit named gates ('H','S','T','Tdg','X','Y','Z','I')
      - (name, (q0, q1)) for 2-qubit named gates ('CNOT','CZ','SWAP')
      - ('SU2', (q,), quat4) for arbitrary 1-qubit unit-quaternion gate
      - ('ROTOR', (i, j), theta) for Spin(2n) Matchgate / Clifford rotor in SO(2n)
      - ('RX'|'RY'|'RZ', (q,), theta) or ('DEPOL_ALL', (), gamma) for noisy/non-Clifford Pauli Propagation
    """

    n_qubits: int
    gates: list[tuple]
    require_exact_encoding: bool = False
    max_mps_chi: int = 64
    mps_chi_init: int = 8
    mps_trunc_tol: float = 1e-4
    pauli_observable: tuple[int, str] | None = None
    observable: tuple[int, str] | None = None
    depolarizing_gamma: float = 0.0
    pauli_max_terms: int = 15000
    pauli_max_weight: int | None = None
    pauli_min_coeff: float = 1e-5


@dataclass
class ExecutionReport:
    substrate: Substrate
    n_qubits: int
    n_gates: int
    runtime_ms: float
    exact_algebraic: bool
    unitarity_defect: float
    telemetry: dict[str, Any] = field(default_factory=dict)
    result: Any = None


# ==============================================================================
# Float-Free 64-Bit Bit-Sliced F_2 Clifford Stabilizer Engine (BTEC Philosophy)
# ==============================================================================
class BitSlicedCliffordTableau:
    """Zero-floating-point Aaronson-Gottesman stabilizer tableau packed into uint64 words."""

    def __init__(self, n: int):
        self.n = n
        self.words = (n + 63) // 64
        self.x = np.zeros((2 * n, self.words), dtype=np.uint64)
        self.z = np.zeros((2 * n, self.words), dtype=np.uint64)
        self.r = np.zeros(2 * n, dtype=np.uint8)
        for i in range(n):
            w, b = i >> 6, np.uint64(1 << (i & 63))
            self.x[i, w] = b
            self.z[n + i, w] = b

    def h(self, q: int) -> None:
        w, mask = q >> 6, np.uint64(1 << (q & 63))
        xq = ((self.x[:, w] & mask) != 0).astype(np.uint8)
        zq = ((self.z[:, w] & mask) != 0).astype(np.uint8)
        self.r ^= xq & zq
        diff = (self.x[:, w] ^ self.z[:, w]) & mask
        self.x[:, w] ^= diff
        self.z[:, w] ^= diff

    def s(self, q: int) -> None:
        w, mask = q >> 6, np.uint64(1 << (q & 63))
        xq = ((self.x[:, w] & mask) != 0).astype(np.uint8)
        zq = ((self.z[:, w] & mask) != 0).astype(np.uint8)
        self.r ^= xq & zq
        self.z[:, w] ^= self.x[:, w] & mask

    def sdg(self, q: int) -> None:
        self.s(q)
        self.z_gate(q)

    def x_gate(self, q: int) -> None:
        w, mask = q >> 6, np.uint64(1 << (q & 63))
        zq = ((self.z[:, w] & mask) != 0).astype(np.uint8)
        self.r ^= zq

    def z_gate(self, q: int) -> None:
        w, mask = q >> 6, np.uint64(1 << (q & 63))
        xq = ((self.x[:, w] & mask) != 0).astype(np.uint8)
        self.r ^= xq

    def y_gate(self, q: int) -> None:
        self.x_gate(q)
        self.z_gate(q)

    def cnot(self, c: int, t: int) -> None:
        wc, mc = c >> 6, np.uint64(1 << (c & 63))
        wt, mt = t >> 6, np.uint64(1 << (t & 63))
        xc = ((self.x[:, wc] & mc) != 0).astype(np.uint8)
        zc = ((self.z[:, wc] & mc) != 0).astype(np.uint8)
        xt = ((self.x[:, wt] & mt) != 0).astype(np.uint8)
        zt = ((self.z[:, wt] & mt) != 0).astype(np.uint8)
        self.r ^= xc & zt & (xt ^ zc ^ 1)
        self.x[:, wt] ^= xc.astype(np.uint64) * mt
        self.z[:, wc] ^= zt.astype(np.uint64) * mc

    def cz(self, a: int, b: int) -> None:
        self.h(b)
        self.cnot(a, b)
        self.h(b)

    def swap(self, a: int, b: int) -> None:
        self.cnot(a, b)
        self.cnot(b, a)
        self.cnot(a, b)

    def z_expectation(self, q: int) -> float:
        w, mask = q >> 6, np.uint64(1 << (q & 63))
        if np.any((self.x[self.n :, w] & mask) != 0):
            return 0.0
        destab_x = (self.x[: self.n, w] & mask) != 0
        acc_x = np.zeros(self.words, dtype=np.uint64)
        acc_z = np.zeros(self.words, dtype=np.uint64)
        phase2 = 0
        for idx in np.flatnonzero(destab_x):
            x1, z1 = self.x[self.n + idx], self.z[self.n + idx]
            x2, z2 = acc_x, acc_z
            pos = ((x1 & ~z1) & (x2 & z2)) | ((~x1 & z1) & (x2 & ~z2)) | ((x1 & z1) & (~x2 & z2))
            neg = ((x1 & ~z1) & (~x2 & z2)) | ((~x1 & z1) & (x2 & z2)) | ((x1 & z1) & (x2 & ~z2))
            cnt = sum(int(v).bit_count() for v in pos) - sum(int(v).bit_count() for v in neg)
            phase2 = (phase2 + 2 * int(self.r[self.n + idx]) + cnt) % 4
            acc_x ^= x1
            acc_z ^= z1
        return 1.0 if phase2 == 0 else -1.0

    def memory_kb(self) -> float:
        return (self.x.nbytes + self.z.nbytes + self.r.nbytes) / 1024.0


# ==============================================================================
# Adaptive Dynamic-Rank Mixed-Canonical MPS (H2Q Rank-8 + QRLM-CUDA Dynamic Growth)
# ==============================================================================
class AdaptiveMPSSimulator:
    """Mixed-canonical MPS starting at `chi_init` (H2Q Rank-8) and dynamically growing rank
    up to `chi_max` whenever SVD truncation residual exceeds `trunc_tol`.
    """

    def __init__(
        self,
        n: int,
        chi_init: int = 8,
        chi_max: int = 64,
        trunc_tol: float = 1e-4,
        device: torch.device | str = "cpu",
    ):
        self.n = n
        self.chi_current = chi_init
        self.chi_max = chi_max
        self.trunc_tol = trunc_tol
        self.device = torch.device(device)
        self.tensors = []
        for _ in range(n):
            t = torch.zeros((1, 2, 1), dtype=torch.complex64, device=self.device)
            t[0, 0, 0] = 1.0
            self.tensors.append(t)
        self.center = 0
        self.rank_growth_events = 0
        self.max_trunc_err = 0.0
        self.max_entanglement_ebits = 0.0

    def _move_center(self, target: int) -> None:
        while self.center < target:
            i = self.center
            A = self.tensors[i]
            cL, d, cR = A.shape
            Q, R = torch.linalg.qr(A.reshape(cL * d, cR), mode="reduced")
            self.tensors[i] = Q.reshape(cL, d, Q.shape[1])
            self.tensors[i + 1] = torch.einsum("ab,bdr->adr", R, self.tensors[i + 1])
            self.center += 1
        while self.center > target:
            i = self.center
            A = self.tensors[i]
            cL, d, cR = A.shape
            Q, R = torch.linalg.qr(A.reshape(cL, d * cR).T, mode="reduced")
            self.tensors[i] = Q.T.reshape(Q.shape[1], d, cR)
            self.tensors[i - 1] = torch.einsum("ldb,ba->lda", self.tensors[i - 1], R.T)
            self.center -= 1

    def apply_1q(self, U: torch.Tensor, q: int) -> None:
        self.tensors[q] = torch.einsum("pq,lqr->lpr", U, self.tensors[q])

    def apply_2q_adjacent(self, U2: torch.Tensor, q: int) -> None:
        self._move_center(q)
        A, B = self.tensors[q], self.tensors[q + 1]
        cL, _, _ = A.shape
        _, _, cR = B.shape
        theta = torch.einsum("lpm,mqr->lpqr", A, B)
        theta = torch.einsum("abpq,lpqr->labr", U2.reshape(2, 2, 2, 2), theta).reshape(cL * 2, 2 * cR)
        u, s, vh = torch.linalg.svd(theta, full_matrices=False)
        # Measure exact bond entanglement entropy before truncation
        p = (s.double() ** 2)
        p_sum = p.sum()
        if p_sum > 0:
            p = p / p_sum
            p = p[p > 1e-15]
            ebits = float(-(p * torch.log2(p)).sum().item())
            self.max_entanglement_ebits = max(self.max_entanglement_ebits, ebits)

        # Dynamic Rank Growth (QRLM-CUDA principle): if tail weight exceeds trunc_tol, grow chi_current
        s_sq = s.double() ** 2
        total_sq = float(s_sq.sum().item()) + 1e-30
        k = min(self.chi_current, s.shape[0])
        tail_err = float(s_sq[k:].sum().item() / total_sq) if k < s.shape[0] else 0.0
        while tail_err > self.trunc_tol and self.chi_current < self.chi_max and k < s.shape[0]:
            self.chi_current = min(self.chi_max, self.chi_current * 2)
            self.rank_growth_events += 1
            k = min(self.chi_current, s.shape[0])
            tail_err = float(s_sq[k:].sum().item() / total_sq) if k < s.shape[0] else 0.0

        self.max_trunc_err = max(self.max_trunc_err, tail_err)
        u, s, vh = u[:, :k], s[:k], vh[:k, :]
        sn = torch.linalg.norm(s)
        if sn > 0:
            s = s / sn
        self.tensors[q] = u.reshape(cL, 2, k)
        self.tensors[q + 1] = (s[:, None].to(vh.dtype) * vh).reshape(k, 2, cR)
        self.center = q + 1

    def apply_2q(self, U2: torch.Tensor, q0: int, q1: int) -> None:
        """Apply a 2-qubit gate on arbitrary (q0, q1) via SWAP routing."""
        if q0 == q1:
            raise ValueError("Two-qubit gate requires distinct qubits")
        SWAP = torch.tensor(
            [[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]],
            dtype=torch.complex64,
            device=self.device,
        )
        flipped = q0 > q1
        if flipped:
            q0, q1 = q1, q0
            U2 = SWAP @ U2 @ SWAP
        for k in range(q1 - 1, q0, -1):
            self.apply_2q_adjacent(SWAP, k)
        self.apply_2q_adjacent(U2, q0)
        for k in range(q0 + 1, q1):
            self.apply_2q_adjacent(SWAP, k)

    def max_active_bond(self) -> int:
        return max(max(t.shape[0], t.shape[2]) for t in self.tensors)

    def to_statevector(self) -> torch.Tensor:
        v = self.tensors[0]
        for i in range(1, self.n):
            v = torch.einsum("...m,mqr->...qr", v, self.tensors[i])
        v = v.reshape(-1)
        return v / torch.linalg.norm(v)


# ==============================================================================
# Multi-Substrate Algebraic Router
# ==============================================================================
class QuantumRouter:
    """Automatically classifies and dispatches circuits to the optimal algebraic substrate."""

    def __init__(self, device: torch.device | str | None = None):
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        self.bridge = FloatToEncodedBridge(device=self.device)

    def select_substrate(self, spec: CircuitSpec) -> Substrate:
        gate_names = {g[0] for g in spec.gates}
        if spec.depolarizing_gamma > 0.0 or "DEPOL_ALL" in gate_names or "DEPOL_1Q" in gate_names:
            return Substrate.PAULI_PROP
        if spec.observable is not None or (spec.pauli_observable is not None and spec.n_qubits >= 24):
            return Substrate.PAULI_PROP
        if gate_names == {"ROTOR"}:
            return Substrate.SO2N_MATCHGATE
        if gate_names.intersection(CONTINUOUS_PAULI_GATES):
            if gate_names.issubset({"RZ", "RXX", "RYY"}) and spec.n_qubits > 2 and spec.pauli_observable is None:
                return Substrate.SO2N_MATCHGATE
            return Substrate.PAULI_PROP
        if spec.n_qubits == 1:
            if spec.require_exact_encoding and gate_names.issubset(CLIFFORD_T_GATES):
                return Substrate.ENCODED_ZOMEGA
            return Substrate.SU2_CUDA
        if gate_names.issubset(CLIFFORD_GATES):
            if spec.n_qubits == 2 and spec.require_exact_encoding:
                return Substrate.ENCODED_ZOMEGA
            return Substrate.F2_CLIFFORD
        if spec.n_qubits == 2:
            if spec.require_exact_encoding and gate_names.issubset(CLIFFORD_T_GATES):
                return Substrate.ENCODED_ZOMEGA
            return Substrate.SO8_OCTONION
        # General non-Clifford multi-qubit circuits: prefer adaptive MPS for n > 14 or low-rank requested
        if spec.n_qubits > 14:
            return Substrate.MPS_ADAPTIVE
        return Substrate.MPS_ADAPTIVE if spec.max_mps_chi < (1 << (spec.n_qubits // 2)) else Substrate.GPU_STATEVECTOR

    def _named_1q_matrix(self, name: str) -> np.ndarray:
        if name in ("I", "X", "Y", "Z", "H", "S", "Sdg", "T", "Tdg"):
            return encoded_gate_1q(name).to_complex_numpy()
        raise ValueError(f"Unsupported 1q gate: {name}")

    def _named_2q_matrix(self, name: str) -> np.ndarray:
        if name in ("CNOT", "CZ", "SWAP"):
            return encoded_gate_2q(name).to_complex_numpy()
        raise ValueError(f"Unsupported 2q gate: {name}")

    def execute(self, spec: CircuitSpec, force_substrate: Substrate | None = None) -> ExecutionReport:
        sub = force_substrate or self.select_substrate(spec)
        t0 = time.perf_counter()

        if sub == Substrate.ENCODED_ZOMEGA:
            return self._run_encoded_zomega(spec, t0)
        if sub == Substrate.SU2_CUDA:
            return self._run_su2_cuda(spec, t0)
        if sub == Substrate.SO8_OCTONION:
            return self._run_so8_octonion(spec, t0)
        if sub == Substrate.SO2N_MATCHGATE:
            return self._run_so2n_matchgate(spec, t0)
        if sub == Substrate.F2_CLIFFORD:
            return self._run_f2_clifford(spec, t0)
        if sub == Substrate.PAULI_PROP:
            return self._run_pauli_prop(spec, t0)
        if sub == Substrate.MPS_ADAPTIVE:
            return self._run_mps_adaptive(spec, t0)
        if sub == Substrate.GPU_STATEVECTOR:
            return self._run_gpu_statevector(spec, t0)
        return self._run_gpu_statevector(spec, t0)

    def _run_encoded_zomega(self, spec: CircuitSpec, t0: float) -> ExecutionReport:
        if spec.n_qubits == 1:
            names = [g[0] for g in spec.gates]
            U, info = self.bridge.gpu_encoded_scan_1q_exact_chunked(names, chunk_size=8)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return ExecutionReport(
                substrate=Substrate.ENCODED_ZOMEGA,
                n_qubits=1,
                n_gates=len(spec.gates),
                runtime_ms=round(dt_ms, 3),
                exact_algebraic=info["exact_unitary"],
                unitarity_defect=info["unitarity_defect"],
                telemetry=info,
                result={"unitary": U, "born_probs": U.born_probs_from_zero().tolist()},
            )
        if spec.n_qubits == 2:
            mats = []
            for g in spec.gates:
                name, qs = g[0], g[1]
                if len(qs) == 1:
                    mats.append(encoded_gate_2q(f"{name}{qs[0]}"))
                elif qs == (0, 1):
                    mats.append(encoded_gate_2q(name))
                else:
                    sw = encoded_gate_2q("SWAP")
                    mats.append(sw @ encoded_gate_2q(name) @ sw)
            U = associative_tree_reduce_encoded(mats)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return ExecutionReport(
                substrate=Substrate.ENCODED_ZOMEGA,
                n_qubits=2,
                n_gates=len(spec.gates),
                runtime_ms=round(dt_ms, 3),
                exact_algebraic=U.is_exact_unitary(),
                unitarity_defect=U.unitarity_defect_float(),
                telemetry={
                    "final_sqrt2_valuation_k": U.max_valuation_k(),
                    "max_coeff_bits": U.max_coeff_bits(),
                },
                result={"unitary": U, "born_probs": U.born_probs_from_zero().tolist()},
            )
        raise ValueError("ENCODED_ZOMEGA supports n_qubits in {1, 2}")

    def _run_su2_cuda(self, spec: CircuitSpec, t0: float) -> ExecutionReport:
        q_list = []
        extra = {
            "I": np.array([1.0, 0.0, 0.0, 0.0]),
            "X": np.array([0.0, 1.0, 0.0, 0.0]),
            "Y": np.array([0.0, 0.0, 1.0, 0.0]),
            "Z": np.array([0.0, 0.0, 0.0, 1.0]),
            "Sdg": np.array([math.cos(math.pi / 4), 0.0, 0.0, -math.sin(math.pi / 4)]),
        }
        for g in spec.gates:
            if g[0] == "SU2":
                q_list.append(np.asarray(g[2], dtype=np.float32))
            elif g[0] in qb.GATES:
                q_list.append(qb.GATES[g[0]].astype(np.float32))
            else:
                q_list.append(extra[g[0]].astype(np.float32))
        q_seq = torch.as_tensor(np.stack(q_list, axis=0)[None], dtype=torch.float32, device=self.device)
        q_final, tel = self.bridge.cuda_conformal_scan_1q(q_seq, chunk_size=32, snap_mode="unit")
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        q_np = q_final[0].cpu().numpy()
        p0 = float(qb.born_p0(q_np))
        return ExecutionReport(
            substrate=Substrate.SU2_CUDA,
            n_qubits=1,
            n_gates=len(spec.gates),
            runtime_ms=round(dt_ms, 3),
            exact_algebraic=False,
            unitarity_defect=tel["max_norm_defect_post_snap"],
            telemetry=tel,
            result={"quaternion": q_np.tolist(), "bloch": qb.bloch(q_np).tolist(), "born_probs": [p0, 1.0 - p0]},
        )

    def _run_so8_octonion(self, spec: CircuitSpec, t0: float) -> ExecutionReport:
        I2 = np.eye(2, dtype=np.complex128)
        SWAP = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=np.complex128)
        mats = []
        for g in spec.gates:
            name, qs = g[0], g[1]
            if len(qs) == 1:
                U1 = qb.su2(g[2]) if name == "SU2" else self._named_1q_matrix(name)
                U4 = np.kron(U1, I2) if qs[0] == 0 else np.kron(I2, U1)
            else:
                U4 = self._named_2q_matrix(name)
                if qs == (1, 0):
                    U4 = SWAP @ U4 @ SWAP
            mats.append(np.block([[U4.real, -U4.imag], [U4.imag, U4.real]]))
        M = torch.as_tensor(np.stack(mats, axis=0)[None], dtype=torch.float64, device=self.device)
        P = prefix_scan(M, lambda later, earlier: later @ earlier)[0, -1]
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        defect = float((P.T @ P - torch.eye(8, dtype=torch.float64, device=self.device)).norm().item())
        v8 = P[:, 0].cpu().numpy()
        psi = v8[:4] + 1j * v8[4:]
        return ExecutionReport(
            substrate=Substrate.SO8_OCTONION,
            n_qubits=2,
            n_gates=len(spec.gates),
            runtime_ms=round(dt_ms, 3),
            exact_algebraic=False,
            unitarity_defect=defect,
            telemetry={"matrix_group": "SO(8)", "dtype": "float64"},
            result={"statevector": psi, "born_probs": (np.abs(psi) ** 2).tolist()},
        )

    def _run_so2n_matchgate(self, spec: CircuitSpec, t0: float) -> ExecutionReport:
        d = 2 * spec.n_qubits
        T = len(spec.gates)
        gate_names = {g[0] for g in spec.gates}
        if spec.n_qubits <= 16 and T <= 128 and gate_names == {"ROTOR"}:
            mats = torch.eye(d, dtype=torch.float32, device=self.device).unsqueeze(0).repeat(T, 1, 1)
            for idx, g in enumerate(spec.gates):
                _, (i, j), theta = g
                c, s = math.cos(theta), math.sin(theta)
                mats[idx, i, i] = c
                mats[idx, j, j] = c
                mats[idx, i, j] = -s
                mats[idx, j, i] = s
            O_last = prefix_scan(mats.unsqueeze(0), lambda later, earlier: later @ earlier)[0, -1]
        else:
            # Fast O(n^2) per-step vectorized Givens evolution (scales smoothly to 1,024+ qubits)
            R = torch.eye(d, dtype=torch.float32, device=self.device).unsqueeze(0)
            for idx, g in enumerate(spec.gates):
                kind = g[0]
                if kind == "ROTOR":
                    _, (i, j), theta = g
                    R = apply_givens_single_so2n(R, i, j, theta)
                elif kind == "RZ":
                    _, (q,), theta = g
                    R = apply_givens_single_so2n(R, 2 * q, 2 * q + 1, theta)
                elif kind == "RXX":
                    _, (q0, q1), theta = g
                    if abs(q0 - q1) != 1:
                        raise ValueError("SO2N_MATCHGATE RXX expects nearest-neighbor (q, q+1)")
                    q_min = min(q0, q1)
                    R = apply_givens_single_so2n(R, 2 * q_min + 1, 2 * q_min + 2, theta)
                elif kind == "RYY":
                    _, (q0, q1), theta = g
                    if abs(q0 - q1) != 1:
                        raise ValueError("SO2N_MATCHGATE RYY expects nearest-neighbor (q, q+1)")
                    q_min = min(q0, q1)
                    R = apply_givens_single_so2n(R, 2 * q_min, 2 * q_min + 3, -theta)
                else:
                    raise ValueError(f"Unsupported gate {kind} in SO2N_MATCHGATE")
                if (idx + 1) % 256 == 0:
                    R = polar_zero_point_reset(R, iters=1)
            O_last = R[0]
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        defect = float((O_last.T @ O_last - torch.eye(d, device=self.device)).norm().item())
        z_exp = readout_z_from_so2n(O_last.unsqueeze(0))[0].detach().cpu().numpy().tolist()
        return ExecutionReport(
            substrate=Substrate.SO2N_MATCHGATE,
            n_qubits=spec.n_qubits,
            n_gates=T,
            runtime_ms=round(dt_ms, 3),
            exact_algebraic=False,
            unitarity_defect=defect,
            telemetry={"so_dim": d, "hilbert_dim": f"2^{spec.n_qubits}"},
            result={"so2n_matrix": O_last.cpu().numpy(), "z_expectations": z_exp},
        )

    def _run_pauli_prop(self, spec: CircuitSpec, t0: float) -> ExecutionReport:
        obs = spec.pauli_observable or spec.observable or (spec.n_qubits // 2, "Z")
        has_explicit_noise = any(str(g[0]).upper() in ("DEPOL_1Q", "DEPOL_ALL") for g in spec.gates)
        ops = []
        for g in spec.gates:
            name = str(g[0]).lower()
            qs = g[1] if len(g) >= 2 and isinstance(g[1], (tuple, list)) else ()
            if name == "depol_all":
                ops.append(("depol_all", float(g[2])))
            elif name == "depol_1q":
                ops.append(("depol_1q", int(qs[0]), float(g[2])))
            elif name in ("rx", "ry", "rz"):
                ops.append((name, int(qs[0]), float(g[2])))
            elif name in ("rxx", "ryy", "rzz"):
                ops.append((name, int(qs[0]), int(qs[1]), float(g[2])))
            elif len(qs) == 1:
                ops.append((name, int(qs[0])))
            elif len(qs) == 2:
                ops.append((name, int(qs[0]), int(qs[1])))
            else:
                ops.append(g)
        if spec.depolarizing_gamma > 0.0 and not has_explicit_noise:
            ops.append(("depol_all", float(spec.depolarizing_gamma)))

        pp = PauliPropagationEngine(
            spec.n_qubits,
            min_coeff=spec.pauli_min_coeff,
            max_weight=spec.pauli_max_weight,
            max_terms=spec.pauli_max_terms,
        )
        expect_val = pp.run_backprop(ops, obs)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        kept_l2 = float(sum(c * c for c in pp.terms.values()))
        disc_l2 = pp.discarded_l2_mass
        return ExecutionReport(
            substrate=Substrate.PAULI_PROP,
            n_qubits=spec.n_qubits,
            n_gates=len(ops),
            runtime_ms=round(dt_ms, 3),
            exact_algebraic=(disc_l2 == 0.0 and spec.depolarizing_gamma == 0.0 and not has_explicit_noise),
            unitarity_defect=disc_l2,
            telemetry={
                "observable": obs,
                "peak_active_terms": pp.peak_active_terms,
                "final_active_terms": len(pp.terms),
                "kept_l2_mass": round(kept_l2, 6),
                "discarded_l2_mass": round(disc_l2, 6),
                "parseval_sum": round(kept_l2 + disc_l2, 6),
                "hilbert_dim": f"2^{spec.n_qubits}",
            },
            result={"expectation": expect_val, "expect_value": expect_val},
        )

    def _run_f2_clifford(self, spec: CircuitSpec, t0: float) -> ExecutionReport:
        tab = BitSlicedCliffordTableau(spec.n_qubits)
        for g in spec.gates:
            name, qs = g[0], g[1]
            if name == "H":
                tab.h(qs[0])
            elif name == "S":
                tab.s(qs[0])
            elif name == "Sdg":
                tab.sdg(qs[0])
            elif name == "X":
                tab.x_gate(qs[0])
            elif name == "Y":
                tab.y_gate(qs[0])
            elif name == "Z":
                tab.z_gate(qs[0])
            elif name == "CNOT":
                tab.cnot(qs[0], qs[1])
            elif name == "CZ":
                tab.cz(qs[0], qs[1])
            elif name == "SWAP":
                tab.swap(qs[0], qs[1])
            elif name == "I":
                pass
            else:
                raise ValueError(f"Non-Clifford gate {name} routed to F2_CLIFFORD")
        dt_ms = (time.perf_counter() - t0) * 1000.0
        z_exp = [tab.z_expectation(q) for q in range(min(spec.n_qubits, 16))]
        return ExecutionReport(
            substrate=Substrate.F2_CLIFFORD,
            n_qubits=spec.n_qubits,
            n_gates=len(spec.gates),
            runtime_ms=round(dt_ms, 3),
            exact_algebraic=True,
            unitarity_defect=0.0,
            telemetry={
                "floating_point_ops": 0,
                "tableau_memory_kb": round(tab.memory_kb(), 2),
                "hilbert_dim": f"2^{spec.n_qubits}",
            },
            result={"tableau": tab, "z_expectations_first16": z_exp},
        )

    def _run_mps_adaptive(self, spec: CircuitSpec, t0: float) -> ExecutionReport:
        mps = AdaptiveMPSSimulator(
            spec.n_qubits,
            chi_init=spec.mps_chi_init,
            chi_max=spec.max_mps_chi,
            trunc_tol=spec.mps_trunc_tol,
            device=self.device,
        )
        for g in spec.gates:
            name, qs = g[0], g[1]
            if len(qs) == 1:
                U1 = qb.su2(g[2]) if name == "SU2" else self._named_1q_matrix(name)
                mps.apply_1q(torch.as_tensor(U1, dtype=torch.complex64, device=self.device), qs[0])
            else:
                U2 = self._named_2q_matrix(name)
                mps.apply_2q(torch.as_tensor(U2, dtype=torch.complex64, device=self.device), qs[0], qs[1])
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        out = {"mps": mps}
        if spec.n_qubits <= 16:
            psi = mps.to_statevector().cpu().numpy()
            out["statevector"] = psi
            out["born_probs"] = (np.abs(psi) ** 2).tolist()
        return ExecutionReport(
            substrate=Substrate.MPS_ADAPTIVE,
            n_qubits=spec.n_qubits,
            n_gates=len(spec.gates),
            runtime_ms=round(dt_ms, 3),
            exact_algebraic=mps.max_trunc_err == 0.0,
            unitarity_defect=mps.max_trunc_err,
            telemetry={
                "chi_init": spec.mps_chi_init,
                "chi_final": mps.chi_current,
                "max_active_bond": mps.max_active_bond(),
                "rank_growth_events": mps.rank_growth_events,
                "max_entanglement_ebits": round(mps.max_entanglement_ebits, 4),
                "max_truncation_residual": mps.max_trunc_err,
            },
            result=out,
        )

    def _run_gpu_statevector(self, spec: CircuitSpec, t0: float) -> ExecutionReport:
        n = spec.n_qubits
        psi = torch.zeros(1 << n, dtype=torch.complex64, device=self.device)
        psi[0] = 1.0
        for g in spec.gates:
            name, qs = g[0], g[1]
            if len(qs) == 1:
                U1 = qb.su2(g[2]) if name == "SU2" else self._named_1q_matrix(name)
                U_t = torch.as_tensor(U1, dtype=torch.complex64, device=self.device)
                s = psi.reshape([2] * n)
                s = torch.tensordot(U_t, s, dims=([1], [qs[0]]))
                psi = torch.movedim(s, 0, qs[0]).reshape(-1)
            else:
                U2 = self._named_2q_matrix(name)
                U_t = torch.as_tensor(U2, dtype=torch.complex64, device=self.device).reshape(2, 2, 2, 2)
                s = psi.reshape([2] * n)
                s = torch.tensordot(U_t, s, dims=([2, 3], [qs[0], qs[1]]))
                psi = torch.movedim(s, (0, 1), (qs[0], qs[1])).reshape(-1)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        norm_def = float(abs(float(torch.linalg.norm(psi).item()) ** 2 - 1.0))
        psi_np = psi.cpu().numpy()
        return ExecutionReport(
            substrate=Substrate.GPU_STATEVECTOR,
            n_qubits=n,
            n_gates=len(spec.gates),
            runtime_ms=round(dt_ms, 3),
            exact_algebraic=False,
            unitarity_defect=norm_def,
            telemetry={"amplitudes": 1 << n},
            result={"statevector": psi_np, "born_probs": (np.abs(psi_np) ** 2).tolist()},
        )
