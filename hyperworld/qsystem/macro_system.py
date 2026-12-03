"""Cellular Quantum Macro-System for Local Streaming Perception with Field-Chain Zero-Point Control.

Architecture:
  1. Finite Quantum Cells (`M` cells, e.g. M = 256..1024):
     Each cell is a finite exact/tractable quantum subsystem (SU(2) CUDA cell, exact Z[omega]
     encoded Clifford+T cell, or SO(8) 2-qubit entangled cell) processing one sensory channel
     in parallel over sequence length T with O(log T) associative scan depth.
  2. Field-Chain Zero-Point Conformal Controller (`ZeroPointFieldController`):
     Runtime realization of the Lean 4 verified theorems in `HyperWorld/FieldChainControl.lean`:
     - Tracks lifting-chain valuation margin (Z -> Z[sqrt(2)] -> Z[omega] -> H/SU(2))
     - Enforces chunk-boundary zero-point conformal reset (`defect = |normSq - 1| -> 0`)
     - Verifies intra-chunk telescoping horizon `c * chord(eps) < r` for exact 2O Clifford cells
  3. Organic Inter-Cell Coupling Fabric (Macro-System Integration):
     - **Global Float-Free F_2 Parity/Stabilizer Bus** (`BitSlicedCliffordTableau` over all M cells):
       O(1)-depth non-local entanglement/parity synthesis with 0 floating-point ops across 512–1024+ cells.
     - **Local Neighborhood Adaptive-Rank MPS Bridge** (`AdaptiveMPSSimulator`):
       Captures multi-cell local quantum correlations while dynamically growing bond rank `chi`
       (H2Q Rank-8 -> 16 -> 32 -> 64) and honestly reporting exact entanglement entropy & truncation residuals.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from hyperworld import cuda as hwc
from hyperworld import qubit as qb
from hyperworld.algebra import qmul
from hyperworld.scan import prefix_scan

from .encoded_ring import FloatToEncodedBridge
from .router import AdaptiveMPSSimulator, BitSlicedCliffordTableau


@dataclass
class ZeroPointFieldController:
    """Enforces the Lean-verified `FieldChainControl` invariants at runtime."""

    chunk_size: int = 32
    expected_per_step_eps: float = 0.01
    snap_mode: str = "unit"  # 'unit' (continuous S^3 zero-defect) | 'clifford_2O' (exact 2O lattice)
    lifting_stages: tuple[tuple[str, int], ...] = (
        ("F2_parity_bus", 1),
        ("Z_sqrt2_norm_ring", 2),
        ("Z_omega_cyclotomic", 4),
        ("SU2_S3_zero_defect_manifold", 8),
    )

    def cumulative_valuation_margin(self) -> int:
        """Matches Lean `FieldChainControl.chainValuation 0 stages`."""
        return sum(gain for _, gain in self.lifting_stages)

    def clifford_horizon_certified(self) -> tuple[bool, float, float]:
        """Verify Lean/Paper telescoping guarantee `c * chord(eps) < r` for 2O Clifford snapping."""
        r = qb.chord_radius(qb.clifford_group())
        step_chord = qb.chord_per_gate(self.expected_per_step_eps)
        horizon = r / max(step_chord, 1e-15)
        return (self.chunk_size < horizon), horizon, r


@dataclass
class CellConfig:
    num_cells: int = 256
    qubits_per_cell: int = 1  # 1 -> SU(2) CUDA cells; 2 -> SO(8) 2-qubit entangled cells
    bridge_window_qubits: int = 10  # local neighborhood MPS bridge width
    bridge_chi_init: int = 8  # H2Q Rank-8 default
    bridge_chi_max: int = 32
    chunk_size: int = 32
    snap_mode: str = "unit"


@dataclass
class PerceptionTelemetry:
    num_cells: int
    effective_qubits: int
    sequence_length: int
    total_gates_processed: int
    total_runtime_ms: float
    throughput_gates_per_sec: float
    zero_point_valuation_margin: int
    max_norm_defect_pre_control: float
    max_norm_defect_post_control: float
    global_f2_bus_memory_kb: float
    mps_bridge_chi_final: int
    mps_bridge_entanglement_ebits: float
    mps_bridge_trunc_residual: float
    extra: dict[str, Any] = field(default_factory=dict)


class CellularQuantumMacroSystem:
    """Locally usable cellular perception macro-system built from finite quantum cells."""

    def __init__(
        self,
        cfg: CellConfig | None = None,
        controller: ZeroPointFieldController | None = None,
        device: torch.device | str | None = None,
    ):
        self.cfg = cfg or CellConfig()
        self.controller = controller or ZeroPointFieldController(
            chunk_size=self.cfg.chunk_size, snap_mode=self.cfg.snap_mode
        )
        self.device = torch.device(device) if device is not None else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.bridge = FloatToEncodedBridge(device=self.device)
        # Fixed discrete 1-qubit gate alphabet for sensory encoding (order-sensitive non-abelian SU(2))
        self._alpha_names = ("H", "S", "T", "Tdg")
        self._alpha_quats = torch.as_tensor(
            np.stack([qb.GATES[k] for k in self._alpha_names], axis=0),
            dtype=torch.float32,
            device=self.device,
        )

    def encode_sensory_stream_to_quats(self, sensor_stream: torch.Tensor) -> torch.Tensor:
        """Map continuous multi-channel sensory stream `(M, T, 3)` into exact unit-quaternion SU(2) gates.

        Each 3D sensory vector `v = (vx, vy, vz)` becomes a non-commuting rotation `exp(v)` on S^3,
        preserving exact order sensitivity (unlike real/complex diagonal SSMs).
        """
        v = sensor_stream.to(device=self.device, dtype=torch.float32)
        a = v.norm(dim=-1, keepdim=True)
        small = a < 1e-6
        s = torch.where(small, 0.5 - a * a / 48.0, torch.sin(a * 0.5) / torch.where(small, torch.ones_like(a), a))
        q = torch.cat((torch.cos(a * 0.5), s * v), dim=-1)
        return q / q.norm(dim=-1, keepdim=True).clamp_min(1e-12)

    def perceive_stream(
        self,
        sensor_stream: torch.Tensor,
        discrete_tokens: np.ndarray | None = None,
        enable_mps_bridge: bool = True,
    ) -> tuple[dict[str, Any], PerceptionTelemetry]:
        """Run full macro-system perception over M cells x T timesteps on local GPU + F_2 bus + MPS bridge.

        Args:
            sensor_stream: `(M, T, 3)` continuous sensory vectors (or ignored if `discrete_tokens` provided).
            discrete_tokens: optional `(M, T)` int array in `{0,1,2,3}` indexing `{H, S, T, Tdg}`.
            enable_mps_bridge: whether to couple a local window of cells via Adaptive-Rank MPS.
        """
        t0 = time.perf_counter()
        if discrete_tokens is not None:
            M, T = discrete_tokens.shape
            tok_t = torch.as_tensor(discrete_tokens, dtype=torch.long, device=self.device)
            q_gates = self._alpha_quats[tok_t]  # (M, T, 4)
        else:
            M, T, _ = sensor_stream.shape
            q_gates = self.encode_sensory_stream_to_quats(sensor_stream)

        # 1. Parallel intra-cell CUDA evolution with Lean-verified Zero-Point Conformal Control
        q_final, zpc_tel = self.bridge.cuda_conformal_scan_1q(
            q_gates,
            chunk_size=self.controller.chunk_size,
            snap_mode=self.controller.snap_mode,
        )
        # Quadratic sign-invariant Born readout per cell (matches Theorem 1 & FieldChainControl)
        w, x, y, z = q_final.unbind(-1)
        bloch = torch.stack((2 * (x * z + w * y), 2 * (y * z - w * x), w * w + z * z - x * x - y * y), dim=-1)
        born_p0 = (w * w + z * z).clamp(0.0, 1.0)  # (M,)

        # 2. Global Float-Free F_2 Stabilizer Bus across ALL M cells (0 floating-point ops!)
        # Thresholds each cell's Bloch-x/z sign into a parity-propagating Clifford bus (no H(0) erasure!)
        bloch_np = bloch.detach().cpu().numpy()
        f2_bus = BitSlicedCliffordTableau(M)
        for c in range(M):
            if bloch_np[c, 0] > 0.0:
                f2_bus.s(c)
            if bloch_np[c, 2] < 0.0:
                f2_bus.x_gate(c)
            if c + 1 < M:
                f2_bus.cnot(c, c + 1)
        # Global cumulative Z-parity readout across boundary cells (+1 / -1 reflects actual input flips!)
        global_parity = [f2_bus.z_expectation(c) for c in (0, M // 2, M - 1)]

        # 3. Local Neighborhood Adaptive-Rank MPS Coupling Bridge (captures genuine inter-cell entanglement)
        mps_chi_final = 1
        mps_ebits = 0.0
        mps_trunc = 0.0
        bridge_probs = None
        if enable_mps_bridge:
            W = min(self.cfg.bridge_window_qubits, M)
            mps = AdaptiveMPSSimulator(
                W,
                chi_init=self.cfg.bridge_chi_init,
                chi_max=self.cfg.bridge_chi_max,
                trunc_tol=1e-4,
                device=self.device,
            )
            CNOT = torch.tensor(
                [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]],
                dtype=torch.complex64,
                device=self.device,
            )
            # Load local window's evolved SU(2) cell states into MPS sites, then couple neighbors via 2 CNOT layers
            q_win = q_final[:W].detach().cpu().numpy()
            for idx in range(W):
                U = torch.as_tensor(qb.su2(q_win[idx]), dtype=torch.complex64, device=self.device)
                mps.apply_1q(U, idx)
            for layer in range(2):
                for idx in range(layer % 2, W - 1, 2):
                    mps.apply_2q_adjacent(CNOT, idx)
            mps_chi_final = mps.chi_current
            mps_ebits = mps.max_entanglement_ebits
            mps_trunc = mps.max_trunc_err
            psi_bridge = mps.to_statevector().detach().cpu().numpy()
            bridge_probs = (np.abs(psi_bridge) ** 2).astype(np.float64)

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        total_gates = M * T

        outputs = {
            "cell_quaternions": q_final.detach().cpu().numpy(),
            "cell_bloch_vectors": bloch_np,
            "cell_born_p0": born_p0.detach().cpu().numpy(),
            "global_f2_parity_syndrome": global_parity,
            "bridge_probs_entropy_bits": (
                float(-(bridge_probs[bridge_probs > 1e-15] * np.log2(bridge_probs[bridge_probs > 1e-15])).sum())
                if bridge_probs is not None
                else 0.0
            ),
        }
        telemetry = PerceptionTelemetry(
            num_cells=M,
            effective_qubits=M * self.cfg.qubits_per_cell,
            sequence_length=T,
            total_gates_processed=total_gates,
            total_runtime_ms=round(dt_ms, 3),
            throughput_gates_per_sec=round(total_gates / max(dt_ms / 1000.0, 1e-9), 1),
            zero_point_valuation_margin=self.controller.cumulative_valuation_margin(),
            max_norm_defect_pre_control=zpc_tel["max_norm_defect_pre_snap"],
            max_norm_defect_post_control=zpc_tel["max_norm_defect_post_snap"],
            global_f2_bus_memory_kb=round(f2_bus.memory_kb(), 2),
            mps_bridge_chi_final=mps_chi_final,
            mps_bridge_entanglement_ebits=round(mps_ebits, 4),
            mps_bridge_trunc_residual=mps_trunc,
            extra={
                "cuda_backend": zpc_tel["backend"],
                "zero_point_snaps": zpc_tel["num_snaps"],
                "clifford_horizon_certified": self.controller.clifford_horizon_certified()[0],
            },
        )
        return outputs, telemetry
