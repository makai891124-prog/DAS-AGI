"""Unit tests for hyperworld.qsystem (exact Z[omega] encoding, multi-substrate router,
Lean-aligned zero-point field-chain controller, and cellular perception macro-system).
"""

from __future__ import annotations

import math
import unittest

import numpy as np
import torch

from hyperworld import qubit as qb
from hyperworld.qsystem import (
    CellConfig,
    CellularQuantumMacroSystem,
    CircuitSpec,
    DyadicZOmega,
    EncodedUnitaryMatrix,
    FloatToEncodedBridge,
    QuantumRouter,
    Substrate,
    ZeroPointFieldController,
    ZOmega,
    associative_tree_reduce_encoded,
    encoded_gate_1q,
    encoded_gate_2q,
)


class TestEncodedRing(unittest.TestCase):
    def test_zomega_identities_match_lean(self):
        w = ZOmega(0, 1, 0, 0)
        s2 = ZOmega(0, 1, 0, -1)
        one = ZOmega(1, 0, 0, 0)
        self.assertEqual(w * w * w * w, -one)
        self.assertEqual(s2 * s2, ZOmega(2, 0, 0, 0))
        x = ZOmega(3, -2, 5, 1)
        y = ZOmega(-1, 4, 2, -3)
        z = ZOmega(2, 1, -1, 6)
        self.assertEqual((x * y) * z, x * (y * z))
        self.assertEqual(x * y, y * x)
        self.assertEqual((x * y).conj(), x.conj() * y.conj())
        # Valuation division inverse check: sqrt2 * div_sqrt2(sqrt2 * x) == sqrt2 * x
        sx = x.mul_sqrt2()
        self.assertTrue(sx.is_divisible_by_sqrt2())
        self.assertEqual(sx.div_sqrt2(), x)

    def test_exact_unitary_clifford_t_1q_and_2q(self):
        rng = np.random.default_rng(11)
        alpha1 = ["H", "S", "T", "Tdg", "X", "Z"]
        word1 = [alpha1[i] for i in rng.integers(0, len(alpha1), size=64)]
        U1 = associative_tree_reduce_encoded([encoded_gate_1q(g) for g in word1])
        self.assertTrue(U1.is_exact_unitary())
        self.assertEqual(U1.unitarity_defect_float(), 0.0)

        # Cross-check against GPU int64 chunked scan AND float64 complex reference
        bridge = FloatToEncodedBridge()
        U1_gpu, info = bridge.gpu_encoded_scan_1q_exact_chunked(word1, chunk_size=8)
        self.assertTrue(info["exact_unitary"])
        self.assertEqual(info["unitarity_defect"], 0.0)
        self.assertLess(np.linalg.norm(U1.to_complex_numpy() - U1_gpu.to_complex_numpy()), 1e-13)

        # 2-qubit entangled Clifford+T exact check
        word2 = ["H0", "CNOT", "T0", "H1", "CZ", "T1", "CNOT", "H0", "S1", "T0", "CNOT"]
        U2 = associative_tree_reduce_encoded([encoded_gate_2q(g) for g in word2])
        self.assertTrue(U2.is_exact_unitary())
        self.assertEqual(U2.unitarity_defect_float(), 0.0)
        # Bell state check: CNOT * H0 |00> -> [0.5, 0, 0, 0.5]
        bell = encoded_gate_2q("CNOT") @ encoded_gate_2q("H0")
        self.assertTrue(bell.is_exact_unitary())
        np.testing.assert_allclose(bell.born_probs_from_zero(), [0.5, 0.0, 0.0, 0.5], atol=1e-15)


class TestQuantumRouter(unittest.TestCase):
    def setUp(self):
        self.router = QuantumRouter()

    def test_routing_selection_and_cross_substrate_consistency(self):
        # 1. Exact 2-qubit Clifford+T circuit compared across 4 substrates
        gates_2q = [
            ("H", (0,)),
            ("CNOT", (0, 1)),
            ("T", (0,)),
            ("H", (1,)),
            ("CZ", (0, 1)),
            ("T", (1,)),
            ("CNOT", (1, 0)),
        ]
        spec_enc = CircuitSpec(n_qubits=2, gates=gates_2q, require_exact_encoding=True)
        self.assertEqual(self.router.select_substrate(spec_enc), Substrate.ENCODED_ZOMEGA)
        rep_enc = self.router.execute(spec_enc)
        self.assertTrue(rep_enc.exact_algebraic)
        self.assertEqual(rep_enc.unitarity_defect, 0.0)

        spec_so8 = CircuitSpec(n_qubits=2, gates=gates_2q, require_exact_encoding=False)
        self.assertEqual(self.router.select_substrate(spec_so8), Substrate.SO8_OCTONION)
        rep_so8 = self.router.execute(spec_so8)
        rep_mps = self.router.execute(spec_so8, force_substrate=Substrate.MPS_ADAPTIVE)
        rep_sv = self.router.execute(spec_so8, force_substrate=Substrate.GPU_STATEVECTOR)

        p_ref = np.array(rep_enc.result["born_probs"])
        np.testing.assert_allclose(rep_so8.result["born_probs"], p_ref, atol=1e-12)
        np.testing.assert_allclose(rep_mps.result["born_probs"], p_ref, atol=1e-5)
        np.testing.assert_allclose(rep_sv.result["born_probs"], p_ref, atol=1e-5)

    def test_clifford_f2_router_128q(self):
        gates = [("H", (0,))] + [("CNOT", (i, i + 1)) for i in range(127)]
        spec = CircuitSpec(n_qubits=128, gates=gates)
        self.assertEqual(self.router.select_substrate(spec), Substrate.F2_CLIFFORD)
        rep = self.router.execute(spec)
        self.assertTrue(rep.exact_algebraic)
        self.assertEqual(rep.telemetry["floating_point_ops"], 0)
        # In GHZ state, <Z_q> == 0 for every qubit
        self.assertTrue(all(v == 0.0 for v in rep.result["z_expectations_first16"]))

    def test_matchgate_so2n_router(self):
        gates = [("ROTOR", (i, i + 1), 0.37) for i in range(15)]
        spec = CircuitSpec(n_qubits=8, gates=gates)
        self.assertEqual(self.router.select_substrate(spec), Substrate.SO2N_MATCHGATE)
        rep = self.router.execute(spec)
        self.assertLess(rep.unitarity_defect, 1e-4)

    def test_adaptive_mps_dynamic_rank_growth(self):
        # Build an 8-qubit circuit whose entanglement exceeds chi_init=2 so rank MUST dynamically grow!
        rng = np.random.default_rng(9)
        gates = []
        for d in range(6):
            for q in range(8):
                gates.append(("SU2", (q,), qb.haar_su2(1, rng)[0]))
            for q in range(d % 2, 7, 2):
                gates.append(("CNOT", (q, q + 1)))
        spec = CircuitSpec(n_qubits=8, gates=gates, mps_chi_init=2, max_mps_chi=16, mps_trunc_tol=1e-5)
        rep = self.router.execute(spec, force_substrate=Substrate.MPS_ADAPTIVE)
        self.assertGreater(rep.telemetry["rank_growth_events"], 0)
        self.assertGreater(rep.telemetry["chi_final"], 2)


class TestCellularMacroSystem(unittest.TestCase):
    def test_macro_perception_order_sensitivity_and_zero_point_control(self):
        cfg = CellConfig(num_cells=64, bridge_window_qubits=8, chunk_size=32, snap_mode="unit")
        ctrl = ZeroPointFieldController(chunk_size=32, expected_per_step_eps=0.01, snap_mode="unit")
        ok, horizon, _ = ctrl.clifford_horizon_certified()
        self.assertTrue(ok)
        self.assertGreater(horizon, 32.0)

        sys_macro = CellularQuantumMacroSystem(cfg=cfg, controller=ctrl)
        rng = np.random.default_rng(42)
        # Baseline sensory stream: 64 cells x 128 timesteps
        stream_a = torch.as_tensor(rng.normal(0.0, 0.35, size=(64, 128, 3)), dtype=torch.float32)
        # Inject an order-swap anomaly on cell 7 (swap timestep 50 and 51: identical multiset, different order!)
        stream_b = stream_a.clone()
        stream_b[7, 50] = stream_a[7, 51]
        stream_b[7, 51] = stream_a[7, 50]

        out_a, tel_a = sys_macro.perceive_stream(stream_a)
        out_b, _ = sys_macro.perceive_stream(stream_b)

        # Conformal zero-point defect stays near machine fp32 precision after control
        self.assertLess(tel_a.max_norm_defect_post_control, 1e-6)
        self.assertEqual(tel_a.zero_point_valuation_margin, 15)

        # Order-swap anomaly MUST trigger a large Bloch vector delta ONLY on cell 7!
        deltas = np.linalg.norm(out_a["cell_bloch_vectors"] - out_b["cell_bloch_vectors"], axis=-1)
        self.assertGreater(deltas[7], 0.05)
        self.assertLess(np.delete(deltas, 7).max(), 1e-5)


if __name__ == "__main__":
    unittest.main()
