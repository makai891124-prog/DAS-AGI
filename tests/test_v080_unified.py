import math
import unittest

import torch

from hyperworld.qsystem import (
    BitSlicedGF2Solver,
    CircuitSpec,
    DenseGF2BaselineSolver,
    GaugeObstructed10GenHybrid,
    H2QRank8SkewHybridLLM,
    NeuroAlgebraicHybridLLM,
    QuantumRouter,
    SO2nFastQuenchSimulator,
    Substrate,
    build_4q_circuit_vocab,
    certify_factorization,
    generate_semiprime_batch,
    polar_zero_point_reset,
    regev_lll_period_recovery,
)


class TestV080UnifiedAblations(unittest.TestCase):
    def test_cogentic_las_vegas_factor_certifier(self):
        N = 104729 * 104743
        ok = certify_factorization(N, [104743, 104729])
        self.assertTrue(ok["verified"])
        self.assertEqual(ok["factors"], [104729, 104743])

        bad_comp = certify_factorization(15 * 7, [15, 7])
        self.assertFalse(bad_comp["verified"])
        self.assertFalse(bad_comp["all_prime"])

        bad_trivial = certify_factorization(7, [1, 7])
        self.assertFalse(bad_trivial["verified"])
        self.assertFalse(bad_trivial["non_trivial"])

        bad_prod = certify_factorization(100, [2, 5, 11])
        self.assertFalse(bad_prod["verified"])
        self.assertFalse(bad_prod["product_exact"])

    def test_bitsliced_vs_dense_gf2_parity(self):
        rng = torch.Generator().manual_seed(42)
        n_rows, n_cols = 40, 28
        masks = []
        for _ in range(n_rows):
            m = 0
            for c in range(n_cols):
                if torch.rand(1, generator=rng).item() < 0.2:
                    m |= 1 << c
            masks.append(m)

        bs_deps = BitSlicedGF2Solver.find_nullspace_vectors(masks)
        dn_deps = DenseGF2BaselineSolver.find_nullspace_vectors(masks, n_cols=n_cols)
        self.assertEqual(len(bs_deps), len(dn_deps))
        for vec in bs_deps:
            xor_sum = 0
            for idx in vec:
                xor_sum ^= masks[idx]
            self.assertEqual(xor_sum, 0)
        for vec in dn_deps:
            xor_sum = 0
            for idx in vec:
                xor_sum ^= masks[idx]
            self.assertEqual(xor_sum, 0)

    def test_regev_lll_period_recovery(self):
        for r_true in (77, 319, 1021):
            out = regev_lll_period_recovery(r_true=r_true, dim=4, noise_scale=0.02, seed=2026 + r_true)
            self.assertTrue(out["exact_match"], msg=f"Failed period {r_true}: {out}")
            self.assertEqual(out["recovered_r"], r_true)

    def test_hybrid_llm_ablation_models_and_chunk_reset(self):
        vocab = build_4q_circuit_vocab()
        tok = torch.randint(0, len(vocab), (2, 16))
        for cls in (NeuroAlgebraicHybridLLM, GaugeObstructed10GenHybrid, H2QRank8SkewHybridLLM):
            model = cls(vocab_size=len(vocab), n_qubits=4, d_model=32, window=4)
            y = model(tok, return_all_t=True, chunk_reset=4)
            self.assertEqual(y.shape, (2, 16, 4))
            loss = y.pow(2).mean()
            loss.backward()
            for p in model.parameters():
                if p.grad is not None:
                    self.assertTrue(torch.isfinite(p.grad).all())

    def test_polar_zero_point_reset_restores_orthogonality(self):
        sim = SO2nFastQuenchSimulator(16)
        R, _ = sim.evolve_tfim(depth=8, device="cpu", chunk_reset=4)
        eye = torch.eye(32)
        pert = R + 2e-3 * torch.randn_like(R)
        pre_err = float((pert.T @ pert - eye).norm().item())
        restored = polar_zero_point_reset(pert.unsqueeze(0), iters=3)[0]
        post_err = float((restored.T @ restored - eye).norm().item())
        self.assertLess(post_err, pre_err * 0.01)
        self.assertLess(post_err, 1e-5)

    def test_router_v080_substrates_and_parseval(self):
        router = QuantumRouter()
        # 1. Auto-route SO2N_MATCHGATE for continuous RZ/RXX/RYY 64Q circuit
        gates_so2n = [("RZ", (0,), 0.3), ("RXX", (0, 1), 0.2), ("RYY", (1, 2), -0.25)]
        spec_so = CircuitSpec(n_qubits=64, gates=gates_so2n)
        self.assertEqual(router.select_substrate(spec_so), Substrate.SO2N_MATCHGATE)
        rep_so = router.execute(spec_so)
        self.assertLess(rep_so.unitarity_defect, 1e-4)

        # 2. Pauli propagation continuous rotations + DEPOL_1Q noise contraction
        gates_pp = [
            ("H", (10,)),
            ("RX", (10,), 0.4),
            ("RZZ", (10, 11), 0.25),
            ("DEPOL_1Q", (10,), 0.1),
        ]
        spec_pp = CircuitSpec(
            n_qubits=40,
            gates=gates_pp,
            pauli_observable=(10, "Z"),
            pauli_min_coeff=0.0,
            pauli_max_terms=10000,
        )
        self.assertEqual(router.select_substrate(spec_pp), Substrate.PAULI_PROP)
        rep_pp = router.execute(spec_pp)
        self.assertFalse(rep_pp.exact_algebraic)
        self.assertLess(rep_pp.telemetry["kept_l2_mass"], 1.0)
        self.assertTrue(-1.0 <= rep_pp.result["expectation"] <= 1.0)

        # 3. Verify 40-bit Fan-Factory batch passes Cogentic certificate
        batch = generate_semiprime_batch(2, total_bits=36, seed=77)
        for N, p, q in batch:
            cert = certify_factorization(N, [p, q])
            self.assertTrue(cert["verified"])


if __name__ == "__main__":
    unittest.main()
