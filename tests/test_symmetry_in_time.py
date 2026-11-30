"""Tests for the quaternion / finite-group / qubit analysis of "Symmetry in Time" (arXiv:2611.17162)."""

import math
import unittest

import numpy as np
import torch

from hyperworld import cuda as hwc
from hyperworld import qtrack as qt
from hyperworld import qubit as qb
from hyperworld.algebra import qmul
from hyperworld.scan import prefix_scan, sequential_scan
from hyperworld.stream import QuatMixer
from hyperworld.tasks import word_problem

HAVE_CUDA = torch.cuda.is_available() and hwc.available()
_OLD_DTYPE = torch.get_default_dtype()


def setUpModule():
    torch.set_default_dtype(torch.float64)


def tearDownModule():
    torch.set_default_dtype(_OLD_DTYPE)


class FiniteSubgroupTests(unittest.TestCase):
    def test_orders_derived_length_and_perfection(self):
        expect = {"Q8": (8, 2, False), "2T": (24, 3, False), "2O": (48, 4, False), "2I": (120, -1, True)}
        for name, (order, dl, perfect) in expect.items():
            G = qt.binary_group(name)
            self.assertEqual(G.order, order, name)
            self.assertEqual(G.derived_series_lengths(), (dl, perfect), name)
            self.assertEqual(G.center_order(), 2, name)  # the centre is {+-1}: the global sign

    def test_2I_margin(self):
        m = qt.readout_margin(qt.binary_group("2I"))
        self.assertEqual(m["classes"], 60)
        self.assertAlmostEqual(m["min_rotation_angle_deg"], 72.0, places=6)

    def test_S5_is_not_a_quotient_of_any_finite_su2_subgroup(self):
        out = qt.s5_not_single_quaternion()
        for name in ("Q8", "2T", "2O", "2I", "Dic6", "Dic10"):
            self.assertFalse(out[name]["S5_could_be_quotient"], name)


class A5LiftTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.G = qt.binary_group("2I")
        cls.L = qt.A5Lift(cls.G)

    def test_lift_is_a_nontrivial_projective_isomorphism(self):
        G, L = self.G, self.L
        self.assertEqual(len(set(L.iso.values())), 60)  # injective: the trivial homomorphism is excluded
        idx = {p: G.index_of(L.lift(p)) for p in L.iso}
        cid = G.classes()[0]
        bad = sum(int(cid[G.mul[idx[a], idx[b]]] != L.iso[qt.pcompose(a, b)]) for a in L.iso for b in L.iso)
        self.assertEqual(bad, 0)
        # no section A5 -> 2I exists, so the lifted elements must generate all of 2I
        self.assertEqual(len(G.subgroup_closure(list(idx.values()))), 120)

    def test_certificate_exact_at_every_length_and_rejects_a_wrong_readout(self):
        G, L = self.G, self.L
        wp = word_problem("A5", 2)
        tok_q = np.array([G.index_of(L.lift(tuple(int(v) for v in wp.elems[g]))) for g in wp.gens])
        cid = G.classes()[0]
        want = np.array([L.iso[tuple(int(v) for v in e)] for e in wp.elems])
        ok = qt.bfs_certificate(G, tok_q, wp.gens, wp.mul, wp.identity, lambda q, p: cid[q] == want[p])
        self.assertTrue(ok["exact_all_lengths"])
        self.assertEqual(ok["reachable_pairs"], 120)  # (state, target) pairs: both signs of every class occur
        wrong = qt.bfs_certificate(G, tok_q, wp.gens, wp.mul, wp.identity, lambda q, p: cid[q] == (want[p] + 1) % 60)
        self.assertFalse(wrong["exact_all_lengths"])

    def test_long_words_are_tracked_exactly_and_noise_breaks_it(self):
        for n in (2, 8):
            acc = qt.track_a5(n, lengths=(8, 1000), n_words=40, seed=n)
            self.assertEqual(acc[8], 1.0)
            self.assertEqual(acc[1000], 1.0)
        noisy = qt.track_a5(2, lengths=(256,), n_words=100, noise=0.02, seed=5)
        self.assertLess(noisy[256], 0.6)  # the exactness is an exactness of the algebra, not of the optimiser


class S5TwoLayerTests(unittest.TestCase):
    def test_certificate_and_long_words(self):
        for n in (2, 8):
            cert = qt.s5_certificate(n)
            self.assertTrue(cert["exact_all_lengths"])
            self.assertEqual(cert["reachable_triples"], 240)
        m = qt.S5TwoLayer(2)
        tok = np.random.default_rng(0).integers(0, 2, (50, 500))
        self.assertEqual(m.run(tok), 1.0)

    def test_removing_the_lower_sign_layer_breaks_it(self):
        m = qt.S5TwoLayer(2)
        tok = np.random.default_rng(1).integers(0, 2, (200, 64))
        q = np.tile([1.0, 0, 0, 0], (200, 1))
        cur = np.full(200, m.wp.identity)
        for t in range(64):
            q = qt.qm(m.table[tok[:, t], 0], q)  # lower state frozen at E = 0
            cur = m.wp.mul[m.wp.gens[tok[:, t]], cur]
        pred = np.linalg.norm(qt.quad(q)[:, None] - qt.quad(m.protos)[None], axis=-1).argmin(1)
        want = np.array([m.pi_to_state[int(c)][1] for c in cur])
        self.assertLess((pred == want).mean(), 0.5)


class CommutativeCeilingTests(unittest.TestCase):
    def test_diagonal_state_cannot_track_a5(self):
        short = qt.commutative_ceiling("A5", 2, 8, n_samples=20000)
        long = qt.commutative_ceiling("A5", 2, 32, n_samples=20000)
        self.assertGreater(short["in_sample_bayes_upper_bound"], 0.1)
        self.assertLess(long["in_sample_bayes_upper_bound"], 0.05)  # far from exact; chance is 1/60
        self.assertLess(long["distinct_parikh_vectors"], 40)


class QubitDictionaryTests(unittest.TestCase):
    def test_su2_homomorphism_born_rule_and_phase(self):
        q = qb.haar_su2(60, np.random.default_rng(0))
        for a, b in zip(q[:30], q[30:]):
            self.assertTrue(np.allclose(qb.su2(qt.qm(a, b)), qb.su2(a) @ qb.su2(b)))
            self.assertTrue(np.allclose(qb.bloch(a), qb.bloch_from_matrix(qb.su2(a))))
        self.assertTrue(np.allclose(qb.born_p0(q), qb.born_p0(-q)))  # q and -q = global phase
        self.assertTrue(np.allclose(qb.born_p0(q), (1 + qb.bloch(q)[..., 2]) / 2))

    def test_clifford_group_is_binary_octahedral(self):
        G = qb.clifford_group()
        self.assertEqual(G.order, 48)
        self.assertEqual(len(G.classes()[1]), 24)
        for name, power in (("H", 2), ("S", 4), ("T", 8)):
            p = np.array([1.0, 0, 0, 0])
            for _ in range(power):
                p = qt.qm(qb.GATES[name], p)
            self.assertAlmostEqual(abs(p[0]), 1.0, places=12)  # identity up to the sign / global phase
        self.assertAlmostEqual(qb.chord_radius(G), math.sin(math.radians(22.5)), places=9)


class NoiseHorizonTests(unittest.TestCase):
    def setUp(self):
        self.G = qb.clifford_group()
        self.r = qb.chord_radius(self.G)

    def test_telescoping_bound_never_violated_and_worst_case_is_tight(self):
        eps, T = 0.04, 600
        c = qb.chord_per_gate(eps)
        for model, rep in (("iid", None), ("coherent", None), ("coherent", "S")):
            first, err = qb.error_growth(self.G, eps, T, 16, model, seed=2, repeat_gate=rep)
            self.assertTrue((err <= np.arange(1, T + 1) * c + 1e-12).all(), (model, rep))
            self.assertTrue((first >= math.floor(self.r / c)).all(), (model, rep))  # exact for T < r / chord
        first, _ = qb.error_growth(self.G, eps, T, 4, "coherent", repeat_gate="S")
        self.assertLessEqual(first.max(), 1.15 * self.r / c + 1)

    def test_chunk_snapping_gives_an_unbounded_horizon_below_the_guarantee(self):
        eps, T, B = 0.02, 8192, 4
        rng = np.random.default_rng(3)
        protos = self.G.elems[self.G.classes()[1]]
        s = np.broadcast_to(qb.GATES["S"], (B, T, 4)).copy()
        noisy = qb.noisy_gates(s, eps, "coherent", rng)
        wrong16, _, _ = qb.chunk_snap_decode(s, noisy, protos, 16)  # 16 * chord < r
        wrong128, _, _ = qb.chunk_snap_decode(s, noisy, protos, 128)  # 128 * chord > r
        self.assertEqual(int(wrong16.sum()), 0)
        self.assertGreater(int(wrong128.sum()), 0)


class CompileAndFitTests(unittest.TestCase):
    def test_eps_net_improves_with_length(self):
        sizes, net = qb.eps_net(12)
        self.assertTrue(all(b > a for a, b in zip(sizes, sizes[1:])))
        tg = qb.haar_su2(200, np.random.default_rng(1))
        e_small = qb.net_error(net[: sizes[6]], tg).mean()
        e_big = qb.net_error(net, tg).mean()
        self.assertLess(e_big, 0.8 * e_small)

    def test_gate_recovery_from_nominal_init(self):
        true = qb.true_imperfect_gates()
        ang, pairs = qb.gate_invariants(true)
        fit = qb.fit_gates(true, "nominal", steps=400, seed=0)
        for k in ang:
            self.assertAlmostEqual(fit.angles_deg[k], ang[k], delta=1e-3)
        for k in pairs:
            self.assertAlmostEqual(fit.pair_angles_deg[k], pairs[k], delta=1e-3)
        self.assertAlmostEqual(ang["H"], 176.4, places=6)  # 2% under-rotation of the pi pulse


class ProjectLinkTests(unittest.TestCase):
    """Corollary 1 at the level of the repository's scan primitives and mixers."""

    def test_scalar_scan_commutes_quaternion_scan_does_not(self):
        torch.manual_seed(0)
        theta = torch.rand(1, 6, 3) * 6.28
        z = torch.exp(1j * theta)  # a diagonal (complex) channel
        q = torch.randn(1, 6, 1, 3)
        q = torch.cat((torch.cos(q.norm(dim=-1, keepdim=True)), torch.sin(q.norm(dim=-1, keepdim=True)) * q / q.norm(dim=-1, keepdim=True)), -1)[:, :, 0]
        perm = torch.tensor([3, 1, 0, 5, 2, 4])
        mul = lambda a, b: a * b  # noqa: E731
        self.assertTrue(torch.allclose(prefix_scan(z, mul)[:, -1], prefix_scan(z[:, perm], mul)[:, -1]))
        a = prefix_scan(q, qmul)[:, -1]
        b = prefix_scan(q[:, perm], qmul)[:, -1]
        self.assertGreater((a - b).abs().max().item(), 1e-3)
        self.assertTrue(torch.allclose(prefix_scan(q, qmul), sequential_scan(q, qmul)))

    def test_token_local_quaternion_mixer_is_order_sensitive(self):
        torch.manual_seed(1)
        m = QuatMixer(8, "H-local")
        emb = torch.randn(1, 3, 8)
        dummy = torch.zeros(1, 3, 8)
        out = m(dummy, tok=emb)[:, -1]
        swapped = m(dummy, tok=emb[:, [1, 0, 2]])[:, -1]
        self.assertGreater((out - swapped).abs().max().item(), 1e-4)

    @unittest.skipUnless(HAVE_CUDA, "CUDA extension unavailable")
    def test_cuda_prefix_product_matches_float64_reference_on_clifford_words(self):
        G = qb.clifford_group()
        words = G.elems[np.random.default_rng(0).integers(0, G.order, (4, 300))]
        ref = qb.prefix_products(words)
        got = hwc.prefix_product(torch.as_tensor(words, dtype=torch.float32, device="cuda").unsqueeze(2)).squeeze(2)
        self.assertLess(float(np.abs(got.double().cpu().numpy() - ref).max()), 1e-4)


if __name__ == "__main__":
    unittest.main()
