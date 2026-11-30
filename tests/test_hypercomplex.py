import unittest

import torch

from hyperworld import octonion as oc
from hyperworld import qweights as qw
from hyperworld.algebra import qconj, qexp, qmul
from hyperworld.models import HyperWorldSeq
from hyperworld.stream import ByteLM

D = torch.float64


def hamilton(a):
    return qw.hamilton_matrix(a.view(1, 1, 4))


def rand_unit(*shape, n=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.nn.functional.normalize(torch.randn(*shape, n, generator=g, dtype=D), dim=-1)


class OctonionAlgebra(unittest.TestCase):
    def test_composition_algebra(self):
        a, b = rand_unit(64, seed=1) * 1.7, rand_unit(64, seed=2) * 0.6
        ab = oc.omul(a, b)
        self.assertTrue(torch.allclose(ab.norm(dim=-1), a.norm(dim=-1) * b.norm(dim=-1), atol=1e-12))
        e = torch.eye(8, dtype=D)
        self.assertTrue(torch.allclose(oc.omul(e[0].expand(8, 8), e), e))
        sq = oc.omul(e[1:], e[1:])
        self.assertTrue(torch.allclose(sq, -e[0].expand(7, 8)))

    def test_alternative_but_not_associative(self):
        a, b = rand_unit(64, seed=3), rand_unit(64, seed=4)
        self.assertLess(float((oc.omul(a, oc.omul(a, b)) - oc.omul(oc.omul(a, a), b)).abs().max()), 1e-12)
        self.assertLess(float((oc.omul(oc.omul(a, b), b) - oc.omul(a, oc.omul(b, b))).abs().max()), 1e-12)
        c = rand_unit(64, seed=5)
        self.assertGreater(float(oc.associativity_defect(a, b, c).mean()), 0.3)

    def test_quaternion_subalgebra(self):
        p, q = rand_unit(32, n=4, seed=6), rand_unit(32, n=4, seed=7)
        pad = torch.zeros(32, 4, dtype=D)
        got = oc.omul(torch.cat((p, pad), -1), torch.cat((q, pad), -1))
        self.assertTrue(torch.allclose(got[..., :4], qmul(p, q)))
        self.assertTrue(torch.allclose(got[..., 4:], pad))
        p3, q3, r3 = (torch.cat((x, pad), -1) for x in (p, q, rand_unit(32, n=4, seed=8)))
        self.assertLess(float(oc.associativity_defect(p3, q3, r3).max()), 1e-12)

    def test_left_matrix(self):
        a, b = rand_unit(16, seed=9), rand_unit(16, seed=10)
        self.assertTrue(torch.allclose(oc.lmat(a) @ b.unsqueeze(-1), oc.omul(a, b).unsqueeze(-1)))
        L = oc.lmat(a)
        self.assertTrue(torch.allclose(L @ L.transpose(-1, -2), torch.eye(8, dtype=D).expand(16, 8, 8), atol=1e-12))

    def test_exp_is_lie_exponential(self):
        g = torch.randn(8, 7, dtype=D)
        a = oc.oexp(g)
        self.assertTrue(torch.allclose(a.norm(dim=-1), torch.ones(8, dtype=D), atol=1e-12))
        gm = oc.lmat(torch.cat((torch.zeros(8, 1, dtype=D), g), -1))
        self.assertTrue(torch.allclose(oc.lmat(a), torch.linalg.matrix_exp(gm), atol=1e-10))

    def test_lie_algebra_dimensions(self):
        e = torch.eye(8, dtype=D)
        L = oc.lmat(e[1:])
        self.assertEqual(oc.lie_closure_dim(L), 28)  # exp(t L_i) mixes Clifford grades 0 and 1: all of so(8)
        biv = torch.stack([L[i] @ L[j] - L[j] @ L[i] for i in range(7) for j in range(i + 1, 7)])
        self.assertEqual(oc.lie_closure_dim(biv), 21)  # the even part: spin(7)
        Lq = torch.stack([hamilton(e[i, :4]) for i in range(1, 4)])
        self.assertEqual(oc.lie_closure_dim(Lq), 3)  # quaternion state: su(2)


class OctonionScan(unittest.TestCase):
    def test_matrix_scan_equals_sequential(self):
        a = oc.oexp(torch.randn(3, 37, 2, 7, dtype=D))
        self.assertLess(float((oc.matrix_scan(a) - oc.sequential_states(a)).abs().max()), 1e-12)

    def test_naive_product_scan_is_wrong_for_octonions_only(self):
        a = oc.oexp(torch.randn(4, 16, 1, 7, dtype=D))
        gap = (oc.naive_scan(a) - oc.sequential_states(a)).abs().max()
        self.assertGreater(float(gap), 0.1)
        # quaternions embedded in the first four slots stay associative
        aq = torch.cat((qexp(torch.randn(4, 16, 1, 3, dtype=D)), torch.zeros(4, 16, 1, 4, dtype=D)), -1)
        self.assertLess(float((oc.naive_scan(aq) - oc.sequential_states(aq)).abs().max()), 1e-12)

    def test_quaternion_subalgebra_state(self):
        from hyperworld.scan import prefix_scan

        g = torch.randn(2, 20, 1, 3, dtype=D)
        h = oc.matrix_scan(torch.cat((qexp(g), torch.zeros(2, 20, 1, 4, dtype=D)), -1))
        self.assertTrue(torch.allclose(h[..., :4], prefix_scan(qexp(g), qmul), atol=1e-12))
        self.assertLess(float(h[..., 4:].abs().max()), 1e-12)

    def test_model(self):
        m = oc.OctoWorldSeq(6, 5, sign_channels=1, channels=2)
        u = torch.nn.functional.one_hot(torch.randint(0, 6, (4, 11)), 6).float()
        mask = torch.ones(4, 11, dtype=torch.bool)
        mask[:, 8:] = False
        out = m(u, mask)
        self.assertEqual(out.shape, (4, 11, 5))
        out.sum().backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in m.parameters()))
        # masked positions keep the last live state
        self.assertTrue(torch.allclose(out[:, 7], out[:, 10], atol=1e-5))
        seq = oc.OctoWorldSeq(6, 5, sign_channels=1, channels=2, scan="sequential")
        seq.load_state_dict(m.state_dict())
        self.assertTrue(torch.allclose(seq(u, mask), m(u, mask), atol=1e-5))


class HyperLayers(unittest.TestCase):
    def test_qlinear_is_hamilton_product(self):
        lin = qw.QLinear(8, 12)
        x = torch.randn(5, 8)
        y = lin(x) - lin.bias
        xb = x.view(5, 2, 4)
        ref = sum(qmul(lin.weight[:, i].unsqueeze(0), xb[:, i].unsqueeze(1)) for i in range(2)).reshape(5, 12)
        self.assertTrue(torch.allclose(y, ref, atol=1e-5))

    def test_equivariance_quaternion_yes_octonion_no(self):
        self.assertLess(qw.right_equivariance_error(qw.QLinear(16, 16)), 1e-5)
        self.assertGreater(qw.right_equivariance_error(qw.OLinear(16, 16)), 0.1)

    def test_phm_hamilton_init_is_qlinear(self):
        phm, q = qw.PHMLinear(8, 12, bias=False), qw.QLinear(8, 12, bias=False)
        with torch.no_grad():
            # S_k[o, i] is the k-th component of w_oi
            q.weight.copy_(phm.S.permute(1, 2, 0))
        self.assertTrue(torch.allclose(phm.dense_weight(), q.dense_weight(), atol=1e-6))
        self.assertEqual(sum(p.numel() for p in phm.parameters()), 8 * 12 // 4 + 64)

    def test_parameter_counts(self):
        d = torch.nn.Linear(64, 128, bias=False)
        self.assertEqual(sum(p.numel() for p in qw.QLinear(64, 128, bias=False).parameters()), d.weight.numel() // 4)
        self.assertEqual(sum(p.numel() for p in qw.OLinear(64, 128, bias=False).parameters()), d.weight.numel() // 8)

    def test_polar_init_matches_glorot_variance(self):
        torch.manual_seed(0)
        w = qw.QLinear(256, 256).dense_weight()
        self.assertAlmostEqual(float(w.var()), 2.0 / 512, delta=0.15 * 2.0 / 512)

    def test_convert_linears(self):
        for mode, ratio in (("qlinear", 4), ("phm4", 4), ("olinear", 8)):
            torch.manual_seed(0)
            m = ByteLM("M5")
            rep = qw.convert_linears(m, mode)
            self.assertLess(rep["params_after"], rep["params_before"])
            self.assertFalse(any(n.endswith(("head", "gen", "keep", "anchor", "sign_gen")) for n in rep["converted"]))
            self.assertIsInstance(m.head, torch.nn.Linear)
            logits, _ = m(torch.randint(0, 256, (2, 33)))
            logits.sum().backward()
            self.assertTrue(len(rep["converted"]) > 0)


class TwoSided(unittest.TestCase):
    def test_default_unchanged_and_shapes(self):
        self.assertEqual(HyperWorldSeq(5, 3).feat_dim, 20)
        m = HyperWorldSeq(5, 3, sign_channels=1, quat_channels=2, transition="two_sided")
        self.assertEqual(m.feat_dim, 2 * 16 * 2)
        u = torch.nn.functional.one_hot(torch.randint(0, 5, (3, 9)), 5).float()
        out = m(u, torch.ones(3, 9, dtype=torch.bool))
        self.assertEqual(out.shape, (3, 9, 3))

    def test_states_are_the_so4_recurrence(self):
        m = HyperWorldSeq(4, 3, sign_channels=0, quat_channels=1, transition="two_sided").double()
        u = torch.nn.functional.one_hot(torch.randint(0, 4, (2, 15)), 4).double()
        _, q = m.states(u, torch.ones(2, 15, dtype=torch.bool))
        g = m.quat_gen(u).view(2, 15, 2, 3)
        a = qexp(g)
        x = torch.zeros(2, 4, dtype=D)
        x[:, 0] = 1
        for t in range(15):
            x = qmul(qmul(a[:, t, 0], x), qconj(a[:, t, 1]))
            got = qmul(q[:, t, 0, 0], qconj(q[:, t, 0, 1]))
            self.assertTrue(torch.allclose(x, got, atol=1e-12))

    def test_readout_is_sign_invariant(self):
        m = HyperWorldSeq(4, 3, sign_channels=0, quat_channels=1, transition="two_sided")
        u = torch.nn.functional.one_hot(torch.randint(0, 4, (2, 9)), 4).float()
        mask = torch.ones(2, 9, dtype=torch.bool)
        s, q = m.states(u, mask)
        P, Q = q[..., 0, :], q[..., 1, :]
        f = (P.unsqueeze(-1) * Q.unsqueeze(-2)).flatten(-2)
        f2 = ((-P).unsqueeze(-1) * Q.unsqueeze(-2)).flatten(-2)
        self.assertFalse(torch.allclose(f, f2))  # P -> -P alone is NOT a symmetry ...
        f3 = ((-P).unsqueeze(-1) * (-Q).unsqueeze(-2)).flatten(-2)
        self.assertTrue(torch.allclose(f, f3))  # ... the double cover (P, Q) -> (-P, -Q) is

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA not available")
    def test_cuda_backend_matches(self):
        torch.manual_seed(0)
        ref = HyperWorldSeq(5, 3, sign_channels=1, quat_channels=2, transition="two_sided").cuda()
        fast = HyperWorldSeq(5, 3, sign_channels=1, quat_channels=2, transition="two_sided", backend="cuda").cuda()
        fast.load_state_dict(ref.state_dict())
        u = torch.nn.functional.one_hot(torch.randint(0, 5, (4, 70)), 5).float().cuda()
        mask = torch.ones(4, 70, dtype=torch.bool).cuda()
        mask[:, 60:] = False
        self.assertTrue(torch.allclose(ref(u, mask), fast(u, mask), atol=2e-4))


if __name__ == "__main__":
    unittest.main()
