import math
import unittest

import numpy as np
import torch
from scipy.linalg import expm
from scipy.spatial.transform import Rotation

from das_agi.rotation_memory import compose, rotor_product
from hyperworld.algebra import (
    dq_apply, dq_from_rt, dq_mul, dq_translation, qexp, qlog, qmul, qmul_mat, qrotate, quad_features,
    q_to_matrix, se3_exp, se3_log,
)
from hyperworld.gate import claim_gate, kernel_gate
from hyperworld.models import HyperWorldSeq
from hyperworld.scan import chunked_scan, make_affine_quat_mul, prefix_scan, sequential_scan
from hyperworld.tasks import parse_task

_OLD_DTYPE = torch.get_default_dtype()


def setUpModule():
    torch.set_default_dtype(torch.float64)


def tearDownModule():
    torch.set_default_dtype(_OLD_DTYPE)


def _rand_q(*shape):
    return torch.nn.functional.normalize(torch.randn(*shape, 4), dim=-1)


def _rand_dq(*shape):
    return dq_from_rt(_rand_q(*shape), torch.randn(*shape, 3))


def _a5_lift():
    """An A5 -> SO(3) homomorphism realised by SU(2) lifts (binary icosahedral group), found by search."""
    wp = parse_task("A5_2")
    phi = (1 + 5**0.5) / 2
    one = torch.tensor([1.0, 0, 0, 0])
    q3 = qexp(torch.tensor([1.0, 1.0, 1.0]) / math.sqrt(3) * (math.pi / 3))
    q5 = qexp(torch.tensor([0.0, 1.0, phi]) / math.sqrt(1 + phi**2) * (math.pi / 5))
    group, frontier = [one], [one]
    while frontier:  # closure in SU(2): the binary icosahedral group
        nxt = []
        for h in frontier:
            for g in (q3, q5):
                c = qmul(g, h)
                if all((c - x).abs().max() > 1e-9 for x in group):
                    group.append(c)
                    nxt.append(c)
        frontier = nxt
    assert len(group) == 120

    def order(q):
        k, p = 1, q
        while (p - one).abs().max() > 1e-9 and (p + one).abs().max() > 1e-9:
            p, k = qmul(q, p), k + 1
        return k

    cands3 = [q for q in group if order(q) == 3 and q[0] > 0]
    cands5 = [q for q in group if order(q) == 5 and q[0] > 0]
    for a in cands3:
        for b in cands5:
            img = {wp.identity: one}
            queue, ok = [wp.identity], True
            while queue and ok:
                h = queue.pop()
                for k, g in enumerate((a, b)):
                    child, val = int(wp.mul[wp.gens[k], h]), qmul(g, img[h])
                    if child not in img:
                        img[child] = val
                        queue.append(child)
                    elif quad_features(img[child]).sub(quad_features(val)).abs().max() > 1e-9:
                        ok = False
            if ok and len(img) == 60:
                return wp, a, b, img
    raise AssertionError("no A5 lift found")


def _hat(w):
    return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])


class AlgebraTests(unittest.TestCase):
    def test_hamilton_convention_matches_das_backend(self):
        a, b = _rand_q(5), _rand_q(5)
        np.testing.assert_allclose(qmul(a, b).numpy(), compose(a.numpy(), b.numpy()), atol=1e-12)
        np.testing.assert_allclose(qmul_mat(a, b).numpy(), qmul(a, b).numpy(), atol=1e-15)
        chain = _rand_q(2, 7)
        for order, body in (("left", False), ("right", True)):
            ours = prefix_scan(chain, qmul, order)[:, -1].numpy()
            np.testing.assert_allclose(ours, rotor_product(chain.numpy(), body_frame=body), atol=1e-12)

    def test_exp_log_and_rotation_matrix(self):
        g = torch.randn(100, 3)
        g = g * (1.4 / g.norm(dim=-1, keepdim=True).clamp(min=1.0))
        q = qexp(g)
        np.testing.assert_allclose(qlog(q).numpy(), g.numpy(), atol=1e-9)
        R = Rotation.from_rotvec((2 * g).numpy()).as_matrix()
        np.testing.assert_allclose(q_to_matrix(q).numpy(), R, atol=1e-12)
        p = torch.randn(100, 3)
        np.testing.assert_allclose(qrotate(q, p).numpy(), np.einsum("nij,nj->ni", R, p.numpy()), atol=1e-12)

    def test_quad_readout_is_sign_invariant_and_injective_on_rotations(self):
        q = _rand_q(50)
        np.testing.assert_array_equal(quad_features(q).numpy(), quad_features(-q).numpy())
        f = quad_features(q)
        d = torch.cdist(f, f) + torch.eye(50)
        self.assertGreater(d.min().item(), 1e-6)

    def test_dual_quaternion_associativity_and_rigid_action(self):
        a, b, c = _rand_dq(20), _rand_dq(20), _rand_dq(20)
        np.testing.assert_allclose(dq_mul(dq_mul(a, b), c).numpy(), dq_mul(a, dq_mul(b, c)).numpy(), atol=1e-12)
        p = torch.randn(20, 3)
        np.testing.assert_allclose(dq_apply(dq_mul(a, b), p).numpy(), dq_apply(a, dq_apply(b, p)).numpy(), atol=1e-12)
        r, t = _rand_q(20), torch.randn(20, 3)
        np.testing.assert_allclose(dq_translation(dq_from_rt(r, t)).numpy(), t.numpy(), atol=1e-12)

    def test_se3_exp_matches_matrix_exponential_and_log_inverts(self):
        rng = np.random.default_rng(0)
        for scale in (1e-6, 1e-3, 0.5, 2.5):
            w, v = rng.normal(size=3) * scale, rng.normal(size=3)
            T = expm(np.block([[_hat(w), v[:, None]], [np.zeros((1, 4))]]))
            dq = se3_exp(torch.tensor(w), torch.tensor(v))
            np.testing.assert_allclose(q_to_matrix(dq[:4]).numpy(), T[:3, :3], atol=1e-10)
            np.testing.assert_allclose(dq_translation(dq).numpy(), T[:3, 3], atol=1e-10)
            w2, v2 = se3_log(dq)
            np.testing.assert_allclose(w2.numpy(), w, atol=1e-8)
            np.testing.assert_allclose(v2.numpy(), v, atol=1e-8)


class ScanTests(unittest.TestCase):
    def test_parallel_scan_equals_sequential_fold(self):
        for T in (1, 2, 5, 64, 257):
            for order in ("left", "right"):
                a = _rand_dq(3, T)
                np.testing.assert_allclose(
                    prefix_scan(a, dq_mul, order).numpy(), sequential_scan(a, dq_mul, order).numpy(), atol=1e-10
                )
                np.testing.assert_allclose(
                    chunked_scan(a, dq_mul, order, chunk=16).numpy(), sequential_scan(a, dq_mul, order).numpy(), atol=1e-10
                )

    def test_affine_reset_element_is_associative_and_resets(self):
        mul = make_affine_quat_mul(qmul)
        el = torch.cat((torch.rand(2, 9, 1), _rand_q(2, 9), torch.randn(2, 9, 4)), -1)
        np.testing.assert_allclose(
            prefix_scan(el, mul).numpy(), sequential_scan(el, mul).numpy(), atol=1e-10
        )
        h0 = _rand_q(2)  # the scanned element must equal the composed action h -> lam g h + b
        h = h0
        for t in range(9):
            lam, g, b = el[:, t, :1], el[:, t, 1:5], el[:, t, 5:9]
            h = lam * qmul(g, h) + b
        P = prefix_scan(el, make_affine_quat_mul(qmul_mat))[:, -1]
        np.testing.assert_allclose((P[:, :1] * qmul(P[:, 1:5], h0) + P[:, 5:9]).numpy(), h.numpy(), atol=1e-12)
        el[:, 4, 0] = 0.0  # lam = 0: a reset, so the state after step 4 forgets steps 0..3
        el2 = el.clone()
        el2[:, :4] = torch.cat((torch.rand(2, 4, 1), _rand_q(2, 4), torch.randn(2, 4, 4)), -1)
        state = lambda e: prefix_scan(e, mul)[:, 4:, 5:9]  # noqa: E731  (constant part = state from any start)
        np.testing.assert_allclose(state(el).numpy(), state(el2).numpy(), atol=1e-12)


class ModelAndTaskTests(unittest.TestCase):
    def test_tasks_follow_group_law(self):
        wp = parse_task("S5_8")
        tok, y, L = wp.sample(16, 3, 30, np.random.default_rng(0))
        self.assertEqual(wp.n_classes, 120)
        for b in range(16):
            cur = wp.identity
            for t in range(L[b]):
                cur = wp.mul[wp.gens[tok[b, t] - 1], cur]
            self.assertEqual(cur, y[b])

    def test_hand_built_a5_channel_is_exact_at_length_1000(self):
        """Load SU(2) lifts of an A5 -> SO(3) homomorphism as the generators and check that
        scan + qq^T readout classifies length-1000 words exactly."""
        wp, a, b, img = _a5_lift()
        m = HyperWorldSeq(3, 60, sign_channels=0)
        with torch.no_grad():
            m.quat_gen.weight.zero_()
            m.quat_gen.weight[:, 1] = qlog(a)
            m.quat_gen.weight[:, 2] = qlog(b)
        tok, y, _ = wp.sample(64, 1000, 1000, np.random.default_rng(1))
        x = torch.tensor(tok)
        feats = m.features(torch.nn.functional.one_hot(x, 3).double(), x > 0)[:, -1]
        bank = torch.stack([quad_features(img[c]) for c in range(60)])
        dist = torch.cdist(feats, bank)
        self.assertTrue(torch.equal(dist.argmin(1), torch.tensor(y)))
        self.assertLess((feats - bank[torch.tensor(y)]).abs().max().item(), 1e-9)

    def test_hand_built_s5_cascade_is_exact_at_length_1000(self):
        """Prop. 2 in our implementation: a sign channel beneath one quaternion channel (5 numbers of
        state) set by hand is exact on S5 with 32 generators at length 1000 (construction of
        upstream tests/test_s5_construction.py, ported to HyperWorldSeq's layout)."""
        a5, _, _, lift = _a5_lift()
        a5_idx = {p: i for i, p in enumerate(a5.elems)}
        S = parse_task("S5_32")
        idx = {p: i for i, p in enumerate(S.elems)}
        e, tau = S.identity, idx[(1, 0, 2, 3, 4)]
        inv = {g: int(np.nonzero(S.mul[g] == e)[0][0]) for g in range(120)}
        coset = lambda g: e if S.sign_of(g) == 1 else tau  # noqa: E731
        m = HyperWorldSeq(S.vocab, 120, sign_channels=1, quat_channels=1)
        with torch.no_grad():
            for p in m.parameters():
                p.zero_()
            for tok, g in enumerate(S.gens, start=1):
                m.sign_gen.weight[0, tok] = float(S.sign_of(g))
                v = {}
                for chi, t in ((1.0, e), (-1.0, tau)):
                    st = S.mul[g, t]
                    v[chi] = qlog(lift[a5_idx[S.elems[S.mul[inv[coset(st)], st]]]])
                m.quat_gen.weight[:, 2 * tok] = (v[1.0] + v[-1.0]) / 2
                m.quat_gen.weight[:, 2 * tok + 1] = (v[1.0] - v[-1.0]) / 2
            iu = torch.triu_indices(4, 4)
            for g in range(120):  # logit_g = (q . p_g)^2 (1 + s s_g) / 2, linear in qq^T (x) [1, s]
                p = lift[a5_idx[S.elems[S.mul[inv[coset(g)], g]]]]
                w = (p[:, None] * p[None, :] * (2 - torch.eye(4)))[iu[0], iu[1]]
                m.head.weight[g] = torch.stack((w / 2, w * S.sign_of(g) / 2), -1).flatten()
        tok, y, _ = S.sample(64, 1000, 1000, np.random.default_rng(2))
        x = torch.tensor(tok)
        logits = m(torch.nn.functional.one_hot(x, S.vocab).double(), x > 0)[:, -1]
        self.assertTrue(torch.equal(logits.argmax(1), torch.tensor(y)))
        self.assertLess((logits.max(1).values - 1.0).abs().max().item(), 1e-9)

    def test_gates(self):
        base = {"loss": 2.0, "tps": 100.0, "p99_ms": 10.0, "mem_mb": 100.0}
        self.assertEqual(kernel_gate(base, {**base, "loss": 2.07, "tps": 183.0})["verdict"], "KEEP_BASELINE")
        self.assertEqual(kernel_gate(base, {**base, "loss": 2.01, "tps": 120.0})["verdict"], "SWITCH")
        self.assertEqual(claim_gate([3, 3.1, 2.9], [2, 2.1, 1.9])["verdict"], "ACCEPT")
        self.assertEqual(claim_gate([3, 3.1, 2.9], [3.0, 3.2, 2.8])["verdict"], "INCONCLUSIVE")


class StreamTests(unittest.TestCase):
    @staticmethod
    def _layer0_state(variant, text):
        from hyperworld import stream as S

        torch.manual_seed(0)
        model = S.ByteLM(variant).double().eval()
        states, orig = [], S.quad_features
        S.quad_features = lambda q: states.append(q) or orig(q)
        try:
            with torch.no_grad():
                model(torch.tensor([list(text.encode())]))
        finally:
            S.quad_features = orig
        return states[0][0, -1]

    def test_token_local_oracle_reset_makes_the_state_a_word_product(self):
        # representation condition (Sec. 3.6): after '#', the state depends only on the letters since '#'
        suffix = "#abbab="
        for variant, local in (("M5Lo", True), ("M5Lo-pure", True), ("M5o", False)):
            d = (self._layer0_state(variant, "ba#ab=3\n" + suffix) - self._layer0_state(variant, "aaabbbab" + suffix)).abs().max()
            if local:
                self.assertLess(d.item(), 1e-12, variant)
            else:
                self.assertGreater(d.item(), 1e-3, variant)


if __name__ == "__main__":
    unittest.main()
