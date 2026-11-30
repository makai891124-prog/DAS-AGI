import unittest

import torch

from hyperworld import cuda as hwc
from hyperworld.algebra import qconj, qexp, qidentity, qmul, quad_features
from hyperworld.models import HyperWorldSeq
from hyperworld.scan import make_affine_quat_mul, prefix_scan, sequential_scan
from hyperworld.stream import ByteLM

HAVE_CUDA = torch.cuda.is_available() and hwc.available()
DEV = "cuda"
_OLD_DTYPE = torch.get_default_dtype()


def setUpModule():
    torch.set_default_dtype(torch.float64)


def tearDownModule():
    torch.set_default_dtype(_OLD_DTYPE)


def _unit(*shape, seed=0, dtype=torch.float64):
    gen = torch.Generator().manual_seed(seed)
    g = torch.randn(*shape, 3, generator=gen, dtype=dtype) * 1.3
    return qexp(g).to(DEV)


def _reference_affine(c, b, h0):
    """h_t = c_t h_{t-1} + b_t as a plain Python loop."""
    h, outs = h0, []
    for t in range(c.shape[1]):
        h = qmul(c[:, t], h) + (b[:, t] if b is not None else 0.0)
        outs.append(h)
    return torch.stack(outs, 1)


@unittest.skipUnless(HAVE_CUDA, "CUDA extension unavailable")
class CudaScanTests(unittest.TestCase):
    def test_affine_scan_matches_reference_for_all_segmentations(self):
        for (B, T, K) in [(2, 1, 3), (3, 37, 5), (1, 130, 2), (4, 64, 1)]:
            gen = torch.Generator().manual_seed(B * 1000 + T)
            lam = torch.rand(B, T, K, 1, generator=gen, dtype=torch.float64).to(DEV)
            c = lam * _unit(B, T, K, seed=T)
            b = torch.randn(B, T, K, 4, generator=gen, dtype=torch.float64).to(DEV)
            h0 = _unit(B, K, seed=3)
            ref = _reference_affine(c, b, h0)
            for seg in (0, 1, 2, 3, 7, 40):
                out = hwc.linear_scan(c, b, h0, seg)
                self.assertLess((out - ref).abs().max().item(), 1e-12, (B, T, K, seg))

    def test_prefix_product_matches_sequential_both_orders(self):
        a = _unit(3, 90, 4, seed=1)
        for order in ("left", "right"):
            ref = sequential_scan(a, qmul, order)
            for seg in (0, 1, 5):
                out = hwc.prefix_product(a, seg, order)
                self.assertLess((out - ref).abs().max().item(), 1e-12, (order, seg))

    def test_reset_scan_matches_affine_monoid_of_the_torch_model(self):
        B, T, K = 2, 75, 3
        gen = torch.Generator().manual_seed(5)
        a = _unit(B, T, K, seed=9)
        lam = torch.sigmoid(torch.randn(B, T, K, 1, generator=gen, dtype=torch.float64)).to(DEV)
        anchor = torch.nn.functional.normalize(torch.randn(B, T, K, 4, generator=gen, dtype=torch.float64), dim=-1).to(DEV)
        ident = qidentity((B, T, K), a.dtype, a.device)
        el = torch.cat((lam, a, (1 - lam) * anchor), -1)
        x0 = torch.cat((torch.zeros_like(lam[:, :1]), ident[:, :1], ident[:, :1]), -1)
        ref = prefix_scan(torch.cat((x0, el), 1), make_affine_quat_mul(qmul))[:, 1:, ..., 5:9]
        for seg in (0, 1, 4):
            self.assertLess((hwc.reset_scan(a, lam, anchor, seg) - ref).abs().max().item(), 1e-12)

    def test_gradients_of_the_scan(self):
        for seg in (1, 3):
            c = (torch.rand(2, 9, 2, 1, dtype=torch.float64, device=DEV) * _unit(2, 9, 2, seed=2)).requires_grad_()
            b = torch.randn(2, 9, 2, 4, dtype=torch.float64, device=DEV, requires_grad=True)
            h0 = _unit(2, 2, seed=4).requires_grad_()
            self.assertTrue(torch.autograd.gradcheck(lambda c, b, h0: hwc.linear_scan(c, b, h0, seg), (c, b, h0)))
            a = _unit(2, 9, 2, seed=6).requires_grad_()
            self.assertTrue(torch.autograd.gradcheck(lambda a: hwc.prefix_product(a, seg), (a,)))

    def test_gradients_match_torch_autograd(self):
        a = _unit(2, 50, 3, seed=8).requires_grad_()
        w = torch.randn(2, 50, 3, 4, dtype=torch.float64, device=DEV)
        (prefix_scan(a, qmul) * w).sum().backward()
        g_ref, a.grad = a.grad.clone(), None
        (hwc.prefix_product(a, 4) * w).sum().backward()
        self.assertLess((a.grad - g_ref).abs().max().item(), 1e-10)

    def test_float32_long_sequence_stays_close_to_float64(self):
        a64 = _unit(2, 1000, 4, seed=11)
        ref = hwc.prefix_product(a64)
        out = hwc.prefix_product(a64.float()).double()
        self.assertLess((out - ref).abs().max().item(), 2e-4)
        self.assertLess((out.norm(dim=-1) - 1).abs().max().item(), 2e-4)


@unittest.skipUnless(HAVE_CUDA, "CUDA extension unavailable")
class CudaPointwiseTests(unittest.TestCase):
    def test_qexp_matches_torch_including_live_mask_and_near_zero(self):
        g = torch.randn(3, 11, 4, 3, dtype=torch.float64, device=DEV)
        g[0, 0, 0] = 0.0
        g[0, 1, 0] = 1e-9
        live = torch.rand(3, 11, device=DEV) > 0.3
        ref = torch.where(live[..., None, None], qexp(g), qidentity((3, 11, 4), g.dtype, g.device))
        self.assertLess((hwc.qexp(g, live, 4) - ref).abs().max().item(), 1e-12)
        self.assertLess((hwc.qexp(g) - qexp(g)).abs().max().item(), 1e-12)

    def test_qexp_gradient(self):
        g = (torch.randn(2, 5, 3, 3, dtype=torch.float64, device=DEV) * 0.8).requires_grad_()
        live = torch.tensor([[1, 0, 1, 1, 1], [1, 1, 1, 0, 1]], device=DEV, dtype=torch.bool)
        self.assertTrue(torch.autograd.gradcheck(lambda g: hwc.qexp(g, live, 3), (g,)))
        small = (torch.randn(4, 3, dtype=torch.float64, device=DEV) * 0.05).requires_grad_()
        self.assertTrue(torch.autograd.gradcheck(lambda g: hwc.qexp(g), (small,)))
        g.grad = None
        (hwc.qexp(g, live, 3) ** 3).sum().backward()
        self.assertEqual(g.grad[0, 1].abs().max().item(), 0.0)

    def test_quad_features_forward_and_gradient(self):
        q = torch.randn(2, 6, 3, 4, dtype=torch.float64, device=DEV, requires_grad=True)
        self.assertLess((hwc.quad_features(q) - quad_features(q)).abs().max().item(), 1e-12)
        self.assertTrue(torch.autograd.gradcheck(hwc.quad_features, (q,)))

    def test_conj_identity_sanity(self):
        q = _unit(4, seed=13)
        self.assertLess((qmul(q, qconj(q)) - qidentity((4,), q.dtype, q.device)).abs().max().item(), 1e-12)


@unittest.skipUnless(HAVE_CUDA, "CUDA extension unavailable")
class CudaBackendEquivalenceTests(unittest.TestCase):
    """backend="cuda" must reproduce backend="torch": same outputs and same parameter gradients."""

    @staticmethod
    def _pair(make):
        m_t = make("torch").to(DEV)
        m_c = make("cuda").to(DEV)
        m_c.load_state_dict(m_t.state_dict())
        return m_t, m_c

    def _compare(self, m_t, m_c, *args):
        out_t, out_c = m_t(*args), m_c(*args)
        if isinstance(out_t, tuple):
            out_t, out_c = out_t[0], out_c[0]
        self.assertLess((out_t - out_c).abs().max().item(), 1e-9)
        out_t.pow(2).sum().backward()
        out_c.pow(2).sum().backward()
        for (name, p), (_, r) in zip(m_t.named_parameters(), m_c.named_parameters()):
            if p.grad is None:
                self.assertIsNone(r.grad, name)
                continue
            self.assertLess((p.grad - r.grad).abs().max().item(), 1e-8 * (1 + p.grad.abs().max().item()), name)

    def test_hyperworld_seq(self):
        torch.manual_seed(0)
        u = torch.randn(3, 41, 5, device=DEV)
        mask = torch.rand(3, 41, device=DEV) > 0.25
        for reset in (False, True):
            for ks in (0, 1, 2):
                for readout in ("quad", "both"):
                    with self.subTest(reset=reset, ks=ks, readout=readout):
                        make = lambda be: HyperWorldSeq(5, 7, sign_channels=ks, quat_channels=3, readout=readout,
                                                        reset=reset, backend=be)
                        self._compare(*self._pair(make), u, mask)

    def test_byte_lm_variants(self):
        torch.manual_seed(1)
        idx = torch.randint(0, 256, (2, 70), device=DEV)
        idx[:, ::9] = ord("#")
        for variant in ("M3", "M4", "M5", "M5h", "M5o", "M5L", "M6"):
            with self.subTest(variant=variant):
                make = lambda be: ByteLM(variant, dim=16, layers=2, planes=8, backend=be)
                self._compare(*self._pair(make), idx)

    def test_unknown_backend_is_rejected(self):
        with self.assertRaises(ValueError):
            HyperWorldSeq(3, 2, backend="triton")

    def _graph_grads_match_eager(self, make, *args):
        """A captured forward+backward replays to the eager loss and parameter gradients."""
        ref = make("cuda").to(DEV)
        mod = make("cuda").to(DEV)
        mod.load_state_dict(ref.state_dict())

        def step(model):
            out = model(*args)
            out = out[0] if isinstance(out, tuple) else out
            loss = out.pow(2).sum()
            loss.backward()
            return loss.detach()

        eager_loss = step(ref)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                mod.zero_grad(set_to_none=True)
                step(mod)
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        mod.zero_grad(set_to_none=True)
        with torch.cuda.graph(graph):
            graph_loss = step(mod)
        graph.replay()
        graph.replay()
        torch.cuda.synchronize()
        self.assertLess(abs(float(eager_loss) - float(graph_loss)), 1e-9 * (1 + abs(float(eager_loss))))
        for (name, p), (_, r) in zip(mod.named_parameters(), ref.named_parameters()):
            if r.grad is None:
                continue
            self.assertLess((p.grad - r.grad).abs().max().item(), 1e-8 * (1 + r.grad.abs().max().item()), name)

    def test_cuda_graph_capture_matches_eager(self):
        torch.manual_seed(2)
        u = torch.randn(3, 41, 5, device=DEV, dtype=torch.float64)
        mask = torch.rand(3, 41, device=DEV) > 0.25
        make = lambda be: HyperWorldSeq(5, 7, sign_channels=1, quat_channels=3, reset=True, backend=be).double()
        self._graph_grads_match_eager(make, u, mask)
        idx = torch.randint(0, 256, (2, 70), device=DEV)
        idx[:, ::9] = ord("#")
        self._graph_grads_match_eager(lambda be: ByteLM("M5", dim=16, layers=2, planes=8, backend=be).double(), idx)


if __name__ == "__main__":
    unittest.main()
