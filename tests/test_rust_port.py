"""Cross-checks of the Rust port (``rust/``, loaded through ``hyperworld.rust``) against the PyTorch implementation.

Skipped when the shared library has not been built (``cd rust && cargo build --release``).  Everything is compared in
float64 so the tolerances are those of the algorithms, not of float32 rounding; the float32 kernels are checked against the
float64 results with float32-level tolerances.
"""

import json
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from hyperworld import rust
from hyperworld.algebra import qexp, qmul, quad_features
from hyperworld.models import HyperWorldSeq
from hyperworld.octonion import OctoWorldSeq
from hyperworld.scan import prefix_scan
from hyperworld.tasks import parse_task

ROOT = Path(__file__).resolve().parent.parent
NEEDS_RUST = unittest.skipUnless(rust.available(), "Rust library not built (cd rust && cargo build --release)")


def rand_units(B, T, K, seed=0, dtype=torch.float64):
    g = torch.Generator().manual_seed(seed)
    return qexp(torch.randn(B, T, K, 3, generator=g, dtype=torch.float64) * 1.3).to(dtype)


def seq_scan(c, b, h0):
    """Sequential torch reference h_t = c_t h_{t-1} + b_t (autograd-friendly)."""
    h, out = h0, []
    for t in range(c.shape[1]):
        h = qmul(c[:, t], h)
        if b is not None:
            h = h + b[:, t]
        out.append(h)
    return torch.stack(out, 1)


@NEEDS_RUST
class Primitives(unittest.TestCase):
    def test_prefix_product_matches_torch_scan_for_every_segmentation(self):
        a = rand_units(3, 211, 2)
        ref = prefix_scan(a, qmul).numpy()
        for par, seg in [(1, 1), (2, 1), (2, 4), (2, 17), (0, 0)]:
            h = rust.prefix_product(a.numpy(), par=par, segments=seg)
            self.assertLess(np.abs(h - ref).max(), 1e-12, (par, seg))

    def test_float32_scan_is_close_to_float64(self):
        a = rand_units(2, 4096, 1)
        h32 = rust.prefix_product(a.numpy().astype(np.float32))
        h64 = rust.prefix_product(a.numpy())
        self.assertLess(np.abs(h32 - h64).max(), 5e-4)
        norms = np.linalg.norm(h32, axis=-1)
        self.assertLess(np.abs(norms - 1).max(), 5e-4)

    def test_linear_scan_forward_and_backward_match_autograd(self):
        B, T, K = 2, 150, 3
        c = rand_units(B, T, K, 1).requires_grad_()
        b = (torch.randn(B, T, K, 4, dtype=torch.float64) * 0.3).requires_grad_()
        h0 = rand_units(B, 1, K, 2)[:, 0].clone().requires_grad_()
        h = seq_scan(c, b, h0)
        gh = torch.randn_like(h)
        (h * gh).sum().backward()
        for par, seg in [(1, 1), (2, 5)]:
            hr = rust.linear_scan(c.detach().numpy(), b.detach().numpy(), h0.detach().numpy(), par, seg)
            self.assertLess(np.abs(hr - h.detach().numpy()).max(), 1e-11)
            dc, db, dh0 = rust.linear_scan_bwd(c.detach().numpy(), hr, h0.detach().numpy(), gh.numpy(), par, seg)
            self.assertLess(np.abs(dc - c.grad.numpy()).max(), 1e-10)
            self.assertLess(np.abs(db - b.grad.numpy()).max(), 1e-10)
            self.assertLess(np.abs(dh0 - h0.grad.numpy()).max(), 1e-10)

    def test_exp_and_quad_features(self):
        g = (torch.randn(500, 3, dtype=torch.float64) * 2).requires_grad_()
        a = qexp(g)
        self.assertLess(np.abs(rust.qexp(g.detach().numpy()) - a.detach().numpy()).max(), 1e-13)
        ga = torch.randn_like(a)
        (a * ga).sum().backward()
        self.assertLess(np.abs(rust.qexp_bwd(ga.numpy(), g.detach().numpy()) - g.grad.numpy()).max(), 1e-11)
        q = a.detach().clone().requires_grad_()
        f = quad_features(q)
        self.assertLess(np.abs(rust.quad(q.detach().numpy()) - f.detach().numpy()).max(), 1e-14)
        gf = torch.randn_like(f)
        (f * gf).sum().backward()
        self.assertLess(np.abs(rust.quad_bwd(gf.numpy(), q.detach().numpy()) - q.grad.numpy()).max(), 1e-12)

    def test_sign_cumprod(self):
        sig = torch.where(torch.randn(4, 300, 2) > 0, 1.0, -1.0).double()
        ref = torch.cumprod(sig, dim=1).numpy()
        self.assertTrue(np.array_equal(rust.sign_cumprod(sig.numpy()), ref))


def flat_grads(module):
    sd_keys = []
    if getattr(module, "ks", 0):
        sd_keys += ["sign_gen.weight", "sign_gen.bias"]
    sd_keys += ["quat_gen.weight", "quat_gen.bias"] if hasattr(module, "quat_gen") else ["gen.weight", "gen.bias"]
    sd_keys += ["head.weight", "head.bias"]
    params = dict(module.named_parameters())
    return np.concatenate([params[k].grad.detach().double().numpy().ravel() for k in sd_keys])


def torch_loss_grad(model, tok, lens, labels, V):
    model.zero_grad()
    x = torch.tensor(tok)
    out = model(F.one_hot(x, V).double(), x > 0)
    loss = F.cross_entropy(out[torch.arange(len(lens)), torch.tensor(lens) - 1], torch.tensor(labels))
    loss.backward()
    return float(loss), flat_grads(model)


@NEEDS_RUST
class ModelParity(unittest.TestCase):
    def setUp(self):
        wp = parse_task("A5_2")
        rng = np.random.default_rng(3)
        self.tok, self.labels, self.lens = wp.sample(24, 3, 40, rng)
        self.V, self.C = wp.vocab, wp.n_classes

    def check(self, model, dim, ks, kq, mode):
        torch.manual_seed(5)
        model = model.double()
        loss_t, grad_t = torch_loss_grad(model, self.tok, self.lens, self.labels, self.V)
        params = rust.flatten_state_dict(model)
        self.assertEqual(params.size, rust.model_num_params(dim, self.V, self.C, ks, kq))
        loss_r, correct, grad_r = rust.model_loss_grad(dim, params, self.tok, self.lens, self.labels, self.V, self.C,
                                                       ks, kq, mode=mode)
        self.assertAlmostEqual(loss_r, loss_t, places=11)
        self.assertEqual(grad_r.shape, grad_t.shape)
        self.assertLess(np.abs(grad_r - grad_t).max(), 1e-10 * max(1.0, np.abs(grad_t).max()),
                        f"dim={dim} ks={ks} kq={kq} mode={mode}")

    def test_quaternion_models(self):
        for ks, kq in [(0, 1), (1, 1), (1, 3), (0, 4)]:
            for mode in (0, 1):
                with self.subTest(ks=ks, kq=kq, mode=mode):
                    self.check(HyperWorldSeq(self.V, self.C, sign_channels=ks, quat_channels=kq), 4, ks, kq, mode)

    def test_octonion_models(self):
        for ks, kq in [(0, 1), (1, 2)]:
            with self.subTest(ks=ks, kq=kq):
                self.check(OctoWorldSeq(self.V, self.C, sign_channels=ks, channels=kq), 8, ks, kq, 0)

    def test_parameter_count_matches_the_paper_model(self):
        self.assertEqual(rust.model_num_params(4, self.V, self.C, 0, 1), 672)

    def test_float32_loss_is_close(self):
        model = HyperWorldSeq(self.V, self.C, sign_channels=1, quat_channels=1).double()
        params = rust.flatten_state_dict(model)
        l64, _, _ = rust.model_loss_grad(4, params, self.tok, self.lens, self.labels, self.V, self.C, 1, 1)
        l32, _, _ = rust.model_loss_grad(4, params.astype(np.float32), self.tok, self.lens, self.labels, self.V, self.C, 1, 1)
        self.assertAlmostEqual(l32, l64, places=4)


@NEEDS_RUST
class Optimiser(unittest.TestCase):
    def test_adamw_and_clipping_match_torch(self):
        g = torch.Generator().manual_seed(1)
        p0 = torch.randn(50, generator=g, dtype=torch.float64)
        grad = torch.randn(50, generator=g, dtype=torch.float64) * 3.0
        p = torch.nn.Parameter(p0.clone())
        opt = torch.optim.AdamW([p], lr=1e-2, weight_decay=0.0)
        for _ in range(7):
            p.grad = grad.clone()
            torch.nn.utils.clip_grad_norm_([p], 1.0)
            opt.step()
        pr, norm = rust.adamw_clip(p0.numpy(), grad.numpy(), 1e-2, 7, 1.0)
        self.assertAlmostEqual(norm, float(grad.norm()), places=10)
        self.assertLess(np.abs(pr - p.detach().numpy()).max(), 1e-7)


@NEEDS_RUST
class ThreadSafety(unittest.TestCase):
    def test_parallel_and_serial_scans_agree_bitwise_within_tolerance(self):
        a = rand_units(2, 70000, 1, 9)
        serial = rust.prefix_product(a.numpy(), par=1)
        parallel = rust.prefix_product(a.numpy(), par=2, segments=24)
        self.assertLess(np.abs(serial - parallel).max(), 1e-11)


def hw_binary():
    for rel in ("rust/target/release/hw.exe", "rust/target/release/hw"):
        p = ROOT / rel
        if p.exists():
            return p
    return None


@unittest.skipUnless(hw_binary() is not None, "hw binary not built")
class VerifyAgainstPython(unittest.TestCase):
    """``hw verify`` reproduces the headline numbers of the Python experiments (e1-e8) recorded in sit_results.json."""

    @classmethod
    def setUpClass(cls):
        out = subprocess.run([str(hw_binary()), "verify", "--json"], capture_output=True, text=True, check=True)
        cls.rs = json.loads(out.stdout)
        ref = ROOT / "reports" / "symmetry_in_time_20261201" / "results" / "sit_results.json"
        cls.py = json.loads(ref.read_text())

    def test_every_check_passes(self):
        failed = [c["name"] for c in self.rs["checks"] if not c["pass"]]
        self.assertEqual(failed, [])
        self.assertGreaterEqual(len(self.rs["checks"]), 20)


if __name__ == "__main__":
    unittest.main()
