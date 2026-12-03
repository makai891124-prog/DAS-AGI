"""Parity of hyperworld.h2q with the ORIGINAL H2Q-Transformer main.py, and properties of the reformulation.

The comparison against main.py needs a checkout of makai891124-prog/H2Q-Transformer (env H2Q_ORIG, default
D:\\manhua\\H2Q-Transformer); those tests are skipped when it is absent.  The Rust crate carries its own golden file made
from the original code, so CI does not depend on it.
"""
import os
import sys
import unittest

import torch

from hyperworld import h2q

ORIG = os.environ.get("H2Q_ORIG", r"D:\manhua\H2Q-Transformer")
HAVE_ORIG = os.path.exists(os.path.join(ORIG, "main.py"))

SMALL = dict(dim=128, factor=8, rank=4, depth=2, seq_len=32, heads=8, dropout=0.0)


def tiny(**kw):
    d = dict(SMALL)
    d.update(kw)
    return h2q.H2QConfig(**d)


def fp32_exact():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


@unittest.skipUnless(HAVE_ORIG, "original H2Q-Transformer checkout not found")
class AgainstOriginal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from run_h2q_baseline import load_original

        cwd = os.getcwd()
        os.chdir(ORIG)
        try:
            cls.o = load_original(ORIG)
        finally:
            os.chdir(cwd)
        fp32_exact()

    def _orig_layout(self):
        import inspect
        src = inspect.getsource(self.o.QuaternionAttention.forward)
        return "fixed" if ".transpose(1, 2)" in src else "orig"

    def _orig_gate(self):
        import inspect
        src = inspect.getsource(self.o.QuaternionAttention.forward)
        return "tanh_norm" if "torch.tanh(norm" in src else "adjacent"

    def build(self, seed=0):
        o = self.o
        cfg = dict(o.CONFIG)
        cfg.update(dim=128, factor_size=8, fixed_rank=4, depth=2, seq_len=32, dropout_rate=0.0)
        torch.manual_seed(seed)
        orig = o.H2Q_Transformer_Stream(40, cfg).to(o.device_compute)
        mine_cfg = h2q.config_from_original(cfg, vocab=40, linear="einsum", sdpa=False, layout=self._orig_layout(), gate=self._orig_gate())
        mine = h2q.H2QLM(mine_cfg).to(o.device_compute)
        h2q.load_original_state(mine, orig)
        return orig, mine, cfg

    def test_forward_loss_and_grads_match_original(self):
        orig, mine, cfg = self.build()
        dev = self.o.device_compute
        g = torch.Generator(device="cpu").manual_seed(5)
        x = torch.randint(0, 40, (3, 32), generator=g).to(dev)
        y = torch.randint(0, 40, (3, 32), generator=g).to(dev)
        orig.eval(), mine.eval()
        lo, loss_o, e_o = orig(x, y)
        lm, loss_m, e_m = mine(x, y)
        self.assertLess((lo - lm).abs().max().item(), 2e-4)
        self.assertAlmostEqual(loss_o.item(), loss_m.item(), places=3)
        self.assertAlmostEqual(e_o.item(), e_m.item(), places=3)
        loss_o.backward()
        loss_m.backward()
        po, pm = dict(orig.named_parameters()), dict(mine.named_parameters())
        for name in ("structure_bank.factors_A", "token_emb.weight", "layers.0.attn.q_proj.factors_B", "layers.1.ffn_2.factors_B", "head.weight"):
            a, b = po[name].grad, pm[name].grad
            rel = ((a - b).norm() / (a.norm() + 1e-12)).item()
            self.assertLess(rel, 1e-3, name)  # fp32 GEMMs/einsums in a different summation order

    def test_dense_reformulation_matches_original(self):
        orig, mine, cfg = self.build(1)
        dev = self.o.device_compute
        mine_dense = h2q.H2QLM(h2q.config_from_original(cfg, vocab=40, linear="dense", sdpa=True, layout=self._orig_layout(), gate=self._orig_gate())).to(dev)
        h2q.load_original_state(mine_dense, orig)
        x = torch.randint(0, 40, (2, 32)).to(dev)
        orig.eval(), mine_dense.eval()
        with torch.no_grad():
            d = (orig(x)[0] - mine_dense(x)[0]).abs().max().item()
        self.assertLess(d, 5e-4)


class Properties(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fp32_exact()

    def test_dense_equals_einsum_for_every_structure(self):
        for structure in ("hamilton", "free"):
            torch.manual_seed(0)
            a = h2q.H2QLM(tiny(linear="einsum", sdpa=False, structure=structure))
            b = h2q.H2QLM(tiny(linear="dense", sdpa=True, structure=structure))
            b.load_state_dict(a.state_dict())
            a.eval(), b.eval()
            x = torch.randint(0, 256, (2, 32))
            with torch.no_grad():
                self.assertLess((a(x)[0] - b(x)[0]).abs().max().item(), 1e-4, structure)

    def test_materialised_weight_is_the_kronecker_sum(self):
        torch.manual_seed(1)
        m = h2q.H2QLM(tiny())
        L = m.layers[0].ffn_1
        H, B = m.structure_bank.H(), L.factors_B
        ref = sum(torch.kron(H[r], B[r]) for r in range(H.shape[0]))
        self.assertLess((L.weight() - ref).abs().max().item(), 1e-5)

    def test_hamilton_matrix_is_quaternion_left_multiplication(self):
        # H(q) acting on component-stacked x must equal the Hamilton product q*x for s=1
        a = torch.randn(1, 4, 1, 1)
        x = torch.randn(4)
        H = h2q.hamilton_matrix(a)[0]
        q = a[0, :, 0, 0]
        w = torch.tensor(
            [
                q[0] * x[0] - q[1] * x[1] - q[2] * x[2] - q[3] * x[3],
                q[0] * x[1] + q[1] * x[0] + q[2] * x[3] - q[3] * x[2],
                q[0] * x[2] - q[1] * x[3] + q[2] * x[0] + q[3] * x[1],
                q[0] * x[3] + q[1] * x[2] - q[2] * x[1] + q[3] * x[0],
            ]
        )
        self.assertLess((H @ x - w).abs().max().item(), 1e-6)

    def _reach(self, layout):
        torch.manual_seed(3)
        m = h2q.H2QLM(tiny(layout=layout, depth=2, seq_len=64)).eval()
        x = torch.randint(0, 256, (1, 64))
        with torch.no_grad():
            base = m(x)[0]
            x2 = x.clone()
            x2[0, 0] = (x2[0, 0] + 1) % 256
            d = (m(x2)[0] - base).abs().amax(-1)[0]
        return (d > 1e-6).nonzero().flatten()

    def test_original_layout_sees_only_its_own_block_and_heads_layout_sees_everything(self):
        T, H = 64, 8
        orig = self._reach("orig")
        self.assertEqual(orig.max().item(), T // H - 1)  # positions 0..7 only
        heads = self._reach("heads")
        self.assertEqual(heads.max().item(), T - 1)

    def test_both_layouts_are_causal(self):
        for layout in ("orig", "heads"):
            torch.manual_seed(4)
            m = h2q.H2QLM(tiny(layout=layout, seq_len=64)).eval()
            x = torch.randint(0, 256, (1, 64))
            with torch.no_grad():
                base = m(x)[0]
                x2 = x.clone()
                x2[0, 40] = (x2[0, 40] + 1) % 256
                d = (m(x2)[0] - base).abs().amax(-1)[0]
            self.assertEqual((d[:40] > 1e-6).sum().item(), 0, layout)


class CellNetwork(unittest.TestCase):
    """The quaternion-scan mixers and the position-free / weight-tied options of the cell network."""

    @classmethod
    def setUpClass(cls):
        fp32_exact()

    def test_dense_equals_einsum_for_scan_mixers(self):
        for mixer in ("qscan", "both"):
            torch.manual_seed(0)
            a = h2q.H2QLM(tiny(linear="einsum", sdpa=False, mixer=mixer, layout="heads", pos=False))
            b = h2q.H2QLM(tiny(linear="dense", sdpa=True, mixer=mixer, layout="heads", pos=False))
            b.load_state_dict(a.state_dict())
            a.eval(), b.eval()
            x = torch.randint(0, 256, (2, 32))
            with torch.no_grad():
                self.assertLess((a(x)[0] - b(x)[0]).abs().max().item(), 1e-4, mixer)

    def test_scan_mixers_are_causal_and_see_the_whole_prefix(self):
        for mixer in ("qscan", "both"):
            torch.manual_seed(5)
            m = h2q.H2QLM(tiny(mixer=mixer, layout="heads", pos=False, seq_len=64)).eval()
            x = torch.randint(0, 256, (1, 64))
            with torch.no_grad():
                base = m(x)[0]
                x_late, x_first = x.clone(), x.clone()
                x_late[0, 40] = (x_late[0, 40] + 1) % 256
                x_first[0, 0] = (x_first[0, 0] + 1) % 256
                d_late = (m(x_late)[0] - base).abs().amax(-1)[0]
                d_first = (m(x_first)[0] - base).abs().amax(-1)[0]
            self.assertEqual((d_late[:40] > 1e-6).sum().item(), 0, mixer)
            self.assertGreater(d_late[40].item(), 1e-6, mixer)
            self.assertTrue(bool((d_first > 1e-7).all()), mixer)  # token 0 reaches every later position

    def test_position_free_model_runs_beyond_the_training_length(self):
        torch.manual_seed(6)
        m = h2q.H2QLM(tiny(mixer="qscan", pos=False, seq_len=16)).eval()
        self.assertFalse(hasattr(m, "pos_emb"))
        with torch.no_grad():
            logits = m(torch.randint(0, 256, (1, 1024)))[0]
        self.assertEqual(tuple(logits.shape), (1, 1024, 256))
        self.assertTrue(bool(torch.isfinite(logits).all()))

    def test_weight_tied_rounds_add_depth_but_no_parameters(self):
        torch.manual_seed(7)
        one = h2q.H2QLM(tiny(mixer="both", layout="heads", pos=False, rounds=1)).eval()
        two = h2q.H2QLM(tiny(mixer="both", layout="heads", pos=False, rounds=2)).eval()
        two.load_state_dict(one.state_dict())
        self.assertEqual(one.n_params(), two.n_params())
        x = torch.randint(0, 256, (1, 24))
        with torch.no_grad():
            self.assertGreater((one(x)[0] - two(x)[0]).abs().max().item(), 1e-4)

    def test_out_vocab_sets_the_head_width(self):
        m = h2q.H2QLM(tiny(vocab=2, out_vocab=60, mixer="qscan", pos=False)).eval()
        with torch.no_grad():
            self.assertEqual(m(torch.randint(0, 2, (1, 9)))[0].shape[-1], 60)

    def test_checkpointing_changes_memory_not_loss_or_gradients(self):
        for kw in (dict(), dict(mixer="both", layout="heads", pos=False), dict(mixer="qscan", layout="heads", pos=False), dict(mixer="hscan", layout="heads", pos=False)):
            grads = []
            for ck in (False, True):
                torch.manual_seed(8)
                m = h2q.H2QLM(tiny(linear="dense", checkpoint=ck, **kw))
                m.train()
                x = torch.randint(0, 256, (2, 32))
                loss = m(x, x)[1]
                loss.backward()
                grads.append((loss.item(), {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}))
            (l0, g0), (l1, g1) = grads
            self.assertAlmostEqual(l0, l1, places=5, msg=str(kw))
            self.assertEqual(g0.keys(), g1.keys())
            for n in g0:
                self.assertLess((g0[n] - g1[n]).abs().max().item(), 1e-5, f"{kw} {n}")


class HouseholderScan(unittest.TestCase):
    """The Householder-product mixer: exact orthogonal state, parity control, gate semantics, causality."""

    @classmethod
    def setUpClass(cls):
        fp32_exact()

    def mixer(self, k=3, gate="ste", ch=2, seed=11):
        torch.manual_seed(seed)
        cfg = tiny(mixer="hscan", scan_quats=ch, house_k=k, house_gate=gate, pos=False, layout="heads")
        m = h2q.HouseMix(cfg).double().eval()
        with torch.no_grad():  # route the 16*ch state entries straight to the first outputs
            m.out.weight.zero_()
            m.out.bias.zero_()
            m.out.weight[: 16 * ch, : 16 * ch] = torch.eye(16 * ch, dtype=torch.float64)
        return m, cfg

    def states(self, m, x, ch=2):
        with torch.no_grad():
            return m(x)[..., : 16 * ch].reshape(*x.shape[:2], ch, 4, 4)

    def test_state_is_orthogonal_and_parity_follows_the_gates(self):
        eye = torch.eye(4, dtype=torch.float64)
        m, cfg = self.mixer(k=3, gate="none")
        x = torch.randn(2, 513, cfg.half, dtype=torch.float64)
        s = self.states(m, x)
        self.assertLess((s @ s.transpose(-1, -2) - eye).abs().max().item(), 1e-12)
        det = torch.linalg.det(s)  # K = 3 reflections per token, so det S_t = (-1)^(3t)
        want = (-1.0) ** (3 * torch.arange(1, 514, dtype=torch.float64))
        self.assertLess((det - want.view(1, -1, 1)).abs().max().item(), 1e-9)
        # with the straight-through gate the forward is still an exact 0 / 2 step: orthogonal, and both parities occur
        g, cfg = self.mixer(k=3, gate="ste")
        s = self.states(g, torch.randn(2, 513, cfg.half, dtype=torch.float64))
        self.assertLess((s @ s.transpose(-1, -2) - eye).abs().max().item(), 1e-12)
        det = torch.linalg.det(s)
        self.assertTrue(bool(((det - 1).abs() < 1e-9).any()) and bool(((det + 1).abs() < 1e-9).any()))

    def test_closed_gate_is_the_identity_and_open_gate_is_the_ungated_scan(self):
        g, cfg = self.mixer(k=3, gate="ste")
        n, _ = self.mixer(k=3, gate="none")
        x = torch.randn(1, 64, cfg.half, dtype=torch.float64)
        with torch.no_grad():
            n.u.load_state_dict(g.u.state_dict())
            g.gate.weight.zero_()
            g.gate.bias.fill_(-40.0)
            closed = self.states(g, x)
            g.gate.bias.fill_(40.0)
            opened = self.states(g, x)
        self.assertLess((closed - torch.eye(4, dtype=torch.float64)).abs().max().item(), 1e-12)
        self.assertLess((opened - self.states(n, x)).abs().max().item(), 1e-12)

    def test_straight_through_gradient_reaches_the_gate(self):
        g, cfg = self.mixer(k=2, gate="ste")
        g.train()
        x = torch.randn(1, 32, cfg.half, dtype=torch.float64)
        w = torch.randn(1, 32, cfg.half, dtype=torch.float64)  # ||S||_F^2 is constant on O(4), so use a linear read-out
        (g(x) * w).sum().backward()
        self.assertGreater(g.gate.weight.grad.abs().max().item(), 1e-8)
        self.assertGreater(g.u.weight.grad.abs().max().item(), 1e-8)

    def test_model_is_causal_and_sees_the_whole_prefix(self):
        torch.manual_seed(12)
        m = h2q.H2QLM(tiny(mixer="hscan", layout="heads", pos=False, seq_len=64)).eval()
        self.assertFalse(hasattr(m.layers[0].attn, "q_proj"))  # no attention projections are built
        x = torch.randint(0, 256, (1, 64))
        with torch.no_grad():
            base = m(x)[0]
            late, first = x.clone(), x.clone()
            late[0, 40] = (late[0, 40] + 1) % 256
            first[0, 0] = (first[0, 0] + 1) % 256
            d_late = (m(late)[0] - base).abs().amax(-1)[0]
            d_first = (m(first)[0] - base).abs().amax(-1)[0]
        self.assertEqual((d_late[:40] > 1e-6).sum().item(), 0)
        self.assertGreater(d_late[40].item(), 1e-6)
        self.assertTrue(bool((d_first > 1e-7).all()))


if __name__ == "__main__":
    unittest.main()
