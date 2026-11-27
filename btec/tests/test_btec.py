"""BTEC unit tests: encoders, shared memory, .btec format, hard collapse, native runtime, audit,
decompiler and MCP server.  Run from the btec/ directory:  python -m unittest discover -s tests
"""
import json
import os
import platform
import subprocess
import sys
import tempfile
import unittest
import uuid
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from packer import encoders as E  # noqa: E402
from packer import shm  # noqa: E402
from synth import btecfmt as F  # noqa: E402
from synth import decompile as D  # noqa: E402
from synth.difflogic import BTECNet  # noqa: E402

NATIVE = platform.system() == "Darwin" and platform.machine() == "arm64"


def random_program(rng, *, two_input=False, aliased_outputs=True):
    """Random valid .btec program (vector + pool + scalar), including outputs that alias inputs,
    repeat, invert or are constant, which exercises every path of the output-region lowering."""
    planes = int(rng.choice([0, 1, 2, 3]))
    scal_in = int(rng.integers(0, 120))
    input_bits = max(planes * 256, scal_in, 8)
    input_bits = (input_bits + 7) // 8 * 8
    nv = int(rng.integers(0, 60)) if planes else 0
    vec = []
    for i in range(nv):
        ids = planes + i
        vec.append([int(rng.integers(0, 256))] + sum([[int(rng.integers(max(0, ids - 6), ids)),
                                                        int(rng.choice([0, 1, 2, 7, 63]))] for _ in range(3)], []))
    nvt = planes + nv
    pool = []
    for _ in range(int(rng.integers(0, 20)) if planes else 0):
        st = int(rng.integers(0, 256))
        pool.append([int(rng.integers(max(0, nvt - 8), nvt)), st, int(rng.integers(1, 257 - st))])
    classes, group = int(rng.integers(1, 8)), int(rng.choice([1, 3, 16, 17, 40]))
    base = scal_in + len(pool)
    ns = max(0, classes * group - base) + int(rng.integers(1, 300))
    scal = []
    for i in range(ns):
        ids = base + i
        if ids == 0:
            scal.append([0xFF, 0, 0, 0])  # wire 0 has no earlier operand; only reachable when base == 0
            continue
        if aliased_outputs and i >= ns - classes * group and rng.random() < 0.3:
            src = int(rng.integers(0, ids))
            scal.append([int(rng.choice([0xAA, 0x55, 0x00, 0xFF])), src, src, src])
            continue
        a, b, c = (int(rng.integers(max(0, ids - 30), ids)) for _ in range(3))
        scal.append([int(rng.integers(0, 256)), a, b, a if two_input else c])
    if base == 0:
        scal = scal[1:] if len(scal) > classes * group else scal
        if scal and scal[0][1:] != [0, 0, 0]:
            raise ValueError("first scalar frame must not reference a later wire")
    return F.Program(input_bits, classes, group, planes, scal_in, 3, "test",
                     np.array(vec, np.int64).reshape(-1, 7), np.array(pool, np.int64).reshape(-1, 3),
                     np.array(scal, np.int64).reshape(-1, 4))


def valid_programs(seed, n, **kw):
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        try:
            p = random_program(rng, **kw)
            data = p.to_bytes()
        except ValueError:
            continue
        out.append((p, data))
    return out


class TestEncoders(unittest.TestCase):
    def test_dna_two_bit_code_and_roundtrip(self):
        cells, info = E.encode_dna(["ACGT", "acgtN"], 512)
        self.assertEqual(cells.shape, (2, 64))
        self.assertEqual(cells[0, 0], 0b11100100)  # A=00 C=01 G=10 T=11, low bit first
        self.assertEqual(info["ambiguous_bases"], 1)
        self.assertEqual(E.decode_dna(cells, 4), ["ACGT", "ACGT"])
        seqs = ["".join(np.random.default_rng(1).choice(list("ACGT"), 256))]
        self.assertEqual(E.decode_dna(E.encode_dna(seqs, 512)[0], 256), seqs)

    def test_thermometer_is_monotone(self):
        x = np.random.default_rng(0).normal(size=(500, 3))
        thr = E.fit_thermometer(x, 16)
        bits = E.unpack_bits(E.encode_thermometer(x, thr), 48).reshape(500, 3, 16)
        self.assertTrue(np.all(np.diff(bits.astype(int), axis=2) <= 0))  # 1...10...0 per feature
        np.testing.assert_array_equal(bits[:, 1, 5], (x[:, 1] > thr[1, 5]).astype(np.uint8))

    def test_wafer_and_can(self):
        m = np.array([[0, 1], [2, 1]])
        bits = E.unpack_bits(E.encode_wafer([m], side=2), 8)[0]
        np.testing.assert_array_equal(bits, [0, 0, 1, 0, 0, 1, 1, 0])
        with self.assertRaises(ValueError):
            E.encode_wafer([np.array([[3]])])
        cell = E.encode_can([(0x123, False, 2, b"\xAB\xCD")])[0]
        head = int.from_bytes(cell[:8].tobytes(), "little")
        self.assertEqual(head & ((1 << 29) - 1), 0x123)
        self.assertEqual((head >> 32) & 0xF, 2)
        self.assertEqual(cell[8:10].tolist(), [0xAB, 0xCD])
        with self.assertRaises(ValueError):
            E.encode_can([(0x800, False, 0, b"")])
        frame, flag = E.parse_hcrl_csv_line("1478198376.389427,0316,8,05,21,68,09,21,21,00,6f,R")
        self.assertEqual((frame[0], frame[2], flag), (0x316, 8, "R"))


class TestSharedMemory(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.cells = rng.integers(0, 256, (37, 64), dtype=np.uint8)
        self.labels = rng.integers(0, 2, 37).astype(np.uint8)

    def check(self, slab):
        self.assertEqual((slab.rows, slab.row_bytes, slab.schema), (37, 64, "dna2b512"))
        np.testing.assert_array_equal(slab.cells, self.cells)
        np.testing.assert_array_equal(slab.labels, self.labels)
        self.assertEqual(slab.meta, {"k": 1})

    def test_file_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.bits"
            shm.write_file(p, self.cells, self.labels, cell_bits=512, n_classes=2, schema="dna2b512", meta={"k": 1})
            with shm.Slab(str(p)) as slab:
                self.check(slab)

    def test_posix_slot_roundtrip(self):
        slot = "btec_ut_" + uuid.uuid4().hex[:8]
        info = shm.create_slot(slot, self.cells, self.labels, cell_bits=512, n_classes=2, schema="dna2b512",
                               meta={"k": 1})
        try:
            self.assertEqual(info["bytes"] % shm.PAGE, 0)
            with shm.Slab(slot) as slab:
                self.check(slab)
        finally:
            self.assertTrue(shm.release_slot(slot))
        self.assertFalse(shm.release_slot(slot))


class TestFormat(unittest.TestCase):
    def test_roundtrip_and_crc(self):
        for p, data in valid_programs(3, 10):
            q = F.from_bytes(data)
            self.assertEqual(q.to_bytes(), data)
            self.assertTrue(all(len(f) == 8 for f in [data[64 + 8 * i: 72 + 8 * i] for i in range(p.n_frames)]))
            bad = bytearray(data)
            if len(bad) > 64:
                bad[-1] ^= 1
                with self.assertRaises(ValueError):
                    F.from_bytes(bytes(bad))


class TestHardCollapse(unittest.TestCase):
    """argmax-collapsed torch model and the exported .btec frames must agree bit-exactly."""

    def check(self, cfg, input_bits):
        torch.manual_seed(0)
        m = BTECNet(cfg).eval()
        with torch.no_grad():
            for p in m.parameters():
                p.normal_(0, 3)  # random gate choices, far from the residual init
        bits = torch.randint(0, 2, (300, input_bits), dtype=torch.uint8)
        with torch.no_grad():
            want = m.counts(m.bits_to_input(bits), hard=True).round().long().numpy()
        prog = m.to_program("test", input_bits)
        cells = E.pack_bits(bits.numpy())
        np.testing.assert_array_equal(F.scores(F.from_bytes(prog.to_bytes()), cells), want)
        return prog

    def test_fc(self):
        self.check({"planes": 0, "scalar_inputs": 64, "fc": [120, 60], "classes": 3, "seed": 1}, 64)

    def test_conv_pool_fc(self):
        self.check({"planes": 2, "conv": [{"kernels": 4, "depth": 3, "field": 8}], "pool": {"window": 16, "stride": 8},
                    "fc": [64, 32], "classes": 2, "seed": 2}, 512)


@unittest.skipUnless(NATIVE, "native runtime targets Apple silicon")
class TestNativeRuntime(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from runtime import Runtime
        cls.Runtime = Runtime

    def compare(self, programs, seed):
        rng = np.random.default_rng(seed)
        for p, data in programs:
            rb = (p.input_bits // 8 + 7) // 8 * 8
            rows = int(rng.choice([1, 63, 64, 257, 600]))
            cells = rng.integers(0, 256, (rows, rb), dtype=np.uint8)
            ref = F.scores(F.from_bytes(data), cells)
            rt = self.Runtime(data)
            np.testing.assert_array_equal(rt.scores(cells, "single"), ref)
            np.testing.assert_array_equal(rt.scores(cells, "net"), ref)
            for backend in ("single", "single-mt", "batch", "metal"):
                np.testing.assert_array_equal(rt.predict(cells, backend, threads=3), ref.argmax(1), err_msg=backend)

    def test_random_programs_three_input(self):
        self.compare(valid_programs(10, 25), 10)

    def test_random_programs_two_input_fast_path(self):
        self.compare(valid_programs(11, 25, two_input=True), 11)

    def test_difflogic_export(self):
        torch.manual_seed(0)
        m = BTECNet({"planes": 0, "scalar_inputs": 64, "fc": [200, 100], "classes": 5, "seed": 3}).eval()
        with torch.no_grad():
            for p in m.parameters():
                p.normal_(0, 3)
        data = m.to_program("test", 64).to_bytes()
        self.compare([(F.from_bytes(data), data)], 12)

    def test_gate1_audit(self):
        sys.path.insert(0, str(ROOT / "src" / "runtime"))
        import audit
        rep = audit.audit()
        self.assertEqual(rep["hot_required_fp_total"], 0)
        self.assertEqual(rep["hot_any_fp_total"], 0)
        self.assertEqual(rep["object_any_fp_total"], 0)
        self.assertTrue(rep["gate1_pass"])

    def test_audit_detects_vector_fp(self):
        # Apple llvm-objdump prints "fadd.4s"; the audit must not miss suffixed vector FP mnemonics.
        sys.path.insert(0, str(ROOT / "src" / "runtime"))
        import audit
        with tempfile.TemporaryDirectory() as d:
            src, obj = Path(d) / "f.cpp", Path(d) / "f.o"
            src.write_text("#include <arm_neon.h>\nfloat32x4_t net_block(float32x4_t a, float32x4_t b)"
                           " { return vaddq_f32(a, b); }\n")
            subprocess.run(["clang++", "-O2", "-c", str(src), "-o", str(obj)], check=True)
            rep = audit.audit([obj], shader=False)
        f = next(iter(rep["objects"]["f.o"].values()))
        self.assertEqual(f["required_fp"]["fadd"], 1)
        self.assertIn("fadd.4s", f["fp_mnemonics"])
        self.assertEqual(rep["object_any_fp_total"], 1)
        self.assertFalse(rep["gate1_pass"])


class TestDecompiler(unittest.TestCase):
    def test_quine_mccluskey_exact(self):
        rng = np.random.default_rng(0)
        for n in range(0, 9):
            for _ in range(5):
                tt = rng.random(1 << n) < rng.random()
                terms = D.quine_mccluskey(tt)
                np.testing.assert_array_equal(D.eval_dnf(terms, n), tt)
                clauses = D.cnf(tt)
                self.assertIsInstance(clauses, list)

    def test_recovers_planted_rule(self):
        # class 1 votes AND(x0, x1); class 0 votes NAND(x0, x1); labels follow x0 & x1 with 5% noise.
        prog = F.Program(8, 2, 1, 0, 4, 2, "test", scal=np.array([[0x88, 0, 1, 0], [0x55, 4, 4, 4], [0xAA, 4, 4, 4]]))
        rng = np.random.default_rng(0)
        bits = rng.integers(0, 2, (4000, 8), dtype=np.uint8)
        y = ((bits[:, 0] & bits[:, 1]) ^ (rng.random(4000) < 0.05)).astype(np.uint8)
        cells = E.pack_bits(bits)
        out = D.decompile(F.from_bytes(prog.to_bytes()), meta={"classes": ["no", "yes"]}, schema="test",
                          val=(cells[:2000], y[:2000]), test=(cells[2000:], y[2000:]), top_k=4)
        yes = [r for r in out["rules"] if r["class"] == "yes" and r["kind"] == "output_gate"]
        self.assertTrue(yes)
        self.assertEqual(yes[0]["dnf"], "(bit0 AND bit1)")
        self.assertTrue(yes[0]["high_confidence"])

    def test_thermometer_rule_drops_impossible_term(self):
        # XOR of two levels of one thermometer feature: (f0 > 0 AND f0 <= 1) OR (f0 <= 0 AND f0 > 1).
        # The second term contradicts the monotone encoding, so only the readable form omits it.
        meta = {"features": ["f0", "f1"], "levels": 16, "thresholds": [list(range(16))] * 2, "classes": ["no", "yes"]}
        prog = F.Program(32, 2, 1, 0, 32, 2, "jet_test", scal=np.array([[0x81, 0, 1, 0], [0x24, 0, 1, 0]]))
        x = np.random.default_rng(0).integers(0, 16, (4000, 2))
        cells = E.pack_bits((x[:, :, None] > np.arange(16)).reshape(4000, 32).astype(np.uint8))
        y = (x[:, 0] == 1).astype(np.uint8)
        out = D.decompile(F.from_bytes(prog.to_bytes()), meta=meta, schema="jet_test",
                          val=(cells[:2000], y[:2000]), test=(cells[2000:], y[2000:]))
        yes = next(r for r in out["rules"] if r["class"] == "yes" and r["kind"] == "output_gate")
        self.assertEqual(yes["dnf"].count(" OR "), 1)
        self.assertEqual(yes["readable"], "(0 < f0 <= 1)")
        self.assertTrue(yes["high_confidence"])


class TestMCPServer(unittest.TestCase):
    def test_handshake_and_tools(self):
        msgs = [{"jsonrpc": "2.0", "id": 1, "method": "initialize",
                 "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "0"}}},
                {"jsonrpc": "2.0", "method": "notifications/initialized"},
                {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
                {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "nope", "arguments": {}}}]
        out = subprocess.run([sys.executable, str(ROOT / "src" / "mcp_server.py")], input="\n".join(map(json.dumps, msgs)) + "\n",
                             capture_output=True, text=True, timeout=60, env={**os.environ, "PYTHONUNBUFFERED": "1"})
        replies = {r["id"]: r for r in map(json.loads, out.stdout.splitlines())}
        self.assertEqual(replies[1]["result"]["protocolVersion"], "2025-06-18")
        names = sorted(t["name"] for t in replies[2]["result"]["tools"])
        self.assertEqual(names, sorted(["btec_pack_bitstream", "btec_synthesize_circuit", "btec_execute_benchmark",
                                        "btec_decompile_symbolic_rules"]))
        self.assertIn("error", replies[3])


if __name__ == "__main__":
    unittest.main()
