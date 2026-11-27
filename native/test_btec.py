import itertools
import json
import os
from pathlib import Path
import random
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from native.program import compile_pattern, frame, pack_planes, q8_program

BIN = Path(os.environ.get("BTEC_BIN", ROOT / "native/build/btec"))
MASK = (1 << 256) - 1


def reference(code, tape):
    slots = [int.from_bytes(tape[i:i+32], "little") for i in range(0, 512, 32)]
    for word, in struct.iter_unpack("<Q", code):
        lut = word >> 56
        a, b, c = (slots[(word >> s) & 15] for s in (52, 48, 44))
        v = 0
        for k in range(8):
            if lut >> k & 1:
                v |= (a if k & 4 else ~a) & (b if k & 2 else ~b) & (c if k & 1 else ~c)
        v &= MASK
        shift, dst, mask = word >> 36 & 255, word >> 32 & 15, word >> 16 & 65535
        v = ((v << shift) | (v >> (256-shift))) & MASK
        gate = int.from_bytes(mask.to_bytes(2, "little")*16, "little")
        slots[dst] ^= gate & (v ^ slots[dst])
    return b"".join(s.to_bytes(32, "little") for s in slots)


class BtecTests(unittest.TestCase):
    def invoke(self, code, tapes, backend="1", mode="once", rounds=1, check=True):
        with tempfile.NamedTemporaryFile() as f:
            f.write(code)
            f.flush()
            p = subprocess.run([BIN, f.name, mode, str(rounds), backend], input=tapes,
                               capture_output=True, check=check, timeout=30)
        return (p.stdout, json.loads(p.stderr)) if check else p

    def test_all_luts_routes_and_aliases(self):
        rng = random.Random(147)
        tapes = rng.randbytes(5*512)
        # Compare after every LUT, not only after a long, potentially erasing program.
        programs = [frame(k, 0, 1, 2, k%3, route=k, mask=rng.randrange(1, 65536)) for k in range(256)]
        for code in programs:
            out, _ = self.invoke(code, tapes)
            self.assertEqual(out, b"".join(reference(code, tapes[i:i+512]) for i in range(0,len(tapes),512)))

    def test_chained_descriptors_and_partial_gpu_group(self):
        rng = random.Random(12)
        tapes = rng.randbytes(5*512)
        for n in (1, 13, 87):
            code = rng.randbytes(8*n)
            expected = b"".join(reference(code,tapes[i:i+512]) for i in range(0,len(tapes),512))
            for backend in (["1","4","metal"] if os.environ.get("BTEC_TEST_METAL") else ["1","4"]):
                self.assertEqual(self.invoke(code,tapes,backend)[0], expected)

    def test_stop_modes_and_watchdog(self):
        toggle = frame(0x0f,0,0,0,0,signature=65535)
        out, d = self.invoke(toggle, bytes(512), mode="fixed", rounds=2)
        self.assertEqual((out,d["rounds"],d["limit"]), (bytes(512),2,1))
        _, d = self.invoke(toggle, bytes(512), mode="both", rounds=3)
        self.assertEqual((d["resonant"],d["rounds"]), (1,1))
        _, d = self.invoke(frame(0,0,0,0,0), bytes(512), mode="both", rounds=2)
        self.assertEqual((d["fixed"],d["resonant"],d["rounds"]), (1,0,1))

    def test_rejects_bad_shapes_and_over_budget_before_output(self):
        for code, data, rounds in [(b"", bytes(512),1), (b"partial",bytes(512),1),
                                  (bytes(8), bytes(513),1), (bytes(8*4096),bytes(512),65536)]:
            p = self.invoke(code,data,mode="fixed",rounds=rounds,check=False)
            self.assertNotEqual(p.returncode,0)
            self.assertEqual(p.stdout,b"")
            self.assertIn(b"btec:",p.stderr)

    def test_q8_all_4096_words(self):
        from das_agi.order_audit import _LEFT
        rows = list(itertools.product((0,1), repeat=12))
        data, code = pack_planes(rows,4), q8_program(12)
        out, _ = self.invoke(code,data,"4")
        self.assertEqual(self.invoke(code,data,"q8")[0], out)
        if os.environ.get("BTEC_TEST_METAL"):
            self.assertEqual(self.invoke(code,data,"metal")[0], out)
        for i,row in enumerate(rows):
            q = 1
            for token in row:
                q = (1 if q > 0 else -1)*_LEFT[token][abs(q)-1]
            start = (i//256)*512 + i%256//8
            x,y,s = ((out[start+32*j] >> (i%8)) & 1 for j in range(3))
            self.assertEqual((1-2*s)*(1+x+2*y),q)

    def test_exact_fusion_guard_and_nonidentity_start(self):
        data = random.Random(18).randbytes(3*512)
        code = q8_program(5)
        self.assertEqual(self.invoke(code,data,"q8")[0],self.invoke(code,data)[0])
        altered = bytearray(code)
        altered[2] ^= 1
        self.assertNotEqual(self.invoke(altered,data,"q8",check=False).returncode,0)

    def test_export_of_trained_spectral_decisions(self):
        import numpy as np
        from das_agi.spectral import SpectralLearner
        for n in (1,3,5,8):
            rows = list(itertools.product((0,1), repeat=n))
            X = np.array(rows)
            labels = X[:,0] ^ X[:,n//2] ^ X[:,-1]
            model = SpectralLearner(max_degree=3).fit(X,labels)
            code = compile_pattern(dict(n=n,bias=model.bias,weights=model.weights))
            out, _ = self.invoke(code,pack_planes(rows))
            self.assertEqual([(out[32*n+i//8] >> (i%8)) & 1 for i in range(len(rows))],
                             (model.predict(X)>=0.5).tolist())
            self.assertEqual((model.predict(X)>=0.5).tolist(),labels.tolist())

    def test_in_process_batch_boundary_and_abi_rejection(self):
        from native.runtime import PatternPredictor, Runtime
        runtime = Runtime()
        data = random.Random(312).randbytes(5*512)
        for fused in (True,False):
            self.assertEqual(runtime.once(q8_program(5),data,fused_q8=fused),
                             self.invoke(q8_program(5),data)[0])
        with self.assertRaisesRegex(RuntimeError,"canonical Q8"):
            runtime.once(bytes(8),data,fused_q8=True)
        with self.assertRaisesRegex(RuntimeError,"buffer size"):
            runtime.once(b"odd",data)
        pred = PatternPredictor(dict(n=1,bias=.5,weights={"1":-.5}),runtime)
        rows = [[(i//2)%2] for i in range(261)]
        self.assertEqual(pred.labels(rows).tolist(), [r[0] for r in rows])
        with self.assertRaises(ValueError):
            pred.labels([[2]])


if __name__ == "__main__":
    unittest.main()
