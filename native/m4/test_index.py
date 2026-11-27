import unittest

import numpy as np

from native.m4.index import HammingIndex, NibbleRule
from native.program import q8_program
from native.runtime import Runtime


def reference(db, q):
    rows = [int.from_bytes(row, "little") for row in db]
    def nearest(query):
        v = int.from_bytes(query, "little")
        d, i = min(((r ^ v).bit_count(), i) for i, r in enumerate(rows))
        return [i, d]
    return [nearest(query) for query in q]


class RecallTests(unittest.TestCase):
    def test_exact_on_tapes_partial_tiles_ties_and_reused_slots(self):
        rng = np.random.default_rng(42)
        tapes = Runtime().once(q8_program(12), rng.bytes(35*512))
        db = np.frombuffer(tapes, np.uint8).reshape(-1,512).copy()
        db[32] = db[1]
        queries = rng.integers(0,256,(51,512),dtype=np.uint8)
        queries[[0,17,50]] = db[[32,34,0]]
        expected = reference(db, queries)
        for backend in ("neon","sme2","metal"):
            data = db.copy()
            with HammingIndex(data, backend) as index:
                data.fill(0)
                for n in (1,16,17,51,3):
                    np.testing.assert_array_equal(index.search(queries[:n]), expected[:n])
            with self.assertRaisesRegex(RuntimeError, "closed"):
                index.search(queries)

    def test_maximum_distance_and_unaligned_query(self):
        q = np.zeros(513,dtype=np.uint8)[1:].reshape(1,-1)
        for backend in ("neon","sme2","metal"):
            with HammingIndex(np.full((1,512),255,np.uint8), backend) as idx:
                np.testing.assert_array_equal(idx.search(q), [[0,4096]])

    def test_rejects_nonpacked_shapes(self):
        with self.assertRaises(ValueError):
            HammingIndex(np.zeros((1,512)))
        with HammingIndex(np.zeros((1,512),np.uint8)) as idx:
            for shape in ((0,512),(2,511),(1025,512)):
                with self.assertRaises(ValueError):
                    idx.search(np.empty(shape,np.uint8))

    def test_partial_luti4_segments_against_all_input_minterms(self):
        from das_agi.spectral import SpectralLearner
        x = ((np.arange(16)[:,None] >> np.arange(3,-1,-1)) & 1).astype(np.uint8)
        inputs = np.tile(x,(9,1))[:131]
        for i in range(16):
            y = np.arange(16)==i
            model = SpectralLearner(max_degree=4,max_terms=16).fit(x,y)
            rule = NibbleRule(dict(n=4,bias=model.bias,weights=model.weights))
            np.testing.assert_array_equal(rule.labels_from_features(inputs), np.resize(y,len(inputs)))
        with self.assertRaises(ValueError):
            rule.labels(np.zeros(63,np.uint8),127)
