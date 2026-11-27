import unittest

import numpy as np

from das_agi.clifford import CliffordAlgebra
from das_agi.order_audit import evaluate_length


class OrderAuditTests(unittest.TestCase):
    def test_oriented_bivectors_and_rotors(self):
        for n in (2, 3, 4):
            cl = CliffordAlgebra(n)
            unit = np.eye(cl.matrix_dim)
            for i in range(n):
                for j in range(n):
                    if i == j:
                        np.testing.assert_array_equal(cl.bivector(i, j), np.zeros_like(unit))
                        with self.assertRaises(ValueError):
                            cl.rotor(0.6, i, i)
                        continue
                    np.testing.assert_array_equal(cl.bivector(i, j), cl.generators[i] @ cl.generators[j])
                    np.testing.assert_allclose(cl.rotor(0.6, i, j) @ cl.rotor(0.6, j, i),
                                               unit, rtol=0, atol=1e-14)
            for axes in ((-1, 0), (0, n)):
                with self.assertRaises(IndexError):
                    cl.bivector(*axes)

    def test_hamilton_orientation_preserved(self):
        cl = CliffordAlgebra(3)
        q = cl.quaternion_basis()
        assert q is not None
        i, j, k = (q[key] for key in "ijk")
        for a, b, c in ((i, j, k), (j, k, i), (k, i, j)):
            np.testing.assert_array_equal(a @ b, c)
            np.testing.assert_array_equal(b @ a, -c)
            np.testing.assert_array_equal(a @ a, -np.eye(cl.matrix_dim))

    def test_word_readouts(self):
        for length in (0, 1, 2, 6):
            row = evaluate_length(length)
            self.assertEqual(row["clifford_correct"], 2**length)
            self.assertEqual(row["xor_quotient_correct"], 2**length)
        # ii = jj = -1; ij and ji share XOR state but have opposite labels.
        self.assertEqual(evaluate_length(2)["xor_best_correct"], 3)

    def test_even_length_xor_ceiling(self):
        for length in (4, 6, 8):
            best = (2**length + 2**(length // 2)) // 2
            self.assertEqual(evaluate_length(length)["xor_best_correct"], best)


if __name__ == "__main__":
    unittest.main()
