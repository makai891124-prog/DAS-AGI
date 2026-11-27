import unittest

import numpy as np

from das_agi.rotation_memory import RotorClassifier, rotor_product


class TransferTests(unittest.TestCase):
    def test_frame_order_and_odd_length(self):
        unit, i, j, k = np.eye(4)
        chain = np.array([[i, j, unit]])
        np.testing.assert_array_equal(rotor_product(chain, body_frame=True), [k])
        np.testing.assert_array_equal(rotor_product(chain, body_frame=False), [-k])

    def test_padding_and_sign_invariant_readout(self):
        unit, i, _, _ = np.eye(4)
        m = RotorClassifier(np.stack([unit, i, -i]), np.eye(10), np.zeros(10))
        rows = m.logits(np.array([[1, 0], [0, 2]]))
        np.testing.assert_array_equal(rows[0], rows[1])
        self.assertEqual(rows[0].argmax(), 4)  # upper triangle entry (1,1)
        with self.assertRaises(ValueError):
            m.logits(np.array([[-1]]))

    def test_finite_order_projection_is_opt_in(self):
        a, b = np.pi/3 + .003, np.pi/5 - .002
        m = RotorClassifier(np.array([[1., 0, 0, 0], [np.cos(a), np.sin(a), 0, 0],
                                      [np.cos(b), 0, np.sin(b), 0]]), np.eye(10), np.zeros(10))
        before = m.transitions.copy()
        new = m.calibrate_a5_pair(joint=False)
        for token, order in [(1, 3), (2, 5)]:
            product = rotor_product(new.transitions[np.full((1, order), token)], body_frame=False)
            np.testing.assert_allclose(product, [[-1, 0, 0, 0]], atol=1e-12)
        np.testing.assert_array_equal(m.transitions, before)
