import unittest

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from das_agi.h2q_local_world import ResidualBank, rollout


class LocalWorldTests(unittest.TestCase):
    def test_ordered_branch_and_prefix(self):
        a = np.array([[[.5, 0., 0.], [0., .5, 0.]]])
        q = np.array([[1., 0., 0., 0.]])
        def run(steps):
            return rollout(lambda z: z[:, 3:6], q, np.zeros((1, 3)), steps,
                           np.array([[1., 0.]]), np.zeros((1, 3)))
        result = run(a)
        target = (Rotation.from_rotvec(a[0, 0])*Rotation.from_rotvec(a[0, 1])).as_quat()
        np.testing.assert_allclose(result[0, 1], np.roll(target, 1), atol=1e-12)
        np.testing.assert_array_equal(result[:, :1], run(a[:, :1]))
        self.assertFalse(np.allclose(run(a[:, ::-1])[:, -1], result[:, -1]))

    def test_routed_residual_and_empty_bucket(self):
        encoder = ResidualBank.new_encoder()
        encoder.proj.copy_(torch.tensor([[1.]*16, [0.]*16]))
        bank = ResidualBank(encoder, np.array([[1., 0.], [.8, .6]]),
                            np.array([[1., 2., 3.], [3., 4., 5.]]))
        np.testing.assert_array_equal(bank.query(np.array([[1., 0.], [-1., 0.]]), "hash"),
                                      [[2., 3., 4.], [0., 0., 0.]])
