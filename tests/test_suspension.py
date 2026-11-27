import math
import unittest

import numpy as np

from aether.scene.ground import GroundModel
from aether.vehicle.suspension import Suspension


class SuspensionTest(unittest.TestCase):
    def test_constant_input_is_reached_without_bias(self):
        s = Suspension(9.0)
        s.reset(0.0, 0.0)
        for _ in range(40):
            s.step(0.03, -0.02, 0.1)
        np.testing.assert_allclose(s.angles, (0.03, -0.02), atol=1e-4)

    def test_noise_is_attenuated(self):
        rng = np.random.default_rng(0)
        noise = rng.normal(0, 0.01, (200, 2))
        s = Suspension(9.0)
        s.reset(0.0, 0.0)
        out = np.array([s.step(*n, 0.1) for n in noise])
        self.assertLess(np.abs(np.diff(out, axis=0)).mean(), 0.4 * np.abs(np.diff(noise, axis=0)).mean())

    def test_zero_omega_is_rigid(self):
        s = Suspension(0.0)
        self.assertEqual(s.step(0.05, 0.01, 0.25), (0.05, 0.01))


class BodyAttitudeTest(unittest.TestCase):
    def test_plane_fit_recovers_grade_and_ignores_bumps(self):
        rng = np.random.default_rng(1)
        y, x = np.mgrid[0:120, 0:120] * 0.5
        heights = 0.05 * x + 0.02 * y + rng.normal(0, 0.04, x.shape)
        g = GroundModel(np.zeros(2), 0.5, heights)
        z, pitch, roll = g.attitude(30.0, 30.0, 0.0, 2.8, 1.6)
        self.assertAlmostEqual(pitch, -math.atan(0.05), delta=0.01)
        self.assertAlmostEqual(roll, math.atan(0.02), delta=0.015)
        self.assertAlmostEqual(z, 0.05 * 30 + 0.02 * 30, delta=0.03)


if __name__ == "__main__":
    unittest.main()
