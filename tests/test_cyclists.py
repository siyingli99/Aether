import math
import unittest

import numpy as np


class CyclingPoseTest(unittest.TestCase):
    def test_unit_quaternions_and_pedal_antiphase(self):
        from aether.traffic.pedestrians import cycling_pose
        q0, q1 = cycling_pose(0.0), cycling_pose(math.pi / 2)
        np.testing.assert_allclose(np.linalg.norm(q1, axis=1), 1.0, atol=1e-9)
        self.assertEqual(q0.shape, (23, 4))
        # at phase 0 both legs are mirror images; a quarter turn later they differ
        np.testing.assert_allclose(q0[0], q0[1], atol=1e-9)
        self.assertGreater(np.abs(q1[0] - q1[1]).max(), 0.1)


class WalkerConfigTest(unittest.TestCase):
    def test_vehicle_fields(self):
        from aether.config import PedestriansConfig
        c = PedestriansConfig(vehicles=["data/assets/bikes/x"], walkers=[
            {"path": [[0, 0], [10, 0]], "vehicle": 0, "speed": 5.0}])
        self.assertEqual(c.walkers[0].vehicle, 0)


if __name__ == "__main__":
    unittest.main()
