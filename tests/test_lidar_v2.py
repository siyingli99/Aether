import unittest

import numpy as np

try:
    import torch
except ImportError:          # pragma: no cover
    torch = None


@unittest.skipIf(torch is None, "torch")
class LidarV2Test(unittest.TestCase):
    def test_beam_table_recovers_non_uniform_lasers(self):
        from aether.render.lidar_v2 import BeamTable
        rng = np.random.default_rng(0)
        true = np.sort(np.concatenate([np.linspace(-25, -6, 20), np.linspace(-5.8, 2, 40), np.linspace(3, 15, 4)]))
        e = np.concatenate([t + rng.normal(0, 0.02, int(rng.integers(50, 3000))) for t in true])
        b = BeamTable.estimate(e, 64)
        self.assertLess(np.abs(np.array(b.elevations) - true).max(), 0.02)
        pts, teb, H = b.raster(8, "cpu")
        self.assertEqual(H, 64)
        self.assertEqual(len(teb), 64 // 8 + 1)
        self.assertTrue(torch.all(teb[1:] > teb[:-1]))

    def test_plane_depth_is_exact_on_a_flat_disc(self):
        from aether.render.lidar_v2 import gaussian_planes
        mu = torch.tensor([[12.0, 3.0, -1.8]])
        g = gaussian_planes(mu, torch.tensor([[1.0, 0, 0, 0]]), torch.tensor([[2.0, 2.0, 1e-4]]), torch.zeros(3))
        for target in ([12.0, 3.0, -1.8], [10.0, 1.0, -1.8], [15.0, 4.0, -1.8]):
            p = torch.tensor(target)
            d = p / p.norm()
            t = g[0, 3] / (g[0, :3] @ d)
            self.assertAlmostEqual(float(t), float(p.norm()), delta=2e-3)

    def test_binning_keeps_nearest_return(self):
        from aether.render.lidar_v2 import BeamTable, bin_to_beams
        b = BeamTable.uniform(8, -10, 10, azimuth_resolution=1.0)
        d = torch.tensor([[1.0, 0, 0], [1.0, 0, 0]])
        r, i, h = bin_to_beams(d, torch.tensor([5.0, 3.0]), torch.tensor([0.2, 0.7]), b)
        self.assertEqual(int(h.sum()), 1)
        self.assertAlmostEqual(float(r[h > 0][0]), 3.0)
        self.assertAlmostEqual(float(i[h > 0][0]), 0.7, places=5)

    def test_restormer_shapes(self):
        from aether.refine.lidar_restormer import LidarRestormer
        m = LidarRestormer(width=8, blocks=(1, 1, 1, 1), middle=1).eval()
        with torch.no_grad():
            for H, W in ((32, 360), (40, 250)):
                self.assertEqual(tuple(m(torch.zeros(1, 11, H, W)).shape), (1, 3, H, W))


class LidarMetricsTest(unittest.TestCase):
    def test_perfect_prediction(self):
        from aether.eval.lidar_metrics import evaluate_frame
        p = np.random.default_rng(0).normal(size=(500, 3)) * 10
        m = evaluate_frame(p, p, rays=dict(pred_range=np.ones((2, 2)), gt_range=np.ones((2, 2)),
                                           hit=np.ones((2, 2), bool), pred_drop=np.zeros((2, 2), bool)))
        self.assertAlmostEqual(m["chamfer"], 0.0)
        self.assertAlmostEqual(m["fscore"], 1.0)
        self.assertAlmostEqual(m["depth_rmse"], 0.0)
        self.assertAlmostEqual(m["drop_accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()
