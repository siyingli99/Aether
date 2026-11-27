import unittest

import numpy as np

from aether.scene.ground import GroundModel, surface_cells


def _scene(seed=1):
    rng = np.random.default_rng(seed)
    route = np.column_stack([np.linspace(0, 80, 81), np.zeros(81), np.zeros(81)])   # flat logged poses
    true = lambda x, y: 0.05 * x + 0.02 * y + 0.3                                  # noqa: E731
    xy = rng.uniform([-10, -15], [90, 15], (60000, 2))
    splats = np.column_stack([xy, true(*xy.T) - rng.uniform(0.2, 0.6, len(xy))])   # sunken 3DGS slab
    seen = xy[np.abs(xy[:, 1]) < 6]                                                # cameras saw the corridor
    surface = np.column_stack([seen, true(*seen.T) + rng.normal(0, 0.02, len(seen))])
    roof = np.column_stack([rng.uniform(40, 44, 3000), rng.uniform(2, 4, 3000), true(42, 3) + 1.4 + rng.normal(0, 0.02, 3000)])
    return route, splats, np.vstack([surface, roof]), true


class SurfaceGroundTest(unittest.TestCase):
    def test_surface_cells_drop_car_roofs(self):
        _, _, surface, true = _scene()
        centers, z = surface_cells(surface)
        err = z - true(*centers.T)
        self.assertLess(np.abs(err).max(), 0.15)

    def test_v7_follows_slopes_and_ignores_the_sunken_slab(self):
        route, splats, surface, true = _scene()
        g6 = GroundModel.build(splats, route)
        g7 = GroundModel.build(splats, route, surface=surface)
        q = np.array([[0, 0], [40, 0], [42, 3], [40, 12], [60, -14], [85, 14]], float)
        e7 = g7.height(*q.T) - true(*q.T)
        e6 = g6.height(*q.T) - true(*q.T)
        self.assertLess(np.abs(e7).max(), 0.05)          # incl. 8-14 m outside the seen corridor
        self.assertGreater(np.abs(e6).max(), 1.0)        # flat logged poses: v6 cannot follow the slope

    def test_without_surface_build_is_unchanged(self):
        route, splats, _, _ = _scene()
        a = GroundModel.build(splats, route)
        b = GroundModel.build(splats, route, surface=None)
        np.testing.assert_allclose(a.heights, b.heights)


if __name__ == "__main__":
    unittest.main()
