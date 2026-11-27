import unittest

from aether.scene.sumo_export import _arc_position
from aether.tools.fix_route_spawns import placements


class ArcPositionTest(unittest.TestCase):
    def test_projection_onto_polyline(self):
        lane = [[-38.0, 0.0], [0.0, 0.0], [50.0, 0.0]]
        self.assertAlmostEqual(_arc_position(lane, [0.0, 0.4]), 38.0)
        self.assertAlmostEqual(_arc_position(lane, [10.0, -1.0]), 48.0)

    def test_clamps_to_ends(self):
        self.assertAlmostEqual(_arc_position([[0, 0], [10, 0]], [-5, 1]), 0.0)
        self.assertAlmostEqual(_arc_position([[0, 0], [10, 0]], [15, 0]), 10.0)


class SpawnPlacementTest(unittest.TestCase):
    def test_offsets_are_measured_from_the_ego(self):
        lanes = {"a": [[-40.0, 0.0], [10.0, 0.0]], "b": [[10.0, 0.0], [60.0, 0.0]]}
        plan = {v: (edges, round(pos, 3)) for v, edges, pos, _ in placements(["a", "b"], lanes, [0.0, 0.0])}
        self.assertEqual(plan["ego"], (["a", "b"], 40.0))
        self.assertEqual(plan["bg-001"], (["b"], 2.0))      # 12 m ahead of the ego
        self.assertEqual(plan["bg-003"], (["b"], 33.0))     # 43 m ahead


if __name__ == "__main__":
    unittest.main()
