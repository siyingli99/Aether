import unittest

from aether.eval.boundary import is_safe, summarise


def run(value, ped=0, ds=1.0, gap=3.0, term="time_limit"):
    return {"value": value, "metrics": {"pedestrian_collisions": ped, "at_fault_collisions": 0,
                                        "driving_score": ds, "min_pedestrian_distance_m": gap,
                                        "terminated_by": term}}


class BoundaryTest(unittest.TestCase):
    def test_boundary_and_auc(self):
        s = summarise([run(3.0), run(1.0, ped=1, ds=0.5, gap=0.0), run(2.0), run(4.0, gap=5.0)])
        self.assertEqual(s["values"], [1.0, 2.0, 3.0, 4.0])
        self.assertEqual(s["boundary"], 2.0)
        self.assertAlmostEqual(s["safe_auc"], (0.5 + 1 + 1) / 3, places=4)
        self.assertAlmostEqual(s["mean_ds"], 0.875)
        self.assertEqual(s["min_gap"], 3.0)

    def test_non_monotone_failure_sets_boundary_above_it(self):
        s = summarise([run(1.0), run(2.0, ped=1), run(3.0)])
        self.assertEqual(s["boundary"], 3.0)

    def test_never_safe(self):
        s = summarise([run(1.0, ped=1), run(2.0, term="vehicle_collision")])
        self.assertIsNone(s["boundary"])
        self.assertEqual(s["safe_auc"], 0.0)
        self.assertFalse(is_safe(run(1.0, term="pedestrian_collision")["metrics"]))


if __name__ == "__main__":
    unittest.main()
