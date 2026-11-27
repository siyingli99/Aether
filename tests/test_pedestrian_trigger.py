import math
import unittest

import numpy as np

from aether.render.pedestrian_assets import procedural_walk
from aether.traffic.model import AgentState
from aether.traffic.pedestrians import PedestrianManager, Walker


def walker(trigger):
    return Walker(id="p", path=np.array([[30.0, -6.0], [30.0, 6.0]]), speed=1.5, start_time=None,
                  trigger=trigger, conflict=np.array([30.0, 0.0]), slot=0, motion=procedural_walk())


def manager():
    m = object.__new__(PedestrianManager)
    m.time = 0.0
    return m


class TriggerTest(unittest.TestCase):
    def test_arc_to_conflict(self):
        self.assertAlmostEqual(walker({"ttc": 1.0}).to_conflict, 6.0)

    def test_ttc_versus_arrival_ttc(self):
        m = manager()
        ego = lambda x: AgentState("ego", x, 0.0, 0.0, 10.0)   # 10 m/s toward x = 30
        # ttc 2 s: starts at 20 m from the conflict point.
        self.assertFalse(m._triggered(walker({"ttc": 2.0}), ego(9.0)))
        self.assertTrue(m._triggered(walker({"ttc": 2.0}), ego(10.5)))
        # arrival_ttc 2 s: needs 6 m / 1.5 m/s = 4 s to reach it, so starts at 6 s = 60 m.
        self.assertTrue(m._triggered(walker({"arrival_ttc": 2.0}), ego(-29.0)))
        self.assertFalse(m._triggered(walker({"arrival_ttc": 2.0}), ego(-31.0)))

    def test_no_trigger_once_past(self):
        self.assertFalse(manager()._triggered(walker({"arrival_ttc": 2.0}), AgentState("ego", 31.0, 0.0, 0.0, 10.0)))


if __name__ == "__main__":
    unittest.main()
