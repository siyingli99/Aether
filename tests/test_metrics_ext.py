import numpy as np
import pytest

from aether.eval.metrics import PENALTY, score_episode
from aether.sim.route import Route


def _state(x, y, speed=5.0, type_="car", length=4.5, width=1.9):
    return {"x": x, "y": y, "yaw": 0.0, "speed": speed, "length": length, "width": width,
            "type": type_}


def _steps(n=20, dt=0.5, extra=None, lateral=None):
    steps = []
    for k in range(n):
        y = 0.0 if lateral is None else lateral(k)
        states = {"ego": _state(2.5 * k, y)}
        if extra:
            states.update(extra(k))
        steps.append((k * dt, k, states))
    return steps


ROUTE = Route(np.column_stack([np.arange(0, 60, 1.0), np.zeros(60)]), 0.5)


def expert(t):
    return min(1.0, t * 5.0 / ROUTE.length)


def test_clean_episode_scores_rc():
    m = score_episode(_steps(), [], ROUTE, expert)
    assert m.driving_score == pytest.approx(m.rc, abs=1e-3)
    assert m.pedestrian_collisions == 0 and m.min_pedestrian_distance_m is None
    assert not m.wrong_route


def test_pedestrian_collision_penalty_and_distance():
    ped = lambda k: {"p1": _state(20.0, 0.0, 1.2, "pedestrian", 0.6, 0.6)}
    events = [{"type": "vehicle_collision", "step": 8, "time": 4.0, "other": "p1",
               "other_type": "pedestrian", "at_fault": True}]
    m = score_episode(_steps(extra=ped), events, ROUTE, expert)
    assert m.pedestrian_collisions == 1
    assert m.collisions == 0                         # vehicles only
    assert m.nc == 0.0
    assert m.min_pedestrian_distance_m == pytest.approx(0.0)
    assert m.driving_score == pytest.approx(m.rc * PENALTY["pedestrian"], abs=1e-3)


def test_off_road_counted_per_incident():
    events = [{"type": "off_road", "step": s, "time": s * 0.5} for s in (3, 4, 5, 10, 11)]
    m = score_episode(_steps(), events, ROUTE, expert)
    assert m.off_road_incidents == 2
    assert m.driving_score == pytest.approx(m.rc * PENALTY["off_road"] ** 2, abs=1e-3)


def test_wrong_route_needs_sustained_offset():
    brief = score_episode(_steps(lateral=lambda k: 8.0 if k in (5, 6) else 0.0), [], ROUTE, expert)
    assert not brief.wrong_route                      # 0.5 s only
    long = score_episode(_steps(lateral=lambda k: 8.0 if k >= 5 else 0.0), [], ROUTE, expert)
    assert long.wrong_route and long.max_route_offset_m == pytest.approx(8.0)
