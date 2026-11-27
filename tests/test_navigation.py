import math

import numpy as np
import pytest

from aether.sim.navigation import (LEFT, RIGHT, STRAIGHT, NavigationParams, Navigator,
                                   aligned_command, flips, logged_frame_command)
from aether.sim.route import Route


def left_turn_route(dt=0.5, speed=8.0):
    """40 m straight east, then a quarter circle (r=10 m) to the north, then 40 m north."""
    pts = []
    step = speed * dt
    for s in np.arange(0, 40, step):
        pts.append((s, 0.0))
    for a in np.arange(0, math.pi / 2, step / 10.0):
        pts.append((40 + 10 * math.sin(a), 10 - 10 * math.cos(a)))
    for s in np.arange(0, 40, step):
        pts.append((50.0, 10 + s))
    return Route(np.array(pts), dt)


def test_point_at_interpolates_and_extrapolates():
    r = Route(np.array([[0.0, 0.0], [10.0, 0.0]]), 1.0)
    assert r.point_at(4.0) == pytest.approx((4.0, 0.0))
    assert r.point_at(-3.0) == pytest.approx((0.0, 0.0))
    assert r.point_at(13.0) == pytest.approx((13.0, 0.0))


def test_aligned_is_straight_when_stopped_before_turn():
    r = left_turn_route()
    # 30 m along the straight, 10 m before the curve.
    cmd, lat = aligned_command(r, 30.0, 0.0, 0.0, speed=0.0)
    assert cmd == STRAIGHT and lat == 0.0
    # The legacy rule follows the logged timeline and already says LEFT.
    legacy, _ = logged_frame_command(r, 30.0, 0.0, 0.0, lookahead_s=3.0)
    assert legacy == LEFT


def test_aligned_announces_turn_at_speed():
    r = left_turn_route()
    cmd, lat = aligned_command(r, 30.0, 0.0, 0.0, speed=8.0)       # 24 m ahead: on the curve
    assert cmd == LEFT and lat > 2.0


def test_right_turn_sign():
    r = left_turn_route()
    mirrored = Route(r.xy * np.array([1.0, -1.0]), r.frame_dt)
    cmd, _ = aligned_command(mirrored, 30.0, 0.0, 0.0, speed=8.0)
    assert cmd == RIGHT


def test_hold_prevents_flicker():
    r = Route(np.array([[0.0, 0.0], [100.0, 0.0]]), 0.5)
    nav = Navigator(r, NavigationParams(hold_s=1.0))
    nav.update(0.0, 0, 0, 0, 5)
    # Force raw commands through the filter by monkeypatching raw_command.
    seq = [LEFT, STRAIGHT, LEFT, STRAIGHT, STRAIGHT, STRAIGHT]
    out = []
    for k, c in enumerate(seq, start=1):
        nav.raw_command = lambda *a, c=c: (c, 0.0)
        out.append(nav.update(k * 0.25, 0, 0, 0, 5))
    # LEFT is issued at once (0.25 s) and kept for >= 1 s despite raw STRAIGHT.
    assert out == [LEFT, LEFT, LEFT, LEFT, STRAIGHT, STRAIGHT]
    assert flips(out) == 0


def test_confirm_delays_switch():
    r = Route(np.array([[0.0, 0.0], [100.0, 0.0]]), 0.5)
    nav = Navigator(r, NavigationParams(confirm_s=0.5, hold_s=0.0))
    nav.update(0.0, 0, 0, 0, 5)
    out = []
    for k in range(1, 5):
        nav.raw_command = lambda *a: (RIGHT, -3.0)
        out.append(nav.update(k * 0.25, 0, 0, 0, 5))
    assert out == [STRAIGHT, STRAIGHT, RIGHT, RIGHT]


def test_same_time_is_cached():
    r = left_turn_route()
    nav = Navigator(r)
    a = nav.update(0.0, 30.0, 0.0, 0.0, 8.0)
    b = nav.update(0.0, 30.0, 0.0, 0.0, 0.0)
    assert a == b == LEFT


def test_flips_counts_reversals():
    assert flips([2, 1, 2, 2, 0, 2]) == 2
    assert flips([2, 2, 1, 1, 1, 1, 1, 2], window=3) == 0


def test_unknown_mode_rejected():
    with pytest.raises(ValueError):
        Navigator(Route(np.zeros((2, 2)) + [[0, 0], [1, 0]], 0.5), NavigationParams(mode="x"))
