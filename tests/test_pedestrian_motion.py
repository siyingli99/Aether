import math

import numpy as np
import pytest

from aether.render.pedestrian_assets import (PedestrianMotion, heading_of, motion_from_track,
                                             quat_axis_angle, quat_mul, world_root)

UP_Z = np.array([0.0, 0.0, 1.0])
UP_NEG_Y = np.array([0.0, -1.0, 0.0])       # DriveStudio nuScenes scene frame (camera-like)


def _walk(up, heading, speed=1.4, dt=0.1, n=40, period=10):
    """Straight walk with a periodic 'leg' joint and a fixed body-relative root."""
    from aether.render.pedestrian_assets import plane_basis
    _, e1, e2 = plane_basis(up)
    direction = math.cos(heading) * e1 + math.sin(heading) * e2
    trans = np.array([direction * speed * dt * k for k in range(n)])
    body = np.tile([1.0, 0, 0, 0], (n, 23, 1))
    for k in range(n):
        body[k, 0] = quat_axis_angle([1, 0, 0], 0.4 * math.sin(2 * math.pi * k / period))
    rel = quat_axis_angle([1, 0, 0], 0.3)                      # some fixed body tilt
    root = np.array([quat_mul(quat_axis_angle(up, heading), rel)] * n)
    return root, body, trans, rel


@pytest.mark.parametrize("up", [UP_Z, UP_NEG_Y])
def test_motion_is_relative_to_heading(up):
    root, body, trans, rel = _walk(up, heading=1.0)
    clip = motion_from_track(root, body, trans, 0.1, up, min_length=2.0)
    assert clip is not None
    assert clip.speed == pytest.approx(1.4, rel=1e-3)
    # Replaying at the recorded heading reproduces the recorded root ...
    assert abs(np.dot(world_root(clip.rel_root[5], 1.0, up), root[5])) == pytest.approx(1.0, abs=1e-6)
    # ... and another heading only rotates it about the up axis.
    new = world_root(clip.rel_root[5], -2.0, up)
    expect = quat_mul(quat_axis_angle(up, -2.0), rel)
    assert abs(np.dot(new, expect)) == pytest.approx(1.0, abs=1e-6)


def _rotate(q, v):
    from aether.render.pedestrian_assets import quat_mul as qm
    p = np.concatenate([[0.0], v])
    return qm(qm(q, p), q * np.array([1, -1, -1, -1]))[1:]


@pytest.mark.parametrize("up", [UP_Z, UP_NEG_Y, np.array([0.0, 0.1, 1.0])])
def test_procedural_walk_upright_and_facing_heading(up):
    from aether.render.pedestrian_assets import plane_basis, procedural_walk
    clip = procedural_walk(speed=1.3)
    assert clip.cyclic and clip.speed == pytest.approx(1.3)
    u, e1, e2 = plane_basis(up)
    h = 0.7
    root = world_root(clip.rel_root[0], h, up)
    np.testing.assert_allclose(_rotate(root, [0, 1, 0]), u, atol=1e-6)          # SMPL up -> scene up
    np.testing.assert_allclose(_rotate(root, [0, 0, 1]),                        # SMPL front -> heading
                               math.cos(h) * e1 + math.sin(h) * e2, atol=1e-6)


def test_clip_transfers_between_axis_conventions():
    """A clip recorded in a -y-up scene replays upright in a z-up scene."""
    from aether.render.pedestrian_assets import procedural_walk
    gait = procedural_walk()
    root_src = np.array([world_root(gait.rel_root[0], 0.4, UP_NEG_Y)] * 40)
    _, _, trans, _ = _walk(UP_NEG_Y, heading=0.4)
    clip = motion_from_track(root_src, gait.body[np.arange(40) % (len(gait.body) - 1)], trans, 0.1,
                             UP_NEG_Y, min_length=2.0)
    root_dst = world_root(clip.rel_root[3], -1.0, UP_Z)
    np.testing.assert_allclose(_rotate(root_dst, [0, 1, 0]), UP_Z, atol=1e-6)


def test_loop_point_found_on_periodic_gait():
    root, body, trans, _ = _walk(UP_Z, heading=0.0, n=40, period=10)
    clip = motion_from_track(root, body, trans, 0.1, UP_Z, min_length=2.0)
    assert clip.cyclic
    # Loop closes on a whole number of gait periods, last frame equals the first.
    assert (len(clip.arc) - 1) % 10 == 0
    np.testing.assert_allclose(clip.body[-1], clip.body[0])
    # Playback wraps: distance L and 0 give the same pose.
    _, a = clip.pose_at(0.0)
    _, b = clip.pose_at(clip.length)
    np.testing.assert_allclose(a, b, atol=1e-9)


def test_short_or_standing_tracks_rejected():
    root, body, trans, _ = _walk(UP_Z, heading=0.0, speed=0.1, n=20)
    assert motion_from_track(root, body, trans, 0.1, UP_Z, min_length=2.0) is None


def test_pose_at_interpolates(tmp_path):
    rel = np.tile([1.0, 0, 0, 0], (3, 1))
    body = np.tile([1.0, 0, 0, 0], (3, 23, 1))
    body[2, 0] = quat_axis_angle([1, 0, 0], 1.0)
    clip = PedestrianMotion(rel, body, np.array([0.0, 1.0, 2.0]), 0.5, cyclic=False)
    _, mid = clip.pose_at(1.5)
    angle = 2 * math.acos(min(1.0, abs(mid[0, 0])))
    assert angle == pytest.approx(0.5, abs=0.02)
    path = clip.save(tmp_path / "m.npz")
    again = PedestrianMotion.load(path)
    np.testing.assert_allclose(again.body, clip.body)
    assert again.cyclic is False and again.frame_dt == 0.5


def test_heading_of_matches_basis():
    assert heading_of(np.array([1.0, 0, 0]), UP_Z) == pytest.approx(0.0)
    assert heading_of(np.array([0.0, 1.0, 0]), UP_Z) == pytest.approx(math.pi / 2)
