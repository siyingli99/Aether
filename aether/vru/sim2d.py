"""Lightweight closed-loop harness for VRU interaction tests (no rendering).

An ego vehicle follows a straight or polyline route under a *scripted ego
policy* (constant speed, early yield, late brake, accelerate, ...) or a
reactive IDM-with-pedestrian-yield policy; VRU agents step against the ego's
current state only.  Used for the counterfactual response tests, negative
controls and kinematic/behaviour benchmarks; the full simulator runs the
same agents with rendered sensors and learned planners.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np

from .behavior import Path, Vehicle


@dataclass
class EgoPolicy:
    kind: str = "const"          # const | yield | late_brake | accelerate | stop | idm_yield
    v0: float = 10.0
    brake_at: float = 30.0       # m before the conflict point where yielding starts
    decel: float = 2.5
    accel: float = 1.0
    v_max: float = 15.0
    stop_gap: float = 4.0        # m before the conflict point to stop at


@dataclass
class Ego:
    route: Path
    policy: EgoPolicy
    conflict_s: float
    s: float = 0.0
    v: float = 0.0
    a: float = 0.0
    length: float = 4.6
    width: float = 1.9
    stopped_for: float = 0.0

    def __post_init__(self):
        self.v = self.policy.v0

    def vehicle(self) -> Vehicle:
        p = self.route.point(self.s)
        return Vehicle("ego", float(p[0]), float(p[1]), self.route.heading(self.s), self.v, self.a, self.length,
                       self.width, is_ego=True)

    def step(self, dt: float, vrus: list) -> None:
        pol = self.policy
        d_c = self.conflict_s - self.s - 0.5 * self.length
        a = 0.0
        if pol.kind == "yield" and d_c < pol.brake_at and d_c > -1:
            need = self.v ** 2 / (2 * max(d_c - pol.stop_gap, 0.5))
            a = -min(max(need, 0.0), 6.0)
            if self.v < 0.05:
                self.stopped_for += dt
                if self.stopped_for > 3.0:
                    pol = EgoPolicy("const", v0=pol.v0)
                    self.policy = pol
        elif pol.kind == "late_brake" and d_c < pol.brake_at and d_c > -1:
            a = -pol.decel
        elif pol.kind == "accelerate":
            a = pol.accel if self.v < pol.v_max else 0.0
        elif pol.kind == "stop":
            a = -pol.decel
        elif pol.kind == "idm_yield":
            # yield to a VRU that is in / entering the conflict zone (perceived now)
            blocking = any(v.state()["mode"] in ("CROSS", "RUN", "HESITATE", "START", "RETREAT", "BRAKE")
                           for v in vrus) and d_c > -1
            if blocking and d_c < 40:
                need = self.v ** 2 / (2 * max(d_c - pol.stop_gap, 0.5))
                a = -min(need, 6.0)
            else:
                a = 1.0 * (1 - (self.v / pol.v0) ** 4)
        self.a = a
        self.v = max(0.0, self.v + a * dt)
        self.s += self.v * dt


def _rect_circle(cx, cy, yaw, L, W, px, py, r):
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = px - cx, py - cy
    lx, ly = c * dx + s * dy, -s * dx + c * dy
    qx = min(max(lx, -L / 2), L / 2)
    qy = min(max(ly, -W / 2), W / 2)
    return math.hypot(lx - qx, ly - qy) < r


@dataclass
class Episode:
    t: list = field(default_factory=list)
    ego: list = field(default_factory=list)
    vru: dict = field(default_factory=dict)
    collision: str | None = None
    collision_t: float | None = None


def run(ego: Ego, agents: list, T: float = 15.0, dt: float = 0.1, others: list | None = None) -> Episode:
    ep = Episode()
    t = 0.0
    for a in agents:
        ep.vru[a.id] = []
        if hasattr(a, "others"):
            a.others = [b for b in agents if b is not a]
    while t < T - 1e-9:
        vehs = [ego.vehicle()] + list(others or [])
        for a in agents:
            a.step(t, dt, vehs)
        ego.step(dt, agents)
        t += dt
        ev = ego.vehicle()
        ep.t.append(t)
        ep.ego.append((ev.x, ev.y, ev.yaw, ev.speed, ev.accel))
        for a in agents:
            st = a.state()
            ep.vru[a.id].append((st["x"], st["y"], st["yaw"], st["speed"], st["mode"]))
            r = 0.3 if st["kind"] == "pedestrian" else 0.6
            if ep.collision is None and _rect_circle(ev.x, ev.y, ev.yaw, ev.length, ev.width, st["x"], st["y"], r):
                ep.collision, ep.collision_t = a.id, t
    return ep


def crossing_start(trace, t, path: Path, s_enter: float) -> float | None:
    """First time the agent is past the kerb (arc > s_enter)."""
    for tk, row in zip(t, trace):
        s, _ = path.project(row[:2])
        if s > s_enter + 0.1:
            return tk
    return None


def pet(ep: Episode, path: Path, ego_route: Path, conflict_xy) -> float | None:
    """Post-encroachment time at the conflict point: |t_vru_leaves - t_ego_arrives| style (s).
    Positive: the VRU passed first."""
    cx, cy = conflict_xy
    t_ego = t_vru = None
    for tk, e in zip(ep.t, ep.ego):
        if t_ego is None and (e[0] - cx) * math.cos(e[2]) + (e[1] - cy) * math.sin(e[2]) > -2.3:
            t_ego = tk
    vid = next(iter(ep.vru))
    for tk, row in zip(ep.t, ep.vru[vid]):
        if math.hypot(row[0] - cx, row[1] - cy) < 1.2:
            t_vru = tk
    if t_ego is None or t_vru is None:
        return None
    return t_ego - t_vru
