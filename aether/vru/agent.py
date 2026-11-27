"""VRU agents: behaviour -> root -> body, plus the baselines they are compared with.

* :class:`PedestrianAgent` -- ours: online intent/gap acceptance
  (:mod:`.behavior`), coupled speed/direction/facing root
  (:class:`.body.PedRoot`), motion-matched, contact-consistent body
  (:class:`.body.PedBody`).
* :class:`ScriptedPedestrian` -- the AETHER v2 walker: waits for an
  ego-state trigger, then moves at constant speed along the path (instant
  start, no reaction); body = walking clip indexed by distance, heading = path
  tangent, whole body lifted so its lowest vertex touches the ground.
* :class:`SocialForcePedestrian` -- a PADSIM-IDMG-style trajectory layer:
  social-force goal attraction with exponential repulsion from vehicles and
  other pedestrians, starting at its scheduled time (no gap acceptance, no
  intent states); same clip-playback body as the scripted walker.

All agents expose ``step(t, dt, vehicles)``, ``state()`` (position, facing,
speed, mode) and ``pose()`` (root rotation, 23 body rotations, pelvis
position; road frame, z up) so the simulator and the benchmarks treat them
identically.
"""
from __future__ import annotations

import math

import numpy as np

from .behavior import Command, Path, PedBehaviorParams, PedestrianBehavior, Vehicle
from .body import BodyParams, PedBody, PedRoot, RootParams, wrap
from .gait import HZ, GaitDB, MotionMatcher, rotz
from .smpl import fk, mat_to_quat, quat_to_mat

SUB = 1.0 / HZ


class PedestrianAgent:
    kind = "pedestrian"

    def __init__(self, id: str, path, s_enter=None, s_exit=None, db: GaitDB | None = None, rest=None, terrain=None,
                 behavior: PedBehaviorParams | None = None, root: RootParams | None = None,
                 body: BodyParams | None = None, seed: int = 0, crosswalk: bool = True, start_s: float = 0.0,
                 start_mode: str = "WALK", matcher_shared=None, mesh=None, active_from: float = 0.0):
        self.id = id
        self.path = path if isinstance(path, Path) else Path(path)
        self.beh = PedestrianBehavior(self.path, s_enter, s_exit, behavior, seed=seed, crosswalk=crosswalk,
                                      start_mode=start_mode)
        p0 = self.path.point(start_s)
        h0 = self.path.heading(start_s)
        self.root = PedRoot(p0.copy(), h0, root or RootParams())
        if start_mode == "WALK":
            self.root.speed = self.beh.p.speed
        self.s = start_s
        self.dist = 0.0
        self.terrain = terrain if terrain is not None else (lambda x, y: np.zeros_like(np.asarray(x, float)))
        self.body = None
        if db is not None:
            mm = MotionMatcher(db, seed=seed, **(matcher_shared or {}))
            self.body = PedBody(db, rest if rest is not None else db.rest, self.terrain, body, matcher=mm, mesh=mesh)
            if start_mode == "WALK":
                # start in a walking frame at the initial speed
                fx, ff = self.root.predict(self.root.speed, h0)
                for _ in range(int(HZ)):
                    self.body.step(SUB, self.root.copy(), fx, ff)
        self.t = 0.0
        self.active_from = active_from
        self.cmd: Command | None = None
        self.last_pose = None
        self.trace: list[tuple] = []

    def step(self, t: float, dt: float, vehicles: list[Vehicle]) -> None:
        n = max(1, int(round(dt / SUB)))
        h = dt / n
        for k in range(n):
            tk = t + k * h
            if tk < self.active_from:
                cmd = Command(0.0, None, None, None, "IDLE")
            else:
                cmd = self.beh.step(tk, h, self.s, self.root.speed, self.root.xy, vehicles)
            self.cmd = cmd
            self.root.step(h, cmd.speed, cmd.direction, cmd.facing)
            self.dist += self.root.speed * h
            s_new, _ = self.path.project(self.root.xy)
            self.s = max(s_new, self.s - 0.5) if cmd.mode != "RETREAT" else s_new
            if self.body is not None:
                fx, ff = self.root.predict(cmd.speed, cmd.direction, cmd.facing)
                self.last_pose = self.body.step(h, self.root, fx, ff, gaze=cmd.gaze)
            self.trace.append((tk + h, *self.root.xy, self.root.facing, self.root.speed, cmd.mode))
        self.t = t + dt

    def state(self) -> dict:
        return dict(id=self.id, x=float(self.root.xy[0]), y=float(self.root.xy[1]), yaw=float(self.root.facing),
                    heading=float(self.root.heading), speed=float(self.root.speed), mode=self.beh.mode, kind=self.kind)

    def pose(self):
        if self.last_pose is None:
            return None
        o = self.last_pose
        return o["root_q"], o["body"], o["pelvis"], o["joints"], o["G"]


# --------------------------------------------------------------------------- #
# baselines
# --------------------------------------------------------------------------- #
class ClipBody:
    """AETHER v2 body: clip pose at the distance walked, heading = given yaw, lowest vertex on the ground."""

    def __init__(self, motion, rest, mesh, terrain):
        self.motion, self.rest, self.mesh, self.terrain = motion, np.asarray(rest, float), mesh, terrain

    def pose(self, xy, yaw, distance, moving: bool):
        from ..render.pedestrian_assets import world_root
        rel, body = self.motion.pose_at(distance) if moving else self.motion.standing()
        root_q = world_root(np.asarray(rel, float), yaw, np.array([0.0, 0.0, 1.0]))
        P, G = fk(self.rest, root_q, np.asarray(body, float), np.zeros(3))
        V = self.mesh.skin(P, G)
        g = float(self.terrain(np.array([xy[0]]), np.array([xy[1]]))[0])
        cen = V[:, :2].mean(0)
        shift = np.r_[np.asarray(xy) - cen, g - V[:, 2].min()]
        P = P + shift
        return root_q, np.asarray(body, float), P[0], P, G


class ScriptedPedestrian:
    kind = "pedestrian"

    def __init__(self, id, path, speed=1.3, trigger=None, conflict_s=None, motion=None, rest=None, mesh=None,
                 terrain=None, start_time=0.0):
        self.id = id
        self.path = path if isinstance(path, Path) else Path(path)
        self.speed = speed
        self.trigger = trigger or {}
        self.conflict_s = conflict_s
        self.start_time = start_time
        self.started = None
        self.s = 0.0
        self.terrain = terrain if terrain is not None else (lambda x, y: np.zeros_like(np.asarray(x, float)))
        self.clip = ClipBody(motion, rest, mesh, self.terrain) if motion is not None and mesh is not None else None
        self.trace = []
        self.last_pose = None
        self.mode = "WAIT"

    def _fire(self, t, vehicles):
        if not self.trigger:
            return t >= self.start_time
        ego = next((v for v in vehicles if v.is_ego), None)
        if ego is None:
            return False
        c = self.path.point(self.conflict_s if self.conflict_s is not None else 0.0)
        ahead = (c[0] - ego.x) * math.cos(ego.yaw) + (c[1] - ego.y) * math.sin(ego.yaw)
        if "distance" in self.trigger and math.hypot(c[0] - ego.x, c[1] - ego.y) <= self.trigger["distance"]:
            return True
        if ahead > 0:
            ttc = ahead / max(ego.speed, 0.1)
            if "ttc" in self.trigger and ttc <= self.trigger["ttc"]:
                return True
            if "arrival_ttc" in self.trigger and ttc <= self.trigger["arrival_ttc"] + (self.conflict_s or 0) / self.speed:
                return True
        return False

    def step(self, t, dt, vehicles):
        n = max(1, int(round(dt / SUB)))
        h = dt / n
        for k in range(n):
            tk = t + k * h
            if self.started is None and self._fire(tk, vehicles):
                self.started = tk
            if self.started is not None:
                self.s = min(self.path.length, self.s + self.speed * h)
            moving = self.started is not None and self.s < self.path.length
            self.mode = "WALK" if moving else ("DONE" if self.started is not None else "WAIT")
            xy = self.path.point(self.s)
            yaw = self.path.heading(self.s)
            if self.clip is not None:
                self.last_pose = self.clip.pose(xy, yaw, self.s, moving)
            self.trace.append((tk + h, *xy, yaw, self.speed if moving else 0.0, self.mode))

    def state(self):
        x, y, yaw, v = self.trace[-1][1:5] if self.trace else (*self.path.point(0), self.path.heading(0), 0.0)
        return dict(id=self.id, x=x, y=y, yaw=yaw, heading=yaw, speed=v, mode=self.mode, kind=self.kind)

    def pose(self):
        return self.last_pose


class SocialForcePedestrian:
    """Helbing social force (goal relaxation + exponential repulsion), PADSIM-IDMG-style trajectory layer."""
    kind = "pedestrian"

    def __init__(self, id, path, speed=1.3, start_time=0.0, motion=None, rest=None, mesh=None, terrain=None,
                 tau=0.5, A_veh=12.0, B_veh=1.2, A_ped=2.1, B_ped=0.3, lookahead=2.0, orca: bool = False,
                 horizon: float = 3.0):
        self.id = id
        self.path = path if isinstance(path, Path) else Path(path)
        self.speed, self.start_time, self.tau = speed, start_time, tau
        self.A_veh, self.B_veh, self.A_ped, self.B_ped, self.lookahead = A_veh, B_veh, A_ped, B_ped, lookahead
        self.orca, self.horizon = orca, horizon
        self.xy = self.path.point(0.0).copy()
        self.v = np.zeros(2)
        self.s = 0.0
        self.dist = 0.0
        self.terrain = terrain if terrain is not None else (lambda x, y: np.zeros_like(np.asarray(x, float)))
        self.clip = ClipBody(motion, rest, mesh, self.terrain) if motion is not None and mesh is not None else None
        self.trace = []
        self.last_pose = None
        self.yaw = self.path.heading(0.0)
        self.mode = "WAIT"
        self.others: list = []

    def step(self, t, dt, vehicles):
        n = max(1, int(round(dt / SUB)))
        h = dt / n
        for k in range(n):
            tk = t + k * h
            if tk >= self.start_time and self.s < self.path.length - 0.2:
                goal = self.path.point(min(self.s + self.lookahead, self.path.length))
                e = goal - self.xy
                e = e / max(np.linalg.norm(e), 1e-6)
                f = (self.speed * e - self.v) / self.tau
                for veh in vehicles:
                    # distance to the vehicle rectangle (approx. by its centre minus half-length along the line)
                    d = self.xy - np.array([veh.x, veh.y])
                    dn = np.linalg.norm(d)
                    r = 0.3 + 0.5 * math.hypot(veh.length, veh.width) * 0.6
                    if dn < 25:
                        f += self.A_veh * math.exp((r - dn) / self.B_veh) * d / max(dn, 1e-6)
                for o in self.others:
                    d = self.xy - np.array([o.state()["x"], o.state()["y"]])
                    dn = np.linalg.norm(d)
                    if 1e-6 < dn < 5:
                        f += self.A_ped * math.exp((0.6 - dn) / self.B_ped) * d / dn
                self.v = self.v + f * h
                vn = np.linalg.norm(self.v)
                if vn > 1.3 * self.speed:
                    self.v *= 1.3 * self.speed / vn
                if self.orca:
                    self.v = self._avoid(self.v, vehicles)
                self.xy = self.xy + self.v * h
                self.mode = "WALK"
            else:
                self.v = np.zeros(2)
                self.mode = "DONE" if tk >= self.start_time else "WAIT"
            self.s = self.path.project(self.xy)[0]
            sp = float(np.linalg.norm(self.v))
            self.dist += sp * h
            if sp > 0.2:
                self.yaw = math.atan2(self.v[1], self.v[0])
            if self.clip is not None:
                self.last_pose = self.clip.pose(self.xy, self.yaw, self.dist, sp > 0.2)
            self.trace.append((tk + h, *self.xy, self.yaw, sp, self.mode))

    def _avoid(self, v_pref, vehicles):
        """Velocity-obstacle avoidance (sampling ORCA-style, as in PADSIM's IDMG): pick the
        candidate velocity closest to the preferred one that has no collision with any vehicle
        (constant-velocity prediction, vehicle as a circle) within the horizon."""
        cands = [v_pref, np.zeros(2)]
        for sp in (0.5, 1.0, 1.4, 1.8):
            for a in np.linspace(-math.pi, math.pi, 16, endpoint=False):
                cands.append(sp * np.array([math.cos(a), math.sin(a)]))
        best, bc = v_pref, float("inf")
        for c in cands:
            t_min = float("inf")
            for veh in vehicles:
                r = 0.35 + 0.5 * math.hypot(veh.length, veh.width)
                p = np.array([veh.x, veh.y]) - self.xy
                vv = veh.speed * np.array([math.cos(veh.yaw), math.sin(veh.yaw)]) - c
                # earliest t >= 0 with |p + vv t| < r
                a_ = vv @ vv
                b_ = 2 * p @ vv
                c_ = p @ p - r * r
                if c_ < 0:
                    t_min = 0.0
                    break
                disc = b_ * b_ - 4 * a_ * c_
                if a_ > 1e-9 and disc >= 0:
                    t = (-b_ - math.sqrt(disc)) / (2 * a_)
                    if t >= 0:
                        t_min = min(t_min, t)
            cost = float(np.linalg.norm(c - v_pref)) + (2.0 / max(t_min, 1e-3) if t_min < self.horizon else 0.0)
            if cost < bc:
                best, bc = c, cost
        return best

    def state(self):
        return dict(id=self.id, x=float(self.xy[0]), y=float(self.xy[1]), yaw=self.yaw, heading=self.yaw,
                    speed=float(np.linalg.norm(self.v)), mode=self.mode, kind=self.kind)

    def pose(self):
        return self.last_pose
