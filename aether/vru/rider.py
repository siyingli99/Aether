"""Rider + two-wheeler assembly: a rigid vehicle and an articulated rider that move as one.

* :class:`BikeRig` -- contact geometry of the two-wheeler in its own frame
  (x forward, y left, z up, origin on the ground under the wheelbase centre):
  wheel radius / axles, saddle, handlebar grips, bottom bracket and crank
  (bicycles) or foot pegs (motorcycles / scooters).  Estimated from the
  asset's points when given, else from its box and class priors.
* :class:`RiderRoot` -- kinematic bicycle model: speed with acceleration,
  braking and jerk limits; pure-pursuit steering with a steering-angle and
  steering-rate limit (curvature bounded by the wheelbase); roll (lean)
  following the coordinated-turn angle atan(v^2 kappa / g); at a stop the
  bike leans toward the rider's planted foot.
* :class:`Drivetrain` -- crank angle tied to wheel speed through a gear
  chosen to keep cadence in a 55-95 rpm band; pedalling while driving,
  coasting / braking with level pedals, the start foot raised to the power
  position before setting off.
* :class:`RiderBody` -- the rider's SMPL pose solved every frame from the
  rig: pelvis on the saddle, two-bone IK of both legs to the pedals (or pegs,
  or one foot on the ground at a stop), torso lean solved so the hands reach
  the grips, two-bone IK of both arms, head kept level and turned toward the
  gaze target.  The whole assembly is then placed by the bike's pose on the
  terrain (both wheels on the ground).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np

from .body import _axis_angle, local_from_global, two_bone_ik, wrap
from .smpl import JOINT, fk, mat_to_quat, quat_to_mat

G_ACC = 9.81


@dataclass
class BikeRig:
    kind: str
    length: float
    width: float
    height: float
    wheel_r: float
    wheelbase: float
    saddle: np.ndarray        # (3,) saddle top centre
    grips: np.ndarray         # (2, 3) left, right grip
    crank: np.ndarray         # (3,) bottom bracket (bicycles); foot pegs centre for motor two-wheelers
    crank_r: float = 0.17
    pedal_y: float = 0.13
    pedals: bool = True

    @classmethod
    def from_box(cls, kind: str, L: float, W: float, H: float) -> "BikeRig":
        kind = kind if kind in ("bicycle", "motorcycle", "scooter") else "bicycle"
        if kind == "bicycle":
            r = float(np.clip(0.34 * H / 1.05, 0.25, 0.37))
            wb = max(L - 2 * r * 0.98, 0.7)
            crank = np.array([-wb / 2 + 0.42 * wb / 1.0, 0.0, 0.28])
            saddle = np.array([crank[0] - 0.14, 0.0, min(H - 0.05, 0.95)])
            gx = saddle[0] + 0.58
            grips = np.array([[gx, 0.22, H - 0.04], [gx, -0.22, H - 0.04]])
            return cls(kind, L, W, H, r, wb, saddle, grips, crank, 0.17, 0.13, True)
        if kind == "motorcycle":
            r = float(np.clip(0.30 * H / 1.1, 0.26, 0.34))
            wb = max(L - 2 * r * 0.95, 1.0)
            pegs = np.array([-0.05 * wb, 0.0, 0.33])
            saddle = np.array([-0.15 * wb, 0.0, min(0.80, H - 0.25)])
            grips = np.array([[0.28 * wb, 0.34, min(H - 0.05, 1.0)], [0.28 * wb, -0.34, min(H - 0.05, 1.0)]])
            return cls(kind, L, W, H, r, wb, saddle, grips, pegs, 0.0, 0.17, False)
        # scooter (motor scooter: seated, flat floorboard)
        r = float(np.clip(0.24 * H / 1.1, 0.18, 0.30))
        wb = max(L - 2 * r * 0.95, 0.9)
        board = np.array([0.05 * wb, 0.0, 0.30])
        saddle = np.array([-0.18 * wb, 0.0, min(0.78, H - 0.30)])
        grips = np.array([[0.33 * wb, 0.33, min(H - 0.05, 1.05)], [0.33 * wb, -0.33, min(H - 0.05, 1.05)]])
        return cls(kind, L, W, H, r, wb, saddle, grips, board, 0.0, 0.16, False)

    @classmethod
    def from_points(cls, kind: str, pts: np.ndarray) -> "BikeRig":
        """Refine the box prior with the asset's points (bike frame, ground at z = 0)."""
        pts = np.asarray(pts, float)
        lo, hi = np.percentile(pts, 1, axis=0), np.percentile(pts, 99, axis=0)
        L, W, H = hi[0] - lo[0], hi[1] - lo[1], hi[2]
        rig = cls.from_box(kind, L, W, H)
        rear = pts[(pts[:, 0] < 0.0) & (pts[:, 0] > lo[0] + 0.25 * L)]
        if len(rear) > 50:
            top = rear[rear[:, 2] > np.percentile(rear[:, 2], 97)]
            rig.saddle = np.array([np.median(top[:, 0]), 0.0, np.percentile(top[:, 2], 80)])
        front = pts[pts[:, 0] > lo[0] + 0.6 * L]
        if len(front) > 50:
            top = front[front[:, 2] > np.percentile(front[:, 2], 95)]
            half = max(0.18, np.percentile(np.abs(top[:, 1]), 90) - 0.04)
            x, z = np.median(top[:, 0]), np.percentile(top[:, 2], 60)
            rig.grips = np.array([[x, half, z], [x, -half, z]])
        return rig

    def pedal(self, side: int, theta: float) -> np.ndarray:
        """Pedal spindle of side 0 (left) / 1 (right); right crank leads the left by pi."""
        if not self.pedals:
            y = self.pedal_y if side == 0 else -self.pedal_y
            return self.crank + np.array([0.0, y, 0.0])
        a = theta + (math.pi if side == 0 else 0.0)
        y = self.pedal_y if side == 0 else -self.pedal_y
        return self.crank + np.array([self.crank_r * math.cos(a), y, -self.crank_r * math.sin(a)])


@dataclass
class RiderRootParams:
    a_max: float = 1.0
    brake: float = 2.5
    hard_brake: float = 4.5
    j_max: float = 4.0
    tau_v: float = 0.5
    max_steer: float = math.radians(35)
    steer_rate: float = math.radians(60)
    lean_tau: float = 0.25
    stop_lean: float = math.radians(12)          # toward the planted (left) foot


@dataclass
class RiderRoot:
    xy: np.ndarray
    heading: float
    wheelbase: float
    p: RiderRootParams = field(default_factory=RiderRootParams)
    speed: float = 0.0
    acc: float = 0.0
    steer: float = 0.0
    lean: float = 0.0
    yaw_rate: float = 0.0

    @property
    def facing(self):
        return self.heading

    @property
    def vel(self):
        return self.speed * np.array([math.cos(self.heading), math.sin(self.heading)])

    def step(self, dt: float, speed_cmd: float, target_xy: np.ndarray | None, pedal: str) -> None:
        p = self.p
        lim_dec = p.hard_brake if pedal == "brake" and speed_cmd < 0.1 else p.brake
        a_cmd = float(np.clip((speed_cmd - self.speed) / p.tau_v, -lim_dec, p.a_max))
        if pedal == "coast":
            a_cmd = min(a_cmd, -0.15)                 # rolling resistance only
        self.acc += float(np.clip(a_cmd - self.acc, -p.j_max * 2 * dt, p.j_max * dt))
        self.speed = max(0.0, self.speed + self.acc * dt)
        if self.speed == 0.0:
            self.acc = 0.0
        # pure pursuit
        if target_xy is not None and self.speed > 0.05:
            d = np.asarray(target_xy) - self.xy
            ld = max(np.hypot(*d), 1e-3)
            alpha = wrap(math.atan2(d[1], d[0]) - self.heading)
            want = math.atan2(2 * self.wheelbase * math.sin(alpha), ld)
            want = float(np.clip(want, -p.max_steer, p.max_steer))
            self.steer += float(np.clip(want - self.steer, -p.steer_rate * dt, p.steer_rate * dt))
        kappa = math.tan(self.steer) / self.wheelbase
        self.yaw_rate = self.speed * kappa
        self.heading += self.yaw_rate * dt
        self.xy = self.xy + self.vel * dt
        lean_t = math.atan(self.speed * self.speed * kappa / G_ACC) if self.speed > 0.3 else p.stop_lean
        self.lean += (lean_t - self.lean) * min(1.0, dt / p.lean_tau)


class Drivetrain:
    """Crank angle (rad, right crank forward-horizontal = 0, rotating forward) tied to speed."""

    GEARS = (2.4, 3.0, 3.7, 4.4, 5.2, 6.0)          # metres travelled per crank revolution

    def __init__(self):
        self.theta = math.pi / 4                      # right pedal at ~1:30, ready to push
        self.gear = 1
        self.cadence = 0.0                            # rpm
        self.state = "stopped"

    def step(self, dt: float, speed: float, pedal: str) -> None:
        self.state = pedal
        if pedal == "pedal" and speed > 0.05:
            rpm = speed / self.GEARS[self.gear] * 60
            if rpm > 95 and self.gear < len(self.GEARS) - 1:
                self.gear += 1
            elif rpm < 55 and self.gear > 0:
                self.gear -= 1
            self.cadence = speed / self.GEARS[self.gear] * 60
            self.theta += 2 * math.pi * self.cadence / 60 * dt
        else:
            self.cadence = 0.0
            if pedal in ("coast", "brake"):
                # bring the pedals level (0 or pi) and hold
                tgt = round(self.theta / math.pi) * math.pi
                self.theta += float(np.clip(tgt - self.theta, -2.0 * dt, 2.0 * dt))
            elif pedal == "stopped":
                tgt = math.floor(self.theta / (2 * math.pi)) * 2 * math.pi + math.pi / 4
                self.theta += float(np.clip(tgt - self.theta, -2.0 * dt, 2.0 * dt))


# SMPL rest is y-up / z-forward / x-left; the bike frame is x-forward / y-left / z-up
C_SMPL = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


def _rot_x_smpl(deg):
    """Rotation about the SMPL x (left) axis: positive pitches forward (flexion)."""
    return _axis_angle([1.0, 0.0, 0.0], math.radians(deg))


class RiderBody:
    def __init__(self, rest: np.ndarray, rig: BikeRig, foot_down_side: int = 0):
        self.rest = np.asarray(rest, float)
        self.rig = rig
        self.side = foot_down_side
        self.pelvis_off = np.array([-0.05, 0.0, 0.11])     # pelvis joint above the saddle top
        self.arm = np.linalg.norm(self.rest[16] - self.rest[18]) + np.linalg.norm(self.rest[18] - self.rest[20])
        self.leg = np.linalg.norm(self.rest[1] - self.rest[4]) + np.linalg.norm(self.rest[4] - self.rest[7])
        self.lean_cache = None
        self.gaze_a = 0.0

    def _template(self, torso_deg: float) -> np.ndarray:
        """Local rotations (24,3,3) of a seated rider leaning ``torso_deg`` forward."""
        L = np.tile(np.eye(3), (24, 1, 1))
        pel = 0.45 * torso_deg
        L[0] = C_SMPL @ _rot_x_smpl(pel)
        for j in (3, 6, 9):
            L[j] = _rot_x_smpl((torso_deg - pel) / 3)
        L[1] = _rot_x_smpl(-80 - pel)                      # thighs stay ~80 deg forward in the world
        L[2] = _rot_x_smpl(-80 - pel)
        L[4] = L[5] = _rot_x_smpl(85)
        L[12] = _rot_x_smpl(-0.5 * torso_deg)             # neck/head keep the eyes level
        L[15] = _rot_x_smpl(-0.4 * torso_deg)
        # arms forward / down
        L[16] = _axis_angle([0, 0, 1.0], math.radians(-60)) @ _rot_x_smpl(-50)
        L[17] = _axis_angle([0, 0, 1.0], math.radians(60)) @ _rot_x_smpl(-50)
        L[18] = _axis_angle([0, 1.0, 0], math.radians(-20))
        L[19] = _axis_angle([0, 1.0, 0], math.radians(20))
        return L

    def _global(self, Lloc, pelvis):
        q = mat_to_quat(Lloc)
        return fk(self.rest, q[0], q[1:], pelvis)

    def pose(self, theta: float, pedal_state: str, speed: float, gaze_bike=None, foot_down: bool = False,
             ground_z_bike: float = 0.0, lean: float = 0.0):
        """Rider pose in the bike frame: (root_q, body_q (23,4), pelvis (3,), joints (24,3), G, info)."""
        rig = self.rig
        pelvis = rig.saddle + self.pelvis_off
        if foot_down:
            # off the saddle, standing over the top tube, weight on the planted foot
            pelvis = pelvis + np.array([0.16, 0.06 if self.side == 0 else -0.06, -0.14])
        # torso lean so that the shoulders sit at ~0.9 arm length from the grips (cached per seat position)
        key = bool(foot_down)
        if self.lean_cache is None:
            self.lean_cache = {}
        best = self.lean_cache.get(key)
        for deg in ([] if best is not None else range(0, 86, 3)):
            P, G = self._global(self._template(deg), pelvis)
            d = 0.5 * (np.linalg.norm(P[16] - rig.grips[0]) + np.linalg.norm(P[17] - rig.grips[1]))
            c = abs(d - 0.9 * self.arm)
            if best is None or c < best[0]:
                best = (c, deg)
        self.lean_cache[key] = best
        deg = best[1]
        Lloc = self._template(deg)
        P, G = self._global(Lloc, pelvis)
        # legs
        targets = []
        for s, (h, k, a) in enumerate(((1, 4, 7), (2, 5, 8))):
            if foot_down and s == self.side:
                # on the ground beside the bike; in the (leaning) bike frame the ground point under
                # lateral offset y sits at z = -y*tan(lean) relative to the contact line
                y = 0.30 if s == 0 else -0.30
                tgt = np.array([rig.crank[0] + 0.10, y, (ground_z_bike + 0.075 + y * math.sin(lean)) / math.cos(lean)])
            else:
                ped = rig.pedal(s, theta)
                tgt = ped + np.array([-0.04, 0.0, 0.085])
            targets.append(tgt)
            # knees forward and slightly out
            Ga, Gb = two_bone_ik(P[h], P[k], P[a], tgt, G[h], G[k])
            Gank = G[a].copy()
            G[h], G[k] = Ga, Gb
            G[a] = Gank
        Lloc = local_from_global(G)
        q = mat_to_quat(Lloc)
        P, G = fk(self.rest, q[0], q[1:], pelvis)
        # arms
        for s, (sh, el, wr) in enumerate(((16, 18, 20), (17, 19, 21))):
            Ga, Gb = two_bone_ik(P[sh], P[el], P[wr], rig.grips[s], G[sh], G[el])
            Gw = G[wr].copy()
            G[sh], G[el] = Ga, Gb
            G[wr] = Gw
        Lloc = local_from_global(G)
        # head toward gaze (yaw about the neck's up)
        want = 0.0
        if gaze_bike is not None:
            d = np.asarray(gaze_bike, float)[:2] - P[15, :2]
            want = float(np.clip(math.atan2(d[1], d[0]), -math.radians(80), math.radians(80)))
        self.gaze_a += 0.25 * (want - self.gaze_a)
        Lloc[15] = _axis_angle([0, 1.0, 0], self.gaze_a * 0.6) @ Lloc[15]
        Lloc[12] = _axis_angle([0, 1.0, 0], self.gaze_a * 0.4) @ Lloc[12]
        q = mat_to_quat(Lloc)
        P, G = fk(self.rest, q[0], q[1:], pelvis)
        info = dict(torso_deg=deg, targets=np.array(targets),
                    hand_err=float(np.mean([np.linalg.norm(P[20 + s] - rig.grips[s]) for s in (0, 1)])),
                    foot_err=float(np.mean([np.linalg.norm(P[7 + s] - targets[s]) for s in (0, 1)])),
                    seat_err=float(np.linalg.norm(P[0] - pelvis)))
        return q[0], q[1:], pelvis, P, G, info


def bike_pose(xy, heading, lean, terrain, rig: BikeRig):
    """4x4 bike-frame -> road-frame transform with both wheels on the terrain."""
    c, s = math.cos(heading), math.sin(heading)
    f = np.array([c, s])
    rear = np.asarray(xy) - 0.5 * rig.wheelbase * f
    front = np.asarray(xy) + 0.5 * rig.wheelbase * f
    zr = float(terrain(np.array([rear[0]]), np.array([rear[1]]))[0])
    zf = float(terrain(np.array([front[0]]), np.array([front[1]]))[0])
    pitch = math.atan2(zf - zr, rig.wheelbase)
    R = _axis_angle([0, 0, 1.0], heading) @ _axis_angle([0, 1.0, 0], -pitch) @ _axis_angle([1.0, 0, 0], -lean)  # lean > 0: toward +y (left)
    T = np.eye(4)
    T[:3, :3] = R
    # the contact points are below the wheel centres; leaning lowers the frame by r(1-cos)
    T[:3, 3] = [xy[0], xy[1], 0.5 * (zr + zf)]
    return T, pitch


class RiderAgent:
    """Behaviour + bicycle kinematics + drivetrain + rider IK, as one agent."""
    kind = "cyclist"

    def __init__(self, id, path, s_enter=None, s_exit=None, rig: BikeRig | None = None, rest=None, terrain=None,
                 behavior=None, root=None, seed: int = 0, start_s: float = 0.0, active_from: float = 0.0,
                 start_moving: bool = True):
        from .behavior import Path, RiderBehavior
        self.id = id
        self.path = path if isinstance(path, Path) else Path(path)
        self.beh = RiderBehavior(self.path, s_enter, s_exit, behavior, seed=seed)
        self.rig = rig or BikeRig.from_box("bicycle", 1.75, 0.6, 1.05)
        self.kind = "cyclist" if self.rig.kind == "bicycle" else "motorcyclist"
        p0 = self.path.point(start_s)
        self.root = RiderRoot(p0.copy(), self.path.heading(start_s), self.rig.wheelbase, root or RiderRootParams())
        if start_moving:
            self.root.speed = self.beh.p.speed
        self.drive = Drivetrain()
        self.terrain = terrain if terrain is not None else (lambda x, y: np.zeros_like(np.asarray(x, float)))
        self.body = RiderBody(rest, self.rig) if rest is not None else None
        self.s = start_s
        self.active_from = active_from
        self.cmd = None
        self.last = None
        self.trace = []

    def step(self, t, dt, vehicles):
        from .behavior import Command
        n = max(1, int(round(dt / (1 / 30))))
        h = dt / n
        for k in range(n):
            tk = t + k * h
            if tk < self.active_from:
                cmd = Command(self.root.speed, None, None, None, "IDLE", pedal="pedal" if self.root.speed > 0 else "stopped")
            else:
                cmd = self.beh.step(tk, h, self.s, self.root.speed, self.root.xy, vehicles)
            self.cmd = cmd
            la = self.path.point(min(self.s + max(2.0, 0.9 * self.root.speed), self.path.length))
            self.root.step(h, cmd.speed, la, cmd.pedal)
            pedal = cmd.pedal
            if pedal == "pedal" and self.root.acc < -0.3:
                pedal = "coast"
            self.drive.step(h, self.root.speed, pedal)
            s_new, _ = self.path.project(self.root.xy)
            self.s = max(s_new, self.s)
            if self.body is not None:
                T, pitch = bike_pose(self.root.xy, self.root.heading, self.root.lean, self.terrain, self.rig)
                foot_down = self.root.speed < 0.4 and pedal in ("stopped", "brake") and cmd.mode in ("STOPPED", "START", "YIELD")
                gz = None
                if cmd.gaze is not None:
                    g = np.r_[cmd.gaze, T[2, 3]] - T[:3, 3]
                    gz = T[:3, :3].T @ g
                # ground height in the bike frame below the planted foot
                rq, bq, pel, P, G, info = self.body.pose(self.drive.theta, pedal, self.root.speed, gz, foot_down,
                                                         ground_z_bike=0.0, lean=self.root.lean)
                R = T[:3, :3]
                Pw = P @ R.T + T[:3, 3]
                Gw = np.einsum("ab,jbc->jac", R, G)
                self.last = dict(bike_T=T, root_q=mat_to_quat(R @ quat_to_mat(rq)), body=bq, pelvis=Pw[0],
                                 joints=Pw, G=Gw, info=info, theta=self.drive.theta, cadence=self.drive.cadence,
                                 pedal=pedal, foot_down=foot_down, lean=self.root.lean, pitch=pitch)
            self.trace.append((tk + h, *self.root.xy, self.root.heading, self.root.speed, cmd.mode))

    def state(self):
        return dict(id=self.id, x=float(self.root.xy[0]), y=float(self.root.xy[1]), yaw=float(self.root.heading),
                    heading=float(self.root.heading), speed=float(self.root.speed), mode=self.beh.mode, kind=self.kind)

    def pose(self):
        return self.last
