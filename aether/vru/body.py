"""Root dynamics, body orientation and contact-consistent posing of a walking pedestrian.

Three couplings, from the behaviour command down to the feet:

1. **Root** (:class:`PedRoot`): the behaviour layer sets a desired velocity
   (direction and speed) and, when standing, a desired facing.  Velocity
   follows it through an acceleration- and jerk-limited first-order response
   (start-up / stopping time constants calibrated on nuScenes tracks).  The
   *body facing* is its own state: it turns toward the intended direction
   (the command, not the current velocity) with a rate-limited critically
   damped response, so the torso turns before the path bends and a waiting
   pedestrian can face the road before moving.  The facing–path lead is a
   parameter fitted to data, not a fixed "turn then go" script.
2. **Pose** (:class:`aether.vru.gait.MotionMatcher`): the root's 1-s
   self-prediction (no world information) is matched against the AMASS
   locomotion database; stride, gait phase, starts, stops and turns follow
   the simulated root, never a clip indexed by distance.
3. **Contact** (:class:`PedBody`): planted feet are locked in the world,
   lifted onto the local terrain height, and the legs are solved with
   two-bone IK; the pelvis drops only as much as the legs need.  No
   whole-body lowest-vertex lift.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np

from .gait import FEET, FUT, HZ, GaitDB, MotionMatcher, rotz
from .smpl import JOINT, PARENTS, fk, mat_to_quat, quat_to_mat


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


@dataclass
class RootParams:
    tau_v: float = 1.3           # s, speed response time constant (fitted on nuScenes train start-ups)
    a_max: float = 1.0           # m/s^2 acceleration limit (fitted)
    tau_dec: float = 0.4         # s, slowing-down time constant (stopping at a kerb is deliberate)
    d_max: float = 2.5           # m/s^2 deceleration limit
    j_max: float = 6.0           # m/s^3 jerk limit
    w_path: float = 5.4          # rad/s, natural frequency of the walking-direction response
    w_face: float = 8.0          # rad/s, natural frequency of the body-facing response
    face_rate: float = math.radians(220)   # rad/s, max facing rate while walking
    start_face_rate: float = math.radians(45)  # rad/s, body turning during gait initiation (fitted, nuScenes)


@dataclass
class PedRoot:
    """Speed, walking direction and body facing as three coupled states.

    ``step(dt, speed_cmd, dir_cmd, face_cmd)``: the walking direction follows
    ``dir_cmd`` (critically damped, ``w_path``); the body facing follows the
    *commanded* direction (``w_face`` > ``w_path``), so the torso leads the path
    on turns by 2/w_path - 2/w_face (~0.12 s with the fitted values, matching
    the lead measured on nuScenes box yaw); when standing it follows
    ``face_cmd``.  A start from rest leaves along the commanded direction at
    once while the body is still turning (rate-limited), as 93 % of the
    misaligned starts in nuScenes do.
    """
    xy: np.ndarray
    facing: float
    p: RootParams = field(default_factory=RootParams)
    speed: float = 0.0
    heading: float | None = None
    acc: float = 0.0
    omega: float = 0.0
    omega_h: float = 0.0

    def __post_init__(self):
        if self.heading is None:
            self.heading = self.facing

    @property
    def vel(self) -> np.ndarray:
        return self.speed * np.array([math.cos(self.heading), math.sin(self.heading)])

    def copy(self) -> "PedRoot":
        return PedRoot(self.xy.copy(), self.facing, self.p, self.speed, self.heading, self.acc, self.omega,
                       self.omega_h)

    def step(self, dt: float, speed_cmd: float, dir_cmd: float | None = None, face_cmd: float | None = None) -> None:
        p = self.p
        a_cmd = (speed_cmd - self.speed) / (p.tau_v if speed_cmd >= self.speed else p.tau_dec)
        a_cmd = float(np.clip(a_cmd, -p.d_max, p.a_max))
        self.acc += float(np.clip(a_cmd - self.acc, -p.j_max * dt, p.j_max * dt))
        self.speed = max(0.0, self.speed + self.acc * dt)
        if self.speed == 0.0 and speed_cmd <= 0.0:
            self.acc = min(self.acc, 0.0) * 0.0
        # walking direction
        if dir_cmd is not None:
            if self.speed < 0.2:
                # leaving from rest: the first step goes where the person intends to go
                self.heading = self.heading + wrap(dir_cmd - self.heading)
                self.omega_h = 0.0
            else:
                w = p.w_path
                err = wrap(dir_cmd - self.heading)
                self.omega_h += (w * w * err - 2 * w * self.omega_h) * dt
                self.heading += self.omega_h * dt
        self.xy = self.xy + self.vel * dt
        # body facing
        if dir_cmd is not None and (speed_cmd > 0.05 or self.speed > 0.2):
            target = dir_cmd
        elif face_cmd is not None:
            target = face_cmd
        else:
            target = self.facing
        w = p.w_face
        err = wrap(target - self.facing)
        rate = p.face_rate if self.speed > 0.6 else p.start_face_rate
        self.omega = float(np.clip(self.omega + (w * w * err - 2 * w * self.omega) * dt, -rate, rate))
        self.facing = self.facing + self.omega * dt

    def predict(self, speed_cmd, dir_cmd=None, face_cmd=None, horizon=1.0, dt=1 / HZ):
        """Self-prediction of the root (no world information): positions/facings at FUT frames."""
        r = self.copy()
        out_xy, out_f = [], []
        want = set(FUT)
        for k in range(1, int(round(horizon * HZ)) + 1):
            r.step(dt, speed_cmd, dir_cmd, face_cmd)
            if k in want:
                out_xy.append(r.xy.copy())
                out_f.append(r.facing)
        return np.array(out_xy), np.array(out_f)


# --------------------------------------------------------------------------- #
# IK
# --------------------------------------------------------------------------- #
def _rot_between(a, b):
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    if c < -0.999999:
        axis = np.cross(a, [1.0, 0, 0])
        if np.linalg.norm(axis) < 1e-6:
            axis = np.cross(a, [0, 1.0, 0])
        axis /= np.linalg.norm(axis)
        return _axis_angle(axis, math.pi)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx / (1 + c)


def _axis_angle(axis, ang):
    axis = np.asarray(axis, float)
    n = np.linalg.norm(axis)
    if n < 1e-12:
        return np.eye(3)
    axis = axis / n
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


def two_bone_ik(a, b, c, t, Ga, Gb, eps=1e-4, soft=0.985):
    """Analytic two-bone IK (Holden).  Joint positions a (root), b (mid), c (end), target t;
    global rotations Ga, Gb.  Returns new global rotations (Ga', Gb') keeping the bend plane."""
    lab, lcb = np.linalg.norm(b - a), np.linalg.norm(b - c)
    L = lab + lcb
    lat = float(np.linalg.norm(t - a))
    # soft IK: approach full extension asymptotically (no knee/elbow pops near straight)
    da = soft * L
    if lat > da:
        lat = da + (L - da) * (1 - math.exp(-(lat - da) / max(L - da, 1e-6)))
    lat = float(np.clip(lat, eps, L - eps))
    ac = c - a
    ab = b - a
    cb = c - b
    ac_n = ac / max(np.linalg.norm(ac), eps)
    ac_ab0 = math.acos(np.clip(np.dot(ac_n, ab / lab), -1, 1))
    ba_bc0 = math.acos(np.clip(np.dot(-ab / lab, cb / lcb), -1, 1))
    ac_ab1 = math.acos(np.clip((lcb * lcb - lab * lab - lat * lat) / (-2 * lab * lat), -1, 1))
    ba_bc1 = math.acos(np.clip((lat * lat - lab * lab - lcb * lcb) / (-2 * lab * lcb), -1, 1))
    axis0 = np.cross(ac, ab)
    if np.linalg.norm(axis0) < 1e-8:
        axis0 = np.cross(ac, [0.0, 0.0, 1.0])
    axis0 /= np.linalg.norm(axis0)
    r0 = _axis_angle(axis0, ac_ab1 - ac_ab0)
    r1 = _axis_angle(axis0, ba_bc1 - ba_bc0)
    at = t - a
    # rotate whole chain so that a->c points to the target
    c_new = a + r0 @ (b - a) + (r0 @ r1) @ (c - b)       # approx; recompute direction after bend
    r2 = _rot_between(c_new - a, at)
    Ga2 = r2 @ r0 @ Ga
    Gb2 = r2 @ r0 @ r1 @ Gb
    return Ga2, Gb2


def local_from_global(G: np.ndarray) -> np.ndarray:
    """(24,3,3) global -> (24,3,3) local."""
    L = np.empty_like(G)
    L[0] = G[0]
    for j in range(1, 24):
        L[j] = G[PARENTS[j]].T @ G[j]
    return L


# --------------------------------------------------------------------------- #
# body
# --------------------------------------------------------------------------- #
@dataclass
class BodyParams:
    lock: bool = True
    ik: bool = True
    terrain: bool = True
    sole: bool = True            # put planted soles on the terrain (else the clip's ankle height)
    relock_dist: float = 0.10    # m, a planted foot further than this from its animation slips
    release_s: float = 0.25
    pelvis_halflife: float = 0.15
    char_root: bool = True       # character root driven by the clip's root motion (spring to the sim root)
    char_halflife: float = 0.3
    char_max: float = 0.25


class PedBody:
    """Animate one pedestrian from its root state.  ``terrain(x, y) -> z`` (vectorised)."""

    def __init__(self, db: GaitDB, rest: np.ndarray, terrain, params: BodyParams | None = None,
                 matcher: MotionMatcher | None = None, seed: int = 0, mesh=None):
        self.db = db
        self.rest = np.asarray(rest, float)
        self.terrain = terrain
        self.p = params or BodyParams()
        self.mm = matcher or MotionMatcher(db, seed=seed)
        # scale between the database skeleton and this body (leg length)
        leg = lambda J: np.linalg.norm(J[1] - J[4]) + np.linalg.norm(J[4] - J[7])
        self.scale = leg(self.rest) / leg(db.rest)
        # sole points of each foot, as offsets from the ankle / toe joint in the rest pose
        self.sole = []
        if mesh is not None:
            for side, (a_, t_) in enumerate(((7, 10), (8, 11))):
                idx = mesh.sole[mesh.sole_side == side]
                on_toe = mesh.W[idx, t_] > mesh.W[idx, a_]
                off_a = (mesh.v[idx[~on_toe]] - mesh.J[a_]) * self.scale
                off_t = (mesh.v[idx[on_toe]] - mesh.J[t_]) * self.scale
                self.sole.append((off_a, off_t))
        self.lock_off = [np.zeros(2), np.zeros(2)]
        self.prev_pivot = [None, None]
        self.release = [0.0, 0.0]
        self.prev_contact = np.zeros(2, bool)
        self.pelvis_drop = 0.0
        self.gaze_a, self.gaze_w = 0.0, 0.0
        self.char_xy = None
        self.last = None
        self.slips = 0

    def _query(self, root: PedRoot, fut_xy, fut_f):
        R = rotz(-root.facing)[:2, :2]
        traj = [(R @ (p - root.xy)) / self.scale for p in fut_xy]
        dirs = [[math.cos(f - root.facing), math.sin(f - root.facing)] for f in fut_f]
        vel = R @ root.vel / self.scale
        if self.last is not None:
            fp = self.last["db_joints"][list(FEET)]
            fv = self.last.get("db_feet_vel", np.zeros((2, 3)))
        else:
            fp = self.db.joints[self.mm.idx][list(FEET)]
            fv = np.zeros((2, 3))
        return self.mm.query(np.array(traj), np.array(dirs), vel, fp, fv)

    def _apply_gaze(self, dt, body_q, R_root, gaze, pelvis_xy):
        """Turn neck (40 %) and head (60 %) toward ``gaze`` (world xy), limited to +-80 deg
        relative to the torso, critically damped (the head leads, the body follows)."""
        want = 0.0
        if gaze is not None:
            d = np.asarray(gaze, float) - pelvis_xy
            fwd = R_root[:, 2]                                   # SMPL forward axis in world
            want = wrap(math.atan2(d[1], d[0]) - math.atan2(fwd[1], fwd[0]))
            want = float(np.clip(want, -math.radians(80), math.radians(80)))
        w = 9.0
        self.gaze_w += (w * w * (want - self.gaze_a) - 2 * w * self.gaze_w) * dt
        self.gaze_a += self.gaze_w * dt
        if abs(self.gaze_a) < 1e-4:
            return body_q
        out = body_q.copy()
        from .gait import _quat_mul
        for j, frac in ((12, 0.4), (15, 0.6)):
            h = 0.5 * self.gaze_a * frac
            qy = np.array([math.cos(h), 0.0, math.sin(h), 0.0])     # about the body's up (SMPL +y)
            out[j - 1] = _quat_mul(qy, out[j - 1])
        return out

    def step(self, dt: float, root: PedRoot, fut_xy, fut_f, gaze=None):
        q = self._query(root, fut_xy, fut_f)
        speed = float(np.linalg.norm(root.vel)) / self.scale
        m = self.mm.step(dt, q, speed)
        Rf = rotz(root.facing)
        R_root = Rf @ quat_to_mat(m["rel_root"])
        body_q = self._apply_gaze(dt, np.asarray(m["body"], float), R_root, gaze, root.xy)
        # character root: advanced by the clip's own root velocity (keeps the within-stride speed
        # and sway of the pelvis that the planted foot relies on) and pulled toward the simulated
        # root with a short spring; the simulated root stays authoritative for interaction.
        if self.char_xy is None or not self.p.char_root:
            self.char_xy = root.xy.copy()
        else:
            v_anim = Rf[:2, :2] @ (self.db.vel[m["frame"]].astype(float) * getattr(self.mm, "last_rate", 1.0)) * self.scale
            self.char_xy = self.char_xy + v_anim * dt
            k = 1.0 - 0.5 ** (dt / self.p.char_halflife)
            self.char_xy = self.char_xy + k * (root.xy - self.char_xy)
            off = self.char_xy - root.xy
            n = float(np.linalg.norm(off))
            if n > self.p.char_max:
                self.char_xy = root.xy + off * (self.p.char_max / n)
        cxy = self.char_xy
        g0 = float(self.terrain(np.array([cxy[0]]), np.array([cxy[1]]))[0]) if self.p.terrain else 0.0
        pel_off = Rf @ (m["joints"][0] * np.array([1, 1, 0])) * self.scale
        pelvis = np.r_[cxy, g0] + pel_off + np.array([0, 0, m["pelvis_h"] * self.scale])
        from .smpl import mat_to_quat as m2q
        P, G = fk(self.rest, m2q(R_root), body_q, pelvis)
        anim_P = P.copy()
        db_feet = m["joints"][list(FEET)]                      # facing frame, DB scale
        targets = []
        contact = m["contact"]
        dbj = m["joints"]
        for s_, (j, t) in enumerate(zip(FEET, (10, 11))):
            anim = P[j].copy()
            z_rel = dbj[j, 2] * self.scale                     # ankle height above floor in the clip
            g_here = float(self.terrain(np.array([anim[0]]), np.array([anim[1]]))[0]) if self.p.terrain else 0.0
            anim[2] = g_here + z_rel
            # contact pivot: the lower of heel (ankle) and toe in the clip
            heel_h = dbj[j, 2] - 0.074
            toe_h = dbj[t, 2] - 0.018
            piv = P[t, :2] if toe_h < heel_h else P[j, :2]
            tgt = anim.copy()
            if self.p.lock:
                if contact[s_]:
                    if not self.prev_contact[s_] or self.prev_pivot[s_] is None:
                        self.lock_off[s_] = self.lock_off[s_] * (self.release[s_] / self.p.release_s if self.release[s_] > 0 else 0.0)
                    else:
                        # keep the pivot still: undo the clip's motion of the pivot point
                        prev = self.prev_pivot[s_][1] if self.prev_pivot[s_][0] == (toe_h < heel_h) else None
                        if prev is not None:
                            self.lock_off[s_] = self.lock_off[s_] - (piv - prev)
                    if np.linalg.norm(self.lock_off[s_]) > self.p.relock_dist:
                        self.lock_off[s_] *= self.p.relock_dist / np.linalg.norm(self.lock_off[s_])
                        self.slips += 1
                    self.release[s_] = 0.0
                    if root.speed < 0.05:
                        # standing: re-centre the feet under the body (a small shuffle, ~0.4 s)
                        self.lock_off[s_] = self.lock_off[s_] * 0.5 ** (dt / 0.4)
                else:
                    if self.prev_contact[s_]:
                        self.release[s_] = self.p.release_s
                    if self.release[s_] > 0:
                        self.release[s_] = max(0.0, self.release[s_] - dt)
                        self.lock_off[s_] = self.lock_off[s_] * (self.release[s_] / max(self.release[s_] + dt, 1e-9))
                    else:
                        self.lock_off[s_] = np.zeros(2)
                tgt[:2] = anim[:2] + self.lock_off[s_]
                if self.p.terrain:
                    tgt[2] = float(self.terrain(tgt[:1], tgt[1:2])[0]) + z_rel
                self.prev_pivot[s_] = (toe_h < heel_h, piv.copy())
            if self.sole and self.p.sole and (self.p.lock or self.p.terrain):
                # sole on the terrain: planted feet touch it, no foot goes below it
                off_a, off_t = self.sole[s_]
                v = np.concatenate([P[j] + off_a @ G[j].T, P[t] + off_t @ G[t].T]) - P[j]
                gz = self.terrain(tgt[0] + v[:, 0], tgt[1] + v[:, 1]) if self.p.terrain else np.zeros(len(v))
                z_touch = float(np.max(gz - v[:, 2]))
                # keep the clip's own sole clearance (a planted foot may carry little weight / have the
                # heel up); only remove the floor-estimate offset and never go below the terrain
                lift = float(np.clip(self.db.foot_h[m["frame"]][s_], 0.0, 0.05)) * self.scale
                tgt[2] = z_touch + lift if (contact[s_] and self.p.lock) else max(tgt[2], z_touch)
            targets.append(tgt)
        self.prev_contact = contact.copy()
        # pelvis drop so both legs can reach their targets (never lifts the body)
        need = 0.0
        for s_, (h, k, a_) in enumerate(((1, 4, 7), (2, 5, 8))):
            L = (np.linalg.norm(self.rest[h] - self.rest[k]) + np.linalg.norm(self.rest[k] - self.rest[a_])) * 0.995
            d = targets[s_] - P[h]
            horiz = float(np.linalg.norm(d[:2]))
            if horiz < L:
                max_dz = math.sqrt(L * L - horiz * horiz)
                # 2-cm dead band: a foot may stay up to 2 cm short of the terrain rather than
                # crouching the whole body for it
                if -d[2] > max_dz + 0.0:
                    need = min(need, max_dz + d[2] + 0.0)
        decay = 0.5 ** (dt / self.p.pelvis_halflife)
        self.pelvis_drop = decay * self.pelvis_drop + (1 - decay) * need if self.p.ik else 0.0
        if self.p.ik:
            pelvis = pelvis + np.array([0, 0, self.pelvis_drop])
            P, G = fk(self.rest, m2q(R_root), body_q, pelvis)
            for s, (h, k, a) in enumerate(((1, 4, 7), (2, 5, 8))):
                Ga, Gb = two_bone_ik(P[h], P[k], P[a], targets[s], G[h], G[k])
                G_ankle = G[a].copy()                   # keep the foot's world orientation
                G[h], G[k] = Ga, Gb
                G[a] = G_ankle
                # downstream foot joint keeps its local rotation relative to ankle
            L = local_from_global(G)
            body_q = mat_to_quat(L[1:])
            P, G = fk(self.rest, m2q(R_root), body_q, pelvis)
        db_feet_world = P[list(FEET)]
        prev = self.last
        out = dict(root_q=m2q(R_root), body=body_q, pelvis=pelvis, joints=P, G=G, contact=contact,
                   targets=np.array(targets), anim_joints=anim_P, frame=m["frame"], switched=m["switched"],
                   db_joints=m["joints"], facing=root.facing)
        if prev is not None:
            out["db_feet_vel"] = (m["joints"][list(FEET)] - prev["db_joints"][list(FEET)]) / max(dt, 1e-6)
        self.last = out
        return out
