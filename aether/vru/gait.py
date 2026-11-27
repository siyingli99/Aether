"""Locomotion database and motion matching for simulated pedestrians.

The database is built from AMASS (SMPL+H, z-up) locomotion: walking at any
speed, standing, starting, stopping, turning on the spot and while walking,
side- and back-steps.  Every frame is expressed in its *facing frame* (pelvis
forward direction projected on the ground; x forward, y left, z up) and keeps

* the pose (pelvis orientation relative to the facing frame, 23 local joint
  rotations, pelvis height above the floor),
* the skeleton in the facing frame (24 joints, from neutral-SMPL forward
  kinematics),
* foot-contact labels (toe/ankle near the floor and nearly still),
* matching features: the root trajectory 1/3, 2/3 and 1 s ahead (position
  and facing direction), the current root velocity and both feet's positions
  and velocities.

At run time :class:`MotionMatcher` receives, every update, the root state the
behaviour/root layers decided (velocity, angular velocity and the 1-s
self-prediction of the root path) and returns a pose whose gait phase,
stride and turning match that root motion.  Playback is time-warped to the
simulated speed, and switches are inertialised so the output never jumps.
Feet contact flags come with the pose; :mod:`aether.vru.contact` enforces them.

    python -m aether.vru.gait build data/amass/CMU --out data/vru/gaitdb.npz
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np

from .smpl import JOINT, fk, load_smpl, mat_to_quat, quat_to_mat

HZ = 30.0
FUT = (10, 20, 30)                     # frames ahead (1/3, 2/3, 1 s)
FEET = (JOINT["l_ankle"], JOINT["r_ankle"])
TOES = (JOINT["l_foot"], JOINT["r_foot"])
# SMPL body (x left, y up, z forward) -> facing frame (x forward, y left, z up)
C_SMPL = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


def rotz(a):
    c, s = np.cos(a), np.sin(a)
    out = np.zeros(np.shape(a) + (3, 3))
    out[..., 0, 0], out[..., 0, 1], out[..., 1, 0], out[..., 1, 1], out[..., 2, 2] = c, -s, s, c, 1.0
    return out


def _rotvec_to_mat(rv):
    from scipy.spatial.transform import Rotation
    return Rotation.from_rotvec(rv.reshape(-1, 3)).as_matrix().reshape(*rv.shape[:-1], 3, 3)


def facing_of(R_root: np.ndarray) -> np.ndarray:
    """Heading (rad) of the pelvis forward axis (SMPL +z) projected on the ground."""
    f = R_root[..., :, 2]
    return np.arctan2(f[..., 1], f[..., 0])


# --------------------------------------------------------------------------- #
# database
# --------------------------------------------------------------------------- #
@dataclass
class GaitDB:
    rel_root: np.ndarray      # (N, 4) pelvis orientation in the facing frame (wxyz)
    body: np.ndarray          # (N, 23, 4) local joint rotations
    pelvis_h: np.ndarray      # (N,) pelvis height above floor
    joints: np.ndarray        # (N, 24, 3) skeleton in the facing frame, root (ground point under pelvis) at origin
    contact: np.ndarray       # (N, 2) bool, left/right foot planted
    foot_h: np.ndarray        # (N, 2) lowest sole vertex height above the floor
    vel: np.ndarray           # (N, 2) root velocity in the facing frame (m/s)
    omega: np.ndarray         # (N,) facing angular velocity (rad/s)
    feat: np.ndarray          # (N, F) raw matching features
    seq: np.ndarray           # (N,) sequence id
    nxt: np.ndarray           # (N,) index of the next frame in the same sequence (-1 at the end)
    rest: np.ndarray          # (24, 3) rest joints used to build it
    source: np.ndarray        # (S,) sequence names

    def save(self, path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **{k: getattr(self, k) for k in self.__dataclass_fields__})

    @classmethod
    def load(cls, path) -> "GaitDB":
        d = np.load(path, allow_pickle=False)
        return cls(**{k: d[k] for k in cls.__dataclass_fields__})


def features(root_xy, facing, joints_w, k: int, dt: float):
    """Matching features of frame ``k`` (all arrays per sequence; world z-up)."""
    n = len(root_xy)
    R = rotz(-facing[k])[:2, :2]
    f = []
    for d in FUT:
        j = min(k + d, n - 1)
        f.extend(R @ (root_xy[j] - root_xy[k]))
    for d in FUT:
        j = min(k + d, n - 1)
        a = facing[j] - facing[k]
        f.extend([math.cos(a), math.sin(a)])
    a, b = max(k - 1, 0), min(k + 1, n - 1)
    v = R @ (root_xy[b] - root_xy[a]) / max((b - a) * dt, 1e-6)
    f.extend(v)
    for j in FEET:
        p = joints_w[k, j].copy()
        p[:2] = R @ (p[:2] - root_xy[k])
        f.extend(p)
    for j in FEET:
        dv = (joints_w[b, j] - joints_w[a, j]) / max((b - a) * dt, 1e-6)
        dv[:2] = R @ dv[:2]
        f.extend(dv)
    return f


FEAT_GROUPS = [("traj_pos", slice(0, 6), 1.0), ("traj_dir", slice(6, 12), 1.0), ("vel", slice(12, 14), 1.2),
               ("foot_pos", slice(14, 20), 0.75), ("foot_vel", slice(20, 26), 0.5)]


def process_sequence(poses: np.ndarray, trans: np.ndarray, fps: float, rest: np.ndarray, hz: float = HZ,
                     max_speed: float = 2.6, mesh=None):
    """One AMASS sequence -> per-frame arrays (or None).  Frames that are not upright
    locomotion (lying, jumping, crawling, running fast) are cut out; the remaining
    stretches of >= 2 s are kept as separate sub-sequences."""
    step = fps / hz
    idx = np.arange(0, len(poses) - 1, step)
    i0 = np.floor(idx).astype(int)
    if len(i0) < hz * 2:
        return []
    from scipy.spatial.transform import Rotation, Slerp
    rv = poses[:, :66].reshape(len(poses), 22, 3)
    t_src = np.arange(len(poses))
    rots = []
    for j in range(22):
        s = Slerp(t_src, Rotation.from_rotvec(rv[:, j]))
        rots.append(s(idx).as_matrix())
    rots = np.stack(rots, 1)                                   # (T, 22, 3, 3)
    tr = np.stack([np.interp(idx, t_src, trans[:, c]) for c in range(3)], 1)
    T = len(idx)
    R_loc = np.tile(np.eye(3), (T, 24, 1, 1))
    R_loc[:, :22] = rots
    root_q = mat_to_quat(R_loc[:, 0])
    body_q = mat_to_quat(R_loc[:, 1:])
    P, G = fk(rest, root_q, body_q, tr + rest[0])
    V = mesh.skin(P, G, mesh.sole) if mesh is not None else None
    if V is not None:
        floor = float(np.median(V[..., 2].min(1)))
        V[..., 2] -= floor
    else:
        floor = float(np.percentile(P[:, list(TOES) + list(FEET), 2].min(1), 2.0)) - 0.02
    P[..., 2] -= floor
    # character facing: the pelvis heading low-passed over ~1 s (the pelvis itself yaws +-5-10 deg
    # every step; expressing the skeleton in that oscillating frame would swing planted feet)
    from scipy.ndimage import gaussian_filter1d
    facing = gaussian_filter1d(np.unwrap(facing_of(G[:, 0])), sigma=0.4 * hz, mode="nearest")
    root_xy = P[:, 0, :2]
    dt = 1.0 / hz
    speed = np.r_[0, np.linalg.norm(np.diff(root_xy, axis=0), axis=1) / dt]
    up_axis = G[:, 0, :, 1]                                    # pelvis up (SMPL +y)
    upright = up_axis[:, 2] > math.cos(math.radians(35))
    pel_h = P[:, 0, 2]
    stand_h = np.median(pel_h[upright]) if upright.any() else 0.9
    # no gestures / dancing / carrying: wrists below the shoulders and not swinging fast relative to the pelvis
    wr = P[:, [JOINT["l_wrist"], JOINT["r_wrist"]]] - P[:, :1]
    wr_v = np.r_[np.zeros((1, 2)), np.linalg.norm(np.diff(wr, axis=0), axis=-1) / dt]
    calm = (P[:, [JOINT["l_wrist"], JOINT["r_wrist"]], 2] < P[:, [JOINT["l_shoulder"], JOINT["r_shoulder"]], 2] - 0.15).all(1) \
        & (wr_v.max(1) < 1.6) & (np.abs(np.r_[0, np.diff(facing)]) / dt < 3.0)
    # standing / slow frames must be upright (no crouching, kneeling, picking things up)
    knee = np.degrees(np.arccos(np.clip((np.einsum("tij,tij->t", G[:, 4], G[:, 1]) - 1) / 2, -1, 1)))
    knee = np.maximum(knee, np.degrees(np.arccos(np.clip((np.einsum("tij,tij->t", G[:, 5], G[:, 2]) - 1) / 2, -1, 1))))
    slow = speed < 0.5
    tall = np.where(slow, (pel_h > 0.95 * stand_h) & (knee < 30.0), pel_h > 0.85 * stand_h)
    ok = calm & upright & tall & (pel_h < 1.08 * stand_h) & (speed < max_speed) \
        & ((V[..., 2].min(1) if V is not None else P[:, list(TOES), 2].min(1)) < 0.15) & (np.abs(np.r_[0, np.diff(pel_h)]) / dt < 0.8)
    # sub-sequences
    out, start = [], None
    for k, v in enumerate(list(ok) + [False]):
        if v and start is None:
            start = k
        elif not v and start is not None:
            if k - start >= 2 * hz:
                out.append(slice(start, k))
            start = None
    res = []
    for sl in out:
        Pk, Gk, fk_ = P[sl], G[sl], facing[sl]
        rxy = Pk[:, 0, :2]
        n = len(rxy)
        # contacts: lowest sole vertex near the floor and the lowest sole region slow
        con = np.zeros((n, 2), bool)
        fh = np.zeros((n, 2))
        for s, (a, t) in enumerate(zip(FEET, TOES)):
            if V is not None:
                Vs = V[sl][:, mesh.sole_side == s]
                h = Vs[..., 2].min(1)
                lowp = Vs[np.arange(n), Vs[..., 2].argmin(1)]
                low_all = Vs[..., 2] < (h[:, None] + 0.01)
                cen = np.array([Vs[k][low_all[k]].mean(0) for k in range(n)])
                v = np.r_[0, np.linalg.norm(np.diff(cen[:, :2], axis=0), axis=1) / dt]
                con[:, s] = ((h < 0.04) & (v < 0.40)) | ((h < 0.02) & (v < 0.9))
                fh[:, s] = h
            else:
                h = np.minimum(Pk[:, a, 2] - 0.06, Pk[:, t, 2] - 0.02)
                v = np.r_[0, np.linalg.norm(np.diff(Pk[:, t, :2], axis=0), axis=1) / dt]
                con[:, s] = (h < 0.06) & (v < 0.35)
            # remove flicker: open/close of single frames
            c = con[:, s]
            for k in range(1, n - 1):
                if c[k - 1] == c[k + 1] != c[k]:
                    c[k] = c[k - 1]
        # per-frame floor: the planted sole defines the ground (removes the neutral-body / floor
        # estimate mismatch, ~1-2 cm, that would otherwise make IK crouch or let feet float)
        if V is not None:
            lowc = np.where(con, fh, np.nan)
            f = np.nanmin(lowc, axis=1)
            good = np.isfinite(f)
            if good.sum() >= 2:
                f = np.interp(np.arange(n), np.where(good)[0], f[good])
                from scipy.ndimage import gaussian_filter1d
                f = gaussian_filter1d(f, sigma=0.15 * hz, mode="nearest")
                Pk = Pk.copy()
                Pk[..., 2] -= f[:, None]
                fh = fh - f[:, None]
        feats, vel, om, joints, rel = [], [], [], [], []
        for k in range(n):
            feats.append(features(rxy, fk_, Pk, k, dt))
            R = rotz(-fk_[k])
            rel.append(R @ Gk[k, 0])
            jj = Pk[k] - np.r_[rxy[k], 0.0]
            joints.append(jj @ R.T)
            a, b = max(k - 1, 0), min(k + 1, n - 1)
            vel.append(R[:2, :2] @ (rxy[b] - rxy[a]) / ((b - a) * dt))
            om.append((fk_[b] - fk_[a]) / ((b - a) * dt))
        res.append(dict(rel_root=mat_to_quat(np.array(rel)), body=body_q[sl], pelvis_h=Pk[:, 0, 2],
                        joints=np.array(joints), contact=con, foot_h=fh, vel=np.array(vel), omega=np.array(om),
                        feat=np.array(feats)))
    return res


def build(root: str, out: str, smpl: str | None = None, max_files: int = 0, hz: float = HZ,
          max_frames: int = 0) -> GaitDB:
    from .smpl import SMPLMesh
    mesh = SMPLMesh(smpl)
    rest = mesh.J
    # SMPL rest pose is y-up; AMASS world is z-up and the root rotation maps between them.
    files = sorted(Path(root).rglob("*_poses.npz"))
    if max_frames:
        # spread a frame budget over all subjects (deterministic order)
        files = [files[i] for i in np.random.default_rng(0).permutation(len(files))]
    if max_files:
        files = files[:max_files]
    parts, names = [], []
    for f in files:
        try:
            d = np.load(f)
            poses, trans, fps = d["poses"], d["trans"], float(d["mocap_framerate"])
        except Exception:
            continue
        if max_frames and sum(len(p["seq"]) for p in parts) >= max_frames:
            break
        for r in process_sequence(poses, trans, fps, rest, hz, mesh=mesh):
            r["seq"] = np.full(len(r["pelvis_h"]), len(names))
            parts.append(r)
            names.append(str(f.relative_to(Path(root).parent)))
    cat = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    n = len(cat["seq"])
    nxt = np.arange(1, n + 1)
    last = np.r_[cat["seq"][1:] != cat["seq"][:-1], True]
    nxt[last] = -1
    # never jump into the last second of a sequence (future features are clamped there)
    f32 = lambda x: x.astype(np.float32)
    db = GaitDB(rel_root=f32(cat["rel_root"]), body=f32(cat["body"]), pelvis_h=f32(cat["pelvis_h"]), joints=f32(cat["joints"]),
                contact=cat["contact"], foot_h=cat["foot_h"], vel=cat["vel"], omega=cat["omega"], feat=cat["feat"].astype(np.float32),
                seq=cat["seq"], nxt=nxt, rest=rest, source=np.array(names))
    db.save(out)
    sp = np.linalg.norm(db.vel, axis=1)
    print(f"{len(files)} files -> {len(names)} sub-sequences, {n} frames ({n / hz / 60:.1f} min); "
          f"speed p10/50/90 {np.percentile(sp, [10, 50, 90]).round(2)}; standing {np.mean(sp < 0.2):.2f}")
    return db


# --------------------------------------------------------------------------- #
# run time
# --------------------------------------------------------------------------- #
def _quat_mul(a, b):
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)


def _quat_conj(q):
    return q * np.array([1.0, -1, -1, -1])


def _quat_log(q):
    q = q * np.sign(q[..., :1] + 1e-12)
    v = q[..., 1:]
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    ang = 2 * np.arctan2(n, q[..., :1])
    return np.where(n > 1e-9, v / np.maximum(n, 1e-12) * ang, 2 * v)


def _quat_exp(rv):
    a = np.linalg.norm(rv, axis=-1, keepdims=True)
    h = a / 2
    s = np.where(a > 1e-9, np.sin(h) / np.maximum(a, 1e-12), 0.5)
    return np.concatenate([np.cos(h), rv * s], -1)


class MotionMatcher:
    """Pose source for one pedestrian.  Call :meth:`step` once per animation tick."""

    def __init__(self, db: GaitDB, search_every: float = 0.33, halflife: float = 0.10, seed: int = 0,
                 warp=(0.7, 1.4), switch_cost: float = 3.0, tree=None, stats=None):
        from scipy.spatial import cKDTree
        self.db = db
        if stats is None:
            mu = db.feat.mean(0)
            sd = db.feat.std(0) + 1e-6
            w = np.ones(db.feat.shape[1])
            for _, sl, wt in FEAT_GROUPS:
                sd[sl] = sd[sl].mean()
                w[sl] = wt
            stats = (mu, sd, w)
        self.mu, self.sd, self.w = stats
        valid = db.nxt >= 0
        # exclude the last second of every sub-sequence as jump targets
        tail = np.zeros(len(db.seq), bool)
        ends = np.where(db.nxt < 0)[0]
        for e in ends:
            tail[max(0, e - int(HZ)):e + 1] = True
        self.cand = np.where(valid & ~tail)[0]
        self.tree = tree if tree is not None else cKDTree(self._norm(db.feat[self.cand]))
        self.search_every, self.halflife, self.warp, self.switch_cost = search_every, halflife, warp, switch_cost
        self.rng = np.random.default_rng(seed)
        self.reset()

    def shared(self):
        return dict(tree=self.tree, stats=(self.mu, self.sd, self.w))

    def _norm(self, f):
        return (f - self.mu) / self.sd * self.w

    def reset(self, frame: int | None = None):
        db = self.db
        if frame is None:
            sp = np.linalg.norm(db.vel[self.cand], axis=1)
            still = self.cand[sp < 0.05]
            frame = int(self.rng.choice(still)) if len(still) else int(self.cand[0])
        self.idx, self.phase = frame, 0.0
        self.since_search = 1e9
        self.off_root = np.zeros(3)
        self.off_body = np.zeros((23, 3))
        self.off_h = 0.0
        self.switches = 0

    def _source(self, i, frac):
        db = self.db
        j = db.nxt[i] if db.nxt[i] >= 0 else i
        def lerpq(a, b):
            b = np.where(np.sum(a * b, -1, keepdims=True) < 0, -b, b)
            q = (1 - frac) * a + frac * b
            return q / np.linalg.norm(q, axis=-1, keepdims=True)
        return (lerpq(db.rel_root[i], db.rel_root[j]), lerpq(db.body[i], db.body[j]),
                (1 - frac) * db.pelvis_h[i] + frac * db.pelvis_h[j],
                (1 - frac) * db.joints[i] + frac * db.joints[j],
                (db.contact[i] if frac < 0.5 else db.contact[j]))

    def query(self, traj_xy, traj_dir, vel, feet_pos, feet_vel):
        return np.r_[np.ravel(traj_xy), np.ravel(traj_dir), vel, np.ravel(feet_pos), np.ravel(feet_vel)]

    def step(self, dt: float, q: np.ndarray, speed: float, force_search: bool = False):
        """Advance by ``dt`` given the query feature vector ``q`` (facing frame) and the simulated
        root speed.  Returns dict(rel_root, body, pelvis_h, joints, contact, frame, switched)."""
        db = self.db
        # advance playback, time-warped so the clip's root speed follows the simulated one
        v_db = float(np.linalg.norm(db.vel[self.idx]))
        rate = 1.0
        if v_db > 0.25 and speed > 0.1:
            rate = float(np.clip(speed / v_db, *self.warp))
        self.phase += dt * HZ * rate
        self.last_rate = rate
        while self.phase >= 1.0:
            self.phase -= 1.0
            n = db.nxt[self.idx]
            if n < 0:
                force_search = True
                break
            self.idx = int(n)
        self.since_search += dt
        switched = False
        if force_search or self.since_search >= self.search_every:
            self.since_search = 0.0
            qn = self._norm(q)
            cur = db.feat[self.idx]
            cur_cost = float(np.sum((self._norm(cur) - qn) ** 2))
            d, k = self.tree.query(qn, k=8)
            best = int(self.cand[k[0]])
            if float(d[0]) ** 2 + self.switch_cost < cur_cost and abs(best - self.idx) > 3:
                old = self._source(self.idx, self.phase)
                old_rel = _quat_mul(_quat_exp(self.off_root), old[0])
                old_body = _quat_mul(_quat_exp(self.off_body), old[1])
                self.idx, self.phase = best, 0.0
                new = self._source(self.idx, 0.0)
                # inertialisation: carry the output difference and let it decay
                self.off_root = _quat_log(_quat_mul(old_rel, _quat_conj(new[0])))
                self.off_body = _quat_log(_quat_mul(old_body, _quat_conj(new[1])))
                self.off_h = old[2] + self.off_h - new[2]
                switched = True
                self.switches += 1
        decay = 0.5 ** (dt / self.halflife)
        self.off_root *= decay
        self.off_body *= decay
        self.off_h *= decay
        rel, body, h, joints, con = self._source(self.idx, self.phase)
        rel = _quat_mul(_quat_exp(self.off_root), rel)
        body = _quat_mul(_quat_exp(self.off_body), body)
        return dict(rel_root=rel, body=body, pelvis_h=h + self.off_h, joints=joints, contact=con.copy(),
                    frame=self.idx, switched=switched)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("root")
    b.add_argument("--out", required=True)
    b.add_argument("--smpl", default=None)
    b.add_argument("--max-files", type=int, default=0)
    b.add_argument("--max-frames", type=int, default=0)
    a = ap.parse_args(argv)
    if a.cmd == "build":
        build(a.root, a.out, a.smpl, a.max_files, max_frames=a.max_frames)


if __name__ == "__main__":
    main()
