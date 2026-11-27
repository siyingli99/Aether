"""E9-B: kinematic / contact consistency of pedestrian bodies under *matched root motion*.

    python -m aether.vru.bench_body --db data/vru/gaitdb_cmu_v2.npz --clips data/assets/pedestrians/motions_amass \
        --smpl ~/.cache/4DHumans/data/smpl/SMPL_NEUTRAL.pkl --out outputs/vru_bench/body.json

The same root trajectory (produced once per scenario by the root layer from a
fixed command schedule) drives every body model, so differences come from
the body layer alone:

* ``v2_clip``      AETHER v2: AMASS walking clip indexed by distance, heading = path tangent,
                   lowest vertex placed on the ground every frame;
* ``mm``           ours without the contact layer (motion matching only);
* ``mm_lock``      + planted-foot locking, no IK / pelvis adaptation;
* ``ours``         full: motion matching + contact locking + sole-on-terrain + leg IK + pelvis drop.

Scenarios: straight walk, start/stop, 90-deg turn, speed changes, 6 % uphill,
12-cm kerb step, misaligned start from standing; ``mocap`` gives the AMASS
reference on flat ground for the same metrics (neutral body, estimated floor).
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path as FsPath

import numpy as np

from .agent import ClipBody
from .body import BodyParams, PedBody, PedRoot
from .gait import HZ, GaitDB, MotionMatcher
from .metrics import body_metrics, root_metrics
from .smpl import SMPLMesh, fk, mat_to_quat, quat_to_mat
from .gait import rotz


def flat(x, y):
    return np.zeros_like(np.asarray(x, float))


def slope(x, y):
    return 0.06 * np.asarray(x, float)


def kerb(x, y):
    x = np.asarray(x, float)
    return 0.12 / (1 + np.exp(-(x - 5.0) / 0.03))


def bumps(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    return 0.04 * np.sin(2 * math.pi * x / 3.0) + 0.03 * np.sin(2 * math.pi * y / 2.3) + 0.04 * x * 0


SCENARIOS = {
    # name: (terrain, T, schedule(t) -> (speed, direction, facing), initial facing)
    "straight": (flat, 10.0, lambda t: (1.3, 0.0, None), 0.0),
    "start_stop": (flat, 10.0, lambda t: (1.3 if 2.0 <= t < 6.0 else 0.0, 0.0, 0.0), 0.0),
    "turn90": (flat, 10.0, lambda t: (1.3, 0.0 if t < 4.0 else math.pi / 2, None), 0.0),
    "speed_change": (flat, 12.0, lambda t: (0.8 if t < 4 else (1.8 if t < 8 else 1.0), 0.0, None), 0.0),
    "uphill6": (slope, 10.0, lambda t: (1.2, 0.0, None), 0.0),
    "kerb12cm": (kerb, 10.0, lambda t: (1.2, 0.0, None), 0.0),
    "uneven": (bumps, 10.0, lambda t: (1.3, 0.3, None), 0.3),
    "misaligned_start": (flat, 8.0, lambda t: (0.0, None, 0.0) if t < 2.0 else (1.3, math.pi / 2, None), 0.0),
}


def root_trajectory(name, start_x=0.0):
    terrain, T, sched, f0 = SCENARIOS[name]
    r = PedRoot(np.array([start_x, 0.0]), f0)
    sp, d, f = sched(0.0)
    if sp > 0:
        r.speed = sp
    dt = 1.0 / HZ
    out = []
    for k in range(int(T * HZ)):
        sp, d, f = sched(k * dt)
        r.step(dt, sp, d, f)
        fx, ff = r.predict(sp, d, f)
        out.append((r.copy(), fx, ff, (sp, d, f)))
    return terrain, out


def run_ours(db, mesh, name, params: BodyParams, shared, seed=0):
    terrain, traj = root_trajectory(name)
    body = PedBody(db, mesh.J, terrain, params, matcher=MotionMatcher(db, seed=seed, **shared), mesh=mesh)
    # warm start in a matching state
    r0 = traj[0][0]
    for _ in range(int(HZ)):
        body.step(1 / HZ, r0, traj[0][1], traj[0][2])
    body.lock_off = [np.zeros(2), np.zeros(2)]
    P, G, xy, fa, bq = [], [], [], [], []
    t0 = time.perf_counter()
    for r, fx, ff, _ in traj:
        o = body.step(1 / HZ, r, fx, ff)
        P.append(o["joints"]); G.append(o["G"]); xy.append(r.xy.copy()); fa.append(r.facing); bq.append(o["body"])
    el = time.perf_counter() - t0
    m = body_metrics(mesh, np.array(P), np.array(G), np.array(xy), np.array(fa), terrain, HZ, np.array(bq))
    m["ms_per_frame"] = el / len(traj) * 1000
    return m


def run_v2(clip, mesh, name):
    terrain, traj = root_trajectory(name)
    cb = ClipBody(clip, mesh.J, mesh, terrain)
    P, G, xy, fa, bq = [], [], [], [], []
    dist = 0.0
    t0 = time.perf_counter()
    for r, fx, ff, cmd in traj:
        dist += r.speed / HZ
        moving = r.speed > 0.05
        yaw = r.heading                                    # path tangent
        rq, body, pel, Pk, Gk = cb.pose(r.xy, yaw, dist, moving)
        P.append(Pk); G.append(Gk); xy.append(r.xy.copy()); fa.append(yaw); bq.append(body)
    el = time.perf_counter() - t0
    m = body_metrics(mesh, np.array(P), np.array(G), np.array(xy), np.array(fa), terrain, HZ, np.array(bq))
    m["ms_per_frame"] = el / len(traj) * 1000
    return m


def run_mocap(db, mesh, max_seq=40):
    """Database sequences replayed on flat ground with their own root motion (reference values)."""
    ms = []
    for sq in range(min(max_seq, int(db.seq.max()) + 1)):
        idx = np.where(db.seq == sq)[0]
        if len(idx) < 60 or np.linalg.norm(db.vel[idx], axis=1).mean() < 0.5:
            continue
        xy, f = np.zeros(2), 0.0
        P, G, XY, F = [], [], [], []
        for i in idx:
            R = rotz(f)
            Rr = R @ quat_to_mat(db.rel_root[i].astype(float))
            pel = np.r_[xy, 0] + R @ (db.joints[i][0] * [1, 1, 0]) + [0, 0, db.pelvis_h[i]]
            p, g = fk(mesh.J, mat_to_quat(Rr), db.body[i].astype(float), pel)
            P.append(p); G.append(g); XY.append(xy.copy()); F.append(f)
            xy = xy + R[:2, :2] @ db.vel[i] / HZ
            f += db.omega[i] / HZ
        ms.append(body_metrics(mesh, np.array(P), np.array(G), np.array(XY), np.array(F), flat, HZ,
                               db.body[idx].astype(float)))
    return {k: float(np.nanmean([m[k] for m in ms])) for k in ms[0]} | {"sequences": len(ms)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--clips", required=True, help="AETHER v2 walking clips (dir of .npz) or one clip")
    ap.add_argument("--smpl", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args(argv)
    from ..traffic.pedestrians import load_motions
    db = GaitDB.load(a.db)
    mesh = SMPLMesh(a.smpl)
    clips = load_motions(a.clips)
    shared = MotionMatcher(db).shared()
    methods = {"mm": BodyParams(lock=False, ik=False), "mm_lock_ik": BodyParams(sole=False),
               "ours": BodyParams()}
    res = {"scenarios": {}, "mocap_reference": run_mocap(db, mesh)}
    for name in SCENARIOS:
        row = {}
        vs = [run_v2(clips[k % len(clips)], mesh, name) for k in range(a.seeds)]
        row["v2_clip"] = {k: float(np.mean([v[k] for v in vs])) for k in vs[0]}
        for mname, prm in methods.items():
            rs = [run_ours(db, mesh, name, prm, shared, seed=s) for s in range(a.seeds)]
            row[mname] = {k: float(np.mean([v[k] for v in rs])) for k in rs[0]}
        res["scenarios"][name] = row
        print(name, {m: {k: round(v, 2) for k, v in r.items() if k in ("skate_speed_cms", "penetration_cm", "float_cm",
                                                                         "support_err_cm", "pose_jump_deg_p99",
                                                                         "facing_err_deg")} for m, r in row.items()},
              flush=True)
    keys = list(next(iter(res["scenarios"].values()))["ours"].keys())
    res["mean"] = {m: {k: float(np.nanmean([res["scenarios"][s][m][k] for s in SCENARIOS])) for k in keys}
                   for m in ["v2_clip", *methods]}
    FsPath(a.out).parent.mkdir(parents=True, exist_ok=True)
    FsPath(a.out).write_text(json.dumps(res, indent=1))
    for m, r in res["mean"].items():
        print("MEAN", m, {k: round(v, 3) for k, v in r.items()})
    print("MOCAP", {k: round(v, 3) for k, v in res["mocap_reference"].items()})


if __name__ == "__main__":
    main()
