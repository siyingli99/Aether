"""E9-B2: rider + two-wheeler assembly consistency.

    python -m aether.vru.bench_rider --smpl SMPL_NEUTRAL.pkl --out outputs/vru_bench/rider.json

Same path / speed command per scenario for both methods:

* ``v2``   AETHER v2 cyclist: procedural pedalling pose at crank angle 2 pi d / 4.5 m,
           upright root along the polyline tangent, pelvis 0.85 m above the ground at the seat
           point, bike box on the ground (no lean), pedalling whenever it moves;
* ``ours`` aether.vru.rider: kinematic bicycle + drivetrain + rig IK + lean + foot-down.

Scenarios: cruise, S-curve, stop-and-go (brake, 2-s stop, restart), 5 % slope.
Metrics (cm / deg / fractions): hand-grip, foot-pedal and pelvis-saddle errors w.r.t. the rig;
pedalling while braking; crank turning while stopped; stopped rider support (lowest foot
height above the terrain while v < 0.1); lean error vs the coordinated-turn angle;
curvature above the steering limit; peak yaw acceleration.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path as FsPath

import numpy as np

from .behavior import Path
from .rider import BikeRig, Drivetrain, RiderBody, RiderRoot, RiderRootParams, bike_pose, C_SMPL
from .smpl import SMPLMesh, fk, mat_to_quat, quat_to_mat

HZ = 30.0
G_ACC = 9.81


def flat(x, y):
    return np.zeros_like(np.asarray(x, float))


def slope5(x, y):
    return 0.05 * np.asarray(x, float)


def s_curve():
    xs = np.linspace(0, 60, 25)
    return np.c_[xs, 3.0 * np.sin(xs / 60 * 2 * math.pi)]


SCEN = {
    "cruise": (flat, [[0, 0], [80, 0]], lambda t: (4.5, "pedal"), 12.0),
    "s_curve": (flat, s_curve().tolist(), lambda t: (4.5, "pedal"), 12.0),
    "stop_go": (flat, [[0, 0], [80, 0]], lambda t: (4.5, "pedal") if t < 3 else ((0.0, "brake") if t < 7 else (4.5, "pedal")), 14.0),
    "slope5": (slope5, [[0, 0], [80, 0]], lambda t: (4.0, "pedal"), 12.0),
}


def v2_pose(rest, path: Path, s: float, terrain, rig: BikeRig):
    from ..traffic.pedestrians import cycling_pose
    from ..render.pedestrian_assets import procedural_walk, world_root
    p = path.point(s)
    h = path.heading(s)
    body = cycling_pose(2 * math.pi * s / 4.5)
    upright, _ = procedural_walk().standing()
    root = world_root(upright, h, np.array([0.0, 0.0, 1.0]))
    seat = p - 0.06 * rig.length * np.array([math.cos(h), math.sin(h)])
    g = float(terrain(np.array([seat[0]]), np.array([seat[1]]))[0])
    P, G = fk(rest, root, body, np.r_[seat, g + 0.85])
    T, _ = bike_pose(p, h, 0.0, terrain, rig)
    return P, G, T, 2 * math.pi * s / 4.5


def run(method, name, mesh, rig):
    terrain, pts, sched, Tend = SCEN[name]
    path = Path(pts)
    dt = 1.0 / HZ
    rows = []
    if method == "ours":
        root = RiderRoot(path.point(0).copy(), path.heading(0), rig.wheelbase, RiderRootParams())
        root.speed = 4.5
        drive = Drivetrain()
        body = RiderBody(mesh.J, rig)
        s = 0.0
        for k in range(int(Tend * HZ)):
            sp, pedal = sched(k * dt)
            la = path.point(min(s + max(2.0, 0.9 * root.speed), path.length))
            root.step(dt, sp, la, pedal)
            ped = pedal if not (pedal == "pedal" and root.acc < -0.3) else "coast"
            if root.speed < 0.05 and sp == 0:
                ped = "stopped"
            drive.step(dt, root.speed, ped)
            s = max(s, path.project(root.xy)[0])
            T, pitch = bike_pose(root.xy, root.heading, root.lean, terrain, rig)
            foot_down = root.speed < 0.4 and ped in ("stopped", "brake")
            rq, bq, pel, P, G, info = body.pose(drive.theta, ped, root.speed, None, foot_down, lean=root.lean)
            Pw = P @ T[:3, :3].T + T[:3, 3]
            rows.append(dict(P=Pw, Pb=P, T=T, theta=drive.theta, v=root.speed, acc=root.acc, heading=root.heading,
                             lean=root.lean, kappa=math.tan(root.steer) / rig.wheelbase, foot_down=foot_down,
                             pedal=ped))
    else:
        s, v = 0.0, 4.5
        for k in range(int(Tend * HZ)):
            sp, pedal = sched(k * dt)
            a = 0.0 if sp > 0 else -2.5                      # v2: constant speed, straight stop
            v_new = sp if sp > 0 else max(0.0, v + a * dt)
            acc, v = (v_new - v) / dt, v_new
            s = min(path.length, s + v * dt)
            P, G, T, theta = v2_pose(mesh.J, path, s, terrain, rig)
            Pb = (P - T[:3, 3]) @ T[:3, :3]
            rows.append(dict(P=P, Pb=Pb, T=T, theta=theta, v=v, acc=acc, heading=path.heading(s), lean=0.0,
                             kappa=None, foot_down=False, pedal="pedal" if v > 0 else "stopped"))
    return rows, terrain, path


def metrics(rows, terrain, rig: BikeRig, path: Path):
    dt = 1 / HZ
    hand, foot, seat, low_stop, lean_err = [], [], [], [], []
    for r in rows:
        Pb = r["Pb"]
        hand.append(np.mean([np.linalg.norm(Pb[20 + s] - rig.grips[s]) for s in (0, 1)]))
        if not r["foot_down"]:
            tg = [rig.pedal(s, r["theta"]) + np.array([-0.04, 0.0, 0.085]) for s in (0, 1)]
            foot.append(np.mean([np.linalg.norm(Pb[7 + s] - tg[s]) for s in (0, 1)]))
        if not r["foot_down"]:
            seat.append(np.linalg.norm(Pb[0] - (rig.saddle + np.array([-0.05, 0.0, 0.11]))))
        if r["v"] < 0.1:
            P = r["P"]
            gz = terrain(P[[7, 8], 0], P[[7, 8], 1])
            low_stop.append(float(np.min(P[[7, 8], 2] - 0.075 - gz)))
    th = np.array([r["theta"] for r in rows])
    dth = np.abs(np.diff(th)) / dt
    acc = np.array([r["acc"] for r in rows])[1:]
    v = np.array([r["v"] for r in rows])[1:]
    braking = acc < -0.5
    stopped = v < 0.05
    hd = np.unwrap([r["heading"] for r in rows])
    yr = np.diff(hd) / dt
    kap = np.abs(yr) / np.maximum(v, 0.5)
    kmax = math.tan(math.radians(35)) / rig.wheelbase
    lean = np.array([r["lean"] for r in rows])[1:]
    lean_ref = np.arctan(v * v * kap * np.sign(yr) / G_ACC)
    mv = v > 1.0
    return dict(hand_grip_cm=float(np.mean(hand) * 100), foot_pedal_cm=float(np.mean(foot) * 100) if foot else float("nan"),
                pelvis_saddle_cm=float(np.mean(seat) * 100),
                pedal_while_braking=float(np.mean(dth[braking] > 2.5)) if braking.any() else float("nan"),
                crank_turning_stopped=float(np.mean(dth[stopped] > 2.5)) if stopped.any() else float("nan"),
                stopped_support_cm=float(np.mean(low_stop) * 100) if low_stop else float("nan"),
                lean_err_deg=float(np.degrees(np.mean(np.abs(lean[mv] - lean_ref[mv])))) if mv.any() else float("nan"),
                infeasible_curvature=float(np.mean(kap[mv] > kmax * 1.05)) if mv.any() else float("nan"),
                peak_yaw_accel=float(np.max(np.abs(np.diff(yr) / dt))) if len(yr) > 1 else 0.0)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--smpl", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    mesh = SMPLMesh(a.smpl)
    rig = BikeRig.from_box("bicycle", 1.75, 0.44, 1.09)
    res = {"rig": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in vars(rig).items()}, "scenarios": {}}
    for name in SCEN:
        res["scenarios"][name] = {}
        for m in ("v2", "ours"):
            rows, terrain, path = run(m, name, mesh, rig)
            res["scenarios"][name][m] = metrics(rows, terrain, rig, path)
        print(name, {m: {k: round(v, 3) for k, v in r.items()} for m, r in res["scenarios"][name].items()}, flush=True)
    keys = list(res["scenarios"]["cruise"]["ours"])
    res["mean"] = {m: {k: float(np.nanmean([res["scenarios"][s][m][k] for s in SCEN])) for k in keys} for m in ("v2", "ours")}
    FsPath(a.out).parent.mkdir(parents=True, exist_ok=True)
    FsPath(a.out).write_text(json.dumps(res, indent=1))
    for m, r in res["mean"].items():
        print("MEAN", m, {k: round(v, 3) for k, v in r.items()})


if __name__ == "__main__":
    main()
