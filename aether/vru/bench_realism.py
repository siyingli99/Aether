"""E9-A2: path-conditioned re-simulation of held-out nuScenes pedestrians.

    python -m aether.vru.bench_realism --vru data/vru/nuscenes_vru.npz --calib data/vru/calibration.json \
        --out outputs/vru_bench/realism.json

For every *val* pedestrian track (>= 4 s, 2-Hz keyframes, no gaps) each root
model is given the same conditioning -- the real path (keyframe polyline),
the initial position / speed / body yaw, the track's own cruise speed, the
real motion-onset time if it starts from rest, and the real end point -- and
simulates the track.  The models differ only in their dynamics:

* ``scripted``     AETHER v2: constant speed along the path, instant start/stop,
                   body yaw = path tangent;
* ``social_force`` relaxation toward the path direction (tau = 0.5 s), body yaw = velocity;
* ``ours``         fitted speed/turn/facing dynamics (aether.vru.body.PedRoot).

Errors against the real keyframes: ADE / FDE (m), speed RMSE (m/s), body-yaw
error (deg; the annotated box yaw is the body orientation), and the 1-D
Wasserstein distance between simulated and real acceleration and yaw-rate
distributions (all sampled at the real keyframes).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path as FsPath

import numpy as np

from .behavior import Path
from .body import PedRoot, RootParams, wrap


def tracks(d, split="val", min_len=8):
    names = dict(zip(d["ego_names"], d["split"]))
    for i in range(len(d["cls"])):
        if d["cls"][i] != "pedestrian" or names[d["scene"][i]] != split:
            continue
        t, xy, yaw = d["t"][i], d["xy"][i], d["yaw"][i]
        if len(t) < min_len or np.any(np.diff(t) > 0.7):
            continue
        yield i, t - t[0], xy, np.unwrap(yaw)


def _speed(t, xy):
    v = np.zeros(len(t))
    v[1:-1] = np.linalg.norm(xy[2:] - xy[:-2], axis=1) / (t[2:] - t[:-2])
    v[0], v[-1] = v[1], v[-2]
    return v


def simulate(method, t, xy, yaw, params: RootParams, dt=1 / 30):
    v = _speed(t, xy)
    moving = v > 0.4
    if moving.sum() < 2:
        return None
    cruise = float(np.median(v[moving]))
    # onset / stop conditioning from the real track
    if v[0] > 0.4:
        onset = 0.0
    else:
        # midway between the last keyframe at rest and the next one (the 2-Hz keyframes bracket the onset)
        k1 = int(np.argmax(moving))
        rest = np.where(v[:k1] < 0.25)[0]
        k0 = int(rest[-1]) if len(rest) else max(k1 - 1, 0)
        onset = float(t[k0] + 0.5 * (t[min(k0 + 1, len(t) - 1)] - t[k0]))
    last_move = float(t[len(moving) - 1 - np.argmax(moving[::-1])])
    sm = xy.copy()
    sm[1:-1] = (xy[:-2] + 2 * xy[1:-1] + xy[2:]) / 4
    path = Path(sm)
    if path.length < 1.0:
        return None
    T = np.arange(0, t[-1] + 1e-9, dt)
    out_xy, out_yaw, out_v = [], [], []
    if method == "ours":
        r = PedRoot(xy[0].copy(), float(yaw[0]), params)
        r.speed = float(v[0]) if v[0] > 0.4 else 0.0
        r.heading = math.atan2(*(sm[1] - sm[0])[::-1])
        s = 0.0
        for tk in T:
            rem = path.length - s
            go = onset <= tk
            sp = cruise if go else 0.0
            sp = min(sp, math.sqrt(max(0.0, 2 * 1.0 * max(rem - 0.1, 0.0))))
            la = path.point(min(s + 1.2, path.length))
            dvec = la - r.xy
            dc = math.atan2(dvec[1], dvec[0]) if np.hypot(*dvec) > 0.05 else None
            r.step(dt, sp, dc if sp > 0 or r.speed > 0.05 else None, None)
            s = max(s, path.project(r.xy)[0])
            out_xy.append(r.xy.copy()); out_yaw.append(r.facing); out_v.append(r.speed)
    elif method == "scripted":
        s = 0.0
        for tk in T:
            if onset <= tk and s < path.length:
                s = min(path.length, s + cruise * dt)
            out_xy.append(path.point(s)); out_yaw.append(path.heading(s))
            out_v.append(cruise if (onset <= tk and s < path.length) else 0.0)
    elif method == "social_force":
        p = xy[0].copy()
        vel = (sm[1] - sm[0]) / max(np.linalg.norm(sm[1] - sm[0]), 1e-6) * (v[0] if v[0] > 0.4 else 0.0)
        s, yw = 0.0, float(yaw[0])
        for tk in T:
            if onset <= tk and s < path.length - 0.2:
                g = path.point(min(s + 2.0, path.length)) - p
                e = g / max(np.linalg.norm(g), 1e-6)
                vel = vel + (cruise * e - vel) / 0.5 * dt
            else:
                vel = vel + (0 - vel) / 0.5 * dt
            p = p + vel * dt
            s = max(s, path.project(p)[0])
            if np.linalg.norm(vel) > 0.2:
                yw = math.atan2(vel[1], vel[0])
            out_xy.append(p.copy()); out_yaw.append(yw); out_v.append(float(np.linalg.norm(vel)))
    out_xy, out_yaw = np.array(out_xy), np.unwrap(np.array(out_yaw))
    idx = np.clip(np.round(t / dt).astype(int), 0, len(T) - 1)
    return out_xy[idx], out_yaw[idx]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--vru", required=True)
    ap.add_argument("--calib", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tracks", type=int, default=1500)
    a = ap.parse_args(argv)
    z = np.load(a.vru, allow_pickle=True)
    d = {k: z[k] for k in z.files}
    params = RootParams()
    if a.calib and FsPath(a.calib).is_file():
        c = json.loads(FsPath(a.calib).read_text())
        params = RootParams(tau_v=c["startup"]["tau_v"], a_max=c["startup"]["a_max"])
    from scipy.stats import wasserstein_distance as w1
    methods = ("scripted", "social_force", "ours")
    acc = {m: dict(ade=[], fde=[], vr=[], yaw=[], acc=[], yr=[], tag=[]) for m in methods}
    real_acc, real_yr = [], []
    n = 0
    for i, t, xy, yaw in tracks(d):
        sims = {m: simulate(m, t, xy, yaw, params) for m in methods}
        if any(s is None for s in sims.values()):
            continue
        n += 1
        vr = _speed(t, xy)
        hd = np.unwrap(np.arctan2(*(xy[2:] - xy[:-2]).T[::-1]))
        mvh = vr[1:-1] > 0.6
        tags = []
        if vr[0] < 0.3 and vr.max() > 0.8:
            tags.append("start")
        if vr[-1] < 0.3 and vr.max() > 0.8:
            tags.append("stop")
        if mvh.sum() > 2 and np.ptp(hd[mvh]) > math.radians(45):
            tags.append("turn")
        if not tags:
            tags.append("steady")
        real_acc.extend(np.diff(vr) / np.diff(t))
        real_yr.extend(np.diff(yaw) / np.diff(t))
        for m, (sxy, syaw) in sims.items():
            e = np.linalg.norm(sxy - xy, axis=1)
            acc[m]["ade"].append(e.mean()); acc[m]["fde"].append(e[-1])
            vs = _speed(t, sxy)
            acc[m]["vr"].append(np.sqrt(np.mean((vs - vr) ** 2)))
            mv = vr > 0.4
            acc[m]["yaw"].append(np.degrees(np.abs(wrap(syaw[mv] - yaw[mv]))).mean() if mv.any() else np.nan)
            acc[m]["tag"].append(tags)
            acc[m]["acc"].extend(np.diff(vs) / np.diff(t))
            acc[m]["yr"].extend(np.diff(syaw) / np.diff(t))
        if n >= a.max_tracks:
            break
    res = {"tracks": n, "params": vars(params), "methods": {}}
    for m in methods:
        A = acc[m]
        res["methods"][m] = dict(ade=float(np.mean(A["ade"])), fde=float(np.mean(A["fde"])),
                                 speed_rmse=float(np.mean(A["vr"])), body_yaw_err_deg=float(np.nanmean(A["yaw"])),
                                 w1_accel=float(w1(A["acc"], real_acc)), w1_yaw_rate=float(w1(A["yr"], real_yr)))
        for tag in ("start", "stop", "turn", "steady"):
            sel = [k for k, tg in enumerate(A["tag"]) if tag in tg]
            if sel:
                res["methods"][m][tag] = dict(n=len(sel), ade=float(np.mean([A["ade"][k] for k in sel])),
                                              fde=float(np.mean([A["fde"][k] for k in sel])),
                                              speed_rmse=float(np.mean([A["vr"][k] for k in sel])))
    FsPath(a.out).parent.mkdir(parents=True, exist_ok=True)
    FsPath(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
