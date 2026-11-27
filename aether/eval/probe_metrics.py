"""Metrics over replay probes (aether.eval.replay_probe): detection mAP against the
recorded actors and plan agreement between input conditions.

    python -m aether.eval.probe_metrics outputs/probes --out outputs/probes/metrics.json

A probe directory holds ``probe.json``, ``probe.npz`` and, for UniAD / VAD,
``agent/<planner>/det_XXXX.npz`` (one per step, LiDAR frame).

Detection: BEV centre-distance matching as in the nuScenes detection score
(thresholds 0.5 / 1 / 2 / 4 m, AP averaged over them), for two classes --
vehicle (nuScenes car, truck, construction vehicle, bus, trailer, motorcycle,
bicycle) and pedestrian -- within 50 m of the sensor.  The ground truth is the
scene's recorded actors in the ego's (possibly shifted) frame; it does not
depend on the viewpoint, which is what makes AP comparable across offsets.
Ground truth includes occluded actors, so absolute AP is lower than the
official benchmark; only differences between conditions are interpreted.

Plans: rear-axle (forward, left) waypoints at 0.5 s steps; ADE / FDE between
two conditions of the same scene and planner (same poses), and L2 to the
logged future (0-offset probes only).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

import numpy as np

VEHICLE = {0, 1, 2, 3, 4, 6, 7}
PEDESTRIAN = {8}
THRESH = (0.5, 1.0, 2.0, 4.0)
RANGE = 50.0


def load(d: Path) -> dict:
    meta = json.loads((d / "probe.json").read_text())
    z = np.load(d / "probe.npz")
    probe = {k: z[k] for k in z.files}
    dets = {}
    offset=int(meta.get('detection_step_offset',0))
    if offset<0:raise ValueError('Detection step offset must be nonnegative')
    for f in sorted((d / "agent").glob("*/det_*.npz")):
        step=int(f.stem.split('_')[1])-offset
        if 'detection_step_offset' in meta and not 0<=step<len(probe['t']):continue
        with np.load(f) as q:
            dets[step] = {"center": q["center"], "scores": q["scores"], "labels": q["labels"]}
    return {"dir": d, "meta": meta, **probe, "dets": dets}


def gt_in_sensor(p: dict, i: int) -> tuple[np.ndarray, np.ndarray]:
    """(N, 2) recorded actors as (forward, left) of the LiDAR, and their class (0 vehicle, 1 pedestrian)."""
    if 'lidar_pose_road' in p:
        sx, sy, yaw = p['lidar_pose_road'][i]
        c, s = math.cos(yaw), math.sin(yaw)
    else:
        x, y, yaw = p["ego"][i][:3]
        f0, l0 = p["lidar_origin"][:2]
        c, s = math.cos(yaw), math.sin(yaw)
        sx, sy = x + c * f0 - s * l0, y + s * f0 + c * l0
    g = p["agents"][i]
    g = g[np.isfinite(g[:, 0])] if len(g) else np.zeros((0, 7))
    dx, dy = g[:, 0] - sx, g[:, 1] - sy
    fl = np.column_stack([c * dx + s * dy, -s * dx + c * dy])
    keep = np.hypot(*fl.T) <= RANGE
    return fl[keep], g[keep, 6].astype(int)


def det_in_sensor(det: dict, convention: str) -> np.ndarray:
    xy = det["center"][:, :2]
    if convention == "rf":          # (right, forward): nuScenes LiDAR as used by UniAD / VAD
        return np.column_stack([xy[:, 1], -xy[:, 0]])
    return xy.copy()                # (forward, left)


def average_precision(frames: list[tuple[np.ndarray, np.ndarray, np.ndarray]], thr: float) -> float:
    """frames: (gt (G,2), det (D,2), scores (D,)) per frame -> AP (101-point interpolation)."""
    n_gt = sum(len(g) for g, _, _ in frames)
    if n_gt == 0:
        return float("nan")
    allsc, alltp = [], []
    for g, dts, sc in frames:
        order = np.argsort(-sc)
        used = np.zeros(len(g), bool)
        for j in order:
            tp = 0
            if len(g):
                dist = np.hypot(*(g - dts[j]).T)
                dist[used] = np.inf
                k = int(np.argmin(dist))
                if dist[k] <= thr:
                    used[k] = True
                    tp = 1
            allsc.append(sc[j])
            alltp.append(tp)
    if not allsc:
        return 0.0
    o = np.argsort(-np.asarray(allsc))
    tp = np.asarray(alltp)[o]
    ctp = np.cumsum(tp)
    rec = ctp / n_gt
    prec = ctp / np.arange(1, len(tp) + 1)
    prec = np.maximum.accumulate(prec[::-1])[::-1]
    pts = np.linspace(0, 1, 101)
    vals = [prec[rec >= r].max() if (rec >= r).any() else 0.0 for r in pts]
    return float(np.mean(vals))


def detection(probes: list[dict], convention: str) -> dict:
    out = {}
    for name, labels, cls in (("vehicle", VEHICLE, 0), ("pedestrian", PEDESTRIAN, 1)):
        frames = []
        for p in probes:
            for i in range(len(p["t"])):
                if i not in p["dets"]:
                    continue
                g, gc = gt_in_sensor(p, i)
                d = p["dets"][i]
                m = np.isin(d["labels"].astype(int), list(labels))
                dxy = det_in_sensor(d, convention)[m]
                keep = np.hypot(*dxy.T) <= RANGE if len(dxy) else np.zeros(0, bool)
                frames.append((g[gc == cls], dxy[keep], d["scores"][m][keep]))
        support=sum(len(g) for g,_,_ in frames)
        out[name+'_gt_count']=support
        out[name] = float(np.mean([average_precision(frames, t) for t in THRESH])) if support else float("nan")
    out["mAP"] = float(np.mean([out["vehicle"], out["pedestrian"]]))
    out["frames"] = sum(len(p["dets"]) for p in probes)
    return out


def logged_future(p: dict, i: int, dt: float = 0.5, n: int = 6) -> np.ndarray | None:
    t = p["t"]
    if t[i] + n * dt > t[-1] + 1e-6:
        return None
    x, y, yaw = p["ego"][i][:3]
    c, s = math.cos(yaw), math.sin(yaw)
    fut = []
    for k in range(1, n + 1):
        j = int(np.argmin(np.abs(t - (t[i] + k * dt))))
        dx, dy = p["ego"][j][0] - x, p["ego"][j][1] - y
        fut.append([c * dx + s * dy, -s * dx + c * dy])
    return np.asarray(fut)


def plan_gap(a: dict, b: dict) -> dict:
    n = min(len(a["t"]), len(b["t"]))
    d = np.hypot(*(a["plan"][:n] - b["plan"][:n]).transpose(2, 0, 1))      # (n, 6)
    return {"ade": float(d.mean()), "fde": float(d[:, -1].mean()), "steps": n}


def l2_to_log(p: dict) -> float:
    errs = [np.hypot(*(p["plan"][i] - f).T).mean() for i in range(len(p["t"]))
            if (f := logged_future(p, i)) is not None]
    return float(np.mean(errs)) if errs else float("nan")


def key(p: dict) -> tuple:
    m = p["meta"]
    return (m["agent"], m["source"], m["refine"], float(m["lateral"]), float(m["yaw_deg"]))


def open_loop_collision_rate(p: dict) -> float | None:
    from ..geometry.boxes import Box2D,overlap_ratio
    dimensions=p['meta'].get('ego_dimensions',[4.084,1.73]);outcomes=[]
    for i,t0 in enumerate(p['t']):
        if t0+3.0>p['t'][-1]+1e-6:continue
        x,y,yaw=p['ego'][i,:3];c,s=math.cos(yaw),math.sin(yaw)
        plan=p['plan'][i];directions=np.diff(np.vstack([np.zeros((1,2)),plan]),axis=0)
        collide=False
        for k,point in enumerate(plan):
            j=int(np.argmin(np.abs(p['t']-(t0+(k+1)*.5))))
            heading=yaw+math.atan2(directions[k,1],directions[k,0])
            ego=Box2D(x+c*point[0]-s*point[1],y+s*point[0]+c*point[1],heading,*dimensions)
            for other in p['agents'][j]:
                if np.isfinite(other[0]) and overlap_ratio(ego,Box2D(*other[:5]))>0:
                    collide=True;break
            if collide:break
        outcomes.append(collide)
    return float(np.mean(outcomes)) if outcomes else None


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("roots", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument('--expected-probes',type=int)
    ap.add_argument("--convention", choices=["rf", "fl"], default="rf",
                    help='Physical detection axes fixed before AP evaluation (UniAD/VAD: right-forward)')
    a = ap.parse_args(argv)
    probes = [load(f.parent) for r in a.roots for f in Path(r).rglob("probe.json")]
    groups = defaultdict(list)
    for p in probes:
        groups[key(p)].append(p)
    res = {"conventions": {}, "detection": [], "plans": [], "open_loop":[], "n_probes": len(probes),
           'coordinate_convention':a.convention,
           'complete':all(p['meta'].get('complete') is True for p in probes) and bool(probes)}
    if a.expected_probes is not None and len(probes)!=a.expected_probes:
        res['complete']=False
    agents = sorted({k[0] for k in groups})
    conv = {}
    for ag in agents:
        if a.convention != "auto":
            conv[ag] = a.convention
            continue
        ref = [p for k, ps in groups.items() if k[0] == ag and k[3] == 0 and k[4] == 0 for p in ps if p["dets"]]
        if not ref:
            continue
        scores = {c: detection(ref, c)["mAP"] for c in ("rf", "fl")}
        conv[ag] = max(scores, key=scores.get)
        res["conventions"][ag] = scores
    for k, ps in sorted(groups.items()):
        row = dict(zip(("agent", "source", "refine", "lateral", "yaw_deg"), k), scenes=len(ps))
        if k[0] in conv and any(p["dets"] for p in ps):
            row.update(detection(ps, conv[k[0]]))
        if k[3] == 0 and k[4] == 0:
            row["l2_to_log"] = float(np.nanmean([l2_to_log(p) for p in ps]))
            collision=[open_loop_collision_rate(p) for p in ps]
            collision=[v for v in collision if v is not None]
            res['open_loop'].append({'agent':k[0],'source':k[1],'refine':k[2],
                                     'scenes':len(collision),'planned_box_collision_rate':float(np.mean(collision)) if collision else None,
                                     'l2_to_log':row['l2_to_log']})
        res["detection"].append(row)
    # plan agreement with the real-image probe of the same scene and planner
    real = {(p["meta"]["agent"], p["meta"]["scene"]): p for p in probes if p["meta"]["source"] == "real"}
    for k, ps in sorted(groups.items()):
        if k[1] == "real" or k[3] != 0 or k[4] != 0:
            continue
        gaps = [plan_gap(p, real[(k[0], p["meta"]["scene"])]) for p in ps if (k[0], p["meta"]["scene"]) in real]
        if gaps:
            res["plans"].append({"agent": k[0], "source": k[1], "refine": k[2], "scenes": len(gaps),
                                 "ade_vs_real": float(np.mean([g["ade"] for g in gaps])),
                                 "fde_vs_real": float(np.mean([g["fde"] for g in gaps]))})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    for r in res["detection"]:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    for r in res["plans"]:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    if not res['complete']:raise SystemExit('Probe matrix is incomplete')


if __name__ == "__main__":
    main()
