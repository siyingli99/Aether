"""E9-C: online interaction -- counterfactual ego interventions and negative controls.

    python -m aether.vru.bench_interaction --out outputs/vru_bench/interaction.json

Pre-declared design (no tuning on these outcomes):
  layouts: pedestrian crossings 30 / 45 / 60 m ahead of the ego, from the right and the left
           (6), cyclist crossings 40 / 60 m (2); kerbs at +-4.5 m from the ego lane centre.
  ego interventions (same VRU initial state, asset and seed): const 8 m/s, const 12 m/s,
           early yield (brake from 35 m before the crossing), late brake (2.5 m/s^2 from 15 m),
           accelerate (+1 m/s^2).
  negative controls: no ego; ego on a parallel road 40 m away; ego driving away from the
           crossing; ego parked 80 m before it.  A VRU must behave identically in all of them.
  seeds: 10 per cell.
Methods: ours (aether.vru), scripted (AETHER v2 walker, ttc trigger 4 s), social force
(scheduled start), social force + sampling velocity-obstacle avoidance (PADSIM's IDMG: SFM + ORCA).
Outcomes: collision, minimum distance, VRU road-entry time, who passes first, PET,
entries into gaps < 2 s, determinism (re-run identical), negative-control deviation.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path as FsPath

import numpy as np

from .agent import PedestrianAgent, ScriptedPedestrian, SocialForcePedestrian
from .behavior import Path
from .rider import RiderAgent
from .sim2d import Ego, EgoPolicy, crossing_start, run

KERB = 4.5
LANE_Y = -1.75


def layouts():
    out = []
    for xc in (30.0, 45.0, 60.0):
        for side in (-1, 1):
            # pedestrian walks up to the kerb from the sidewalk and crosses the whole road
            path = [[xc - 3 * side * 0, side * -12.0], [xc, side * -7.0], [xc, side * 7.0], [xc + 1.0, side * 12.0]]
            out.append(dict(kind="ped", xc=xc, side=side, path=path))
    for xc in (40.0, 60.0):
        path = [[xc, -40.0], [xc, -8.0], [xc, 8.0], [xc, 40.0]]
        out.append(dict(kind="bike", xc=xc, side=-1, path=path))
    return out


EGO = {
    "const10": EgoPolicy("const", v0=10.0),
    "const8": EgoPolicy("const", v0=8.0),
    "const12": EgoPolicy("const", v0=12.0),
    "yield": EgoPolicy("yield", v0=10.0, brake_at=35.0),
    "late_brake": EgoPolicy("late_brake", v0=10.0, brake_at=15.0, decel=2.5),
    "accelerate": EgoPolicy("accelerate", v0=10.0, accel=1.0, v_max=16.0),
}
CONTROLS = ("no_ego", "parallel_road", "driving_away", "parked_far")


def kerb_arcs(path: Path):
    s = np.arange(0, path.length, 0.05)
    ys = np.array([path.point(x)[1] for x in s])
    inside = np.abs(ys) < KERB
    idx = np.where(inside)[0]
    return float(s[idx[0]]), float(s[idx[-1]])


def make_agent(method, lay, seed):
    path = Path(lay["path"])
    s_in, s_out = kerb_arcs(path)
    if lay["kind"] == "bike":
        return RiderAgent("v", path, s_in, s_out, seed=seed, start_moving=True), path, s_in
    if method == "ours":
        return PedestrianAgent("v", path, s_in, s_out, seed=seed), path, s_in
    if method == "scripted":
        conflict_s = path.project([lay["xc"], LANE_Y])[0]
        return ScriptedPedestrian("v", path, speed=1.3, trigger={"ttc": 4.0}, conflict_s=conflict_s), path, s_in
    if method in ("social_force", "sfm_orca"):
        rng = np.random.default_rng(seed)
        return SocialForcePedestrian("v", path, speed=1.3, start_time=float(rng.uniform(0.0, 2.0)),
                                     orca=method == "sfm_orca"), path, s_in
    raise ValueError(method)


def ego_for(cond, lay):
    route = Path([[-60.0, LANE_Y], [200.0, LANE_Y]])
    conflict_s = route.project([lay["xc"], LANE_Y])[0]
    if cond in EGO:
        pol = EGO[cond]
        return Ego(route, EgoPolicy(**vars(pol)), conflict_s), route
    if cond == "parallel_road":
        r = Path([[-60.0, LANE_Y - 40.0], [200.0, LANE_Y - 40.0]])
        return Ego(r, EgoPolicy("const", v0=10.0), r.project([lay["xc"], LANE_Y - 40])[0]), r
    if cond == "driving_away":
        r = Path([[lay["xc"] + 15.0, LANE_Y], [400.0, LANE_Y]])
        return Ego(r, EgoPolicy("const", v0=10.0), 0.0), r
    if cond == "parked_far":
        r = Path([[lay["xc"] - 80.0, LANE_Y], [400.0, LANE_Y]])
        e = Ego(r, EgoPolicy("stop", v0=0.0, decel=1.0), 1e9)
        return e, r
    return None, None


def episode(method, lay, cond, seed, T=16.0):
    agent, path, s_in = make_agent(method, lay, seed)
    ego, route = ego_for(cond, lay)
    if ego is None:                                     # no ego: a dummy far away, never perceived
        r = Path([[-5000.0, -5000.0], [-4999.0, -5000.0]])
        ego = Ego(r, EgoPolicy("stop", v0=0.0), 1e9)
    ep = run(ego, [agent], T=T)
    tr = np.array([row[:4] for row in ep.vru["v"]], float)
    start = crossing_start(ep.vru["v"], ep.t, path, s_in)
    # ego arrival at the crossing line and VRU clearing of the ego lane
    xs = np.array([e[0] for e in ep.ego])
    t_ego = next((t for t, x in zip(ep.t, xs) if x >= lay["xc"] - 2.3), None) if cond in EGO else None
    lane = [t for t, row in zip(ep.t, ep.vru["v"]) if abs(row[1] - LANE_Y) < 1.5 and abs(row[0] - lay["xc"]) < 3]
    first = None
    if t_ego is not None and lane:
        first = "vru" if lane[-1] < t_ego else "ego"
    dmin = float(min(math.hypot(e[0] - r[0], e[1] - r[1]) for e, r in zip(ep.ego, ep.vru["v"])))
    gaps = [d["gap"] for d in getattr(getattr(agent, "beh", None), "decisions", []) if d.get("accept")]
    return dict(collision=ep.collision is not None, start=start, first=first, dmin=dmin, trace=tr,
                pet=(None if (t_ego is None or not lane) else (t_ego - lane[-1] if lane[-1] < t_ego else lane[0] - t_ego)),
                accepted_gap=gaps[0] if gaps else None)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, default=10)
    a = ap.parse_args(argv)
    res = {"cells": [], "summary": {}}
    methods = ("ours", "scripted", "social_force", "sfm_orca")
    for lay in layouts():
        for method in methods if lay["kind"] == "ped" else ("ours",):
            for seed in range(a.seeds):
                outs = {c: episode(method, lay, c, seed) for c in (*EGO, *CONTROLS)}
                rerun = episode(method, lay, "const10", seed)
                det = float(np.abs(rerun["trace"] - outs["const10"]["trace"]).max())
                base = outs["no_ego"]["trace"]
                neg = {c: float(np.abs(outs[c]["trace"] - base).max()) for c in CONTROLS[1:]}
                row = dict(kind=lay["kind"], xc=lay["xc"], side=lay["side"], method=method, seed=seed,
                           determinism_max_dev=det, negative_control_max_dev=neg)
                for c, o in outs.items():
                    row[c] = {k: v for k, v in o.items() if k != "trace"}
                res["cells"].append(row)
    # summaries
    for kind in ("ped", "bike"):
        for method in methods:
            rows = [r for r in res["cells"] if r["method"] == method and r["kind"] == kind]
            if not rows:
                continue
            S = {}
            for c in EGO:
                st = [r[c]["start"] for r in rows if r[c]["start"] is not None]
                S[c] = dict(collision_rate=float(np.mean([r[c]["collision"] for r in rows])),
                            vru_first=float(np.mean([r[c]["first"] == "vru" for r in rows if r[c]["first"]])) if any(r[c]["first"] for r in rows) else None,
                            start_mean=float(np.mean(st)) if st else None,
                            min_dist_mean=float(np.mean([r[c]["dmin"] for r in rows])),
                            short_gap_entries=int(sum(1 for r in rows if r[c]["accepted_gap"] is not None and r[c]["accepted_gap"] < 2.0)))
            # paired response validity: yielding ego -> VRU enters no later than with a constant ego
            pairs = [(r["yield"]["start"], r["const10"]["start"]) for r in rows if r["yield"]["start"] is not None]
            S["paired_yield_le_const"] = float(np.mean([y <= (c if c is not None else 1e9) + 1e-6 for y, c in pairs])) if pairs else None
            S["paired_yield_strictly_earlier"] = float(np.mean([c is None or y < c - 0.05 for y, c in pairs])) if pairs else None
            pairs = [(r["accelerate"]["first"], r["yield"]["first"]) for r in rows]
            S["vru_first_yield"] = float(np.mean([p[1] in ("vru", None) for p in pairs]))
            S["vru_first_accelerate"] = float(np.mean([p[0] == "vru" for p in pairs]))
            S["determinism_max_dev"] = float(max(r["determinism_max_dev"] for r in rows))
            S["negative_control_max_dev"] = {c: float(max(r["negative_control_max_dev"][c] for r in rows)) for c in CONTROLS[1:]}
            S["responds_to_ego"] = float(np.mean([np.std([r[c]["start"] if r[c]["start"] is not None else 99 for c in EGO]) > 0.05 for r in rows]))
            res["summary"][f"{kind}:{method}"] = S
    FsPath(a.out).parent.mkdir(parents=True, exist_ok=True)
    FsPath(a.out).write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res["summary"], indent=1, default=float))


if __name__ == "__main__":
    main()
