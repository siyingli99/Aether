"""Write a crossing-pedestrian scenario on top of an existing one.

    python -m aether.tools.make_ped_scenario configs/scenarios/nuscenes-0654-replay.yaml \
        --at 45 --ttc 2.5 --asset data/assets/pedestrians/nuscenes-0383_00 \
        --out configs/scenarios/generated/0654-ped-ttc2.5.yaml

The pedestrian crosses the logged route ``--at`` metres from the start,
perpendicular to it, from ``--from-side`` (right/left) over ``2*--half-width``
metres, and starts walking when the ego is ``--ttc`` seconds (or
``--distance`` metres) from the crossing point.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import yaml


def crossing_path(xy: np.ndarray, at: float, half_width: float, from_side: str) -> tuple[list, list]:
    seg = np.diff(xy, axis=0)
    cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(seg, axis=1))])
    at = float(np.clip(at, 0.0, cum[-1]))
    i = int(np.clip(np.searchsorted(cum, at, side="right") - 1, 0, len(seg) - 1))
    t = (at - cum[i]) / max(cum[i + 1] - cum[i], 1e-9)
    p = xy[i] + t * seg[i]
    h = math.atan2(seg[i, 1], seg[i, 0])
    left = np.array([-math.sin(h), math.cos(h)])
    sign = -1.0 if from_side == "right" else 1.0
    a, b = p + sign * half_width * left, p - sign * half_width * left
    return [[round(float(v), 3) for v in a], [round(float(v), 3) for v in b]], [round(float(v), 3) for v in p]


def arrival_timing_preflight(xy, times, initial_speed, max_arrival_ttc, walk_seconds,
                             horizon, minimum_at=35., guard_seconds=.25):
    """Place a common TTC grid with sufficient initial approach, without scores.

    The nominal margin is an initial constant-speed design constraint. Planner
    reactions can still prevent exposure, and are retained as actual outcomes.
    """
    xy,times=np.asarray(xy,float),np.asarray(times,float)
    arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]
    end=min(float(horizon),float(times[-1]))
    available=float(np.interp(end,times,arc))
    required=max(float(minimum_at),float(initial_speed)*(max_arrival_ttc+walk_seconds+guard_seconds))
    feasible=initial_speed>=.5 and required<=available
    return dict(feasible=bool(feasible),selected_at_m=float(required),available_route_m=available,
                initial_speed_mps=float(initial_speed),max_arrival_ttc_s=float(max_arrival_ttc),
                pedestrian_to_conflict_s=float(walk_seconds),horizon_s=end,
                expected_initial_margin_s=float(required/max(initial_speed,.1)-walk_seconds),
                reason='supported' if feasible else ('stationary_or_slow_initial_ego' if initial_speed<.5 else 'insufficient_recorded_approach'),
                rule='Earliest route position satisfying the complete TTC grid plus one simulation-step guard; no planner scores')


def main(argv=None) -> None:
    from aether.config import load_scenario
    from aether.scene.bundle import SceneBundle
    from aether.scene.geometry import logged_track

    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("base", help="scenario YAML to extend")
    p.add_argument("--at", type=float, default=40.0, help="metres along the logged route")
    p.add_argument("--half-width", type=float, default=6.0)
    p.add_argument("--from-side", choices=["right", "left"], default="right")
    p.add_argument("--speed", type=float, default=1.4)
    p.add_argument("--ttc", type=float, default=None, help="start when the ego is this many s away")
    p.add_argument("--arrival-ttc", type=float, default=None,
                   help="reach the conflict point when the ego is this many s away")
    p.add_argument("--distance", type=float, default=None)
    p.add_argument("--asset", action="append", required=True)
    p.add_argument("--motion", default="procedural")
    p.add_argument("--vehicle", default=None, help="bike asset the walker rides (a cyclist)")
    p.add_argument("--steps", type=int, default=None, help="sim.max_steps override")
    p.add_argument("--out", required=True)
    p.add_argument("--model", choices=["scripted", "aether"], default="scripted",
                   help="aether: aether.vru agent (kerb wait, start-up lag and riding dynamics included in "
                        "arrival_ttc), started by the same trigger; scripted: AETHER v2 walker")
    p.add_argument("--gait-db", default="data/vru/gaitdb_cmu_v4.npz")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument('--auto-approach-ttc',type=float,default=None,
                   help='Common maximum TTC; require a feasible recorded approach instead of an initially late trigger')
    a = p.parse_args(argv)

    base = load_scenario(a.base)
    bundle=SceneBundle.load(base.scene)
    track = logged_track(bundle)
    xy=np.column_stack([track.x, track.y]);preflight=None
    if a.auto_approach_ttc is not None:
        from aether.vehicle.profile import load_profile
        import json
        profile=load_profile(bundle.vehicle if base.ego.vehicle=='auto' else base.ego.vehicle)
        # Conflict points and ego-state TTC refer to the vehicle box centre.
        xy+=profile.center_offset*np.column_stack([np.cos(track.yaw),np.sin(track.yaw)])
        speed=float(track.speed()[0]) if base.ego.speed=='logged' else float(base.ego.speed)
        preflight=arrival_timing_preflight(xy,track.t,speed,a.auto_approach_ttc,a.half_width/a.speed+(3.5 if a.vehicle else 1.5),  # +start-up / kerb hold; same placement for both models
            
            (a.steps or base.sim.max_steps)*base.sim.dt,a.at,base.sim.dt)
        inventory=Path(a.out).with_suffix('.preflight.json');inventory.parent.mkdir(parents=True,exist_ok=True)
        inventory.write_text(json.dumps(preflight,indent=2))
        if not preflight['feasible']:
            raise ValueError(f'Cannot realize the requested TTC grid in this recording: {preflight}')
        a.at=preflight['selected_at_m']
    path, conflict = crossing_path(xy, a.at, a.half_width, a.from_side)
    if a.arrival_ttc is not None:
        trigger = {"arrival_ttc": a.arrival_ttc}
    elif a.ttc is not None:
        trigger = {"ttc": a.ttc}
    else:
        trigger = {"distance": a.distance} if a.distance else None
    walker = {"id": "crossing", "asset": 0, "path": path, "speed": a.speed, "conflict": conflict,
              **({"vehicle": 0} if a.vehicle else {}),
              **({"trigger": trigger} if trigger else {"start": 0.0})}
    if a.model == "aether":
        if a.vehicle:   # riders approach on the cross street and hold at the kerb until the trigger
            far = np.asarray(path[0], float); near = np.asarray(path[1], float)
            u = (far - near) / max(np.linalg.norm(far - near), 1e-9)
            # start at rest 8 m from the route (3.5 m before the kerb) and hold at the kerb until the
            # trigger; starting further out made the approach, not the trigger, set the timing
            walker["path"] = [[round(float(v), 3) for v in np.asarray(conflict) + 8.0 * u],
                              [round(float(v), 3) for v in np.asarray(conflict) - 12.0 * u]]
            walker["start_moving"] = False
        walker.update(kerb=[-4.5, 4.5], seed=a.seed)
        walker.pop("conflict")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rel = Path(a.base).resolve()
    doc = {"extends": str(rel),
           "name": out.stem,
           "description": f"{'cyclist' if a.vehicle else 'pedestrian'} crossing at {a.at:.0f} m from the {a.from_side}, trigger {trigger}",
           "pedestrians": {"assets": a.asset, "motion": a.motion, "walkers": [walker],
               **({"vehicles": [a.vehicle]} if a.vehicle else {}),
               **({"model": "aether", "gait_db": a.gait_db} if a.model == "aether" else {})},
           "termination": {"at_fault_only": True}}
    if preflight is not None and a.model == "scripted":
        doc['pedestrians'].update(trigger_interpolation=True,trigger_metric='route')
    if a.steps:
        doc["sim"] = {"max_steps": a.steps}
    out.write_text(yaml.safe_dump(doc, sort_keys=False))
    print(f"wrote {out}: path {path}, conflict {conflict}")


if __name__ == "__main__":
    main()
