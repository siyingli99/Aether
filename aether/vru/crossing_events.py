"""Road-entry decisions of real pedestrians (nuScenes), for fitting and validating the
gap-acceptance (crossing-initiation) model.

    python -m aether.vru.crossing_events --root ~/Projects/Datasets/NuScenes --vru data/vru/nuscenes_vru.npz \
        --out data/vru/crossing_samples.npz

For every pedestrian track that is outside the drivable area and later enters
it (and reaches >= 2.5 m into it), every 2-Hz keyframe in the 12 s before the
entry while the pedestrian is within 4 m of the drivable area is a decision
sample.  Label: the entry happens before the next keyframe.  Features are
measured at the sample time only (no future information):

* ``gap``: smallest time-to-arrival (s, capped at 12) of any moving vehicle
  (all annotated vehicles and the ego) at the pedestrian's entry point,
  vehicles whose heading ray passes within 2 m of the point, < 60 m ahead;
* ``gap_dist``: that vehicle's distance; ``veh_speed``; ``veh_decel`` (m/s^2,
  >0 = braking, from the previous keyframe);
* ``ped_speed``, ``dist_curb`` (m to the drivable area), ``waited`` (s spent
  below 0.3 m/s near the curb so far), ``crosswalk`` (entry point on a
  pedestrian crossing polygon).

The crossing direction used for the entry point is the pedestrian's position
at entry -- known only for pedestrians who do enter; this conditions the data
on eventual crossing, which is stated as a limitation.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

import numpy as np


def _yaw(q):
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--vru", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--version", default="v1.0-trainval")
    a = ap.parse_args(argv)
    from nuscenes.map_expansion.map_api import NuScenesMap
    from shapely.geometry import Point
    from shapely.strtree import STRtree
    root = Path(a.root).expanduser()
    tab = lambda n: json.loads((root / a.version / f"{n}.json").read_text())
    cat = {c["token"]: c["name"] for c in tab("category")}
    inst = {i["token"]: cat[i["category_token"]] for i in tab("instance")}
    samples = {s["token"]: s for s in tab("sample")}
    scenes = {s["token"]: s for s in tab("scene")}
    logs = {l["token"]: l for l in tab("log")}
    # vehicle keyframe states per scene
    veh = defaultdict(lambda: defaultdict(list))        # scene -> instance -> [(t, x, y, yaw)]
    for ann in tab("sample_annotation"):
        c = inst[ann["instance_token"]]
        if not c.startswith("vehicle.") or c in ("vehicle.bicycle", "vehicle.motorcycle"):
            continue
        s = samples[ann["sample_token"]]
        veh[s["scene_token"]][ann["instance_token"]].append(
            (s["timestamp"] * 1e-6, ann["translation"][0], ann["translation"][1], _yaw(ann["rotation"])))
    print("vehicles loaded", flush=True)
    name2tok = {s["name"]: t for t, s in scenes.items()}
    d = np.load(a.vru, allow_pickle=True)
    ego = dict(zip(d["ego_names"], d["ego"]))
    split = dict(zip(d["ego_names"], d["split"]))
    maps = {}
    out = defaultdict(list)
    by_scene = defaultdict(list)
    for i, (sc, c) in enumerate(zip(d["scene"], d["cls"])):
        if c == "pedestrian":
            by_scene[sc].append(i)
    n_cross = 0
    for sc, idx in by_scene.items():
        st = name2tok[sc]
        loc = logs[scenes[st]["log_token"]]["location"]
        if loc not in maps:
            m = NuScenesMap(dataroot=str(root), map_name=loc)
            drv = [m.extract_polygon(r["polygon_token"]) for r in m.drivable_area for _ in [0]] if False else []
            polys = []
            for r in m.drivable_area:
                for pt in r["polygon_tokens"]:
                    polys.append(m.extract_polygon(pt))
            cw = [m.extract_polygon(r["polygon_token"]) for r in m.ped_crossing]
            maps[loc] = (STRtree(polys), polys, STRtree(cw), cw)
        tree, polys, cwtree, cws = maps[loc]

        def in_drv(x, y):
            p = Point(x, y)
            return any(polys[k].contains(p) for k in tree.query(p))

        def dist_drv(x, y):
            p = Point(x, y)
            near = tree.query(p.buffer(6.0))
            return min((polys[k].exterior.distance(p) if not polys[k].contains(p) else 0.0 for k in near),
                       default=99.0)

        def on_cw(x, y):
            p = Point(x, y)
            return any(cws[k].contains(p) for k in cwtree.query(p))

        # vehicle tracks -> arrays
        vt = []
        for rows in veh[st].values():
            r = np.array(sorted(rows))
            vt.append(r)
        e = ego[sc]
        vt.append(e[:, :4])                            # ego as a vehicle
        for i in idx:
            t, xy = d["t"][i], d["xy"][i]
            if len(t) < 4:
                continue
            ins = np.array([in_drv(x, y) for x, y in xy])
            # entry: first keyframe inside after >= 1 outside; reaches >= 2.5 m from the boundary inside
            ent = None
            for k in range(1, len(t)):
                if ins[k] and not ins[:k].all() and not ins[k - 1]:
                    ent = k
                    break
            if ent is None:
                continue
            # depth into the road after entry (distance to boundary while inside)
            depth = 0.0
            for k in range(ent, len(t)):
                if not ins[k]:
                    break
                p = Point(*xy[k])
                depth = max(depth, min((polys[q].exterior.distance(p) for q in tree.query(p.buffer(1.0))), default=0))
            if depth < 2.5:
                continue
            n_cross += 1
            pe = xy[ent]
            waited = 0.0
            for k in range(max(0, ent - 25), ent):
                if t[ent] - t[k] > 12.0 or ins[k]:
                    continue
                dc = dist_drv(*xy[k])
                if dc > 4.0:
                    continue
                v = np.linalg.norm(xy[min(k + 1, len(t) - 1)] - xy[max(k - 1, 0)]) / max(
                    t[min(k + 1, len(t) - 1)] - t[max(k - 1, 0)], 1e-3)
                # gap at the entry point
                gap, gdist, gspd, gdec = 12.0, 99.0, 0.0, 0.0
                for r in vt:
                    j = np.searchsorted(r[:, 0], t[k])
                    if j >= len(r) or abs(r[j, 0] - t[k]) > 0.3 or j == 0:
                        continue
                    dtv = r[j, 0] - r[j - 1, 0]
                    vv = np.hypot(*(r[j, 1:3] - r[j - 1, 1:3])) / max(dtv, 1e-3)
                    if vv < 1.0:
                        continue
                    hd = math.atan2(r[j, 2] - r[j - 1, 2], r[j, 1] - r[j - 1, 1])
                    rel = pe - r[j, 1:3]
                    ahead = rel[0] * math.cos(hd) + rel[1] * math.sin(hd)
                    lat = -rel[0] * math.sin(hd) + rel[1] * math.cos(hd)
                    if ahead < 0 or ahead > 60 or abs(lat) > 2.0:
                        continue
                    tta = ahead / vv
                    if tta < gap:
                        dec = 0.0
                        if j >= 2:
                            v0 = np.hypot(*(r[j - 1, 1:3] - r[j - 2, 1:3])) / max(r[j - 1, 0] - r[j - 2, 0], 1e-3)
                            dec = (v0 - vv) / max(dtv, 1e-3)
                        gap, gdist, gspd, gdec = tta, ahead, vv, dec
                if v < 0.3:
                    waited += 0.5
                lab = int(t[ent] - t[k] <= 0.55)
                out["scene"].append(sc)
                out["track"].append(i)
                out["label"].append(lab)
                out["gap"].append(gap)
                out["gap_dist"].append(gdist)
                out["veh_speed"].append(gspd)
                out["veh_decel"].append(gdec)
                out["ped_speed"].append(v)
                out["dist_curb"].append(dc)
                out["waited"].append(waited)
                out["crosswalk"].append(int(on_cw(*pe)))
                out["split"].append(split[sc])
                out["t_to_entry"].append(t[ent] - t[k])
    np.savez_compressed(a.out, **{k: np.array(v) for k, v in out.items()})
    lab = np.array(out["label"])
    print(f"crossings {n_cross}, samples {len(lab)}, entries {lab.sum()}", flush=True)


if __name__ == "__main__":
    main()
