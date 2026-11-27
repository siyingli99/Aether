"""Extract vulnerable-road-user (VRU) tracks and ego trajectories from nuScenes.

    python -m aether.vru.nuscenes_vru --root ~/Projects/Datasets/NuScenes --out data/vru/nuscenes_vru.npz

Output (one npz, object arrays): per track the scene, class (pedestrian /
bicycle / motorcycle, riders only for two-wheelers), keyframe times (s),
world xy, box yaw, size and per-frame attributes; per scene the ego
keyframe xy / yaw / speed and the split (official train / val).
The annotations are 2 Hz keyframes; nothing is interpolated here.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

import numpy as np


def _yaw(q) -> float:
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def _load(root: Path, name: str):
    return json.loads((root / f"{name}.json").read_text())


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--version", default="v1.0-trainval")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    root = Path(a.root).expanduser() / a.version
    cat = {c["token"]: c["name"] for c in _load(root, "category")}
    attr = {c["token"]: c["name"] for c in _load(root, "attribute")}
    inst = {i["token"]: cat[i["category_token"]] for i in _load(root, "instance")}
    scenes = {s["token"]: s for s in _load(root, "scene")}
    logs = {l["token"]: l for l in _load(root, "log")}
    samples = {s["token"]: s for s in _load(root, "sample")}
    print("tables loaded", flush=True)
    # ego pose at each keyframe (LIDAR_TOP keyframe sample_data)
    sensors = {s["token"]: s["channel"] for s in _load(root, "sensor")}
    calib = {c["token"]: sensors[c["sensor_token"]] for c in _load(root, "calibrated_sensor")}
    ego_tok = {}
    for sd in _load(root, "sample_data"):
        if sd["is_key_frame"] and calib[sd["calibrated_sensor_token"]] == "LIDAR_TOP":
            ego_tok[sd["sample_token"]] = sd["ego_pose_token"]
    poses = {p["token"]: p for p in _load(root, "ego_pose")}
    print("ego loaded", flush=True)
    try:
        from nuscenes.utils.splits import val as VAL
    except Exception:
        VAL = None
    keep = {"human.pedestrian.adult": "pedestrian", "human.pedestrian.child": "pedestrian",
            "human.pedestrian.construction_worker": "pedestrian", "human.pedestrian.police_officer": "pedestrian",
            "vehicle.bicycle": "bicycle", "vehicle.motorcycle": "motorcycle"}
    tracks = defaultdict(list)
    for ann in _load(root, "sample_annotation"):
        c = inst[ann["instance_token"]]
        if c not in keep:
            continue
        tracks[ann["instance_token"]].append(ann)
    print("annotations", len(tracks), flush=True)
    out = defaultdict(list)
    for tok, anns in tracks.items():
        anns.sort(key=lambda r: samples[r["sample_token"]]["timestamp"])
        cls = keep[inst[tok]]
        names = [[attr[t] for t in r["attribute_tokens"]] for r in anns]
        if cls != "pedestrian":
            rider = ["with_rider" in " ".join(n) for n in names]
            if sum(rider) < 0.5 * len(rider):
                continue                              # parked / unridden two-wheeler
        sc = samples[anns[0]["sample_token"]]["scene_token"]
        out["scene"].append(scenes[sc]["name"])
        out["cls"].append(cls)
        out["t"].append(np.array([samples[r["sample_token"]]["timestamp"] for r in anns]) * 1e-6)
        out["xy"].append(np.array([r["translation"][:2] for r in anns]))
        out["z"].append(np.array([r["translation"][2] for r in anns]))
        out["yaw"].append(np.array([_yaw(r["rotation"]) for r in anns]))
        out["size"].append(np.array(anns[0]["size"]))
        out["attr"].append(np.array(["|".join(n) for n in names]))
        out["nlidar"].append(np.array([r["num_lidar_pts"] for r in anns]))
    ego = {}
    for st, s in scenes.items():
        tok, rows = s["first_sample_token"], []
        while tok:
            smp = samples[tok]
            p = poses[ego_tok[tok]]
            rows.append([smp["timestamp"] * 1e-6, *p["translation"][:2], _yaw(p["rotation"])])
            tok = smp["next"]
        rows = np.array(rows)
        v = np.r_[np.hypot(*np.diff(rows[:, 1:3], axis=0).T) / np.diff(rows[:, 0]), np.nan]
        v[-1] = v[-2]
        ego[s["name"]] = np.column_stack([rows, v])
    names = sorted(ego)
    split = ["val" if (VAL is not None and n in VAL) else ("train" if VAL is not None else
             ("val" if int(n.split("-")[1]) % 6 == 0 else "train")) for n in names]
    loc = {s["name"]: logs[s["log_token"]]["location"] for s in scenes.values()}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    obj = lambda x: np.array(x, dtype=object)
    np.savez_compressed(a.out, **{k: obj(v) for k, v in out.items()},
                        ego_names=np.array(names), ego=obj([ego[n] for n in names]),
                        split=np.array(split), location=np.array([loc[n] for n in names]),
                        split_source=np.array("devkit" if VAL is not None else "hash"))
    from collections import Counter
    print("tracks", Counter(out["cls"]), "scenes", len(names), Counter(split))


if __name__ == "__main__":
    main()
