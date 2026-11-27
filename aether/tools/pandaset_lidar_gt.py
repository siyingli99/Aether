"""Correct Pandar64 sweeps of a PandaSet sequence in the DriveStudio world frame.

    python -m aether.tools.pandaset_lidar_gt 120 \
        --raw ~/Projects/Datasets/PandaSet/raw --processed data/pandaset/processed

PandaSet's published LiDAR poses are not the sensor poses (NeuRAD / SplatAD
recompute them from the front-camera pose and the camera extrinsics; the
pose origin sits near the ground, ~2 m below the Pandar64).  DriveStudio's
preprocessing uses those poses as the ray origin, so every LiDAR ray in a
DriveStudio PandaSet scene starts from the wrong point.  This tool writes,
per frame, ``lidar_gt/NNN.npz`` next to the processed scene with

* ``pose``: sensor-to-world (4x4) in the DriveStudio world frame
  (``inv(ego_pose[0]) @ l2w``, the same frame as the camera Gaussians),
* ``points``: (N, 3) returns in the sensor frame (Pandar64 only),
* ``intensity`` (N,) in [0, 1], ``time`` (N,) seconds relative to the sweep
  pose time, ``channel`` (N,) laser index from the Pandar64 elevation table,
* ``velocity`` (3,) sensor velocity in the world frame (rolling shutter).

The same conventions as the NeuRAD/SplatAD PandaSet loader, so all methods are
supervised and evaluated on identical rays.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

# Pandar64 laser elevations (deg), channel 0 = top; as in neurad-studio
PANDAR64_ELEVATIONS = [
    14.882, 11.032, 8.059, 5.057, 3.04, 2.028, 1.86, 1.688, 1.522, 1.351, 1.184, 1.013, 0.846, 0.675, 0.508,
    0.337, 0.169, 0.0, -0.169, -0.337, -0.508, -0.675, -0.846, -1.013, -1.184, -1.351, -1.522, -1.688, -1.86,
    -2.028, -2.198, -2.365, -2.536, -2.7, -2.873, -3.04, -3.21, -3.375, -3.548, -3.712, -3.884, -4.05, -4.221,
    -4.385, -4.558, -4.72, -4.892, -5.057, -5.229, -5.391, -5.565, -5.726, -5.898, -6.061, -7.063, -8.059,
    -9.06, -9.885, -11.032, -12.006, -12.974, -13.93, -18.889, -24.897]


def pose_matrix(p: dict) -> np.ndarray:
    w, x, y, z = (p["heading"][k] for k in "wxyz")
    n = np.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                  [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                  [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = [p["position"][k] for k in "xyz"]
    return T


def lidar_to_front_camera(extrinsics_yaml: Path) -> np.ndarray:
    import yaml
    e = yaml.safe_load(extrinsics_yaml.read_text())["front_camera"]["extrinsic"]["transform"]
    return pose_matrix({"position": e["translation"], "heading": e["rotation"]})


def export(scene: str, raw: Path, processed: Path, extrinsics: Path) -> Path:
    import pandas as pd
    seq = raw / scene
    out = processed / scene / "lidar_gt"
    out.mkdir(parents=True, exist_ok=True)
    cam_poses = json.loads((seq / "camera" / "front_camera" / "poses.json").read_text())
    cam_times = json.loads((seq / "camera" / "front_camera" / "timestamps.json").read_text())
    l2fc = lidar_to_front_camera(extrinsics)
    ds_from_world = np.linalg.inv(np.loadtxt(processed / scene / "ego_pose" / "000.txt"))
    l2w = [pose_matrix(p) @ l2fc for p in cam_poses]
    poses = [ds_from_world @ T for T in l2w]
    elev = np.asarray(PANDAR64_ELEVATIONS)
    stats = []
    for i, T in enumerate(l2w):
        df = pd.read_pickle(seq / "lidar" / f"{i:02d}.pkl.gz")
        df = df[df["d"] == 0]
        pw = df[["x", "y", "z"]].to_numpy(np.float64)
        ps = (pw - T[:3, 3]) @ T[:3, :3]
        r = np.linalg.norm(ps, axis=1)
        el = np.degrees(np.arcsin(ps[:, 2] / np.maximum(r, 1e-6)))
        channel = np.abs(el[:, None] - elev[None]).argmin(1)
        resid = np.abs(el - elev[channel])
        a, b = max(i - 1, 0), min(i + 1, len(poses) - 1)
        vel = (poses[b][:3, 3] - poses[a][:3, 3]) / max(cam_times[b] - cam_times[a], 1e-3)
        np.savez_compressed(out / f"{i:03d}.npz", pose=poses[i], points=ps.astype(np.float32),
                            intensity=(df["i"].to_numpy(np.float32) / 255.0),
                            time=(df["t"].to_numpy(np.float64) - cam_times[i]).astype(np.float32),
                            channel=channel.astype(np.int16), velocity=vel.astype(np.float32))
        stats.append((len(ps), float(np.median(resid)), float(np.percentile(resid, 90))))
    n, med, p90 = np.mean(stats, axis=0)
    (out / "meta.json").write_text(json.dumps({
        "elevations_deg": PANDAR64_ELEVATIONS, "azimuth_resolution": 0.2, "frames": len(poses),
        "mean_points": n, "median_channel_residual_deg": med, "p90_channel_residual_deg": p90,
        "source": "PandaSet raw, sensor pose = front_camera pose @ lidar->front_camera extrinsic (as NeuRAD/SplatAD)"},
        indent=1))
    print(f"{scene}: {len(poses)} sweeps, {n:.0f} points/sweep, channel residual median {med:.3f} deg, p90 {p90:.3f}")
    return out


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("scenes", nargs="+")
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--processed", type=Path, default=Path("data/pandaset/processed"))
    p.add_argument("--extrinsics", type=Path, default=Path(__file__).with_name("pandaset_extrinsics.yaml"))
    a = p.parse_args(argv)
    for s in a.scenes:
        export(f"{int(s):03d}", a.raw, a.processed, a.extrinsics)


if __name__ == "__main__":
    main()
