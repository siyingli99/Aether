"""Ground-height accuracy against accumulated LiDAR.

    python -m aether.tools.eval_ground nuscenes-0383 nuscenes-0654 --out outputs/ground_eval

Ground truth: every LiDAR sweep of the scene, in the road frame, binned into
``--cell`` cells on the HD-map drivable area; a cell's road height is its
lowest dense point layer (cells that sit clearly above their neighbourhood –
car roofs, kerbs – are dropped).  Methods compared at the cell centres:

``current``     the scene's GroundModel (logged-pose corridor profile +
                splat lower envelope, ``aether.scene.ground``)
``column``      DecoupleGS: opacity-weighted mean height of the background
                Gaussians in a vertical column of radius ``--radius``
``column_low``  the same, restricted to the column's lowest dense layer
                (drops canopies, poles and car bodies above the road)
``surface``     the Gaussians of the column composited top-down (opacity x
                footprint), height where transmittance drops to 0.5
``v7``          the ground model built from the road the cameras see
                (rendered depth at the logged poses, ``aether.scene.ground``)

Writes ``<out>/<scene>.json`` (MAE / median / P95 / bias, on and off the
driven corridor) and ``<out>/<scene>.png`` (height maps, error maps and the
profile along the route).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

CORRIDOR = 4.0


def lidar_scene_points(processed: Path, frames: range, start: int = 0, max_range: float = 60.0) -> np.ndarray:
    """All sweeps in the DriveStudio scene frame (first front camera)."""
    corrected=processed/'lidar_gt'
    if (corrected/'meta.json').is_file():
        out=[]
        for frame in frames:
            path=corrected/f'{frame:03d}.npz'
            if not path.is_file(): continue
            with np.load(path) as z:
                p=z['points']; r=np.linalg.norm(p,axis=1); p=p[(r>2.5)&(r<max_range)]
                pose=z['pose']; out.append(p@pose[:3,:3].T+pose[:3,3])
        return np.concatenate(out) if out else np.zeros((0,3))
    front0 = np.loadtxt(processed / "extrinsics" / f"{start:03d}_0.txt")
    align = np.linalg.inv(front0)
    out = []
    for f in frames:
        path = processed / "lidar" / f"{f:03d}.bin"
        pose_path = processed / "lidar_pose" / f"{f:03d}.txt"
        if not path.is_file() or not pose_path.is_file():
            continue
        p = np.fromfile(path, dtype=np.float32).reshape(-1, 4)[:, :3].astype(np.float64)
        r = np.linalg.norm(p, axis=1)
        p = p[(r > 2.5) & (r < max_range)]
        T = align @ np.loadtxt(pose_path)
        out.append(p @ T[:3, :3].T + T[:3, 3])
    return np.concatenate(out) if out else np.zeros((0, 3))


def lowest_layer(z: np.ndarray, window: float) -> float:
    z = np.sort(z)
    ends = np.searchsorted(z, z + window, side="right")
    counts = ends - np.arange(len(z))
    start = int(np.flatnonzero(counts >= 0.5 * counts.max())[0])
    return float(np.median(z[start:ends[start]]))


def lidar_ground(points: np.ndarray, cell: float, min_points: int = 15):
    keys = np.floor(points[:, :2] / cell).astype(np.int64)
    uniq, inverse = np.unique(keys, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    order = np.argsort(inverse, kind="stable")
    counts = np.bincount(inverse, minlength=len(uniq))
    starts = np.concatenate(([0], np.cumsum(counts)[:-1]))
    z = points[order, 2]
    gt = np.full(len(uniq), np.nan)
    for i in np.flatnonzero(counts >= min_points):
        gt[i] = lowest_layer(z[starts[i]:starts[i] + counts[i]], 0.08)
    ok = np.isfinite(gt)
    centers, gt = (uniq[ok] + 0.5) * cell, gt[ok]
    # Drop cells standing above their 6 m neighbourhood (cars, kerbs, bollards).
    from scipy.spatial import cKDTree
    tree = cKDTree(centers)
    low = np.array([np.quantile(gt[n], 0.3) for n in tree.query_ball_point(centers, 3.0)])
    keep = gt - low < 0.12
    return centers[keep], gt[keep]


def column_estimate(centers: np.ndarray, means: np.ndarray, alpha: np.ndarray, radius: float,
                    gated: bool, min_alpha: float = 0.05) -> np.ndarray:
    from scipy.spatial import cKDTree
    use = alpha > min_alpha
    means, alpha = means[use], alpha[use]
    tree = cKDTree(means[:, :2])
    out = np.full(len(centers), np.nan)
    for i, idx in enumerate(tree.query_ball_point(centers, radius)):
        if len(idx) < 3:
            continue
        z, a = means[idx, 2], alpha[idx]
        if gated:
            z_low = lowest_layer(z, 0.25)
            sel = (z >= z_low - 0.15) & (z <= z_low + 0.25)
            z, a = z[sel], a[sel]
        out[i] = float(np.sum(a * z) / np.sum(a))
    return out


def stats(err: np.ndarray) -> dict:
    err = err[np.isfinite(err)]
    if not len(err):
        return {"n": 0}
    a = np.abs(err)
    return {"n": int(len(err)), "mae": round(float(a.mean()), 4), "median": round(float(np.median(a)), 4),
            "p95": round(float(np.quantile(a, 0.95)), 4), "bias": round(float(err.mean()), 4),
            "within_10cm": round(float((a < 0.10).mean()), 4)}


def evaluate(scene: str, out: Path, cell: float, radius: float) -> dict:
    import torch
    import yaml
    from aether.render.ds_backend import DriveStudioRenderer
    from aether.scene.bundle import SceneBundle
    from aether.scene.geometry import SceneGeometry
    from aether.scene.ground import surface_heights
    from aether.scene.ground_render import rendered_road_points
    from aether.vehicle.profile import load_profile

    b = SceneBundle.load(scene)
    scene=b.id
    renderer = DriveStudioRenderer(b.checkpoint, device="cuda")
    bg = renderer.trainer.models["Background"]
    means = bg._means.detach().cpu().numpy().astype(np.float64)
    alpha = bg.get_opacity.detach().cpu().numpy().reshape(-1).astype(np.float64)
    scales = bg.get_scaling.detach().cpu().numpy().astype(np.float64)
    profile = load_profile(b.vehicle)
    geom = SceneGeometry(b, profile, means[alpha > 0.3], cache=False, ground_method='v6')
    _surface = rendered_road_points(renderer, b)
    geom7 = SceneGeometry(b, profile, means[alpha > 0.3], cache=False,
                          surface_fn=lambda: _surface,ground_method='v8')
    geom14 = SceneGeometry(b, profile, means[alpha > 0.3], cache=False,
                           surface_fn=lambda: _surface,ground_method='v14')
    del renderer
    torch.cuda.empty_cache()
    T = geom.road_from_scene
    road = lambda p: p @ T[:3, :3].T + T[:3, 3]           # noqa: E731
    R = geom.scene_from_road[:3, :3]
    z0 = lambda g: float((R.T @ g.scene_from_road[:3, 3])[2])   # noqa: E731
    delta = z0(geom7) - z0(geom)                           # v7 road z -> v6 road z
    delta14 = z0(geom14) - z0(geom)

    processed = Path(str(b.manifest["processed"]))
    start = 0
    cfg_path = b.checkpoint.parent / "config.yaml"
    if cfg_path.is_file():
        cfg = yaml.safe_load(cfg_path.read_text()) or {}
        start = int((cfg.get("data") or {}).get("start_timestep", 0) or 0)
    n = int(b.manifest.get("frames") or len(b.log.anchor))
    lidar = road(lidar_scene_points(processed, range(start, start + n), start))
    splats = road(means)

    centers, gt = lidar_ground(lidar, cell)
    if b.hdmap is not None and b.hdmap.drivable is not None:
        on_road = b.hdmap.outside_distance(centers) <= 0.0
        centers, gt = centers[on_road], gt[on_road]
    from scipy.spatial import cKDTree
    d_route = cKDTree(np.column_stack([geom.track.x, geom.track.y])).query(centers)[0]
    ref = geom.ground.height(centers[:, 0], centers[:, 1])
    methods = {
        "v6 (corridor+splats)": ref,
        "DecoupleGS column": column_estimate(centers, splats, alpha, radius, gated=False),
        "column, lowest layer": column_estimate(centers, splats, alpha, radius, gated=True),
        "column, top-down": surface_heights(centers, splats, alpha, scales, ref),
        "v8 (masked rendered road)": geom7.ground.height(centers[:, 0], centers[:, 1]) + delta,
        "v14 (route-anchored)": geom14.ground.height(centers[:, 0], centers[:, 1]) + delta14,
    }
    report = {"scene": scene, "location": (b.source or {}).get("location"), "cell_m": cell,
              "radius_m": radius, "lidar_points": int(len(lidar)), "cells": int(len(gt)),
              "lidar_relief_m": round(float(np.quantile(gt, 0.98) - np.quantile(gt, 0.02)), 3),
              "methods": {}}
    report['road_from_scene'] = T.tolist()
    report['reference_frame_version'] = 2
    report['ground_method_version'] = 8
    from aether.eval.provenance import physical_scene_id,scene_role
    report['physical_scene']=physical_scene_id(scene);report['scene_role']=scene_role(scene)
    for name, est in methods.items():
        err = est - gt
        report["methods"][name] = {"all": stats(err), "corridor": stats(err[d_route <= CORRIDOR]),
                                   "off_corridor": stats(err[d_route > CORRIDOR])}
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{scene}.json").write_text(json.dumps(report, indent=1))
    np.savez_compressed(out / f"{scene}.npz", centers=centers, gt=gt, d_route=d_route,
                        road_from_scene=T, reference_frame_version=2,
                        route=np.column_stack([geom.track.x, geom.track.y]),
                        **{k.replace(" ", "_"): v for k, v in methods.items()})
    plot(out / f"{scene}.png", scene, centers, gt, methods, d_route, geom, report)
    return report


def plot(path: Path, scene: str, centers, gt, methods, d_route, geom, report) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(methods)
    fig, axes = plt.subplots(2, 5, figsize=(27, 10.5))
    cmap_names = names
    rx, ry = geom.track.x, geom.track.y
    vmin, vmax = np.quantile(gt, [0.02, 0.98])
    ax = axes[0, 0]
    sc = ax.scatter(-centers[:, 1], centers[:, 0], c=gt, s=3, cmap="viridis", vmin=vmin, vmax=vmax)
    ax.plot(-ry, rx, "w-", lw=1)
    ax.set_title(f"LiDAR road height (relief {report['lidar_relief_m']:.2f} m)")
    fig.colorbar(sc, ax=ax, label="z (m)")
    for k, name in enumerate(names):
        ax = axes.flat[1 + k]
        err = methods[name] - gt
        sc = ax.scatter(-centers[:, 1], centers[:, 0], c=err, s=3, cmap="RdBu_r", vmin=-0.3, vmax=0.3)
        ax.plot(-ry, rx, "k-", lw=0.8)
        m = report["methods"][name]
        ax.set_title(f"{name}\nMAE {m['all'].get('mae', float('nan')) * 100:.1f} cm (route "
                     f"{m['corridor'].get('mae', float('nan')) * 100:.1f} · off-route "
                     f"{m['off_corridor'].get('mae', float('nan')) * 100:.1f}) · bias "
                     f"{m['all'].get('bias', float('nan')) * 100:+.1f}", fontsize=10)
        fig.colorbar(sc, ax=ax, label="estimate − LiDAR (m)")
    for ax in axes.flat[:len(names) + 1]:
        ax.set_aspect("equal"); ax.set_xlabel("−y (m)"); ax.set_ylabel("x (m)")
    # Profile along the logged route.
    from scipy.spatial import cKDTree
    seg = np.hypot(np.diff(rx), np.diff(ry))
    s = np.concatenate([[0], np.cumsum(seg)])
    near = d_route <= 1.5
    idx = cKDTree(np.column_stack([rx, ry])).query(centers[near])[1]
    order = np.argsort(s[idx])
    ax = axes[1, 2]
    ax.plot(s[idx][order], gt[near][order], ".", ms=2, color="0.3", label="LiDAR")
    palette = ["tab:red", "tab:orange", "tab:olive", "tab:purple", "tab:blue"]
    colors = {name: palette[k % len(palette)] for k, name in enumerate(names)}
    for name in names:
        ax.plot(s[idx][order], methods[name][near][order], ".", ms=1.5, color=colors.get(name), label=name)
    ax.set_xlabel("distance along route (m)"); ax.set_ylabel("z (m)"); ax.set_title("Height along the driven route")
    ax.legend(markerscale=6)
    ax = axes[1, 3]
    bins = np.linspace(-0.4, 0.4, 81)
    for name in names:
        ax.hist(np.clip(methods[name] - gt, -0.4, 0.4), bins=bins, histtype="step", lw=1.5,
                color=colors.get(name), label=name)
    ax.set_xlabel("estimate − LiDAR (m)"); ax.set_title("Error distribution (drivable area)"); ax.legend()
    fig.suptitle(f"{scene} ({report.get('location')}) · {report['cells']} cells of {report['cell_m']} m")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("scenes", nargs="+")
    p.add_argument("--out", default="outputs/ground_eval")
    p.add_argument("--cell", type=float, default=1.0)
    p.add_argument("--radius", type=float, default=0.75)
    a = p.parse_args(argv)
    rows = []
    failures = []
    for scene in a.scenes:
        try:
            r = evaluate(scene, Path(a.out), a.cell, a.radius)
        except Exception as error:                    # noqa: BLE001
            print(f"{scene}: {error}")
            failures.append({'scene':scene,'error':str(error)})
            continue
        rows.append(r)
        print(scene, r["location"], "relief", r["lidar_relief_m"],
              {k: (v["all"].get("mae"), v["corridor"].get("mae"), v["off_corridor"].get("mae"))
               for k, v in r["methods"].items()}, flush=True)
    if rows:
        agg = {}
        for name in rows[0]["methods"]:
            for region in ("all", "corridor", "off_corridor"):
                vals = [r["methods"][name][region].get("mae") for r in rows if r.get('scene_role')!='reconstruction_variant' and r["methods"][name][region].get("n")]
                agg.setdefault(name, {})[region] = round(float(np.mean(vals)), 4) if vals else None
        (Path(a.out) / "summary.json").write_text(json.dumps({"complete":not failures and len(rows)==len(a.scenes),
                "expected":len(a.scenes),"failures":failures,"scenes": [r["scene"] for r in rows],
                'raw_bundle_count':len(rows),'physical_scene_count':len({r['physical_scene'] for r in rows}),
                'aggregate_excludes_reconstruction_variants':True,"mean_mae": agg}, indent=1))
        print("mean MAE", json.dumps(agg))
    if failures or not rows:
        raise SystemExit(f'Ground evaluation incomplete: {len(failures)} failed scenes')


if __name__ == "__main__":
    main()
