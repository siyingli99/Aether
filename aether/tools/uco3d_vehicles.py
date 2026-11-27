"""Bicycles, motorcycles and scooters from uCO3D Gaussian splats.

    python -m aether.tools.uco3d_vehicles --root ~/Projects/Datasets/uCO3D \
        --uco3d-repo ~/Projects/Datasets/uco3d_repo --per-category 8

uCO3D (CC BY 4.0) has object-centric 3DGS reconstructions of turntable-style
videos with a foreground mask per Gaussian and a canonical alignment per
sequence.  For each category the best reconstructions (by the dataset's own
Gaussian-splat PSNR) are cut to the foreground, put into the DriveStudio
rigid-actor frame (x = length, y = width, z = up, centred on the box), scaled
to a metric size prior of the category (uCO3D is up to scale) and written as
``aether.gaussian_vehicle.v1`` assets in ``data/assets/bikes`` (kept apart
from the cars so traffic never drives them); walkers ride them
(``pedestrians.vehicles`` + ``walkers[].vehicle``).

Up is the side the cameras look from (the videos are filmed around the object
at eye height); length is the longest horizontal extent.
"""
from __future__ import annotations

import argparse
import json
import math
import sqlite3
import sys
from pathlib import Path

import numpy as np

# metric length (m) of a typical object of the category: uCO3D is up to scale
LENGTH_PRIOR = {"bicycle": 1.75, "motorcycle": 2.1, "motor_scooter": 1.8, "dirt_bike": 2.1, "tricycle": 1.9}
KIND = {"bicycle": "bicycle", "motorcycle": "motorcycle", "motor_scooter": "scooter",
        "dirt_bike": "motorcycle", "tricycle": "tricycle"}


def _quat_from_matrix(R: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation
    q = Rotation.from_matrix(R).as_quat()                 # xyzw
    return np.array([q[3], q[0], q[1], q[2]])


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = a
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)


def _arr(v, shape=None) -> np.ndarray:
    """uCO3D sqlite stores small arrays as float32 blobs (or JSON text)."""
    if isinstance(v, (bytes, bytearray, memoryview)):
        a = np.frombuffer(bytes(v), dtype=np.float32).astype(np.float64)
    elif isinstance(v, str):
        a = np.asarray(json.loads(v), dtype=np.float64)
    else:
        a = np.asarray(v, dtype=np.float64)
    return a.reshape(shape) if shape else a


def sequences(db: Path, category: str, root: Path, limit: int) -> list[dict]:
    con = sqlite3.connect(db)
    rows = con.execute(
        "select sequence_name, _gaussian_splats_dir, _reconstruction_quality_gaussian_splats_psnr, "
        "_reconstruction_quality_viewpoint, _alignment_R, _alignment_T, _alignment_scale, _short_caption_text "
        "from sequence_annots where category = ? and _gaussian_splats_dir is not null "
        "order by _reconstruction_quality_gaussian_splats_psnr desc", (category,)).fetchall()
    out = []
    for name, gdir, psnr, view_q, R, T, s, cap in rows:
        if not (root / gdir / "meta.json").is_file():
            continue
        if view_q is not None and view_q < 0.5:
            continue
        out.append({"name": name, "dir": root / gdir, "psnr": psnr, "R": _arr(R, (3, 3)), "T": _arr(T, (3,)),
                    "s": float(_arr(s).reshape(-1)[0]) if not isinstance(s, (int, float)) else float(s),
                    "caption": cap})
        if len(out) >= limit:
            break
    return out


def camera_centres(db: Path, name: str) -> np.ndarray:
    """Camera centres of the sequence (PyTorch3D convention X_cam = X R + T)."""
    con = sqlite3.connect(db)
    rows = con.execute("select _viewpoint_R, _viewpoint_T from frame_annots where sequence_name = ? "
                       "and frame_number % 10 = 0", (name,)).fetchall()
    C = []
    for R, T in rows:
        R, T = _arr(R, (3, 3)), _arr(T, (3,))
        C.append(-T @ R.T)
    return np.asarray(C)


def convert(seq: dict, category: str, db: Path, max_gaussians: int = 200_000):
    import torch
    from aether.render.external_assets import GaussianVehicleAsset
    from uco3d.dataset_utils.gauss3d_utils import load_compressed_gaussians, truncate_bg_gaussians

    g = truncate_bg_gaussians(load_compressed_gaussians(str(seq["dir"]), load_higher_order_harms=False))
    m = g.means.numpy().astype(np.float64)
    Ra, Ta, sa = np.asarray(seq["R"], float), np.asarray(seq["T"], float), float(seq["s"])
    m = (m @ Ra + Ta) * sa                                     # uCO3D canonical alignment
    C = (camera_centres(db, seq["name"]) @ Ra + Ta) * sa
    alpha = 1 / (1 + np.exp(-g.opacities.numpy().reshape(-1)))
    solid = alpha > 0.3
    centre = np.median(m[solid], axis=0)
    # principal axes of the solid Gaussians; up = the axis the cameras sit along
    u, sv, vt = np.linalg.svd(m[solid] - centre, full_matrices=False)
    axes = vt                                                  # rows, by decreasing spread
    view = (C - centre).mean(0)
    k_up = int(np.argmax([abs(view @ a) for a in axes[1:]])) + 1
    up = axes[k_up] * np.sign(view @ axes[k_up])
    length = axes[0] - (axes[0] @ up) * up
    length /= np.linalg.norm(length)
    width = np.cross(up, length)
    R = np.stack([length, width, up])                          # rows: new axes in the aligned frame
    p = (m - centre) @ R.T
    # front = the end with the handlebars: the upper part of the object is
    # widest there (handlebars / mirrors vs. a narrow saddle or seat)
    q = p[solid]
    x = q[:, 0]
    lo_x, hi_x = np.percentile(x, 2), np.percentile(x, 98)
    span = hi_x - lo_x
    high = q[:, 2] > np.percentile(q[:, 2], 70)

    def spread(sel):
        y = q[sel & high, 1]
        return float(np.percentile(y, 95) - np.percentile(y, 5)) if len(y) > 20 else 0.0
    if spread(x < lo_x + 0.35 * span) > spread(x > hi_x - 0.35 * span):
        R = np.stack([-length, -width, up])
        p = (m - centre) @ R.T
    lo, hi = np.percentile(p[solid], 1, axis=0), np.percentile(p[solid], 99, axis=0)
    scale = LENGTH_PRIOR[category] / max(hi[0] - lo[0], 1e-6)
    p = (p - (lo + hi) / 2) * scale
    size = (hi - lo) * scale
    if size[2] < 1.3 * size[1]:
        # a two-wheeler is much taller than wide: the up axis was not found
        # (object lying down, or a top-down capture)
        raise ValueError(f"implausible box {np.round(size, 2).tolist()} (height < 1.3 x width)")
    q_frame = _quat_from_matrix(R @ Ra.T)                     # original -> aligned -> actor frame
    quats = _quat_mul(q_frame, g.quats.numpy().astype(np.float64))
    quats /= np.linalg.norm(quats, axis=1, keepdims=True)
    log_scales = g.scales.numpy() + math.log(sa * scale)
    keep = np.argsort(-alpha)[:max_gaussians]
    t = lambda a: torch.tensor(np.asarray(a)[keep], dtype=torch.float32).contiguous()  # noqa: E731
    asset = GaussianVehicleAsset(
        means=t(p), features_dc=t(g.sh0.numpy()), features_rest=torch.zeros((len(keep), 15, 3)),
        opacities=t(g.opacities.numpy().reshape(-1, 1)), scales=t(log_scales), quats=t(quats),
        size_lwh=tuple(float(x) for x in size), source=f"uCO3D:{category}:{seq['name']}")
    return asset


def main(argv=None) -> None:
    from aether.paths import ASSETS_ROOT
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--uco3d-repo", type=Path, required=True)
    p.add_argument("--categories", default="bicycle,motorcycle,motor_scooter")
    p.add_argument("--per-category", type=int, default=8)
    p.add_argument("--out", type=Path, default=ASSETS_ROOT / "bikes")
    a = p.parse_args(argv)
    # import uco3d.dataset_utils without the package __init__ (which needs
    # the full dataset stack: sqlalchemy, h5py, ...)
    import types
    pkg = types.ModuleType("uco3d")
    pkg.__path__ = [str(a.uco3d_repo / "uco3d")]
    sys.modules.setdefault("uco3d", pkg)
    db = a.root / "metadata.sqlite"
    index = []
    for cat in a.categories.split(","):
        k = 0
        for seq in sequences(db, cat, a.root, 3 * a.per_category):
            if k >= a.per_category:
                break
            try:
                asset = convert(seq, cat, db)
            except (AssertionError, ValueError, FileNotFoundError) as why:     # no foreground mask etc.
                print(f"skip {seq['name']}: {why}")
                continue
            name = f"uco3d_{KIND.get(cat, cat)}_{k:02d}"
            asset.save(a.out / name)
            meta = {"format": "aether.gaussian_vehicle.v1", "dataset": "uCO3D", "licence": "CC BY 4.0",
                    "category": cat, "kind": KIND.get(cat, cat), "sequence": seq["name"],
                    "gs_psnr": seq["psnr"], "caption": seq["caption"], "gaussians": asset.num_gaussians,
                    "size_lwh_m": [round(x, 3) for x in asset.size_lwh]}
            (a.out / name / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
            index.append({"name": name, **meta})
            print(name, meta["size_lwh_m"], seq["psnr"], flush=True)
            k += 1
    (a.out / "uco3d_index.json").write_text(json.dumps(index, indent=1))


if __name__ == "__main__":
    main()
