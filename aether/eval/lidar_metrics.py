"""LiDAR novel-view metrics shared by AETHER and the baselines.

One function evaluates any method from what every method can produce: a
predicted point cloud in the sensor frame (with intensity), plus – when the
method renders on rays – per-ray range / intensity / drop on the GT beam
grid.  Definitions follow the papers we compare against:

* Chamfer distance (m): mean NN distance pred->GT plus GT->pred (GS-LiDAR,
  LiDAR-GS; SplatAD reports the same quantity).
* F-score at 5 cm (GS-LiDAR).
* Depth on the GT returns: RMSE and median absolute error (GS-LiDAR),
  median squared error (SplatAD "depth").
* Intensity RMSE on GT returns.
* Ray-drop accuracy over all rays of the grid (SplatAD).
"""
from __future__ import annotations

import numpy as np


def chamfer_fscore(pred: np.ndarray, gt: np.ndarray, threshold: float = 0.05,
                   max_points: int = 200_000, seed: int = 0) -> dict:
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(seed)
    if len(pred) > max_points:
        pred = pred[rng.choice(len(pred), max_points, replace=False)]
    if len(gt) > max_points:
        gt = gt[rng.choice(len(gt), max_points, replace=False)]
    if len(pred) == 0 or len(gt) == 0:
        return {"chamfer": float("nan"), "fscore": 0.0}
    d_pg = cKDTree(gt).query(pred, workers=-1)[0]
    d_gp = cKDTree(pred).query(gt, workers=-1)[0]
    precision = float((d_pg < threshold).mean())
    recall = float((d_gp < threshold).mean())
    f = 2 * precision * recall / max(precision + recall, 1e-9)
    return {"chamfer": float(d_pg.mean() + d_gp.mean()), "fscore": f,
            "precision": precision, "recall": recall}


def ray_metrics(pred_range: np.ndarray, gt_range: np.ndarray, hit: np.ndarray,
                pred_intensity: np.ndarray | None = None, gt_intensity: np.ndarray | None = None,
                 pred_drop: np.ndarray | None = None, valid: np.ndarray | None = None) -> dict:
    """Per-ray metrics on the GT grid. ``pred_drop``: boolean (True = no return)."""
    valid=np.ones_like(hit,dtype=bool) if valid is None else valid.astype(bool)
    h = hit.astype(bool)&valid
    out = {}
    e = (pred_range - gt_range)[h]
    g = gt_range[h][np.isfinite(e)]
    e = e[np.isfinite(e)]
    if len(e):
        out["depth_mean_rel_l2"] = float(np.mean((e / np.maximum(g, 1e-3)) ** 2))   # SplatAD / NeuRAD
        out.update(depth_rmse=float(np.sqrt(np.mean(e ** 2))), depth_medae=float(np.median(np.abs(e))),
                   depth_median_sq=float(np.median(e ** 2)), depth_mae=float(np.mean(np.abs(e))))
    if pred_intensity is not None and gt_intensity is not None:
        d = (pred_intensity - gt_intensity)[h]
        out["intensity_rmse"] = float(np.sqrt(np.mean(d ** 2)))
    if pred_drop is not None:
        out["drop_accuracy"] = float((pred_drop.astype(bool) == ~h)[valid].mean()) if valid.any() else float('nan')
    out['evaluated_rays']=int(valid.sum())
    return out


def grid_points(rng: np.ndarray, az: np.ndarray, el: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Sensor-frame points of the masked cells of a range image (radians)."""
    r, a, e = rng[mask], az[mask], el[mask]
    return np.stack([r * np.cos(e) * np.cos(a), r * np.cos(e) * np.sin(a), r * np.sin(e)], -1)


def evaluate_frame(pred_points: np.ndarray, gt_points: np.ndarray, rays: dict | None = None) -> dict:
    """``pred_points``/``gt_points``: (N, 3+) sensor frame.  ``rays``: optional
    kwargs for :func:`ray_metrics`."""
    out = chamfer_fscore(pred_points[:, :3], gt_points[:, :3])
    if rays is not None:
        out.update(ray_metrics(**rays))
    out["n_pred"], out["n_gt"] = int(len(pred_points)), int(len(gt_points))
    return out


def summarise(frames: list[dict]) -> dict:
    keys = sorted({k for f in frames for k in f if isinstance(f[k], (int, float))})
    return {k: float(np.nanmean([f[k] for f in frames if k in f])) for k in keys}
