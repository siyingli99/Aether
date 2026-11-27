"""Error-driven LiDAR growth of the shared Gaussian scene.

A camera reconstruction has no Gaussians where the cameras saw little: thin
poles, distant facades, surfaces behind parked cars, the far road.  The LiDAR
returns of the TRAINING sweeps observe exactly these places.  During the joint
camera+LiDAR phase, rays whose rendered range misses the GT return by more than
a tolerance are collected; every ``every`` steps their GT surface points are
voxel-deduplicated and added as new Background Gaussians.  The new Gaussians
are shared by both modalities (the RGB loss colours / shapes them, the LiDAR
loss places them), so the representation stays single.

Only training sweeps are used; held-out sweeps never enter the candidate pool.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch.nn import Parameter


class LidarGrowth:
    def __init__(self, every: int = 500, stop: int = 3000, per_round: int = 20000, voxel: float = 0.10,
                 tol_abs: float = 0.3, tol_rel: float = 0.02, max_range: float = 80.0,
                 per_step: int = 4000, seed: int = 0):
        self.every, self.stop, self.per_round, self.voxel = every, stop, per_round, voxel
        self.tol_abs, self.tol_rel, self.max_range, self.per_step = tol_abs, tol_rel, max_range, per_step
        self.buffer: list[torch.Tensor] = []
        self.added = 0
        self.rounds: list[dict] = []
        self.gen = torch.Generator(device='cpu').manual_seed(seed)

    @torch.no_grad()
    def collect(self, pred: dict, gt_range: torch.Tensor, hit: torch.Tensor, lidar2world: torch.Tensor) -> None:
        h = hit > 0.5
        err = (pred['range'] - gt_range).abs()
        bad = h & (err > torch.clamp(self.tol_rel * gt_range, min=self.tol_abs)) & (gt_range < self.max_range)
        idx = torch.nonzero(bad.reshape(-1)).squeeze(1)
        if idx.numel() == 0:
            return
        if idx.numel() > self.per_step:
            idx = idx[torch.randperm(idx.numel(), generator=self.gen)[:self.per_step].to(idx.device)]
        az, el, r = (t.reshape(-1)[idx] for t in (pred['azimuth'], pred['elevation'], gt_range))
        d = torch.stack([torch.cos(el) * torch.cos(az), torch.cos(el) * torch.sin(az), torch.sin(el)], -1)
        p = d * r[:, None]
        w = p @ lidar2world[:3, :3].T + lidar2world[:3, 3]
        self.buffer.append(w.float().cpu())

    def due(self, step: int) -> bool:
        return step > 0 and step % self.every == 0 and step <= self.stop and bool(self.buffer)

    @torch.no_grad()
    def grow(self, step: int, model, feat, optimizer, lidar_group: str = 'lidar_v2') -> int:
        from scipy.spatial import cKDTree
        pts = torch.cat(self.buffer).numpy()
        self.buffer = []
        keys = np.floor(pts / self.voxel).astype(np.int64)
        _, first = np.unique(keys, axis=0, return_index=True)
        pts = pts[first]
        means = model._means.detach().cpu().numpy()
        tree = cKDTree(means)
        dist, near = tree.query(pts)
        keep = dist > 0.5 * self.voxel                       # not already a Gaussian centre there
        pts, near = pts[keep], near[keep]
        if len(pts) > self.per_round:
            sel = np.random.default_rng(step).choice(len(pts), self.per_round, replace=False)
            pts, near = pts[sel], near[sel]
        n = len(pts)
        if n == 0:
            self.rounds.append({'step': step, 'added': 0})
            return 0
        dev = model._means.device
        knn = cKDTree(np.concatenate([means, pts])).query(pts, k=4)[0][:, 1:].mean(1)
        scale = np.clip(knn, 0.02, 0.25)
        near_t = torch.from_numpy(near).to(dev)
        new = {
            'xyz': torch.from_numpy(pts).to(dev, model._means.dtype),
            'scaling': torch.log(torch.from_numpy(scale).to(dev, model._scales.dtype))[:, None].repeat(1, model._scales.shape[1]),
            'rotation': torch.zeros(n, 4, device=dev, dtype=model._quats.dtype).index_fill_(1, torch.tensor([0], device=dev), 1.0),
            'sh_dc': model._features_dc.detach()[near_t].clone(),
            'sh_rest': torch.zeros(n, *model._features_rest.shape[1:], device=dev, dtype=model._features_rest.dtype),
            'opacity': torch.full((n, 1), math.log(0.5 / 0.5), device=dev, dtype=model._opacities.dtype),
        }
        attr = {'xyz': '_means', 'scaling': '_scales', 'rotation': '_quats', 'sh_dc': '_features_dc',
                'sh_rest': '_features_rest', 'opacity': '_opacities'}
        prefix = model.class_prefix
        for key, name in attr.items():
            old = getattr(model, name)
            fresh = Parameter(torch.cat([old.detach(), new[key]], 0))
            _swap_param(optimizer, old, fresh, n)
            setattr(model, name, fresh)
        for buf in ('max_2Dsize', 'xys_grad_norm', 'vis_counts'):
            t = getattr(model, buf, None)
            if torch.is_tensor(t) and t.shape[0] == len(means):
                setattr(model, buf, torch.cat([t, torch.zeros(n, *t.shape[1:], device=t.device, dtype=t.dtype)]))
        # LiDAR feature rows follow the same Gaussian order
        old = feat.features
        fresh = Parameter(torch.cat([old.detach(), old.detach()[near_t].clone()], 0))
        _swap_param(optimizer, old, fresh, n)
        feat.features = fresh
        if getattr(feat, 'opacity_delta', None) is not None:
            od = feat.opacity_delta
            fresh = Parameter(torch.cat([od.detach(), torch.zeros(n, *od.shape[1:], device=od.device, dtype=od.dtype)]))
            _swap_param(optimizer, od, fresh, n)
            feat.opacity_delta = fresh
        if hasattr(feat, '_n'):
            feat._n = fresh.shape[0]
        self.added += n
        self.rounds.append({'step': step, 'added': int(n), 'total_points': int(model._means.shape[0]),
                            'candidates_after_dedup': int(keep.size)})
        return n


def _swap_param(optimizer, old: torch.Tensor, fresh: Parameter, n_new: int) -> None:
    """Replace ``old`` by ``fresh`` (old rows + n_new appended) in whichever param group holds it,
    extending Adam moments with zeros."""
    for group in optimizer.param_groups:
        for i, p in enumerate(group['params']):
            if p is old:
                state = optimizer.state.pop(old, None)
                if state:
                    for k in ('exp_avg', 'exp_avg_sq'):
                        if k in state and state[k].shape[0] == old.shape[0]:
                            pad = torch.zeros(n_new, *state[k].shape[1:], device=state[k].device, dtype=state[k].dtype)
                            state[k] = torch.cat([state[k], pad], 0)
                    optimizer.state[fresh] = state
                group['params'][i] = fresh
                return
