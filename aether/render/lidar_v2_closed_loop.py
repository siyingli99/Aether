"""LiDAR v2 on the very same posed Gaussians used by the RGB renderer."""
from pathlib import Path
import numpy as np
import torch

from .lidar_v2 import LidarV2Config, LidarV2Head, sweep_to_points,material_lidar_opacity


class ClosedLoopLidarV2:
    def __init__(self, renderer, sidecar, device='cuda'):
        self.renderer, self.device = renderer, torch.device(device)
        state = torch.load(sidecar, map_location='cpu', weights_only=False)
        if state.get('version') != 2:
            raise ValueError(f'Expected LiDAR v2 checkpoint: {sidecar}')
        self.cfg = LidarV2Config.from_dict(state['cfg'])
        # ray-drop operating point calibrated on training sweeps (absent in older sidecars: 0.5)
        self.drop_threshold = float(state.get('drop_threshold', 0.5))
        self.head = LidarV2Head(self.cfg).to(self.device).eval()
        self.head.load_state_dict(state['head_state'])
        self.features = {}
        self.materials = {}
        for cls, values in state['feats'].items():
            if 'features' not in values:
                raise ValueError('Runtime requires per-Gaussian feature tables, not hash fields')
            self.features[cls] = values['features'].to(self.device)
            if self.cfg.material_opacity:
                if 'opacity_delta' not in values or values['opacity_delta'].shape!=(len(values['features']),):
                    raise ValueError(f'{cls}: missing or misaligned spectral-opacity state')
                self.materials[cls]=values['opacity_delta'].to(self.device)
        self.foreground_prior = torch.cat([f for c,f in self.features.items() if c != 'Background'], 0).median(0).values \
            if any(c != 'Background' for c in self.features) else torch.zeros(self.cfg.feature_dim, device=self.device)

    @torch.no_grad()
    def sweep(self, pose, frame):
        output=self.render_grid(pose,frame)
        points=sweep_to_points(output,drop_threshold=self.drop_threshold,near=self.cfg.near_plane,far=self.cfg.far_plane)
        if not np.isfinite(points).all() or len(points)==0:
            raise RuntimeError('LiDAR v2 produced an empty or non-finite sweep')
        return points

    @torch.no_grad()
    def render_grid(self, pose, frame):
        """Same physical raster as sweep(), retaining normal/return confidence."""
        from models.gaussians.basics import dataclass_camera
        pose = torch.as_tensor(pose, dtype=torch.float32, device=self.device)
        cam = dataclass_camera(camtoworlds=pose, camtoworlds_gt=pose,
                               Ks=torch.eye(3, device=self.device), H=1, W=1)
        snap = self.renderer._apply_overrides(int(frame))
        try:
            self.renderer._set_cur_frame(int(frame))
            parts = []
            for cls in self.renderer.trainer.gaussian_classes:
                model = self.renderer.trainer.models.get(cls)
                if model is None:
                    continue
                if hasattr(model, 'transform_means'):
                    gs = model.get_gaussians(cam)
                    if gs is None:
                        continue
                    geometry = (gs['_means'], gs['_quats'], gs['_scales'], gs['_opacities'].reshape(-1))
                else:
                    geometry = (model._means, model.get_quats, model.get_scaling, model.get_opacity.reshape(-1))
                n = model._means.shape[0]
                features = self.foreground_prior.expand(n, -1).clone()
                delta=torch.zeros(n,device=self.device)
                fitted = self.features.get(cls)
                if fitted is not None:
                    m = min(n, len(fitted))
                    features[:m] = fitted[:m]
                    if cls in self.materials:delta[:m]=self.materials[cls][:m]
                if len(features) != len(geometry[0]):
                    mask = getattr(model, 'filter_mask', None)
                    if mask is None or len(mask) != n:
                        raise RuntimeError(f'{cls}: cannot align LiDAR feature rows with posed geometry')
                    features = features[mask]
                    delta=delta[mask]
                if self.cfg.material_opacity:
                    geometry=(*geometry[:3],material_lidar_opacity(geometry[3],delta))
                if not all(torch.isfinite(g).all() for g in geometry):
                    raise RuntimeError(f'{cls}: non-finite Gaussian geometry')
                parts.append((*geometry, features))
            if not parts:
                raise RuntimeError('No Gaussian geometry for LiDAR v2')
            args = [torch.cat([p[k] for p in parts], 0) for k in range(5)]
            return self.head(*args,pose)
        finally:
            self.renderer._restore_overrides(int(frame), snap)
