"""LiDAR for agents that need it (LTF, GaussianFusion …).

Two sources, chosen automatically:

1. **SplatAD** – a learned LiDAR head (sidecar checkpoint) renders a real
   spinning sweep from the Gaussians, optionally refined by the unified
   multimodal enhancer.  Used when ``lidar.sidecar`` is set or a sidecar
   sits next to the scene checkpoint.
2. **Depth back-projection** – rendered camera depth lifted to 3D and
   resampled; always available, no reflectance.

Points are returned in the scene rig's ``LIDAR_TOP`` frame (nuScenes:
x right, y forward, z up), ``(N, 4) float32 = x, y, z, intensity``.
"""
from __future__ import annotations

import numpy as np

from .lidar import LidarSim


class LidarProvider:
    def __init__(self, env, cfg) -> None:
        self.env = env
        self.splatad = None
        self.v2 = None
        self.sidecar = None
        from pathlib import Path
        candidate = Path(cfg.sidecar) if cfg.sidecar else env.bundle.checkpoint.parent / 'lidar_v2.pt'
        if candidate.is_file() and cfg.required_source not in ('depth', 'splatad'):
            from ..render.lidar_v2_closed_loop import ClosedLoopLidarV2
            self.v2 = ClosedLoopLidarV2(env.renderer, candidate)
            self.sidecar = str(candidate.resolve())
        if cfg.splatad and self.v2 is None and cfg.required_source not in ('depth', 'v2'):
            from ..tools.splatad_lidar_obs import (resolve_lidar_bundle, resolve_lidar_sidecar,
                                                    SplatAdLidarProvider)
            from ..paths import REPO_ROOT
            sidecar = resolve_lidar_sidecar(env.bundle.checkpoint, cfg.sidecar)
            if sidecar:
                self.sidecar = str(sidecar)
                # Beams that hit vehicles / people keep their raw return
                # (SplatAdLidarProvider._foreground_mask), so the refiner can
                # stay on with inserted pedestrians.
                bundle = resolve_lidar_bundle(cfg.bundle, str(REPO_ROOT)) if cfg.refine else None
                self.splatad = SplatAdLidarProvider(env.renderer, sidecar, bundle)
        self.depth = LidarSim()
        self.source = "v2" if self.v2 is not None else ("splatad" if self.splatad is not None else "depth")
        if cfg.required_source != 'auto' and self.source != cfg.required_source:
            raise RuntimeError(f'Required LiDAR source {cfg.required_source!r}, resolved {self.source!r}; no silent fallback')
        self.refined = self.splatad is not None and self.splatad._enhancer is not None
        self.needs_depth = self.splatad is None and self.v2 is None

    def sweep(self, depths: dict[str, np.ndarray] | None = None,
              pose_override: np.ndarray | None = None) -> np.ndarray:
        env = self.env
        lidar_pose = env.sensor_pose("LIDAR_TOP") if pose_override is None else pose_override
        if self.v2 is not None:
            return self.v2.sweep(lidar_pose, env.frame)
        if self.splatad is not None:
            return self.splatad.sweep(lidar_pose, env.frame)
        if pose_override is not None:
            raise ValueError('Exact-pose LiDAR diagnostics require a learned LiDAR source, not depth fallback')
        cams = {n: env.cameras[n].K for n in depths}
        poses = {n: env.camera_pose(n) for n in depths}
        return self.depth.simulate(depths=depths, cam_K=cams, cam_c2w_ds=poses,
                                   ego_c2w_ds=lidar_pose)
