"""Samples of the visible road surface from depth rendered at the logged cameras.

Used once per scene to build the ground model (``aether.scene.ground``); the
result is cached with it, so the renderer is only asked when the cache is
missing or stale.
"""
from __future__ import annotations

import numpy as np


def calibration_digest(bundle, calibration) -> str:
    """Fingerprint actual camera poses, including asynchronous per-camera motion."""
    import hashlib
    digest = hashlib.sha256(b'ground-processed-camera-poses-v1')
    for name in sorted(bundle.rig.cameras):
        digest.update(name.encode())
        digest.update(np.ascontiguousarray(calibration.camera_intrinsics(name), dtype=np.float64).tobytes())
        for frame in range(bundle.log.num_frames):
            digest.update(np.ascontiguousarray(calibration.camera_pose(name, frame), dtype=np.float64).tobytes())
    return digest.hexdigest()


def geometric_road_mask(depth, K, up_camera, min_up_cos=.85, min_incidence=.08):
    """Reject walls, grazing mixtures and depth edges using local 3-D support.

    A depth-map normal supplies geometric evidence, without semantic road labels
    or a horizontal-height assumption. Point depths themselves are not smoothed.
    """
    from scipy.ndimage import median_filter
    d = np.asarray(depth, dtype=np.float64)
    H, W = d.shape
    v, u = np.mgrid[:H, :W]
    rays = np.stack([(u+.5-K[0,2])/K[0,0], (v+.5-K[1,2])/K[1,1], np.ones_like(u)], -1)
    smooth = median_filter(d, size=3)
    p = rays * smooth[..., None]
    dx, dy = np.zeros_like(p), np.zeros_like(p)
    dx[:, 2:-2] = p[:, 4:] - p[:, :-4]
    dy[2:-2] = p[4:] - p[:-4]
    normals = np.cross(dx, dy)
    n = np.linalg.norm(normals, axis=-1)
    normals /= np.maximum(n[..., None], 1e-12)
    up = np.asarray(up_camera) / np.linalg.norm(up_camera)
    incidence = np.abs(np.sum(normals * rays, axis=-1)) / np.linalg.norm(rays, axis=-1)
    keep = (np.abs(normals @ up) >= min_up_cos) & (incidence >= min_incidence)
    keep &= np.isfinite(d) & (n > 1e-10)
    # Discontinuity is a one-pixel relative depth jump; a long 3-D tangent
    # naturally grows on a grazing yet perfectly valid planar road.
    jump = np.full_like(d, np.inf)
    jump[1:-1, 1:-1] = np.maximum.reduce([
        np.abs(smooth[1:-1, 2:]-smooth[1:-1, 1:-1]),
        np.abs(smooth[1:-1, :-2]-smooth[1:-1, 1:-1]),
        np.abs(smooth[2:, 1:-1]-smooth[1:-1, 1:-1]),
        np.abs(smooth[:-2, 1:-1]-smooth[1:-1, 1:-1])])
    keep &= jump < .1*d
    return keep


def rendered_road_points(renderer, bundle, stride: int = 4, width: int = 400,
                         max_depth: float = 20.0, min_row: float = 0.45,
                         cameras: list[str] | None = None, min_opacity: float = .95,
                         surface_filter: str = 'legacy', calibration=None) -> np.ndarray:
    """(N, 3) scene-frame points of the rendered scene below the horizon.

    Camera poses follow the rig: ``anchor[f] @ inv(anchor[0]) @ camera_t0``.
    Only the lower part of each image (rows below ``min_row``) within
    ``max_depth`` metres is kept – that is where the road is.  Depth is the
    renderer's expected z-depth. Self-vehicle pixels are excluded with the same
    canonical mask as training; only sufficiently opaque samples are accepted.
    An explicit calibration uses the actual per-camera/time poses and K from
    reconstruction input metadata; default retains the historical anchor proxy.
    """
    import torch
    from .ego_masks import load_ego_mask
    segmenter=None
    if surface_filter=='semantic':
        from .road_semantics import road_masker
        segmenter=road_masker(str(renderer.device))
    log = bundle.log
    anchor = np.asarray(log.anchor, dtype=np.float64)
    a0_inv = np.linalg.inv(anchor[0])
    n = min(int(renderer.num_frames), len(anchor))
    names = cameras or list(bundle.rig.camera_names)
    out = []
    for name in names:
        if name not in log.cameras_t0 or name not in bundle.rig.cameras:
            continue
        base = bundle.rig.cameras[name]
        if calibration is not None:
            from dataclasses import replace
            base = replace(base, K=calibration.camera_intrinsics(name))
        cam = base.resized(width, int(round(base.height * width / base.width)))
        H, W, K = cam.height, cam.width, np.asarray(cam.K, dtype=np.float64)
        rel = a0_inv @ np.asarray(log.cameras_t0[name], dtype=np.float64)
        v, u = np.mgrid[0:H, 0:W]
        keep_rows = (v.reshape(-1) > min_row * H)
        ego_mask = load_ego_mask(bundle.dataset,cam.index,(W,H))
        if ego_mask is not None:
            keep_rows &= ~ego_mask.reshape(-1)
        u, v = u.reshape(-1)[keep_rows], v.reshape(-1)[keep_rows]
        rays = np.column_stack([(u + 0.5 - K[0, 2]) / K[0, 0], (v + 0.5 - K[1, 2]) / K[1, 1], np.ones(len(u))])
        for f in range(0, n, stride):
            c2w = anchor[f] @ rel if calibration is None else calibration.camera_pose(name, f)
            with torch.no_grad():
                rendered = renderer.render(c2w_4x4=c2w, K_3x3=K, H=H, W=W, frame_idx=f,
                                           cam_idx=cam.index)
            depth = rendered['depth'][..., 0].float().cpu().numpy()
            d = depth.reshape(-1)[keep_rows]
            opacity = rendered['opacity'].reshape(-1).float().cpu().numpy()[keep_rows]
            ok = (d > 1.0) & (d < max_depth) & (opacity >= min_opacity)
            if surface_filter in ('geometric','semantic'):
                up_camera = c2w[:3, :3].T @ bundle.frame.scene_from_road[:, 2]
                ok &= geometric_road_mask(depth, K, up_camera).reshape(-1)[keep_rows]
                if segmenter is not None:
                    ok &= segmenter(rendered['rgb']).reshape(-1)[keep_rows]
            elif surface_filter != 'legacy':
                raise ValueError(f'Unknown road-surface filter {surface_filter!r}')
            out.append((rays[ok] * d[ok, None]) @ c2w[:3, :3].T + c2w[:3, 3])
    return np.concatenate(out) if out else np.zeros((0, 3))
