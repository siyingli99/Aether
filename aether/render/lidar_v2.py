"""AETHER LiDAR head v2 on the shared (camera) Gaussian scene.

Differences from the SplatAD-style head (``lidar_head.py``):

1. Real beam layout.  Each sensor gets its own elevation table (one row per
   physical laser, estimated from the recorded sweeps), so a 32-beam
   nuScenes HDL-32E or the non-uniform Pandar64 are rasterised at the angles
   their lasers actually fire at, not on a generic uniform 64x(-30..10 deg)
   grid that mixes neighbouring lasers into one row.
2. Unbiased plane depth.  Every Gaussian contributes, besides its features,
   its surface normal ``n`` (shortest axis, oriented to the sensor) and plane
   offset ``c = n . (mu - o)``.  Range along a ray ``d`` is ``c / (n . d)``
   from the alpha-blended normal and offset (PGSR-style), which is exact on a
   locally planar surface; the blended mean range (SplatAD, LiDAR-GS) is
   biased towards the Gaussian centres on grazing rays – the dominant error
   on roads and walls.
3. Neural, view-dependent returns.  Per-Gaussian feature vectors are
   rasterised and decoded per ray by a small MLP together with the incidence
   cosine, range and a beam embedding, giving intensity and ray-drop that
   depend on viewing geometry (grazing rays on wet road drop, retro-
   reflectors are bright head-on) instead of one scalar per Gaussian.
4. Sensor prior.  A learnable per-beam x azimuth ray-drop logit map captures
   the sensor-fixed pattern (ego-vehicle occlusion, dead lasers, mounting
   blind spots) that no scene Gaussian should explain.
5. Dynamic objects are rasterised at their per-frame pose
   (``get_gaussians``) during training as well as at inference.

The camera Gaussians are shared: geometry can be fine-tuned jointly with the
RGB loss (``train/lidar_v2_phase.py``), or kept frozen.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N_GEOM = 4            # rasterised geometry channels: normal (3) + plane offset (1)


# ----------------------------------------------------------------- beams
@dataclass
class BeamTable:
    """Elevations (deg, ascending) of the sensor's lasers and azimuth grid."""

    elevations: list[float]
    azimuth_resolution: float = 0.2
    min_azimuth: float = -180.0
    max_azimuth: float = 180.0

    @property
    def n_beams(self) -> int:
        return len(self.elevations)

    @property
    def width(self) -> int:
        return int(round((self.max_azimuth - self.min_azimuth) / self.azimuth_resolution))

    @staticmethod
    def uniform(n: int = 64, lo: float = -30.0, hi: float = 10.0, **kw) -> "BeamTable":
        step = (hi - lo) / n
        return BeamTable([lo + step * (i + 0.5) for i in range(n)], **kw)

    @staticmethod
    def estimate(elevations_deg: np.ndarray, n_beams: int, **kw) -> "BeamTable":
        """Laser elevations from the elevation angles of recorded returns.

        1-D k-means initialised on quantiles; robust to the uneven point
        counts per laser (lower lasers see the road, upper lasers sky)."""
        e = np.sort(np.asarray(elevations_deg, dtype=np.float64))
        e = e[np.isfinite(e)]
        # Each laser is a sharp ring in elevation: take the n strongest
        # peaks of a lightly smoothed 0.01-deg histogram (non-maximum
        # suppression over 0.1 deg; the closest Pandar64 lasers are 0.167
        # deg apart), then refine by nearest-peak medians.
        from scipy.ndimage import gaussian_filter1d, maximum_filter1d
        bins = max(10, int(np.ceil((e[-1] - e[0]) / 0.01)))
        hist, edges = np.histogram(e, bins=bins)
        centers = 0.5 * (edges[1:] + edges[:-1])
        sm = gaussian_filter1d(hist.astype(np.float64), 1.5)
        peaks = np.flatnonzero((sm == maximum_filter1d(sm, 21)) & (sm > 0))
        peaks = peaks[np.argsort(-sm[peaks])][:n_beams]
        c = (np.sort(centers[peaks]) if len(peaks) == n_beams
             else np.quantile(e, (np.arange(n_beams) + 0.5) / n_beams))
        for _ in range(50):
            idx = np.clip(np.searchsorted((c[1:] + c[:-1]) / 2, e), 0, n_beams - 1)
            new = np.array([np.median(e[idx == k]) if np.any(idx == k) else c[k] for k in range(n_beams)])
            if np.allclose(new, c, atol=1e-5):
                break
            c = np.sort(new)
        return BeamTable([float(x) for x in c], **kw)

    def row_of(self, elevation_deg: torch.Tensor) -> torch.Tensor:
        """Nearest laser row for each elevation."""
        el = torch.as_tensor(self.elevations, device=elevation_deg.device, dtype=elevation_deg.dtype)
        mid = (el[1:] + el[:-1]) / 2
        return torch.bucketize(elevation_deg.contiguous(), mid)

    def raster(self, tile_height: int, device) -> tuple[torch.Tensor, torch.Tensor, int]:
        """(raster_pts [1,H,W,4], tile elevation boundaries, padded H).

        Rows are padded (by repeating the extreme lasers' spacing) to a
        multiple of the tile height; padded rows are cropped after rendering."""
        el = list(self.elevations)
        pad = (-len(el)) % tile_height
        step_hi = el[-1] - el[-2] if len(el) > 1 else 1.0
        el = el + [el[-1] + step_hi * (k + 1) for k in range(pad)]
        H, W = len(el), self.width
        az = torch.linspace(self.min_azimuth + self.azimuth_resolution / 2,
                            self.max_azimuth - self.azimuth_resolution / 2, W, device=device)
        elt = torch.tensor(el, dtype=torch.float32, device=device)
        g_el, g_az = torch.meshgrid(elt, az, indexing="ij")
        pts = torch.stack([g_az, g_el, torch.full_like(g_az, 10.0), torch.zeros_like(g_az)], -1)[None]
        # boundaries half-way between the lasers that close each tile
        e = np.asarray(el)
        mids = np.concatenate([[e[0] - (e[1] - e[0]) / 2 if len(e) > 1 else e[0] - 0.5],
                               (e[1:] + e[:-1]) / 2,
                               [e[-1] + (e[-1] - e[-2]) / 2 if len(e) > 1 else e[-1] + 0.5]])
        teb = torch.tensor(mids[::tile_height], dtype=torch.float32, device=device)
        if len(teb) != H // tile_height + 1:
            teb = torch.cat([teb, torch.tensor([mids[-1]], device=device)])
        return pts, teb, H


# ----------------------------------------------------------------- config
@dataclass
class LidarV2Config:
    beams: BeamTable = field(default_factory=BeamTable.uniform)
    feature_dim: int = 12
    hidden: int = 64
    beam_embed: int = 8
    tile_width: int = 32
    tile_height: int = 8
    near_plane: float = 0.5
    far_plane: float = 120.0
    plane_depth: bool = True
    min_cos: float = 0.08            # plane depth only where |n.d| exceeds this
    plane_tolerance: float = 0.25    # ... and stays within this ratio of the mean range
    plane_blend_version: int = 2     # 1 reproduces old checkpoints; 2 preserves plane coefficient scale
    material_opacity: bool = False  # opt-in sensor response, shared Gaussian geometry remains unchanged
    plane_time_correction: bool = False  # keep historical sidecars/operator reproducible
    learned_range_fusion: bool = False  # opt-in convex fusion of the two existing geometric returns
    range_fusion_mode: str = 'convex'  # moment_residual uses shared Gaussian projected uncertainty
    cnn_decoder: bool = False  # opt-in range-view convolutional residual for intensity / ray drop
    cnn_channels: int = 32
    drop_alpha_prior: float = 4.0  # hand-set 'empty rays drop' slope; learned decoders can take over
    cnn_range: bool = False  # CNN also predicts a bounded multiplicative range correction

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "LidarV2Config":
        d = dict(d)
        d["beams"] = BeamTable(**d["beams"])
        d.setdefault('plane_blend_version', 1)
        return LidarV2Config(**d)


def translate_plane_offset(normal_average, offset_average, sensor_velocity, relative_times):
    """Plane coefficients at each moving beam origin, in the sensor frame.

    Rasterization already moves the Gaussian footprint/range during the sweep;
    its precomputed plane offset is still relative to the middle-sweep origin.
    A static plane at n.x=c has c(t)=c-n.v*t in the moving sensor frame.
    """
    return offset_average-(normal_average*sensor_velocity).sum(-1)*relative_times


def blended_plane_range(normal_average: torch.Tensor, offset_average: torch.Tensor,
                        directions: torch.Tensor, mean_range: torch.Tensor,
                        cfg: LidarV2Config) -> torch.Tensor:
    """Intersect a ray with alpha-averaged plane coefficients.

    A plane equation is homogeneous: normal and offset must share a scale.
    Normalizing only the blended normal shrinks depth wherever contributing
    normals differ. Keep the averaged coefficients together in v2; retain v1
    only to reproduce its frozen historical artifacts.
    """
    unit_normal = F.normalize(normal_average, dim=-1)
    unit_dot = (unit_normal * directions).sum(-1)
    if cfg.plane_blend_version == 1:
        denominator = unit_dot
    elif cfg.plane_blend_version == 2:
        denominator = (normal_average * directions).sum(-1)
    else:
        raise ValueError(f'Unknown plane blend version: {cfg.plane_blend_version}')
    plane = offset_average / denominator.clamp(max=-1e-3)
    supported = (unit_dot < -cfg.min_cos) & (normal_average.norm(dim=-1) > 1e-4)
    supported &= (plane - mean_range).abs() < cfg.plane_tolerance * mean_range
    return torch.where(supported, plane, mean_range)


def fuse_return_range(plane_range, mean_range, raw_weight):
    """Stay between the existing supported plane and alpha-mean returns.

    Zero-initialized weight exactly reproduces the previous range. This is
    learned sensor-return selection, not a displacement of shared RGB geometry.
    No new surface, GT-dependent support mask or changed return threshold.
    """
    weight = raw_weight.clamp(0., 1.)
    return plane_range + weight * (mean_range - plane_range), weight


def _symmetric_entries(matrix):
    return torch.stack([matrix[...,0,0],matrix[...,1,1],matrix[...,2,2],
                        matrix[...,0,1],matrix[...,0,2],matrix[...,1,2]],-1)


def gaussian_return_moments(means, quats, scales, sensor_pose):
    """Centre moments and shape covariance of the SAME shared RGB Gaussians."""
    rotation=sensor_pose[:3,:3].T
    local=(means-sensor_pose[:3,3])@rotation.T
    axes=rotation[None]@quat_to_rotmat(quats)
    scaled=axes*scales[:,None,:]
    covariance=scaled@scaled.transpose(-1,-2)
    second=local[..., :,None]*local[...,None,:]
    return torch.cat([local,_symmetric_entries(second),_symmetric_entries(covariance)],-1)


def _project_symmetric(entries,direction):
    x,y,z=direction.unbind(-1)
    xx,yy,zz,xy,xz,yz=entries.unbind(-1)
    return xx*x*x+yy*y*y+zz*z*z+2*(xy*x*y+xz*x*z+yz*y*z)


def projected_return_sigma(moments,direction):
    """Mixture standard deviation along a beam, invariant to origin translation.

    Rolling rasterization determines weights. Keep shape covariance separate
    so thin-surface variance is not lost to subtraction of squared distances;
    subtract a fixed floating-point roundoff bound only from centre variance.
    """
    first,second,shape=moments[...,:3],moments[...,3:9],moments[...,9:15]
    projected_second=_project_symmetric(second,direction)
    mean=(first*direction).sum(-1)
    roundoff=16*torch.finfo(moments.dtype).eps*projected_second.abs()
    center_variance=(projected_second-mean.square()-roundoff).clamp_min(0)
    shape_variance=_project_symmetric(shape,direction).clamp_min(0)
    return (center_variance+shape_variance).sqrt()


def moment_return_correction(base_range,sigma,raw,near,far):
    """Zero-start signed correction within one geometric sigma and sensor bounds.

    Out-of-domain legacy returns stay unchanged. No scene geometry, near/far
    or drop criterion changes. This is not a physical-surface/safety guarantee;
    cross-modal consistency still needs independent measurement.
    """
    active=(base_range>=near)&(base_range<=far)
    sigma=torch.where(active,sigma.clamp_min(0),torch.zeros_like(sigma))
    fraction=torch.tanh(raw)
    positive=torch.minimum(sigma,(far-base_range).clamp_min(0))
    negative=torch.minimum(sigma,(base_range-near).clamp_min(0))
    correction=fraction*torch.where(fraction>=0,positive,negative)
    return base_range+correction,fraction


# --------------------------------------------------------- gaussian geometry
def quat_to_rotmat(q: torch.Tensor) -> torch.Tensor:
    q = F.normalize(q, dim=-1)
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(*q.shape[:-1], 3, 3)


def gaussian_planes(means: torch.Tensor, quats: torch.Tensor, scales: torch.Tensor,
                    origin: torch.Tensor) -> torch.Tensor:
    """[N,4] (normal, offset) of each Gaussian seen from ``origin``.

    The normal is the axis of the smallest scale, flipped to face the sensor;
    for non-flat (isotropic) Gaussians it is blended towards the direction
    to the sensor, i.e. they behave like spheres facing the ray."""
    R = quat_to_rotmat(quats)
    smin, idx = scales.min(dim=-1)
    n = torch.gather(R, 2, idx[:, None, None].expand(-1, 3, 1))[..., 0]
    to_sensor = F.normalize(origin[None] - means, dim=-1)
    n = torch.where(((n * to_sensor).sum(-1, keepdim=True) < 0), -n, n)
    smid = scales.median(dim=-1).values
    flat = (1.0 - smin / smid.clamp_min(1e-6)).clamp(0, 1)[:, None]     # 1 = disc, 0 = ball
    n = F.normalize(flat * n + (1 - flat) * to_sensor, dim=-1)
    offset = (n * (means - origin[None])).sum(-1, keepdim=True)          # <= 0 (sensor in front)
    return torch.cat([n, offset], -1)


# ------------------------------------------------------------------ head
class LidarV2Head(nn.Module):
    """Ray decoder, sensor prior and rasteriser wrapper (scene-independent
    apart from the prior map)."""

    def __init__(self, cfg: LidarV2Config):
        super().__init__()
        if cfg.range_fusion_mode not in ('convex','moment_residual'):
            raise ValueError('Unknown geometric return mode')
        if cfg.range_fusion_mode=='moment_residual' and not cfg.learned_range_fusion:
            raise ValueError('Moment correction requires the explicit learned return branch')
        self.cfg = cfg
        nb, W = cfg.beams.n_beams, cfg.beams.width
        self.beam_embed = nn.Embedding(nb, cfg.beam_embed)
        d_in = cfg.feature_dim + cfg.beam_embed + 4      # + cos incidence, log range, sin/cos az
        self.decoder = nn.Sequential(
            nn.Linear(d_in, cfg.hidden), nn.SiLU(),
            nn.Linear(cfg.hidden, cfg.hidden), nn.SiLU(),
            nn.Linear(cfg.hidden, 2))
        self.sensor_drop = nn.Parameter(torch.zeros(1, 1, nb, W // 4))   # coarse in azimuth
        if cfg.learned_range_fusion:
            # Separate branch leaves radiometric decoder inputs unchanged.
            # Extra channels expose opacity, relative endpoint separation,
            # and coherence of the blended Gaussian normals.
            self.range_fusion = nn.Sequential(
                nn.Linear(d_in + 3, cfg.hidden), nn.SiLU(), nn.Linear(cfg.hidden, 1))
            nn.init.zeros_(self.range_fusion[-1].weight)
            nn.init.zeros_(self.range_fusion[-1].bias)
        if cfg.cnn_decoder:
            # Neighbourhood context in the range image (edges, glass, wet road,
            # beam crosstalk) that a per-ray MLP cannot see.  Circular in
            # azimuth.  Zero-initialised output: identical to the MLP at start.
            ch = cfg.cnn_channels
            self.cnn = nn.ModuleList([
                nn.Conv2d(d_in + 3, ch, 3), nn.Conv2d(ch, ch, 3, dilation=2),
                nn.Conv2d(ch, ch, 3, dilation=4), nn.Conv2d(ch, 3 if cfg.cnn_range else 2, 1)])
            nn.init.zeros_(self.cnn[-1].weight)
            nn.init.zeros_(self.cnn[-1].bias)
        self._raster = None

    def _cnn_residual(self, x: torch.Tensor) -> torch.Tensor:
        """x: [nb, W, C] -> [nb, W, 2|3] residual (intensity logit, drop logit[, log-range])."""
        h = x.permute(2, 0, 1)[None]
        for i, conv in enumerate(self.cnn[:-1]):
            d = conv.dilation[0]
            h = F.pad(h, (d, d, 0, 0), mode='circular')          # azimuth wraps around
            h = F.pad(h, (0, 0, d, d), mode='replicate')         # elevation does not
            h = F.silu(conv(h))
        return self.cnn[-1](h)[0].permute(1, 2, 0)

    def load_return_state(self, state, *, initialize_range_fusion=False):
        """Strict legacy loading; permit only a new zero-initialized branch."""
        if not initialize_range_fusion:
            return self.load_state_dict(state)
        if not self.cfg.learned_range_fusion:
            raise ValueError('Range-fusion initialization requires the enabled branch')
        result = self.load_state_dict(state, strict=False)
        expected = {name for name in self.state_dict() if name.startswith('range_fusion.')}
        if set(result.missing_keys) != expected or result.unexpected_keys:
            raise RuntimeError('Warm-start may omit only the newly introduced range-fusion branch')
        return result

    def raster(self, device):
        if self._raster is None or self._raster[0].device != torch.device(device):
            self._raster = self.cfg.beams.raster(self.cfg.tile_height, device)
        return self._raster

    def forward(self, means: torch.Tensor, quats: torch.Tensor, scales: torch.Tensor,
                opacities: torch.Tensor, features: torch.Tensor, lidar_pose_w: torch.Tensor,
                velocities: Optional[torch.Tensor] = None,
                target_range: Optional[torch.Tensor] = None,
                ray_angles: Optional[torch.Tensor] = None,
                ray_times: Optional[torch.Tensor] = None,
                sensor_velocity: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """``ray_times`` ([n_beams, W] s, relative to the sweep pose) and
        ``sensor_velocity`` (3, sensor frame): rolling-shutter compensation
        as in SplatAD – each ray is cast from where the sensor was when it
        fired.  ``target_range`` ([n_beams, W], GT range, far plane where no
        return): the rasteriser then also accumulates the opacity in front of
        each GT return (``alpha_until_pts``) for the line-of-sight loss."""
        from splatad_gsplat.rendering import lidar_rasterization  # type: ignore
        cfg, beams = self.cfg, self.cfg.beams
        pts, teb, Hpad = self.raster(means.device)
        if ray_angles is not None:
            # exact GT ray directions where known, clamped into the cell's
            # rasterisation tile (elevation) and column (azimuth)
            pts = pts.clone()
            nb_ = ray_angles.shape[0]
            rows = torch.arange(nb_, device=means.device) // cfg.tile_height
            lo, hi = teb[rows][:, None], teb[rows + 1][:, None]
            el_new = torch.minimum(torch.maximum(ray_angles[..., 1], lo + 1e-4), hi - 1e-4)
            # azimuth: keep each ray inside its column's rasterisation tile
            res, tw = beams.azimuth_resolution, cfg.tile_width
            cols = torch.arange(ray_angles.shape[1], device=means.device)
            t0 = (beams.min_azimuth + (cols // tw) * tw * res)[None].expand_as(ray_angles[..., 0])
            az_new = torch.minimum(torch.maximum(ray_angles[..., 0], t0 + 1e-4), t0 + tw * res - 1e-4)
            known = torch.isfinite(ray_angles[..., 0])
            pts[0, :nb_, :, 0] = torch.where(known, az_new, pts[0, :nb_, :, 0])
            pts[0, :nb_, :, 1] = torch.where(known, el_new, pts[0, :nb_, :, 1])
        lin = ang = rs_time = relative_times = None
        if ray_times is not None and sensor_velocity is not None:
            pts = pts.clone()
            t = torch.nan_to_num(ray_times, nan=0.0)
            lo, hi = float(t.min()), float(t.max())
            centre = 0.5 * (lo + hi)
            relative_times=t-centre
            pts[0, :t.shape[0], :, 3] = t - centre
            # sweep pose moved to the middle of the sweep (the rasteriser's time origin)
            lidar_pose_w = lidar_pose_w.clone()
            lidar_pose_w[:3, 3] = lidar_pose_w[:3, 3] + lidar_pose_w[:3, :3] @ sensor_velocity * centre
            lin = sensor_velocity.reshape(1, 3).float()
            ang = torch.zeros(1, 3, device=means.device)
            rs_time = torch.tensor([hi - lo], device=means.device)
        if target_range is not None:
            pts = pts.clone()
            pts[0, :target_range.shape[0], :, 2] = target_range
            pts[0, target_range.shape[0]:, :, 2] = cfg.far_plane
        origin = lidar_pose_w[:3, 3]
        geom = gaussian_planes(means, quats, scales, origin)
        # plane quantities in the sensor frame so blending is pose-invariant
        R_ls = lidar_pose_w[:3, :3].T
        geom = torch.cat([geom[:, :3] @ R_ls.T, geom[:, 3:]], -1)
        feats = torch.cat([features, geom], -1)[None].contiguous()
        moment_mode=cfg.learned_range_fusion and cfg.range_fusion_mode=='moment_residual'
        if moment_mode:
            if velocities is not None:
                raise ValueError('Return moments assume Gaussians fixed within each sweep')
            moments=gaussian_return_moments(means,quats,scales,lidar_pose_w)
            feats=torch.cat([feats,moments[None]],-1).contiguous()
        out, alphas, alpha_until, _ = lidar_rasterization(
            means=means, quats=quats, scales=scales, opacities=opacities,
            lidar_features=feats, velocities=velocities,
            linear_velocity=lin, angular_velocity=ang, rolling_shutter_time=rs_time,
            viewmats=torch.linalg.inv(lidar_pose_w)[None], raster_pts=pts,
            tile_elevation_boundaries=teb,
            min_azimuth=beams.min_azimuth, max_azimuth=beams.max_azimuth,
            min_elevation=float(teb[0]), max_elevation=float(teb[-1]),
            n_elevation_channels=Hpad, azimuth_resolution=beams.azimuth_resolution,
            tile_width=cfg.tile_width, tile_height=cfg.tile_height,
            near_plane=cfg.near_plane, far_plane=cfg.far_plane,
            compute_alpha_sum_until_points=target_range is not None)
        nb = beams.n_beams
        out, alpha = out[0, :nb], alphas[0, :nb, :, 0]
        a = alpha.clamp_min(1e-4)[..., None]
        f = out[..., :cfg.feature_dim] / a
        normal_sum = out[..., cfg.feature_dim:cfg.feature_dim + 3]
        normal_average = normal_sum / a
        n = F.normalize(normal_sum if cfg.plane_blend_version == 1 else normal_average, dim=-1)
        c = out[..., cfg.feature_dim + 3] / a[..., 0]
        if cfg.plane_time_correction and relative_times is not None:
            if velocities is not None:
                raise ValueError('Plane time correction currently assumes Gaussians fixed within each sweep')
            c=translate_plane_offset(normal_average,c,sensor_velocity,relative_times)
        mean_range = out[..., -1] / a[..., 0]
        az, el = torch.deg2rad(pts[0, :nb, :, 0]), torch.deg2rad(pts[0, :nb, :, 1])
        d = torch.stack([torch.cos(el) * torch.cos(az), torch.cos(el) * torch.sin(az), torch.sin(el)], -1)
        ndotd = (n * d).sum(-1)
        rng = mean_range
        if cfg.plane_depth:
            if cfg.plane_blend_version == 1:
                # Preserve the exact historical operator for old sidecars.
                plane = c / ndotd.clamp(max=-1e-3)
                ok = (ndotd < -cfg.min_cos) & ((plane - mean_range).abs() < cfg.plane_tolerance * mean_range)
                rng = torch.where(ok, plane, mean_range)
            else:
                rng = blended_plane_range(normal_average, c, d, mean_range, cfg)
        cos_inc = (-ndotd).clamp(0, 1)
        rows = torch.arange(nb, device=means.device)
        emb = self.beam_embed(rows)[:, None].expand(nb, out.shape[1], -1)
        x = torch.cat([f, emb, cos_inc[..., None], torch.log1p(rng.clamp_min(0))[..., None] / 5,
                       torch.sin(az)[..., None], torch.cos(az)[..., None]], -1)
        y = self.decoder(x)
        if cfg.cnn_decoder:
            res = self._cnn_residual(torch.cat([x, alpha[..., None], y.detach()], -1))
            y = y + res[..., :2]
            if cfg.cnn_range:
                # bounded (x0.61 .. x1.65), identity at zero init; mixed edge / thin-structure returns
                rng = rng * torch.exp(0.5 * torch.tanh(res[..., 2]))
        uncorrected_range = rng
        fusion_weight = None
        moment_sigma = None
        if cfg.learned_range_fusion:
            if moment_mode:
                start=cfg.feature_dim+N_GEOM
                moment_sigma=projected_return_sigma(out[...,start:start+15]/a,d)
            extras = torch.stack([alpha, (mean_range-rng)/mean_range.clamp_min(1.),
                                  torch.log1p(moment_sigma)/5 if moment_mode else normal_average.norm(dim=-1)], -1)
            raw_weight = self.range_fusion(torch.cat([x, extras], -1))[..., 0]
            if moment_mode:
                rng,fusion_weight=moment_return_correction(rng,moment_sigma,raw_weight,cfg.near_plane,cfg.far_plane)
            else:
                rng, fusion_weight = fuse_return_range(rng, mean_range, raw_weight)
        prior = F.interpolate(self.sensor_drop, size=(nb, out.shape[1]), mode="bilinear",
                              align_corners=False)[0, 0]
        drop_logit = y[..., 1] + prior - cfg.drop_alpha_prior * (alpha - 0.5)   # empty rays tend to drop
        result = {"range": rng, "mean_range": mean_range, "intensity": torch.sigmoid(y[..., 0]),
                "raydrop_logit": drop_logit, "alpha": alpha, "normal": n, "cos_incidence": cos_inc,
                "alpha_until_pts": alpha_until[0, :nb, :, 0] if alpha_until is not None else None,
                "azimuth": az, "elevation": el}
        if fusion_weight is not None:
            if moment_mode:
                result['range_correction_fraction']=fusion_weight
                result['range_moment_sigma']=moment_sigma
                result['range_uncorrected']=uncorrected_range
            else:
                result['range_fusion_weight'] = fusion_weight
        return result

    # ----------------------------------------------------------- losses
    def losses(self, pred, gt_range, gt_intensity, hit, weights: dict | None = None):
        w = {"depth": 1.0, "mean_depth": 0.1, "intensity": 1.0, "raydrop": 0.2, "los": 0.05,
             "normal": 0.02}
        w.update(weights or {})
        hit = hit > 0.5
        out = {}
        if hit.any():
            err = (pred["range"] - gt_range).abs()[hit]
            q = torch.quantile(err.detach(), 0.95)
            out["lidar_depth"] = w["depth"] * err[err <= q].mean()
            out["lidar_mean_depth"] = w["mean_depth"] * (pred["mean_range"] - gt_range).abs()[hit].clamp(max=q).mean()
            if w.get('depth_tail', 0.) > 0:
                # Quantile trimming gives the worst5% exactly zero depth
                # gradient. A bounded-influence auxiliary term keeps these
                # train rays learnable without letting rare large errors
                # dominate shared RGB geometry. Evaluation is unchanged.
                if w.get('depth_tail_outliers', False):
                    # only the rays the trimmed loss ignores (worst 5 %): leaves the inlier fit,
                    # which drives F-score / median error, exactly as before
                    sel = err > q
                    if sel.any():
                        out['lidar_depth_tail'] = w['depth_tail'] * F.smooth_l1_loss(
                            pred['range'][hit][sel], gt_range[hit][sel], beta=1.)
                else:
                    out['lidar_depth_tail'] = w['depth_tail'] * F.smooth_l1_loss(
                        pred['range'][hit], gt_range[hit], beta=1.)
            out["lidar_intensity"] = w["intensity"] * F.mse_loss(pred["intensity"][hit], gt_intensity[hit])
            if pred.get("alpha_until_pts") is not None:
                out["lidar_los"] = w["los"] * pred["alpha_until_pts"][hit].mean()
            # rendered normal vs normal of the GT range image (finite differences)
            pn = pred["normal"]
            gn = range_image_normals(gt_range, pred["azimuth"], pred["elevation"], hit)
            valid = gn.norm(dim=-1) > 0.5
            if valid.any():
                out["lidar_normal"] = w["normal"] * (1 - (pn * gn).sum(-1).abs())[valid].mean()
        out["lidar_raydrop"] = w["raydrop"] * F.binary_cross_entropy_with_logits(
            pred["raydrop_logit"], (~hit).float())
        return out


def range_image_normals(rng: torch.Tensor, az: torch.Tensor, el: torch.Tensor,
                        hit: torch.Tensor, max_jump: float = 0.1) -> torch.Tensor:
    """Sensor-frame normals of a range image from neighbouring returns
    (zero where neighbours are missing or across depth discontinuities)."""
    p = torch.stack([rng * torch.cos(el) * torch.cos(az), rng * torch.cos(el) * torch.sin(az),
                     rng * torch.sin(el)], -1)
    dx = torch.roll(p, -1, 1) - p
    dy = torch.zeros_like(p)
    dy[:-1] = p[1:] - p[:-1]
    n = torch.cross(dx, dy, dim=-1)
    ok = hit & torch.roll(hit, -1, 1)
    ok[:-1] &= hit[1:]
    ok[-1] = False
    jump = (dx.norm(dim=-1) > max_jump * rng) | (dy.norm(dim=-1) > max_jump * rng)
    n = F.normalize(n, dim=-1) * (ok & ~jump)[..., None]
    return n


# --------------------------------------------------------------- features
class GaussianLidarFeaturesV2(nn.Module):
    """Per-Gaussian LiDAR feature vectors (one table per scene class)."""

    def __init__(self, n: int, dim: int, device="cuda", material_opacity=False):
        super().__init__()
        self.features = nn.Parameter(torch.randn(n, dim, device=device) * 0.01)
        self.opacity_delta = nn.Parameter(torch.zeros(n,device=device)) if material_opacity else None

    @property
    def n(self) -> int:
        return self.features.shape[0]


def material_lidar_opacity(rgb_opacity,delta):
    """Bounded spectral-response correction, identity at zero (including0/1).

    Active backscatter need not have the same opacity as passive RGB. The
    bounded log-odds shift changes return compositing, never Gaussian positions,
    RGB opacity, ray criteria, or evaluation thresholds.
    """
    factor=torch.exp(4.*torch.tanh(delta))
    return rgb_opacity*factor/(1.+rgb_opacity*(factor-1.))


# ------------------------------------------------------------ point cloud
def valid_return_mask(out: Dict[str, torch.Tensor], drop_threshold: float = 0.5,
                      near: float = 0.5, far: float = 120.0) -> torch.Tensor:
    """Shared physical return domain for runtime and offline point-cloud export."""
    return (torch.sigmoid(out['raydrop_logit'])<drop_threshold)&(out['range']>near)&(out['range']<far)


def sweep_to_points(out: Dict[str, torch.Tensor], drop_threshold: float = 0.5,
                    near: float = 0.5, far: float = 120.0) -> np.ndarray:
    """Sensor-frame (N, 4) x, y, z, intensity of the kept returns."""
    keep = valid_return_mask(out,drop_threshold,near,far)
    r, az, el = out["range"][keep], out["azimuth"][keep], out["elevation"][keep]
    pts = torch.stack([r * torch.cos(el) * torch.cos(az), r * torch.cos(el) * torch.sin(az),
                       r * torch.sin(el), out["intensity"][keep]], -1)
    return pts.detach().cpu().numpy().astype(np.float32)


def bin_to_beams(dirs_l: torch.Tensor, ranges: torch.Tensor, intensity: torch.Tensor,
                 beams: BeamTable, near: float = 0.5, far: float = 120.0, return_angles: bool = False,
                 times: torch.Tensor | None = None):
    """GT returns (sensor-frame directions) -> range / intensity / hit images
    on the beam table (nearest return per cell).

    ``return_angles``: also the exact (azimuth, elevation) in degrees of the
    kept return of every cell (NaN where there is none).  Rendering at those
    angles (``LidarV2Head(..., ray_angles=)``) instead of the cell centres
    removes the discretisation error – on grazing ground rays a 0.1 deg
    elevation error is decimetres of range – and is how SplatAD evaluates."""
    az = torch.rad2deg(torch.atan2(dirs_l[:, 1], dirs_l[:, 0]))
    el = torch.rad2deg(torch.atan2(dirs_l[:, 2], dirs_l[:, :2].norm(dim=1)))
    ok = torch.isfinite(ranges) & (ranges > near) & (ranges < far)
    row = beams.row_of(el)
    lo, hi = beams.elevations[0], beams.elevations[-1]
    spread = (hi - lo) / max(1, beams.n_beams - 1)
    ok &= (el > lo - spread) & (el < hi + spread)
    # Each laser fires on its own azimuth grid (per-laser azimuth offsets):
    # binning every row on one common grid aliases – some cells get two
    # returns, their neighbours none, which reads as ray drop.  Estimate each
    # row's phase (circular mean of azimuth modulo the resolution) and bin
    # that row on its own shifted grid.
    res = beams.azimuth_resolution
    H, W = beams.n_beams, beams.width
    frac = torch.remainder(az - beams.min_azimuth, res) / res * (2 * math.pi)
    rr = row.clamp(0, H - 1)
    sin_s = torch.zeros(H, device=az.device).index_add_(0, rr[ok], torch.sin(frac[ok]))
    cos_s = torch.zeros(H, device=az.device).index_add_(0, rr[ok], torch.cos(frac[ok]))
    phase = torch.remainder(torch.atan2(sin_s, cos_s), 2 * math.pi) / (2 * math.pi) * res    # (H,) deg
    shifted = az - beams.min_azimuth - phase[rr] + res / 2
    col = torch.floor(torch.remainder(shifted, 360.0) / res).long().clamp(0, W - 1)
    row, col, r, i = row[ok], col[ok], ranges[ok], intensity[ok]
    flat = row * W + col
    rng = torch.full((H * W,), float("inf"), device=ranges.device)
    rng.scatter_reduce_(0, flat, r, reduce="amin", include_self=True)
    first = rng[flat] == r
    inten = torch.zeros(H * W, device=ranges.device)
    inten[flat[first]] = i[first]
    hit = torch.isfinite(rng)
    rng = torch.where(hit, rng, torch.full_like(rng, far))
    if not return_angles:
        return rng.view(H, W), inten.view(H, W), hit.view(H, W).float()
    # cells without a return: the row's own grid (centre + phase) at its laser elevation
    centres = beams.min_azimuth + (torch.arange(W, device=ranges.device) + 0.5) * res
    az_cell = centres[None] + phase[:, None] - res / 2
    az_cell = torch.remainder(az_cell - beams.min_azimuth, 360.0) + beams.min_azimuth
    el_cell = torch.tensor(beams.elevations, device=ranges.device, dtype=az_cell.dtype)[:, None].expand(H, W)
    ang = torch.stack([az_cell, el_cell], -1).reshape(H * W, 2).clone()
    ang[flat[first]] = torch.stack([az[ok][first], el[ok][first]], -1)
    if times is None:
        return rng.view(H, W), inten.view(H, W), hit.view(H, W).float(), ang.view(H, W, 2)
    tim = torch.full((H * W,), float("nan"), device=ranges.device)
    tim[flat[first]] = times[ok][first].float()
    tim = tim.view(H, W)
    # cells without a return fire at their column's time
    col = torch.nanmean(tim, dim=0, keepdim=True).expand(H, W) if hasattr(torch, "nanmean") else tim
    tim = torch.where(torch.isnan(tim), col, tim)
    return rng.view(H, W), inten.view(H, W), hit.view(H, W).float(), ang.view(H, W, 2), tim


# ------------------------------------------------------------ feature field
class HashFeatureField(nn.Module):
    """LiDAR features of a Gaussian from its position: a multi-resolution
    hash grid (Instant-NGP encoding, pure PyTorch) + linear map.

    Used instead of a per-Gaussian table when the Gaussians are densified /
    pruned during training (joint reconstruction from scratch): the field
    needs no bookkeeping when Gaussians are cloned, split or removed, and
    gives new Gaussians sensible features from their neighbourhood."""

    PRIMES = (1, 2654435761, 805459861)

    def __init__(self, aabb: torch.Tensor, dim: int = 12, levels: int = 16, per_level: int = 2,
                 log2_size: int = 19, base_res: int = 16, max_res: int = 4096):
        super().__init__()
        self.register_buffer("lo", aabb[0].float().clone())
        self.register_buffer("hi", aabb[1].float().clone())
        self.levels, self.per_level, self.size = levels, per_level, 2 ** log2_size
        b = math.exp((math.log(max_res) - math.log(base_res)) / max(1, levels - 1))
        self.register_buffer("res", torch.tensor([int(base_res * b ** l) for l in range(levels)], dtype=torch.float32))
        self.table = nn.Parameter(torch.empty(levels, self.size, per_level).uniform_(-1e-4, 1e-4))
        self.out = nn.Linear(levels * per_level, dim)
        corners = torch.tensor([[i >> 2 & 1, i >> 1 & 1, i & 1] for i in range(8)])
        self.register_buffer("corners", corners)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = ((x - self.lo) / (self.hi - self.lo).clamp_min(1e-6)).clamp(0, 1)
        feats = []
        primes = torch.tensor(self.PRIMES, device=x.device, dtype=torch.int64)
        for l in range(self.levels):
            p = u * self.res[l]
            p0 = torch.floor(p)
            w = p - p0
            p0 = p0.long()
            acc = 0.0
            for c in self.corners:
                idx = p0 + c
                h = ((idx[:, 0] * primes[0]) ^ (idx[:, 1] * primes[1]) ^ (idx[:, 2] * primes[2])) % self.size
                cw = torch.where(c.bool(), w, 1 - w).prod(-1, keepdim=True)
                acc = acc + cw * self.table[l, h]
            feats.append(acc)
        return self.out(torch.cat(feats, -1))


class TrackedFeatures(nn.Module):
    """Per-Gaussian LiDAR features that survive densification and pruning.

    The host reconstruction clones, splits and prunes Gaussians without
    telling us; whenever the Gaussian count changes (or every
    ``resync_every`` calls) the table is re-indexed by nearest neighbour from
    the previous Gaussian positions, so children inherit their parent's
    features and pruned rows disappear.  Cheaper than a hash-grid field by
    an order of magnitude (a gather instead of 128 hashed look-ups per
    Gaussian in forward and backward)."""

    def __init__(self, means: torch.Tensor, dim: int, resync_every: int = 100):
        super().__init__()
        self.features = nn.Parameter(torch.randn(means.shape[0], dim, device=means.device) * 0.01)
        self.register_buffer("anchor", means.detach().clone())
        self.resync_every, self._calls = resync_every, 0
        self.optimizer = None            # set by the trainer so Adam state can be rebound

    @property
    def n(self) -> int:
        return self.features.shape[0]

    @torch.no_grad()
    def _resync(self, means: torch.Tensor) -> None:
        from scipy.spatial import cKDTree
        old = self.anchor.cpu().numpy()
        idx = cKDTree(old).query(means.detach().cpu().numpy(), workers=-1)[1]
        idx = torch.as_tensor(idx, device=means.device)
        new = nn.Parameter(self.features.detach()[idx].clone())
        if self.optimizer is not None:
            for group in self.optimizer.param_groups:
                for i, p in enumerate(group["params"]):
                    if p is self.features:
                        state = self.optimizer.state.pop(p, None)
                        group["params"][i] = new
                        if state:
                            self.optimizer.state[new] = {k: (v[idx] if torch.is_tensor(v) and v.dim() > 0
                                                             and v.shape[0] == old.shape[0] else v)
                                                         for k, v in state.items()}
        self.features = new
        self.anchor = means.detach().clone()

    def forward(self, means: torch.Tensor) -> torch.Tensor:
        self._calls += 1
        if means.shape[0] != self.n or self._calls % self.resync_every == 0:
            self._resync(means)
        return self.features
