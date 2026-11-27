"""Ground height model of a reconstructed scene.

AETHER does not need a separately trained ground layer.  Since v7 the road
height is taken from where the cameras *see* the road:

1. **Rendered road surface** (:func:`aether.scene.ground_render.rendered_road_points`)
   – depth rendered from the logged camera poses (every few frames, all
   cameras, lower part of the image) is back-projected into 3D.  Per 1 m
   cell the lowest dense layer of these points is the road (car roofs and
   kerbs stand above their neighbourhood and are dropped), a robust local
   plane fit removes the rest.  On nuScenes this surface agrees with the
   accumulated LiDAR to ~5 cm on gentle roads and ~10 cm on hilly ones,
   while Gaussian centres are not a reliable proxy: 3DGS road surfaces are
   a slab several decimetres thick and their lowest layer lies 0.3-0.5 m
   under the visible road (``python -m aether.tools.eval_ground``).
2. **Fallback** where no camera saw the road – the v6 estimate: the logged
   trajectory gives the profile along the driven corridor, the lowest dense
   layer of high-opacity splats the surface away from it (slope-limited),
   shifted onto the rendered surface by their median offset.

The result is a 0.5 m height field queried with bilinear interpolation,
cached in ``<scene>/cache/ground.npz``.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np

CELL = 2.0           # splat statistics cell (m)
RESOLUTION = 0.5     # output height-field resolution (m)
CORRIDOR = 4.0       # distance (m) within which the logged profile is used
BLEND = 8.0          # distance (m) over which splat estimates take over
MAX_SLOPE = 0.03     # tolerated deviation slope off the corridor (3 %)
MAX_DEVIATION = 0.6  # m, cap on the deviation from the corridor level
SMOOTH_RADIUS = 12.0 # m, neighbourhood of the robust local plane fit
OUTLIER = 0.15       # m, cells further from the local plane are discarded
MAX_GRADE = 0.10     # steepest grade / cross-fall a vehicle is placed on
BODY_PAD = 1.0       # m: the body plane is fitted over the wheelbase +- this
BODY_SIGMA = 3.0     # m: body support suppresses reconstruction ripples, not road elevation
VERSION = 8          # self-vehicle masks, confident depth and bounded robust extrapolation
SURFACE_CELL = 1.0   # m, cells of the rendered road surface
SURFACE_REACH = 4.0  # m, beyond this from a surface cell the fallback takes over
SURFACE_SMOOTH = 0.0 # m, radius of a robust plane fit over surface cells (0: none)
SURFACE_EXTRAPOLATE = 20.0  # m, local-plane extrapolation of the surface where no cell is near


def ground_layer(heights: np.ndarray, window: float = 0.25, min_share: float = 0.5) -> float:
    """Surface height of one cell from its *sorted* point heights.

    Splat reconstructions leave sparse floaters under the road, so a low
    quantile sits below the true surface.  Take the lowest ``window``-thick
    layer holding at least ``min_share`` of the densest layer's points and
    return its median.
    """
    ends = np.searchsorted(heights, heights + window, side="right")
    counts = ends - np.arange(len(heights))
    start = int(np.flatnonzero(counts >= min_share * counts.max())[0])
    return float(np.median(heights[start:ends[start]]))


def _cell_ground(points: np.ndarray, min_points: int = 8):
    cells = np.floor(points[:, :2] / CELL).astype(np.int64)
    keys, inverse = np.unique(cells, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    order = np.lexsort((points[:, 2], inverse))
    counts = np.bincount(inverse, minlength=len(keys))
    starts = np.concatenate(([0], np.cumsum(counts)[:-1]))
    z = points[order, 2]
    ground = np.full(len(keys), np.nan)
    for index in np.flatnonzero(counts >= min_points):
        ground[index] = ground_layer(z[starts[index]:starts[index] + counts[index]])
    dense = np.isfinite(ground)
    return (keys[dense] + 0.5) * CELL, ground[dense]


def _smooth_cells(centers: np.ndarray, z: np.ndarray, radius: float = SMOOTH_RADIUS,
                  outlier: float = OUTLIER, iterations: int = 4) -> np.ndarray:
    """Robust local plane fit through the *lower envelope* of cell heights.

    Off the driven corridor many cells hold no road splats at all, only tree
    canopies or building bases several metres up.  The fit starts from a low
    neighbourhood quantile and keeps only cells within ``outlier`` above (and
    0.5 m below) the current surface, so it settles on the road layer and
    ignores kerbs, vegetation and canopies.
    """
    from scipy.spatial import cKDTree
    if len(centers) < 4:
        return z.copy()
    tree = cKDTree(centers)
    neighbours = [np.asarray(n) for n in tree.query_ball_point(centers, radius)]
    fitted = np.array([np.quantile(z[n], 0.2) for n in neighbours])
    for _ in range(iterations):
        keep = (z - fitted <= outlier) & (z - fitted >= -0.5)
        new = fitted.copy()
        for i, idx in enumerate(neighbours):
            sel = idx[keep[idx]]
            if len(sel) < 4:
                continue
            d = centers[sel] - centers[i]
            w = np.exp(-0.5 * (np.hypot(d[:, 0], d[:, 1]) / (0.5 * radius)) ** 2)
            A = np.column_stack([np.ones(len(sel)), d]) * w[:, None]
            coef = np.linalg.lstsq(A, z[sel] * w, rcond=None)[0]
            new[i] = coef[0]
        fitted = new
    return fitted


def surface_cells(points: np.ndarray, cell: float = SURFACE_CELL, min_points: int = 20,
                  window: float = 0.08, above: float = 0.12):
    """Road cells from 3-D surface samples (rendered depth or LiDAR).

    Per cell the lowest dense layer of the samples; cells standing more than
    ``above`` over the 30 % quantile of their 3 m neighbourhood (car roofs,
    kerbs, bollards) are dropped.  Returns ``(centers (K, 2), z (K,))``.
    """
    from scipy.spatial import cKDTree
    points = np.asarray(points, dtype=np.float64)
    keys = np.floor(points[:, :2] / cell).astype(np.int64)
    uniq, inverse = np.unique(keys, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    order = np.lexsort((points[:, 2], inverse))
    counts = np.bincount(inverse, minlength=len(uniq))
    starts = np.concatenate(([0], np.cumsum(counts)[:-1]))
    z = points[order, 2]
    out = np.full(len(uniq), np.nan)
    for i in np.flatnonzero(counts >= min_points):
        out[i] = ground_layer(z[starts[i]:starts[i] + counts[i]], window=window)
    ok = np.isfinite(out)
    centers, out = (uniq[ok] + 0.5) * cell, out[ok]
    if len(centers) < 4:
        return centers, out
    tree = cKDTree(centers)
    low = np.array([np.quantile(out[n], 0.3) for n in tree.query_ball_point(centers, 3.0)])
    keep = out - low < above
    return centers[keep], out[keep]


def surface_cells_local_plane(points: np.ndarray, cell: float = SURFACE_CELL,
                              min_points: int = 20, window: float = .08,
                              above: float = .12):
    """Slope-aware road samples at their observed XY support.

    Depth pixels do not sample each map cell uniformly. Assigning their median
    height to the cell's geometric center biases an inclined road. Paired mean
    XYZ coordinates preserve any plane exactly. Reject raised objects relative
    to a local road plane, rather than a lower neighbor's absolute elevation.
    This is opt-in; historical surface_cells stays reproducible.
    """
    points = np.asarray(points, dtype=np.float64)
    points = points[np.isfinite(points).all(axis=1)]
    if not len(points):
        return np.empty((0, 2)), np.empty(0)
    _, inverse = np.unique(np.floor(points[:, :2]/cell).astype(np.int64),
                           axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    order = np.lexsort((points[:, 2], inverse))
    counts = np.bincount(inverse)
    starts = np.concatenate(([0], np.cumsum(counts)[:-1]))
    representatives = []
    for index in np.flatnonzero(counts >= min_points):
        group = points[order[starts[index]:starts[index]+counts[index]]]
        ends = np.searchsorted(group[:, 2], group[:, 2]+window, side='right')
        support = ends-np.arange(len(group))
        first = int(np.flatnonzero(support >= .5*support.max())[0])
        representatives.append(group[first:ends[first]].mean(axis=0))
    if not representatives:
        return np.empty((0, 2)), np.empty(0)
    representatives = np.asarray(representatives)
    xy, z = representatives[:, :2], representatives[:, 2]
    from scipy.spatial import cKDTree
    fitted=z.copy()
    for i, neighbors in enumerate(cKDTree(xy).query_ball_point(xy,3.)):
        if len(neighbors)<4:
            continue
        delta=xy[neighbors]-xy[i]
        design=np.column_stack([np.ones(len(neighbors)),delta])
        spatial=np.exp(-.5*np.sum(delta**2,axis=1)/1.5**2)
        target=z[neighbors]
        weights=spatial.copy()
        for _ in range(6):
            normal=design.T@(weights[:,None]*design)
            normal[1:,1:]+=np.eye(2)*1e-8
            coef=np.linalg.solve(normal,design.T@(weights*target))
            # Start with an actual inclined plane. A low absolute-height
            # quantile would mistake its uphill side for a raised obstacle.
            intercepts=target-delta@coef[1:]
            order=np.argsort(intercepts)
            quantile=np.searchsorted(np.cumsum(spatial[order]),.3*spatial.sum())
            coef[0]=intercepts[order[quantile]]
            residual=target-design@coef
            weights=spatial*np.minimum(1.,above/np.maximum(np.abs(residual),1e-8))
        fitted[i]=coef[0]
    keep = (z-fitted < above) & (z-fitted > -.5)
    return xy[keep], z[keep]


def local_plane_surface(tree, centers: np.ndarray, z: np.ndarray, grid: np.ndarray,
                        reach: float = SURFACE_REACH):
    """Bounded moving local planes, exact on an adequately sampled road plane.

    Return estimates and nearest-support distance; leave unsupported queries
    for the existing fallback. The road's elevation is never flattened.
    """
    distance, index = tree.query(grid, k=min(12, len(centers)),
                                 distance_upper_bound=reach)
    if distance.ndim == 1:
        distance, index = distance[:, None], index[:, None]
    supported = np.isfinite(distance)
    index = np.minimum(index, len(centers)-1)
    delta = centers[index]-grid[:, None]
    design = np.concatenate([np.ones((*delta.shape[:2], 1)), delta], axis=-1)
    weight = np.where(supported, 1./np.maximum(distance, .25)**2, 0.)
    normal = np.einsum('nki,nk,nkj->nij', design, weight, design)
    rhs = np.einsum('nki,nk,nk->ni', design, weight, z[index])
    ridge = np.maximum(weight.sum(axis=1)*1e-8, 1e-10)
    normal += ridge[:, None, None]*np.eye(3)
    coef = np.linalg.solve(normal, rhs[..., None])[..., 0]
    slopes = np.linalg.norm(coef[:, 1:], axis=1)
    coef[:, 1:] *= np.minimum(1., MAX_GRADE/np.maximum(slopes, 1e-12))[:, None]
    # Recenter after bounding slopes, without changing the supported mean level.
    estimate = (weight*(z[index]-np.einsum('nki,ni->nk', delta, coef[:, 1:]))).sum(1)
    estimate /= np.maximum(weight.sum(1), 1e-12)
    nearest = distance[:, 0]
    return estimate, nearest


def surface_heights(centers: np.ndarray, splats: np.ndarray, alpha: np.ndarray, scales: np.ndarray,
                    reference: np.ndarray, radius: float = 0.6, band: tuple[float, float] = (-0.6, 0.9),
                    stop: float = 0.5, min_support: float = 0.5) -> np.ndarray:
    """Visible road height at ``centers`` from the background Gaussians.

    The Gaussians of a vertical column (within ``radius``) are composited
    top-down like a downward-looking depth render: each blocks
    ``alpha * exp(-d^2 / 2 sigma^2)`` of the remaining transmittance, ``d``
    its horizontal offset and ``sigma`` its horizontal extent.  The height
    where the transmittance falls below ``stop`` is the surface a camera
    sees.  3DGS road surfaces are a slab several decimetres thick, so the
    *lowest* layer of a column sits under the visible road; this is the top
    of the slab instead.  Only Gaussians within ``band`` of ``reference``
    (a coarse road height) take part, which keeps canopies, poles and most
    car bodies out.  Columns that never become opaque enough (total
    blocking < ``min_support``) are NaN.
    """
    from scipy.spatial import cKDTree
    splats = np.asarray(splats, dtype=np.float64)
    alpha = np.asarray(alpha, dtype=np.float64)
    s = np.sort(np.asarray(scales, dtype=np.float64), axis=1)
    sigma = np.clip(np.sqrt(0.5 * (s[:, 1] ** 2 + s[:, 2] ** 2)), 0.05, 1.0)
    tree = cKDTree(splats[:, :2])
    out = np.full(len(centers), np.nan)
    reach = radius + 0.5
    for i, idx in enumerate(tree.query_ball_point(np.asarray(centers)[:, :2], reach)):
        if not idx:
            continue
        idx = np.asarray(idx)
        z = splats[idx, 2]
        rel = z - reference[i]
        idx, z = idx[(rel >= band[0]) & (rel <= band[1])], z[(rel >= band[0]) & (rel <= band[1])]
        if not len(idx):
            continue
        d2 = np.sum((splats[idx, :2] - centers[i][:2]) ** 2, axis=1)
        a = np.minimum(0.99, alpha[idx] * np.exp(-0.5 * d2 / sigma[idx] ** 2))
        a[d2 > (radius + sigma[idx]) ** 2] = 0.0
        order = np.argsort(-z)
        T = np.cumprod(1.0 - a[order])
        if T[-1] > 1.0 - min_support:
            continue
        k = int(np.searchsorted(-T, -stop))          # first index with T <= stop
        out[i] = float(z[order][min(k, len(order) - 1)])
    return out


def _extrapolate(tree, centers: np.ndarray, z: np.ndarray, grid: np.ndarray, shape: tuple[int, int],
                 radius: float, default: np.ndarray, step: float = 2.0) -> np.ndarray:
    """Local-plane extrapolation of the surface cells onto ``grid``.

    Evaluated on a coarse ``step`` grid (Gaussian-weighted least-squares
    plane over the cells within ``radius``) and interpolated; ``default``
    where too few cells are near.  Follows slopes that a constant offset
    cannot.
    """
    from scipy.interpolate import RegularGridInterpolator
    ny, nx = shape
    gx, gy = grid[:nx, 0], grid[::nx, 1]
    cx = np.arange(gx[0], gx[-1] + step, step)
    cy = np.arange(gy[0], gy[-1] + step, step)
    coarse = np.stack(np.meshgrid(cx, cy), axis=-1).reshape(-1, 2)
    val = np.full(len(coarse), np.nan)
    sigma = 0.4 * radius
    for j, idx in enumerate(tree.query_ball_point(coarse, radius)):
        if len(idx) < 10:
            continue
        dxy = centers[idx] - coarse[j]
        spatial = np.exp(-0.5 * np.sum(dxy ** 2, axis=1) / sigma ** 2)
        A = np.column_stack([np.ones(len(idx)), dxy])
        weights = spatial.copy()
        target = z[idx]
        # Sparse/near-collinear cells cannot justify arbitrary cross-slopes.
        # Fit symmetrically around observed surface data, preserving real grades;
        # the logged route is not imposed as a ground-height constraint.
        for _ in range(4):
            normal = A.T @ (weights[:, None] * A)
            normal[1:, 1:] += np.eye(2) * max(1e-6, weights.sum() * 1e-6)
            coef = np.linalg.solve(normal, A.T @ (weights * target))
            slope = np.linalg.norm(coef[1:])
            if slope > MAX_GRADE:
                coef[1:] *= MAX_GRADE / slope
            intercepts = target - dxy @ coef[1:]
            order = np.argsort(intercepts)
            median = np.searchsorted(np.cumsum(spatial[order]), spatial.sum() / 2)
            coef[0] = intercepts[order[median]]
            residual = np.abs(target - A @ coef)
            weights = spatial * np.minimum(1.0, OUTLIER / np.maximum(residual, 1e-8))
        val[j] = coef[0]
    field = val.reshape(len(cy), len(cx))
    interp = RegularGridInterpolator((cy, cx), field, bounds_error=False, fill_value=np.nan)
    out = interp(grid[:, ::-1])
    missing = ~np.isfinite(out)
    out[missing] = default[missing]
    return out


def _fuse_surface(fallback: np.ndarray, grid: np.ndarray, surface: np.ndarray, drivable,
                  smooth: float = SURFACE_SMOOTH, final_filter: int = 3,
                  extrapolate: float = SURFACE_EXTRAPOLATE,
                  local_plane: bool = False) -> np.ndarray:
    """Height field from the rendered road cells, ``fallback`` where none are near."""
    from scipy.ndimage import uniform_filter
    from scipy.spatial import cKDTree
    ny, nx = fallback.shape
    centers, z = (surface_cells_local_plane(surface) if local_plane else surface_cells(surface))
    if drivable is not None and len(centers):
        road = np.asarray(drivable(centers), dtype=bool)
        if road.sum() >= 8:
            centers, z = centers[road], z[road]
    if len(centers) < 8:
        return fallback
    if smooth > 0:
        z = _smooth_cells(centers, z, radius=smooth, outlier=0.15)
    flat = fallback.reshape(-1)
    tree = cKDTree(centers)
    # Shift the fallback onto the rendered surface so the seams are level.
    fx = np.clip(((centers[:, 0] - grid[0, 0]) / RESOLUTION).round().astype(int), 0, nx - 1)
    fy = np.clip(((centers[:, 1] - grid[0, 1]) / RESOLUTION).round().astype(int), 0, ny - 1)
    shift = float(np.median(z - fallback[fy, fx]))
    k = min(8, len(centers))
    d, i = tree.query(grid, k=k, distance_upper_bound=SURFACE_REACH)
    d, i = np.atleast_2d(d.T).T, np.atleast_2d(i.T).T
    valid = np.isfinite(d)
    w = np.where(valid, 1.0 / np.maximum(d, 0.25) ** 2, 0.0)
    zi = np.where(valid, z[np.minimum(i, len(z) - 1)], 0.0)
    has = w.sum(1) > 0
    idw = np.where(has, (w * zi).sum(1) / np.maximum(w.sum(1), 1e-12), 0.0)
    nearest = np.where(has, d[:, 0], np.inf)
    if local_plane:
        idw, nearest = local_plane_surface(tree, centers, z, grid)
    blend = np.clip((SURFACE_REACH - nearest) / (0.5 * SURFACE_REACH), 0.0, 1.0)
    outside = flat + shift
    if extrapolate > 0:
        outside = _extrapolate(tree, centers, z, grid, (ny, nx), extrapolate, outside)
    fused = blend * idw + (1.0 - blend) * outside
    fused = fused.reshape(ny, nx)
    return uniform_filter(fused, size=final_filter, mode="nearest") if final_filter > 1 else fused


@dataclass
class GroundModel:
    origin: np.ndarray        # (2,) road-frame xy of grid cell (0, 0)
    resolution: float
    heights: np.ndarray       # (ny, nx) ground z in the road frame

    # ------------------------------------------------------------- build
    @classmethod
    def build(cls, splats: np.ndarray, route: np.ndarray, margin: float = 20.0,
              drivable=None, surface: np.ndarray | None = None, **fuse) -> "GroundModel":
        """``splats``: (N, 3) road-frame points; ``route``: (T, 3) logged
        rear-axle ground points (x, y, z) in the road frame; ``drivable``:
        optional ``fn((M, 2) xy) -> bool mask`` of the HD-map drivable area;
        ``surface``: optional (K, 3) road-frame samples of the visible road
        (rendered depth, see module docstring) – used wherever present."""
        from scipy.ndimage import uniform_filter
        from scipy.spatial import cKDTree

        centers, cell_z = _cell_ground(np.asarray(splats, dtype=np.float64))
        if drivable is not None and len(centers):
            road = np.asarray(drivable(centers), dtype=bool)
            if road.sum() >= 8:
                centers, cell_z = centers[road], cell_z[road]
        if len(centers):
            cell_z = _smooth_cells(centers, cell_z)
        route = np.asarray(route, dtype=np.float64)
        route_tree = cKDTree(route[:, :2])
        offset = 0.0
        if len(centers):
            d, idx = route_tree.query(centers)
            near = d < CORRIDOR
            if near.any():
                offset = float(np.median(cell_z[near] - route[idx[near], 2]))
        lo = np.minimum(route[:, :2].min(0), centers.min(0) if len(centers) else route[:, :2].min(0)) - margin
        hi = np.maximum(route[:, :2].max(0), centers.max(0) if len(centers) else route[:, :2].max(0)) + margin
        nx, ny = (np.ceil((hi - lo) / RESOLUTION).astype(int) + 1)
        gx = lo[0] + RESOLUTION * np.arange(nx)
        gy = lo[1] + RESOLUTION * np.arange(ny)
        grid = np.stack(np.meshgrid(gx, gy), axis=-1).reshape(-1, 2)

        d_route, i_route = route_tree.query(grid)
        corridor_z = route[i_route, 2] + offset
        fused = corridor_z.copy()
        if len(centers):
            cell_tree = cKDTree(centers)
            d_cell, i_cell = cell_tree.query(grid)
            splat_z = cell_z[i_cell]
            allowed = np.minimum(0.3 + MAX_SLOPE * np.maximum(d_route - CORRIDOR, 0.0), MAX_DEVIATION)
            weight = np.clip((d_route - CORRIDOR) / BLEND, 0.0, 1.0)
            weight[d_cell > 2.0 * CELL] = 0.0      # no splat support nearby
            # Estimates outside the plausible band are not road (canopies,
            # building bases, floaters): fall back to the corridor level
            # instead of clipping them to the band edge.
            weight[np.abs(splat_z - corridor_z) > allowed] = 0.0
            fused = (1.0 - weight) * corridor_z + weight * splat_z
        heights = uniform_filter(fused.reshape(ny, nx), size=7, mode="nearest")   # 3.5 m box
        if surface is not None and len(surface):
            heights = _fuse_surface(heights, grid, surface, drivable, **fuse)
        return cls(lo.astype(np.float64), RESOLUTION, heights)

    def anchored_to_route(self, route: np.ndarray, inner: float = 2.0, outer: float = 8.0,
                          smooth: float = 3.0) -> "GroundModel":
        """Route-anchored surface (ground v14).

        The logged ego trajectory is a direct measurement of where the wheels
        touched the road.  Rendered-road surfaces carry decimetre ripples along
        the route that tilt the body.  Here the height field keeps the
        reconstructed surface shape (cross-fall, off-route terrain) but its
        level along the route follows the logged contact profile: the residual
        (logged contact z - surface z), smoothed along arc length, is added
        with full weight within ``inner`` m of the route, fading to zero at
        ``outer`` m.  Constant offsets are left to the frame-0 mount calibration.
        """
        from scipy.ndimage import gaussian_filter1d
        from scipy.spatial import cKDTree
        route = np.asarray(route, dtype=np.float64)
        keep = np.r_[True, np.hypot(*np.diff(route[:, :2], axis=0).T) > 0.05]
        route = route[keep]
        if len(route) < 3:
            return self
        res = route[:, 2] - self.height(route[:, 0], route[:, 1])
        res -= np.median(res)
        spacing = float(np.median(np.hypot(*np.diff(route[:, :2], axis=0).T)))
        res = gaussian_filter1d(res, sigma=max(smooth / max(spacing, 1e-3), 0.5), mode="nearest")
        ny, nx = self.heights.shape
        gx = self.origin[0] + self.resolution * np.arange(nx)
        gy = self.origin[1] + self.resolution * np.arange(ny)
        grid = np.stack(np.meshgrid(gx, gy), axis=-1).reshape(-1, 2)
        d, i = cKDTree(route[:, :2]).query(grid)
        w = np.clip((outer - d) / max(outer - inner, 1e-6), 0.0, 1.0)
        heights = self.heights + (w * res[i]).reshape(ny, nx)
        return GroundModel(self.origin.copy(), self.resolution, heights)

    # ------------------------------------------------------------ caching
    def save(self, path: Path) -> None:
        np.savez_compressed(path, origin=self.origin, resolution=self.resolution,
                            heights=self.heights.astype(np.float32))

    @classmethod
    def load(cls, path: Path) -> "GroundModel":
        data = np.load(path)
        return cls(data["origin"].astype(np.float64), float(data["resolution"]),
                   data["heights"].astype(np.float64))

    # ------------------------------------------------------------- query
    def height(self, x, y):
        """Ground z at road-frame (x, y); scalars or arrays, bilinear."""
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        ny, nx = self.heights.shape
        fx = np.clip((x - self.origin[0]) / self.resolution, 0, nx - 1.000001)
        fy = np.clip((y - self.origin[1]) / self.resolution, 0, ny - 1.000001)
        ix, iy = np.floor(fx).astype(int), np.floor(fy).astype(int)
        tx, ty = fx - ix, fy - iy
        h = self.heights
        z = ((1 - tx) * (1 - ty) * h[iy, ix] + tx * (1 - ty) * h[iy, ix + 1]
             + (1 - tx) * ty * h[iy + 1, ix] + tx * ty * h[iy + 1, ix + 1])
        return float(z) if z.ndim == 0 else z

    def body_heights(self, sigma: float = BODY_SIGMA) -> "GroundModel":
        """The height field low-passed with a ``sigma`` (m) Gaussian (cached).

        Reconstructed ground has centimetre-level noise at sub-metre scale
        that real tarmac does not; a vehicle body (tyres, suspension) does
        not follow it either.
        """
        cache = self.__dict__.setdefault("_smoothed", {})
        if sigma not in cache:
            from scipy.ndimage import gaussian_filter
            h = gaussian_filter(self.heights, sigma / self.resolution, mode="nearest") if sigma > 0 else self.heights
            cache[sigma] = GroundModel(self.origin, self.resolution, h)
        return cache[sigma]

    def attitude(self, x: float, y: float, yaw: float, wheelbase: float,
                 track: float, pad: float = BODY_PAD, sigma: float = BODY_SIGMA) -> tuple[float, float, float]:
        """(z, pitch, roll) of a vehicle whose rear axle is at (x, y).

        A plane is least-squares fitted to the (``sigma``-smoothed) ground
        over the footprint – the wheelbase extended by ``pad`` at both ends
        times the track – and evaluated at the rear axle.  Pitch is positive
        nose down (rotation about +y), roll positive right side down.  With
        ``pad=0, sigma=0`` this is close to sampling under the four wheels.
        """
        c, s = math.cos(yaw), math.sin(yaw)
        half = 0.5 * track
        u, v = np.meshgrid(np.linspace(-pad, wheelbase + pad, 9), np.linspace(-half, half, 5))
        u, v = u.ravel(), v.ravel()
        z = self.body_heights(sigma).height(x + u * c - v * s, y + u * s + v * c)
        A = np.column_stack([np.ones_like(u), u, v])
        z0, dz_du, dz_dv = np.linalg.lstsq(A, z, rcond=None)[0]
        limit = math.atan(MAX_GRADE)
        pitch = min(max(-math.atan(dz_du), -limit), limit)
        roll = min(max(math.atan(dz_dv * math.cos(pitch)), -limit), limit)
        return float(z0), pitch, roll

    def footprint_plane(self, x: float, y: float, yaw: float, length: float,
                        width: float) -> tuple[float, float, float]:
        """Fit the actual support footprint, including road crossfall.

        This field is independent of the body low-pass filter: inserted assets
        should touch the visible road, rather than a smoothed axle profile.
        """
        c, s = math.cos(yaw), math.sin(yaw)
        u, v = np.meshgrid(np.linspace(-.4*length, .4*length, 3),
                           np.linspace(-.4*width, .4*width, 3))
        u, v = u.ravel(), v.ravel()
        z = self.height(x + c*u - s*v, y + s*u + c*v)
        h, du, dv = np.linalg.lstsq(np.column_stack([np.ones_like(u), u, v]), z, rcond=None)[0]
        limit = math.atan(MAX_GRADE)
        pitch = float(np.clip(-math.atan(du), -limit, limit))
        roll = float(np.clip(math.atan(dv*math.cos(pitch)), -limit, limit))
        return float(h), pitch, roll
