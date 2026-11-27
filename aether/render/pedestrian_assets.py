"""Animatable Gaussian pedestrians for DriveStudio ``SMPLNodes``.

A reconstructed pedestrian in OmniRe/DriveStudio is 6890 Gaussians bound to
the SMPL vertices in a canonical "da-pose", skinned per frame by 24 joint
rotations (root orientation + 23 body joints) and translated by a per-frame
offset.  Everything that depends on the person is canonical, so it can be
cut out of one scene and dropped into another:

``GaussianPedestrianAsset``
    The person: Gaussian parameters plus the per-person skinning data of
    ``SMPLTemplate`` (``J_canonical``, ``W``, ``A0_inv`` and, when the scene
    was trained with it, the voxel skinning-correction field).

``PedestrianMotion``
    A walking clip cut from a reconstructed pedestrian: body pose per frame,
    root orientation *relative to the walking direction*, and arc length, so
    it can be replayed along any path at any speed (looped when a clean loop
    point exists).

``ExternalPedestrianPool``
    Appends assets as new ``SMPLNodes`` instances of a loaded scene.  Works
    for checkpoints with or without reconstructed humans.

Rotations about the scene's up axis are used throughout, so the scene frame
does not need to be exactly z-up.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

SMPL_POINTS = 6890
ASSET_FORMAT = "aether.gaussian_pedestrian.v1"
MOTION_FORMAT = "aether.pedestrian_motion.v1"
GAUSSIAN_NAMES = ("_means", "_features_dc", "_features_rest", "_opacities", "_scales", "_quats")
TEMPLATE_NAMES = ("J_canonical", "W", "A0_inv", "j0_t", "init_beta")
VOXEL_NAMES = ("lbs_voxel_base", "voxel_w_correction", "offset", "scale")


# --------------------------------------------------------------------------- #
# Quaternion helpers (scalar first, numpy)
# --------------------------------------------------------------------------- #
def quat_normalize(q: np.ndarray) -> np.ndarray:
    return q / np.linalg.norm(q, axis=-1, keepdims=True).clip(1e-12)


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack([aw * bw - ax * bx - ay * by - az * bz,
                     aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw], axis=-1)


def quat_axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = np.asarray(axis, float) / max(np.linalg.norm(axis), 1e-12)
    return np.concatenate([[math.cos(angle / 2)], math.sin(angle / 2) * axis])


def quat_nlerp(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    """Normalised lerp on the shorter arc (per quaternion, broadcast)."""
    sign = np.where(np.sum(a * b, axis=-1, keepdims=True) < 0, -1.0, 1.0)
    return quat_normalize((1 - t) * a + t * sign * b)


def plane_basis(up: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(up, e1, e2): e1 is the scene x axis projected on the ground plane."""
    up = np.asarray(up, float) / np.linalg.norm(up)
    x = np.array([1.0, 0.0, 0.0])
    if abs(x @ up) > 0.9:
        x = np.array([0.0, 1.0, 0.0])
    e1 = x - (x @ up) * up
    e1 /= np.linalg.norm(e1)
    return up, e1, np.cross(up, e1)


def heading_of(direction: np.ndarray, up: np.ndarray) -> float:
    _, e1, e2 = plane_basis(up)
    return float(math.atan2(direction @ e2, direction @ e1))


def quat_conj(q: np.ndarray) -> np.ndarray:
    return np.asarray(q, float) * np.array([1.0, -1.0, -1.0, -1.0])


def quat_from_matrix(R: np.ndarray) -> np.ndarray:
    """Scalar-first unit quaternion of a 3x3 rotation matrix."""
    R = np.asarray(R, float)
    tr = np.trace(R)
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    return quat_normalize(np.array(q))


def basis_quat(up: np.ndarray) -> np.ndarray:
    """Rotation from the canonical frame (x = heading 0, y = left, z = up) to the scene."""
    up, e1, e2 = plane_basis(up)
    return quat_from_matrix(np.column_stack([e1, e2, up]))


# --------------------------------------------------------------------------- #
# Motion
# --------------------------------------------------------------------------- #
@dataclass
class PedestrianMotion:
    rel_root: np.ndarray        # (T, 4) root orientation relative to the walking heading
    body: np.ndarray            # (T, 23, 4) body joint quaternions
    arc: np.ndarray             # (T,) metres walked since the first frame
    frame_dt: float
    cyclic: bool
    source: str = ""

    @property
    def length(self) -> float:
        return float(self.arc[-1])

    @property
    def speed(self) -> float:
        dur = (len(self.arc) - 1) * self.frame_dt
        return self.length / dur if dur > 0 else 0.0

    def pose_at(self, distance: float) -> tuple[np.ndarray, np.ndarray]:
        """(rel_root, body) after walking ``distance`` metres along the clip."""
        if self.length <= 1e-6:
            return self.rel_root[0], self.body[0]
        d = distance % self.length if self.cyclic else float(np.clip(distance, 0, self.length))
        k = int(np.clip(np.searchsorted(self.arc, d, side="right") - 1, 0, len(self.arc) - 2))
        span = max(self.arc[k + 1] - self.arc[k], 1e-9)
        t = float(np.clip((d - self.arc[k]) / span, 0.0, 1.0))
        return (quat_nlerp(self.rel_root[k], self.rel_root[k + 1], t),
                quat_nlerp(self.body[k], self.body[k + 1], t))

    def standing(self) -> tuple[np.ndarray, np.ndarray]:
        """Pose of the slowest frame, used while a pedestrian waits."""
        if len(self.arc) < 2:
            return self.rel_root[0], self.body[0]
        k = int(np.argmin(np.diff(self.arc)))
        return self.rel_root[k], self.body[k]

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, format=MOTION_FORMAT, rel_root=self.rel_root, body=self.body,
                            arc=self.arc, frame_dt=self.frame_dt, cyclic=self.cyclic,
                            source=self.source)
        return path

    @classmethod
    def load(cls, path: str | Path) -> "PedestrianMotion":
        d = np.load(path, allow_pickle=False)
        if str(d["format"]) != MOTION_FORMAT:
            raise ValueError(f"{path}: not a pedestrian motion file")
        return cls(d["rel_root"].astype(np.float64), d["body"].astype(np.float64),
                   d["arc"].astype(np.float64), float(d["frame_dt"]), bool(d["cyclic"]),
                   str(d["source"]))


def _pose_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Mean (1 - |<qa, qb>|) over joints."""
    return float(np.mean(1.0 - np.abs(np.sum(a * b, axis=-1))))


def motion_from_track(root: np.ndarray, body: np.ndarray, trans: np.ndarray, frame_dt: float,
                      up: np.ndarray, min_length: float = 2.0, smooth_s: float = 0.5,
                      loop_tolerance: float = 0.02, source: str = "") -> PedestrianMotion | None:
    """Cut a retargetable walking clip from one recorded pedestrian track.

    ``root`` (T, 4), ``body`` (T, 23, 4), ``trans`` (T, 3) over consecutive
    visible frames, in the scene frame.  Returns ``None`` if the person
    walks less than ``min_length`` metres.
    """
    root, body = quat_normalize(np.asarray(root, float)), quat_normalize(np.asarray(body, float))
    trans = np.asarray(trans, float)
    up, e1, e2 = plane_basis(up)
    flat = trans - np.outer(trans @ up, up)
    steps = np.linalg.norm(np.diff(flat, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(steps)])
    if arc[-1] < min_length or len(arc) < 4:
        return None
    w = max(1, int(round(smooth_s / frame_dt / 2)))
    to_canonical = quat_conj(basis_quat(up))
    rel = np.empty_like(root)
    for k in range(len(root)):
        a, b = max(0, k - w), min(len(root) - 1, k + w)
        v = flat[b] - flat[a]
        if np.linalg.norm(v) < 1e-3:              # standing: keep the previous heading
            h = rel_heading if k else heading_of(flat[-1] - flat[0], up)
        else:
            h = math.atan2(v @ e2, v @ e1)
        rel_heading = h
        # Undo the heading, then express in the canonical frame so the clip
        # can be replayed in scenes with a different axis convention.
        rel[k] = quat_mul(to_canonical, quat_mul(quat_axis_angle(up, -h), root[k]))
    # Loop point: the frame (after >= 1 s) whose pose best matches frame 0.
    min_gap = max(3, int(round(1.0 / frame_dt)))
    end, cyclic = len(arc) - 1, False
    if len(arc) > min_gap + 1:
        cost = [_pose_distance(body[0], body[k]) for k in range(min_gap, len(arc))]
        best = int(np.argmin(cost)) + min_gap
        if cost[best - min_gap] <= loop_tolerance and arc[best] >= min_length * 0.5:
            end, cyclic = best, True
    if cyclic:
        # Close the loop on frame 0 so playback wraps seamlessly.
        return PedestrianMotion(np.concatenate([rel[:end], rel[:1]]),
                                np.concatenate([body[:end], body[:1]]),
                                arc[:end + 1].copy(), frame_dt, True, source)
    return PedestrianMotion(rel, body, arc, frame_dt, False, source)


def world_root(motion_rel: np.ndarray, heading: float, up: np.ndarray) -> np.ndarray:
    """Scene-frame root orientation for walking towards ``heading`` (radians about ``up``)."""
    return quat_normalize(quat_mul(quat_axis_angle(up, heading), quat_mul(basis_quat(up), motion_rel)))


# SMPL body-pose joint indices (23 joints after the root).
_J = {"l_hip": 0, "r_hip": 1, "spine1": 2, "l_knee": 3, "r_knee": 4, "spine2": 5, "l_ankle": 6,
      "r_ankle": 7, "spine3": 8, "neck": 11, "l_shoulder": 15, "r_shoulder": 16, "l_elbow": 17,
      "r_elbow": 18}


def procedural_walk(speed: float = 1.3, cycle_s: float = 1.1, frame_dt: float = 0.05,
                    hip_deg: float = 25.0, knee_deg: float = 55.0, arm_deg: float = 18.0) -> PedestrianMotion:
    """A simple, looped SMPL walk cycle (stand-in until captured motion is available).

    SMPL rest pose: y up, z forward, x to the body's left; hips and knees
    flex about x, arms are lowered from the T-pose about z.
    """
    n = max(8, int(round(cycle_s / frame_dt)))
    # SMPL axes -> canonical (x heading, y left, z up): x_s->y, y_s->z, z_s->x.
    smpl_to_canonical = quat_from_matrix(np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]))
    rel = np.tile(smpl_to_canonical, (n + 1, 1))
    body = np.tile([1.0, 0, 0, 0], (n + 1, 23, 1))
    ax = np.array([1.0, 0, 0])
    lower_l = quat_axis_angle([0, 0, 1], math.radians(-72))
    lower_r = quat_axis_angle([0, 0, 1], math.radians(72))
    for k in range(n + 1):
        ph = 2 * math.pi * k / n
        s = math.sin(ph)
        body[k, _J["l_hip"]] = quat_axis_angle(ax, -math.radians(hip_deg) * s)
        body[k, _J["r_hip"]] = quat_axis_angle(ax, math.radians(hip_deg) * s)
        # Knee bends during swing (the leg moving forward).
        body[k, _J["l_knee"]] = quat_axis_angle(ax, math.radians(knee_deg) * max(0.0, math.sin(ph + 0.6)) ** 2)
        body[k, _J["r_knee"]] = quat_axis_angle(ax, math.radians(knee_deg) * max(0.0, -math.sin(ph + 0.6)) ** 2)
        body[k, _J["l_ankle"]] = quat_axis_angle(ax, math.radians(8) * s)
        body[k, _J["r_ankle"]] = quat_axis_angle(ax, -math.radians(8) * s)
        # Arms down, swinging opposite to the same-side leg; elbows slightly bent.
        body[k, _J["l_shoulder"]] = quat_mul(quat_axis_angle(ax, math.radians(arm_deg) * s), lower_l)
        body[k, _J["r_shoulder"]] = quat_mul(quat_axis_angle(ax, -math.radians(arm_deg) * s), lower_r)
        body[k, _J["l_elbow"]] = quat_axis_angle([0, 1, 0], math.radians(15))
        body[k, _J["r_elbow"]] = quat_axis_angle([0, 1, 0], math.radians(-15))
    arc = speed * frame_dt * np.arange(n + 1)
    return PedestrianMotion(rel, body, arc, frame_dt, True, "procedural_walk")


# --------------------------------------------------------------------------- #
# Asset
# --------------------------------------------------------------------------- #
@dataclass
class GaussianPedestrianAsset:
    gaussians: dict[str, torch.Tensor]          # GAUSSIAN_NAMES -> (6890, ...)
    template: dict[str, torch.Tensor]           # TEMPLATE_NAMES (per person, no batch dim)
    voxel: dict[str, torch.Tensor] | None       # VOXEL_NAMES (per person) or None
    size: tuple[float, float, float]
    source: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    def save(self, model_dir: str | Path) -> Path:
        root = Path(model_dir)
        root.mkdir(parents=True, exist_ok=True)
        path = root / "pedestrian.pt"
        torch.save({"format": ASSET_FORMAT, "size": list(self.size), "source": self.source,
                    "meta": self.meta,
                    "gaussians": {k: v.detach().cpu().contiguous() for k, v in self.gaussians.items()},
                    "template": {k: v.detach().cpu().contiguous() for k, v in self.template.items()},
                    "voxel": None if self.voxel is None else
                    {k: v.detach().cpu().contiguous() for k, v in self.voxel.items()}}, path)
        return path

    @classmethod
    def load(cls, path: str | Path) -> "GaussianPedestrianAsset":
        path = Path(path)
        if path.is_dir():
            path = path / "pedestrian.pt"
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if payload.get("format") != ASSET_FORMAT:
            raise ValueError(f"{path}: unsupported pedestrian asset format {payload.get('format')!r}")
        g = payload["gaussians"]
        missing = [k for k in GAUSSIAN_NAMES if k not in g]
        if missing:
            raise ValueError(f"{path}: missing Gaussian tensors {missing}")
        for k in GAUSSIAN_NAMES:
            if g[k].shape[0] % SMPL_POINTS:
                raise ValueError(f"{path}: {k} has {g[k].shape[0]} rows, expected a multiple of {SMPL_POINTS}")
        return cls(g, payload["template"], payload.get("voxel"), tuple(payload["size"]),
                   payload.get("source", str(path)), payload.get("meta", {}))

    @property
    def chunks(self) -> int:
        """Number of ``SMPLNodes`` instances the asset occupies.

        ``SMPLNodes`` binds exactly 6890 Gaussians to one person.  Dense
        assets (e.g. built from textured scans, ``tools/bedlam_pedestrians``)
        are split into chunks of 6890 that are posed together; the template
        then carries one skinning-weight table per chunk (``W``: (K, 6890, 24))."""
        return int(self.gaussians["_means"].shape[0] // SMPL_POINTS)

    def split(self) -> list["GaussianPedestrianAsset"]:
        """One single-instance asset per chunk (all sharing the skeleton)."""
        k = self.chunks
        if k == 1:
            return [self]
        out = []
        for i in range(k):
            sl = slice(i * SMPL_POINTS, (i + 1) * SMPL_POINTS)
            template = {n: (v[i] if n == "W" and v.dim() == 3 else v) for n, v in self.template.items()}
            out.append(GaussianPedestrianAsset({n: v[sl] for n, v in self.gaussians.items()}, template,
                                               self.voxel, self.size, f"{self.source}#{i}", self.meta))
        return out

    @classmethod
    def extract(cls, model: Any, instance: int, source: str = "") -> "GaussianPedestrianAsset":
        """Copy reconstructed person ``instance`` out of a loaded ``SMPLNodes``."""
        mask = model.point_ids[..., 0] == int(instance)
        if int(mask.sum()) != SMPL_POINTS:
            raise ValueError(f"SMPLNodes instance {instance} has {int(mask.sum())} points")
        gaussians = {k: getattr(model, k).detach()[mask].cpu().clone() for k in GAUSSIAN_NAMES}
        t = model.template
        template = {k: getattr(t, k)[int(instance)].detach().cpu().clone()
                    for k in TEMPLATE_NAMES if hasattr(t, k)}
        voxel = None
        if getattr(model, "use_voxel_deformer", False):
            vd = t.voxel_deformer
            voxel = {k: getattr(vd, k)[int(instance)].detach().cpu().clone() for k in VOXEL_NAMES}
        size = tuple(float(v) for v in model.instances_size[int(instance)].detach().cpu().tolist())
        return cls(gaussians, template, voxel, size, source or f"SMPLNodes:{instance}")


# --------------------------------------------------------------------------- #
# Pool
# --------------------------------------------------------------------------- #
def _cat_attr(owner: Any, name: str, extra: torch.Tensor) -> None:
    old = getattr(owner, name)
    new = torch.cat((old.detach(), extra.to(old.device, old.dtype)), dim=0)
    if isinstance(old, nn.Parameter):
        new = nn.Parameter(new, requires_grad=old.requires_grad)
    if name in getattr(owner, "_buffers", {}):
        owner._buffers[name] = new
    else:
        setattr(owner, name, new)


class ExternalPedestrianPool:
    """Append pedestrian assets to a loaded scene's ``SMPLNodes``.

    New instances get ids ``original_count .. original_count + K - 1`` and
    are invisible until posed with :meth:`pose_tensors` through the
    renderer's actor and body-pose overrides.
    """

    def __init__(self, renderer: Any, assets: list[GaussianPedestrianAsset],
                 hide_originals: bool = False) -> None:
        if not assets:
            raise ValueError("pedestrian pool needs at least one asset")
        groups = [a.split() for a in assets]
        assets = [c for g in groups for c in g]
        model = renderer.trainer.models.get("SMPLNodes")
        if model is None:
            raise RuntimeError(
                "scene has no SMPLNodes model (or it was excluded): pedestrians need the "
                "SMPL body model; do not exclude SMPLNodes when pedestrians are configured")
        self.renderer, self.model, self.assets = renderer, model, list(assets)
        self.device = model.device if hasattr(model, "device") else torch.device("cuda")
        self.num_frames = int(renderer.num_frames)
        initialised = hasattr(model, "instances_fv") and hasattr(model, "point_ids")
        self.original_count = int(model.instances_fv.shape[1]) if initialised else 0
        self._check(model, assets, initialised)
        if initialised:
            self._append(model, assets)
        else:
            self._initialise(model, assets)
        # one leader instance per requested asset; dense assets own several
        # consecutive instances (``members``) that are always posed together
        self.instance_ids, self.members, nxt = [], {}, self.original_count
        for g in groups:
            ids = list(range(nxt, nxt + len(g)))
            self.instance_ids.append(ids[0])
            self.members[ids[0]] = ids
            nxt += len(g)
        self.instance_ids = tuple(self.instance_ids)
        if hide_originals and self.original_count:
            with torch.no_grad():
                model.instances_fv[:, :self.original_count] = False

    # ------------------------------------------------------------ building
    @staticmethod
    def _check(model, assets, initialised: bool) -> None:
        voxel = bool(getattr(model, "use_voxel_deformer", False))
        for a in assets:
            if (a.voxel is not None) != voxel:
                raise ValueError(f"asset {a.source}: voxel skinning {'missing' if voxel else 'present'} "
                                 f"but the scene uses_voxel_deformer={voxel}")
            if initialised:
                for k in GAUSSIAN_NAMES:
                    want = tuple(getattr(model, k).shape[1:])
                    if tuple(a.gaussians[k].shape[1:]) != want:
                        raise ValueError(f"asset {a.source}: {k} shape {tuple(a.gaussians[k].shape)} "
                                         f"does not match the scene ({want}); different training config?")

    def _pose_buffers(self, count: int):
        f = self.num_frames
        trans = torch.zeros((f, count, 3), device=self.device)
        root = torch.zeros((f, count, 1, 4), device=self.device)
        root[..., 0] = 1.0
        body = torch.zeros((f, count, 23, 4), device=self.device)
        body[..., 0] = 1.0
        fv = torch.zeros((f, count), dtype=torch.bool, device=self.device)
        return trans, root, body, fv

    def _append(self, model, assets) -> None:
        k, n0 = len(assets), self.original_count
        with torch.no_grad():
            for name in GAUSSIAN_NAMES:
                _cat_attr(model, name, torch.cat([a.gaussians[name] for a in assets]))
            ids = torch.cat([torch.full((SMPL_POINTS, 1), n0 + i, dtype=torch.long) for i in range(k)])
            model.point_ids = torch.cat((model.point_ids, ids.to(model.point_ids.device)), dim=0)
            trans, root, body, fv = self._pose_buffers(k)
            model.instances_trans = nn.Parameter(torch.cat((model.instances_trans.detach(), trans), 1),
                                                 requires_grad=False)
            model.instances_quats = nn.Parameter(torch.cat((model.instances_quats.detach(), root), 1),
                                                 requires_grad=False)
            model.smpl_qauts = nn.Parameter(torch.cat((model.smpl_qauts.detach(), body), 1),
                                            requires_grad=False)
            model.instances_fv = torch.cat((model.instances_fv, fv), dim=1)
            sizes = torch.tensor([a.size for a in assets], dtype=torch.float32)
            model.instances_size = torch.cat((model.instances_size, sizes.to(model.instances_size.device)), 0)
            t = model.template
            for name in TEMPLATE_NAMES:
                if hasattr(t, name) and all(name in a.template for a in assets):
                    _cat_attr(t, name, torch.stack([a.template[name] for a in assets]))
            t.num_human += k
            if getattr(model, "use_voxel_deformer", False):
                for name in VOXEL_NAMES:
                    _cat_attr(t.voxel_deformer, name, torch.stack([a.voxel[name] for a in assets]))
            self._refresh(model)

    def _initialise(self, model, assets) -> None:
        """Set up an ``SMPLNodes`` that the checkpoint left empty."""
        import os
        from aether.paths import DRIVESTUDIO_ROOT
        from models.human_body import SMPLTemplate     # drivestudio, on sys.path via the renderer
        k = len(assets)
        prev = os.getcwd()
        os.chdir(str(DRIVESTUDIO_ROOT))
        try:
            template = SMPLTemplate(smpl_model_path="smpl_models/SMPL_NEUTRAL.pkl", num_human=k,
                                    init_beta=torch.zeros(k, 10), cano_pose_type="da_pose",
                                    use_voxel_deformer=bool(getattr(model, "use_voxel_deformer", False)),
                                    is_resume=True)
        finally:
            os.chdir(prev)
        with torch.no_grad():
            for name in TEMPLATE_NAMES:
                if hasattr(template, name) and all(name in a.template for a in assets):
                    template._buffers[name] = torch.stack([a.template[name] for a in assets]).float()
            if getattr(model, "use_voxel_deformer", False):
                vd = template.voxel_deformer
                vd.enable_voxel_correction()
                for name in VOXEL_NAMES:
                    value = torch.stack([a.voxel[name] for a in assets]).float()
                    if isinstance(getattr(vd, name), nn.Parameter):
                        setattr(vd, name, nn.Parameter(value, requires_grad=False))
                    elif name in vd._buffers:
                        vd._buffers[name] = value
                    else:
                        setattr(vd, name, value)
            model.template = template.to(self.device)
            for name in GAUSSIAN_NAMES:
                value = torch.cat([a.gaussians[name] for a in assets]).float().to(self.device)
                setattr(model, name, nn.Parameter(value, requires_grad=False))
            model.point_ids = torch.cat([torch.full((SMPL_POINTS, 1), i, dtype=torch.long)
                                         for i in range(k)]).to(self.device)
            trans, root, body, fv = self._pose_buffers(k)
            model.instances_trans = nn.Parameter(trans, requires_grad=False)
            model.instances_quats = nn.Parameter(root, requires_grad=False)
            model.smpl_qauts = nn.Parameter(body, requires_grad=False)
            model.instances_fv = fv
            model.instances_size = torch.tensor([a.size for a in assets], dtype=torch.float32,
                                                device=self.device)
            self._refresh(model)
        # DriveStudio drops a class missing from the checkpoint from the
        # trainer's render list; put it back so cameras see the pedestrians.
        trainer = self.renderer.trainer
        if "SMPLNodes" not in trainer.gaussian_classes:
            from models.trainers.scene_graph import GSModelType
            trainer.gaussian_classes["SMPLNodes"] = GSModelType.SMPLNodes

    @staticmethod
    def _refresh(model) -> None:
        if hasattr(model, "update_knn"):
            try:
                model.update_knn(model._means)
            except Exception:          # knn is only used by training regularisers
                pass
        for attr in ("_gs_cache", "filter_mask"):
            if hasattr(model, attr):
                try:
                    delattr(model, attr)
                except AttributeError:
                    pass

    # ------------------------------------------------------------- posing
    @torch.no_grad()
    def lowest_point_offset(self, instance: int, root_wxyz: np.ndarray, body_wxyz: np.ndarray) -> np.ndarray:
        """Deformed-vertex offset (3,) from the instance origin to its lowest
        point and bounding-box centre, in the scene frame (before translation).

        Returns ``[cx, cy, cz_min]`` of the posed canonical body.
        """
        model = self.model
        theta = torch.as_tensor(np.concatenate([root_wxyz[None], body_wxyz]), dtype=torch.float32,
                                device=self.device)[None]
        theta = theta / theta.norm(dim=-1, keepdim=True)
        mask = torch.zeros(model.template.num_human, dtype=torch.bool, device=self.device)
        mask[int(instance)] = True
        pts = model._means.detach().reshape(-1, SMPL_POINTS, 3)
        xyz = pts if getattr(model, "use_voxel_deformer", False) else None
        W, A = model.template(masked_theta=theta, instances_mask=mask, xyz_canonical=xyz)
        T = torch.einsum("bnj,bjrc->bnrc", W, A)
        v = torch.einsum("bnij,bnj->bni", T[..., :3, :3], pts[mask]) + T[..., :3, 3]
        return v[0].cpu().numpy()

    @torch.no_grad()
    def joint_height(self, instance: int, root_wxyz: np.ndarray, body_wxyz: np.ndarray,
                     joint: int, up: np.ndarray) -> float:
        """Height of SMPL ``joint`` (Gaussians it dominates) above the posed
        body's lowest point."""
        v = self.lowest_point_offset(instance, root_wxyz, body_wxyz)
        up = np.asarray(up, float) / np.linalg.norm(up)
        W = self.model.template.W[int(instance)].detach().cpu().numpy()
        sel = W[:, joint] > 0.6
        h = v @ up
        return float(h[sel].mean() - h.min()) if sel.any() else float(h.max() - h.min()) * 0.5

    def place(self, instance: int, root_wxyz: np.ndarray, body_wxyz: np.ndarray,
              ground_point: np.ndarray, up: np.ndarray) -> np.ndarray:
        """Translation that puts the posed body's footprint centre on
        ``ground_point`` with the lowest vertex touching the ground."""
        v = self.lowest_point_offset(instance, root_wxyz, body_wxyz)
        up = np.asarray(up, float) / np.linalg.norm(up)
        height = v @ up
        flat_centre = v.mean(axis=0) - (v.mean(axis=0) @ up) * up
        g_flat = ground_point - (ground_point @ up) * up
        return g_flat - flat_centre + (ground_point @ up - height.min()) * up


__all__ = ["GaussianPedestrianAsset", "PedestrianMotion", "ExternalPedestrianPool",
           "motion_from_track", "procedural_walk", "world_root", "heading_of", "plane_basis",
           "basis_quat", "quat_mul", "quat_axis_angle", "quat_from_matrix", "SMPL_POINTS"]
