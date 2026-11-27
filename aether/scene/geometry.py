"""Road frame, logged ego track, ground model and calibrated camera mounts.

Built once per scene from the bundle and the reconstruction's background
splats (see :mod:`aether.scene.ground`).
"""
from __future__ import annotations

import os

from dataclasses import dataclass
import hashlib
import math
import json

import numpy as np

from ..geometry.frames import pose2d, yaw_of
from ..vehicle.profile import VehicleProfile
from ..paths import REPO_ROOT
from .bundle import SceneBundle
from .ground import GroundModel


@dataclass
class LoggedTrack:
    """Recorded ego motion in the road frame (rear axle on the ground)."""

    t: np.ndarray        # (T,) seconds
    x: np.ndarray
    y: np.ndarray
    yaw: np.ndarray

    @property
    def xy(self) -> np.ndarray:
        return np.column_stack([self.x, self.y])

    def speed(self) -> np.ndarray:
        d = np.hypot(np.diff(self.x), np.diff(self.y)) / np.diff(self.t)
        return np.concatenate([d[:1], d]) if len(d) else np.zeros(1)


def logged_track(bundle: SceneBundle) -> LoggedTrack:
    """Rear-axle track in the road frame from the bundle log alone.

    Only x, y, yaw – the ground height needs the splats (see SceneGeometry).
    """
    R = np.eye(4)
    R[:3, :3] = bundle.frame.scene_from_road
    poses = np.einsum("ij,tjk,kl->til", np.linalg.inv(R), bundle.log.anchor,
                      np.linalg.inv(bundle.anchor_mount))
    yaw = np.unwrap([yaw_of(p[:3, :3]) for p in poses])
    return LoggedTrack(np.arange(len(poses)) * bundle.frame_dt, poses[:, 0, 3].copy(),
                       poses[:, 1, 3].copy(), np.asarray(yaw))


def logged_centers(bundle: SceneBundle, vehicle: str | None = None) -> np.ndarray:
    """(T, 2) logged vehicle-box centres (route used for progress / commands)."""
    from ..vehicle.profile import load_profile
    track = logged_track(bundle)
    off = load_profile(vehicle or bundle.vehicle).center_offset
    return np.column_stack([track.x + off * np.cos(track.yaw), track.y + off * np.sin(track.yaw)])



class SceneGeometry:
    def __init__(self, bundle: SceneBundle, profile: VehicleProfile, splats_scene: np.ndarray,
                 cache: bool = True, surface_fn=None, ground_options: dict | None = None,
                 ground_method: str | None = None, surface_identity: str | None = None) -> None:
        """``surface_fn``: optional ``() -> (N, 3)`` scene-frame samples of the
        visible road (rendered depth); called only when the cached ground
        model is missing or stale."""
        self.bundle = bundle
        self.profile = profile
        frame = bundle.frame
        log = bundle.log
        R = frame.scene_from_road
        # Provisional road frame: rotation fixed by the dataset convention,
        # origin at the anchor sensor at frame 0.
        provisional = np.eye(4)
        provisional[:3, :3] = R
        prov_inv = np.linalg.inv(provisional)
        vehicle_from_anchor = bundle.anchor_mount
        anchor_from_vehicle = np.linalg.inv(vehicle_from_anchor)
        vehicles = np.einsum("ij,tjk,kl->til", prov_inv, log.anchor, anchor_from_vehicle)
        route = vehicles[:, :3, 3]
        splats_road = (np.asarray(splats_scene, dtype=np.float64) @ R)  # R^T p

        ground = None
        # AETHER_GROUND=v6: the pre-v7 ground (no rendered road surface), for ablations
        method = ground_method or os.environ.get('AETHER_GROUND','v14') or 'v14'
        self.method=method
        if method not in ('v6','v8','v9','v10','v11','v12','v13','v14'):
            raise ValueError('Use v6, v8, ..., v14. Reproduce legacy v7 with its frozen checkout.')
        v6 = method == 'v6'
        key = self._cache_key(bundle, splats_scene, ground_options, method,surface_identity)
        # Derived caches belong to this method/reconstruction fingerprint. Never
        # replace the original scene or the immutable v2 bundle's ground cache.
        directory = REPO_ROOT/'outputs/derived/ground'/method/bundle.id
        cache_path = directory/f'{key}.npz'
        self.cache_path = cache_path
        if cache and cache_path.is_file():
            data = np.load(cache_path)
            if str(data.get("key", "")) == key:
                ground = GroundModel(data["origin"], float(data["resolution"]), data["heights"])
        if ground is None:
            hdmap = bundle.hdmap
            drivable = None
            if hdmap is not None and hdmap.drivable is not None:
                drivable = lambda xy: hdmap.outside_distance(xy) < 1.0   # noqa: E731
            surface = None
            if surface_fn is not None and not v6:
                samples = np.asarray(surface_fn(), dtype=np.float64)
                surface = samples @ R if len(samples) else None
            ground = GroundModel.build(splats_road, route, drivable=drivable, surface=surface,
                                       **(ground_options or {}))
            if method == 'v14':
                ground = ground.anchored_to_route(route)
            if cache:
                directory.mkdir(parents=True,exist_ok=True)
                np.savez_compressed(cache_path, origin=ground.origin, resolution=ground.resolution,
                                    heights=ground.heights.astype(np.float32), key=key)
        # Final road frame: origin on the ground below the anchor.
        z0 = ground.height(0.0, 0.0)
        ground.heights = ground.heights - z0
        self.ground = ground
        self.scene_from_road = provisional.copy()
        self.scene_from_road[:3, 3] = R @ np.array([0.0, 0.0, z0])
        self.road_from_scene = np.linalg.inv(self.scene_from_road)

        poses = np.einsum("ij,tjk,kl->til", self.road_from_scene, log.anchor, anchor_from_vehicle)
        yaw = np.array([yaw_of(p[:3, :3]) for p in poses])
        self.track = LoggedTrack(
            t=np.arange(len(poses)) * bundle.frame_dt,
            x=poses[:, 0, 3].copy(), y=poses[:, 1, 3].copy(), yaw=np.unwrap(yaw),
        )
        # Camera mounts calibrated so that the modelled vehicle pose at frame
        # 0 reproduces the logged camera poses exactly.
        vehicle0 = self.vehicle_pose(self.track.x[0], self.track.y[0], self.track.yaw[0])
        scene_from_vehicle0 = self.scene_from_road @ vehicle0
        inv0 = np.linalg.inv(scene_from_vehicle0)
        self.camera_mounts = {name: inv0 @ pose for name, pose in log.cameras_t0.items()}
        self.anchor_mount_effective = inv0 @ log.anchor[0]
        self.lidar_mounts = dict(getattr(bundle.rig, 'lidars', {}))
        if getattr(bundle, 'rig_override', None) is not None:
            # Cameras and LiDAR must absorb the SAME frame-zero body/ground
            # alignment. Otherwise their rendered and advertised L2C disagree.
            physical_vehicle0 = log.anchor[0] @ anchor_from_vehicle
            self.lidar_mounts = {name: inv0 @ physical_vehicle0 @ mount
                                 for name, mount in bundle.rig.lidars.items()}

    @staticmethod
    def _cache_key(bundle: SceneBundle, splats: np.ndarray, ground_options=None,
                   method: str = 'v8',surface_identity: str | None = None) -> str:
        digest = hashlib.sha1()
        digest.update(np.ascontiguousarray(splats[:: max(1, len(splats) // 4096)]).tobytes())
        digest.update(str(bundle.log.anchor.shape).encode())
        digest.update(np.ascontiguousarray(bundle.log.anchor,dtype=np.float64).tobytes())
        digest.update(np.ascontiguousarray(bundle.anchor_mount, dtype=np.float64).tobytes())
        from .ground import VERSION
        digest.update(f"ground-v{VERSION}".encode())
        digest.update(method.encode())
        if surface_identity is not None:digest.update(surface_identity.encode())
        if method=='v10':
            from .road_semantics import MODEL,REVISION
            digest.update(f'{MODEL}@{REVISION}:road>=0.5:renderedRGB'.encode())
        digest.update(json.dumps(ground_options or {},sort_keys=True).encode())
        from .ego_masks import mask_path
        for camera in bundle.rig.cameras.values():
            digest.update(np.ascontiguousarray(camera.K,dtype=np.float64).tobytes())
            if getattr(bundle, 'rig_override', None) is not None:
                digest.update(b'processed-rig-v1')
                digest.update(np.ascontiguousarray(camera.mount,dtype=np.float64).tobytes())
            digest.update(f'{camera.index}:{camera.width}:{camera.height}'.encode())
            path = mask_path(bundle.dataset,camera.index)
            if path.is_file():
                digest.update(path.read_bytes())
        for name,pose in sorted(bundle.log.cameras_t0.items()):
            digest.update(name.encode())
            digest.update(np.ascontiguousarray(pose,dtype=np.float64).tobytes())
        digest.update(str(bundle.checkpoint.stat().st_mtime_ns).encode())
        if bundle.hdmap_path is not None:
            digest.update(str(bundle.hdmap_path.stat().st_mtime_ns).encode())
        return digest.hexdigest()[:16]

    # ---------------------------------------------------------------- poses
    def vehicle_pose(self, x: float, y: float, yaw: float) -> np.ndarray:
        """Road-frame 4x4 pose of a vehicle (rear axle at x, y) resting on the ground."""
        z, pitch, roll = self.ground.attitude(x, y, yaw, self.profile.wheelbase, self.profile.track)
        return pose2d(x, y, yaw, z, pitch, roll)

    def object_pose(self, x: float, y: float, yaw: float, length: float,
                    width: float, height: float) -> np.ndarray:
        """Road-frame pose of an object's box centre, resting on the ground.

        A support plane over the actual footprint supplies pitch and crossfall;
        both are limited to the ground model's 10 % grade prior. Horizontal
        actor coordinates and the collision footprint remain unchanged.
        """
        z, pitch, roll = self.ground.footprint_plane(x, y, yaw, length, width)
        # Preserve the horizontal actor/collision-box center. Its signed normal
        # distance to the support plane is half the box height even on a bank.
        vertical_normal = math.cos(pitch) * math.cos(roll)
        z += 0.5 * height / vertical_normal
        return pose2d(x, y, yaw, z, pitch, roll)

    def to_scene(self, road_pose: np.ndarray) -> np.ndarray:
        return self.scene_from_road @ road_pose

    def to_road(self, scene_pose: np.ndarray) -> np.ndarray:
        return self.road_from_scene @ scene_pose

    def points_to_road(self, points_scene: np.ndarray) -> np.ndarray:
        T = self.road_from_scene
        return np.asarray(points_scene) @ T[:3, :3].T + T[:3, 3]
