"""Closed-loop driving environment on a reconstructed Gaussian scene.

One step: integrate the ego kinematics → advance background traffic → render
the cameras from the new pose → check collisions and violations.

All public state is in the road frame (see :mod:`aether.geometry.frames`).
The ego reference point is the rear-axle centre on the ground; the camera
mounts are calibrated so frame 0 reproduces the logged camera poses exactly.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Any

import numpy as np

from ..config import Scenario
from ..geometry.boxes import Box2D
from ..paths import ASSETS_ROOT, resolve
from ..scene.bundle import SceneBundle
from ..scene.geometry import SceneGeometry
from ..traffic.model import AgentState
from ..geometry.frames import pose2d
from ..vehicle import BicycleModel, VehicleState, load_profile
from ..vehicle.suspension import Suspension
from .collision import CollisionChecker, CollisionConfig, Event
from .navigation import NavigationParams, Navigator
from .route import Route


@dataclass
class StepResult:
    info: dict[str, Any]
    terminated: bool
    truncated: bool


def _asset_dir(name: str):
    path = resolve(name)
    if (path / "asset.pt").is_file() or (path / "gs.pth").is_file():
        return path
    return ASSETS_ROOT / "vehicles" / name


class AetherEnv:
    def __init__(self, scenario: Scenario, device: str = "cuda") -> None:
        from ..render.ds_backend import DriveStudioRenderer

        self.scenario = scenario
        self.bundle = SceneBundle.load(scenario.scene)
        self.sensor_calibration = None
        if scenario.render.sensor_calibration == 'processed':
            from ..scene.calibration import ProcessedCalibration
            self.sensor_calibration = ProcessedCalibration(self.bundle)
            self.bundle = replace(self.bundle, rig_override=self.sensor_calibration.calibrated_rig())
        vehicle = scenario.ego.vehicle
        self.profile = load_profile(self.bundle.vehicle if vehicle == "auto" else vehicle)
        self.dt = float(scenario.sim.dt)
        self.frame_dt = self.bundle.frame_dt

        exclude = set(scenario.render.exclude_models)
        if not scenario.render.preserve_recorded_humans and scenario.traffic.hide_originals and not scenario.pedestrians.walkers and not any(
                k.startswith("SMPLNodes/") for k in scenario.traffic.keep):
            exclude.add("SMPLNodes")       # also avoids needing the SMPL body model
        self.renderer = DriveStudioRenderer(self.bundle.checkpoint, device=device,
                                            excluded_model_classes=tuple(sorted(exclude)))
        if scenario.render.distill_overlay:
            self._apply_overlay(resolve(scenario.render.distill_overlay))
        self.num_frames = self.renderer.num_frames

        splats = self.renderer.background_points(min_opacity=0.3)
        from ..scene.ground_render import rendered_road_points, calibration_digest
        source=scenario.render.ground_surface_source
        surface_calibration = None
        if scenario.render.ground_surface_poses == 'processed':
            if self.sensor_calibration is None or source != 'camera':
                raise ValueError('Processed ground camera poses require processed sensor calibration and camera ground source')
            surface_calibration = self.sensor_calibration
        self.ground_surface_identity=None
        sidecar=None
        if source!='camera':
            from ..eval.provenance import identity
            if self.sensor_calibration is None:
                raise ValueError('Learned LiDAR ground support requires the processed physical sensor calibration')
            sidecar=resolve(scenario.lidar.sidecar) if scenario.lidar.sidecar else self.bundle.checkpoint.parent/'lidar_v2.pt'
            if not sidecar.is_file():raise FileNotFoundError(f'Learned LiDAR ground support missing: {sidecar}')
            self.ground_surface_identity=identity(sidecar)
        def surface():
            camera=(rendered_road_points(self.renderer,self.bundle,surface_filter=scenario.render.ground_surface_filter,
                                        calibration=surface_calibration)
                    if source in ('camera','hybrid') else np.zeros((0,3)))
            if source=='camera':return camera
            from ..scene.ground_lidar import rendered_lidar_road_points
            laser=rendered_lidar_road_points(self.renderer,self.bundle,self.sensor_calibration,sidecar)
            return np.concatenate([camera,laser])
        method=('v11' if source!='camera' else {'geometric':'v9','semantic':'v10'}.get(scenario.render.ground_surface_filter))
        signature=(f'learned-lidar-road-v1:{source}:{scenario.render.ground_surface_filter}:{self.ground_surface_identity["sha256"]}'
                   if self.ground_surface_identity is not None else None)
        ground_options=None
        if scenario.render.ground_surface_fusion=='local_plane':
            method='v12'
            ground_options={'local_plane':True}
            signature=f'local-plane-road-v1:{source}:{scenario.render.ground_surface_filter}:{signature}'
            if scenario.render.ground_surface_filter=='semantic':
                from ..scene.road_semantics import MODEL,REVISION
                signature+=f':{MODEL}@{REVISION}'
        if surface_calibration is not None:
            method = 'v13'
            signature = f'actual-camera-surface-v1:{scenario.render.ground_surface_filter}:{signature}:' + calibration_digest(self.bundle, surface_calibration)
            if scenario.render.ground_surface_filter == 'semantic':
                from ..scene.road_semantics import MODEL, REVISION
                signature += f':{MODEL}@{REVISION}'
        self.geometry = SceneGeometry(self.bundle, self.profile, splats,
            ground_method=method,ground_options=ground_options,surface_identity=signature,surface_fn=surface)
        self.rig = self.bundle.rig
        self.cameras = self.rig.cameras
        self.bicycle = BicycleModel(self.profile, self.dt, allow_reverse=scenario.ego.allow_reverse)
        self.suspension = Suspension(scenario.ego.suspension)

        track = self.geometry.track
        off = self.profile.center_offset
        centers = np.column_stack([track.x + off * np.cos(track.yaw), track.y + off * np.sin(track.yaw)])
        self.route = Route(centers, self.frame_dt)
        self.navigator = Navigator(self.route, NavigationParams(**scenario.navigation.model_dump()))
        logged_boxes = [Box2D(cx, cy, yaw, self.profile.length, self.profile.width)
                        for (cx, cy), yaw in zip(centers, track.yaw)]
        term = scenario.termination
        self.collision = CollisionChecker(
            self.geometry.points_to_road(splats), self.geometry.ground, self.profile,
            self.bundle.hdmap, logged_boxes,
            CollisionConfig(min_overlap=term.min_overlap, static_threshold=term.static_threshold,
                            min_neighbors=term.min_neighbors, neighbor_radius=term.neighbor_radius,
                            carve_logged_route=term.carve_logged_route,
                            off_road_tolerance=term.off_road_tolerance,
                            off_scene_radius=term.off_scene_radius,
                            off_scene_steps=term.off_scene_steps,
                            road_obstacle_min_height=term.road_obstacle_min_height))

        # Pedestrians first: their SMPLNodes slots must exist before the
        # traffic manager snapshots per-class visibility.
        from ..traffic.pedestrians import PedestrianManager
        peds = scenario.pedestrians.model_dump()
        peds["hide_originals"] = peds["hide_originals"] or (scenario.traffic.hide_originals and not scenario.render.preserve_recorded_humans)
        peds["assets"] = [str(resolve(a)) for a in peds["assets"]]
        if peds.get("model") == "aether":
            from ..vru.manager import VRUManager
            peds["gait_db"] = str(resolve(peds["gait_db"]))
            self.pedestrians = VRUManager(self.renderer, self.geometry, self.route.xy, peds)
        else:
            self.pedestrians = PedestrianManager(self.renderer, self.geometry, self.route.xy, peds)

        from ..render.external_assets import GaussianVehicleAsset
        assets = [GaussianVehicleAsset.load(_asset_dir(a)) for a in scenario.traffic.assets]
        from ..traffic.manager import TrafficManager
        self.traffic = TrafficManager(self.renderer, self.geometry, self.bundle,
                                      scenario.traffic.model_dump(), self.dt,
                                      seed=scenario.sim.seed, assets=assets)
        if hasattr(self.pedestrians, "traffic"):
            self.pedestrians.traffic = self.traffic
        self.state = VehicleState()
        self.time = 0.0
        self.step_index = 0
        self.events: list[Event] = []
        self._prev_boxes: dict[str, tuple[Box2D, float]] = {}
        self._prev_ego: Box2D | None = None
        self.footprint_basis_adjustments = []

    # ------------------------------------------------------------ helpers
    def _apply_overlay(self, path) -> None:
        import torch
        state = torch.load(path, map_location="cuda", weights_only=False)
        self.renderer.trainer.models["Background"].load_state_dict(state)

    @property
    def frame(self) -> int:
        """Reconstruction frame shown at the current time (clamped)."""
        index = int(math.floor(self.time / self.frame_dt + 0.5 + 1e-9))
        return min(index, self.num_frames - 1)

    def start_state(self) -> VehicleState:
        track = self.geometry.track
        start = self.scenario.ego.start
        if start == "logged":
            x, y, yaw = float(track.x[0]), float(track.y[0]), float(track.yaw[0])
        else:
            off = self.profile.center_offset
            yaw = float(start.yaw)
            x, y = start.x - off * math.cos(yaw), start.y - off * math.sin(yaw)
        speed = self.scenario.ego.speed
        if speed == "logged":
            speed = float(self.geometry.track.speed()[0])
        return VehicleState(x, y, yaw, max(0.0, float(speed)))

    def ego_box(self, state: VehicleState | None = None) -> Box2D:
        s = state or self.state
        cx, cy = self.bicycle.center(s)
        return Box2D(cx, cy, s.yaw, self.profile.length, self.profile.width)

    def ego_agent(self) -> AgentState:
        box = self.ego_box()
        return AgentState("ego", box.x, box.y, box.yaw, self.state.v, self.profile.length,
                          self.profile.width, self.profile.height, self.state.accel, "ego")

    def vehicle_pose_road(self) -> np.ndarray:
        s = self.state
        z, _, _ = self._ground_attitude()
        pitch, roll = self.suspension.angles
        return pose2d(s.x, s.y, s.yaw, z, pitch, roll)

    def _ground_attitude(self) -> tuple[float, float, float]:
        s = self.state
        return self.geometry.ground.attitude(s.x, s.y, s.yaw, self.profile.wheelbase, self.profile.track)

    def camera_pose(self, name: str) -> np.ndarray:
        """Scene-frame camera-to-world of camera ``name`` (render pose)."""
        return self.geometry.to_scene(self.vehicle_pose_road()) @ self.geometry.camera_mounts[name]

    def sensor_pose(self, name: str = "LIDAR_TOP") -> np.ndarray:
        """Scene-frame pose of a camera, the LiDAR, ``ANCHOR`` or ``VEHICLE``."""
        vehicle = self.geometry.to_scene(self.vehicle_pose_road())
        if name == "VEHICLE":
            return vehicle
        if name == "ANCHOR":
            return vehicle @ self.geometry.anchor_mount_effective
        if name in self.geometry.camera_mounts:
            return vehicle @ self.geometry.camera_mounts[name]
        return vehicle @ self.geometry.lidar_mounts[name]

    def agent_lidar_mount(self) -> np.ndarray:
        """Mount in the same body frame advertised by camera metadata."""
        if self.scenario.agent.extrinsics == 'scene':
            return self.geometry.lidar_mounts['LIDAR_TOP']
        return self.rig.lidar_mount()

    # ------------------------------------------------------------- render
    def render(self, cameras: list[str] | None = None, depth: bool = False,
               camera_poses: dict[str, np.ndarray] | None = None, opacity: bool = False,
               class_opacity: list[str] | None = None) -> dict[str, Any]:
        """Render ``cameras`` (default: all) at the current pose and time."""
        import torch

        frame = self.frame
        self.renderer.clear_actor_overrides()
        for cls, index, pose in self.traffic.render_overrides():
            self.renderer.set_actor_pose(cls, index, frame, pose)
        for cls, index, pose in self.pedestrians.vehicle_poses():
            self.renderer.set_actor_pose(cls, index, frame, pose)
        for slot, trans, root, body in self.pedestrians.render_poses():
            self.renderer.set_smpl_pose(slot, frame, trans, root, body)
        rgb, depths, opacities, cls_op = {}, {}, {}, {}
        for name in cameras or list(self.cameras):
            cam = self.cameras[name]
            pose = self.camera_pose(name) if camera_poses is None else camera_poses[name]
            out = self.renderer.render(c2w_4x4=pose, K_3x3=cam.K,
                                       H=cam.height, W=cam.width, frame_idx=frame, cam_idx=cam.index)
            rgb[name] = (out["rgb"].clamp(0, 1) * 255).to(torch.uint8).cpu().numpy()
            if depth:
                depths[name] = out["depth"][..., 0].float().cpu().numpy()
            if opacity:
                opacities[name] = out['opacity'].reshape(cam.height, cam.width).float().cpu().numpy()
            if class_opacity:
                m = None
                for c in class_opacity:
                    o = out.get(f"{c}_opacity")
                    if o is None:
                        continue
                    o = o.reshape(cam.height, cam.width).float()
                    m = o if m is None else torch.maximum(m, o)
                if m is not None:
                    cls_op[name] = m.cpu().numpy()
        return {"rgb": rgb, "depth": depths, **({'opacity':opacities} if opacity else {}),
                **({'class_opacity': cls_op} if class_opacity else {})}

    # ---------------------------------------------------------- lifecycle
    def reset(self) -> dict[str, Any]:
        """Start an episode; returns the info dict (call :meth:`render` for images)."""
        self.state = self.start_state()
        self.suspension.reset(*self._ground_attitude()[1:])
        self.time = 0.0
        self.step_index = 0
        self.events = []
        self.collision.reset()
        self.navigator.reset()
        self.pedestrians.reset()
        if self.scenario.pedestrians.trigger_interpolation:
            self.pedestrians.advance(0., self.ego_agent())
        self.traffic.reset(self.ego_agent(), self.frame)
        self._prev_ego = self.ego_box()
        self._prev_boxes = {}
        self.footprint_basis_adjustments = []
        self._prev_boxes = self._agent_boxes()
        return self.info()

    def _all_agents(self) -> dict[str, AgentState]:
        """Background vehicles and inserted pedestrians, keyed as in events."""
        out = {a.state.id if a.source == "recorded" else f"{a.source}:{a.state.id}": a.state
               for a in self.traffic.agents()}
        out.update({f"ped:{p.id}": p for p in self.pedestrians.agents()})
        return out

    def _agent_boxes(self) -> dict[str, tuple[Box2D, float]]:
        out = {}
        for key, state in self._all_agents().items():
            yaw = state.yaw
            if (self.scenario.traffic.recorded_footprint_basis == 'axis_continuous'
                    and key.startswith('RigidNodes/') and key in self._prev_boxes):
                from ..geometry.boxes import continuous_footprint_yaw
                yaw = continuous_footprint_yaw(self._prev_boxes[key][0].yaw, yaw)
                if abs(yaw - state.yaw) > 1e-8:
                    self.footprint_basis_adjustments.append(dict(
                        time=self.time, actor=key, directed_yaw=state.yaw, footprint_yaw=yaw))
            out[key] = (Box2D(state.x, state.y, yaw, state.length, state.width), state.speed)
        return out

    def _agent_types(self) -> dict[str, str]:
        return {k: s.type for k, s in self._all_agents().items()}

    def step(self, accel: float, steer_rate: float) -> StepResult:
        """Advance ``sim.dt`` seconds with the given control (steer_rate: left +)."""
        self.state = self.bicycle.step(self.state, accel, steer_rate)
        self.suspension.step(*self._ground_attitude()[1:], self.dt)
        self.time = round(self.time + self.dt, 9)
        self.step_index += 1
        self.traffic.advance(self.time, self.ego_agent(), self.frame)
        self.pedestrians.advance(self.time, self.ego_agent())
        boxes = self._agent_boxes()
        ego_box = self.ego_box()
        events = self.collision.check(self.time, self.step_index, self._prev_ego, ego_box,
                                      self.state.v, self._prev_boxes, boxes, self._agent_types())
        self.events.extend(events)
        self._prev_ego, self._prev_boxes = ego_box, boxes
        term = self.scenario.termination
        terminal = [e for e in events if e.type in term.stop_on and
                    not (term.at_fault_only and e.type == "vehicle_collision" and not e.detail.get("at_fault"))]
        terminated = bool(terminal)
        truncated = (self.step_index >= self.scenario.sim.max_steps
                     or self.time / self.frame_dt >= self.num_frames - 1)
        info = self.info(events)
        info["terminated_by"] = terminal[0].type if terminal else None
        return StepResult(info, terminated, truncated)

    def close(self) -> None:
        self.traffic.close()

    # --------------------------------------------------------------- info
    def info(self, events: list[Event] | None = None) -> dict[str, Any]:
        s = self.state
        box = self.ego_box()
        return {
            "time": self.time, "step": self.step_index, "frame": self.frame,
            "ego": {
                "x": box.x, "y": box.y, "yaw": s.yaw, "speed": s.v, "accel": s.accel,
                "steer": s.steer, "steer_rate": s.steer_rate,
                "yaw_rate": self.bicycle.yaw_rate(s), "rear_axle": [s.x, s.y],
                "length": self.profile.length, "width": self.profile.width,
                "height": self.profile.height,
            },
            "agents": [{**a.state.to_dict(), "source": a.source, "binding": a.binding}
                       for a in self.traffic.agents()]
                      + [{**p.to_dict(), "source": "pedestrians", "binding": "smpl"}
                         for p in self.pedestrians.agents()],
            "command": self.navigator.update(self.time, box.x, box.y, s.yaw, s.v),
            "command_raw": self.navigator.raw,
            "command_lateral": round(self.navigator.lateral, 3),
            "route_progress": self.route.progress(box.x, box.y),
            "events": [e.to_dict() for e in (events or [])],
        }
