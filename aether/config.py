"""Scenario configuration: typed, validated, with ``extends`` inheritance.

A scenario YAML names a scene bundle and says how to run it::

    scene: nuscenes-0383
    sim:     {dt: 0.25, max_steps: 39, seed: 0}
    ego:     {vehicle: auto, start: logged, speed: 1.0}
    traffic: {assets: [3drealcar_2024_06_04_15_34_51], max_vehicles: 3,
              model: {type: limsim, port: 8766}}
    refine:  {enabled: true, required: true}
    termination: {stop_on: [vehicle_collision, static_collision, off_scene]}

``extends: base.yaml`` merges a parent file (recursively, relative to the
child).  Unknown keys are errors, so a typo never silently falls back to a
default.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SimConfig(_Strict):
    dt: float = Field(0.25, gt=0)            # closed-loop step (s)
    max_steps: int = Field(40, ge=1)
    seed: int = 0
    tracker: Literal["pure_pursuit", "ilqr"] = "pure_pursuit"   # waypoint follower


class StartPose(_Strict):
    x: float = 0.0                           # vehicle box centre, road frame
    y: float = 0.0
    yaw: float = 0.0


class EgoConfig(_Strict):
    vehicle: str | dict[str, Any] = "auto"   # profile name, dict, or auto
    start: Literal["logged"] | StartPose = "logged"
    speed: Literal["logged"] | float = "logged"   # initial speed (m/s) or the recorded one
    allow_reverse: bool = False
    suspension: float = Field(9.0, ge=0)     # body pitch/roll natural frequency (rad/s); 0 = rigid
    # seeded start perturbation {lateral: m, yaw: rad, speed: relative}; seed 0 = none
    start_noise: dict[str, float] = Field(default_factory=dict)
    # fixed start displacement {lateral: m (left +), yaw_deg} -- trust-region runs
    start_offset: dict[str, float] = Field(default_factory=dict)


class TrafficConfig(_Strict):
    recorded_footprint_basis: Literal['native','axis_continuous'] = 'native'
    hide_originals: bool = True
    keep: list[str] = Field(default_factory=list)       # "RigidNodes/3", "RigidNodes/*", "*"
    assets: list[str] = Field(default_factory=list)
    max_vehicles: int = Field(6, ge=0)
    model: dict[str, Any] | None = None
    vehicles: list[dict[str, Any]] = Field(default_factory=list)


class WalkerConfig(_Strict):
    id: str | None = None
    asset: int = 0                           # index into pedestrians.assets
    path: list[list[float]]                  # road-frame [x, y] waypoints (>= 2)
    speed: float = Field(1.3, gt=0)
    start: float = 0.0                       # seconds, used when there is no trigger
    trigger: dict[str, float] | None = None  # {ttc | arrival_ttc: s} or {distance: m} to the conflict point
    conflict: list[float] | None = None      # default: where the path crosses the logged route
    vehicle: int | None = None               # ride pedestrians.vehicles[k] (cyclist / scooter / motorcycle)
    # model: aether (aether.vru) only
    seed: int | None = None
    kerb: list[float] | None = None          # lateral offsets of the road edges from the ego route
    kerb_s: list[float] | None = None        # or arc lengths along the path where it enters / leaves the road
    behavior: dict[str, Any] | None = None   # PedBehaviorParams / RiderBehaviorParams overrides
    start_mode: str = "WALK"                 # WALK (already walking) | WAIT (standing at the kerb)
    start_moving: bool = True                # riders
    body: Literal["ours", "clip"] = "ours"   # clip: AETHER v2 body on the aether root (matched-root control)

    @field_validator("trigger")
    @classmethod
    def _trigger(cls, value):
        if value is not None and not set(value) <= {"ttc", "arrival_ttc", "distance"}:
            raise ValueError("trigger keys: ttc, arrival_ttc, distance")
        return value


class PedestriansConfig(_Strict):
    """Inserted pedestrians (see aether.traffic.pedestrians)."""
    assets: list[str] = Field(default_factory=list)
    motion: str = "procedural"               # procedural | clip .npz | directory of clips
    hide_originals: bool = False             # hide reconstructed humans
    vehicles: list[str] = Field(default_factory=list)   # rigid bike assets ridden by walkers with `vehicle`
    walkers: list[WalkerConfig] = Field(default_factory=list)
    trigger_interpolation: bool = False
    trigger_metric: Literal['heading', 'route'] = 'heading'
    model: Literal['scripted', 'aether'] = 'scripted'   # aether: online VRU model (aether.vru)
    gait_db: str = "data/vru/gaitdb_cmu_v4.npz"


class RefineConfig(_Strict):
    enabled: bool = True
    required: bool = False
    model: str = "nvidia/difix"
    max_side: int = Field(1024, ge=256)
    timestep: int = Field(199, ge=0)
    dtype: Literal["bf16", "fp16", "fp32"] = "bf16"
    cuda: str | None = None
    strength: float = Field(1.,ge=0.,le=1.)
    flow_consistency: bool = False
    opacity_gate: bool = False
    # actor-preserving restoration: pixels covered by these Gaussian classes keep the raw render
    # (the restorer must not erase / re-pose small inserted actors); e.g. [SMPLNodes]
    actor_gate: list[str] = Field(default_factory=list)


class TerminationConfig(_Strict):
    stop_on: list[str] = Field(default_factory=lambda: [
        "vehicle_collision", "static_collision", "off_scene"])
    at_fault_only: bool = False
    min_overlap: float = 0.0
    static_threshold: int = 50
    min_neighbors: int = 8
    neighbor_radius: float = 0.3
    carve_logged_route: bool = True
    off_road_tolerance: float = 0.3
    off_scene_radius: float = 5.0
    off_scene_steps: int = 4
    road_obstacle_min_height: float | None = 0.8   # see aether.sim.collision

    @field_validator("stop_on")
    @classmethod
    def _known(cls, value):
        known = {"vehicle_collision", "static_collision", "off_road", "off_scene"}
        unknown = sorted(set(value) - known)
        if unknown:
            raise ValueError(f"unknown termination events {unknown}; choose from {sorted(known)}")
        return value


class NavigationConfig(_Strict):
    """How the driving command given to the planner is produced (see aether.sim.navigation)."""
    mode: Literal["aligned", "logged_frames"] = "aligned"
    lookahead_s: float = Field(3.0, gt=0)          # nuScenes label rule: 3 s ...
    lateral_threshold: float = Field(2.0, gt=0)    # ... and 2 m lateral offset
    min_speed: float = Field(0.0, ge=0)
    confirm_s: float = Field(0.0, ge=0)            # a new command must persist this long
    hold_s: float = Field(1.0, ge=0)               # a turn command is kept at least this long


class RenderConfig(_Strict):
    sensor_calibration: Literal['legacy', 'processed'] = 'legacy'
    ground_surface_filter: Literal['legacy', 'geometric', 'semantic'] = 'legacy'
    ground_surface_source: Literal['camera','lidar','hybrid'] = 'camera'
    ground_surface_fusion: Literal['legacy','local_plane'] = 'legacy'
    ground_surface_poses: Literal['anchor_proxy','processed'] = 'anchor_proxy'
    exclude_models: list[str] = Field(default_factory=list)   # e.g. [SMPLNodes]
    distill_overlay: str | None = None
    preserve_recorded_humans: bool = False


class LidarConfig(_Strict):
    """LiDAR is produced only when the agent asks for it (``input.lidar``)."""
    splatad: bool = True                     # use a SplatAD sidecar when one exists
    sidecar: str | None = None               # default: next to the scene checkpoint
    bundle: str | None = None                # unified refiner bundle
    refine: bool = True
    required_source: Literal["auto", "depth", "splatad", "v2"] = "auto"


class OutputConfig(_Strict):
    root: str | None = None                  # default: $AETHER_OUTPUTS/runs
    videos: bool = True
    bev_fps: int = Field(20, ge=1, le=60)
    trajectory_hz: float = Field(10.0, gt=0)
    # Save what the agent received each step (logs/io/step_XXXX.jpg) and the
    # scene-frame render poses (logs/render_poses.json) for offline
    # re-rendering / closed-loop distillation.  Costs disk, off by default.
    io_trace: bool = False
    io_format: Literal['jpg','png'] = 'jpg'


class AgentConfig(_Strict):
    name: str | None = None                  # adapter (uniad, vad, ltf, vla …), replay, or pkg.mod:Class
    cuda: str = "0"
    options: dict[str, Any] = Field(default_factory=dict)   # kwargs for in-process agents
    # Camera extrinsics given to the planner.  ``rig``: the dataset's
    # calibration (what planners were trained with).  ``scene``: the mounts
    # re-calibrated against the modelled ego pose at frame 0, which also
    # absorb any error of the ground model (used for rendering either way).
    extrinsics: Literal["rig", "scene"] = "rig"
    # Explicit input cadence, independent of output waypoint spacing. None
    # preserves every-physics-step inference. Opt-in Plan-only development path.
    inference_period_s: float | None = Field(None, gt=0)


class Scenario(_Strict):
    scene: str
    name: str | None = None
    description: str | None = None
    sim: SimConfig = Field(default_factory=SimConfig)
    ego: EgoConfig = Field(default_factory=EgoConfig)
    traffic: TrafficConfig = Field(default_factory=TrafficConfig)
    pedestrians: PedestriansConfig = Field(default_factory=PedestriansConfig)
    refine: RefineConfig = Field(default_factory=RefineConfig)
    termination: TerminationConfig = Field(default_factory=TerminationConfig)
    navigation: NavigationConfig = Field(default_factory=NavigationConfig)
    render: RenderConfig = Field(default_factory=RenderConfig)
    lidar: LidarConfig = Field(default_factory=LidarConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)
    agent: AgentConfig = Field(default_factory=AgentConfig)
    source_path: str | None = None


def _merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def _read(path: Path, seen: tuple[Path, ...] = ()) -> dict:
    path = path.resolve()
    if path in seen:
        raise ValueError(f"circular 'extends' through {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    parent = data.pop("extends", None)
    if parent:
        parent_path = Path(str(parent))
        if not parent_path.is_absolute():
            parent_path = path.parent / parent_path
        data = _merge(_read(parent_path, seen + (path,)), data)
    return data


def load_scenario(path: str | Path, overrides: dict[str, Any] | None = None) -> Scenario:
    """Read a scenario YAML (following ``extends``) and validate it."""
    path = Path(path)
    data = _read(path)
    if overrides:
        data = _merge(data, overrides)
    data["source_path"] = str(path.resolve())
    return Scenario.model_validate(data)


def scenario_from_dict(data: dict[str, Any]) -> Scenario:
    return Scenario.model_validate(data)
