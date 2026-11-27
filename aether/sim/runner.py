"""One closed-loop episode, start to finish, with all mandatory outputs.

Run directory (``outputs/runs/<scene>-<agent>-<YYYYmmdd-HHMMSS>/``)::

    run.json                  scenario, agent, versions, timing
    metrics.json              closed-loop metrics (see aether.eval.metrics)
    trajectories.csv          every vehicle at every simulation step
    trajectories_10hz.csv     the same on a uniform 10 Hz clock
    events.csv                collisions / off-road / off-scene
    videos/cameras.mp4        rendered camera views, one frame per step
    videos/bev.mp4            smooth bird's-eye view (20 fps, interpolated)
    videos/overview.mp4       BEV | cameras side by side, same clock
    agent/                    planner work dir (FIFOs, planner.log, its own outputs)
    logs/steps.jsonl          per-step timing, controls, route command and the
                              tracked plan (rear-axle frame)
    logs/io/, render_poses.json   only with ``output.io_trace``: agent inputs
                              and scene-frame render poses per step

All videos share one time axis: second *t* of every video shows simulation
time *t*.  The camera video is played at 1/dt fps (one frame per step); the
BEV and overview videos interpolate vehicle motion between steps.
"""
from __future__ import annotations

from dataclasses import dataclass
import datetime as _dt
import json
import os
import math
from pathlib import Path
import time
from typing import Any, Callable

import numpy as np

from .. import __version__
from ..agents import Control, EgoAgent, Plan, create_agent
from ..agents.observation import build_observation
from ..agents.tracker import TrajectoryTracker
from ..config import Scenario
from ..eval.metrics import score_episode
from ..paths import OUTPUTS_ROOT, resolve
from ..record.bev import BEVRenderer
from ..record.events import write_events
from ..record.trajectory import TrajectoryRecorder
from ..record.video import VideoWriter, camera_grid, label, resize_height
from .env import AetherEnv
from .route import COMMAND_NAMES

Listener = Callable[[dict[str, Any]], None]


@dataclass
class RunResult:
    path: Path
    metrics: dict[str, Any]
    steps: int
    terminated_by: str | None


def run_dir_for(scenario: Scenario, agent_name: str, root: str | Path | None = None) -> Path:
    base = resolve(root) if root else OUTPUTS_ROOT / "runs"
    stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    name = f"{scenario.name or scenario.scene}-{agent_name}-{stamp}".replace("/", "_")
    path = base / name
    path.mkdir(parents=True, exist_ok=False)
    for sub in ("videos", "logs"):
        (path / sub).mkdir()
    return path


class _Refiner:
    """Optional Difix image refinement before the agent sees the cameras."""

    def __init__(self, cfg, cuda: str) -> None:
        from ..refine import DifixDaemon
        self.required = cfg.required
        self.strength = cfg.strength
        self.flow_consistency = cfg.flow_consistency
        self.opacity_gate = cfg.opacity_gate
        self.actor_gate = list(getattr(cfg, "actor_gate", []) or [])
        self.daemon = DifixDaemon(model_name=cfg.model, max_side=cfg.max_side,
                                  timestep=cfg.timestep, cuda_visible=cfg.cuda or cuda,
                                  dtype=cfg.dtype)
        self.daemon.start()
        self.failures = 0

    def __call__(self, images: dict[str, np.ndarray], opacity=None, actor_mask=None) -> dict[str, np.ndarray]:
        try:
            refined = self.daemon.refine_obs_rgb(images)
            if set(refined) != set(images) or any(
                    np.asarray(refined[c]).shape != images[c].shape for c in images):
                raise RuntimeError("Difix changed the camera set or image shapes")
            from ..refine.blend import blend_refined
            if self.flow_consistency and self.strength > 0:
                from ..refine.flow_consistency import align_refinement
                refined = {c: align_refinement(images[c], np.asarray(refined[c], dtype=np.uint8)) for c in images}
            if self.opacity_gate and self.strength > 0:
                from ..refine.opacity_gate import gate_refinement
                if opacity is None or not set(images).issubset(opacity):
                    raise ValueError('Enabled opacity gate requires actual renderer support for every camera')
                refined = {c: gate_refinement(images[c], refined[c], opacity[c]) for c in images}
            out = {c: blend_refined(images[c],np.asarray(refined[c],dtype=np.uint8),self.strength) for c in images}
            if self.actor_gate and actor_mask:
                from ..refine.actor_gate import keep_actors
                out = {c: keep_actors(images[c], out[c], actor_mask.get(c)) for c in images}
            return out
        except Exception as error:
            self.failures += 1
            if self.required:
                raise RuntimeError("Difix is required by the scenario and failed; raw renders "
                                   "were not given to the agent") from error
            print(f"[refine] failed ({error}); using raw renders")
            return images

    def close(self) -> None:
        try:
            self.daemon.stop()
        except Exception as error:
            print(f"[refine] stop failed: {error}")


class _Videos:
    """Camera / BEV / overview writers on a common clock."""

    def __init__(self, path: Path, env: AetherEnv, recorder: TrajectoryRecorder, fps: int,
                 listener: Listener | None) -> None:
        self.env, self.recorder, self.fps = env, recorder, int(fps)
        self.dt = env.dt
        self.listener = listener
        self.bev = BEVRenderer(env.bundle.hdmap, env.route.xy)
        self.cam = VideoWriter(path / "cameras.mp4", 1.0 / env.dt)
        self.bev_video = VideoWriter(path / "bev.mp4", self.fps)
        self.overview = VideoWriter(path / "overview.mp4", self.fps)
        self.trail: list[tuple[float, float]] = []
        self.next_time = 0.0
        self.plan_world: np.ndarray | None = None
        self.alerts: list[str] = []
        self.collided: set[str] = set()
        self.cloud: tuple[np.ndarray, np.ndarray] | None = None
        self.lidar_note: str | None = None

    def lidar(self, points: np.ndarray, note: str) -> None:
        """Latest sweep (sensor frame) → road-frame xy + height colours for the BEV."""
        from ..record.bev import lidar_colors
        env = self.env
        M = env.geometry.road_from_scene @ env.sensor_pose("LIDAR_TOP")
        p = np.asarray(points, dtype=np.float64)[:, :3] @ M[:3, :3].T + M[:3, 3]
        h = p[:, 2] - env.geometry.ground.height(p[:, 0], p[:, 1])
        self.cloud = (p[:, :2], lidar_colors(h))
        self.lidar_note = f"{note}: {len(p)} pts"

    def camera(self, images: dict[str, np.ndarray], info: dict) -> np.ndarray:
        grid = camera_grid(images, {c: self.env.geometry.camera_mounts[c] for c in images
                                    if c in self.env.geometry.camera_mounts})
        grid = label(grid, f"t = {info['time']:5.2f} s   step {info['step']}")
        self.cam.write(grid)
        self._grid = grid
        if self.listener:
            self.listener({"kind": "camera", "time": info["time"], "image": grid})
        return grid

    def _bev_frame(self, t: float) -> np.ndarray:
        states = self.recorder.sample(t)
        ego = states["ego"]
        trail = [p for p in self.trail] + [(ego["x"], ego["y"])]
        hud = [f"t = {t:5.2f} s", f"v = {ego['speed']:4.1f} m/s  ({ego['speed'] * 3.6:4.1f} km/h)",
               f"command: {self._command}", f"agents: {len(states) - 1}"]
        if self.lidar_note:
            hud.append(f"LiDAR {self.lidar_note}")
        return self.bev.frame((ego["x"], ego["y"]), states, trail, self.plan_world, hud,
                              self.alerts, self.collided, self.cloud)

    def advance(self, until: float, info: dict, include_end: bool = False) -> None:
        """Emit BEV/overview frames for times in [next_time, until)."""
        self._command = COMMAND_NAMES.get(info.get("command"), "-")
        step = 1.0 / self.fps
        while self.next_time < until - 1e-9 or (include_end and self.next_time <= until + 1e-9):
            frame = self._bev_frame(self.next_time)
            self.bev_video.write(frame)
            cams = resize_height(self._grid, frame.shape[0])
            self.overview.write(np.concatenate([frame, cams], axis=1))
            if self.listener:
                self.listener({"kind": "bev", "time": self.next_time, "image": frame})
            ego = self.recorder.sample(self.next_time)["ego"]
            self.trail.append((ego["x"], ego["y"]))
            self.next_time = round(self.next_time + step, 9)

    def close(self) -> dict[str, int]:
        for w in (self.cam, self.bev_video, self.overview):
            w.close()
        return {"cameras": self.cam.frames, "bev": self.bev_video.frames,
                "overview": self.overview.frames}


def _plan_to_world(plan: Plan, env: AetherEnv, origin: np.ndarray) -> np.ndarray:
    from ..agents.tracker import rear_axle_reference
    ref = rear_axle_reference(plan, origin)
    s = env.state
    c, si = math.cos(s.yaw), math.sin(s.yaw)
    off = env.profile.center_offset
    cx = ref[:, 0] + off * np.cos(ref[:, 2])
    cy = ref[:, 1] + off * np.sin(ref[:, 2])
    return np.column_stack([s.x + c * cx - si * cy, s.y + si * cx + c * cy])[1:]


class _IOTrace:
    """Per-step agent inputs and render poses (``output.io_trace``)."""

    def __init__(self, run: Path, env: AetherEnv) -> None:
        self.dir = run / "logs" / "io"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = run / "logs" / "render_poses.json"
        self.env = env
        self.steps: list[dict[str, Any]] = []

    def add(self, info: dict, images: dict[str, np.ndarray]) -> None:
        from PIL import Image
        env = self.env
        Image.fromarray(np.concatenate([images[c] for c in images], axis=1)).save(
            self.dir / f"step_{info['step']:04d}.{env.scenario.output.io_format}",
            **({'quality':90} if env.scenario.output.io_format=='jpg' else {}))
        self.steps.append({
            "step": info["step"], "time": info["time"], "frame_idx": env.frame,
            "ego_c2w_ds": env.sensor_pose("ANCHOR").tolist(),
            "vehicle_c2w_ds": env.sensor_pose("VEHICLE").tolist(),
            "cameras": {c: {"c2w": env.camera_pose(c).tolist(), "K": np.asarray(env.cameras[c].K).tolist(),
                            "H": int(images[c].shape[0]), "W": int(images[c].shape[1]),
                            "index": int(env.cameras[c].index)} for c in images},
            "actors": [{"class": cls, "instance_id": int(i), "c2w": np.asarray(pose).tolist()}
                       for cls, i, pose in env.traffic.render_overrides()],
        })

    def close(self) -> None:
        self.path.write_text(json.dumps({"cam_order": list(self.steps[0]["cameras"]) if self.steps else [],
                                         "frame_dt": self.env.frame_dt, "steps": self.steps}))


def plan_origin(env: AetherEnv, frame: str) -> np.ndarray:
    """(forward, left) of a plan frame relative to the rear axle."""
    if frame == "rear_axle":
        return np.zeros(2)
    if frame == "center":
        return np.array([env.profile.center_offset, 0.0])
    if frame in env.geometry.camera_mounts:
        return np.asarray(env.geometry.camera_mounts[frame])[:2, 3]
    if frame in ("lidar", "LIDAR_TOP"):
        return np.asarray(env.agent_lidar_mount())[:2, 3]
    raise ValueError(f"unknown plan frame {frame!r}")


def calibrated_plan(env: AetherEnv, plan: Plan) -> Plan:
    """Legacy runs retain their convention; processed rigs honor sensor rotation."""
    if plan.frame in ('lidar','LIDAR_TOP') and plan.extra.get('model_lidar_mount') is not None:
        from ..agents.frames import plan_in_vehicle_axes
        return plan_in_vehicle_axes(plan,np.asarray(plan.extra['model_lidar_mount']),'rfu')
    if env.scenario.render.sensor_calibration != 'processed':
        return plan
    from ..agents.frames import plan_in_vehicle_axes
    if plan.frame in ('lidar', 'LIDAR_TOP'):
        return plan_in_vehicle_axes(plan, env.agent_lidar_mount(), 'rfu')
    if plan.frame in env.cameras:
        mount = (env.cameras[plan.frame].mount if env.scenario.agent.extrinsics == 'rig'
                 else env.geometry.camera_mounts[plan.frame])
        return plan_in_vehicle_axes(plan, mount, 'opencv')
    return plan


def run_episode(scenario: Scenario, agent: str | EgoAgent | None = None,
                output_root: str | Path | None = None, cuda: str | None = None,
                device: str = "cuda", listener: Listener | None = None,
                verbose: bool = True) -> RunResult:
    agent_name = agent if isinstance(agent, str) else (
        type(agent).__name__ if agent is not None else scenario.agent.name)
    if agent_name is None:
        raise ValueError("no agent: pass one or set scenario.agent.name")
    cuda = cuda or scenario.agent.cuda
    run = run_dir_for(scenario, Path(str(agent_name)).stem.split(":")[-1], output_root or scenario.output.root)
    started = time.time()
    meta: dict[str, Any] = {"aether_version": __version__, "scene": scenario.scene,
                            "agent": str(agent_name), "started": _dt.datetime.now().isoformat(),
                            "scenario": scenario.model_dump(mode="json")}
    from ..eval.provenance import capture, atomic_json
    meta["provenance"] = capture(scenario,agent=str(agent_name))
    (run / "run.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    if verbose:
        print(f"[aether] run → {run}")

    env = videos = refiner = trace = None
    ego_agent: EgoAgent | None = None
    scenario, reactive_opts = _split_reactive(scenario)
    terminated_by = None
    steps_log = open(run / "logs" / "steps.jsonl", "w")
    try:
        env = AetherEnv(scenario, device=device)
        from ..eval.provenance import identity, scene_role
        meta["provenance"]["scene_checkpoint"] = identity(env.bundle.checkpoint)
        meta["provenance"]["scene_role"] = scene_role(env.bundle.id)
        meta["provenance"]["primary_eligible"] = scene_role(env.bundle.id) == "heldout"
        meta["lidar_origin_fl"] = plan_origin(env, "lidar").tolist()
        meta['camera_focal_px'] = {c:float(env.cameras[c].K[0,0]) for c in env.cameras}
        meta['scene_from_road'] = env.geometry.scene_from_road.tolist()
        meta['geometry_behavior_version'] = 9
        meta['ground_method'] = env.geometry.method
        meta['ground_surface_source']=scenario.render.ground_surface_source
        meta['ground_surface_poses']=scenario.render.ground_surface_poses
        meta['recorded_footprint_basis']=scenario.traffic.recorded_footprint_basis
        meta['ground_surface_model']=env.ground_surface_identity
        meta['ground_cache'] = str(env.geometry.cache_path)
        meta['hdmap_available']=env.bundle.hdmap is not None
        meta["initial_observation"] = {"step": 0, "time": 0.0}
        if reactive_opts is not None:
            from ..rl.traffic import install
            if not scenario.traffic.assets:
                reactive_opts["max_extra"] = 0        # nothing to render extra vehicles with
            install(env, **reactive_opts)
        ego_agent = agent if isinstance(agent, EgoAgent) else create_agent(
            str(agent_name), run, cuda, **scenario.agent.options)
        meta['planner_lidar_reference']=getattr(getattr(ego_agent,'spec',None),'lidar_reference','physical')
        meta['planner_model_reference_height_m']=getattr(getattr(ego_agent,'spec',None),'model_reference_height_m',None)
        meta['planner_image_size']=ego_agent.image_size
        cameras = ego_agent.cameras if ego_agent.cameras is not None else env.rig.camera_names
        cameras = [c for c in cameras if c in env.cameras]
        video_cams = cameras or env.rig.camera_names
        lidar = None
        if ego_agent.needs_lidar:
            from ..sensors.provider import LidarProvider
            lidar = LidarProvider(env, scenario.lidar)
        if scenario.refine.enabled and cameras:
            refiner = _Refiner(scenario.refine, cuda)
        ego_agent.setup({"scene": env.bundle.id, "profile": env.profile, "dt": env.dt,
                         "frame_dt": env.frame_dt, "route_xy": env.route.xy,
                         "camera_names": cameras, "lidar_mount": env.agent_lidar_mount(),
                         "workdir": str(run / "agent")})
        ego_agent.reset()
        tracker = TrajectoryTracker(env.profile, scenario.sim.tracker, env.dt)
        from ..agents.cadence import PlanCadence
        cadence=(PlanCadence(scenario.agent.inference_period_s,env.dt)
                 if scenario.agent.inference_period_s is not None else None)
        meta['planner_input_period_s']=scenario.agent.inference_period_s
        meta['planner_observations']=[]
        recorder = TrajectoryRecorder(env.bundle.hdmap, env.geometry.ground)

        info = env.reset()
        info = _perturb_start(env, scenario, info)
        recorder.add(info)
        if scenario.output.io_trace:
            trace = _IOTrace(run, env)
        if scenario.output.videos:
            videos = _Videos(run / "videos", env, recorder, scenario.output.bev_fps, listener)
        while True:
            t0 = time.perf_counter()
            need_depth = lidar is not None and lidar.needs_depth
            if reactive_opts is not None:
                from ..rl.traffic import sync_visibility
                sync_visibility(env)
            rendered = env.render(sorted(set(video_cams) | set(cameras)), depth=need_depth,
                                  opacity=scenario.refine.enabled and scenario.refine.opacity_gate,
                                  class_opacity=scenario.refine.actor_gate if scenario.refine.enabled else None)
            t_render = time.perf_counter() - t0
            t_refine = 0.0
            if refiner is not None:
                t_r = time.perf_counter()
                rendered["rgb"].update(refiner({c: rendered["rgb"][c] for c in cameras}, opacity=rendered.get('opacity'),
                                               actor_mask=rendered.get('class_opacity')))
                t_refine = time.perf_counter() - t_r
            if videos:
                videos.camera({c: rendered["rgb"][c] for c in video_cams}, info)
            if trace is not None and cameras:
                trace.add(info, {c: rendered["rgb"][c] for c in cameras})
            points = lidar.sweep(rendered.get("depth")) if lidar is not None else None
            if videos and points is not None and len(points):
                note = lidar.source + (" + refiner" if getattr(lidar, "refined", False) else "")
                videos.lidar(points, note)
            obs = build_observation(env, rendered, info, cameras, ego_agent.image_size, points)

            t1 = time.perf_counter()
            input_state = {"step": info["step"], "time": info["time"],
                           "frame": env.frame, **_route_offset(env),
                           "lidar_origin_fl": plan_origin(env, "lidar").tolist()}
            if os.environ.get('AETHER_E8') == '1':
                contacts=[]
                for actor in env.traffic.agents():
                    if actor.source == 'recorded' or not actor.binding.startswith('asset:'):
                        continue
                    st=actor.state
                    local=np.array([[x,y,-st.height/2,1] for x in (-.4*st.length,.4*st.length)
                                    for y in (-.4*st.width,.4*st.width)])
                    pose=env.geometry.to_road(actor.scene_pose)
                    contacts.extend((local@pose.T)[:,:3].tolist())
                input_state['inserted_vehicle_footprint_contacts']=contacts
            if info["step"] == 0:
                meta["initial_observation"] = input_state
            planner_called=cadence is None or cadence.due(info['time'])
            action = ego_agent.act(obs) if planner_called else cadence.at(env.state,info['time'])
            input_state['planner_called']=planner_called
            input_state['forecast_age_s']=0. if planner_called else info['time']-cadence.time
            if planner_called:meta['planner_observations'].append(dict(step=info['step'],time=info['time'],frame=env.frame))
            t_agent = time.perf_counter() - t1
            if action is None:
                terminated_by = "agent_stopped"
                break
            if cadence is not None and not isinstance(action,Plan):
                raise TypeError('Explicit inference cadence requires a waypoint planner')
            plan_log = None
            if isinstance(action, Plan):
                if planner_called:action = calibrated_plan(env, action)
                origin = plan_origin(env, action.frame)
                if cadence is not None and planner_called:cadence.update(action,origin,env.state,info['time'])
                from ..agents.tracker import rear_axle_reference
                plan_log = np.round(rear_axle_reference(action, origin)[1:, :2], 3).tolist()
                accel, steer_rate = tracker.control(action, env.state.v, env.state.steer, origin)
                if videos:
                    videos.plan_world = _plan_to_world(action, env, origin)
            elif isinstance(action, Control):
                accel, steer_rate = action.accel, action.steer_rate
            else:
                raise TypeError(f"agent returned {type(action).__name__}; expected Plan or Control")

            t2 = time.perf_counter()
            result = env.step(accel, steer_rate)
            info = result.info
            recorder.add(info)
            if videos:
                if info["events"]:
                    videos.collided |= {e["other"] for e in info["events"] if e.get("other")}
                    videos.alerts = [f"{e.type.replace('_', ' ')} at t={e.time:.2f}s"
                                     for e in env.events[-3:]]
                videos.advance(info["time"], info)
            t_step = time.perf_counter() - t2
            steps_log.write(json.dumps({"step": info["step"], "time": info["time"],
                                        "accel": accel, "steer_rate": steer_rate,
                                        "render_s": round(t_render, 4), "refine_s": round(t_refine, 4),
                                        "agent_s": round(t_agent, 4),
                                        "step_s": round(t_step, 4), "command": info.get("command"),
                                        "command_raw": info.get("command_raw"),
                                        "command_lateral": info.get("command_lateral"),
                                        "speed": round(info["ego"]["speed"], 3),
                                        "steer": round(env.state.steer, 4),
                                        "plan_rear_axle": plan_log,
                                         "plan_dt": float(action.dt) if isinstance(action,Plan) else None,
                                         "observation": input_state,
                                        **_route_offset(env),
                                        "events": [e["type"] for e in info["events"]]}) + "\n")
            steps_log.flush()
            if verbose:
                ev = ",".join(e["type"] for e in info["events"]) or "-"
                print(f"[step {info['step']:03d}] t={info['time']:5.2f}s v={info['ego']['speed']:5.2f} "
                      f"a={accel:+.2f} rc={info['route_progress']:.2f} events={ev} "
                      f"render={t_render * 1e3:.0f}ms refine={t_refine * 1e3:.0f}ms "
                      f"agent={t_agent * 1e3:.0f}ms")
            if result.terminated:
                terminated_by = info["terminated_by"]
                break
            if result.truncated:
                terminated_by = "time_limit"
                break
        # Final camera frame for the end state, and the last BEV frames.
        if videos:
            rendered = env.render(video_cams)
            videos.camera(rendered["rgb"], info)
            videos.advance(info["time"] + env.dt, info)

        events = [e.to_dict() for e in env.events]
        write_events(run / "events.csv", events)
        files = recorder.write(run, scenario.output.trajectory_hz)
        expert = lambda t: env.route.progress(*_logged_center(env, t))  # noqa: E731
        metrics = score_episode(recorder.steps, events, env.route, expert, terminated_by).to_dict()
        (run / "metrics.json").write_text(json.dumps(metrics, indent=2))
        meta.update(finished=_dt.datetime.now().isoformat(), wall_s=round(time.time() - started, 2),
                    steps=info["step"], terminated_by=terminated_by,
                    vehicle=env.profile.name, files={k: v.name for k, v in files.items()},
                    videos=videos.close() if videos else {}, refine_failures=getattr(refiner, "failures", 0),
                    footprint_basis_adjustments=env.footprint_basis_adjustments,
                    lidar=getattr(lidar, "source", None), collision_stats=env.collision.stats)
        meta["lidar_sidecar"] = identity(getattr(lidar, "sidecar", None))
        meta['provenance']['lidar_sidecar']=meta['lidar_sidecar']
        meta['vru_triggers'] = [{'id': w.id, 'started_at': w.started_at,
                                 'trigger_state':w.trigger_state}
                                for w in env.pedestrians.walkers]
        videos = None
        (run / "run.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=str))
        if verbose:
            print(f"[aether] {terminated_by}: score={metrics['score']:.3f} nc={metrics['nc']} "
                  f"dac={metrics['dac']} ep={metrics['ep']:.2f} rc={metrics['rc']:.2f} → {run}")
        return RunResult(run, metrics, info["step"], terminated_by)
    finally:
        steps_log.close()
        if trace is not None:
            trace.close()
        if videos is not None:
            videos.close()
        if refiner is not None:
            refiner.close()
        if ego_agent is not None:
            ego_agent.close()
        if env is not None:
            env.close()
        # Written only after successful rollout AND cleanup. A metrics file
        # written just before a failing adapter shutdown is not a completed run.
        import sys
        from ..eval.provenance import source_digest
        if sys.exc_info()[0] is None and meta.get('finished'):
            atomic_json(run/'completion.json',{'complete':source_digest()==meta['provenance']['source_sha256'],
                        'source_sha256':meta['provenance']['source_sha256']})


def _split_reactive(scenario: Scenario) -> tuple[Scenario, dict | None]:
    """``traffic.model: {type: reactive, ...}`` = the scene's own recorded vehicles
    driven by :class:`aether.rl.traffic.ReactiveTraffic` (log replay until the ego
    or another car is in the way, then IDM; extra IDM cars keep at least
    ``min_vehicles`` around the ego).  The manager gets an empty IDM model so it
    allocates asset slots for the extra cars."""
    model = scenario.traffic.model or {}
    if str(model.get("type", "")).lower() != "reactive":
        return scenario, None
    opts = {k: v for k, v in model.items() if k != "type"}
    traffic = scenario.traffic.model_copy(update={
        "model": {"type": "idm", "count": 0}, "hide_originals": True, "keep": [],
        "max_vehicles": int(opts.get("max_extra", scenario.traffic.max_vehicles))})
    return scenario.model_copy(update={"traffic": traffic}), opts


def _perturb_start(env: AetherEnv, scenario: Scenario, info: dict) -> dict:
    """``ego.start_offset`` ({lateral: m left, yaw_deg}): a fixed displacement of
    the logged start state.  ``ego.start_noise`` ({lateral: m, yaw: rad, speed:
    relative}): a seeded perturbation on top, so that seeds differ for a
    deterministic planner; seed 0 adds none."""
    noise = scenario.ego.start_noise or {}
    offset = scenario.ego.start_offset or {}
    if not offset and (not noise or scenario.sim.seed == 0):
        return info
    from dataclasses import replace
    rng = np.random.default_rng(scenario.sim.seed)
    st = env.state
    use = bool(noise) and scenario.sim.seed != 0
    lat = float(offset.get("lateral", 0.0)) + (float(noise.get("lateral", 0.0)) * rng.uniform(-1, 1) if use else 0.0)
    yaw = math.radians(float(offset.get("yaw_deg", 0.0))) + (float(noise.get("yaw", 0.0)) * rng.uniform(-1, 1) if use else 0.0)
    spd = float(noise.get("speed_mps", 0.0)) * rng.uniform(-1, 1) if use else 0.0
    relative_spd = float(noise.get("speed", 0.0)) * rng.uniform(-1, 1) if use else 0.0
    env.state = replace(st, x=st.x - lat * math.sin(st.yaw), y=st.y + lat * math.cos(st.yaw),
                        yaw=st.yaw + yaw, v=max(0.0, st.v * (1.0 + relative_spd) + spd))
    env._prev_ego = env.ego_box()
    return env.info()


def _route_offset(env: AetherEnv) -> dict[str, float]:
    """Ego offset from the recorded trajectory (where the reconstruction was
    observed): lateral distance (m) and heading difference (rad)."""
    box = env.ego_box()
    s, _, lat = env.route.project(box.x, box.y)
    a, b = env.route.point_at(s - 1.0), env.route.point_at(s + 1.0)
    d = (env.state.yaw - math.atan2(b[1] - a[1], b[0] - a[0]) + math.pi) % (2 * math.pi) - math.pi
    pitch, roll = env.suspension.angles
    st = env.state
    from ..eval.semantics import perception_class
    gt = [[round(a.state.x, 2), round(a.state.y, 2), round(a.state.yaw, 3), round(a.state.length, 2),
           round(a.state.width, 2), perception_class(a.state.type)] for a in env.traffic.agents()]
    gt += [[round(p.x, 2), round(p.y, 2), round(p.yaw, 3), round(p.length, 2), round(p.width, 2), 1]
            for p in env.pedestrians.agents()]
    for index,p in enumerate(env.pedestrians.agents(),len(env.traffic.agents())):
        gt[index][-1]=perception_class(p.type)
    return {"route_lateral": round(lat, 3), "route_heading": round(d, 4),
            "body_pitch": round(float(pitch), 5), "body_roll": round(float(roll), 5),
             "ego_rear_axle": [round(st.x, 3), round(st.y, 3), round(st.yaw, 4)], "gt_agents": gt,
             'gt_agent_ids':[a.state.id for a in env.traffic.agents()]+[p.id for p in env.pedestrians.agents()],
             'gt_agent_sources':['background']*len(env.traffic.agents())+['inserted_vru']*len(env.pedestrians.agents())}


def _logged_center(env: AetherEnv, t: float) -> tuple[float, float]:
    xy = env.route.xy
    i = min(t / env.frame_dt, len(xy) - 1)
    k = int(math.floor(i))
    u = i - k
    if k + 1 >= len(xy):
        return float(xy[-1, 0]), float(xy[-1, 1])
    p = (1 - u) * xy[k] + u * xy[k + 1]
    return float(p[0]), float(p[1])
