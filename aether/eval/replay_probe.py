"""Open-loop probe: drive the ego along its recorded trajectory, optionally shifted,
and record what a planner sees, plans and detects.

    python -m aether.eval.replay_probe nuscenes-0383 --agent uniad --source render \
        --refine ft --lateral 2.0 --yaw 0 --out outputs/probes/uniad/nuscenes-0383/render-ft-l2.0-y0

The ego is placed, every ``--dt`` seconds, at the logged rear-axle pose moved
``--lateral`` metres to the left (negative: right) and turned by ``--yaw``
degrees, with the logged speed.  Background traffic is the recorded log.  The
planner therefore never changes the trajectory: what changes between probes is
only the sensor input.

``--source real`` gives the planner the dataset's camera images of the nearest
reconstruction frame (at the rendering resolution, so only the image content
differs from ``--source render``); it requires ``--lateral 0 --yaw 0``.

Writes ``probe.npz`` (per step: time, ego pose, LiDAR origin, plan as rear-axle
(forward, left), recorded agents as ground truth) and, for UniAD / VAD with
``AETHER_DUMP_DET=1``, the planner's 3D detections in ``agent/<name>/det_XXXX.npz``.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SCEN = ROOT / "configs" / "scenarios"
REFINE = {"released": "nvidia/difix", "ft": str(ROOT / "outputs" / "difix_ft" / "smoke" / "diffusers")}


def _real_images(env, frame: int, cameras: list[str], size: dict[str, tuple[int, int]]) -> dict[str, np.ndarray]:
    from PIL import Image
    from ..paths import resolve
    root = resolve(env.bundle.manifest["processed"]) / "images"
    out = {}
    for name in cameras:
        calibration=getattr(env,'sensor_calibration',None)
        if calibration is not None and calibration.reconstruction_undistort:
            # The caller already converted the frame index to the dataset's
            # absolute time. The calibration loader takes local frame indices.
            image=calibration.real_image(name,frame-calibration.start)
            if (image.shape[1],image.shape[0])!=size[name]:
                raise ValueError('Rectified real input must match the physical camera delivery size')
            out[name]=image
            continue
        idx = env.rig.cameras[name].index
        path = root / f"{frame:03d}_{idx}.jpg"
        img = Image.open(path).convert("RGB")
        w, h = size[name]
        if img.size != (w, h):
            img = img.resize((w, h), Image.BICUBIC)
        out[name] = np.asarray(img)
    return out


def _external_images(root, step: int, cameras: list[str], size: dict[str, tuple[int, int]]) -> dict[str, np.ndarray]:
    """Images another simulator rendered for this probe step (same time, same lateral/yaw offset)."""
    from PIL import Image
    out = {}
    for name in cameras:
        cands = [Path(root) / f"{step:03d}_{name}.{ext}" for ext in ("png", "jpg")]
        path = next((c for c in cands if c.is_file()), None)
        if path is None:
            raise FileNotFoundError(f"external image missing: {cands[0]}")
        img = Image.open(path).convert("RGB")
        if img.size != size[name]:
            img = img.resize(size[name], Image.BICUBIC)
        out[name] = np.asarray(img)
    return out


def _real_lidar(env, frame: int) -> np.ndarray:
    from ..paths import resolve
    root = resolve(env.bundle.manifest['processed'])
    corrected = root / 'lidar_gt' / f'{frame:03d}.npz'
    if corrected.is_file():
        with np.load(corrected) as z:
            return np.column_stack([z['points'], z['intensity']]).astype(np.float32)
    path = root / 'lidar' / f'{frame:03d}.bin'
    from ..sensors.raw import read_lidar_points
    points=read_lidar_points(path,env.bundle.dataset,only_360=True)
    points = points[:, :4].copy()
    if len(points) == 0 or not np.isfinite(points).all():
        raise ValueError(f'Empty/non-finite recorded LiDAR: {path}')
    if points[:, 3].max() > 1.5:
        points[:, 3] /= 255.0
    return points


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("scene")
    p.add_argument("--agent", required=True)
    p.add_argument("--source", choices=["render", "real", "external"], default="render",
                   help="external: images rendered by another simulator, <image-dir>/<step:03d>_<CAM>.(jpg|png)")
    p.add_argument("--image-dir", type=Path, default=None, help="--source external: per-step camera images")
    p.add_argument("--refine", choices=["off", "released", "ft"], default="off")
    p.add_argument('--refine-model', default=None, help='Explicit candidate model; use with --refine ft')
    p.add_argument('--refine-strength',type=float,default=1.,help='Fixed residual strength,0..1; default original full refinement')
    p.add_argument('--flow-consistency', action='store_true', help='Opt-in GT-free refinement geometry alignment')
    p.add_argument('--opacity-gate', action='store_true', help='Opt-in raw-render support blend; no calibrated-safety claim')
    p.add_argument("--lateral", type=float, default=0.0, help="m, left positive")
    p.add_argument("--yaw", type=float, default=0.0, help="deg, left positive")
    p.add_argument("--dt", type=float, default=0.5)
    p.add_argument("--max-steps", type=int, default=400)
    p.add_argument("--out", required=True)
    p.add_argument("--cuda", default="0")
    p.add_argument("--save-every", type=int, default=0, help="save the planner's camera images every N steps (E1)")
    p.add_argument('--scenario-dir', type=Path, default=SCEN)
    p.add_argument('--input-color-order', choices=['RGB', 'BGR'], default=None,
                   help='Explicit legacy/native adapter contract diagnostic; default from adapter YAML')
    p.add_argument('--sensor-contract', choices=['legacy', 'calibrated', 'logged'], default='legacy',
                   help='Calibrated physical rig, or exact logged-pose sensor diagnostic (zero offsets only)')
    p.add_argument('--history-steps',type=int,default=0,help='Past-only physical prefix before the measured window')
    p.add_argument('--history-mode',choices=['cold','warm'],default='cold',help='Warm calls planner on prefix; cold withholds exactly those calls')
    p.add_argument('--photon-cache',type=Path,default=None,help='Immutable raw RGB realization shared by matched history probes')
    p.add_argument('--photon-cache-mode',choices=['read','record'],default='read')
    a = p.parse_args(argv)
    if a.source == "real" and (a.lateral or a.yaw or a.refine != "off"):
        p.error("--source real needs --lateral 0 --yaw 0 --refine off")
    if a.source == "external" and (a.image_dir is None or a.refine != "off"):
        p.error("--source external needs --image-dir and --refine off (the other simulator's own output is probed)")
    if a.refine_model is not None and a.refine != 'ft':
        p.error('--refine-model requires --refine ft')
    if not 0<=a.refine_strength<=1:p.error('--refine-strength must be in0..1')
    if a.flow_consistency and a.refine=='off':p.error('--flow-consistency requires enabled refinement')
    if a.opacity_gate and (a.refine=='off' or a.flow_consistency):p.error('--opacity-gate requires enabled refinement and a separate flow control')
    if a.sensor_contract == 'logged' and (a.lateral or a.yaw):
        p.error('Exact logged sensor poses cannot be used for off-trajectory probes')
    if a.history_steps<0 or a.max_steps<1 or a.dt<=0:p.error('History/measurement lengths and dt must be valid')
    if a.history_steps and a.photon_cache is None:p.error('History comparisons require frozen photon inputs')
    if a.photon_cache and (a.refine!='off' or a.flow_consistency or a.opacity_gate):
        p.error('Frozen photon pilot currently supports raw camera-only probes without NVR')

    os.environ.setdefault("AETHER_DUMP_DET", "1")
    os.environ.setdefault("UNIAD_VIS", "0")
    os.environ.setdefault("VAD_VIS", "0")
    from ..agents import create_agent
    from ..agents.base import Plan
    from ..agents.observation import build_observation
    from ..config import load_scenario
    from ..sim.env import AetherEnv
    from ..sim.runner import _Refiner, plan_origin, calibrated_plan
    from .semantics import perception_class

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    total_steps=a.max_steps+a.history_steps
    overrides = {"sim": {"dt": a.dt, "max_steps": total_steps, "seed": 0},
                 "ego": {"start_noise": {}},
                 "termination": {"stop_on": []},
                 "refine": {"enabled": a.refine != "off", "required": True,
                            "model": a.refine_model or REFINE.get(a.refine, REFINE["ft"]),
                            "strength":a.refine_strength,'flow_consistency':a.flow_consistency,'opacity_gate':a.opacity_gate},
                 "output": {"videos": False}}
    scenario = load_scenario(a.scenario_dir / f"{a.scene}-replay.yaml", overrides)
    if a.sensor_contract != 'legacy':
        scenario.render.sensor_calibration = 'processed'
        scenario.agent.extrinsics = 'scene'
    env = AetherEnv(scenario)
    calibration = env.sensor_calibration
    agent = create_agent(a.agent, out, a.cuda, **scenario.agent.options)
    if a.photon_cache and agent.needs_lidar:raise ValueError('Frozen photon history pilot is camera-only')
    if a.input_color_order:
        from ..agents.external import ExternalAgent
        if not isinstance(agent, ExternalAgent) or agent.spec.protocol != 'tuple':
            raise ValueError('--input-color-order requires a tuple external adapter')
        agent.spec = replace(agent.spec, image_color_order=a.input_color_order)
    cameras = [c for c in (agent.cameras or env.rig.camera_names) if c in env.cameras]
    refiner = _Refiner(scenario.refine, a.cuda) if scenario.refine.enabled else None
    lidar_provider = None
    if agent.needs_lidar and a.source == 'external':
        raise ValueError('--source external is camera-only (the compared simulator renders no LiDAR)')
    if agent.needs_lidar and a.source == 'render':
        from ..sensors.provider import LidarProvider
        lidar_provider = LidarProvider(env, scenario.lidar)
    size = {c: (int(env.cameras[c].width), int(env.cameras[c].height)) for c in cameras}
    try:
        agent.setup({"scene": env.bundle.id, "profile": env.profile, "dt": env.dt, "frame_dt": env.frame_dt,
                     "route_xy": env.route.xy, "camera_names": cameras,
                     "lidar_mount": env.agent_lidar_mount(), "workdir": str(out / "agent")})
        agent.reset()
        env.reset()
        tr = env.geometry.track
        tt = np.asarray(tr.t, dtype=float) - float(tr.t[0])
        xs, ys, yaws = np.asarray(tr.x, float), np.asarray(tr.y, float), np.unwrap(np.asarray(tr.yaw, float))
        vs = np.asarray(tr.speed(), float)
        lidar = plan_origin(env, "lidar")
        lat, dyaw = a.lateral, math.radians(a.yaw)
        rec = {k: [] for k in ("t", "frame", "ego", "plan", "plan_frame", "plan_axes", "agents", "timing")}
        lidar_pose_records = []
        t_end = min(tt[-1], (env.num_frames - 1) * env.frame_dt)
        from .replay_inputs import FrozenRGB,cache_contract,frame_context,rgb_digest,digest,call_planner,detection_offset
        photon_cache=None;input_audit=[];prefix_audit=[]
        if a.history_steps and (total_steps-1)*a.dt>t_end+1e-6:
            raise ValueError('Scene too short for the predeclared common history and measured window')
        if a.photon_cache:
            photon_cache=FrozenRGB(a.photon_cache,cache_contract(env,scenario,source=a.source,cameras=cameras,
                sensor_contract=a.sensor_contract,total_steps=total_steps,dt=a.dt,lateral=a.lateral,yaw=a.yaw),a.photon_cache_mode)
        k = 0
        while k * a.dt <= t_end + 1e-6 and k < total_steps:
            t = round(k * a.dt, 9)
            x, y, yw, v = (float(np.interp(t, tt, arr)) for arr in (xs, ys, yaws, vs))
            yr = float(np.interp(t + 0.25, tt, yaws) - np.interp(max(t - 0.25, 0.0), tt, yaws)) / 0.5
            steer = math.atan(env.profile.wheelbase * yr / v) if v > 0.5 else 0.0
            x, y = x - lat * math.sin(yw), y + lat * math.cos(yw)
            env.time = t
            env.step_index = k
            if k:
                env.traffic.advance(env.time, env.ego_agent(), env.frame)
                env.pedestrians.advance(env.time, env.ego_agent())
            env.state = replace(env.state, x=x, y=y, yaw=yw + dyaw, v=v, steer=steer, accel=0.0, steer_rate=0.0)
            env.suspension.reset(*env._ground_attitude()[1:])
            info = env.info()
            exact = a.sensor_contract == 'logged'
            camera_poses = {c: calibration.camera_pose(c, env.frame) for c in cameras} if exact else None
            actual_lidar_pose = calibration.lidar_pose(env.frame) if exact else None
            input_frame = env.frame + (calibration.start if calibration is not None else 0)
            t0 = time.perf_counter()
            if photon_cache is not None:
                context=frame_context(env,info,cameras,camera_poses,input_frame,a.source)
                def produce_rgb():
                    return (_real_images(env,input_frame,cameras,size) if a.source=='real' else
                            env.render(cameras,camera_poses=camera_poses)['rgb'])
                images,photon_entry=photon_cache.get(k,context,produce_rgb)
                rendered={'rgb':images}
            elif a.source == "real":
                rendered = {"rgb": _real_images(env, input_frame, cameras, size)}
            elif a.source == "external":
                rendered = {"rgb": _external_images(a.image_dir, k, cameras, size)}
            else:
                rendered = env.render(cameras, depth=lidar_provider is not None and lidar_provider.needs_depth,
                                      camera_poses=camera_poses, opacity=scenario.refine.opacity_gate,
                                      class_opacity=scenario.refine.actor_gate if refiner is not None else None)
                if refiner is not None:
                    rendered["rgb"].update(refiner({c: rendered["rgb"][c] for c in cameras},opacity=rendered.get('opacity'),
                                                   actor_mask=rendered.get('class_opacity')))
            t1 = time.perf_counter()
            if a.save_every and k % a.save_every == 0:
                from PIL import Image
                (out / "images").mkdir(exist_ok=True)
                for c in cameras:
                    Image.fromarray(rendered["rgb"][c]).save(out / "images" / f"{k:03d}_{c}.jpg", quality=95)
            points = None
            if agent.needs_lidar:
                points = (_real_lidar(env, input_frame) if a.source == 'real' else
                          lidar_provider.sweep(rendered.get('depth'), pose_override=actual_lidar_pose))
            obs = build_observation(env, rendered, info, cameras, agent.image_size, points)
            if exact:
                # Use one common body frame for all mounts, with actual L2C.
                mount = env.agent_lidar_mount()
                vehicle_pose = actual_lidar_pose @ np.linalg.inv(mount)
                for c in cameras:
                    obs.cameras[c]['mount'] = np.linalg.inv(vehicle_pose) @ camera_poses[c]
                obs.lidar_mount = mount
                vehicle_road = env.geometry.road_from_scene @ vehicle_pose
                obs.ego['rear_axle'] = vehicle_road[:2, 3].tolist()
                obs.ego['yaw'] = math.atan2(vehicle_road[1, 0], vehicle_road[0, 0])
            if photon_cache is not None:
                audit=dict(physical_step=k,time=t,frame=env.frame,rgb_sha256=photon_entry['rgb_sha256'],
                    world_sha256=photon_entry['context_sha256'],
                    observation_sha256=digest(dict(rgb=rgb_digest(obs.images),ego=obs.ego,cameras=obs.cameras,
                        lidar_mount=obs.lidar_mount,command=obs.command,time=obs.time,step=obs.step)),
                    planner_called=call_planner(k,a.history_steps,a.history_mode))
                (prefix_audit if k<a.history_steps else input_audit).append(audit)
            if not call_planner(k,a.history_steps,a.history_mode):
                k+=1
                continue
            action = agent.act(obs)
            t2 = time.perf_counter()
            if action is None:
                raise RuntimeError(f'{a.agent} stopped at probe step {k}')
            if k<a.history_steps:
                k+=1
                continue
            if exact:
                model_mount=action.extra.get('model_lidar_mount') if isinstance(action,Plan) else None
                reference_pose=actual_lidar_pose if model_mount is None else vehicle_pose@np.asarray(model_mount)
                lidar_road=env.geometry.road_from_scene@reference_pose
                # Detector coordinates use the advertised RFU model reference.
                # Historical native RFU references retain their original axes.
                lidar_pose_records.append([*lidar_road[:2,3],math.atan2(lidar_road[1,1],lidar_road[0,1])])
            if isinstance(action, Plan):
                action = calibrated_plan(env, action)
            # plan as (forward, left) of the rear axle
            plan = (action.forward_left() + plan_origin(env, action.frame)) if isinstance(action, Plan) else np.zeros((0, 2))
            rec["t"].append(t)
            rec["frame"].append(env.frame)
            rec["ego"].append([*obs.ego['rear_axle'], obs.ego['yaw'], v])
            rec["plan"].append(plan[:6] if len(plan) >= 6 else np.pad(plan, ((0, 6 - len(plan)), (0, 0))))
            rec["plan_frame"].append(getattr(action, "frame", ""))
            rec["plan_axes"].append(getattr(action, "axes", ""))
            rec["agents"].append([[g["x"], g["y"], g["yaw"], g["length"], g["width"], g.get("height", 1.5),
                                   perception_class(g.get("type","car"))] for g in info["agents"]])
            rec["timing"].append([t1 - t0, t2 - t1])
            k += 1
        n_ag = max((len(g) for g in rec["agents"]), default=0)
        agents = np.full((len(rec["agents"]), n_ag, 7), np.nan)
        for i, g in enumerate(rec["agents"]):
            if g:
                agents[i, :len(g)] = g
        np.savez_compressed(out / "probe.npz", t=np.array(rec["t"]), frame=np.array(rec["frame"]),
                            ego=np.array(rec["ego"]), plan=np.array(rec["plan"]), agents=agents,
                            lidar_origin=lidar, timing=np.array(rec["timing"]),
                            **({'lidar_pose_road': np.asarray(lidar_pose_records)} if lidar_pose_records else {}))
        from .provenance import capture
        photon_manifest=photon_cache.finish() if photon_cache is not None else None
        (out / "probe.json").write_text(json.dumps({
            "scene": a.scene, "agent": a.agent, "source": a.source, "refine": a.refine, "lateral": lat,
            "yaw_deg": a.yaw, "dt": a.dt, "steps": len(rec["t"]),
            'history_steps':a.history_steps,'history_mode':a.history_mode,
            'measured_start_s':a.history_steps*a.dt,'detection_step_offset':detection_offset(a.history_steps,a.history_mode),
            'prefix_inputs':prefix_audit,'measured_inputs':input_audit,'photon_cache_manifest':photon_manifest,
            "input_color_order": getattr(getattr(agent, 'spec', None), 'image_color_order', 'RGB'),
            'planner_lidar_reference':getattr(getattr(agent,'spec',None),'lidar_reference','physical'),
            'planner_model_reference_height_m':getattr(getattr(agent,'spec',None),'model_reference_height_m',None),
            'planner_image_size':agent.image_size,
            "sensor_contract": a.sensor_contract,
            "sensor_calibration": calibration.describe() if calibration is not None else None,
            "refiner_model": scenario.refine.model if scenario.refine.enabled else None,
            "refiner_strength": scenario.refine.strength if scenario.refine.enabled else None,
            'refiner_flow_consistency':scenario.refine.flow_consistency if scenario.refine.enabled else False,
            'refiner_opacity_gate':scenario.refine.opacity_gate if scenario.refine.enabled else False,
            "plan_frame": rec["plan_frame"][0] if rec["plan_frame"] else None,
            "agent_types": {"0": "car", "1": "pedestrian"}, "lidar_origin_fl": lidar.tolist(),
            "ego_dimensions": [env.profile.length,env.profile.width],
            "mean_render_s": float(np.mean([r[0] for r in rec["timing"]])) if rec["timing"] else None,
            "mean_agent_s": float(np.mean([r[1] for r in rec["timing"]])) if rec["timing"] else None,
            "complete": k == min(total_steps, int(np.floor(t_end / a.dt + 1e-6)) + 1),
            "lidar_source": ('recorded' if a.source == 'real' else lidar_provider.source) if agent.needs_lidar else None,
            "provenance": capture(scenario, env.bundle.checkpoint,agent=a.agent)}, indent=1))
        print(f"[probe] {a.scene} {a.agent} {a.source}/{a.refine} lat={lat} yaw={a.yaw}: {len(rec['t'])} steps -> {out}")
    finally:
        if refiner is not None:
            refiner.close()
        agent.close()
        env.close()


if __name__ == "__main__":
    main()
