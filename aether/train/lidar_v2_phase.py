"""Train the AETHER LiDAR v2 head on the shared camera Gaussians.

    python aether/train/lidar_v2_phase.py \
        --config_file third_party/drivestudio/configs/omnire.yaml \
        --resume_from data/scenes/pandaset-120/recon/checkpoint.pth \
        --output_root outputs/lidar_v2 --project pandaset-120 --run_name v2 \
        --num_iters 6000 [--freeze_geometry] \
        dataset=pandaset/6cams data.data_root=data/pandaset/processed data.scene_idx=120

Geometry is fine-tuned jointly with the RGB loss unless ``--freeze_geometry``
(then only the LiDAR features, decoder and sensor prior train, and the
camera checkpoint stays bit-identical).  Dynamic classes are rasterised at
their per-frame pose.  LiDAR training uses the reconstruction's train frames
only; the held-out frames are evaluated at the end (``eval.json``) with
``aether.eval.lidar_metrics``.  Writes ``lidar_v2.pt`` (+ the joint camera
checkpoint when geometry is trained).
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import torch

from aether.train.joint_phase import (  # noqa: E402  (also puts DriveStudio on sys.path)
    disable_densification, set_seeds, setup,
)
from datasets.driving_dataset import DrivingDataset  # noqa: E402
from utils.misc import import_str  # noqa: E402

from aether.eval.lidar_metrics import evaluate_frame, grid_points, summarise  # noqa: E402
from aether.train.phase_schedule import ContinuationSchedule
from aether.scene.ego_masks import restore_dataset_ego_masks
from aether.eval.provenance import source_digest,git_state,atomic_json
from aether.render.lidar_v2 import (  # noqa: E402
    BeamTable, GaussianLidarFeaturesV2, HashFeatureField, LidarV2Config, TrackedFeatures, LidarV2Head, bin_to_beams,
    material_lidar_opacity,
    valid_return_mask,
)

logger = logging.getLogger()
DYNAMIC = ("RigidNodes", "DeformableNodes", "SMPLNodes")


def cache_gt(dataset, lidar_dir: Path, device) -> list[dict]:
    """Per-frame LiDAR GT from the DriveStudio LiDAR source, with intensities.

    DriveStudio drops a few rays at load time, so the raw ``.bin`` rows do not
    line up with its rays; intensities are matched by nearest endpoint (in the
    sensor frame) instead of by index (the old ``read_bin_intensity`` returned
    all zeros on PandaSet because of that)."""
    from scipy.spatial import cKDTree
    src = dataset.lidar_source
    only_360 = bool(getattr(getattr(src, "data_cfg", None), "only_use_360_lidar", False))
    out = []
    for t in range(src.lidar_to_worlds.shape[0]):
        rays = src.get_lidar_rays(t)
        L = src.lidar_to_worlds[t].to(device)
        dirs = rays["lidar_viewdirs"].to(device)
        ranges = rays["lidar_ranges"].squeeze(-1).to(device)
        inten = torch.zeros_like(ranges)
        path = Path(src.lidar_filepaths[t]) if hasattr(src,'lidar_filepaths') else lidar_dir / f"{t:03d}.bin"
        if path.exists():
            from aether.sensors.raw import read_lidar_points
            kind=type(src).__name__.lower()
            dataset_kind='pandaset' if 'panda' in kind else ('nuplan' if 'nuplan' in kind else 'nuscenes')
            arr=read_lidar_points(path,dataset_kind,only_360=only_360)
            end_s = ((dirs @ L[:3, :3]) * ranges[:, None]).cpu().numpy()     # sensor-frame endpoints
            o_s = (rays["lidar_origins"][0].to(device) - L[:3, 3]) @ L[:3, :3]
            end_s = end_s + o_s.cpu().numpy()
            dist, idx = cKDTree(arr[:, :3]).query(end_s, workers=-1)
            scale = 255.0 if arr[:, 3].max() > 1.5 else 1.0
            val = np.where(dist < 0.05, arr[idx, 3] / scale, 0.0)
            inten = torch.from_numpy(val.astype(np.float32)).to(device)
        out.append(dict(origin_w=rays["lidar_origins"][0].to(device), dirs_w=dirs, ranges=ranges,
                        intensity=inten, lidar2world=L))
    return out


def cache_gt_raw(gt_dir: Path, device) -> list[dict]:
    """Sweeps written by ``tools/pandaset_lidar_gt`` (correct sensor poses,
    per-point times, sensor velocity) in the same dict layout as
    :func:`cache_gt`."""
    out = []
    for f in sorted(gt_dir.glob("[0-9][0-9][0-9].npz")):
        z = np.load(f)
        L = torch.tensor(z["pose"], dtype=torch.float32, device=device)
        p = torch.tensor(z["points"], dtype=torch.float32, device=device)
        v_w = torch.tensor(z["velocity"], dtype=torch.float32, device=device)
        v_s=L[:3,:3].T@v_w
        times=torch.tensor(z['time'],dtype=torch.float32,device=device)
        # Published world points are ego-motion compensated at the sweep pose.
        # Recover physical beam-frame rays; use the same first-order translation
        # model as SplatAD, then reapply it when comparing point clouds.
        beam_points=p-v_s[None]*times[:,None]
        r = beam_points.norm(dim=1)
        ok = r > 0.5
        raw_points=p[ok]
        p, r = beam_points[ok], r[ok]
        d_s = p / r[:, None]
        out.append(dict(origin_w=L[:3, 3], dirs_w=d_s @ L[:3, :3].T, ranges=r,
                        intensity=torch.tensor(z["intensity"][ok.cpu().numpy()], device=device),
                        time=torch.tensor(z["time"][ok.cpu().numpy()], device=device),
                        velocity=v_s, raw_points_sensor=raw_points, lidar2world=L))
    return out


def sensor_dirs(gt: dict) -> torch.Tensor:
    R = gt["lidar2world"][:3, :3]
    return gt["dirs_w"] @ R          # world -> sensor (row vectors: d_s = R^T d_w)


def estimate_beams(cache: list[dict], frames, n_beams: int, az_res: float) -> BeamTable:
    els = []
    for f in frames[:: max(1, len(frames) // 20)]:
        d = sensor_dirs(cache[f])
        els.append(torch.rad2deg(torch.atan2(d[:, 2], d[:, :2].norm(dim=1))).cpu().numpy())
    return BeamTable.estimate(np.concatenate(els), n_beams, azimuth_resolution=az_res)


class PosedScene:
    """World-frame Gaussians of every class at a frame, with feature rows."""

    def __init__(self, trainer, feats: dict, device):
        self.trainer, self.feats, self.device = trainer, feats, device
        self._warned = set()

    def _cam(self, pose):
        from models.gaussians.basics import dataclass_camera
        return dataclass_camera(camtoworlds=pose, camtoworlds_gt=pose,
                                Ks=torch.eye(3, device=self.device), H=1, W=1)

    def gather(self, frame: int, pose: torch.Tensor, detach: bool):
        for m in self.trainer.models.values():
            if hasattr(m, "set_cur_frame"):
                m.set_cur_frame(int(frame))
        cam = self._cam(pose)
        parts = []
        for cls, feat in self.feats.items():
            model = self.trainer.models[cls]
            if cls in DYNAMIC and hasattr(model, "get_gaussians"):
                gs = model.get_gaussians(cam)
                if gs is None:
                    continue
                n = gs["_means"].shape[0]
                if n != model._means.shape[0]:
                    # instance filtering changed the row count: keep features
                    # aligned by skipping this class for the step
                    if cls not in self._warned:
                        logger.warning(f"{cls}: get_gaussians returned {n} rows for {model._means.shape[0]} "
                                       "Gaussians; class skipped")
                        self._warned.add(cls)
                    continue
                g = (gs["_means"], gs["_quats"], gs["_scales"], gs["_opacities"].reshape(-1))
            else:
                g = (model._means, model.get_quats, model.get_scaling, model.get_opacity.reshape(-1))
            if detach:
                g = tuple(t.detach() for t in g)
            if getattr(feat,'opacity_delta',None) is not None:
                g=(*g[:3],material_lidar_opacity(g[3],feat.opacity_delta))
            # per-Gaussian table, or a hash-grid field over the class's own
            # (world for the background, object-local for actors) positions
            f = feat.features if isinstance(feat, GaussianLidarFeaturesV2) else feat(model._means.detach())
            parts.append((*g, f))
        return [torch.cat([p[i] for p in parts], 0) for i in range(5)]


def gt_images(gt: dict, beams: BeamTable, cfg: LidarV2Config):
    """(range, intensity, hit, exact ray angles) on the beam grid (cached)."""
    if "_grid" not in gt:
        g = bin_to_beams(sensor_dirs(gt), gt["ranges"], gt["intensity"], beams,
                         cfg.near_plane, cfg.far_plane, return_angles=True, times=gt.get("time"))
        gt["_grid"] = g[:4]
        gt["_times"] = g[4] if len(g) > 4 else None
    return gt["_grid"]


def rs_kwargs(gt: dict) -> dict:
    """Rolling-shutter inputs for the head (empty without per-point times)."""
    if gt.get("_times") is None or gt.get("velocity") is None:
        return {}
    return {"ray_times": gt["_times"], "sensor_velocity": gt["velocity"]}


@torch.no_grad()
def calibrate_drop_threshold(head, scene, cache, frames, beams, cfg, grid=None) -> dict:
    """Ray-drop decision threshold chosen on TRAINING sweeps (accuracy of 'no return'), so the
    held-out evaluation and the runtime sensor use one calibrated operating point."""
    head.eval()
    grid = grid or [round(x, 2) for x in np.arange(0.20, 0.81, 0.05)]
    correct = np.zeros(len(grid)); total = 0
    for f in frames:
        gt = cache[f]
        g = scene.gather(f, gt["lidar2world"], detach=True)
        gr, gi, gh, ang = gt_images(gt, beams, cfg)
        pred = head(*g[:4], g[4], gt["lidar2world"], ray_angles=ang, **rs_kwargs(gt))
        drop_true = (gh <= 0.5)
        for k, th in enumerate(grid):
            keep = valid_return_mask(pred, drop_threshold=th, near=cfg.near_plane, far=cfg.far_plane)
            correct[k] += float(((~keep) == drop_true).sum())
        total += drop_true.numel()
    head.train()
    acc = correct / max(total, 1)
    k = int(np.argmax(acc))
    return {"threshold": grid[k], "train_accuracy": float(acc[k]), "accuracy_at_0.5": float(acc[grid.index(0.5)]),
            "grid": grid, "curve": acc.tolist(), "frames": [int(f) for f in frames]}


@torch.no_grad()
def evaluate(head, scene, cache, frames, beams, cfg, out_dir: Path | None = None, drop_threshold: float = 0.5) -> dict:
    head.eval()
    rows = []
    for f in frames:
        gt = cache[f]
        g = scene.gather(f, gt["lidar2world"], detach=True)
        gr, gi, gh, ang = gt_images(gt, beams, cfg)
        pred = head(*g[:4], g[4], gt["lidar2world"], ray_angles=ang, **rs_kwargs(gt))
        az, el = pred["azimuth"].cpu().numpy(), pred["elevation"].cpu().numpy()
        keep = valid_return_mask(pred,drop_threshold=drop_threshold,near=cfg.near_plane,far=cfg.far_plane)
        p = grid_points(pred["range"].cpu().numpy(), az, el, keep.cpu().numpy())
        if gt.get('_times') is not None and gt.get('velocity') is not None:
            p=p+gt['_times'].cpu().numpy()[keep.cpu().numpy(),None]*gt['velocity'].cpu().numpy()[None]
        # GT points: the raw returns (not the binned grid) for CD / F-score
        d = sensor_dirs(gt)
        ok = (gt["ranges"] > cfg.near_plane) & (gt["ranges"] < cfg.far_plane)
        q = gt['raw_points_sensor'][ok].cpu().numpy() if 'raw_points_sensor' in gt else (d[ok] * gt["ranges"][ok, None]).cpu().numpy()
        m = evaluate_frame(p, q, rays=dict(
            pred_range=pred["range"].cpu().numpy(), gt_range=gr.cpu().numpy(), hit=gh.cpu().numpy() > 0.5,
            pred_intensity=pred["intensity"].cpu().numpy(), gt_intensity=gi.cpu().numpy(),
            pred_drop=(~keep).cpu().numpy()))
        m["frame"] = int(f)
        rows.append(m)
        if out_dir is not None:
            from aether.refine.lidar_restormer import sweep_to_input
            x = sweep_to_input(pred, torch.tensor(beams.elevations))[0]
            return_diagnostics={key:pred[key].cpu().numpy().astype(np.float32)
                for key in ('range_fusion_weight','range_correction_fraction','range_moment_sigma','range_uncorrected') if key in pred}
            # rendered sweep (restorer input) + GT on the same beam grid: one
            # training / evaluation pair for the restoration network
            np.savez_compressed(out_dir / f"pred_{f:03d}.npz", points=p.astype(np.float32),
                                x=x.cpu().numpy().astype(np.float16),
                                range=pred["range"].cpu().numpy().astype(np.float32),
                                mean_range=pred["mean_range"].cpu().numpy().astype(np.float32),
                                intensity=pred["intensity"].cpu().numpy().astype(np.float32),
                                raydrop_logit=pred["raydrop_logit"].cpu().numpy().astype(np.float32),
                                drop=(~keep).cpu().numpy(), azimuth=az.astype(np.float32), elevation=el.astype(np.float32),
                                gt_range=gr.cpu().numpy().astype(np.float32), gt_intensity=gi.cpu().numpy().astype(np.float32),
                                gt_hit=gh.cpu().numpy() > 0.5, gt_points=q.astype(np.float32),**return_diagnostics)
    head.train()
    return {"mean": summarise(rows), "frames": rows,
            'point_filter_version':'runtime-near-far-v2','physical_range':[cfg.near_plane,cfg.far_plane]}


def main(args):
    if args.w_depth_tail < 0:
        raise ValueError('Tail depth loss weight must be nonnegative')
    set_seeds(args.seed)
    cfg = setup(args)
    device = torch.device("cuda")
    dataset = DrivingDataset(data_cfg=cfg.data)
    camera_mask_audit = restore_dataset_ego_masks(dataset)
    phase_source = {'source_sha256':source_digest(),'checkout':git_state(_ROOT)}
    atomic_json(Path(cfg.log_dir)/'training_input_audit.json',{
        'camera_masks':camera_mask_audit,'source':phase_source,'arguments':vars(args)})
    trainer = import_str(cfg.trainer.type)(
        **cfg.trainer, num_timesteps=dataset.num_img_timesteps, model_config=cfg.model,
        num_train_images=len(dataset.train_image_set), num_full_images=len(dataset.full_image_set),
        test_set_indices=dataset.test_timesteps, scene_aabb=dataset.get_aabb().reshape(2, 3), device=device)
    if args.from_scratch:
        trainer.init_gaussians_from_dataset(dataset=dataset)
    else:
        trainer.resume_from_checkpoint(ckpt_path=args.resume_from, load_only_model=True)
    for cls in list(trainer.models):
        if cls not in trainer.gaussian_classes and cls not in ("Sky", "Affine", "CamPose"):
            del trainer.models[cls]

    lidar_dir = Path(cfg.data.data_root) / str(cfg.data.scene_idx) / "lidar"
    raw_dir = Path(cfg.data.data_root) / str(cfg.data.scene_idx) / "lidar_gt"
    if args.lidar_gt == "raw" or (args.lidar_gt == "auto" and raw_dir.is_dir()):
        cache = cache_gt_raw(raw_dir, device)
        start=int(getattr(cfg.data,'start_timestep',0) or 0)
        cache=cache[start:start+dataset.num_img_timesteps]
        logger.info(f"LiDAR GT from {raw_dir} (sensor poses / times from the raw sequence)")
    else:
        cache = cache_gt(dataset, lidar_dir, device)
    if len(cache)!=dataset.num_img_timesteps:
        raise RuntimeError(f'LiDAR/image timeline mismatch: {len(cache)} vs {dataset.num_img_timesteps}')
    train_frames = [int(f) for f in dataset.train_timesteps]
    test_frames = sorted(set(range(len(cache))) - set(train_frames))
    # LiDAR-unseen calibration sweeps carved out of the TRAINING split (test frames never touched)
    drop_val_frames = train_frames[args.drop_val_every // 2::args.drop_val_every] if args.drop_val_every > 0 else []
    lidar_train_frames = [f for f in train_frames if f not in set(drop_val_frames)]
    matched = float(np.mean([(c["intensity"] > 0).float().mean().item() for c in cache[::10]]))
    logger.info(f"LiDAR GT: {len(cache)} sweeps, share of rays with a matched non-zero intensity {matched:.3f}")
    meta = raw_dir / "meta.json"
    if args.lidar_gt != "drivestudio" and meta.is_file():
        beams = BeamTable(sorted(json.loads(meta.read_text())["elevations_deg"]),
                          azimuth_resolution=json.loads(meta.read_text())["azimuth_resolution"])
    else:
        beams = estimate_beams(cache, train_frames, args.n_beams, args.azimuth_resolution)
    logger.info(f"beam table ({beams.n_beams}): {np.round(beams.elevations, 2).tolist()}")
    if args.beams:                       # e.g. "uniform:128:-65:12" for sensors without a beam table
        kind, n, lo, hi = args.beams.split(":")
        assert kind == "uniform", args.beams
        beams = BeamTable.uniform(int(n), float(lo), float(hi), azimuth_resolution=args.azimuth_resolution)
    hcfg = LidarV2Config(beams=beams, feature_dim=args.feature_dim, plane_depth=not args.no_plane_depth)
    hcfg.plane_blend_version = getattr(args, 'plane_blend_version', 2)
    hcfg.material_opacity=args.material_opacity
    hcfg.plane_time_correction=args.plane_time_correction
    hcfg.learned_range_fusion=args.learned_range_fusion
    hcfg.cnn_decoder=args.cnn_decoder or args.cnn_range
    hcfg.cnn_range=args.cnn_range
    hcfg.drop_alpha_prior=args.drop_alpha_prior
    if args.range_fusion_mode is not None:hcfg.range_fusion_mode=args.range_fusion_mode
    shared = None
    if args.head_from:
        # shared ray decoder (one per sensor): per-Gaussian features of every scene then live in the same
        # space, which is what a cross-scene generative model over Gaussians needs
        shared = torch.load(args.head_from, map_location="cpu", weights_only=False)
        hcfg = LidarV2Config.from_dict(shared["cfg"])
        hcfg.plane_depth = not args.no_plane_depth
        hcfg.plane_blend_version = getattr(args, 'plane_blend_version', 2)
        hcfg.material_opacity=args.material_opacity
        hcfg.plane_time_correction=args.plane_time_correction
        hcfg.learned_range_fusion=hcfg.learned_range_fusion or args.learned_range_fusion
        if args.range_fusion_mode is not None:
            if shared['cfg'].get('learned_range_fusion',False) and hcfg.range_fusion_mode!=args.range_fusion_mode:
                raise ValueError('Changing return mode needs a source before the added branch; never reinterpret learned branch weights')
            hcfg.range_fusion_mode=args.range_fusion_mode
        if [round(e, 3) for e in hcfg.beams.elevations] != [round(e, 3) for e in beams.elevations]:
            logger.warning("--head_from: beam table differs from this sequence's; using the shared head's table")
        beams = hcfg.beams
    if hcfg.range_fusion_mode=='moment_residual' and not (args.eval_only or args.range_fusion_only):
        raise ValueError('Moment training currently supports only the explicitly frozen old scene/head/features')
    head = LidarV2Head(hcfg).to(device)
    if shared is not None:
        new_fusion=hcfg.learned_range_fusion and not shared['cfg'].get('learned_range_fusion',False)
        head.load_return_state({k: v.to(device) for k, v in shared["head_state"].items()},
                               initialize_range_fusion=new_fusion)
        logger.info(f"LiDAR head initialised from {args.head_from}" + (" (decoder frozen)" if args.freeze_head else ""))
    if args.freeze_head:
        assert shared is not None, "--freeze_head needs --head_from"
        for name, prm in head.named_parameters():
            if name != "sensor_drop":            # the sensor prior stays per scene (mounting, occluders)
                prm.requires_grad_(False)
    if args.from_scratch:
        if args.material_opacity:
            raise ValueError('Material opacity currently requires a fixed-topology camera continuation')
        aabb = dataset.get_aabb().reshape(2, 3).to(device)
        local = torch.tensor([[-12.0, -12.0, -12.0], [12.0, 12.0, 12.0]], device=device)
        if args.feature_field == "hash":
            feats = {cls: HashFeatureField(aabb if cls == "Background" else local, hcfg.feature_dim,
                                           log2_size=19 if cls == "Background" else 16).to(device)
                     for cls in trainer.gaussian_classes}
        else:
            feats = {cls: TrackedFeatures(trainer.models[cls]._means, hcfg.feature_dim)
                     for cls in trainer.gaussian_classes}
    else:
        feats = {cls: GaussianLidarFeaturesV2(trainer.models[cls].num_points,hcfg.feature_dim,device,
                                             material_opacity=hcfg.material_opacity)
                 for cls in trainer.gaussian_classes}
    if args.resume_feature_state:
        if shared is None or Path(args.head_from).resolve().parent!=Path(args.resume_from).resolve().parent:
            raise ValueError('Feature warm-start needs head and its paired RGB checkpoint from the SAME output directory')
        for cls,feat in feats.items():
            saved=shared['feats'].get(cls,{})
            if not isinstance(feat,GaussianLidarFeaturesV2) or saved.get('features') is None or saved['features'].shape!=feat.features.shape:
                raise ValueError(f'Cannot align warm-start feature rows: {cls}')
            with torch.no_grad():
                feat.features.copy_(saved['features'].to(device))
                if 'opacity_delta' in saved:
                    if feat.opacity_delta is None or saved['opacity_delta'].shape!=feat.opacity_delta.shape:
                        raise ValueError(f'Cannot align warm-start material rows: {cls}')
                    feat.opacity_delta.copy_(saved['opacity_delta'].to(device))
    if args.no_dynamic:
        feats = {k: v for k, v in feats.items() if k not in DYNAMIC}
    scene = PosedScene(trainer, feats, device)

    grid_identity=None
    if args.gt_grid_cache:
        from aether.train.lidar_grid_cache import bind_frozen_grids
        grid_identity=bind_frozen_grids(cache,beams,hcfg,args.gt_grid_cache,raw_dir,
            int(getattr(cfg.data,'start_timestep',0) or 0),train_frames,gt_images,device)
        audit_path=Path(cfg.log_dir)/'training_input_audit.json'
        audit=json.loads(audit_path.read_text());audit['frozen_gt_grids']=grid_identity
        atomic_json(audit_path,audit)
    if args.eval_only:
        if args.from_scratch or not (args.head_from and args.resume_feature_state):
            raise ValueError('Evaluation-only requires an aligned existing RGB/head pair')
        pred_dir=Path(cfg.log_dir)/'eval_pred';pred_dir.mkdir(exist_ok=True)
        result=evaluate(head,scene,cache,test_frames,beams,hcfg,pred_dir)
        result.update(test_frames=test_frames,train_frames=train_frames,beams=beams.elevations,
                      eval_only=True,optimizer_updates=0,frozen_gt_grids=grid_identity)
        atomic_json(Path(cfg.log_dir)/'eval.json',result)
        logger.info('eval-only (zero updates): '+json.dumps(result['mean']))
        return

    if not args.from_scratch:
        disable_densification(trainer)
    trainer.num_iters = args.num_iters
    trainer.initialize_optimizer()
    lidar_params = [p for p in head.parameters() if p.requires_grad] + [p for f in feats.values() for p in f.parameters()]
    trainer.optimizer.add_param_group({"params": lidar_params, "lr": args.lidar_lr, "name": "lidar_v2"})
    for f in feats.values():
        if isinstance(f, TrackedFeatures):
            f.optimizer = trainer.optimizer
    if args.freeze_geometry:
        trainer.optimizer.param_groups = [g for g in trainer.optimizer.param_groups if g.get("name") == "lidar_v2"]
        for m in trainer.models.values():
            for p in getattr(m, "parameters", lambda: [])():
                p.requires_grad_(False)

    if args.range_fusion_only:
        if not (args.freeze_geometry and args.resume_feature_state and args.head_from and
                hcfg.learned_range_fusion and not args.freeze_head):
            raise ValueError('Range-fusion-only training needs frozen geometry, aligned warm-start features, enabled fusion, and an unfrozen new branch')
        for name, parameter in head.named_parameters():
            parameter.requires_grad_(name.startswith('range_fusion.'))
        for features in feats.values():
            for parameter in features.parameters():parameter.requires_grad_(False)

    schedule = ContinuationSchedule(
        trainer, args.num_iters, from_scratch=args.from_scratch,
        geometry_lr_scale=args.geometry_lr_scale,
        appearance_lr_scale=args.appearance_lr_scale)
    logger.info(f'Continuation renderer step={schedule.offset}; local phase={args.num_iters}; '
                f'geometry LR scale={schedule.geometry_scale}, appearance LR scale={schedule.appearance_scale}')
    if args.w_perceptual:
        trainer.lpips.net.eval()
        for parameter in trainer.lpips.net.parameters():
            parameter.requires_grad_(False)

    weights = dict(depth=args.w_depth, mean_depth=args.w_mean_depth, intensity=args.w_intensity, raydrop=args.w_raydrop,
                   los=args.w_los, normal=args.w_normal, depth_tail=args.w_depth_tail,
                   depth_tail_outliers=args.depth_tail_outliers)
    out_dir = Path(cfg.log_dir)
    if args.verify_warm_start:
        if not args.resume_feature_state:
            raise ValueError('Warm-start verification requires aligned feature-state loading')
        initial=evaluate(head,scene,cache,test_frames,beams,hcfg)
        atomic_json(out_dir/'warm_start_eval.json',initial)
        reference=Path(args.warm_start_reference) if args.warm_start_reference else Path(args.head_from).resolve().parent/'eval.json'
        previous=json.loads(reference.read_text())
        differences={k:abs(initial['mean'][k]-previous['mean'][k])
                     for k in ('chamfer','fscore','depth_rmse','intensity_rmse','drop_accuracy')}
        atomic_json(out_dir/'warm_start_equivalence.json',{'differences':differences,
            'complete':all(v<1e-5 for v in differences.values()),'expected':str(reference)})
        if any(v>=1e-5 for v in differences.values()):
            raise RuntimeError(f'Warm-start changed initial predictions before any update: {differences}')
    growth = None
    if args.lidar_grow:
        if args.freeze_geometry or args.from_scratch or 'Background' not in feats:
            raise ValueError('--lidar_grow needs a trainable fixed-topology continuation with Background features')
        from aether.train.lidar_growth import LidarGrowth
        growth = LidarGrowth(every=args.grow_every, stop=int(args.grow_stop * args.num_iters),
                             per_round=args.grow_per_round, seed=args.seed)
    for step in range(args.num_iters + 1):
        trainer.set_train()
        schedule.apply(trainer, step)
        trainer.optimizer_zero_grad()
        loss = {}
        if not args.freeze_geometry:
            image_infos, cam_infos = dataset.train_image_set.next(trainer._get_downscale_factor())
            image_infos = {k: v.cuda(non_blocking=True) if torch.is_tensor(v) else v for k, v in image_infos.items()}
            cam_infos = {k: v.cuda(non_blocking=True) if torch.is_tensor(v) else v for k, v in cam_infos.items()}
            outputs = trainer(image_infos, cam_infos)
            trainer.update_visibility_filter()
            loss.update(trainer.compute_losses(outputs=outputs, image_infos=image_infos, cam_infos=cam_infos))
            if args.w_perceptual:
                # Train-only camera supervision, using the fixed perceptual
                # network already used by the renderer's evaluation. Avoid the
                # stateful metric accumulator in a differentiable training loss.
                valid = 1.0-image_infos['egocar_masks'] if 'egocar_masks' in image_infos else torch.ones_like(image_infos['sky_masks'])
                predicted = (outputs['rgb'].clamp(0,1)*valid[...,None]).permute(2,0,1)[None]
                target = (image_infos['pixels']*valid[...,None]).permute(2,0,1)[None]
                loss['rgb_perceptual'] = args.w_perceptual*trainer.lpips.net(predicted,target,normalize=True).mean()
        f = int(np.random.choice(lidar_train_frames))
        gt = cache[f]
        g = scene.gather(f, gt["lidar2world"], detach=args.freeze_geometry)
        gr, gi, gh, ang = gt_images(gt, beams, hcfg)
        pred = head(*g[:4], g[4], gt["lidar2world"], target_range=gr, ray_angles=ang, **rs_kwargs(gt))
        loss.update({k: args.w_lidar * v for k, v in head.losses(pred, gr, gi, gh, weights).items()})
        if args.material_opacity:
            loss['lidar_material_prior']=args.w_material_prior*torch.cat([f.opacity_delta for f in feats.values()]).square().mean()
        bad=[k for k,v in loss.items() if not torch.isfinite(v).all()]
        if bad:raise FloatingPointError(f'Non-finite training losses at step {step}: {bad}')
        if growth is not None:
            growth.collect(pred, gr, gh, gt["lidar2world"])
        trainer.backward(loss)
        if growth is not None and growth.due(step):
            added = growth.grow(step, trainer.models['Background'], feats['Background'], trainer.optimizer)
            logger.info(f'[{step}] LiDAR growth: +{added} Background Gaussians (total {trainer.models["Background"].num_points})')
        if args.from_scratch:
            trainer.postprocess_per_train_step(step=step)      # densify / prune as usual
        if step % args.print_freq == 0:
            counts = {c: int(trainer.models[c].num_points) for c in trainer.gaussian_classes}
            logger.info(f"[{step}] " + " ".join(f"{k}={v.item():.4f}" for k, v in loss.items())
                        + f" | points {counts} | cuda {torch.cuda.memory_allocated() / 2**30:.1f}/"
                        f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
            if pred.get('range_correction_fraction') is not None:
                fraction=pred['range_correction_fraction'].detach()
                logger.info('return correction: positive=%.6f negative=%.6f sigma_mean=%.6f',
                            float((fraction>0).float().mean()),float((fraction<0).float().mean()),
                            float(pred['range_moment_sigma'].detach().mean()))

    torch.save({"cfg": hcfg.to_dict(), "head_state": {k: v.cpu() for k, v in head.state_dict().items()},
                "feats": {c: ({"features": f.features.detach().cpu(), "num_points": f.n,
                               **({'opacity_delta':f.opacity_delta.detach().cpu()} if getattr(f,'opacity_delta',None) is not None else {})} if not isinstance(f, HashFeatureField)
                              else {"field": {k: v.cpu() for k, v in f.state_dict().items()},
                                    "aabb": torch.stack([f.lo, f.hi]).cpu()})
                          for c, f in feats.items()},
                "freeze_geometry": bool(args.freeze_geometry), "head_from": args.head_from, "freeze_head": bool(args.freeze_head), "source_rgb_ckpt": str(Path(args.resume_from).resolve()) if args.resume_from else None,
                "version": 2,"gt_loader_version":3,"training_iters":args.num_iters,
                "renderer_start_step":schedule.offset,"renderer_end_step":trainer.step,
                "geometry_lr_scale":schedule.geometry_scale,
                "appearance_lr_scale":schedule.appearance_scale,
                "w_perceptual":args.w_perceptual,"w_lidar":args.w_lidar,
                'loss_weights':weights,'w_depth_tail':args.w_depth_tail,
                'resume_feature_state':args.resume_feature_state,'w_material_prior':args.w_material_prior,
                'range_fusion_only':args.range_fusion_only,
                'lidar_growth':(growth.rounds if growth is not None else None),
                'frozen_gt_grids':grid_identity,
                "camera_mask_audit":camera_mask_audit,"phase_source":phase_source}, out_dir / "lidar_v2.pt")
    if not args.freeze_geometry:
        trainer.save_checkpoint(log_dir=cfg.log_dir, save_only_model=True, is_final=True)
    elif args.export_frozen_pair:
        target=out_dir/'checkpoint_final.pth'
        if target.exists():raise FileExistsError('Do not overwrite a paired RGB checkpoint')
        target.symlink_to(Path(args.resume_from).resolve())
    pred_dir = out_dir / "eval_pred"
    pred_dir.mkdir(exist_ok=True)
    drop_cal = None
    if args.calibrate_drop:
        drop_cal = calibrate_drop_threshold(head, scene, cache, drop_val_frames or train_frames[::3], beams, hcfg,
                                            grid=[round(x, 2) for x in np.arange(0.20, 0.991, 0.025)])
        drop_cal['source'] = 'lidar_unseen_train_val' if drop_val_frames else 'train'
        (out_dir / "drop_calibration.json").write_text(json.dumps(drop_cal, indent=1))
        meta = torch.load(out_dir / "lidar_v2.pt", map_location="cpu", weights_only=False)
        meta["drop_threshold"] = drop_cal["threshold"]
        torch.save(meta, out_dir / "lidar_v2.pt")
        logger.info(f"drop threshold (train-calibrated): {drop_cal['threshold']} "
                    f"acc {drop_cal['train_accuracy']:.4f} (0.5: {drop_cal['accuracy_at_0.5']:.4f})")
    res = evaluate(head, scene, cache, test_frames, beams, hcfg, pred_dir,
                   drop_threshold=drop_cal["threshold"] if drop_cal else 0.5)
    res.update(test_frames=test_frames, train_frames=train_frames, beams=beams.elevations,
               drop_calibration=drop_cal)
    (out_dir / "eval.json").write_text(json.dumps(res, indent=1))
    logger.info("held-out: " + json.dumps(res["mean"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config_file", required=True)
    p.add_argument("--resume_from", default=None)
    p.add_argument("--output_root", required=True)
    p.add_argument("--project", default="lidar_v2")
    p.add_argument("--run_name", default="v2")
    p.add_argument("--num_iters", type=int, default=6000)
    p.add_argument("--print_freq", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n_beams", type=int, default=64)
    p.add_argument("--azimuth_resolution", type=float, default=0.2)
    p.add_argument("--feature_dim", type=int, default=12)
    p.add_argument('--plane_time_correction',action='store_true')
    p.add_argument("--lidar_lr", type=float, default=5e-3)
    p.add_argument("--geometry_lr_scale", type=float, default=0.2,
                   help="Incremental-fit geometry LR relative to the original short-phase recipe")
    p.add_argument("--appearance_lr_scale", type=float, default=0.1,
                   help="Incremental-fit appearance/pose LR; never resets renderer SH/resolution maturity")
    p.add_argument("--w_lidar", type=float, default=1.0)
    p.add_argument("--w_perceptual", type=float, default=0.0)
    p.add_argument("--w_depth", type=float, default=0.1)
    p.add_argument('--w_depth_tail', type=float, default=0.,
                   help='Opt-in bounded-gradient loss on all hit rays, including the trimmed tail')
    p.add_argument('--calibrate_drop', action='store_true',
                   help='Choose the ray-drop threshold on training sweeps (stored in lidar_v2.pt)')
    p.add_argument('--drop_val_every', type=int, default=0,
                   help='Hold every k-th TRAIN sweep out of LiDAR training and calibrate the drop threshold on them')
    p.add_argument('--depth_tail_outliers', action='store_true',
                   help='Apply the tail loss only to the rays above the trimming quantile')
    p.add_argument('--w_mean_depth', type=float, default=0.1,
                   help='Auxiliary Gaussian-center range loss; keep separate from unbiased surface-plane range')
    p.add_argument('--material_opacity',action='store_true')
    p.add_argument('--w_material_prior',type=float,default=1e-4)
    p.add_argument('--resume_feature_state',action='store_true',help='Warm-start aligned features from --head_from, not just decoder')
    p.add_argument('--verify_warm_start',action='store_true',help='Require identical held-out predictions before the first training update; no score-based selection')
    p.add_argument('--warm_start_reference',default=None,help='Explicit zero-update reference evaluated on the same frozen GT grid')
    p.add_argument('--gt_grid_cache',default=None,help='Immutable GT angle/range/intensity/time grid for exact paired inputs; incomplete/drifted caches fail')
    p.add_argument('--eval_only',action='store_true',help='Export predictions from the loaded RGB/head pair with zero optimizer updates')
    p.add_argument('--export_frozen_pair',action='store_true',help='With frozen geometry, link its unchanged RGB checkpoint into the new model pair')
    p.add_argument("--w_intensity", type=float, default=0.5)
    p.add_argument("--w_raydrop", type=float, default=0.05)
    p.add_argument("--w_los", type=float, default=0.01)
    p.add_argument("--w_normal", type=float, default=0.01)
    p.add_argument("--freeze_geometry", action="store_true")
    p.add_argument('--learned_range_fusion',action='store_true',help='Opt-in trainable convex selection between existing plane and mean returns; identity at zero initialization')
    p.add_argument('--range_fusion_only',action='store_true',help='Freeze all old geometry, features, decoder and beam prior; train only the new return-selection branch')
    p.add_argument('--range_fusion_mode',choices=['convex','moment_residual'],default=None,help='Explicit return-estimator hypothesis; inherited when resuming an existing branch')
    p.add_argument("--no_plane_depth", action="store_true")
    p.add_argument('--lidar_grow',action='store_true',help='Error-driven growth of shared Background Gaussians at missed TRAIN LiDAR returns')
    p.add_argument('--grow_every',type=int,default=500)
    p.add_argument('--grow_stop',type=float,default=0.6,help='fraction of the phase after which no Gaussians are added')
    p.add_argument('--grow_per_round',type=int,default=20000)
    p.add_argument('--drop_alpha_prior',type=float,default=4.0,help='slope of the fixed low-alpha ray-drop prior (historical 4.0)')
    p.add_argument('--cnn_range',action='store_true',help='CNN residual also corrects range (bounded, zero-initialised); implies --cnn_decoder')
    p.add_argument('--cnn_decoder',action='store_true',help='Range-view convolutional residual for intensity and ray drop (zero-initialised)')
    p.add_argument("--plane_blend_version", type=int, choices=[1, 2], default=2,
                   help="2 keeps mixed plane normal/offset scales consistent; 1 is a legacy ablation")
    p.add_argument("--no_dynamic", action="store_true")
    p.add_argument("--lidar_gt", choices=["auto", "raw", "drivestudio"], default="auto",
                   help="raw: data/<scene>/lidar_gt from tools/pandaset_lidar_gt (correct sensor poses)")
    p.add_argument("--feature_field", choices=["tracked", "hash"], default="tracked",
                   help="--from_scratch: per-Gaussian table re-indexed after densification, or hash grid")
    p.add_argument("--from_scratch", action="store_true",
                   help="joint camera+LiDAR reconstruction from the dataset initialisation "
                        "(densification on; LiDAR features from hash-grid fields)")
    p.add_argument("--head_from", default=None,
                   help="lidar_v2.pt whose head (decoder, beam embedding, sensor prior, beam table) initialises this one")
    p.add_argument("--freeze_head", action="store_true",
                   help="with --head_from: keep the shared decoder fixed (only per-Gaussian features + sensor prior train)")
    p.add_argument("--beams", default=None, help="override the beam table, e.g. uniform:128:-65:12")
    p.add_argument("opts", nargs="*")
    main(p.parse_args())
