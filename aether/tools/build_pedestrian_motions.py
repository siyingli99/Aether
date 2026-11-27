"""Build a library of retargetable walking clips from nuScenes pedestrians.

For every 10 Hz nuScenes scene bundle, read the per-frame SMPL estimates
DriveStudio's preprocessing stored in ``<processed>/humanpose/smpl.pkl``
(body pose, root orientation in the selected camera) and the annotated box
centres, convert them to the scene frame exactly as DriveStudio does when it
initialises ``SMPLNodes``, and cut walking clips with
:func:`aether.render.pedestrian_assets.motion_from_track`.

    python -m aether.tools.build_pedestrian_motions --out data/assets/pedestrians/motions

Writes one ``.npz`` per clip and ``index.json`` (scene, track, speed,
length, cyclic).  Clips are relative to the walking direction, so they can
be replayed in any scene along any path.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np


def _segments(mask: np.ndarray, min_len: int) -> list[tuple[int, int]]:
    out, start = [], None
    for i, v in enumerate(list(mask) + [False]):
        if v and start is None:
            start = i
        elif not v and start is not None:
            if i - start >= min_len:
                out.append((start, i))
            start = None
    return out


def scene_tracks(processed: Path, num_frames: int):
    """Yield (track_id, root (T,4), body (T,23,4), trans (T,3), valid (T,)) per pedestrian."""
    import joblib
    import torch
    from aether.paths import DRIVESTUDIO_ROOT, use_vendored_backends
    use_vendored_backends()
    from pytorch3d.transforms import matrix_to_quaternion
    from datasets.nuscenes.nuscenes_sourceloader import NuScenesCameraData

    smpl_path = processed / "humanpose" / "smpl.pkl"
    info_path = processed / "instances" / "instances_info.json"
    if not smpl_path.is_file() or not info_path.is_file():
        return
    smpl = joblib.load(smpl_path)
    info = json.loads(info_path.read_text())
    prev = os.getcwd()
    os.chdir(str(DRIVESTUDIO_ROOT))
    try:
        cams = {c: NuScenesCameraData.get_camera2worlds(str(processed), str(c), 0, num_frames)
                for c in range(6)}
    finally:
        os.chdir(prev)
    # Same world alignment as DriveStudio: the first front-camera pose.
    start = np.loadtxt(processed / "extrinsics" / "000_0.txt")
    for tid, track in smpl.items():
        ann = info.get(str(tid))
        if ann is None:
            continue
        frames = ann["frame_annotations"]["frame_idx"]
        o2w = ann["frame_annotations"]["obj_to_world"]
        valid = np.zeros(num_frames, bool)
        root = np.tile([1.0, 0, 0, 0], (num_frames, 1))
        body = np.tile([1.0, 0, 0, 0], (num_frames, 23, 1))
        trans = np.zeros((num_frames, 3))
        vmask = track["valid_mask"].numpy().astype(bool)
        for fi in range(min(num_frames, len(vmask))):
            if not vmask[fi] or fi not in frames:
                continue
            cam = int(track["selected_cam_idx"][fi])
            c2w = torch.as_tensor(np.asarray(cams[cam][fi]), dtype=torch.float32)
            orient = c2w[:3, :3] @ torch.as_tensor(track["smpl"]["global_orient"][fi]).squeeze().float()
            q = matrix_to_quaternion(torch.cat([orient[None], track["smpl"]["body_pose"][fi].float()], 0))
            q = q.numpy()
            root[fi], body[fi] = q[0], q[1:]
            pose = np.linalg.inv(start) @ np.asarray(o2w[frames.index(fi)])
            trans[fi] = pose[:3, 3]
            valid[fi] = True
        yield tid, root, body, trans, valid


def main(argv=None) -> None:
    from aether.paths import SCENES_ROOT
    from aether.render.pedestrian_assets import motion_from_track
    from aether.scene.bundle import SceneBundle

    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", default="data/assets/pedestrians/motions")
    p.add_argument("--scenes", nargs="*", help="bundle ids (default: all nuScenes at 10 Hz)")
    p.add_argument("--min-length", type=float, default=3.0, help="metres walked")
    p.add_argument("--min-speed", type=float, default=0.6)
    p.add_argument("--max-speed", type=float, default=2.2)
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ids = a.scenes or sorted(d.name for d in Path(SCENES_ROOT).iterdir() if d.name.startswith("nuscenes-"))
    index = []
    for sid in ids:
        bundle = SceneBundle.load(sid)
        if abs(bundle.frame_dt - 0.1) > 1e-6:
            continue
        processed = Path(str(bundle.manifest.get("processed", "")))
        if not str(processed) or not processed.is_dir():
            print(f"{sid}: no processed data, skipped")
            continue
        up = np.asarray(bundle.frame.scene_from_road)[:, 2]
        n = int(bundle.log.num_frames)
        kept = 0
        for tid, root, body, trans, valid in scene_tracks(processed, n):
            for s, e in _segments(valid, min_len=int(round(2.0 / bundle.frame_dt))):
                clip = motion_from_track(root[s:e], body[s:e], trans[s:e], bundle.frame_dt, up,
                                         min_length=a.min_length, source=f"{sid}:{tid}:{s}-{e}")
                if clip is None or not (a.min_speed <= clip.speed <= a.max_speed):
                    continue
                name = f"{sid}_{tid}_{s:03d}.npz"
                clip.save(out / name)
                index.append({"file": name, "scene": sid, "track": int(tid) if str(tid).isdigit() else str(tid),
                              "frames": [s, e], "speed": round(clip.speed, 3),
                              "length": round(clip.length, 3), "cyclic": clip.cyclic})
                kept += 1
        print(f"{sid}: {kept} clips")
    (out / "index.json").write_text(json.dumps(index, indent=1))
    print(f"{len(index)} clips, {sum(c['cyclic'] for c in index)} cyclic -> {out}")


if __name__ == "__main__":
    main()
