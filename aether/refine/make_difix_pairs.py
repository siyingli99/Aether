"""Render/real image pairs for fine-tuning the Difix image refiner.

    python -m aether.refine.make_difix_pairs nuscenes-0383 nuscenes-0654 \
        --checkpoint "outputs/recon_nuscenes/scene_{index:03d}_6cams/checkpoint_15000.pth" \
        --kind underfit --stride 5 --out data/difix_pairs

For each scene, renders the training cameras from ``--checkpoint`` with the
exact poses and intrinsics DriveStudio trained on, and pairs every render
with the recorded image (both at the AETHER resolution, 800x450 for
nuScenes).  The checkpoint decides what kind of degradation the pairs teach
(Difix3D+ curation strategies):

``underfit``     an early checkpoint (e.g. 15k of 30k steps)
``holdout_cam``  a scene trained without camera ``--cameras`` (cross-camera
                 reference: the closest stand-in for a laterally shifted ego)
``sparse``       a scene trained on every n-th frame, rendered at the others

Writes ``<out>/<kind>/<scene>/{render,gt}/<frame>_<cam>.png`` and appends to
``<out>/pairs.json`` (``{"train": {...}, "test": {...}}``, the Difix format);
scenes listed in ``--test`` go to the test split.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np


def camera_poses(processed: Path, cam: int, num_frames: int):
    from aether.paths import DRIVESTUDIO_ROOT, use_vendored_backends
    use_vendored_backends()
    from datasets.nuscenes.nuscenes_sourceloader import NuScenesCameraData
    prev = os.getcwd()
    os.chdir(str(DRIVESTUDIO_ROOT))
    try:
        c2w = NuScenesCameraData.get_camera2worlds(str(processed), str(cam), 0, num_frames)
    finally:
        os.chdir(prev)
    return np.asarray(c2w, dtype=np.float64)


def intrinsics(processed: Path, cam: int, scale: float) -> np.ndarray:
    fx, fy, cx, cy = np.loadtxt(processed / "intrinsics" / f"{cam}.txt")[:4]
    return np.array([[fx * scale, 0, cx * scale], [0, fy * scale, cy * scale], [0, 0, 1.0]])


def main(argv=None) -> None:
    import torch
    from PIL import Image
    from aether.render.ds_backend import DriveStudioRenderer
    from aether.scene.bundle import SceneBundle

    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("scenes", nargs="+")
    p.add_argument("--checkpoint", required=True,
                   help="path or pattern with {index} (nuScenes trainval index) / {scene}")
    p.add_argument("--kind", default="underfit", choices=["underfit", "holdout_cam", "sparse", "mature"])
    p.add_argument("--cameras", type=int, nargs="*", default=[0, 1, 2, 3, 4, 5])
    p.add_argument("--frames", type=int, nargs="*", help="frame indices (default: every --stride)")
    p.add_argument("--stride", type=int, default=5)
    p.add_argument("--width", type=int, default=800)
    p.add_argument("--test", nargs="*", default=[], help="scenes that go to the test split")
    p.add_argument("--out", default="data/difix_pairs")
    a = p.parse_args(argv)

    out = Path(a.out)
    index_path = out / "pairs.json"
    index = json.loads(index_path.read_text()) if index_path.is_file() else {"train": {}, "test": {}}
    for sid in a.scenes:
        bundle = SceneBundle.load(sid)
        processed = Path(str(bundle.manifest["processed"]))
        src_index = int(bundle.manifest.get("source", {}).get("index", -1))
        ckpt = Path(a.checkpoint.format(index=src_index, scene=sid))
        if not ckpt.is_file():
            print(f"{sid}: checkpoint {ckpt} not found, skipped")
            continue
        renderer = DriveStudioRenderer(ckpt, device="cuda")
        n = int(renderer.num_frames)
        frames = a.frames if a.frames else list(range(0, n, a.stride))
        split = "test" if sid in a.test else "train"
        root = out / a.kind / sid
        (root / "render").mkdir(parents=True, exist_ok=True)
        (root / "gt").mkdir(parents=True, exist_ok=True)
        count = 0
        for cam in a.cameras:
            first = Image.open(processed / "images" / f"{0:03d}_{cam}.jpg")
            scale = a.width / first.width
            H, W = int(round(first.height * scale)), a.width
            K = intrinsics(processed, cam, scale)
            c2w = camera_poses(processed, cam, n)
            for f in frames:
                gt_path = processed / "images" / f"{f:03d}_{cam}.jpg"
                if not gt_path.is_file():
                    continue
                with torch.no_grad():
                    rgb = renderer.render(c2w_4x4=c2w[f], K_3x3=K, H=H, W=W, frame_idx=f, cam_idx=cam)["rgb"]
                img = (rgb.clamp(0, 1) * 255).to(torch.uint8).cpu().numpy()
                name = f"{f:03d}_{cam}.png"
                Image.fromarray(img).save(root / "render" / name)
                Image.open(gt_path).convert("RGB").resize((W, H), Image.LANCZOS).save(root / "gt" / name)
                index[split][f"{a.kind}/{sid}/{name}"] = {
                    "image": str((root / "render" / name).resolve()),
                    "target_image": str((root / "gt" / name).resolve()),
                    "prompt": "remove degradation", "kind": a.kind, "scene": sid}
                count += 1
        print(f"{sid}: {count} pairs ({a.kind}, {split}) from {ckpt}")
        del renderer
        torch.cuda.empty_cache()
    out.mkdir(parents=True, exist_ok=True)
    index_path.write_text(json.dumps(index, indent=1))
    print(f"pairs.json: {len(index['train'])} train, {len(index['test'])} test")


if __name__ == "__main__":
    main()
