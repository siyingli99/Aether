"""Cut reconstructed pedestrians out of a scene into portable assets.

    python -m aether.tools.extract_pedestrians nuscenes-0240 --min-frames 10

Writes ``data/assets/pedestrians/<scene>_<instance>/pedestrian.pt`` for every
``SMPLNodes`` instance visible in at least ``--min-frames`` frames (people
seen longer are reconstructed from more viewpoints and look better from new
ones).  ``index.json`` in the output folder lists what was written.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(argv=None) -> None:
    import torch
    from aether.render.ds_backend import DriveStudioRenderer
    from aether.render.pedestrian_assets import GaussianPedestrianAsset
    from aether.scene.bundle import SceneBundle

    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("scenes", nargs="+")
    p.add_argument("--out", default="data/assets/pedestrians")
    p.add_argument("--min-frames", type=int, default=10)
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    index_path = out / "index.json"
    index = json.loads(index_path.read_text()) if index_path.is_file() else []
    for sid in a.scenes:
        bundle = SceneBundle.load(sid)
        renderer = DriveStudioRenderer(bundle.checkpoint, device="cuda")
        model = renderer.trainer.models.get("SMPLNodes")
        if model is None or not hasattr(model, "instances_fv"):
            print(f"{sid}: no reconstructed pedestrians")
            continue
        visible = model.instances_fv.sum(dim=0).cpu().tolist()
        for inst, n in enumerate(visible):
            if n < a.min_frames:
                continue
            asset = GaussianPedestrianAsset.extract(model, inst, source=f"{sid}:SMPLNodes:{inst}")
            asset.meta = {"scene": sid, "instance": inst, "visible_frames": int(n),
                          "frame_dt": bundle.frame_dt}
            name = f"{sid}_{inst:02d}"
            asset.save(out / name)
            index = [e for e in index if e["name"] != name] + [
                {"name": name, "scene": sid, "instance": inst, "visible_frames": int(n),
                 "size": [round(v, 3) for v in asset.size]}]
            print(f"{sid}: instance {inst} ({n} frames) -> {out / name}")
        del renderer
        torch.cuda.empty_cache()
    index_path.write_text(json.dumps(sorted(index, key=lambda e: e["name"]), indent=1))


if __name__ == "__main__":
    main()
