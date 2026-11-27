"""Front-view thumbnails of the pedestrian Gaussian assets (``preview.png``).

    python -m aether.tools.pedestrian_previews            # every asset in data/assets/pedestrians

The canonical (A-pose) Gaussians are splatted orthographically from the
front, back to front, with their colour (SH degree 0), opacity and size –
enough to recognise clothing and build in the Studio asset picker.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

SH_C0 = 0.28209479177387814
FLIP = 1.0


def preview(asset_dir: Path, size: tuple[int, int] = (160, 240), background=(22, 26, 35)) -> Path:
    import torch
    from PIL import Image, ImageDraw
    payload = torch.load(asset_dir / "pedestrian.pt", map_location="cpu", weights_only=False)
    g = payload["gaussians"]
    means = g["_means"].float().numpy()
    rgb = np.clip(0.5 + SH_C0 * g["_features_dc"].float().numpy().reshape(len(means), -1)[:, :3], 0, 1)
    alpha = 1.0 / (1.0 + np.exp(-g["_opacities"].float().numpy().reshape(-1)))
    scale = np.exp(g["_scales"].float().numpy()).mean(1)
    up, width_axis, depth_axis = 1, 0, 2              # SMPL canonical frame: y up, x left-right, z front
    u = means[:, width_axis]
    v = means[:, up] * FLIP
    W, H = size
    span = max(np.ptp(v), np.ptp(u) * H / W) * 1.08
    px = (u - u.mean()) / span * H + W / 2
    py = H / 2 - (v - (v.max() + v.min()) / 2) / span * H
    r = np.clip(scale / span * H * 2.2, 0.8, 5.0)
    image = Image.new("RGB", (W, H), background)
    draw = ImageDraw.Draw(image, "RGBA")
    for i in np.argsort(means[:, depth_axis]):          # back to front
        c = tuple(int(255 * x) for x in rgb[i]) + (int(255 * min(1.0, alpha[i])),)
        draw.ellipse((px[i] - r[i], py[i] - r[i], px[i] + r[i], py[i] + r[i]), fill=c)
    out = asset_dir / "preview.png"
    image.save(out)
    return out


def main(argv=None) -> None:
    from aether.paths import ASSETS_ROOT
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("assets", nargs="*", help="asset directories (default: all)")
    a = p.parse_args(argv)
    dirs = [Path(x) for x in a.assets] or sorted(d for d in (ASSETS_ROOT / "pedestrians").iterdir()
                                                 if (d / "pedestrian.pt").is_file())
    for d in dirs:
        print(preview(d))


if __name__ == "__main__":
    main()
