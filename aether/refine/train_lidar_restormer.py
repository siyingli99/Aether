"""Train / evaluate the range-view LiDAR restoration network across scenes.

    python -m aether.refine.train_lidar_restormer \
        --train outputs/lidar_v2/pandaset-*/v2/eval_pred outputs/lidar_v2/nuscenes-*/v2/eval_pred \
        --test  outputs/lidar_v2/pandaset-120/v2/eval_pred \
        --out outputs/lidar_v2/restormer --iters 20000

Pairs are the held-out sweeps written by ``train/lidar_v2_phase.py``
(rendered sweep + GT on the sensor's beam grid).  Test scenes are never
seen in training: the reported gain is cross-scene.  Writes
``restormer.pth`` and ``eval.json`` (metrics before / after restoration,
same definitions as the baselines).
"""
from __future__ import annotations

import argparse
import glob
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from aether.eval.lidar_metrics import evaluate_frame, grid_points, summarise
from aether.refine.lidar_restormer import LidarRestormer, apply_output, restoration_loss

KEYS = ("range", "mean_range", "intensity", "raydrop_logit")


def _files(patterns):
    out = []
    for p in patterns:
        for d in sorted(glob.glob(p)):
            out += sorted(glob.glob(str(Path(d) / "pred_*.npz")))
    return out


class Pairs(Dataset):
    def __init__(self, files, crop: int | None = 512):
        self.files, self.crop = files, crop
        self.cache = {}

    def __len__(self):
        return len(self.files)

    def height(self, i):
        with np.load(self.files[i]) as z:
            return z["gt_range"].shape[0]

    def __getitem__(self, i):
        z = self.cache.get(i)
        if z is None:
            with np.load(self.files[i]) as f:
                z = {k: f[k] for k in ("x", "gt_range", "gt_intensity", "gt_hit") + KEYS}
            if len(self.cache) < 4000:
                self.cache[i] = z
        W = z["gt_range"].shape[1]
        shift = random.randrange(W)                       # sweeps are circular
        sl = slice(0, self.crop) if self.crop else slice(None)
        item = {k: torch.from_numpy(np.roll(v, shift, axis=-1)[..., sl].astype(np.float32)) for k, v in z.items()}
        return item


def batches(ds: Pairs, bs: int):
    """Endless batches of same-height (same-sensor) items."""
    groups = defaultdict(list)
    for i in range(len(ds)):
        groups[ds.height(i)].append(i)
    keys = list(groups)
    while True:
        g = groups[random.choice(keys)]
        items = [ds[random.choice(g)] for _ in range(bs)]
        yield {k: torch.stack([it[k] for it in items]) for k in items[0]}


def step_loss(model, b, device):
    x = b["x"].to(device)
    y = model(x)
    loss = 0.0
    for j in range(x.shape[0]):
        out = {k: b[k][j].to(device) for k in KEYS}
        terms = restoration_loss(out, y[j:j + 1], b["gt_range"][j].to(device),
                                 b["gt_intensity"][j].to(device), b["gt_hit"][j].to(device))
        loss = loss + sum(terms.values())
    return loss / x.shape[0]


@torch.no_grad()
def evaluate(model, files, device) -> dict:
    model.eval()
    before, after = [], []
    for fp in files:
        with np.load(fp) as z:
            z = {k: z[k] for k in z.files}
        az, el = z["azimuth"], z["elevation"]
        rays = dict(gt_range=z["gt_range"], hit=z["gt_hit"], gt_intensity=z["gt_intensity"])
        before.append(evaluate_frame(z["points"], z["gt_points"], rays=dict(
            pred_range=z["range"], pred_intensity=z["intensity"], pred_drop=z["drop"], **rays)))
        out = {k: torch.from_numpy(z[k].astype(np.float32)).to(device) for k in KEYS}
        y = model(torch.from_numpy(z["x"].astype(np.float32))[None].to(device))
        ref = {k: v.cpu().numpy() for k, v in apply_output(out, y).items()}
        drop = 1 / (1 + np.exp(-ref["raydrop_logit"])) >= 0.5
        pts = grid_points(ref["range"], az, el, ~drop & (ref["range"] < 120))
        after.append(evaluate_frame(pts, z["gt_points"], rays=dict(
            pred_range=ref["range"], pred_intensity=ref["intensity"], pred_drop=drop, **rays)))
    model.train()
    return {"before": summarise(before), "after": summarise(after), "n_frames": len(files)}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--train", nargs="+", required=True, help="eval_pred directories (globs)")
    p.add_argument("--test", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--iters", type=int, default=20000)
    p.add_argument("--bs", type=int, default=8)
    p.add_argument("--crop", type=int, default=512)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--width", type=int, default=24)
    p.add_argument("--eval_every", type=int, default=5000)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    train_files, test_files = _files(a.train), _files(a.test)
    overlap = {Path(f).parent for f in train_files} & {Path(f).parent for f in test_files}
    train_files = [f for f in train_files if Path(f).parent not in overlap]
    print(f"train pairs {len(train_files)} ({len({Path(f).parent for f in train_files})} scenes), "
          f"test pairs {len(test_files)}; excluded overlapping {len(overlap)}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LidarRestormer(width=a.width).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.iters, pct_start=0.05)
    data = batches(Pairs(train_files, a.crop), a.bs)
    log = []
    for it in range(1, a.iters + 1):
        loss = step_loss(model, next(data), device)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if it % 200 == 0:
            print(f"[{it}] loss {loss.item():.4f}", flush=True)
        if it % a.eval_every == 0 or it == a.iters:
            res = {"iter": it, "all": evaluate(model, test_files, device)}
            for d in sorted({str(Path(f).parent) for f in test_files}):
                res[d] = evaluate(model, [f for f in test_files if str(Path(f).parent) == d], device)
            log.append(res)
            print(json.dumps(res), flush=True)
            torch.save({"state": model.state_dict(), "width": a.width}, out / "restormer.pth")
    (out / "eval.json").write_text(json.dumps({"log": log, "train_dirs": sorted({str(Path(f).parent) for f in train_files}),
                                               "test_dirs": sorted({str(Path(f).parent) for f in test_files})}, indent=1))


if __name__ == "__main__":
    main()
