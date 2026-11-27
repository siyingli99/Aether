"""Freeze one complete GT-grid realization for exact paired LiDAR experiments.

The legacy CUDA phase reduction and equal-range indexed writes need not be
bitwise deterministic. Do not replace a peer's angle/intensity/time targets
with a fresh realization. Cache all original outputs once, hash inputs and
outputs, and fail on incomplete caches or drift. This does not change rays,
binning rules, masks, scene roles, train/test membership, or score thresholds.
"""
from pathlib import Path
import json

import numpy as np
import torch

from aether.eval.provenance import atomic_json, identity


def bind_frozen_grids(cache, beams, cfg, root, raw_dir, start, train_frames, builder, device):
    root, raw_dir = Path(root), Path(raw_dir)
    inputs = [raw_dir / f'{start+f:03d}.npz' for f in range(len(cache))]
    if not inputs or not all(p.is_file() for p in inputs):
        raise ValueError('Frozen grids require every indexed raw GT sweep')
    contract = dict(version=1, frames=len(cache), start=int(start), beams=beams.__dict__,
                    near=float(cfg.near_plane), far=float(cfg.far_plane),
                    train_frames=list(map(int,train_frames)),
                    raw_inputs=[dict(path=str(p.resolve()),sha256=identity(p)['sha256']) for p in inputs])
    manifest = root/'manifest.json'
    if root.exists():
        if not manifest.is_file():raise RuntimeError('Incomplete frozen-grid cache; preserve it and investigate')
        saved = json.loads(manifest.read_text())
        if not saved.get('complete') or saved['contract'] != contract:
            raise RuntimeError('Frozen-grid input/split/beam contract drift')
    else:
        root.mkdir(parents=True)
        files=[]
        for f,gt in enumerate(cache):
            grid=builder(gt,beams,cfg)
            arrays={f'g{i}':v.detach().cpu().numpy() for i,v in enumerate(grid)}
            if gt.get('_times') is not None:arrays['times']=gt['_times'].detach().cpu().numpy()
            path=root/f'grid_{f:03d}.npz';np.savez_compressed(path,**arrays)
            files.append(identity(path))
        saved=dict(complete=True,contract=contract,files=files,
                   scope='One immutable legacy-binner realization. Held-out grids are scoring-only, never training targets.')
        atomic_json(manifest,saved)
    if len(saved['files']) != len(cache):raise RuntimeError('Frozen-grid frame count mismatch')
    for f,(gt,entry) in enumerate(zip(cache,saved['files'])):
        path=root/f'grid_{f:03d}.npz'
        if identity(path)['sha256']!=entry['sha256']:raise RuntimeError('Frozen-grid payload drift')
        with np.load(path) as data:
            gt['_grid']=tuple(torch.from_numpy(data[f'g{i}'].copy()).to(device) for i in range(4))
            gt['_times']=torch.from_numpy(data['times'].copy()).to(device) if 'times' in data else None
    return identity(manifest)
