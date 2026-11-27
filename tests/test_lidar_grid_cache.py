import numpy as np
import pytest
import torch

from aether.render.lidar_v2 import BeamTable,LidarV2Config
from aether.train.lidar_grid_cache import bind_frozen_grids


def test_frozen_grids_preserve_every_target_and_time_and_reject_drift(tmp_path):
    raw=tmp_path/'raw';raw.mkdir()
    for f in range(2):np.savez_compressed(raw/f'{f:03d}.npz',points=np.array([f]))
    beams=BeamTable([-1.,1.],azimuth_resolution=90.)
    cfg=LidarV2Config(beams=beams);root=tmp_path/'grids';cache=[{},{}]
    def build(gt,beams,cfg):
        gt['_times']=torch.arange(8,dtype=torch.float32).reshape(2,4)
        return (torch.arange(8).reshape(2,4).float(),torch.zeros(2,4),torch.ones(2,4),torch.ones(2,4,2))
    initial=bind_frozen_grids(cache,beams,cfg,root,raw,0,[0],build,'cpu')
    second=[{},{}]
    def forbidden(*args):raise AssertionError('Never regenerate an existing paired grid')
    restored=bind_frozen_grids(second,beams,cfg,root,raw,0,[0],forbidden,'cpu')
    assert initial['sha256']==restored['sha256']
    for a,b in zip(cache,second):
        for x,y in zip(a['_grid'],b['_grid']):torch.testing.assert_close(x,y,rtol=0,atol=0)
        torch.testing.assert_close(a['_times'],b['_times'],rtol=0,atol=0)
    with pytest.raises(RuntimeError,match='contract drift'):
        bind_frozen_grids(second,beams,cfg,root,raw,0,[1],forbidden,'cpu')
    (root/'grid_000.npz').write_bytes(b'changed')
    with pytest.raises(RuntimeError,match='payload drift'):
        bind_frozen_grids(second,beams,cfg,root,raw,0,[0],forbidden,'cpu')


def test_incomplete_grid_cache_never_silently_rebuilds(tmp_path):
    raw=tmp_path/'raw';raw.mkdir();np.savez(raw/'000.npz',points=np.zeros(1))
    root=tmp_path/'incomplete';root.mkdir()
    with pytest.raises(RuntimeError,match='Incomplete'):
        bind_frozen_grids([{}],BeamTable.uniform(),LidarV2Config(),root,raw,0,[0],None,'cpu')
