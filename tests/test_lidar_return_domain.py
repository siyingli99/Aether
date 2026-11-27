import numpy as np
import torch

from aether.render.lidar_v2 import valid_return_mask,sweep_to_points


def test_offline_and_runtime_share_the_existing_physical_return_domain():
    ranges=torch.tensor([0.,.5,.5001,119.999,120.,float('nan'),10.])
    out=dict(range=ranges,raydrop_logit=torch.tensor([-2.]*6+[10.]),
             intensity=torch.ones(7),azimuth=torch.zeros(7),elevation=torch.zeros(7))
    keep=valid_return_mask(out)
    assert keep.tolist()==[False,False,True,True,False,False,False]
    points=sweep_to_points(out)
    np.testing.assert_array_equal(points[:,0],ranges[keep].numpy())
    assert np.isfinite(points).all() and points.shape==(2,4)
