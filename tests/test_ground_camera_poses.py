from types import SimpleNamespace

import numpy as np

from aether.config import RenderConfig
from aether.scene.rig import Camera, Rig
from aether.scene.ground_render import rendered_road_points, calibration_digest


def fixture():
    camera=Camera('front',0,8,8,np.array([[8.,0,4],[0,8.,4],[0,0,1]]),np.eye(4))
    anchor=np.repeat(np.eye(4)[None],2,axis=0);anchor[1,0,3]=1.
    bundle=SimpleNamespace(dataset='test',rig=Rig({'front':camera}),
        log=SimpleNamespace(anchor=anchor,cameras_t0={'front':np.eye(4)},num_frames=2))
    actual=anchor.copy();actual[1,1,3]=.4
    calibration=SimpleNamespace(camera_pose=lambda name,f:actual[f],
        camera_intrinsics=lambda name:np.array([[16.,0,4],[0,16.,4],[0,0,1]]))
    return bundle,calibration,actual


def test_backprojection_and_render_use_same_actual_camera_not_anchor_proxy(monkeypatch):
    import torch
    from aether.scene import ego_masks
    monkeypatch.setattr(ego_masks,'load_ego_mask',lambda *args:None)
    bundle,calibration,actual=fixture();calls=[]
    class Renderer:
        num_frames=2
        def render(self,**kw):
            calls.append(kw)
            return {'depth':torch.ones((8,8,1))*5,'opacity':torch.ones((8,8,1))}
    new=rendered_road_points(Renderer(),bundle,stride=1,width=8,calibration=calibration)
    np.testing.assert_array_equal(calls[1]['c2w_4x4'],actual[1])
    np.testing.assert_array_equal(calls[1]['K_3x3'],calibration.camera_intrinsics('front'))
    # The very first selected pixel is row4,col0. Depth and backprojection use
    # exactly the same physical rays; the second camera pose also shifts y.
    np.testing.assert_allclose(new[0],[-1.09375,.15625,5.])
    np.testing.assert_allclose(new[32],new[0]+[1.,.4,0.])
    calls.clear()
    old=rendered_road_points(Renderer(),bundle,stride=1,width=8)
    np.testing.assert_array_equal(calls[1]['c2w_4x4'],bundle.log.anchor[1])
    assert not np.allclose(old,new)
    assert RenderConfig().ground_surface_poses=='anchor_proxy'


def test_actual_camera_cache_identity_changes_for_nonanchor_pose():
    bundle,calibration,actual=fixture()
    before=calibration_digest(bundle,calibration)
    actual[1,1,3]+=.01
    assert calibration_digest(bundle,calibration)!=before
