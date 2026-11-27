import sys,types
import torch
from aether.render.lidar_v2 import (translate_plane_offset,blended_plane_range,
    BeamTable,LidarV2Config,LidarV2Head)


def test_moving_sensor_intersects_static_wall_at_physical_beam_origin():
    normal=torch.tensor([[-1.,0.,0.],[-1.,0.,0.]])
    times=torch.tensor([-.05,.05])
    velocity=torch.tensor([4.,0.,0.])
    offset=translate_plane_offset(normal,torch.tensor([-9.8,-9.8]),velocity,times)
    physical_range=blended_plane_range(normal,offset,torch.tensor([[1.,0.,0.],[1.,0.,0.]]),
        torch.tensor([10.,9.6]),LidarV2Config())
    torch.testing.assert_close(physical_range,torch.tensor([10.,9.6]))
    # Reapply sweep-time motion to recover the same world wall at both times.
    torch.testing.assert_close(physical_range+4*(times+.05),torch.tensor([10.,10.]))


def test_offset_motion_is_frame_invariant_and_differentiable():
    normal=torch.tensor([[-.8,0.,-.6]],requires_grad=True)
    velocity=torch.tensor([4.,1.,2.]);offset=torch.tensor([-10.],requires_grad=True)
    rotation=torch.tensor([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
    first=translate_plane_offset(normal,offset,velocity,torch.tensor([.05]))
    second=translate_plane_offset(normal@rotation.T,offset,rotation@velocity,torch.tensor([.05]))
    torch.testing.assert_close(first,second)
    first.sum().backward()
    assert torch.isfinite(normal.grad).all() and torch.isfinite(offset.grad).all()


def test_actual_head_applies_time_correction_after_alpha_normalization(monkeypatch):
    def rasterization(**kw):
        out=torch.zeros(1,8,4,17)
        out[...,12]=-1.;out[...,15]=-9.8;out[...,-1]=9.8
        return out,torch.ones(1,8,4,1),None,{}
    monkeypatch.setitem(sys.modules,'splatad_gsplat.rendering',types.SimpleNamespace(lidar_rasterization=rasterization))
    cfg=LidarV2Config(beams=BeamTable([0.],azimuth_resolution=1.,min_azimuth=-.5,max_azimuth=3.5),plane_time_correction=True)
    head=LidarV2Head(cfg)
    pred=head(torch.tensor([[10.,0.,0.]]),torch.tensor([[1.,0.,0.,0.]]),torch.ones(1,3),
        torch.ones(1),torch.zeros(1,12),torch.eye(4),ray_times=torch.linspace(0.,.1,4)[None],
        sensor_velocity=torch.tensor([4.,0.,0.]))
    expected=(10.-4*torch.linspace(0.,.1,4)[None])/pred['azimuth'].cos()
    torch.testing.assert_close(pred['range'],expected)


def test_legacy_checkpoints_keep_original_time_operator():
    cfg=LidarV2Config.from_dict({'beams':BeamTable.uniform().__dict__})
    assert not cfg.plane_time_correction
