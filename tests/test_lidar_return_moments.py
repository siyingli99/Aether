import sys
import types

import pytest
import torch

from aether.render.lidar_v2 import (BeamTable,LidarV2Config,LidarV2Head,
    gaussian_return_moments,projected_return_sigma,moment_return_correction)


def test_projected_mixture_variance_matches_geometry_and_is_frame_invariant():
    means=torch.tensor([[1.,0.,0.],[3.,0.,0.]],dtype=torch.float64)
    quats=torch.tensor([[1.,0.,0.,0.],[1.,0.,0.,0.]],dtype=torch.float64)
    scales=torch.tensor([[.2,.3,.4],[.2,.3,.4]],dtype=torch.float64)
    sensor=torch.eye(4,dtype=torch.float64);direction=torch.tensor([1.,0.,0.],dtype=torch.float64)
    moments=gaussian_return_moments(means,quats,scales,sensor).mean(0)
    sigma=projected_return_sigma(moments,direction)
    torch.testing.assert_close(sigma,torch.tensor(1.04,dtype=torch.float64).sqrt())
    sensor[0,3]=100.
    shifted=gaussian_return_moments(means,quats,scales,sensor).mean(0)
    torch.testing.assert_close(projected_return_sigma(shifted,direction),sigma,atol=1e-8,rtol=0)
    rotation=torch.tensor([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]],dtype=torch.float64)
    transformed=torch.eye(4,dtype=torch.float64);transformed[:3,:3]=rotation
    transformed[:3,3]=rotation@sensor[:3,3]
    # A common world-frame rotation leaves sensor-relative moments unchanged.
    qrot=torch.tensor([[2**-.5,0.,0.,2**-.5]]*2,dtype=torch.float64)
    rotated=gaussian_return_moments(means@rotation.T,qrot,scales,transformed).mean(0)
    torch.testing.assert_close(projected_return_sigma(rotated,direction),sigma,atol=1e-8,rtol=0)


def test_signed_correction_keeps_zero_identity_bounds_and_two_sided_gradients():
    base=torch.full((3,),10.);sigma=torch.full((3,),2.)
    identity,_=moment_return_correction(base,sigma,torch.zeros(3),.5,120.)
    torch.testing.assert_close(identity,base,rtol=0,atol=0)
    raw=torch.tensor([-.1,0.,.1],requires_grad=True)
    changed,_=moment_return_correction(base,sigma,raw,.5,120.)
    assert changed[0]<10 and changed[2]>10
    changed.sum().backward();assert (raw.grad>0).all()
    edge,_=moment_return_correction(torch.tensor([.6,119.9,.2,130.]),torch.full((4,),5.),
        torch.tensor([-100.,100.,100.,-100.]),.5,120.)
    torch.testing.assert_close(edge,torch.tensor([.5,120.,.2,130.]))


def test_actual_head_moments_preserve_radiometry_and_legacy_start(monkeypatch):
    def rasterization(**kwargs):
        features=kwargs['lidar_features'][0].mean(0)
        out=features.reshape(1,1,1,-1).expand(1,8,4,-1).clone()
        out[...,15]=-8.
        out=torch.cat([out,torch.full((1,8,4,1),10.)],-1)
        return out,torch.ones(1,8,4,1),None,{}
    monkeypatch.setitem(sys.modules,'splatad_gsplat.rendering',types.SimpleNamespace(lidar_rasterization=rasterization))
    beams=BeamTable([0.],azimuth_resolution=1.,min_azimuth=-.5,max_azimuth=3.5)
    old=LidarV2Head(LidarV2Config(beams=beams))
    cfg=LidarV2Config(beams=beams,learned_range_fusion=True,range_fusion_mode='moment_residual')
    new=LidarV2Head(cfg);new.load_return_state(old.state_dict(),initialize_range_fusion=True)
    args=(torch.tensor([[10.,0.,0.]]),torch.tensor([[1.,0.,0.,0.]]),torch.ones(1,3),
          torch.ones(1),torch.zeros(1,12),torch.eye(4))
    baseline=old(*args);zero=new(*args)
    for key in ('range','mean_range','intensity','raydrop_logit','alpha','normal'):
        torch.testing.assert_close(baseline[key],zero[key],rtol=0,atol=0)
    with torch.no_grad():new.range_fusion[-1].bias.fill_(-.2)
    corrected=new(*args)
    assert (corrected['range']<baseline['range']).all()
    for key in ('intensity','raydrop_logit','alpha','normal'):
        torch.testing.assert_close(baseline[key],corrected[key],rtol=0,atol=0)
    assert torch.isfinite(corrected['range_moment_sigma']).all()
    restored=LidarV2Head(LidarV2Config.from_dict(cfg.to_dict()));restored.load_return_state(new.state_dict())
    assert restored.cfg.range_fusion_mode=='moment_residual'
    with pytest.raises(ValueError):LidarV2Head(LidarV2Config(range_fusion_mode='moment_residual'))
