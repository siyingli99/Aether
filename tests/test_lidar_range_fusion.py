import torch
import pytest
import sys
import types

from aether.render.lidar_v2 import LidarV2Config, LidarV2Head, fuse_return_range
from aether.render.lidar_v2 import BeamTable


def test_return_fusion_is_identity_at_zero_and_stays_within_geometric_endpoints():
    plane=torch.tensor([2.,8.,10.,7.]);mean=torch.tensor([5.,3.,12.,7.])
    actual,weight=fuse_return_range(plane,mean,torch.zeros(4))
    torch.testing.assert_close(actual,plane,rtol=0,atol=0)
    actual,weight=fuse_return_range(plane,mean,torch.tensor([-.5,.25,2.,1.]))
    assert torch.all(actual>=torch.minimum(plane,mean))
    assert torch.all(actual<=torch.maximum(plane,mean))
    torch.testing.assert_close(actual,torch.tensor([2.,6.75,12.,7.]))
    torch.testing.assert_close(weight,torch.tensor([0.,.25,1.,1.]))


def test_zero_start_has_a_useful_range_gradient_with_frozen_old_parameters():
    torch.manual_seed(0)
    legacy=LidarV2Head(LidarV2Config())
    cfg=LidarV2Config(learned_range_fusion=True)
    head=LidarV2Head(cfg);head.load_return_state(legacy.state_dict(),initialize_range_fusion=True)
    for name,p in head.named_parameters():p.requires_grad_(name.startswith('range_fusion.'))
    before={k:v.clone() for k,v in head.state_dict().items() if not k.startswith('range_fusion.')}
    optimizer=torch.optim.SGD([p for p in head.parameters() if p.requires_grad],lr=.0001)
    x=torch.ones(8,head.range_fusion[0].in_features)
    plane=torch.full((8,),10.);mean=torch.full((8,),6.)
    initial,_=fuse_return_range(plane,mean,head.range_fusion(x)[...,0])
    torch.testing.assert_close(initial,plane,rtol=0,atol=0)
    loss=(initial-8.).square().mean();loss.backward()
    assert head.range_fusion[-1].bias.grad.abs().sum()>0
    optimizer.step()
    improved,_=fuse_return_range(plane,mean,head.range_fusion(x)[...,0])
    assert (improved-8.).square().mean()<loss.detach()
    for name,value in before.items():torch.testing.assert_close(head.state_dict()[name],value,rtol=0,atol=0)
    restored=LidarV2Head(LidarV2Config.from_dict(cfg.to_dict()))
    restored.load_return_state(head.state_dict())
    for name,value in restored.state_dict().items():torch.testing.assert_close(value,head.state_dict()[name])


def test_legacy_default_and_warm_start_remain_strict():
    legacy=LidarV2Head(LidarV2Config.from_dict({'beams':LidarV2Config().to_dict()['beams']}))
    assert not legacy.cfg.learned_range_fusion
    assert not any(k.startswith('range_fusion.') for k in legacy.state_dict())
    cfg=LidarV2Config(learned_range_fusion=True);candidate=LidarV2Head(cfg)
    bad=dict(legacy.state_dict());bad.pop('sensor_drop')
    with pytest.raises(RuntimeError,match='Warm-start'):
        candidate.load_return_state(bad,initialize_range_fusion=True)
    with pytest.raises(RuntimeError):candidate.load_return_state(legacy.state_dict())


def test_actual_forward_preserves_radiometry_when_range_fusion_changes(monkeypatch):
    def rasterization(**kwargs):
        out=torch.zeros(1,8,4,17)
        out[...,12]=-1.;out[...,15]=-8.;out[...,-1]=10.
        return out,torch.ones(1,8,4,1),None,{}
    monkeypatch.setitem(sys.modules,'splatad_gsplat.rendering',types.SimpleNamespace(lidar_rasterization=rasterization))
    beams=BeamTable([0.],azimuth_resolution=1.,min_azimuth=-.5,max_azimuth=3.5)
    legacy=LidarV2Head(LidarV2Config(beams=beams))
    new=LidarV2Head(LidarV2Config(beams=beams,learned_range_fusion=True))
    new.load_return_state(legacy.state_dict(),initialize_range_fusion=True)
    args=(torch.tensor([[10.,0.,0.]]),torch.tensor([[1.,0.,0.,0.]]),torch.ones(1,3),
          torch.ones(1),torch.zeros(1,12),torch.eye(4))
    original=legacy(*args);identity=new(*args)
    for key in ('range','mean_range','intensity','raydrop_logit','alpha','normal'):
        torch.testing.assert_close(original[key],identity[key],rtol=0,atol=0)
    with torch.no_grad():new.range_fusion[-1].bias.fill_(.5)
    changed=new(*args)
    assert torch.all(changed['range']>original['range'])
    for key in ('mean_range','intensity','raydrop_logit','alpha','normal'):
        torch.testing.assert_close(original[key],changed[key],rtol=0,atol=0)
