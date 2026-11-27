import torch
from aether.render.lidar_v2 import material_lidar_opacity,GaussianLidarFeaturesV2,LidarV2Config


def test_zero_material_shift_preserves_every_rgb_opacity_exactly():
    rgb=torch.tensor([0.,.01,.1,.5,.99,1.])
    assert torch.equal(material_lidar_opacity(rgb,torch.zeros_like(rgb)),rgb)
    assert not LidarV2Config().material_opacity
    assert GaussianLidarFeaturesV2(3,4,device='cpu').opacity_delta is None


def test_spectral_response_is_bounded_finite_and_does_not_modify_rgb():
    rgb=torch.tensor([0.,.1,.5,.9,1.]);before=rgb.clone()
    delta=torch.tensor([-100.,-1.,0.,1.,100.],requires_grad=True)
    output=material_lidar_opacity(rgb,delta)
    assert torch.isfinite(output).all() and ((output>=0)&(output<=1)).all()
    assert output[1]<rgb[1] and output[3]>rgb[3]
    output.sum().backward();assert torch.isfinite(delta.grad).all()
    assert torch.equal(rgb,before)
