import torch
from aether.render.lidar_v2 import LidarV2Head, LidarV2Config


def losses(tail_weight):
    head=LidarV2Head(LidarV2Config())
    ranges=torch.linspace(10.,11.,100).reshape(2,50)
    ranges[-1,-1]=60.
    ranges.requires_grad_()
    pred=dict(range=ranges,mean_range=ranges,intensity=torch.zeros_like(ranges),
        raydrop_logit=torch.zeros_like(ranges),normal=torch.zeros((*ranges.shape,3)),
        azimuth=torch.zeros_like(ranges),elevation=torch.zeros_like(ranges))
    gt=torch.full_like(ranges,10.)
    result=head.losses(pred,gt,torch.zeros_like(ranges),torch.ones_like(ranges),
        dict(depth_tail=tail_weight))
    sum(result.values()).backward()
    return ranges.grad,result


def test_trimmed_tail_receives_bounded_training_gradient_only_when_enabled():
    old_grad,old=losses(0.)
    new_grad,new=losses(.02)
    assert old_grad[-1,-1]==0 and 'lidar_depth_tail' not in old
    assert 0<float(new_grad[-1,-1])<.001
    assert torch.isfinite(new_grad).all()
    assert all(torch.equal(old[k],new[k]) for k in old)
