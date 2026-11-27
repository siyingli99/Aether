import pytest
import torch
from aether.refine.finetune_difix import audit_splits,edge_loss


def test_refiner_rejects_cross_scene_and_target_leakage():
    pair=lambda scene,target:dict(scene=scene,target_image=target)
    data={'train':{'a':pair('dev','/tmp/dev.png')},'test':{'b':pair('val','/tmp/val.png')}}
    assert audit_splits(data)=={'train':['dev'],'test':['val']}
    data['test']['b']['scene']='dev'
    with pytest.raises(ValueError,match='leakage'):audit_splits(data)
    data['test']['b']=pair('val','/tmp/dev.png')
    with pytest.raises(ValueError,match='leakage'):audit_splits(data)


def test_edge_constraint_detects_shift_and_has_finite_gradients():
    target=torch.zeros(1,3,16,16);target[...,8:]=1.
    assert edge_loss(target,target).item()==0.
    shifted=torch.roll(target,1,-1).requires_grad_()
    value=edge_loss(shifted,target)
    assert value>0
    value.backward()
    assert torch.isfinite(shifted.grad).all()
