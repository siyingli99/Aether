import torch
from aether.refine.content_loss import semantic_content_kl


def test_same_semantic_distribution_zero_and_teacher_frozen():
    teacher=torch.tensor([[[[4.,-4.]], [[-4.,4.]]]],requires_grad=True)
    student=teacher.detach().clone().requires_grad_()
    loss=semantic_content_kl(student,teacher)
    assert abs(loss.item())<1e-6
    loss.backward()
    assert teacher.grad is None
    assert torch.isfinite(student.grad).all()


def test_semantic_shift_has_useful_finite_image_gradient():
    teacher=torch.tensor([[[[4.,-4.]], [[-4.,4.]]]])
    student=teacher.flip(-1).clone().requires_grad_()
    loss=semantic_content_kl(student,teacher)
    assert loss>1
    loss.backward()
    assert student.grad.abs().sum()>0 and torch.isfinite(student.grad).all()


def test_uncertain_teacher_does_not_make_pseudo_labels():
    teacher=torch.zeros(1,19,4,5)
    student=torch.randn_like(teacher,requires_grad=True)
    loss=semantic_content_kl(student,teacher)
    assert loss.item()==0
    loss.backward()
    assert torch.equal(student.grad,torch.zeros_like(student))
