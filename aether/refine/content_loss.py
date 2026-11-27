"""Frozen semantic consistency for image refinement, independent of planners.

Only training target RGB images provide the teacher probabilities. Evaluation
images, detector outputs and driving scores never supervise this loss.
"""
import torch
import torch.nn.functional as F


def semantic_content_kl(student_logits, teacher_logits, confidence=.5):
    if student_logits.shape!=teacher_logits.shape:
        raise ValueError('Semantic teacher/student grids must match')
    with torch.no_grad():
        probabilities=teacher_logits.float().softmax(1)
        certainty,labels=probabilities.max(1)
        valid=certainty>=confidence
        counts=torch.bincount(labels[valid],minlength=probabilities.shape[1]).float()
        frequency=counts/counts.sum().clamp_min(1.)
        class_weight=frequency.clamp_min(1e-6).rsqrt().clamp(max=4.)
        weight=class_weight[labels]*valid
    divergence=F.kl_div(student_logits.float().log_softmax(1),probabilities,reduction='none').sum(1)
    return (divergence*weight).sum()/weight.sum().clamp_min(1.)


class SemanticContentLoss:
    def __init__(self,device='cuda',size=(224,400),confidence=.5):
        from transformers import SegformerForSemanticSegmentation,SegformerImageProcessor
        from ..scene.road_semantics import MODEL,REVISION
        self.model=SegformerForSemanticSegmentation.from_pretrained(
            MODEL,revision=REVISION,local_files_only=True).to(device).eval().requires_grad_(False)
        processor=SegformerImageProcessor.from_pretrained(MODEL,revision=REVISION,local_files_only=True)
        self.mean=torch.tensor(processor.image_mean,device=device)[None,:,None,None]
        self.std=torch.tensor(processor.image_std,device=device)[None,:,None,None]
        self.size=size;self.confidence=confidence
        self.provenance=dict(model=MODEL,revision=REVISION,size=list(size),confidence=confidence,
            source='Frozen Cityscapes RGB probabilities; train targets only; no planner training')

    def _input(self,image):
        rgb=F.interpolate((image.float()+1)/2,size=self.size,mode='bilinear',align_corners=False)
        return (rgb.clamp(0,1)-self.mean)/self.std

    def __call__(self,pred,target):
        with torch.autocast(pred.device.type,dtype=torch.bfloat16,enabled=pred.device.type=='cuda'):
            with torch.no_grad():
                teacher=self.model(pixel_values=self._input(target)).logits
            student=self.model(pixel_values=self._input(pred)).logits
        return semantic_content_kl(student,teacher,self.confidence)
