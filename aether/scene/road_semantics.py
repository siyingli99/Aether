"""Frozen RGB road prior for offline ground construction; no scene road labels."""
from functools import lru_cache
import numpy as np

MODEL = 'nvidia/segformer-b5-finetuned-cityscapes-1024-1024'
REVISION = '2c6f153e4c23c229e2fa2b188eb250607e030cd8'


class RoadMasker:
    def __init__(self, device='cuda'):
        import torch
        from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor
        self.torch=torch;self.device=device
        self.model=SegformerForSemanticSegmentation.from_pretrained(
            MODEL,revision=REVISION,local_files_only=True).to(device).eval().requires_grad_(False)
        processor=SegformerImageProcessor.from_pretrained(MODEL,revision=REVISION,local_files_only=True)
        labels={str(v).lower():int(k) for k,v in self.model.config.id2label.items()}
        if 'road' not in labels:raise ValueError('Frozen road model has no road class')
        self.road=labels['road']
        self.mean=torch.tensor(processor.image_mean,device=device)[None,:,None,None]
        self.std=torch.tensor(processor.image_std,device=device)[None,:,None,None]

    def __call__(self,rgb):
        torch=self.torch
        with torch.inference_mode():
            image=rgb.to(device=self.device,dtype=torch.float32).clamp(0,1).permute(2,0,1)[None]
            logits=self.model(pixel_values=(image-self.mean)/self.std).logits
            logits=torch.nn.functional.interpolate(logits,size=rgb.shape[:2],mode='bilinear',align_corners=False)
            probability=logits.softmax(1)[0,self.road]
            mask=(logits.argmax(1)[0]==self.road)&(probability>=.5)
            return mask.cpu().numpy()


@lru_cache(maxsize=1)
def road_masker(device='cuda'):
    return RoadMasker(device)
