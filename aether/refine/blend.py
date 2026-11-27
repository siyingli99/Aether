"""Bounded residual refinement of an already-calibrated camera image."""
import numpy as np


def blend_refined(raw, refined, strength):
    if not 0<=strength<=1:raise ValueError('Refinement strength must be in0..1')
    if strength==1:return refined
    if strength==0:return raw
    return np.rint((1-strength)*np.asarray(raw,dtype=np.float32)+strength*np.asarray(refined,dtype=np.float32)).clip(0,255).astype(np.uint8)
