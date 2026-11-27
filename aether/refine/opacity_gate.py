"""Fixed renderer-support blend; opacity is not calibrated safety confidence."""
import numpy as np


def gate_refinement(raw, refined, opacity):
    raw, refined = np.asarray(raw), np.asarray(refined)
    alpha = np.asarray(opacity, dtype=np.float32)
    if alpha.shape == (*raw.shape[:2], 1):
        alpha = alpha[..., 0]
    if raw.shape != refined.shape or raw.ndim != 3 or raw.shape[2] != 3 or alpha.shape != raw.shape[:2]:
        raise ValueError('Opacity gate requires matching RGB images and per-pixel renderer support')
    if not np.isfinite(alpha).all():
        raise ValueError('Non-finite renderer support')
    weight = np.clip((.95 - alpha.clip(0, 1)) / .15, 0, 1)
    return np.round(raw * (1 - weight[..., None]) + refined * weight[..., None]).clip(0, 255).astype(np.uint8)
