"""GT-free reprojection of diffusion output onto the renderer's geometry.

Fixed DIS-medium forward/backward consistency; no detector or label is used.
Unsupported flow keeps the original refinement. Default refinement is unchanged
unless the caller explicitly enables this candidate.
"""
import numpy as np


def align_refinement(raw, refined):
    import cv2
    raw, refined = np.asarray(raw), np.asarray(refined)
    if raw.shape != refined.shape or raw.ndim != 3 or raw.shape[2] != 3:
        raise ValueError('Flow consistency requires matching RGB images')
    if raw.dtype != np.uint8 or refined.dtype != np.uint8:
        raise ValueError('Flow consistency requires uint8 RGB images')
    flow_model = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    a, b = cv2.cvtColor(raw, cv2.COLOR_RGB2GRAY), cv2.cvtColor(refined, cv2.COLOR_RGB2GRAY)
    forward, backward = flow_model.calc(a, b, None), flow_model.calc(b, a, None)
    if not (np.isfinite(forward).all() and np.isfinite(backward).all()):
        raise ValueError('Non-finite refinement alignment flow')
    h, w = raw.shape[:2]
    y, x = np.mgrid[:h, :w].astype(np.float32)
    qx, qy = x + forward[..., 0], y + forward[..., 1]
    reverse = cv2.remap(backward, qx, qy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    supported = np.linalg.norm(forward + reverse, axis=-1) <= w / 800.
    supported &= np.linalg.norm(forward, axis=-1) <= 8 * w / 800.
    supported &= (qx >= 0) & (qx <= w - 1) & (qy >= 0) & (qy <= h - 1)
    warped = cv2.remap(refined, qx, qy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return np.where(supported[..., None], warped, refined)
