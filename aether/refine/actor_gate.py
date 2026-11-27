"""Actor-preserving restoration: keep the raw render where selected actors are visible.

The restorer is trained to remove reconstruction artefacts from full frames; on small inserted
actors (pedestrians, riders at 10-40 m) it can blur, erase or re-pose them.  Pixels covered by
the selected Gaussian classes (their rendered opacity, dilated by a few pixels and feathered)
take the raw render; the background keeps the restored image.
"""
from __future__ import annotations

import numpy as np


def keep_actors(raw: np.ndarray, refined: np.ndarray, opacity: np.ndarray | None,
                threshold: float = 0.05, dilate: int = 4, feather: float = 2.0) -> np.ndarray:
    if opacity is None:
        return refined
    import cv2
    m = (np.asarray(opacity, np.float32) > threshold).astype(np.uint8)
    if not m.any():
        return refined
    if dilate:
        m = cv2.dilate(m, np.ones((2 * dilate + 1, 2 * dilate + 1), np.uint8))
    w = m.astype(np.float32)
    if feather:
        w = cv2.GaussianBlur(w, (0, 0), feather)
    w = np.clip(np.maximum(w, np.asarray(opacity, np.float32)), 0, 1)[..., None]
    out = w * raw.astype(np.float32) + (1 - w) * refined.astype(np.float32)
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)
