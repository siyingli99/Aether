import numpy as np
import pytest
import cv2

from aether.refine.flow_consistency import align_refinement
from aether.config import RefineConfig


def test_identity_and_sources_preserved():
    raw=np.random.default_rng(0).integers(0,256,(64,128,3),dtype=np.uint8)
    old=raw.copy()
    np.testing.assert_array_equal(align_refinement(raw,raw),raw)
    np.testing.assert_array_equal(raw,old)
    assert not RefineConfig().flow_consistency
    with pytest.raises(ValueError,match='matching RGB'):
        align_refinement(raw,raw[:-1])


def test_flow_direction_corrects_known_small_refinement_translation():
    rng=np.random.default_rng(8)
    raw=cv2.GaussianBlur(rng.integers(0,256,(240,400,3),dtype=np.uint8),(5,5),0)
    shifted=np.roll(raw,2,axis=1)
    corrected=align_refinement(raw,shifted)
    before=np.abs(shifted[16:-16,16:-16].astype(float)-raw[16:-16,16:-16]).mean()
    after=np.abs(corrected[16:-16,16:-16].astype(float)-raw[16:-16,16:-16]).mean()
    assert after<before*.5


def test_unsupported_large_flow_keeps_refinement(monkeypatch):
    class Flow:
        def calc(self,a,b,initial):
            out=np.zeros((*a.shape,2),np.float32);out[...,0]=20.
            return out
    monkeypatch.setattr(cv2,'DISOpticalFlow_create',lambda *args:Flow())
    raw=np.zeros((64,128,3),np.uint8);refined=np.full_like(raw,71)
    np.testing.assert_array_equal(align_refinement(raw,refined),refined)
