import numpy as np
import pytest
from aether.refine.blend import blend_refined


def test_residual_strength_preserves_endpoints_and_does_not_change_sources():
    raw=np.array([[[10,20,30]]],np.uint8);fixed=np.array([[[30,10,40]]],np.uint8)
    assert blend_refined(raw,fixed,1.) is fixed
    assert blend_refined(raw,fixed,0.) is raw
    np.testing.assert_array_equal(blend_refined(raw,fixed,.5),[[[20,15,35]]])
    np.testing.assert_array_equal(raw,[[[10,20,30]]])
    np.testing.assert_array_equal(fixed,[[[30,10,40]]])
    with pytest.raises(ValueError):blend_refined(raw,fixed,1.01)
