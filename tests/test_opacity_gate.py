import numpy as np
import pytest
from types import SimpleNamespace
from aether.config import RefineConfig
from aether.refine.opacity_gate import gate_refinement
from aether.sim.runner import _Refiner


def test_support_gate_endpoints_fixed_transition_and_no_source_mutation():
    raw=np.full((2,3,3),10,np.uint8);refined=np.full_like(raw,30)
    np.testing.assert_array_equal(gate_refinement(raw,refined,np.ones((2,3))),raw)
    np.testing.assert_array_equal(gate_refinement(raw,refined,np.zeros((2,3))),refined)
    np.testing.assert_array_equal(gate_refinement(raw,refined,np.full((2,3,1),.875)),np.full_like(raw,20))
    assert np.all(raw==10) and np.all(refined==30) and not RefineConfig().opacity_gate
    with pytest.raises(ValueError,match='Non-finite'):
        gate_refinement(raw,refined,np.full((2,3),float('nan')))


def test_required_gate_never_silently_uses_a_missing_support_map():
    refiner=_Refiner.__new__(_Refiner)
    refiner.required=True;refiner.strength=1.;refiner.flow_consistency=False;refiner.opacity_gate=True;refiner.failures=0
    refiner.daemon=SimpleNamespace(refine_obs_rgb=lambda images:{c:im+10 for c,im in images.items()})
    images={'front':np.zeros((2,3,3),np.uint8)}
    with pytest.raises(RuntimeError,match='required'):
        refiner(images)
    assert refiner.failures==1
    np.testing.assert_array_equal(refiner(images,opacity={'front':np.ones((2,3))})['front'],images['front'])
