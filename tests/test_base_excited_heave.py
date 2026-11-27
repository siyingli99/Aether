import pytest
from aether.vehicle.heave import BaseExcitedHeave


def test_grade_does_not_turn_into_persistent_vertical_bias():
    body=BaseExcitedHeave(9.);body.reset(2.,rate=.5)
    for k in range(1,101):
        assert body.step(2.+.5*k*.1,.1)==pytest.approx(2.+.5*k*.1,abs=1e-10)


def test_heave_is_causal_stable_and_settles_on_new_height():
    body=BaseExcitedHeave(9.);body.reset(0.)
    first=body.step(.1,.1)
    assert 0<first<.1
    for _ in range(100):body.step(.1,.1)
    assert body.height==pytest.approx(.1,abs=1e-8)
    assert body.rate==pytest.approx(0.,abs=1e-8)
