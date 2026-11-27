import numpy as np
import pytest
from aether.rl.traffic import Path2D, ReactiveTraffic, Vehicle


@pytest.mark.parametrize('heading', [0., np.pi/4, np.pi/2, np.pi])
def test_leader_velocity_is_projected_into_followers_direction(heading):
    path=Path2D.from_points(np.array([[0.,0.],[100.,0.]]))
    follower=Vehicle('follower',path,0.,6.,(4.5,1.85,1.5))
    speed=4.;other=('other',10.,0.,speed,4.5,1.85,
                    10.+speed*np.cos(heading),speed*np.sin(heading))
    model=ReactiveTraffic({})
    gap,velocity=model._leader(follower,[other],{})
    assert velocity==pytest.approx(speed*np.cos(heading))
    legacy=ReactiveTraffic({},leader_velocity_mode='legacy_magnitude')
    assert legacy._leader(follower,[other],{})[1]==speed
    if heading!=0:
        assert model._idm(6.,10.,(gap,velocity)) < legacy._idm(6.,10.,(gap,speed))
