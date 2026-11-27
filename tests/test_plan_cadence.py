from types import SimpleNamespace
import numpy as np
import pytest

from aether.agents.base import Plan
from aether.agents.cadence import PlanCadence


def state(x=0.,y=0.,yaw=0.):return SimpleNamespace(x=x,y=y,yaw=yaw)


def test_native_input_clock_keeps_physics_steps_and_transports_constant_speed_without_inventing_speed():
    cadence=PlanCadence(.5,.25)
    plan=Plan(np.column_stack([np.arange(1,7)*5.,np.zeros(6)]),dt=.5)
    calls=[]
    for t in np.arange(0,2,.25):
        ego=state(x=10*t)
        if cadence.due(t):cadence.update(plan,[0,0],ego,t);calls.append(t)
        else:
            held=cadence.at(ego,t)
            assert len(held.waypoints)==5
            np.testing.assert_allclose(held.forward_left()[:,0],np.arange(1,6)*5.,atol=1e-12)
            np.testing.assert_allclose(held.forward_left()[:,1],0,atol=1e-12)
    assert calls==[0.,.5,1.,1.5]


def test_world_anchored_turn_and_offset_transport_matches_original_forecast_in_current_body():
    cadence=PlanCadence(.5,.25);initial=state(4.,-3.,1.2)
    plan=Plan(np.array([[1.,4.],[2.,8.],[4.,12.],[7.,15.]]),dt=.5,axes='rfu',frame='lidar')
    cadence.update(plan,[1.5,.4],initial,0.)
    ego=state(5.,-1.,1.4);held=cadence.at(ego,.25)
    query=np.arange(1,len(held.waypoints)+1)*.5+.25
    expected=np.column_stack([np.interp(query,np.arange(5)*.5,cadence.world[:,i]) for i in range(2)])
    c,s=np.cos(ego.yaw),np.sin(ego.yaw)
    actual=held.forward_left()@np.array([[c,s],[-s,c]])+[ego.x,ego.y]
    np.testing.assert_allclose(actual,expected,atol=1e-12)
    assert query[-1]<=2. and held.frame=='rear_axle'


def test_invalid_cadence_future_data_and_extrapolation_fail_closed():
    with pytest.raises(ValueError):PlanCadence(.3,.25)
    with pytest.raises(ValueError):PlanCadence(0.,.25)
    cadence=PlanCadence(.5,.25)
    cadence.update(Plan(np.array([[1.,0.],[2.,0.]])),[0.,0.],state(),1.)
    with pytest.raises(ValueError,match='future'):cadence.at(state(),.9)
    with pytest.raises(ValueError,match='expired'):cadence.at(state(),2.)
