from types import SimpleNamespace
import math
import numpy as np
from aether.geometry.boxes import Box2D, overlap_ratio, continuous_footprint_yaw
from aether.sim.collision import CollisionChecker
from aether.sim.env import AetherEnv
from aether.config import TrafficConfig


def test_half_turn_representation_preserves_all_endpoint_polygons():
    for start in np.linspace(-math.pi,math.pi,9):
        for end in np.linspace(-2*math.pi,2*math.pi,17):
            canonical=continuous_footprint_yaw(start,end)
            a,b=Box2D(0,0,end,13.5,3.),Box2D(0,0,canonical,13.5,3.)
            assert a.polygon().symmetric_difference(b.polygon()).area<1e-10
            assert abs(canonical-start)<=math.pi/2+1e-12


def checker():
    profile=SimpleNamespace(height=1.8)
    ground=SimpleNamespace(height=lambda x,y:np.zeros_like(x))
    return CollisionChecker(np.zeros((0,3)),ground,profile,None,[])


def test_equivalent_stationary_truck_footprints_do_not_invent_a_rotating_sweep():
    ego0,ego1=Box2D(-2,0,0,5.176,2.297),Box2D(0,0,0,5.176,2.297)
    first=Box2D(0,4,0,13.5,3.);last=Box2D(0,4,math.pi,13.5,3.)
    assert overlap_ratio(ego0,first)==0 and overlap_ratio(ego1,last)==0
    old=checker().check(.25,1,ego0,ego1,8.,{'truck':(first,0.)},{'truck':(last,0.)})
    canonical=Box2D(last.x,last.y,continuous_footprint_yaw(first.yaw,last.yaw),last.length,last.width)
    new=checker().check(.25,1,ego0,ego1,8.,{'truck':(first,0.)},{'truck':(canonical,0.)})
    assert any(e.type=='vehicle_collision' for e in old)
    assert not any(e.type=='vehicle_collision' for e in new)
    # Same unchanged checker still detects actual overlapping/traversing boxes.
    hit=Box2D(0,0,canonical.yaw,canonical.length,canonical.width)
    true=checker().check(.25,1,ego0,ego1,8.,{'truck':(hit,0.)},{'truck':(hit,0.)})
    assert any(e.type=='vehicle_collision' for e in true)


def test_env_changes_only_private_recorded_footprint_basis():
    state=SimpleNamespace(x=0.,y=4.,yaw=math.pi,length=13.5,width=3.,speed=0.)
    env=SimpleNamespace(_all_agents=lambda:{'RigidNodes/1':state},
        scenario=SimpleNamespace(traffic=TrafficConfig()),_prev_boxes={'RigidNodes/1':(Box2D(0,4,0,13.5,3),0.)},
        footprint_basis_adjustments=[],time=.25)
    original=AetherEnv._agent_boxes(env)['RigidNodes/1'][0]
    assert original.yaw==math.pi
    env.scenario.traffic.recorded_footprint_basis='axis_continuous'
    changed=AetherEnv._agent_boxes(env)['RigidNodes/1'][0]
    assert changed.yaw==0 and state.yaw==math.pi
    assert len(env.footprint_basis_adjustments)==1
