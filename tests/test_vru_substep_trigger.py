import numpy as np
import pytest
from aether.traffic.pedestrians import PedestrianManager, Walker
from aether.traffic.model import AgentState
from aether.render.pedestrian_assets import procedural_walk
from aether.sim.route import Route


def manager(conflict=43.7,metric='heading'):
    m=object.__new__(PedestrianManager);m.time=0.
    m.cfg={'trigger_interpolation':True,'trigger_metric':metric}
    w=Walker('vru',np.array([[conflict,-6.],[conflict,6.]]),1.5,None,
             {'arrival_ttc':.2},np.array([conflict,0.]),0,procedural_walk())
    m.walkers=[w];m.trigger_route=Route(np.array([[0.,0.],[100.,0.]]),.1)
    return m,w


@pytest.mark.parametrize('dt',[.1,.25,.5])
def test_constant_speed_trigger_and_motion_do_not_snap_to_simulation_step(dt):
    m,w=manager()
    for t in np.arange(0,1.+1e-8,dt):
        m.advance(float(t),AgentState('ego',10*t,0.,0.,10.))
    assert w.started_at==pytest.approx(.17,abs=1e-10)
    assert w.distance==pytest.approx(1.5*(1.-.17),abs=1e-10)
    assert w.trigger_state['bracketed']


def test_late_initial_approach_is_recorded_without_hiding_the_hazard():
    m,w=manager(conflict=30.)
    m.advance(0.,AgentState('ego',0.,0.,0.,10.))
    assert w.started_at==0.
    assert w.trigger_state['initially_late']
    assert w.trigger_state['arrival_margin_s']==pytest.approx(-1.)


def test_curved_route_uses_approach_arc_instead_of_heading_projection():
    m,w=manager(metric='route')
    m.trigger_route=Route(np.array([[0.,0.],[30.,0.],[30.,30.]]),.1)
    w.path=np.array([[36.,20.],[24.,20.]])
    w.conflict=np.array([30.,20.]);w.__post_init__()
    m.advance(0.,AgentState('ego',0.,0.,0.,10.))
    assert w.started_at is None
    assert m._trigger_measurement(w,AgentState('ego',0.,0.,0.,10.))['approach_m']==50.
