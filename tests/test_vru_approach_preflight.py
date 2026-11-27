import numpy as np
from aether.tools.make_ped_scenario import arrival_timing_preflight


def test_complete_grid_requires_real_approach_and_does_not_invent_more_route():
    times=np.arange(0,12.01,.1);xy=np.column_stack([10*times,np.zeros(len(times))])
    result=arrival_timing_preflight(xy,times,10.,4.,6/1.4,12.)
    assert result['feasible']
    assert result['expected_initial_margin_s']>=4.25-1e-9
    short=arrival_timing_preflight(xy,times,10.,4.,6/1.4,5.)
    assert not short['feasible']
    assert short['reason']=='insufficient_recorded_approach'
    assert short['available_route_m']==50.


def test_stationary_planner_is_not_forced_to_drive_to_enable_ttc():
    times=np.arange(10.);xy=np.column_stack([times,np.zeros(10)])
    assert not arrival_timing_preflight(xy,times,0.,4.,4.,9.)['feasible']
