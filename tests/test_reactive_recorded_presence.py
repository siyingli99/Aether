from types import SimpleNamespace
import numpy as np

from aether.geometry.boxes import Box2D,overlap_ratio
from aether.rl.traffic import ReactiveTraffic
from aether.traffic.model import AgentState


def track(x=0.,y=0.,start=0.):
    return dict(t=np.array([start,start+.5,start+1.]),xy=np.array([[x,y],[x,y],[x,y]]),
        yaw=np.zeros(3),size=(4.5,1.8,1.5))


def test_default_keeps_adjacent_and_initially_overlapping_recorded_vehicles():
    ego=AgentState('ego',0,0,0,length=4.5,width=1.8)
    scene=SimpleNamespace(ego=ego,seed=0)
    assert overlap_ratio(Box2D(0,0,0,4.5,1.8),Box2D(0,3.5,0,4.5,1.8))==0
    tracks={'adjacent':track(y=3.5),'initial_overlap':track()}
    current=ReactiveTraffic(tracks,min_vehicles=0,max_extra=0)
    assert {a.id for a in current.reset(scene)}==set(tracks)
    assert current.stats['legacy_suppressed_recorded']==0
    legacy=ReactiveTraffic(tracks,min_vehicles=0,max_extra=0,preserve_recorded=False)
    assert legacy.reset(scene)==[] and legacy.stats['legacy_suppressed_recorded']==2


def test_later_recorded_entry_is_retained_even_if_counterfactual_ego_occupies_it():
    ego=AgentState('ego',0,0,0);scene=SimpleNamespace(ego=ego,seed=0)
    for preserve in (True,False):
        model=ReactiveTraffic({'later':track(start=1.)},min_vehicles=0,max_extra=0,preserve_recorded=preserve)
        assert model.reset(scene)==[] and set(model.pending)=={'later'}
        states=model.step(1.,.25,ego,[])
        assert ('later' in {a.id for a in states})==preserve
        assert model.stats['legacy_suppressed_recorded']==int(not preserve)
