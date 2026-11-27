import json
from pathlib import Path

import numpy as np
import pytest

from aether.eval.replay_inputs import FrozenRGB,call_planner,detection_offset,digest,plain
from aether.eval.probe_metrics import load,logged_future


def test_history_withholds_only_strict_prefix_and_aligns_detection_steps():
    assert [k for k in range(15) if call_planner(k,3,'cold')]==list(range(3,15))
    assert all(call_planner(k,3,'warm') for k in range(15))
    assert detection_offset(3,'warm')==3 and detection_offset(3,'cold')==0
    assert all(call_planner(k,0,'cold') for k in range(8))


def test_actual_scenario_schema_serializes_without_losing_input_contract():
    from aether.config import Scenario
    scenario=Scenario(scene='example')
    payload=plain(scenario)
    assert payload['scene']=='example' and payload['sim']['seed']==scenario.sim.seed
    assert digest(scenario)==digest(payload)


def test_cache_reuses_exact_pixels_and_rejects_partial_contract_world_and_payload_drift(tmp_path):
    contract=dict(cameras=['CAM_FRONT'],total_steps=2,checkpoint='fixed',dt=.5)
    path=tmp_path/'rgb';images={'CAM_FRONT':np.arange(36,dtype=np.uint8).reshape(3,4,3)}
    cache=FrozenRGB(path,contract,'record')
    with pytest.raises(ValueError,match='Incomplete'):FrozenRGB(path,contract,'read')
    for i in range(2):cache.get(i,dict(step=i,pose=[0.,0.,i]),lambda:images)
    cache.finish()
    read=FrozenRGB(path,contract,'read')
    def forbidden():raise AssertionError('Reader must never render or fill')
    for i in range(2):
        value,_=read.get(i,dict(step=i,pose=[0.,0.,i]),forbidden)
        np.testing.assert_array_equal(value['CAM_FRONT'],images['CAM_FRONT'])
    read.finish()
    with pytest.raises(FileExistsError):FrozenRGB(path,contract,'record')
    with pytest.raises(ValueError,match='contract'):FrozenRGB(path,dict(contract,checkpoint='other'),'read')
    with pytest.raises(ValueError,match='world'):
        FrozenRGB(path,contract,'read').get(0,dict(step=0,pose=[1.,0.,0]),forbidden)
    with (path/'frame_0000.npz').open('ab') as f:f.write(b'changed')
    with pytest.raises(ValueError,match='payload'):
        FrozenRGB(path,contract,'read').get(0,dict(step=0,pose=[0.,0.,0]),forbidden)


def test_loader_excludes_but_preserves_warm_prefix_and_counts_forecast_windows(tmp_path):
    path=tmp_path/'agent/uniad';path.mkdir(parents=True)
    (tmp_path/'probe.json').write_text(json.dumps(dict(detection_step_offset=3)))
    t=np.arange(12)*.5+1.5
    np.savez(tmp_path/'probe.npz',t=t,ego=np.zeros((12,4)),plan=np.zeros((12,6,2)))
    for k in range(15):
        np.savez(path/f'det_{k:04d}.npz',center=np.array([[k,0,0]]),scores=np.ones(1),labels=np.zeros(1))
    probe=load(tmp_path)
    assert sorted(probe['dets'])==list(range(12))
    assert probe['dets'][0]['center'][0,0]==3 and probe['dets'][11]['center'][0,0]==14
    assert len(list(path.glob('det_*.npz')))==15
    assert sum(logged_future(probe,i) is not None for i in range(12))==6
    assert digest(dict(pose=np.eye(4)))==digest(dict(pose=np.eye(4).tolist()))
