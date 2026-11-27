import json
from aether.eval import closed_loop_metrics as mod


def test_uncalibrated_lidar_planner_does_not_borrow_camera_ap(tmp_path,monkeypatch):
    run=tmp_path/'e5'/'ltf'/'run';run.mkdir(parents=True)
    (run/'metrics.json').write_text('{"score":0.5}')
    (run/'run.json').write_text(json.dumps({'finished':True,'agent':'ltf','scene':'nuscenes-0002'}))
    model=tmp_path/'trust_model.json';model.write_text(json.dumps({'regions':{'uniad/ft':{'supported':True,'max_lateral_m':3,'max_heading_deg':10}}}))
    monkeypatch.setattr(mod,'frames',lambda *a,**k:iter([{'step':0,'time':0,'offset':0,'heading_deg':0}]))
    monkeypatch.setattr(mod,'condition',lambda meta:'ft')
    mod.annotate(tmp_path,model)
    result=json.loads((run/'trust.json').read_text())
    assert result['reference'] is None
    assert result['calibration_status']=='uncalibrated'
    assert result['trusted_fraction'] is None
    assert result['steps'][0]['trusted'] is None
    assert not result['fully_trusted_episode']
