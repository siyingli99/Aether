"""Native FLU and rotated sensors must project into the model's RFU basis."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from aether.agents.base import Observation, Plan
from aether.agents.external import ExternalAgent, load_adapter
from aether.agents.observation import build_observation, tuple_payload
from aether.geometry.frames import pose2d
from aether.sim.runner import calibrated_plan


def observation():
    mount=np.eye(4)
    mount[:3,:3]=[[0,0,1],[-1,0,0],[0,-1,0]]
    mount[:3,3]=[1.,0.,1.5]
    return Observation(0.,0,{'CAM_FRONT':np.zeros((360,640,3),np.uint8)},
        {'CAM_FRONT':dict(K=np.array([[515.,0,320],[0,515.,180],[0,0,1]]),
                          width=640,height=360,mount=mount)},
        dict(rear_axle=[0,0],yaw=0,speed=10,steer=0,accel=0,steer_rate=0,
             x=0,y=0,width=2.3,length=5.2,height=1.8),2,{'agents':[]},
        lidar=np.array([[10.,1.,0.,.7],[20.,-2.,1.,.2]],np.float32))


@pytest.mark.parametrize('yaw',[0.,.3])
def test_projection_invariant_under_model_basis_change(yaw):
    obs=observation()
    physical=pose2d(.4,-.2,yaw);physical[2,3]=1.8
    original=obs.lidar.copy()
    raw,raw_info=tuple_payload(obs,physical)
    converted,info=tuple_payload(obs,physical,lidar_reference='body_rfu')
    def project(points,extrinsic):
        return points[:,:3]@extrinsic[:3,:3].T+extrinsic[:3,3]
    np.testing.assert_allclose(project(raw['lidar'],raw_info['cam_params']['CAM_FRONT']['l2c']),
        project(converted['lidar'],info['cam_params']['CAM_FRONT']['l2c']),atol=2e-6)
    np.testing.assert_array_equal(obs.lidar,original)
    np.testing.assert_array_equal(converted['lidar'][:,3],original[:,3])
    np.testing.assert_array_equal(np.asarray(info['model_lidar_mount'])[:3,3],physical[:3,3])
    assert raw['lidar'] is obs.lidar and 'model_lidar_mount' not in raw_info


@pytest.mark.parametrize('height',[None,1.82569])
def test_return_plan_keeps_forward_direction_and_origin(tmp_path,height):
    obs=observation();obs.lidar_mount=np.eye(4);obs.lidar_mount[:3,3]=[.4,-.2,1.8]
    agent=ExternalAgent(replace(load_adapter('uniad_body_rfu'),model_reference_height_m=height),tmp_path)
    agent._exchange=lambda payload:np.array([[0.,10.],[0.,20.]])
    plan=agent.act(obs)
    env=SimpleNamespace(scenario=SimpleNamespace(render=SimpleNamespace(sensor_calibration='processed')))
    rotated=calibrated_plan(env,plan)
    np.testing.assert_allclose(rotated.forward_left(),[[10.,0.],[20.,0.]])
    assert rotated.frame=='lidar'  # origin offset is applied later by the tracker
    np.testing.assert_allclose(rotated.extra['model_lidar_mount'][0][3],.4)


def test_native_delivery_size_and_intrinsics_match_unchanged_parser():
    obs=observation();cam=obs.cameras['CAM_FRONT']
    env=SimpleNamespace(scenario=SimpleNamespace(agent=SimpleNamespace(extrinsics='rig')),
        cameras={'CAM_FRONT':SimpleNamespace(**cam)},agent_lidar_mount=lambda:np.eye(4))
    delivered=build_observation(env,{'rgb':obs.images},
        {'time':0.,'step':0,'ego':obs.ego,'command':2},image_size=(800,450))
    assert delivered.images['CAM_FRONT'].shape==(450,800,3)
    # Both fixed parsers resize to1600x900 and multiply K by2. The delivered
    # physical rays must equal directly scaling the native640x360 camera by2.5.
    np.testing.assert_allclose(delivered.cameras['CAM_FRONT']['K'][:2]*2,cam['K'][:2]*2.5)
    assert load_adapter('uniad').image_size is None
    for name in ('uniad','vad'):
        spec=load_adapter(name+'_body_rfu')
        assert spec.name==name and spec.image_size==(800,450) and spec.lidar_reference=='body_rfu'
        assert spec.image_color_order==load_adapter(name).image_color_order
        with pytest.raises(ValueError,match='tuple protocol'):
            replace(spec,protocol='observation',image_color_order='RGB')


def test_variant_provenance_retains_canonical_planner_weight_identity(monkeypatch):
    from aether.eval import provenance
    monkeypatch.setattr(provenance,'identity',lambda path:{'path':str(path)})
    assert provenance.planner_weights('uniad_body_rfu')==provenance.planner_weights('uniad')
    assert provenance.planner_weights('vad_body_rfu')==provenance.planner_weights('vad')
    name,path=provenance.planner_adapter_identity('uniad_body_rfu')
    assert name=='uniad' and path.endswith('uniad_body_rfu.yaml')
    assert provenance.planner_weights('replay')==[]


def test_virtual_reference_height_preserves_projection_and_horizontal_origin():
    obs=observation();physical=np.eye(4);physical[:3,3]=[.4,-.2,.1]
    raw,raw_info=tuple_payload(obs,physical,lidar_reference='body_rfu')
    shifted,info=tuple_payload(obs,physical,lidar_reference='body_rfu',model_reference_height_m=1.82569)
    def camera(points,extrinsic):
        return points[:,:3]@extrinsic[:3,:3].T+extrinsic[:3,3]
    np.testing.assert_allclose(camera(raw['lidar'],raw_info['cam_params']['CAM_FRONT']['l2c']),
        camera(shifted['lidar'],info['cam_params']['CAM_FRONT']['l2c']),atol=2e-6)
    np.testing.assert_allclose(np.array(info['model_lidar_mount'])[:2,3],physical[:2,3])
    assert info['model_lidar_mount'][2][3]==1.82569
    np.testing.assert_array_equal(shifted['lidar'][:,3],obs.lidar[:,3])
    with pytest.raises(ValueError,match='body_rfu'):
        tuple_payload(obs,physical,model_reference_height_m=1.)
    with pytest.raises(ValueError,match='finite'):
        replace(load_adapter('uniad_body_rfu'),model_reference_height_m=float('nan'))
