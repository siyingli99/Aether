from types import SimpleNamespace
import numpy as np

from aether.geometry.frames import pose2d
from aether.traffic.manager import source_residual_pose
from aether.traffic.model import AgentState
from aether.rl.traffic import ReactiveTraffic


def test_no_intervention_preserves_source_pose_bit_exact_including_height_and_tilt():
    source=pose2d(4.,7.,1.2,1.8,.1,-.04)
    geometry=SimpleNamespace(object_pose=lambda *args:(_ for _ in ()).throw(AssertionError('Do not refit source pose')))
    state=AgentState('recorded',4.,7.,1.2,length=4.5,width=1.8,height=1.5)
    np.testing.assert_array_equal(source_residual_pose(geometry,source,state),source)


def test_motion_changes_ground_support_but_keeps_source_residual_and_requested_center():
    geometry=SimpleNamespace(object_pose=lambda x,y,yaw,l,w,h:pose2d(x,y,yaw,.1*x+h/2))
    source=pose2d(0.,0.,.2,1.15,.04,-.02)
    state=AgentState('recorded',2.,3.,.6,length=4.5,width=1.8,height=1.5)
    result=source_residual_pose(geometry,source,state)
    np.testing.assert_allclose(result[:2,3],[2.,3.])
    np.testing.assert_allclose(result[2,3],1.35)
    before=geometry.object_pose(0.,0.,.2,4.5,1.8,1.5)
    after=geometry.object_pose(2.,3.,.6,4.5,1.8,1.5)
    np.testing.assert_allclose(result[:3,:3],(after@np.linalg.inv(before)@source)[:3,:3],atol=1e-12)


def test_recorded_object_axis_is_not_replaced_by_path_tangent_at_initialization():
    track=dict(t=np.array([0.,.5,1.]),xy=np.array([[10.,3.],[12.,3.],[14.,3.]]),yaw=np.array([1.2,1.2,1.2]),size=(4.5,1.8,1.5))
    scene=SimpleNamespace(ego=AgentState('ego',0.,0.,0.),seed=0)
    legacy=ReactiveTraffic({'car':track},min_vehicles=0,max_extra=0)
    candidate=ReactiveTraffic({'car':track},min_vehicles=0,max_extra=0,preserve_source_pose=True)
    assert legacy.reset(scene)[0].yaw==0.
    assert candidate.reset(scene)[0].yaw==1.2


def test_centimetre_track_jitter_cannot_rotate_a_source_static_truck():
    # A delayed progress estimate lies on a noisy segment with a very different
    # tangent. Annotation heading remains the observable body orientation.
    model=ReactiveTraffic({},preserve_source_pose=True)
    vehicle=SimpleNamespace(rec_yaw=np.array([.2,.21,.22]),rec_t=np.array([0.,.5,1.]),
        rec_s=np.array([0.,.5,1.]),rec_v=np.zeros(3),s=.25,
        path=SimpleNamespace(pose=lambda s:(0.,0.,1.8 if s==.25 else 0.)),yaw=None)
    model._source_heading(vehicle,.75)
    assert abs(vehicle.yaw-.205)<1e-12
