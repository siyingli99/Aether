import math
import numpy as np
from aether.scene.ground import GroundModel
from aether.scene.geometry import SceneGeometry
from aether.eval.attitude_metrics import contact_gaps
from aether.traffic.manager import TrafficManager
from aether.geometry.frames import pose2d


def test_clearance_is_invariant_to_road_frame_height_origin():
    run=np.eye(4);run[2,3]=.5
    ref=np.eye(4);ref[2,3]=-.2
    gaps=contact_gaps([[0,0,-.3]],run,ref,[[0,0]],[0])
    np.testing.assert_allclose(gaps,[0],atol=1e-12)


def test_inserted_box_contacts_tilted_road_including_crossfall():
    yy,xx=np.mgrid[-20:21,-20:21].astype(float)
    ground=GroundModel(np.array([-20.,-20.]),1.,.05*xx+.04*yy)
    geom=object.__new__(SceneGeometry);geom.ground=ground
    yaw=.6;length=4.5;width=1.9;height=1.6
    pose=geom.object_pose(0,0,yaw,length,width,height)
    p=np.array([[u,v,-height/2,1.] for u in [-.4*length,.4*length] for v in [-.4*width,.4*width]])@pose.T
    np.testing.assert_allclose(p[:,2],.05*p[:,0]+.04*p[:,1],atol=1e-10)
    np.testing.assert_allclose(pose[:2,3],[0,0])


def test_body_smoothing_preserves_true_constant_grade():
    yy,xx=np.mgrid[-30:31,-30:31].astype(float)
    ground=GroundModel(np.array([-30.,-30.]),1.,.05*xx+.02*yy)
    h,p,r=ground.attitude(0,0,0,2.8,1.6)
    assert abs(h)<1e-5
    assert abs(p+math.atan(.05))<1e-5
    assert abs(r-math.atan(.02*math.cos(p)))<1e-5


def test_traffic_damping_keeps_crossfall_and_current_height_on_a_slope():
    manager=object.__new__(TrafficManager)
    manager._settle={};manager.time=0.
    height=1.6;pitch=-math.atan(.05);roll=math.atan(.04*math.cos(pitch))
    def target(x):
        z=.05*x+height/(2*math.cos(pitch)*math.cos(roll))
        return pose2d(x,0,0,z,pitch,roll)
    manager._settled('car',target(0),height)
    manager.time=.25
    moved=manager._settled('car',target(5),height)
    contacts=np.array([[u,v,-height/2,1.] for u in [-1.8,1.8] for v in [-.8,.8]])@moved.T
    np.testing.assert_allclose(contacts[:,2],.05*contacts[:,0]+.04*contacts[:,1],atol=1e-10)
    np.testing.assert_array_equal(manager._settled('car',target(5),height),moved)


def test_damped_angle_change_keeps_bottom_center_on_current_support_plane():
    manager=object.__new__(TrafficManager);manager._settle={};manager.time=0.
    height=1.6
    manager._settled('car',pose2d(0,0,0,height/2,0,0),height)
    manager.time=.25
    pitch=-.08;roll=.03
    h=.4
    target=pose2d(0,0,0,h+height/(2*math.cos(pitch)*math.cos(roll)),pitch,roll)
    moved=manager._settled('car',target,height)
    bottom=moved@np.array([0,0,-height/2,1])
    expected=h-math.tan(pitch)*bottom[0]+math.tan(roll)/math.cos(pitch)*bottom[1]
    assert abs(bottom[2]-expected)<1e-10
