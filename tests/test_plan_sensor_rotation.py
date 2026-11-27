import numpy as np
from aether.agents.base import Plan
from aether.agents.frames import plan_in_vehicle_axes
from aether.geometry.frames import pose2d


def test_measured_lidar_yaw_rotates_plan_without_translating_twice():
    sensor_from_flu=np.array([[0,-1,0],[1,0,0],[0,0,1.]])
    body=pose2d(1,2,np.pi/6)
    body[:3,:3]=body[:3,:3]@sensor_from_flu.T
    plan=Plan(np.array([[0.,10.]]),frame='lidar',axes='rfu')
    rotated=plan_in_vehicle_axes(plan,body,'rfu')
    np.testing.assert_allclose(rotated.forward_left(),[[10*np.cos(np.pi/6),5]],atol=1e-12)
    np.testing.assert_allclose(plan.waypoints,[[0,10]])
    assert rotated.frame=='lidar'


def test_front_opencv_camera_and_canonical_lidar_agree():
    camera=np.eye(4);camera[:3,:3]=[[0,0,1],[-1,0,0],[0,-1,0]]
    lidar=np.eye(4);lidar[:3,:3]=[[0,1,0],[-1,0,0],[0,0,1]]
    plan=Plan(np.array([[1.,10.]]),frame='lidar',axes='rfu')
    np.testing.assert_allclose(plan_in_vehicle_axes(plan,lidar,'rfu').forward_left(),[[10,-1]])
    np.testing.assert_allclose(plan_in_vehicle_axes(plan,camera,'opencv').forward_left(),[[10,-1]])
