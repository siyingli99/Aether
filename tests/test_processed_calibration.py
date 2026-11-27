from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from aether.config import RenderConfig
from aether.scene.calibration import ProcessedCalibration
from aether.scene.rig import Camera, Rig
from aether.eval.probe_metrics import gt_in_sensor


def test_per_scene_scaling_and_common_sensor_reference(tmp_path):
    for name in ('extrinsics', 'intrinsics', 'images', 'lidar_pose', 'recon'):
        (tmp_path/name).mkdir()
    world0=np.eye(4); world0[:3,3]=[5, 9, 2]
    relative=np.eye(4); relative[:3,3]=[1, 0, 0]
    sensor=np.eye(4); sensor[:3,3]=[0, 1, 0]
    np.savetxt(tmp_path/'extrinsics/003_0.txt', world0)
    np.savetxt(tmp_path/'extrinsics/003_1.txt', world0@relative)
    np.savetxt(tmp_path/'lidar_pose/003.txt', world0@sensor)
    for idx in (0,1):
        np.savetxt(tmp_path/f'intrinsics/{idx}.txt', [600,500,410,220,0,0,0,0,0])
        Image.new('RGB', (800,400)).save(tmp_path/f'images/003_{idx}.jpg')
    (tmp_path/'recon/config.yaml').write_text('data:\n  start_timestep: 3\n')
    cameras={str(i):Camera(str(i),i,400,100,np.eye(3),np.eye(4)) for i in (0,1)}
    bundle=SimpleNamespace(dataset='nuscenes', manifest={'processed':str(tmp_path)},
                           checkpoint=tmp_path/'recon/checkpoint.pth',rig=Rig(cameras),
                           anchor_mount=np.eye(4),log=SimpleNamespace(anchor=np.array([np.eye(4)])))
    calib=ProcessedCalibration(bundle)
    np.testing.assert_allclose(calib.camera_intrinsics('1'), [[300,0,205],[0,125,55],[0,0,1]])
    np.testing.assert_allclose(calib.camera_pose('1',0),relative)
    np.testing.assert_allclose(calib.lidar_pose(0),sensor)
    rig=calib.calibrated_rig()
    np.testing.assert_allclose(np.linalg.inv(rig.cameras['1'].mount)@rig.lidar_mount(),
                               np.linalg.inv(relative)@sensor)
    # Loading actual calibration must never alter the template or old bundle.
    np.testing.assert_array_equal(bundle.rig.cameras['1'].K,np.eye(3))
    assert RenderConfig().sensor_calibration=='legacy'


def test_explicit_sensor_pose_used_for_gt_without_changing_old_proxy():
    p={'ego':np.array([[0,0,0]]), 'lidar_origin':np.array([1,0]),
       'agents':np.array([[[5,2,0,4,2,1.5,0]]])}
    old,_=gt_in_sensor(p,0)
    np.testing.assert_allclose(old,[[4,2]])
    p['lidar_pose_road']=np.array([[2,1,np.pi/2]])
    actual,_=gt_in_sensor(p,0)
    np.testing.assert_allclose(actual,[[1,-3]],atol=1e-12)


def test_nuplan_static_camera_mounts_follow_actual_ego_and_start_offset(tmp_path):
    for name in ('extrinsics','intrinsics','images','ego_pose','recon'):
        (tmp_path/name).mkdir()
    origin=np.eye(4);origin[:3,3]=[11.,20.,3.]
    motion=np.eye(4);motion[:3,3]=[2.,1.,.1]
    mount=np.eye(4);mount[:3,3]=[1.5,.3,1.6]
    np.savetxt(tmp_path/'ego_pose/003.txt',origin)
    np.savetxt(tmp_path/'ego_pose/004.txt',origin@motion)
    np.savetxt(tmp_path/'extrinsics/0.txt',mount)
    np.savetxt(tmp_path/'intrinsics/0.txt',[600.,610.,420.,210.,-.3,.1,0,0,0])
    Image.new('RGB',(800,400)).save(tmp_path/'images/003_0.jpg')
    (tmp_path/'recon/config.yaml').write_text('data:\n  start_timestep: 3\n  pixel_source:\n    undistort: true\n')
    bundle=SimpleNamespace(dataset='nuplan',manifest={'processed':str(tmp_path)},
        checkpoint=tmp_path/'recon/checkpoint.pth',rig=Rig({'front':Camera('front',0,400,200,np.eye(3),np.eye(4))}),
        anchor_mount=np.eye(4),log=SimpleNamespace(anchor=np.array([np.eye(4)])))
    calibration=ProcessedCalibration(bundle)
    np.testing.assert_allclose(calibration.camera_pose('front',1),motion@mount)
    np.testing.assert_allclose(calibration.lidar_pose(1),motion)
    np.testing.assert_allclose(calibration.camera_intrinsics('front'),[[300.,0,210.],[0,305.,105.],[0,0,1.]])
    np.testing.assert_allclose(calibration.calibrated_rig().lidar_mount(),np.eye(4))
    assert calibration.describe()['reconstruction_undistort'] is True
