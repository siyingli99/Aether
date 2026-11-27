"""Dataset calibration in the reconstruction frame, without modifying bundles.

Matches the original DriveStudio nuScenes/PandaSet/nuPlan loaders. Calibration is input
metadata, never inferred from detector scores or held-out sensor measurements.
"""
from dataclasses import replace
from pathlib import Path

import numpy as np
import yaml

from ..paths import resolve
from .rig import Rig


class ProcessedCalibration:
    def __init__(self, bundle):
        if bundle.dataset not in ('nuscenes', 'pandaset','nuplan'):
            raise ValueError('Processed calibration supports nuScenes/PandaSet/nuPlan physical rigs')
        self.bundle = bundle
        self.root = resolve(bundle.manifest['processed'])
        config = yaml.safe_load((bundle.checkpoint.parent / 'config.yaml').read_text())
        self.start = int(config['data'].get('start_timestep', 0) or 0)
        self.reconstruction_undistort=bool(config['data'].get('pixel_source',{}).get('undistort',False))
        origin = (self.root / 'extrinsics' / f'{self.start:03d}_0.txt' if bundle.dataset == 'nuscenes'
                  else self.root / 'ego_pose' / f'{self.start:03d}.txt')
        self.scene_from_world = np.linalg.inv(np.loadtxt(origin))
        self._intrinsics = {}

    def camera_pose(self, name, frame):
        cam = self.bundle.rig.cameras[name]
        if self.bundle.dataset=='nuplan':
            # NuPlan stores static camera-to-ego transforms; DriveStudio's
            # OPENCV2DATASET is identity, unlike per-frame nuScenes/PandaSet.
            ego=np.loadtxt(self.root/'ego_pose'/f'{frame+self.start:03d}.txt')
            return self.scene_from_world@ego@np.loadtxt(self.root/'extrinsics'/f'{cam.index}.txt')
        return self.scene_from_world @ np.loadtxt(self.root / 'extrinsics' / f'{frame+self.start:03d}_{cam.index}.txt')

    def camera_intrinsics(self, name):
        from PIL import Image
        if name not in self._intrinsics:
            cam = self.bundle.rig.cameras[name]
            raw = np.loadtxt(self.root / 'intrinsics' / f'{cam.index}.txt').ravel()
            with Image.open(self.root / 'images' / f'{self.start:03d}_{cam.index}.jpg') as im:
                width, height = im.size
            sx, sy = cam.width / width, cam.height / height
            K = np.array([[raw[0]*sx, 0, raw[2]*sx], [0, raw[1]*sy, raw[3]*sy], [0, 0, 1.]])
            if not np.isfinite(K).all() or min(K[0, 0], K[1, 1]) <= 0:
                raise ValueError(f'Invalid processed camera intrinsics: {name}')
            self._intrinsics[name] = K
        return self._intrinsics[name].copy()

    def lidar_pose(self, frame):
        index = frame + self.start
        if self.bundle.dataset == 'nuscenes':
            return self.scene_from_world @ np.loadtxt(self.root / 'lidar_pose' / f'{index:03d}.txt')
        if self.bundle.dataset=='nuplan':
            # Processed merged point clouds are already in the ego frame.
            return self.scene_from_world@np.loadtxt(self.root/'ego_pose'/f'{index:03d}.txt')
        # The v3 GT conversion stores the corrected physical sensor pose already
        # normalized to the same PandaSet first-ego frame as reconstruction.
        with np.load(self.root / 'lidar_gt' / f'{index:03d}.npz') as data:
            world_from_ego0 = np.loadtxt(self.root / 'ego_pose' / '000.txt')
            return self.scene_from_world @ world_from_ego0 @ np.asarray(data['pose'], dtype=np.float64)

    def real_image(self,name,frame):
        """Recorded RGB in the same lens convention as this reconstruction.

        Preserve historical BICUBIC targets for unrectified fits. Rectified fits
        use DriveStudio's BILINEAR resize then OpenCV undistortion, including the
        same float32 calibration. Never compare a pinhole render with a distorted
        target merely because both files have the same frame/camera index.
        """
        from PIL import Image
        cam=self.bundle.rig.cameras[name]
        path=self.root/'images'/f'{frame+self.start:03d}_{cam.index}.jpg'
        with Image.open(path) as image:
            resized=image.convert('RGB').resize((cam.width,cam.height),
                Image.Resampling.BILINEAR if self.reconstruction_undistort else Image.Resampling.BICUBIC)
            rgb=np.asarray(resized)
        if self.reconstruction_undistort:
            import cv2
            raw=np.loadtxt(self.root/'intrinsics'/f'{cam.index}.txt').ravel()
            if len(raw)<9:
                raise ValueError('Rectified image target requires the reconstruction distortion coefficients')
            rgb=cv2.undistort(rgb,self.camera_intrinsics(name).astype(np.float32),raw[4:9].astype(np.float32))
        return rgb

    def calibrated_rig(self):
        # Preserve the bundle's vehicle-origin convention; recover all sensors
        # from the same reference, rather than borrowing another scene's rig.
        vehicle_from_scene0 = self.bundle.anchor_mount @ np.linalg.inv(self.bundle.log.anchor[0])
        cameras = {name: replace(cam, K=self.camera_intrinsics(name),
                                 mount=vehicle_from_scene0 @ self.camera_pose(name, 0))
                   for name, cam in self.bundle.rig.cameras.items()}
        return Rig(cameras, {'LIDAR_TOP': vehicle_from_scene0 @ self.lidar_pose(0)})

    def describe(self):
        return dict(dataset=self.bundle.dataset, processed=str(self.root), start_timestep=self.start,
                    camera_model='native pinhole K scaled to delivered image size',
                    reconstruction_undistort=self.reconstruction_undistort,
                    real_image_sampling=('BILINEAR then calibrated undistortion' if self.reconstruction_undistort else 'historical BICUBIC resize'),
                    distortion_note=('Native Brown-Conrady coefficients are not a runtime image warp; raw-distorted reconstructions still require a new rectified fit.'
                                     if self.bundle.dataset=='nuplan' else 'Matches dataset reconstruction calibration'),
                    pose_reference='DriveStudio dataset loader normalization; no calibration fitting')
