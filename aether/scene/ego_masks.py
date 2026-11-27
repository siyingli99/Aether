"""Portable self-vehicle masks shared by camera training and road sampling."""
from __future__ import annotations

import hashlib
from pathlib import Path
import numpy as np
from PIL import Image
from ..paths import REPO_ROOT

MASK_ROOT = REPO_ROOT / 'third_party/drivestudio/data/ego_masks'


def mask_path(dataset: str, camera_index: int) -> Path:
    return MASK_ROOT / str(dataset).lower() / f'{int(camera_index)}.png'


def load_ego_mask(dataset: str, camera_index: int, size: tuple[int, int], *,
                  undistort: bool = False, intrinsics=None, distortions=None):
    """Boolean mask at (width, height), independent of the launch directory.

    Positive means self-vehicle pixels, never observed road. Match DriveStudio's
    bilinear-resize/positive-pixel convention including its conservative edge.
    """
    path = mask_path(dataset, camera_index)
    if not path.is_file():
        if str(dataset).lower() == 'pandaset' and int(camera_index) == 5:
            raise FileNotFoundError(f'Required PandaSet rear self-vehicle mask missing: {path}')
        return None
    values = np.asarray(Image.open(path).convert('L').resize(size,Image.Resampling.BILINEAR))
    if undistort:
        if intrinsics is None or distortions is None:
            raise ValueError('Undistorting an ego mask requires camera calibration')
        import cv2
        values = cv2.undistort(values,np.asarray(intrinsics),np.asarray(distortions))
    return values > 0


def restore_dataset_ego_masks(dataset) -> dict:
    """Install canonical masks after dataset construction; record exact inputs."""
    import torch
    audit = {}
    for key, camera in dataset.pixel_source.camera_data.items():
        kind = camera.dataset_name
        index = int(camera.cam_id)
        size = (int(camera.load_size[1]),int(camera.load_size[0]))
        calibration = {}
        if camera.undistort:
            calibration = {'intrinsics':camera.intrinsics[0].detach().cpu().numpy(),
                           'distortions':camera.distortions[0].detach().cpu().numpy()}
        mask = load_ego_mask(kind,index,size,undistort=camera.undistort,**calibration)
        camera.egocar_mask = None if mask is None else torch.from_numpy(mask.copy()).float().to(camera.images.device)
        path = mask_path(kind,index)
        audit[str(key)] = {'dataset':kind,'camera_index':index,'size':list(size),
                          'masked_pixels':int(mask.sum()) if mask is not None else 0,
                          'path':str(path) if path.is_file() else None,
                          'sha256':hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None}
    return audit
