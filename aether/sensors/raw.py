"""Explicit binary schemas for the locally preprocessed driving datasets."""
from pathlib import Path
import numpy as np


def read_lidar_points(path, dataset, only_360=False):
    columns={'nuscenes':4,'pandaset':5,'nuplan':6}[dataset.lower()]
    raw=np.fromfile(Path(path),dtype=np.float32)
    if raw.size%columns: raise ValueError(f'{path}: invalid {dataset} binary LiDAR schema')
    points=raw.reshape(-1,columns)
    if dataset.lower()=='pandaset' and only_360: points=points[points[:,4]==0]
    return points
