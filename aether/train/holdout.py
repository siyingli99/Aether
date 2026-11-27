"""Remove held-out sensor samples before reconstruction initialization."""
from __future__ import annotations

import torch


def select_lidar_rays(source, mask):
    """Keep aligned ray arrays together, preserving the full pose/time lookup.

    The lookup must retain held-out timestamp slots: DriveStudio's projection
    maps a timestamp to its original frame index. Empty held-out scans must not
    become their nearest training scans and inherit held-out image colours.
    """
    count = len(source._timesteps)
    mask = torch.as_tensor(mask, device=source._timesteps.device, dtype=torch.bool)
    if mask.ndim != 1 or len(mask) != count or not bool(mask.any()):
        raise ValueError('Expected a nonempty, aligned LiDAR ray selection')
    metadata = {'lidar_to_worlds', '_unique_normalized_timestamps'}
    changed = []
    for name, value in list(vars(source).items()):
        if name.startswith('cached_'):
            setattr(source, name, None)
        elif (name not in metadata and isinstance(value, torch.Tensor)
              and value.ndim and value.shape[0] == count):
            setattr(source, name, value[mask.to(value.device)])
            changed.append(name)
    return sorted(changed)


def restrict_lidar_to_training(source, train_frames, heldout_frames):
    train = sorted(set(map(int, train_frames)))
    test = sorted(set(map(int, heldout_frames)))
    if not train or not test or set(train) & set(test):
        raise ValueError('Training and held-out frames must be nonempty and disjoint')
    before = len(source._timesteps)
    frames = torch.tensor(train, device=source._timesteps.device)
    fields = select_lidar_rays(source, torch.isin(source._timesteps, frames))
    retained = sorted(map(int, source._timesteps.unique().cpu().tolist()))
    if set(retained) & set(test) or not set(retained).issubset(train):
        raise RuntimeError('Held-out LiDAR survived initialization filtering')
    return {'policy': 'training_only_before_projection_aabb_and_initialization',
            'train_frames': train, 'heldout_frames': test,
            'initialization_frames': retained, 'rays_before': before,
            'training_rays_before_visibility': len(source._timesteps),
            'filtered_arrays': fields, 'heldout_rays_used': 0}
