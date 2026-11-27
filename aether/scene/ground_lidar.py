"""Ground support rendered by the shared learned LiDAR, without GT road labels."""
import numpy as np


def rendered_lidar_road_points(renderer,bundle,calibration,sidecar,stride=4):
    import torch
    from ..render.lidar_v2_closed_loop import ClosedLoopLidarV2
    sensor=ClosedLoopLidarV2(renderer,sidecar,device=renderer.device)
    up_scene=np.asarray(bundle.frame.scene_from_road)[:,2];chunks=[]
    for frame in range(0,min(renderer.num_frames,len(bundle.log.anchor)),stride):
        pose=calibration.lidar_pose(frame)
        grid=sensor.render_grid(pose,frame)
        r,az,el=grid['range'],grid['azimuth'],grid['elevation']
        up=torch.as_tensor(pose[:3,:3].T@up_scene,device=r.device,dtype=r.dtype)
        keep=(torch.sigmoid(grid['raydrop_logit'])<.5)&(grid['alpha']>.5)&(r>2.5)&(r<60.)
        keep&=torch.abs(grid['normal']@up)>=.85
        points=torch.stack([r*torch.cos(el)*torch.cos(az),r*torch.cos(el)*torch.sin(az),r*torch.sin(el)],-1)[keep]
        points=points.detach().cpu().numpy()
        if not np.isfinite(points).all():raise FloatingPointError('Non-finite learned LiDAR ground support')
        chunks.append(points@pose[:3,:3].T+pose[:3,3])
    return np.concatenate(chunks) if chunks else np.zeros((0,3))
