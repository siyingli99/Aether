"""E8 pose/plan jitter and inserted-vehicle footprint clearance against LiDAR ground."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from .provenance import atomic_json,physical_scene_id,scene_role


def contact_gaps(points, scene_from_run_road, reference_road_from_scene, centers, ground,
                 max_distance=.75):
    """Signed vertical gaps after converting both inputs to one road frame."""
    transform=np.asarray(reference_road_from_scene) @ np.asarray(scene_from_run_road)
    points=np.asarray(points,dtype=float).reshape(-1,3)
    points=points@transform[:3,:3].T+transform[:3,3]
    dist,index=cKDTree(centers).query(points[:,:2])
    keep=dist<max_distance
    return points[keep,2]-np.asarray(ground)[index[keep]]


def evaluate(run, ground_root):
    meta=json.loads((run/'run.json').read_text()); scene=Path(meta['scene']).name
    rows=[json.loads(x) for x in (run/'logs/steps.jsonl').read_text().splitlines() if x]
    obs=[r['observation'] for r in rows]
    pitchroll=np.array([[o['body_pitch'],o['body_roll']] for o in obs])
    focal=float(np.median(list(meta['camera_focal_px'].values())))
    jitter=focal*np.linalg.norm(np.diff(pitchroll,axis=0),axis=1) if len(obs)>1 else np.array([])
    plan_changes=[]
    for first,second in zip(rows,rows[1:]):
        predictions=[]
        for row in (first,second):
            o=row['observation']; xy=np.asarray(row['plan_rear_axle']); dt=row.get('plan_dt',.5)
            if xy.ndim!=2 or len(xy)<3: break
            horizon=1.0+(second['observation']['time']-first['observation']['time'] if row is first else 0.0)
            if horizon>len(xy)*dt: break
            p=np.array([np.interp(horizon,np.arange(1,len(xy)+1)*dt,xy[:,k]) for k in (0,1)])
            x,y,yaw=o['ego_rear_axle']; c,s=np.cos(yaw),np.sin(yaw)
            predictions.append(np.array([x+c*p[0]-s*p[1],y+s*p[0]+c*p[1]]))
        if len(predictions)==2: plan_changes.append(float(np.linalg.norm(predictions[1]-predictions[0])))
    gaps=[]
    clearance_status='no_reference'
    reference=Path(ground_root)/f'{scene}.npz'
    if reference.is_file():
        with np.load(reference) as z:
            if 'road_from_scene' not in z or 'scene_from_road' not in meta:
                clearance_status='unverified_legacy_coordinate_frames'
            else:
                clearance_status='aligned_reference_frames'
                for o in obs:
                    p=np.asarray(o.get('inserted_vehicle_footprint_contacts',[])).reshape(-1,3)
                    if len(p):
                        gaps.extend(contact_gaps(p,meta['scene_from_road'],z['road_from_scene'],
                                                 z['centers'],z['gt']).tolist())
    report={'scene':scene,'run':str(run),'steps':len(rows),
            'physical_scene':physical_scene_id(scene),'scene_role':scene_role(scene),
            'camera_rotational_jitter_px_per_frame':float(jitter.mean()) if len(jitter) else None,
            'camera_jitter_definition':'focal length times frame-to-frame body pitch/roll change; rotational camera-motion proxy, excludes translational scene flow',
            'aligned_plan_jitter_m':float(np.mean(plan_changes)) if plan_changes else None,
            'plan_jitter_definition':'difference between consecutive world-frame predictions at the same 1 s future timestamp',
            'inserted_footprint_clearance_mae_cm':float(np.mean(np.abs(gaps))*100) if gaps else None,
            'clearance_samples':len(gaps),'clearance_coordinate_status':clearance_status,
            'clearance_definition':'bottom footprint contact proxy against accumulated LiDAR ground reference, transformed into the same explicit road frame; not semantic wheel keypoint annotation'}
    atomic_json(run/'attitude_metrics.json',report)
    return report


def main():
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,required=True)
    p.add_argument('--ground-root',type=Path,required=True); p.add_argument('--out',type=Path,required=True)
    a=p.parse_args(); reports=[evaluate(f.parent,a.ground_root) for exp in sorted(a.root.glob('e8_pose_*'))
                              for f in sorted(exp.rglob('metrics.json')) if (f.parent/'run.json').is_file()]
    atomic_json(a.out,{'complete':len(reports)==316,'expected_episodes':316,'episodes':len(reports),
                      'independent_physical_scenes':len({r['physical_scene'] for r in reports}),
                      'primary_reports':[r for r in reports if r['scene_role']!='reconstruction_variant'],'reports':reports})
    if len(reports)!=316:raise SystemExit('Incomplete E8 pose matrix')


if __name__=='__main__': main()
