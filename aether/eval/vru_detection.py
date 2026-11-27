"""E6 visible-input detection proxy, using explicit inserted actor identities."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
from .probe_metrics import VEHICLE,PEDESTRIAN,det_in_sensor
from .provenance import atomic_json


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();groups=defaultdict(lambda:{'detected':0,'targets':0,'scenes':set()})
    summaries=list((a.root/'e6').glob('*/*/*/summary.json'))
    if len(summaries)!=80 or any(not json.loads(f.read_text()).get('complete') for f in summaries):
        raise RuntimeError('E6 boundary matrix incomplete')
    for summary in summaries:
        agent=summary.parent.parent.parent.name
        if agent not in ('uniad','vad'):continue
        config=json.loads(summary.read_text());initial=config['expected_initial_values']
        members=json.loads((summary.parent/'members.json').read_text())
        kind=summary.parent.name
        for member in members:
            if member['value'] not in initial:continue
            run=Path(member['run']);meta=json.loads((run/'run.json').read_text())
            started=[v['started_at'] for v in meta.get('vru_triggers',[]) if v['started_at'] is not None]
            if not started:continue
            for line in (run/'logs/steps.jsonl').read_text().splitlines():
                row=json.loads(line);o=row['observation']
                if o['time']<min(started):continue
                path=run/'agent'/agent/f'det_{o["step"]:04d}.npz'
                with np.load(path) as z:det={k:z[k] for k in ('center','scores','labels')}
                xy=det_in_sensor(det,'rf');g=np.asarray(o['gt_agents'],float).reshape(-1,6)
                x,y,yaw=o['ego_rear_axle'];f0,l0=o['lidar_origin_fl'];c,s=np.cos(yaw),np.sin(yaw)
                for i,target in enumerate(g):
                    dx,dy=target[0]-x,target[1]-y
                    center=np.array([c*dx+s*dy-f0,-s*dx+c*dy-l0])
                    if np.linalg.norm(center)>50:continue
                    inserted=o['gt_agent_sources'][i]=='inserted_vru'
                    if not inserted and int(target[-1])!=1:continue
                    labels=PEDESTRIAN if int(target[-1])==1 else VEHICLE
                    mask=np.isin(det['labels'],list(labels))&(det['scores']>=.1)
                    hit=bool(mask.any() and np.linalg.norm(xy[mask]-center,axis=1).min()<=2.0)
                    key=f'{agent}/{kind if inserted else "recorded_rendered_pedestrian"}'
                    groups[key]['detected']+=int(hit);groups[key]['targets']+=1
                    groups[key]['scenes'].add(summary.parent.parent.name)
    output=[]
    for key,data in sorted(groups.items()):
        output.append({'group':key,'detected_actor_frames':data['detected'],'actor_frames':data['targets'],
                       'detection_fraction':data['detected']/data['targets'] if data['targets'] else None,'scenes':sorted(data['scenes'])})
    atomic_json(a.out,{'complete':True,'score_threshold':.1,'bev_match_radius_m':2.,'range_m':50,
                'sampling':'Only initial common TTC grid, after hazard triggers; adaptive search samples excluded',
                'reference_note':'Recorded pedestrians here are rendered logged actors. Real-sensor baseline is reported separately by E3.',
                'groups':output})


if __name__=='__main__':main()
