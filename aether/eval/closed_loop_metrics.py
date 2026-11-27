"""Timestamp-aligned closed-loop BEV AP, held-out trust calibration and coverage.

This is a two-class reconstruction-actor proxy, NOT official nuScenes mAP.
Full-episode outcomes always remain the primary result. Trusted-only episode
scores are diagnostic and retain the denominator and excluded collision count.
"""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import numpy as np

from .artifacts import validate_episode
from .probe_metrics import detection
from .provenance import atomic_json, protocol, sha256

EDGES = [0.0,0.5,1.0,2.0,3.0,float('inf')]
HEADINGS = [0,5,10,20,45,180.0001]


def clean(value):
    if isinstance(value,dict): return {k:clean(v) for k,v in value.items()}
    if isinstance(value,list): return [clean(v) for v in value]
    if isinstance(value,(float,np.floating)): return float(value) if math.isfinite(value) else None
    if isinstance(value,np.integer): return int(value)
    return value


def condition(meta):
    ref = meta['scenario']['refine']
    return 'off' if not ref['enabled'] else ('released' if ref['model']=='nvidia/difix' else 'ft')


def frames(run, need_detection=True):
    run = Path(run)
    meta = json.loads((run/'run.json').read_text())
    rows = [json.loads(x) for x in (run/'logs/steps.jsonl').read_text().splitlines() if x]
    det_paths = {int(p.stem.split('_')[1]):p for p in (run/'agent').glob('*/det_*.npz')}
    for row in rows:
        o = row.get('observation')
        if o is None or o['step'] != row['step']-1:
            raise ValueError(f'{run}: missing/misaligned pre-action observation')
        k = o['step']
        if need_detection and k not in det_paths:
            raise ValueError(f'{run}: missing detection {k}')
        g = np.asarray(o['gt_agents'],dtype=float).reshape(-1,6)
        g7 = np.column_stack([g[:,:5],np.full(len(g),1.5),g[:,5]])
        p = {'ego':np.asarray([o['ego_rear_axle']]),'lidar_origin':np.asarray(o['lidar_origin_fl']),
             'agents':[g7],'t':np.asarray([o['time']]),'dets':{}}
        if k in det_paths:
            with np.load(det_paths[k]) as z:
                p['dets'][0] = {key:z[key] for key in ('center','scores','labels')}
        yield {'scene':Path(meta['scene']).name,'agent':meta['agent'],'refine':condition(meta),
               'offset':abs(o['route_lateral']),'heading_deg':abs(math.degrees(o['route_heading'])),
               'step':k,'time':o['time'],'probe':p}


def measure(items):
    return clean(detection([x['probe'] for x in items],'rf')) if items else {'mAP':None,'frames':0}


def calibrate(root, output):
    cfg = protocol()
    grouped = defaultdict(list)
    runs = []
    for exp in sorted(Path(root).glob('e4_*')):
        batches = list((exp/'batches').glob('*.json'))
        if not batches or any(not json.loads(p.read_text()).get('complete') for p in batches):
            raise RuntimeError(f'Cannot freeze trust on incomplete E4 matrix: {exp}')
        for path in sorted(exp.glob('*/*/*/*/metrics.json')):
            run = path.parent
            if not validate_episode(run)['valid']:
                raise RuntimeError(f'Cannot calibrate on invalid episode: {run}')
            items = list(frames(run))
            if items:
                grouped[(items[0]['agent'],items[0]['refine'])].extend(items)
                runs.append(str(run))
    if not grouped: raise RuntimeError('No complete closed-loop E4 data')
    result = {'protocol':cfg['version'],'metric':'two-class BEV center-distance AP (not official nuScenes mAP)',
              'interpretation':'Relative AP-retention region inside this simulator; compare the zero-offset sim/real gap in E3 separately. Not a calibration of real-world safety.',
              'convention':'rf','calibration_runs':runs,'regions':{},'curves':[]}
    for (agent,ref), data in sorted(grouped.items()):
        eligible = [x for x in data if x['heading_deg']<=cfg['trust_heading_max_deg']]
        curve = []
        for lo,hi in zip(EDGES,EDGES[1:]):
            xs = [x for x in eligible if lo<=x['offset']<hi]
            curve.append({'lower_m':lo,'upper_m':hi if math.isfinite(hi) else None,
                          'scenes':len({x['scene'] for x in xs}),**measure(xs)})
        base = curve[0]['mAP']
        threshold = base*cfg['trust_fraction'] if base is not None and base>0 else None
        limit = 0.0
        for point in curve:
            supported = point['frames']>=cfg['trust_min_frames_per_bin'] and point['scenes']>=cfg['trust_min_scenes_per_bin']
            if not supported or threshold is None or point['mAP'] is None or point['mAP']<threshold:
                break
            # Do not extrapolate an open-ended >3 m bin into an unbounded region.
            if point['upper_m'] is not None: limit=point['upper_m']
        headings=[]
        for lo,hi in zip(HEADINGS,HEADINGS[1:]):
            xs=[x for x in data if lo<=x['heading_deg']<hi]
            headings.append({'lower_deg':lo,'upper_deg':min(hi,180),**measure(xs)})
        result['regions'][f'{agent}/{ref}']={'max_lateral_m':limit,'max_heading_deg':cfg['trust_heading_max_deg'],
                                           'baseline_ap':base,'threshold_ap':threshold,'supported':limit>0}
        result['curves'].append({'agent':agent,'refine':ref,'lateral':curve,'heading':headings})
    atomic_json(Path(output),clean(result))
    print(json.dumps(result['regions'],ensure_ascii=False))


def annotate(root, model):
    trust=json.loads(Path(model).read_text()); digest=sha256(Path(model)); count=0
    for path in sorted(Path(root).rglob('metrics.json')):
        run=path.parent
        if 'verification' in run.relative_to(Path(root)).parts:continue
        if not (run/'run.json').is_file(): continue
        meta=json.loads((run/'run.json').read_text())
        if not meta.get('finished'): continue
        agent=meta['agent']; reference=agent if agent in ('uniad','vad') else None
        key=f'{reference}/{condition(meta)}' if reference else None
        applicable=reference is not None and Path(meta['scene']).name.startswith('nuscenes-')
        region=trust['regions'].get(key) if applicable else None
        observations=list(frames(run,need_detection=agent in ('uniad','vad')))
        marks=[{'step':x['step'],'time':x['time'],'lateral_m':x['offset'],'heading_deg':x['heading_deg'],
                'trusted':bool(region and region['supported'] and x['offset']<region['max_lateral_m']
                               and x['heading_deg']<=region['max_heading_deg']) if applicable else None} for x in observations]
        fraction=(sum(x['trusted'] for x in marks)/len(marks) if marks else 0.0) if applicable else None
        all_trusted=bool(marks) and all(x['trusted'] for x in marks)
        report={'calibration_sha256':digest,'reference':key,'proxy_reference':False,
                'calibration_applicable':applicable,
                'calibration_scope_note':'Planner-specific nuScenes relative AP support only; other planners/sensors and datasets are uncalibrated',
                'calibration_status':'relative_ap_support' if applicable else 'uncalibrated',
                'trusted_fraction':fraction,'fully_trusted_episode':all_trusted,'steps':marks,
                'trusted_episode_metrics':json.loads(path.read_text()) if all_trusted else None,
                'interpretation':'Diagnostic subset only. Always retain all-episode scores/collisions and coverage.'}
        atomic_json(run/'trust.json',report); count+=1
    print(f'Annotated {count} episodes with frozen trust model {digest}')
    atomic_json(Path(root)/'trust_annotation.json',{'complete':count>0,'episodes':count,'calibration_sha256':digest})


def main():
    p=argparse.ArgumentParser(); p.add_argument('mode',choices=['calibrate','annotate'])
    p.add_argument('--root',type=Path,required=True); p.add_argument('--model',type=Path,required=True)
    a=p.parse_args()
    if a.mode=='calibrate': calibrate(a.root,a.model)
    else: annotate(a.root,a.model)


if __name__=='__main__': main()
