"""Acceptance checks for actual episode artifacts, independent of exit codes."""
import json
import math
import numpy as np
from pathlib import Path


def validate_episode(directory, agent=None, source_sha256=None):
    d = Path(directory)
    errors = []
    try:
        meta = json.loads((d / 'run.json').read_text())
        completion=json.loads((d/'completion.json').read_text())
        metrics = json.loads((d / 'metrics.json').read_text())
        steps = [json.loads(x) for x in (d / 'logs/steps.jsonl').read_text().splitlines() if x]
    except (OSError, ValueError) as e:
        return {'valid': False, 'errors': [str(e)]}
    n = meta.get('steps', 0)
    if not meta.get('finished') or n < 1 or len(steps) != n:
        errors.append(f'Incomplete episode: steps={n}, log_rows={len(steps)}')
    if meta.get('terminated_by') not in ('time_limit','vehicle_collision','static_collision','off_road','off_scene'):
        errors.append(f'Unexpected termination: {meta.get("terminated_by")}')
    for key in ('score','nc','dac','ttc','comfort','ep','rc','duration_s'):
        v = metrics.get(key)
        if not isinstance(v, (int,float)) or not math.isfinite(v):
            errors.append(f'Non-finite/missing metric {key}: {v}')
    if meta.get('refine_failures', 0):
        errors.append('Refiner failures')
    provenance = meta.get('provenance', {})
    if completion.get('complete') is not True or completion.get('source_sha256')!=provenance.get('source_sha256'):
        errors.append('Missing/invalid final completion after process cleanup')
    if source_sha256 and provenance.get('source_sha256') != source_sha256:
        errors.append('Code fingerprint does not match the requested experiment')
    for i, row in enumerate(steps):
        observation = row.get('observation', {})
        if observation.get('step') != i or row.get('step') != i + 1:
            errors.append(f'Unaligned observation/transition at row {i}')
            break
        if not observation.get('lidar_origin_fl') or 'gt_agents' not in observation:
            errors.append(f'Missing perception ground truth at row {i}')
            break
        values=[*observation.get('ego_rear_axle',[]),observation.get('route_lateral'),observation.get('route_heading')]
        if len(values)!=5 or not all(isinstance(x,(int,float)) and math.isfinite(x) for x in values):
            errors.append(f'Non-finite/missing input pose at row {i}');break
        if not np.isfinite(np.asarray(observation['gt_agents'],dtype=float)).all():
            errors.append(f'Non-finite perception ground truth at row {i}');break
    agent = agent or str(meta.get('agent'))
    if agent in ('uniad', 'vad'):
        dets = {int(p.stem.split('_')[1]) for p in (d / 'agent').glob('*/det_*.npz')}
        if dets != set(range(n)):
            errors.append(f'Detection indices incomplete: {len(dets)} for {n} steps')
        for path in (d/'agent').glob('*/det_*.npz'):
            try:
                with np.load(path) as z:
                    if not all(np.isfinite(z[key]).all() for key in ('center','scores','labels')):
                        errors.append(f'Non-finite detections: {path.name}');break
            except (OSError,ValueError,KeyError) as e:
                errors.append(f'Invalid detection artifact {path}: {e}');break
    if agent in ('ltf','gaussianfusion'):
        required = meta.get('scenario', {}).get('lidar', {}).get('required_source', 'auto')
        if meta.get('lidar') is None or (required != 'auto' and meta.get('lidar') != required):
            errors.append(f'Unexpected LiDAR source: {meta.get("lidar")} (required {required})')
    return {'valid': not errors, 'errors': errors, 'steps': n, 'metrics': metrics,
            'scene_role': provenance.get('scene_role', 'unknown'), 'run': str(d)}


def latest_valid(directory, agent=None, source_sha256=None):
    for path in sorted(Path(directory).glob('*/metrics.json'), reverse=True):
        result = validate_episode(path.parent, agent, source_sha256)
        if result['valid']:
            return result
    return None
