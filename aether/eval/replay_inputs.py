"""Opt-in causal probe scheduling and immutable camera input realizations.

An input cache is a recorded realization, not a renderer quality measurement.
Read mode never fills missing frames or substitutes freshly rendered pixels.
"""
from __future__ import annotations

from dataclasses import asdict, is_dataclass
import hashlib
import json
from pathlib import Path

import numpy as np

from .provenance import atomic_json, identity, sha256, source_digest


def plain(value):
    if hasattr(value,'model_dump'):return plain(value.model_dump(mode='python'))
    if is_dataclass(value):return plain(asdict(value))
    if isinstance(value,dict):return {str(k):plain(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [plain(v) for v in value]
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,Path):return str(value)
    return value


def digest(value) -> str:
    return hashlib.sha256(json.dumps(plain(value),sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def rgb_digest(images) -> str:
    h=hashlib.sha256()
    for name,image in sorted(images.items()):
        image=np.asarray(image)
        if image.dtype!=np.uint8 or image.ndim!=3 or image.shape[-1]!=3:
            raise ValueError('Frozen photons require uint8 HxWx3 RGB')
        h.update(name.encode()+b'\0');h.update(str(image.shape).encode()+b'\0')
        h.update(np.ascontiguousarray(image).tobytes())
    return h.hexdigest()


def call_planner(step: int, history_steps: int, history_mode: str) -> bool:
    if history_steps<0 or history_mode not in ('cold','warm'):raise ValueError('Invalid history policy')
    return history_mode=='warm' or step>=history_steps


def detection_offset(history_steps: int, history_mode: str) -> int:
    call_planner(0,history_steps,history_mode)
    return history_steps if history_mode=='warm' else 0


def cache_contract(env,scenario,*,source,cameras,sensor_contract,total_steps,dt,lateral,yaw):
    files=[env.bundle.root/name for name in ('scene.yaml','rig.yaml','log.npz','actors.npz')]
    files += [env.bundle.checkpoint,env.bundle.checkpoint.parent/'config.yaml']
    return plain(dict(version='replay-rgb-v1',source_revision=source_digest(),
        source=source,cameras=list(cameras),sensor_contract=sensor_contract,
        total_steps=total_steps,dt=dt,lateral=lateral,yaw=yaw,scenario=plain(scenario),
        bundle=str(env.bundle.root),files=[identity(p) for p in files if p.is_file()]))


def frame_context(env,info,cameras,camera_poses,input_frame,source):
    from ..paths import resolve
    poses={c:(env.camera_pose(c) if camera_poses is None else camera_poses[c]) for c in cameras}
    raw=[]
    if source=='real':
        root=resolve(env.bundle.manifest['processed'])/'images'
        raw=[identity(root/f'{input_frame:03d}_{env.cameras[c].index}.jpg') for c in cameras]
        if any('sha256' not in item for item in raw):raise FileNotFoundError('Recorded photon source missing')
    return plain(dict(time=env.time,step=env.step_index,frame=env.frame,input_frame=input_frame,
        info=info,poses=poses,K={c:env.cameras[c].K for c in cameras},
        size={c:[env.cameras[c].width,env.cameras[c].height] for c in cameras},
        actor_overrides=list(env.traffic.render_overrides()),
        pedestrian_vehicles=list(env.pedestrians.vehicle_poses()),
        pedestrian_poses=list(env.pedestrians.render_poses()),recorded_images=raw))


class FrozenRGB:
    def __init__(self,path:Path,contract:dict,mode:str):
        self.path=Path(path);self.mode=mode;self.contract=plain(contract)
        if mode=='record':
            self.path.mkdir(parents=True,exist_ok=False)
            self.manifest=dict(complete=False,contract=self.contract,contract_sha256=digest(contract),frames=[])
            atomic_json(self.path/'manifest.json',self.manifest)
        elif mode=='read':
            self.manifest=json.loads((self.path/'manifest.json').read_text())
            if not self.manifest.get('complete'):raise ValueError('Incomplete frozen photon cache; preserve it and use a new evidence namespace')
            if self.manifest.get('contract')!=self.contract or self.manifest.get('contract_sha256')!=digest(contract):
                raise ValueError('Frozen photon input/code/calibration contract drift')
            if len(self.manifest['frames'])!=contract['total_steps']:raise ValueError('Frozen photon frame count mismatch')
        else:raise ValueError('Cache mode must be record or read')
        self.next_step=0

    def get(self,step:int,context:dict,produce):
        if step!=self.next_step or step>=self.contract['total_steps']:raise ValueError('Photon frames must be consumed once in causal order')
        filename=f'frame_{step:04d}.npz';path=self.path/filename
        context_hash=digest(context)
        if self.mode=='record':
            images=produce()
            if sorted(images)!=sorted(self.contract['cameras']):raise ValueError('Frozen photon camera set mismatch')
            rgb_hash=rgb_digest(images)
            np.savez_compressed(path,**images)
            entry=dict(step=step,file=filename,context_sha256=context_hash,sha256=sha256(path),rgb_sha256=rgb_hash)
            self.manifest['frames'].append(entry)
            atomic_json(self.path/'manifest.json',self.manifest)
        else:
            entry=self.manifest['frames'][step]
            if entry['step']!=step or entry['file']!=filename or entry['context_sha256']!=context_hash:
                raise ValueError('Frozen photon world/pose/actor/source identity drift')
            if sha256(path)!=entry['sha256']:raise ValueError('Frozen photon payload hash mismatch')
            with np.load(path,allow_pickle=False) as data:images={k:data[k].copy() for k in data.files}
            if sorted(images)!=sorted(self.contract['cameras']) or rgb_digest(images)!=entry['rgb_sha256']:
                raise ValueError('Frozen photon array identity mismatch')
        self.next_step+=1
        return images,entry

    def finish(self):
        if self.next_step!=self.contract['total_steps']:raise ValueError('Incomplete photon traversal')
        if self.mode=='record':
            self.manifest['complete']=True
            atomic_json(self.path/'manifest.json',self.manifest)
        return identity(self.path/'manifest.json')
