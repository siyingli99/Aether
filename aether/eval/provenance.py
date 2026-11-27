"""Experiment provenance and explicit scene roles, without importing GPU code."""
from __future__ import annotations

import datetime as dt
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = ROOT / 'configs' / 'experiment_protocol.json'


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False))
    temp.replace(path)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def identity(path: str | Path | None) -> dict | None:
    if not path:
        return None
    p = Path(path).expanduser().resolve()
    if not p.is_file():
        return {'path': str(p), 'exists': False}
    stat = p.stat()
    cache_file = ROOT / 'outputs/provenance-cache.json'
    try:
        cache = json.loads(cache_file.read_text())
    except (OSError, ValueError):
        cache = {}
    key = f'{p}:{stat.st_size}:{stat.st_mtime_ns}'
    digest = cache.get(key)
    if digest is None:
        digest = sha256(p)
        cache[key] = digest
        atomic_json(cache_file, cache)
    return {'path': str(p), 'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns, 'sha256': digest}


def git_state(root: Path) -> dict:
    def git(*args):
        p = subprocess.run(['git', '-c', 'core.filemode=false', *args], cwd=root,
                           capture_output=True, timeout=20)
        return p.stdout if p.returncode == 0 else b''
    return {'root': str(root.resolve()), 'commit': git('rev-parse', 'HEAD').decode().strip() or None,
            'patch_sha256': hashlib.sha256(git('diff', 'HEAD', '--', '*.py', '*.sh', '*.yaml', '*.json')).hexdigest()}


def source_digest() -> str:
    h = hashlib.sha256()
    # Hash the versioned scientific checkout, not unrelated untracked legacy RL
    # backups. New experiment files must be staged/frozen before dispatch.
    try:
        listed=subprocess.check_output(['git','ls-files','-z','--','aether','scripts/agents',
            'configs/agents','configs/vehicles','configs/scenarios','configs/experiment_protocol.json'],
            cwd=ROOT,stderr=subprocess.DEVNULL)
    except (OSError,subprocess.CalledProcessError):      # not a git checkout
        listed=b'\0'.join(str(p.relative_to(ROOT)).encode() for d in ('aether','scripts/agents','configs')
                          for p in sorted((ROOT/d).rglob('*')) if p.is_file())
    for name in sorted(x.decode() for x in listed.split(b'\0') if x):
        p=ROOT/name
        if p.suffix in ('.py','.sh','.yaml','.json'):
            h.update(name.encode());h.update(p.read_bytes())
    return h.hexdigest()


def protocol() -> dict:
    selected = Path(os.environ.get('AETHER_PROTOCOL', str(PROTOCOL)))
    if 'AETHER_PROTOCOL' in os.environ and not selected.is_file():
        raise FileNotFoundError(f'Explicit experiment protocol is missing: {selected}')
    return json.loads(selected.read_text()) if selected.exists() else {'version': 'unversioned', 'scene_roles': {}}


def scene_role(scene: str) -> str:
    return protocol().get('scene_roles', {}).get(Path(scene).name, 'heldout')


def require_writable_series(path: str | Path) -> None:
    """Hook for frozen result series; nothing is frozen in a fresh checkout."""
    return None


def physical_scene_id(scene: str) -> str:
    name=Path(scene).name
    return protocol().get('physical_scene_ids',{}).get(name,name)


def planner_adapter_identity(agent):
    if agent is None:
        return None,None
    from ..agents.external import load_adapter
    try:
        spec=load_adapter(agent)
    except (FileNotFoundError,TypeError):
        return agent,None
    return spec.name,spec.source


def planner_weights(agent):
    agent,_=planner_adapter_identity(agent)
    paths={'uniad':[ROOT/'checkpoints/uniad_base_e2e.pth'],
           'vad':[ROOT.parent/'VAD_SIM/ckpts/VAD_base.pth'],
           'ltf':[ROOT.parent/'NAVSIM/ckpts/ltf_seed_0.ckpt'],
           'gaussianfusion':[Path(os.environ.get('GAUSSIANFUSION_CKPT',ROOT.parent/'GaussianFusion/pretrained/gaussianfusion_v299.ckpt')),
                             Path(os.environ.get('GAUSSIANFUSION_VOV_CKPT',ROOT.parent/'GaussianFusion/pretrained/dd3d_det_final.pth'))]}
    return [identity(p) for p in paths.get(agent,[])]


def executed_adapter_identity(agent):
    """Identify the selected entry, including opt-in adapters sharing a model name.

    The historical canonical-name source inventory alone cannot distinguish a
    custom inference entry from its unchanged upstream adapter.
    """
    if agent is None:return {'sources':[],'inference_mode':None}
    from ..agents.external import load_adapter,_expand
    from ..paths import AETHER_ROOT,EXTERNAL_ROOT
    try:spec=load_adapter(agent)
    except (FileNotFoundError,TypeError):return {'sources':[],'inference_mode':None}
    subs={'AETHER_ROOT':str(AETHER_ROOT),'AETHER_EXTERNAL':str(EXTERNAL_ROOT)}
    sources=[];seen=set()
    for token in [*spec.command,*spec.env.values()]:
        path=Path(_expand(token,subs))
        if path.suffix in ('.py','.sh') and path.is_file() and str(path.resolve()) not in seen:
            seen.add(str(path.resolve()));sources.append(identity(path))
    return {'sources':sources,'inference_mode':spec.env.get('AETHER_VAD_INFERENCE_MODE')}


def capture(scenario=None, checkpoint=None, agent=None) -> dict:
    result = {'recorded_at': dt.datetime.now(dt.timezone.utc).isoformat(),
              'protocol': protocol(), 'source_sha256': source_digest(), 'git': git_state(ROOT),
              'python': sys.executable, 'packages': {}}
    for name in ('torch', 'numpy', 'diffusers', 'transformers'):
        try:
            result['packages'][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    result['dependencies'] = {}
    result['planner_weights']=planner_weights(agent)
    canonical_agent,adapter_path=planner_adapter_identity(agent)
    result['planner_name']=canonical_agent
    result['adapter_config']=identity(adapter_path) if adapter_path else None
    result['executed_adapter']=executed_adapter_identity(agent)
    adapters={'uniad':[ROOT/'third_party/uniad_sim/tools/e2e.sh',ROOT/'third_party/uniad_sim/tools/closeloop/e2e.py',
                       ROOT/'third_party/uniad_sim/tools/closeloop/dataparser.py'],
              'vad':[ROOT.parent/'VAD_SIM/tools/e2e.sh',ROOT.parent/'VAD_SIM/tools/closeloop/e2e.py',
                     ROOT.parent/'VAD_SIM/tools/closeloop/dataparser.py'],
              'ltf':[ROOT.parent/'NAVSIM/ltf_e2e.sh',ROOT.parent/'NAVSIM/ltf_e2e.py',ROOT.parent/'NAVSIM/hugsim/dataparser.py'],
              'gaussianfusion':[ROOT.parent/'GaussianFusion/tools/e2e.sh',ROOT.parent/'GaussianFusion/tools/aether_e2e.py']}
    result['adapter_sources']=[identity(p) for p in adapters.get(canonical_agent,[]) if p.is_file()]
    difix_script=ROOT/'third_party/difix3d/scripts/refine_daemon.py'
    result['difix_daemon_source']=identity(difix_script) if difix_script.is_file() else None
    for name, path in {'difix': ROOT / 'third_party/difix3d',
                       'drivestudio': ROOT / 'third_party/drivestudio',
                       'uniad': ROOT / 'third_party/uniad_sim',
                       'vad': ROOT.parent / 'VAD_SIM', 'ltf': ROOT.parent / 'NAVSIM',
                       'gaussianfusion': ROOT.parent / 'GaussianFusion',
                       'splatad': ROOT.parent/'splatad', 'neurad_studio': ROOT.parent/'neurad-studio',
                       'lidar_kernel': ROOT/'third_party/splatad_gsplat'}.items():
        if path.exists():
            result['dependencies'][name] = git_state(path)
    if checkpoint:
        result['scene_checkpoint'] = identity(checkpoint)
    if scenario is not None:
        result['scene_role'] = scene_role(scenario.scene)
        result['primary_eligible'] = result['scene_role'] == 'heldout'
        result['lidar_sidecar'] = identity(scenario.lidar.sidecar)
        model = Path(scenario.refine.model)
        if scenario.refine.enabled and model.is_dir():
            result['nvr_weights'] = [identity(p) for p in sorted(model.rglob('*'))
                                     if p.suffix in ('.safetensors', '.bin', '.json')]
            result['nvr_training_manifest']=identity(ROOT/'data/difix_pairs/pairs.json')
            result['nvr_training_record']=identity(model.parent/'result.json')
    return result
