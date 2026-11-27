from types import SimpleNamespace
import numpy as np
from aether.scene import ego_masks
from aether.scene import geometry as mod


def bundle_fixture(tmp_path):
    checkpoint=tmp_path/'checkpoint';checkpoint.write_bytes(b'test')
    camera=SimpleNamespace(index=0,K=np.eye(3),width=4,height=4)
    return SimpleNamespace(id='test-scene',checkpoint=checkpoint,anchor_mount=np.eye(4),
        dataset='test',hdmap_path=None,hdmap=None,frame_dt=.1,
        frame=SimpleNamespace(scene_from_road=np.eye(3)),rig=SimpleNamespace(cameras={'front':camera}),
        log=SimpleNamespace(anchor=np.repeat(np.eye(4)[None],2,axis=0),cameras_t0={'front':np.eye(4)}))


def test_cache_fingerprints_actual_log_and_calibration(tmp_path,monkeypatch):
    monkeypatch.setattr(ego_masks,'MASK_ROOT',tmp_path/'masks')
    b=bundle_fixture(tmp_path);splats=np.zeros((4,3))
    first=mod.SceneGeometry._cache_key(b,splats)
    b.log.anchor[1,0,3]=1.
    second=mod.SceneGeometry._cache_key(b,splats)
    b.rig.cameras['front'].K[0,0]=2.
    third=mod.SceneGeometry._cache_key(b,splats)
    assert len({first,second,third})==3


def test_ground_cache_is_external_to_immutable_bundle(tmp_path,monkeypatch):
    monkeypatch.setattr(mod,'REPO_ROOT',tmp_path)
    monkeypatch.setattr(ego_masks,'MASK_ROOT',tmp_path/'masks')
    b=bundle_fixture(tmp_path)
    profile=SimpleNamespace(wheelbase=2.8,track=1.6)
    geom=mod.SceneGeometry(b,profile,np.array([[0.,0.,0.],[1.,0.,0.]]),ground_method='v8')
    assert geom.cache_path.is_file()
    assert geom.cache_path.is_relative_to(tmp_path/'outputs/derived/ground/v8')
