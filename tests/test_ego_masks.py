from types import SimpleNamespace
import numpy as np
import pytest
import torch
from PIL import Image
from aether.scene import ego_masks
from aether.scene.ground_render import rendered_road_points


def mask_fixture(tmp_path,monkeypatch):
    folder=tmp_path/'pandaset';folder.mkdir()
    mask=np.zeros((4,4),np.uint8);mask[-1]=255
    Image.fromarray(mask).save(folder/'5.png')
    monkeypatch.setattr(ego_masks,'MASK_ROOT',tmp_path)
    return mask>0


def test_ego_mask_is_independent_of_launch_directory(tmp_path,monkeypatch):
    expected=mask_fixture(tmp_path,monkeypatch)
    elsewhere=tmp_path/'elsewhere';elsewhere.mkdir();monkeypatch.chdir(elsewhere)
    np.testing.assert_array_equal(ego_masks.load_ego_mask('pandaset',5,(4,4)),expected)
    camera=SimpleNamespace(dataset_name='pandaset',cam_id=5,load_size=[4,4],
                           undistort=False,images=torch.zeros(1,4,4,3),egocar_mask=None)
    dataset=SimpleNamespace(pixel_source=SimpleNamespace(camera_data={5:camera}))
    audit=ego_masks.restore_dataset_ego_masks(dataset)
    assert int(camera.egocar_mask.sum())==4
    assert audit['5']['masked_pixels']==4 and len(audit['5']['sha256'])==64


def test_missing_required_pandaset_mask_fails_loudly(tmp_path,monkeypatch):
    monkeypatch.setattr(ego_masks,'MASK_ROOT',tmp_path)
    with pytest.raises(FileNotFoundError):ego_masks.load_ego_mask('pandaset',5,(4,4))


def test_road_samples_exclude_self_vehicle_and_uncertain_depth(tmp_path,monkeypatch):
    mask_fixture(tmp_path,monkeypatch)
    camera=SimpleNamespace(width=4,height=4,K=np.eye(3),index=5)
    camera.resized=lambda width,height:camera
    bundle=SimpleNamespace(dataset='pandaset',rig=SimpleNamespace(camera_names=['BACK'],cameras={'BACK':camera}),
        log=SimpleNamespace(anchor=np.eye(4)[None],cameras_t0={'BACK':np.eye(4)}))
    class Renderer:
        num_frames=1
        def render(self,**kwargs):
            alpha=torch.ones(4,4,1);alpha[2,0]=.5
            return {'depth':torch.full((4,4,1),10.),'opacity':alpha}
    points=rendered_road_points(Renderer(),bundle,width=4)
    assert points.shape==(3,3)  # lower two rows, minus hood row and one low-alpha pixel
    np.testing.assert_allclose(points[:,2],10.)
