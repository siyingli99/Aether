from types import SimpleNamespace
import numpy as np
import pytest
from PIL import Image
import cv2
from aether.scene.calibration import ProcessedCalibration
from aether.scene.rig import Camera,Rig


def fixture(tmp_path,undistort):
    for name in ('images','intrinsics'):(tmp_path/name).mkdir()
    y,x=np.mgrid[:40,:80]
    rgb=np.stack([x*3,y*6,(x+y)*2],-1).astype(np.uint8)
    Image.fromarray(rgb).save(tmp_path/'images/003_0.jpg')
    raw=np.array([60.,62.,40.,20.,-.3,.1,.001,.002,-.05])
    np.savetxt(tmp_path/'intrinsics/0.txt',raw)
    obj=ProcessedCalibration.__new__(ProcessedCalibration)
    obj.root=tmp_path;obj.start=3;obj.reconstruction_undistort=undistort;obj._intrinsics={}
    obj.bundle=SimpleNamespace(rig=Rig({'front':Camera('front',0,40,20,np.eye(3),np.eye(4))}))
    return obj,raw


def test_rectified_target_matches_actual_dataset_lens_pipeline(tmp_path):
    obj,raw=fixture(tmp_path,True)
    with Image.open(tmp_path/'images/003_0.jpg') as image:
        resized=np.asarray(image.convert('RGB').resize((40,20),Image.Resampling.BILINEAR))
    K=np.array([[30.,0.,20.],[0.,31.,10.],[0.,0.,1.]],np.float32)
    expected=cv2.undistort(resized,K,raw[4:].astype(np.float32))
    actual=obj.real_image('front',0)
    np.testing.assert_array_equal(actual,expected)
    assert np.any(actual!=resized)


def test_legacy_unrectified_target_is_byte_identical(tmp_path):
    obj,_=fixture(tmp_path,False)
    with Image.open(tmp_path/'images/003_0.jpg') as image:
        expected=np.asarray(image.convert('RGB').resize((40,20),Image.Resampling.BICUBIC))
    np.testing.assert_array_equal(obj.real_image('front',0),expected)


def test_missing_distortion_never_silently_uses_raw_target(tmp_path):
    obj,raw=fixture(tmp_path,True)
    np.savetxt(tmp_path/'intrinsics/0.txt',raw[:4])
    with pytest.raises(ValueError,match='distortion coefficients'):obj.real_image('front',0)
