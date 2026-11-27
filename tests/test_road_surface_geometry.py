import numpy as np
from aether.scene.ground_render import geometric_road_mask


def test_floor_supported_wall_rejected_without_flattening_real_slopes():
    h,w=100,160
    K=np.array([[100.,0,80.],[0,100.,30.],[0,0,1.]])
    v,u=np.mgrid[:h,:w]
    # Horizontal floor 1.5 m below an upright OpenCV camera.
    floor=1.5/np.maximum((v+.5-K[1,2])/K[1,1],.001)
    selected=geometric_road_mask(floor,K,[0,-1,0])
    assert selected[50:90,10:150].mean()>.98
    wall=geometric_road_mask(np.full((h,w),10.),K,[0,-1,0])
    assert not wall.any()
    # A genuine 8% uphill plane remains valid road, including its height change.
    uphill=1.5/np.maximum((v+.5-K[1,2])/K[1,1]+.08,.001)
    selected=geometric_road_mask(uphill,K,[0,-1,0])
    assert selected[50:90,10:150].mean()>.98
