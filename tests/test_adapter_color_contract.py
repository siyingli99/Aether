from dataclasses import replace

import numpy as np
import pytest

from aether.agents.base import Observation
from aether.agents.external import load_adapter
from aether.agents.observation import tuple_payload


def test_bgr_tuple_does_not_mutate_rgb_observation():
    rgb = np.tile(np.array([17, 83, 231], np.uint8), (2, 3, 1))
    obs = Observation(0., 0, {'front': rgb}, {},
                      dict(rear_axle=[0, 0], yaw=0, speed=0, steer=0, accel=0,
                           steer_rate=0, x=0, y=0, width=2, length=4, height=1.5),
                      2, {'agents': []})
    old, old_info = tuple_payload(obs, np.eye(4))
    native, native_info = tuple_payload(obs, np.eye(4), 'BGR')
    np.testing.assert_array_equal(native['rgb']['front'][0, 0], [231, 83, 17])
    assert native['rgb']['front'].flags.c_contiguous
    np.testing.assert_array_equal(rgb[0, 0], [17, 83, 231])
    assert old['rgb']['front'] is rgb
    assert old_info['image_color_order'] == 'RGB'
    assert native_info['image_color_order'] == 'BGR'


def test_native_model_contracts_and_invalid_input():
    assert load_adapter('vad').image_color_order == 'BGR'
    assert load_adapter('uniad').image_color_order == 'RGB'
    with pytest.raises(ValueError, match='RGB or BGR'):
        replace(load_adapter('vad'), image_color_order='YUV')
    with pytest.raises(ValueError, match='canonical'):
        replace(load_adapter('vad'), protocol='observation')
