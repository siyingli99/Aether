import torch
from aether.render.lidar_v2 import BeamTable, LidarV2Config, blended_plane_range


def test_mixed_normals_intersecting_the_same_return_preserve_its_depth():
    directions = torch.tensor([[0., 0., 1.]])
    normals = torch.tensor([[0., 0., -1.], [-.6, 0., -.8]])
    weights = torch.tensor([.5, .5])
    normal = (normals * weights[:, None]).sum(0, keepdim=True)
    offset = ((normals @ directions[0]) * 10 * weights).sum().reshape(1)
    mean = torch.tensor([10.])
    corrected = blended_plane_range(normal, offset, directions, mean, LidarV2Config())
    legacy = blended_plane_range(normal, offset, directions, mean, LidarV2Config(plane_blend_version=1))
    torch.testing.assert_close(corrected, mean)
    assert float(legacy) < 9.5


def test_plane_intersection_is_invariant_to_common_coefficient_scale():
    cfg = LidarV2Config()
    normal = torch.tensor([[-.3, 0., -.9]], requires_grad=True)
    offset = torch.tensor([-9.], requires_grad=True)
    directions, mean = torch.tensor([[0., 0., 1.]]), torch.tensor([10.])
    first = blended_plane_range(normal, offset, directions, mean, cfg)
    second = blended_plane_range(normal*.4, offset*.4, directions, mean, cfg)
    torch.testing.assert_close(first, second)
    first.sum().backward()
    assert torch.isfinite(normal.grad).all() and torch.isfinite(offset.grad).all()


def test_degenerate_or_grazing_planes_fall_back_without_nonfinite_output():
    normal = torch.tensor([[0., 0., 0.], [1., 0., 0.]])
    result = blended_plane_range(normal, torch.tensor([0., -10.]),
        torch.tensor([[0., 0., 1.], [0., 0., 1.]]), torch.tensor([15., 20.]), LidarV2Config())
    torch.testing.assert_close(result, torch.tensor([15., 20.]))


def test_historical_configs_keep_the_legacy_operator_and_new_configs_record_v2():
    old = {'beams': BeamTable.uniform().__dict__}
    assert LidarV2Config.from_dict(old).plane_blend_version == 1
    assert LidarV2Config.from_dict(LidarV2Config().to_dict()).plane_blend_version == 2
