import math
import torch

from vggt_tactile_vla.geometry.projection import force_components, project_fingertips, projection_bias


def test_force_direction_and_normal_sign():
    result = force_components(torch.tensor([2.]), torch.tensor([3.]),
                              torch.tensor([math.pi / 2]), normal_sign=-1)
    torch.testing.assert_close(result, torch.tensor([[0., 3., -2.]]), atol=1e-6, rtol=0)


def test_projection_known_baseline_and_invalid_points():
    points = torch.tensor([[[0., 0., 1.], [0., 0., -1.], [10., 0., 1.]]])
    k = torch.tensor([[100., 0., 50.], [0., 100., 50.], [0., 0., 1.]]).repeat(1, 2, 1, 1)
    t = torch.eye(4).repeat(1, 2, 1, 1)
    t[:, 1, 0, 3] = -0.1
    uv, valid = project_fingertips(points, k, t, (100, 100))
    torch.testing.assert_close(uv[0, :, 0], torch.tensor([[50., 50.], [40., 50.]]))
    assert valid[0, :, 0].all()
    assert not valid[0, :, 1:].any()
    assert torch.isfinite(uv).all()


def test_projection_bias_moves_with_finger_and_has_global_fallback():
    uv = torch.tensor([[[[6.5, 6.5], [48.5, 48.5]]]])
    valid = torch.ones(1, 1, 2, dtype=torch.bool)
    bias = projection_bias(uv, valid, (4, 4), (56, 56), sigma_patches=1)
    assert bias[0, 0].argmax().item() == 0
    assert bias[0, 1].argmax().item() == 15
    assert torch.isfinite(bias).all()
    fallback = projection_bias(uv, torch.zeros_like(valid), (4, 4), (56, 56))
    assert torch.count_nonzero(fallback) == 0
