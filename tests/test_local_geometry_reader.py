"""检查参数共享不会引入跨指读取，以及全无效候选的处理。"""
import torch
from torch import nn
from vggt_tactile_vla.models.local_geometry_reader import SharedLocalGeometryReader


def test_local_candidates_are_isolated_and_masks_are_respected():
    torch.manual_seed(4)
    model = SharedLocalGeometryReader(nn.Linear(6, 8), nn.MultiheadAttention(8, 2, batch_first=True))
    summary = torch.randn(1, 2, 5, 6, requires_grad=True)
    local = torch.randn(1, 2, 5, 3, 8, requires_grad=True)
    sv = torch.ones(1, 2, 5, dtype=torch.bool)
    lv = torch.ones(1, 2, 5, 3, dtype=torch.bool)
    out, valid = model(summary, local, sv, lv)
    altered = local.detach().clone()
    altered[:, 1] += 100
    torch.testing.assert_close(out[:, 0], model(summary, altered, sv, lv)[0][:, 0])
    out[0, 0, 0].sum().backward()
    assert local.grad[0, 0, 0].abs().sum() > 0
    assert torch.count_nonzero(local.grad[0, 0, 1:]) == 0
    assert torch.count_nonzero(local.grad[:, 1]) == 0
    assert model.query_mapping.weight.grad.abs().sum() > 0
    lv.zero_()
    empty, valid = model(summary, local, sv, lv)
    assert not valid.any()
    assert torch.isfinite(empty).all() and torch.count_nonzero(empty) == 0
