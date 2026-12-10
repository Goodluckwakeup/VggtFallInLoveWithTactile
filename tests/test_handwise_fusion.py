"""验证两手融合的信息隔离，而非仅检查输出形状。"""
import torch

from vggt_tactile_vla.models.handwise_fusion import HandwiseInteractionFusion
from vggt_tactile_vla.models.v1 import FingerFusion


def test_other_hand_cannot_change_left_output_or_receive_left_gradient():
    torch.manual_seed(0)
    shared = FingerFusion(8, 2)
    model = HandwiseInteractionFusion(shared).eval()
    tokens = torch.randn(2, 2, 5, 8, requires_grad=True)
    valid = torch.ones(2, 2, 5, dtype=torch.bool)
    original = model(tokens, valid)
    changed = tokens.detach().clone()
    changed[:, 1] = torch.randn_like(changed[:, 1]) * 10
    torch.testing.assert_close(original[:, 0], model(changed, valid)[:, 0])
    original[:, 0, :, 0].sum().backward()
    assert tokens.grad[:, 0].abs().sum() > 0
    assert torch.count_nonzero(tokens.grad[:, 1]) == 0


def test_fully_invalid_hand_remains_finite_and_zero():
    model = HandwiseInteractionFusion(FingerFusion(8, 2))
    valid = torch.ones(1, 2, 5, dtype=torch.bool)
    valid[:, 0] = False
    result = model(torch.randn(1, 2, 5, 8), valid)
    assert torch.isfinite(result).all()
    assert torch.count_nonzero(result[:, 0]) == 0
