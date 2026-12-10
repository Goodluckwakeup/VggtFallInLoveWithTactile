import torch
from vggt_tactile_vla.models.hand_view_selection import select_hand_local_candidates


def test_hand_view_selection_preserves_identity_and_excludes_opposite_wrist():
    features = torch.arange(12.).reshape(1, 3, 4, 1).requires_grad_()
    indices = torch.zeros(1, 2, 5, 3, 2, dtype=torch.long)
    valid = torch.ones_like(indices, dtype=torch.bool)
    result = select_hand_local_candidates(features, indices, valid)
    torch.testing.assert_close(result['local'][0, 0, 0, :, 0], torch.tensor([0., 0., 4., 4.]))
    torch.testing.assert_close(result['local'][0, 1, 0, :, 0], torch.tensor([0., 0., 8., 8.]))
    assert result['view_ids'][0, 1, 0].tolist() == [0, 0, 2, 2]
    result['local'][:, 0].sum().backward()
    assert features.grad[:, 0].abs().sum() > 0
    assert features.grad[:, 1].abs().sum() > 0
    assert features.grad[:, 2].abs().sum() == 0
    indices.fill_(-1)
    result = select_hand_local_candidates(features, indices, valid)
    assert not result['local_valid'].any()
    assert torch.count_nonzero(result['local']) == 0
