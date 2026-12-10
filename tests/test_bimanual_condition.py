from types import SimpleNamespace
import pytest
import torch
from vggt_tactile_vla.models.bimanual_condition import BimanualConditionEncoder
from vggt_tactile_vla.models.tactile_readout import SharedFingerReadout
from vggt_tactile_vla.models.pi05_conditioned import block_attention_mask, tokenize_policy_observation


def inputs(layers):
    b = 2
    outputs = tuple(SimpleNamespace(latent=torch.randn(b, 20, 12),
        address=SimpleNamespace(finger_id=torch.arange(5).repeat(4))) for _ in range(2))
    features = torch.randn((b, 3, 16, 16) if layers == (23,) else (b, 3, 16, 4, 16))
    tips = torch.zeros(b, 2, 5, 3)
    tips[..., 2] = 1
    k = torch.eye(3).expand(b, 3, 3, 3).clone()
    k[..., 0, 2] = k[..., 1, 2] = 27.5
    return [outputs, features, torch.ones(b, 3, 16, dtype=torch.bool), tips,
            torch.ones(b, 2, 5, dtype=torch.bool), k,
            torch.eye(4).expand(b, 3, 4, 4).clone(), (4, 4), (56, 56)]


@pytest.mark.parametrize('layers', [(23,), (4, 11, 17, 23)])
def test_full_condition_chain_and_gradients(layers):
    torch.set_num_threads(2)
    model = BimanualConditionEncoder(16, 2, expert_dim=24, tactile_dim=12,
                                     visual_dim=16, feature_layers=layers)
    args = inputs(layers)
    result = model(*args)
    assert result['tokens'].shape == (2, 20, 24)
    assert result['local_valid'].shape == (2, 2, 5, 18)
    assert result['token_valid'].all()
    for branch in ('tactile_tokens', 'interaction_tokens'):
        model.zero_grad(set_to_none=True)
        result = model(*args)
        (result[branch] * torch.randn_like(result[branch])).sum().backward()
        assert model.readout.queries.grad.abs().sum() > 0
    before = model(*args)['tokens'].detach()
    args[1][:, 2] += torch.randn_like(args[1][:, 2]) * 100
    after = model(*args)['tokens'].detach()
    # 局部读取不跨手；VGGT 自身的三路联合上下文不在本测试的隔离承诺内。
    torch.testing.assert_close(before[:, 10:15], after[:, 10:15])
    assert not torch.allclose(before[:, 15:], after[:, 15:])
    args[2].zero_()
    args[1].fill_(float('nan'))
    invalid = model(*args)
    assert invalid['token_valid'][:, :10].all()
    assert not invalid['token_valid'][:, 10:].any()
    assert invalid['tokens'][:, 10:].count_nonzero() == 0
    assert torch.isfinite(invalid['tokens']).all()


def test_readout_masks_addresses_and_all_invalid():
    readout = SharedFingerReadout(12, 16, 2)
    features = torch.randn(1, 10, 12, requires_grad=True)
    ids = torch.arange(5).repeat(2)
    out, valid = readout(features, ids)
    out[:, 0].sum().backward()
    assert features.grad[:, ids != 0].count_nonzero() == 0
    assert features.grad[:, ids == 0].abs().sum() > 0
    out, valid = readout(features, ids, torch.zeros(1, 10, dtype=torch.bool))
    assert not valid.any() and out.count_nonzero() == 0
    out.sum().backward()


def test_bfloat16_autocast_preserves_readout_gradients():
    model = BimanualConditionEncoder(16, 2, expert_dim=24, tactile_dim=12, visual_dim=16)
    args = inputs((23,))
    # 某些 CPU 的 oneDNN 不支持 BF16 backward；用原生算子验证类型与梯度逻辑。
    with torch.backends.mkldnn.flags(enabled=False):
        with torch.autocast('cpu', dtype=torch.bfloat16):
            result = model(*args)
            loss = result['tokens'].float().square().mean()
        loss.backward()
    assert torch.isfinite(loss)
    assert model.readout.queries.grad.abs().sum() > 0
    assert torch.isfinite(model.readout.queries.grad).all()


def test_p_o_a_mask():
    p = torch.tensor([[True, True, False]])
    o = torch.tensor([[True, False, True]])
    a = torch.ones(1, 2, dtype=torch.bool)
    mask, positions = block_attention_mask(p, o, a)
    assert not mask[:, :3, 3:].any()
    assert not mask[:, 3:6, 6:].any()
    assert mask[0, 3, 5] and mask[0, 5, 3]
    assert mask[0, 6, 0] and mask[0, 6, 3] and mask[0, 6, 7]
    assert not mask[:, :, [2, 4]].any()
    assert positions.shape == (1, 8)


def test_stage1_tokenization_uses_empty_task_and_same_state():
    import numpy as np
    class RecordingTokenizer:
        def __init__(self): self.calls = []
        def tokenize(self, prompt, state):
            self.calls.append((prompt, state.copy()))
            return np.array([1, 2]), np.array([True, True])
    tokenizer = RecordingTokenizer()
    state = torch.randn(1, 38)
    tokenize_policy_observation(tokenizer, ['pour wine'], state, (), ())
    assert [x[0] for x in tokenizer.calls] == ['pour wine', '']
    np.testing.assert_array_equal(tokenizer.calls[0][1], tokenizer.calls[1][1])
