"""真实 OpenPI/Transformers 算子的小尺寸集成测试；随机权重，不代表预训练策略验证。"""
from types import SimpleNamespace
import pytest
import torch
from torch import nn

pytest.importorskip('openpi')
from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
from openpi.models_pytorch.gemma_pytorch import PaliGemmaWithExpertModel
from transformers import PaliGemmaConfig, PaliGemmaForConditionalGeneration, GemmaConfig, GemmaForCausalLM
from vggt_tactile_vla.models.pi05_conditioned import ConditionedPi05, PolicyObservation
from vggt_tactile_vla.models.bimanual_condition import BimanualConditionEncoder
from vggt_tactile_vla.models.bimanual_policy import BimanualTactileVLA
from vggt_tactile_vla.models.tactile_readout import FrozenLingBotFeatures
from vggt_tactile_vla.models.vggt_backbone import FrozenVGGTFeatures


def tiny_official_pi05():
    """只缩小宽度/层数/词表，执行实际官方 joint-attention 与 adaRMSNorm。"""
    pg_config = PaliGemmaConfig(vision_config=dict(hidden_size=16, intermediate_size=32,
        num_hidden_layers=1, num_attention_heads=2, image_size=28, patch_size=14),
        text_config=dict(hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=8, num_key_value_heads=1, head_dim=16, vocab_size=64,
        use_adarms=False), projection_dim=32, hidden_size=32, vocab_size=64, image_token_index=63)
    expert_config = GemmaConfig(hidden_size=16, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=8, num_key_value_heads=1, head_dim=16, vocab_size=64,
        use_adarms=True, adarms_cond_dim=16)
    joint = PaliGemmaWithExpertModel.__new__(PaliGemmaWithExpertModel)
    nn.Module.__init__(joint)
    joint.paligemma = PaliGemmaForConditionalGeneration(pg_config)
    joint.gemma_expert = GemmaForCausalLM(expert_config)
    joint.gemma_expert.model.embed_tokens = None
    joint.gemma_expert.lm_head = nn.Identity()
    base = PI0Pytorch.__new__(PI0Pytorch)
    nn.Module.__init__(base)
    base.config = SimpleNamespace(pi05=True, action_horizon=50, action_dim=38)
    base.pi05 = True
    base.paligemma_with_expert = joint
    base.action_in_proj = nn.Linear(38, 16)
    base.action_out_proj = nn.Linear(16, 38)
    base.time_mlp_in = nn.Linear(16, 16)
    base.time_mlp_out = nn.Linear(16, 16)
    base.gradient_checkpointing_enabled = False
    return base


def observation():
    return PolicyObservation(tuple(torch.randn(1, 3, 28, 28) for _ in range(3)),
        tuple(torch.ones(1, dtype=torch.bool) for _ in range(3)),
        torch.tensor([[1, 2, 3, 4]]), torch.ones(1, 4, dtype=torch.bool),
        torch.tensor([[1, 5, 6]]), torch.ones(1, 3, dtype=torch.bool), torch.zeros(1, 38))


def test_official_expert_stages_gradients_and_sampling():
    torch.set_num_threads(2)
    policy = ConditionedPi05(tiny_official_pi05(), training_strategy="legacy_vlm_mask")
    obs = observation()
    conditions = torch.randn(1, 20, 16, requires_grad=True)
    valid = torch.ones(1, 20, dtype=torch.bool)
    actions = torch.randn(1, 50, 38)
    noise = torch.randn_like(actions)
    time = torch.tensor([0.5])
    policy.set_stage(1)
    policy.eval()
    original = policy(obs, conditions, valid, actions, noise, time)
    obs.images = tuple(torch.randn_like(x)*100 for x in obs.images)
    obs.prompt_tokens.fill_(15)
    torch.testing.assert_close(original, policy(obs, conditions, valid, actions, noise, time))
    obs.state_tokens[0, 1] = 8
    assert not torch.allclose(original, policy(obs, conditions, valid, actions, noise, time))
    for stage in (1, 2):
        policy.set_stage(stage)
        policy.train()
        policy.zero_grad(set_to_none=True)
        conditions.grad = None
        loss = policy(obs, conditions, valid, actions, noise, time)
        assert loss.shape == (1, 50, 38) and torch.isfinite(loss).all()
        loss.mean().backward()
        assert conditions.grad[:, :10].abs().sum() > 0
        assert conditions.grad[:, 10:].abs().sum() > 0
        assert all(p.grad is None for p in policy.base.paligemma_with_expert.paligemma.parameters())
        assert any(p.grad is not None for p in policy.base.paligemma_with_expert.gemma_expert.parameters())
    policy.eval()
    output = policy.sample_actions(obs, conditions, valid, noise=noise, num_steps=2)
    assert output.shape == actions.shape and torch.isfinite(output).all()
    # 无效条件 token 的任意数值不得改变动作预测。
    valid[:, 10:] = False
    a = policy.velocity(obs, conditions, valid, noise, time)
    corrupted = conditions.detach().clone()
    corrupted[:, 10:] = float('nan')
    torch.testing.assert_close(a, policy.velocity(obs, corrupted, valid, noise, time))


@pytest.mark.parametrize('variant,frames', [('tiny',10),('small_clip16',16)])
def test_whole_policy_with_real_lingbot(variant,frames):
    lingbot_api = pytest.importorskip('tactile_jepa_inference')
    from pathlib import Path
    # 无权重时跳过真实 LingBot 检查，绝不以随机编码器冒充预训练。
    bundle = Path('/ET3DLAB/revo_tactlie/vggt_tactile_vla/weights')/f'lingbot_touch_{variant}'
    if not (bundle/'encoder.pt').is_file():
        pytest.skip('official LingBot bundle not available')
    encoder = lingbot_api.load_encoder(bundle)
    class TestAggregator(nn.Module):
        patch_size = 14
        def __init__(self):
            super().__init__()
            self.projection = nn.Linear(3, 16)
        def forward(self, images):
            x = images.unfold(-2, 14, 14).unfold(-2, 14, 14).mean((-1, -2))
            x = self.projection(x.permute(0, 1, 3, 4, 2).flatten(2, 3))
            result = [None]*24
            result[23] = x
            return result, 0
    dummy_vggt = nn.Module()
    dummy_vggt.aggregator = TestAggregator()
    model = BimanualTactileVLA(FrozenVGGTFeatures(dummy_vggt, layers=(23,)),
        FrozenLingBotFeatures(encoder,frames), BimanualConditionEncoder(16, 2, expert_dim=16,tactile_dim=encoder.target_dim,
        visual_dim=16), ConditionedPi05(tiny_official_pi05()))
    batch = dict(tactile_signal=torch.rand(1, 2, frames, 5, 32, 3),
        tactile_coordinates=torch.randn(2, 5, 32, 3),
        tactile_coverage=torch.ones(2, 5, 32, dtype=torch.bool),
        tactile_modalities=('visuotactile', 'visuotactile'),
        vggt_images=torch.rand(1, 3, 3, 56, 56),
        feature_valid=torch.ones(1, 3, 16, dtype=torch.bool),
        fingertip_positions=torch.tensor([0., 0., 1.]).expand(1, 2, 5, 3).clone(),
        fingertip_valid=torch.ones(1, 2, 5, dtype=torch.bool),
        intrinsics=torch.eye(3).expand(1, 3, 3, 3).clone(),
        camera_from_base=torch.eye(4).expand(1, 3, 4, 4).clone())
    batch['intrinsics'][..., :2, 2] = 27.5
    batch['tactile_signal'][..., :2] = 0
    obs = observation()
    model.train()
    model.set_stage(1)
    result = model(batch, obs, torch.randn(1, 50, 38))
    result['loss'].backward()
    assert result['conditions']['tokens'].shape == (1, 20, 16)
    assert model.condition_encoder.readout.queries.grad.abs().sum() > 0
    for frozen in (model.vggt, model.tactile, model.action_policy.base.paligemma_with_expert.paligemma):
        assert all(p.grad is None and not p.requires_grad for p in frozen.parameters())
    groups = model.optimizer_groups(1e-5, 1e-4)
    ids = [id(p) for group in groups for p in group['params']]
    assert len(ids) == len(set(ids))
    assert set(ids) == {id(p) for p in model.parameters() if p.requires_grad}
    model.eval()
    model.set_stage(2)
    prediction = model.predict(batch, obs, num_steps=2)
    assert prediction['actions'].shape == (1, 50, 38)
    assert prediction['execute_actions'].shape == (1, 5, 38)


def test_strict_pi05_loading_only_replaces_action_projections(tmp_path, monkeypatch):
    from safetensors.torch import save_model
    from vggt_tactile_vla.models.build import load_pi05_for_38_actions
    import openpi.models_pytorch.pi0_pytorch as official
    def small_constructor(config):
        model = tiny_official_pi05()
        model.config = config
        model.action_in_proj = nn.Linear(32, 16)
        model.action_out_proj = nn.Linear(16, 32)
        return model
    monkeypatch.setattr(official, 'PI0Pytorch', small_constructor)
    source = small_constructor(SimpleNamespace(action_dim=32, action_horizon=50))
    path = tmp_path/'pi05.safetensors'
    save_model(source, str(path))
    loaded = load_pi05_for_38_actions(path, dtype='float32')
    assert loaded.action_in_proj.in_features == 38 and loaded.action_out_proj.out_features == 38
    assert loaded.config.action_dim == 38
    torch.testing.assert_close(loaded.time_mlp_in.weight, source.time_mlp_in.weight)
    for name, value in source.paligemma_with_expert.state_dict().items():
        torch.testing.assert_close(value, loaded.paligemma_with_expert.state_dict()[name])
    # 同形状权重之外的缺失不能被 strict=False 悄悄忽略。
    del source.time_mlp_out
    save_model(source, str(path))
    with pytest.raises(RuntimeError):
        load_pi05_for_38_actions(path, dtype='float32')


def test_new_warmup_freezes_expert_but_keeps_condition_gradients():
    torch.set_num_threads(2)
    policy = ConditionedPi05(tiny_official_pi05())
    assert policy.training_strategy == 'frozen_expert_warmup' and policy.stage == 1
    obs = observation()
    conditions = torch.randn(1, 20, 16, requires_grad=True)
    valid = torch.ones(1, 20, dtype=torch.bool)
    actions = torch.randn(1, 50, 38)
    noise, time = torch.randn_like(actions), torch.tensor([0.5])
    # 新版必须保留完整观测；不依赖随机网络输出差异来猜输入是否被使用。
    prefix, _ = policy._prefix(obs)
    assert prefix.shape[1] == 3 * 4 + obs.prompt_tokens.shape[1]
    policy.train()
    policy(obs, conditions, valid, actions, noise, time).mean().backward()
    assert conditions.grad[:, :10].abs().sum() > 0
    assert conditions.grad[:, 10:].abs().sum() > 0
    for name, parameter in policy.base.named_parameters():
        is_new = name.startswith(('action_in_proj.', 'action_out_proj.'))
        assert parameter.requires_grad == is_new
        if is_new:
            assert parameter.grad is not None and parameter.grad.abs().sum() > 0
        else:
            assert parameter.grad is None
    # 阶段往返应正确恢复训练开关并清理遗留梯度，避免优化器误更新冻结参数。
    policy.set_stage(2)
    policy(obs, conditions, valid, actions, noise, time).mean().backward()
    assert policy.base.time_mlp_in.weight.grad.abs().sum() > 0
    assert any(p.grad is not None for p in policy.base.paligemma_with_expert.gemma_expert.parameters())
    policy.set_stage(1)
    assert all(p.grad is None for p in policy.parameters())
    policy.set_stage(1, 'legacy_vlm_mask')
    assert policy.base.time_mlp_in.weight.requires_grad
    assert policy._prefix(obs)[0].shape[1] == obs.state_tokens.shape[1]
    with pytest.raises(ValueError):
        policy.set_stage(1, 'typo')


def test_multiple_robot_heads_masked_flow_and_gradients():
    from vggt_tactile_vla.models.robot_action_interface import install_robot_interfaces
    from dataclasses import replace
    base=tiny_official_pi05()
    install_robot_interfaces(base,{'short_hand':24,'long_hand':38})
    policy=ConditionedPi05(base,stage=1)
    # 同一个专家连续接收两种机器人，短动作 padding 不影响 loss。
    b=1
    obs=PolicyObservation(images=tuple(torch.randn(b,3,28,28) for _ in range(3)),
        image_masks=tuple(torch.ones(b,dtype=torch.bool) for _ in range(3)),
        prompt_tokens=torch.randint(0,60,(b,8)),prompt_valid=torch.ones(b,8,dtype=torch.bool),
        state_tokens=torch.randint(0,60,(b,8)),state_valid=torch.ones(b,8,dtype=torch.bool),
        state=torch.zeros(b,24),robot_key='short_hand')
    conditions=torch.randn(b,20,16,requires_grad=True);valid=torch.ones(b,20,dtype=torch.bool)
    actions=torch.randn(b,50,38);noise=torch.randn_like(actions);time=torch.full((b,),.5);mask=torch.arange(38)[None]<24
    first=policy(obs,conditions,valid,actions,noise,time,action_mask=mask)
    actions2=actions.clone();actions2[...,24:]=999
    second=policy(obs,conditions,valid,actions2,noise,time,action_mask=mask)
    assert torch.allclose(first,second)
    assert first[...,24:].count_nonzero()==0
    first.mean().backward();assert conditions.grad is not None and torch.isfinite(conditions.grad).all()
    assert base.action_in_proj.heads['short_hand'].weight.grad is not None
    assert base.action_in_proj.heads['long_hand'].weight.grad is None
    obs.robot_key='long_hand';obs.state=torch.zeros(b,38)
    result=policy(obs,conditions,valid,actions,noise,time,action_mask=torch.ones(b,38,dtype=torch.bool))
    assert result.shape==(b,50,38) and torch.isfinite(result).all()
