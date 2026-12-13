"""以组合方式扩展官方 PyTorch π₀.₅，不修改 third_party 主体源码。"""
from dataclasses import dataclass
import torch
from torch import nn


@dataclass
class PolicyObservation:
    # 两套 prompt 都由下面的构造函数产生；旧策略 Stage 1 使用 state-only，其余阶段使用完整前缀。
    images: tuple
    image_masks: tuple
    prompt_tokens: torch.Tensor
    prompt_valid: torch.Tensor
    state_tokens: torch.Tensor
    state_valid: torch.Tensor
    state: torch.Tensor
    robot_key: str | None = None


def tokenize_policy_observation(tokenizer, prompts, normalized_state, images, image_masks):
    """复用官方 tokenize(prompt,state)，空任务文本只用于旧策略 Stage 1。

    normalized_state 已按训练集统计归一化；本函数不猜测归一化尺度。
    RGB 已经过匹配底座的预处理。两阶段共享状态量化方式。
    """
    if normalized_state.ndim != 2 or len(prompts) != len(normalized_state):
        raise ValueError("prompts and normalized states disagree")
    if not torch.isfinite(normalized_state).all():
        raise ValueError("state must be finite")
    full, state_only = [], []
    for prompt, state in zip(prompts, normalized_state.detach().cpu().numpy(), strict=True):
        full.append(tokenizer.tokenize(prompt, state))
        state_only.append(tokenizer.tokenize('', state))
    import numpy as np
    def stack(items, column, dtype):
        return torch.as_tensor(np.stack([x[column] for x in items]), device=normalized_state.device, dtype=dtype)
    return PolicyObservation(tuple(images), tuple(image_masks), stack(full, 0, torch.long),
                             stack(full, 1, torch.bool), stack(state_only, 0, torch.long),
                             stack(state_only, 1, torch.bool), normalized_state)


def block_attention_mask(prefix_valid, condition_valid, action_valid):
    """P 只读 P；O 读 P/O；A 读 P/O/A；三个区块内部双向可见。"""
    valid = torch.cat((prefix_valid, condition_valid, action_valid), 1)
    groups = torch.cat([torch.full((mask.shape[1],), i, device=valid.device)
                        for i, mask in enumerate((prefix_valid, condition_valid, action_valid))])
    allowed = (groups[None, :] <= groups[:, None])[None]
    allowed = allowed & valid[:, :, None] & valid[:, None, :]
    return allowed, valid.cumsum(1).sub(1).clamp_min(0)


class ConditionedPi05(nn.Module):
    def __init__(self, base, training_strategy="frozen_expert_warmup", stage=1):
        super().__init__()
        if not base.pi05:
            raise ValueError("matched pi05 base is required; pi0 is not compatible")
        self.base = base
        self.training_strategy = training_strategy
        self.set_stage(stage, training_strategy)

    def train(self, mode=True):
        super().train(mode)
        self.base.paligemma_with_expert.paligemma.eval()
        if self.training_strategy == 'frozen_expert_warmup' and self.stage == 1:
            self.base.paligemma_with_expert.gemma_expert.eval()
        return self

    def set_stage(self, stage, training_strategy=None):
        strategy = self.training_strategy if training_strategy is None else training_strategy
        if stage not in (1, 2):
            raise ValueError("stage must be 1 or 2")
        if strategy not in ('frozen_expert_warmup', 'legacy_vlm_mask'):
            raise ValueError("unknown training strategy")
        self.stage, self.training_strategy = stage, strategy
        freeze_expert = strategy == 'frozen_expert_warmup' and stage == 1
        self.base.requires_grad_(not freeze_expert)
        # 38 维动作投影是替换原始 32 维接口后新增的随机参数，两种策略均训练。
        self.base.action_in_proj.requires_grad_(True)
        self.base.action_out_proj.requires_grad_(True)
        self.base.paligemma_with_expert.paligemma.requires_grad_(False)
        self.base.paligemma_with_expert.gemma_expert.lm_head.requires_grad_(False)
        # 清掉阶段切换前留下的梯度；切换之后必须重新构造优化器参数组。
        self.zero_grad(set_to_none=True)
        self.train(self.training)

    def _prefix(self, obs):
        if self.training_strategy == "legacy_vlm_mask" and self.stage == 1:
            # 旧策略不编码任何 VLM 图像，不使用含任务文本的 prompt，避免状态位置泄漏任务/图像。
            images, masks, tokens, valid = (), (), obs.state_tokens, obs.state_valid
        else:
            if len(obs.images) != 3 or len(obs.image_masks) != 3:
                raise ValueError("full observation requires global, left wrist, right wrist images")
            images, masks, tokens, valid = obs.images, obs.image_masks, obs.prompt_tokens, obs.prompt_valid
        if valid.dtype != torch.bool or not valid.any(-1).all():
            raise ValueError("every observation needs a valid state prefix")
        with torch.no_grad():
            return self.base.embed_prefix(images, masks, tokens, valid)[:2]

    def velocity(self, obs, conditions, condition_valid, noisy_actions, time, prefix=None):
        if conditions.shape != (obs.state.shape[0], 20, self.base.action_in_proj.out_features):
            raise ValueError("expected exactly B,20,expert_width conditions")
        if condition_valid.shape != conditions.shape[:2] or condition_valid.dtype != torch.bool:
            raise ValueError("condition_valid must be B,20 bool")
        if hasattr(self.base.action_in_proj, 'select'):
            self.base.action_in_proj.select(obs.robot_key)
            self.base.action_out_proj.select(obs.robot_key)
        expected = (obs.state.shape[0], self.base.config.action_horizon, self.base.config.action_dim)
        if noisy_actions.shape != expected or time.shape != (expected[0],):
            raise ValueError("action/time shape disagrees with pi05 configuration")
        p, pv = self._prefix(obs) if prefix is None else prefix
        action, av, _, time_condition = self.base.embed_suffix(obs.state, noisy_actions, time)
        dtype = self.base.paligemma_with_expert.gemma_expert.model.layers[0].self_attn.q_proj.weight.dtype
        suffix = torch.cat((conditions.masked_fill(~condition_valid[..., None], 0).to(dtype), action.to(dtype)), 1)
        allowed, positions = block_attention_mask(pv, condition_valid, av)
        additive = torch.where(allowed[:, None], 0.0, -2.3819763e38)
        # 不 detach 条件 token：动作损失必须能到达两个 Adapter 和共享逐指读出。
        (_, output), _ = self.base.paligemma_with_expert(
            attention_mask=additive, position_ids=positions, past_key_values=None,
            inputs_embeds=[p.to(dtype), suffix], use_cache=False,
            adarms_cond=[None, time_condition])
        output = output[:, -self.base.config.action_horizon:]
        return self.base.action_out_proj(output.to(self.base.action_out_proj.weight.dtype))

    def forward(self, obs, conditions, condition_valid, actions, noise=None, time=None, action_mask=None):
        if not torch.isfinite(actions).all():
            raise ValueError("nonfinite action labels must be filtered by the dataset adapter")
        noise = self.base.sample_noise(actions.shape, actions.device) if noise is None else noise
        time = self.base.sample_time(len(actions), actions.device) if time is None else time
        if action_mask is not None:
            if action_mask.shape != (len(actions),actions.shape[-1]) or action_mask.dtype != torch.bool:
                raise ValueError('action_mask must be B,D bool')
            actions=actions.masked_fill(~action_mask[:,None],0)
            noise=noise.masked_fill(~action_mask[:,None],0)
        x = time[:, None, None] * noise + (1 - time[:, None, None]) * actions
        prediction = self.velocity(obs, conditions, condition_valid, x, time)
        loss=(prediction.float() - (noise - actions).float()).square()
        return loss if action_mask is None else loss.masked_fill(~action_mask[:,None],0)

    @torch.no_grad()
    def sample_actions(self, obs, conditions, condition_valid, noise=None, num_steps=10):
        if self.training:
            raise RuntimeError("call eval() before sampling actions")
        if not isinstance(num_steps, int) or num_steps < 1:
            raise ValueError("num_steps must be positive")
        shape = (len(obs.state), self.base.config.action_horizon, self.base.config.action_dim)
        x = self.base.sample_noise(shape, obs.state.device) if noise is None else noise.clone()
        prefix = self._prefix(obs)
        # 初版显式重算 Transformer，不复用可能受时间条件影响的 O 区缓存。
        for step in range(num_steps):
            time = torch.full((len(x),), 1 - step / num_steps, device=x.device)
            x = x - self.velocity(obs, conditions, condition_valid, x, time, prefix) / num_steps
        return x
