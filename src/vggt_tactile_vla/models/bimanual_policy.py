"""当前主模型：冻结三主干、逐指条件、真实 π₀.₅ flow matching 接口。"""
from torch import nn


class BimanualTactileVLA(nn.Module):
    def __init__(self, vggt, tactile, condition_encoder, action_policy):
        super().__init__()
        self.vggt = vggt
        self.tactile = tactile
        self.condition_encoder = condition_encoder
        self.action_policy = action_policy
        if tuple(vggt.layers) != condition_encoder.feature_layers:
            raise ValueError("VGGT layers and condition encoder must agree")

    def set_stage(self, stage, training_strategy=None):
        self.action_policy.set_stage(stage, training_strategy)

    def encode_conditions(self, batch):
        # batch 中只接收已校正、已按各主干要求预处理的观测，禁止在此猜测相机参数。
        tactile = self.tactile(batch['tactile_signal'], batch['tactile_coordinates'],
                               batch['tactile_coverage'], batch['tactile_modalities'])
        features, grid = self.vggt(batch['vggt_images'])
        return self.condition_encoder(tactile, features, batch['feature_valid'],
            batch['fingertip_positions'], batch['fingertip_valid'], batch['intrinsics'],
            batch['camera_from_base'], grid, batch['vggt_images'].shape[-2:])

    def forward(self, batch, observation, actions, noise=None, time=None, action_mask=None):
        conditions = self.encode_conditions(batch)
        loss = self.action_policy(observation, conditions['tokens'], conditions['token_valid'],
                                  actions, noise, time, action_mask=action_mask)
        if action_mask is None:
            reduced=loss.mean()
        else:
            if not action_mask.any(-1).all():raise ValueError('each sample needs active action dimensions')
            # 先按每个样本的有效动作维数归一，再对 batch 求均值。
            reduced=(loss.sum((1,2))/(action_mask.sum(-1)*actions.shape[1])).mean()
        return {'loss': reduced, 'loss_per_action': loss, 'conditions': conditions}

    def predict(self, batch, observation, noise=None, num_steps=10):
        import torch
        if self.training:
            raise RuntimeError("call eval() before prediction")
        with torch.no_grad():
            conditions = self.encode_conditions(batch)
            actions = self.action_policy.sample_actions(observation, conditions['tokens'],
                       conditions['token_valid'], noise, num_steps)
        # 返回完整 50 步和应执行的前 5 步；38→48 mimic 和硬件控制留给执行器。
        return {'actions': actions, 'execute_actions': actions[:, :5]}

    def optimizer_groups(self, expert_lr, new_lr):
        if expert_lr <= 0 or new_lr <= 0:
            raise ValueError("learning rates must be explicit and positive")
        base = self.action_policy.base
        new = list(self.condition_encoder.parameters())
        new += list(base.action_in_proj.parameters()) + list(base.action_out_proj.parameters())
        new_ids = {id(p) for p in new}
        expert = [p for p in base.parameters() if p.requires_grad and id(p) not in new_ids]
        return [{'params': [p for p in new if p.requires_grad], 'lr': new_lr, 'name': 'new_modules'},
                {'params': expert, 'lr': expert_lr, 'name': 'pretrained_expert'}]
