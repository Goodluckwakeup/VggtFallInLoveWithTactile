"""第 43 步：两类条件各自跨手共享 Adapter，两类之间参数独立。"""
import torch
from torch import nn


class SharedHandConditionAdapters(nn.Module):
    """调用方提供逐 token Adapter；网络宽度与层数由后续配置确定。

    两路输入各为 [B,2,5,D]，手轴顺序左、右，允许两路 D 不同。
    输出先排列十个触觉 tokens，再排列十个交互 tokens。
    """

    def __init__(self, tactile_adapter: nn.Module, interaction_adapter: nn.Module):
        super().__init__()
        if tactile_adapter is interaction_adapter or (
            {id(p) for p in tactile_adapter.parameters()}
            & {id(p) for p in interaction_adapter.parameters()}
        ):
            raise ValueError("tactile and interaction adapters must not share parameters")
        self.tactile_adapter = tactile_adapter
        self.interaction_adapter = interaction_adapter

    @staticmethod
    def _adapt(adapter, tokens, valid):
        if tokens.ndim != 4 or tokens.shape[1:3] != (2, 5):
            raise ValueError("tokens must have shape B,2,5,D")
        if valid.shape != tokens.shape[:-1] or valid.dtype != torch.bool:
            raise ValueError("valid must have shape B,2,5 and bool dtype")
        # Adapter 仅处理通道维；左右手复用参数，不混合它们的输入。
        result = adapter(tokens.masked_fill(~valid[..., None], 0))
        if result.ndim != 4 or result.shape[:-1] != tokens.shape[:-1]:
            raise ValueError("adapter must preserve batch, hand and finger axes")
        # 防止线性偏置将无效条件变成非零 token。
        return result.masked_fill(~valid[..., None], 0).flatten(1, 2)

    def forward(self, tactile, interaction, tactile_valid, interaction_valid):
        touch = self._adapt(self.tactile_adapter, tactile, tactile_valid)
        local = self._adapt(self.interaction_adapter, interaction, interaction_valid)
        if touch.shape != local.shape:
            raise ValueError("both branches must produce the same batch and expert width")
        return {
            "tokens": torch.cat((touch, local), dim=1),
            "token_valid": torch.cat((tactile_valid.flatten(1), interaction_valid.flatten(1)), dim=1),
            "tactile_tokens": touch,
            "interaction_tokens": local,
        }
