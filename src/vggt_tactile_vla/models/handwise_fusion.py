"""第 40 步：左右手分别进行五指交互融合，保留十个输出。"""
import torch
from torch import nn


class HandwiseInteractionFusion(nn.Module):
    """输入 [B,2,5,D]，手轴顺序固定为左、右。

    第 41 步确认两手共享同一套融合权重，分别处理各自的五指数据。
    只注册一个模块，避免保存两份权重或意外创建独立参数。
    单手模块遵循 fusion(tokens, valid) -> tokens 的接口。
    """

    def __init__(self, fusion: nn.Module):
        super().__init__()
        self.fusion = fusion

    def forward(self, tokens: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        if tokens.ndim != 4 or tokens.shape[1:3] != (2, 5):
            raise ValueError("tokens must have shape B,2,5,D (left, right)")
        if valid.shape != tokens.shape[:-1] or valid.dtype != torch.bool:
            raise ValueError("valid must have shape B,2,5 and bool dtype")
        # 分别调用确保 attention 候选中没有另一只手；参数共享不合并数据。
        left = self.fusion(tokens[:, 0], valid[:, 0])
        right = self.fusion(tokens[:, 1], valid[:, 1])
        return torch.stack((left, right), dim=1)
