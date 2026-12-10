"""第 42 步：在逐指读出后、两路分流前加入左右手身份。"""
import torch
from torch import nn


class TactileSummaryHandIdentity(nn.Module):
    """摘要输入输出为 [B,2,5,D]，手轴固定为左、右。

    输出同时供触觉 Adapter 与几何 Query 映射使用，不在分支前 detach。
    valid 表示摘要的数据有效性；未接触的真实观测仍可以有效。
    """

    def __init__(self, dim: int):
        super().__init__()
        self.embedding = nn.Embedding(2, dim)
        # 新增身份参数从小幅随机值开始；初始化尺度是可调整的工程默认。
        nn.init.normal_(self.embedding.weight, std=0.02)

    def forward(self, summary: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        if (summary.ndim != 4 or summary.shape[1:3] != (2, 5)
                or summary.shape[-1] != self.embedding.embedding_dim):
            raise ValueError("summary must have shape B,2,5,D (left, right)")
        if valid.shape != summary.shape[:-1] or valid.dtype != torch.bool:
            raise ValueError("valid must have shape B,2,5 and bool dtype")
        # 同一只手的五指共享手别向量；保留原逐指摘要及其手指对应关系。
        tagged = summary + self.embedding.weight.to(summary.dtype)[None, :, None, :]
        # 身份向量不能把缺失/填充的摘要重新变成有效条件。
        return tagged.masked_fill(~valid[..., None], 0)
