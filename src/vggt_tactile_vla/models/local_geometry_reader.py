"""第 44 步：跨手共享参数、逐指独立读取局部 VGGT 候选。"""
import torch
from torch import nn


class SharedLocalGeometryReader(nn.Module):
    """Q 映射与 batch_first MultiheadAttention 由调用方显式提供。

    summary: [B,2,5,S]，已加入手别身份；local: [B,2,5,K,D]，
    已完成投影邻域选择、视角及相对位置编码。这里不选择相机或邻域。
    """

    def __init__(self, query_mapping: nn.Module, attention: nn.MultiheadAttention):
        super().__init__()
        if not attention.batch_first:
            raise ValueError("attention must use batch_first=True")
        self.query_mapping = query_mapping
        self.attention = attention

    def forward(self, summary, local, summary_valid, local_valid):
        if summary.ndim != 4 or summary.shape[1:3] != (2, 5):
            raise ValueError("summary must have shape B,2,5,S")
        if local.ndim != 5 or local.shape[:3] != summary.shape[:3]:
            raise ValueError("local must have shape B,2,5,K,D")
        if summary_valid.shape != summary.shape[:3] or summary_valid.dtype != torch.bool:
            raise ValueError("summary_valid must be B,2,5 bool")
        if local_valid.shape != local.shape[:-1] or local_valid.dtype != torch.bool:
            raise ValueError("local_valid must be B,2,5,K bool")
        q = self.query_mapping(summary.masked_fill(~summary_valid[..., None], 0))
        if q.shape != (*summary.shape[:3], self.attention.embed_dim):
            raise ValueError("query mapping must preserve hand/finger axes and match attention width")
        # 将十指移入 batch 轴，而非 attention 序列轴，防止候选跨指混合。
        q = q.reshape(-1, 1, q.shape[-1])
        kv = local.masked_fill(~local_valid[..., None], 0).flatten(0, 2)
        mask = local_valid.flatten(0, 2)
        usable = summary_valid.flatten() & mask.any(-1)
        output = q.new_zeros(q.shape)
        # 全部候选失效时直接给出无效零输出，避免全掩码 attention 的 NaN。
        if usable.any():
            read, _ = self.attention(q[usable], kv[usable], kv[usable],
                                     key_padding_mask=~mask[usable], need_weights=False)
            # 兼容 Query 映射与 attention 在 autocast 下采用不同输出精度。
            output = output.index_copy(0, usable.nonzero().flatten(), read.to(output.dtype))
        return output.reshape(*summary.shape[:3], -1), usable.reshape(summary.shape[:3])
