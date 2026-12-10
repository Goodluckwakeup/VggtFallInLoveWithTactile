import torch
from torch import nn


class MultiLayerFeatureFusion(nn.Module):
    """按同一个视角、同一个 patch 融合多层主干特征，不运行 DPT 解码器。"""

    def __init__(self, feature_dim, hidden_dim, feature_layers):
        super().__init__()
        self.feature_layers = tuple(feature_layers)
        self.feature_dim = feature_dim
        # 各层统计分布可以不同，因此使用独立的 LayerNorm 和线性投影。
        self.projections = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(feature_dim), nn.Linear(feature_dim, hidden_dim))
            for _ in self.feature_layers
        ])
        self.fusion = nn.Sequential(
            nn.Linear(len(self.feature_layers) * hidden_dim, hidden_dim),
            nn.GELU(), nn.LayerNorm(hidden_dim),
        )

    @property
    def dtype(self):
        return self.projections[0][1].weight.dtype

    def forward(self, features):
        # 层轴在 patch 轴之后；只融合对应 patch，不把层当成额外图像或空间点。
        if features.ndim != 5 or features.shape[-2:] != (len(self.feature_layers), self.feature_dim):
            raise ValueError("multi-layer features must be B,V,N,L,C in configured layer order")
        projected = [projection(features[..., index, :])
                     for index, projection in enumerate(self.projections)]
        return self.fusion(torch.cat(projected, dim=-1))
