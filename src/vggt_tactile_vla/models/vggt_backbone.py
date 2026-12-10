import torch
from torch import nn


class FrozenVGGTFeatures(nn.Module):
    """传入已加载权重的官方 VGGT，只保留 aggregator，不运行任何预测头。"""

    def __init__(self, vggt, layers=None, *, layer=None):
        super().__init__()
        self.aggregator = vggt.aggregator
        if layers is not None and layer is not None:
            raise ValueError("pass layers or legacy layer, not both")
        # 保留旧的 layer=23 调用；默认使用四层。单层仍返回 B,V,N,C。
        self.layers = tuple(layers) if layers is not None else ((layer,) if layer is not None else (4, 11, 17, 23))
        if not self.layers or len(set(self.layers)) != len(self.layers):
            raise ValueError("layers must be nonempty and unique")
        self.aggregator.requires_grad_(False)
        self.aggregator.eval()

    def train(self, mode=True):
        super().train(mode)
        # 上层训练时仍锁定 VGGT，避免随机行为或训练模式变化。
        self.aggregator.eval()
        return self

    @torch.no_grad()
    def forward(self, images):
        if images.ndim != 5 or images.shape[2] != 3:
            raise ValueError("images must be B,V,3,H,W in [0,1]")
        p = self.aggregator.patch_size
        if images.shape[-2] % p or images.shape[-1] % p:
            raise ValueError("image dimensions must be divisible by VGGT patch size")
        layers, patch_start = self.aggregator(images)
        selected = []
        for index in self.layers:
            if type(index) is not int or not 0 <= index < len(layers):
                raise ValueError(f"invalid VGGT layer index: {index}")
            tokens = layers[index]
            if tokens is None:
                raise ValueError(f"VGGT layer {index} is not cached by this version")
            # 去掉特殊 tokens，保留原有视角及 patch 顺序，供下游按位置融合。
            selected.append(tokens[:, :, patch_start:, :])
        if any(x.shape != selected[0].shape for x in selected):
            raise ValueError("selected VGGT layer shapes must match")
        patches = selected[0] if len(selected) == 1 else torch.stack(selected, dim=-2)
        grid = (images.shape[-2] // p, images.shape[-1] // p)
        if patches.shape[2] != grid[0] * grid[1]:
            raise ValueError("VGGT patch grid does not match input image size")
        return patches, grid
