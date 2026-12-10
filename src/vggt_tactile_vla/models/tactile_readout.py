"""冻结官方 LingBot；同指地址读出，左右手共享五个 Query。"""
import torch
from torch import nn


class FrozenLingBotFeatures(nn.Module):
    def __init__(self, encoder, history_frames=16):
        super().__init__()
        if type(history_frames) is not int or history_frames <= 0 or history_frames % encoder.config.tubelet_size:
            raise ValueError("history must contain a positive whole number of encoder tubelets")
        self.history_frames = history_frames
        self.encoder = encoder.requires_grad_(False).eval()

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        return self

    @torch.no_grad()
    def forward(self, signal, coordinates, coverage, modalities):
        # 坐标必须已按官方规范转换；这里不猜测传感器范围或左右手镜像。
        if signal.ndim != 6 or signal.shape[1:] != (2, self.history_frames, 5, 32, 3):
            raise ValueError(f"normalized signal must be B,2,{self.history_frames},5,32,3")
        if coordinates.shape != (2, 5, 32, 3) or coverage.shape != (2, 5, 32):
            raise ValueError("coordinates/coverage must be fixed hand-specific templates")
        if coverage.dtype != torch.bool or len(modalities) != 2:
            raise ValueError("boolean static coverage and two explicit modality routes required")
        if not torch.isfinite(signal).all() or (signal[..., :2].abs() > 1).any() or ((signal[..., 2] < 0) | (signal[..., 2] > 1)).any():
            raise ValueError("LingBot input must be finite normalized XY [-1,1], Z [0,1]")
        for hand, modality in enumerate(modalities):
            if modality in ('visuotactile', 'piezoresistive') and signal[:, hand, ..., :2].count_nonzero():
                raise ValueError("scalar modality requires XY=0 and normalized measurements in Z")
        # 两手分别调用同一冻结编码器，避免跨手混合；支持两手覆盖数量不同。
        return tuple(self.encoder(signal[:, hand], coordinates[hand], coverage[hand],
                                  modality=modalities[hand]) for hand in range(2))


class SharedFingerReadout(nn.Module):
    def __init__(self, input_dim, hidden_dim, heads):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(5, hidden_dim) * 0.02)
        self.norm = nn.LayerNorm(input_dim)
        self.attention = nn.MultiheadAttention(hidden_dim, heads, kdim=input_dim,
                                               vdim=input_dim, batch_first=True)

    def forward(self, features, finger_ids, valid=None):
        # features: B,N,C。候选地址由官方 tokenizer 返回，不能自行猜测展开顺序。
        b, n, _ = features.shape
        if finger_ids.shape != (n,) or finger_ids.dtype != torch.long:
            raise ValueError("finger_ids must be official int64 token addresses [N]")
        if ((finger_ids < 0) | (finger_ids >= 5)).any():
            raise ValueError("finger address out of range")
        if valid is None:
            valid = torch.ones(b, n, dtype=torch.bool, device=features.device)
        if valid.shape != (b, n) or valid.dtype != torch.bool:
            raise ValueError("valid must be B,N bool")
        clean = self.norm(features.masked_fill(~valid[..., None], 0))
        outputs, masks = [], []
        for finger in range(5):
            allowed = valid & (finger_ids[None] == finger)
            usable = allowed.any(-1)
            query = self.queries[finger][None, None].expand(b, 1, -1)
            # 保留零梯度连接，使全无效 minibatch 也可以安全反传。
            out = query * 0
            if usable.any():
                read, _ = self.attention(query[usable], clean[usable], clean[usable],
                                         key_padding_mask=~allowed[usable], need_weights=False)
                # autocast 下 attention 可输出 BF16，而可学习 Query 仍为 FP32。
                # 回填类型对齐保留梯度，不以 detach 或关闭混合精度绕过问题。
                out = out.index_copy(0, usable.nonzero().flatten(), read.to(out.dtype))
            outputs.append(out[:, 0])
            masks.append(usable)
        return torch.stack(outputs, 1), torch.stack(masks, 1)
