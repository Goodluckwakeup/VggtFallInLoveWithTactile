"""历史单手 GRU 原型；当前双手 LingBot/π₀.₅ 主模型见 bimanual_policy.py。

FingerFusion 作为通用单手融合组件继续复用，其余旧结构不代表当前方案。
"""
import math
import torch
from torch import nn

from ..v1_config import V1Config
from ..geometry.projection import patch_centers, project_fingertips
from .feature_fusion import MultiLayerFeatureFusion


class MaskedHistoryEncoder(nn.Module):
    """五指共享参数，但按 B*F 独立递推；每个窗口从零开始。

    无效/填充时刻不更新隐藏状态，避免把缺失数据误当成零力。
    时间偏移作为输入，使模型能够区分相同点数但不同采样间隔。
    """
    def __init__(self, input_dim, hidden_dim, fingers=5):
        super().__init__()
        self.projection = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.GELU(), nn.LayerNorm(hidden_dim))
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.identity = nn.Embedding(fingers, hidden_dim)

    def forward(self, x, valid):
        b, t, f, _ = x.shape
        x = self.projection(x).permute(0, 2, 1, 3).reshape(b * f, t, -1)
        mask = valid.permute(0, 2, 1).reshape(b * f, t)
        hidden = x.new_zeros(1, b * f, self.gru.hidden_size)
        for step in range(t):
            _, candidate = self.gru(x[:, step:step + 1], hidden)
            hidden = torch.where(mask[:, step][None, :, None], candidate, hidden)
        # 第 16 步最终选择 B：身份在 GRU 摘要之后加入，不进入逐时刻输入。
        summary = hidden[0].reshape(b, f, -1) + self.identity.weight[None]
        return summary, valid.any(1)


class FingerFusion(nn.Module):
    def __init__(self, dim, heads, layers=1):
        super().__init__()
        layer = nn.TransformerEncoderLayer(dim, heads, dim * 4, dropout=0.0,
                                          batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)

    def forward(self, tokens, valid):
        # 全部失效时临时开放一个零占位，避免 attention 全掩码产生 NaN；输出仍全无效。
        safe_valid = valid.clone()
        safe_valid[:, 0] |= ~valid.any(-1)
        clean = tokens.masked_fill(~valid[..., None], 0)
        result = self.norm(self.encoder(clean, src_key_padding_mask=~safe_valid))
        return result.masked_fill(~valid[..., None], 0)


class V1ConditionEncoder(nn.Module):
    """输入显式区分局部力、基座位姿与基座速度；内部速度转换到指尖轴。

    batch 字段及时间/有效性约定见 docs/data_generation_requirements.md。
    只读取冻结 VGGT 缓存或特征提取器输出，绝不运行 Point/Depth Head。
    """
    def __init__(self, config: V1Config):
        super().__init__()
        self.config = c = config
        d = c.hidden_dim
        self.visual = (nn.Sequential(nn.LayerNorm(c.feature_dim), nn.Linear(c.feature_dim, d))
                       if len(c.feature_layers) == 1 else
                       MultiLayerFeatureFusion(c.feature_dim, d, c.feature_layers))
        self.view_identity = nn.Embedding(2, d)
        self.relative_position = nn.Sequential(nn.Linear(2, d), nn.GELU(), nn.Linear(d, d))
        # 18 个物理状态量 + 力/位姿有效性各一位 + 一个时间偏移。
        self.query_history = MaskedHistoryEncoder(21, d)
        # 独立触觉路径只有三个局部力分量和时间，不复用 Query 编码器权重。
        self.tactile_history = MaskedHistoryEncoder(4, d)
        self.query_norm = nn.LayerNorm(d)
        self.key_norm = nn.LayerNorm(d)
        self.reader = nn.MultiheadAttention(d, c.num_heads, dropout=0.0, batch_first=True)
        self.null_visual = nn.Parameter(torch.zeros(1, 1, d))
        self.interaction_identity = nn.Embedding(5, d)
        self.interaction_fusion = FingerFusion(d, c.num_heads, c.interaction_layers)
        self.tactile_fusion = FingerFusion(d, c.num_heads, 1) if c.tactile_attention else None
        self.local_fusion = (nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, d),
                                          nn.LayerNorm(d)) if c.state_visual_fusion else None)
        self.interaction_adapter = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, c.expert_dim))
        self.tactile_adapter = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, c.expert_dim))
        self.modality_identity = nn.Embedding(2, c.expert_dim)

    def _history(self, batch, dtype):
        c = self.config
        pos = batch["position"]
        b, t, f, xyz = pos.shape
        if (f, xyz) != (5, 3) or t < 1:
            raise ValueError("position must be B,T,5,3")
        time = batch["time_offsets"]
        if time.shape != (b, t) or not torch.isfinite(time).all():
            raise ValueError("time_offsets must be finite B,T seconds relative to decision time")
        if (time > 1e-6).any() or (time < -c.history_seconds - 1e-6).any():
            raise ValueError("history must be causal and within configured seconds")
        if t > 1 and (time[:, 1:] < time[:, :-1]).any():
            raise ValueError("history must run from old to new")
        proprio_valid = batch.get("proprio_valid", torch.ones(b, t, f, device=pos.device, dtype=torch.bool))
        force_valid = batch.get("force_valid", torch.ones_like(proprio_valid))
        for mask in (proprio_valid, force_valid):
            if mask.shape != (b, t, f) or mask.dtype != torch.bool:
                raise ValueError("history validity must be B,T,5 bool")
        def clean(name, mask, rotation=False):
            value = batch[name]
            expected = (b, t, f, 3, 3) if rotation else (b, t, f, 3)
            if value.shape != expected or not torch.isfinite(value[mask]).all():
                raise ValueError(f"invalid {name} shape or valid values")
            expanded = mask[..., None, None] if rotation else mask[..., None]
            return value.masked_fill(~expanded, 0).float()
        p = clean("position", proprio_valid)
        r = clean("rotation", proprio_valid, rotation=True)
        linear = clean("linear_velocity", proprio_valid)
        angular = clean("angular_velocity", proprio_valid)
        force = clean("force", force_valid)
        if not c.use_tactile:
            force = torch.zeros_like(force)
        # 参考点始终是同一指尖点；只改变速度表达轴，不添加平移。
        rt = r.transpose(-1, -2)
        linear = (rt @ linear.unsqueeze(-1)).squeeze(-1)
        angular = (rt @ angular.unsqueeze(-1)).squeeze(-1)
        rot6 = r[..., :, :2].transpose(-1, -2).flatten(-2)
        age = time[:, :, None, None].expand(b, t, f, 1) / c.history_seconds
        x = torch.cat((p / c.position_scale, rot6, linear / c.velocity_scale,
                       angular / c.angular_velocity_scale, force / c.force_scale,
                       proprio_valid[..., None].float(), force_valid[..., None].float(), age), -1)
        tactile = torch.cat((force / c.force_scale, age), -1)
        query, query_valid = self.query_history(x.to(dtype), proprio_valid | force_valid)
        touch, touch_valid = self.tactile_history(tactile.to(dtype), force_valid)
        return query, query_valid, touch, touch_valid, p[:, -1], proprio_valid[:, -1]

    def forward(self, batch):
        c = self.config
        features = batch["features"]
        multi = len(c.feature_layers) > 1
        if features.ndim != (5 if multi else 4):
            raise ValueError("features must be B,V,N,L,C for multilayer or B,V,N,C for H23")
        if multi and features.shape[-2] != len(c.feature_layers):
            raise ValueError("wrong feature layer count")
        if "feature_layers" not in batch:
            raise ValueError("feature_layers metadata is required")
        layer_ids = torch.as_tensor(batch["feature_layers"], device=features.device)
        if layer_ids.shape[-1] != len(c.feature_layers) or not (layer_ids == layer_ids.new_tensor(c.feature_layers)).all():
            raise ValueError("feature_layers order differs from config")
        b, views, n = features.shape[:3]
        grid, image_size = tuple(batch["grid_size"]), tuple(batch["image_size"])
        if views != 2 or features.shape[-1] != c.feature_dim or n != math.prod(grid):
            raise ValueError("features disagree with view/channel/grid configuration")
        if batch["position"].shape[0] != b:
            raise ValueError("hand and image batch sizes differ")
        valid = batch.get("feature_valid", torch.ones(b, 2, n, device=features.device, dtype=torch.bool))
        if valid.shape != (b, 2, n) or valid.dtype != torch.bool:
            raise ValueError("feature_valid must be B,2,N bool")
        if not torch.isfinite(features[valid]).all():
            raise ValueError("valid VGGT features must be finite")
        dtype = next(self.visual.parameters()).dtype
        expand = valid[..., None, None] if multi else valid[..., None]
        visual = self.visual(features.masked_fill(~expand, 0).to(dtype))
        query, qvalid, touch, tvalid, position, pvalid = self._history(batch, dtype)
        uv, in_frame = project_fingertips(position, batch["intrinsics"], batch["camera_from_base"], image_size)
        in_frame = in_frame & pvalid[:, None]
        gh, gw = grid
        ih, iw = image_size
        # 每个视角仅选投影所在网格周围的固定方形邻域；越界点 masked，不回退全局读取。
        uv = uv.permute(0, 2, 1, 3)  # B,F,V,2
        patch_wh = uv.new_tensor([iw / gw, ih / gh])
        center_index = torch.floor((uv + 0.5) / patch_wh).long()
        extent = torch.arange(-c.neighborhood_radius, c.neighborhood_radius + 1, device=features.device)
        oy, ox = torch.meshgrid(extent, extent, indexing="ij")
        offset = torch.stack((ox, oy), -1).reshape(-1, 2)
        indices_xy = center_index[..., None, :] + offset
        inside = ((indices_xy[..., 0] >= 0) & (indices_xy[..., 0] < gw)
                  & (indices_xy[..., 1] >= 0) & (indices_xy[..., 1] < gh))
        indices = (indices_xy[..., 1] * gw + indices_xy[..., 0]).clamp(0, n - 1)
        bi = torch.arange(b, device=features.device)[:, None, None, None]
        vi = torch.arange(2, device=features.device)[None, None, :, None]
        local = visual[bi, vi, indices]
        local_valid = valid[bi, vi, indices] & inside & in_frame.permute(0, 2, 1)[..., None]
        centers = patch_centers(grid, image_size, features.device, torch.float32)[indices]
        relative = (centers - uv[..., None, :]) / patch_wh
        local = local + self.view_identity.weight[None, None, :, None]
        if c.relative_position:
            local = local + self.relative_position(relative.to(dtype))
        k_count = local.shape[-2]
        context = local.flatten(2, 3).reshape(b * 5, 2 * k_count, c.hidden_dim)
        key_valid = local_valid.flatten(2).reshape(b * 5, -1)
        context = context.masked_fill(~key_valid[..., None], 0)
        # 仅在所有视觉候选失效时开放 null；不让它与正常视觉无谓竞争。
        null_valid = ~key_valid.any(-1, keepdim=True)
        context = torch.cat((context, self.null_visual.expand(b * 5, -1, -1)), 1)
        key_valid = torch.cat((key_valid, null_valid), 1)
        read, weights = self.reader(self.query_norm(query.reshape(b * 5, 1, -1)),
                                    self.key_norm(context), context,
                                    key_padding_mask=~key_valid, need_weights=True)
        read = read.reshape(b, 5, -1)
        if self.local_fusion is not None:
            # 备选连接版本；默认关闭，主版本不把状态残差加回视觉读取结果。
            read = query + self.local_fusion(torch.cat((query, read), -1))
        local_tokens = read + self.interaction_identity.weight[None]
        interaction_valid = qvalid & local_valid.flatten(2).any(-1)
        interaction = self.interaction_fusion(local_tokens, interaction_valid)
        if self.tactile_fusion is not None:
            touch = self.tactile_fusion(touch, tvalid)
        interaction = self.interaction_adapter(interaction) + self.modality_identity.weight[1]
        touch = self.tactile_adapter(touch) + self.modality_identity.weight[0]
        token_valid = torch.cat((tvalid, interaction_valid), 1)
        tokens = torch.cat((touch, interaction), 1).masked_fill(~token_valid[..., None], 0)
        return dict(tokens=tokens, token_valid=token_valid,
                    tactile_tokens=tokens[:, :5], interaction_tokens=tokens[:, 5:],
                    projected_uv=uv, projection_valid=in_frame.permute(0, 2, 1),
                    local_indices=indices, local_valid=local_valid,
                    relative_offsets=relative,
                    attention=weights.reshape(b, 5, -1))
