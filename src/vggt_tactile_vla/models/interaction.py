from dataclasses import dataclass
import math
import torch
from torch import Tensor, nn

from ..config import ModelConfig
from ..geometry.projection import patch_centers, project_fingertips, projection_bias
from .feature_fusion import MultiLayerFeatureFusion


@dataclass
class HandHistory:
    """时间由旧到新。长度一致、已同步；坐标及单位见 docs/data_contract.md。"""
    position: Tensor          # B,T,F,3，基座坐标，米
    rotation: Tensor          # B,T,F,3,3，R_base<-tip
    linear_velocity: Tensor   # B,T,F,3，基座坐标，米/秒
    angular_velocity: Tensor  # B,T,F,3，基座坐标，弧度/秒
    force: Tensor             # B,T,F,3，各指尖局部坐标，牛顿

    def normalized(self, c):
        shape = self.position.shape
        if len(shape) != 4 or shape[1] < 1 or shape[2:] != (c.num_fingers, 3):
            raise ValueError("position must be B,T,F,3 with nonempty history")
        if self.rotation.shape != (*shape[:-1], 3, 3):
            raise ValueError("rotation must be B,T,F,3,3")
        for x in (self.linear_velocity, self.angular_velocity, self.force):
            if x.shape != shape:
                raise ValueError("velocity and force must match position shape")
        # 力、速度统一在当前时刻各自的指尖轴下表达，位姿仍用基座坐标。
        rt = self.rotation.transpose(-1, -2)
        linear = (rt @ self.linear_velocity.unsqueeze(-1)).squeeze(-1)
        angular = (rt @ self.angular_velocity.unsqueeze(-1)).squeeze(-1)
        # 旋转矩阵的前两列按列展开为 6D，避免欧拉角跳变。
        rot6 = self.rotation[..., :, :2].transpose(-1, -2).flatten(-2)
        force = self.force if c.use_tactile else torch.zeros_like(self.force)
        state = torch.cat((self.position / c.position_scale, rot6,
                           linear / c.velocity_scale, angular / c.angular_velocity_scale,
                           force / c.force_scale), -1)
        if not torch.isfinite(state).all():
            raise ValueError("hand state contains nonfinite values")
        return state  # 3 + 6 + 3 + 3 + 3 = 18


class CrossAttention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.attention = nn.MultiheadAttention(dim, heads, dropout=0.0, batch_first=True)
        self.query_norm = nn.LayerNorm(dim)
        self.key_norm = nn.LayerNorm(dim)

    def forward(self, query, context, valid, bias=None):
        b, nq, _ = query.shape
        nk = context.shape[1]
        additive = query.new_zeros(b, nq, nk) if bias is None else bias.to(query.dtype)
        additive = additive.masked_fill(~valid[:, None, :], float("-inf"))
        additive = additive[:, None].expand(-1, self.heads, -1, -1).reshape(b * self.heads, nq, nk)
        # 使用有限的 null token 避免全部图像特征无效时 softmax 产生 NaN。
        return self.attention(self.query_norm(query), self.key_norm(context), context,
                              attn_mask=additive, need_weights=True,
                              average_attn_weights=True)


class InteractionModel(nn.Module):
    """主线：场景特征 -> 各指交互 -> 五指融合；场景与手状态均保留直接路径。"""
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = c = config
        d = c.hidden_dim
        # 单层版保留原有结构及参数键，支持读取早期 H23 checkpoint。
        # 四层版用独立投影再逐 patch 拼接融合；该模块可训练，VGGT 仍冻结。
        if len(c.feature_layers) == 1:
            self.visual_projection = nn.Sequential(nn.LayerNorm(c.feature_dim), nn.Linear(c.feature_dim, d))
        else:
            self.visual_projection = MultiLayerFeatureFusion(c.feature_dim, d, c.feature_layers)
        self.image_position = nn.Sequential(nn.Linear(2, d), nn.GELU(), nn.Linear(d, d))
        self.view_embedding = nn.Embedding(c.num_views, d)
        self.state_projection = nn.Sequential(nn.Linear(18, d), nn.GELU(), nn.LayerNorm(d))
        self.history_encoder = nn.GRU(d, d, batch_first=True)
        self.finger_embedding = nn.Embedding(c.num_fingers, d)
        self.local_reader = CrossAttention(d, c.num_heads)
        self.local_fusion = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, d))
        self.local_norm = nn.LayerNorm(d)
        layer = nn.TransformerEncoderLayer(d, c.num_heads, 4 * d, dropout=0.0,
                                          batch_first=True, norm_first=True)
        self.finger_fusion = nn.TransformerEncoder(layer, c.finger_layers, enable_nested_tensor=False)
        self.finger_norm = nn.LayerNorm(d)
        self.scene_queries = nn.Parameter(torch.randn(c.scene_tokens, d) * 0.02)
        self.scene_reader = CrossAttention(d, c.num_heads)
        self.null_visual = nn.Parameter(torch.zeros(1, 1, d))
        self.output_projection = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, c.vla_dim))

    def forward(self, features, hand: HandHistory, intrinsics, camera_from_base,
                grid_size, image_size, feature_valid=None):
        c = self.config
        multilayer = len(c.feature_layers) > 1
        if multilayer:
            if features.ndim != 5 or features.shape[-2] != len(c.feature_layers):
                raise ValueError("multi-layer config requires B,V,N,L,C features")
        elif features.ndim != 4:
            raise ValueError("single-layer config requires B,V,N,C features")
        b, v, n = features.shape[:3]
        channels = features.shape[-1]
        if (v, channels) != (c.num_views, c.feature_dim) or n != math.prod(grid_size):
            raise ValueError("feature dimensions disagree with config or grid")
        if hand.position.shape[0] != b:
            raise ValueError("hand and feature batch sizes differ")
        if feature_valid is None:
            feature_valid = torch.ones((b, v, n), device=features.device, dtype=torch.bool)
        if feature_valid.shape != (b, v, n) or feature_valid.dtype != torch.bool:
            raise ValueError("feature_valid must be a B,V,N bool tensor")
        if not torch.isfinite(features[feature_valid]).all():
            raise ValueError("valid features must be finite")
        # padding/失效特征先清零，防止 masked NaN 经由 value 投影污染结果。
        mask = feature_valid[..., None, None] if multilayer else feature_valid[..., None]
        features = features.masked_fill(~mask, 0)
        dtype = self.visual_projection.dtype if multilayer else self.visual_projection[1].weight.dtype
        visual = self.visual_projection(features.to(dtype))
        centers = patch_centers(grid_size, image_size, features.device, dtype)
        height, width = image_size
        normalized_uv = 2 * (centers + 0.5) / centers.new_tensor([width, height]) - 1
        visual = (visual + self.image_position(normalized_uv)[None, None]
                  + self.view_embedding.weight[None, :, None])
        visual = visual.flatten(1, 2)
        visual = torch.cat((visual, self.null_visual.expand(b, -1, -1)), 1)
        valid = torch.cat((feature_valid.flatten(1), torch.ones(b, 1, device=features.device, dtype=torch.bool)), 1)

        # 每根手指独立编码历史；GRU 权重共享，身份 embedding 区分五指。
        state = self.state_projection(hand.normalized(c).to(dtype))
        t = state.shape[1]
        sequences = state.permute(0, 2, 1, 3).reshape(b * c.num_fingers, t, c.hidden_dim)
        _, hidden = self.history_encoder(sequences)
        finger_state = hidden[-1].reshape(b, c.num_fingers, c.hidden_dim)
        finger_state = finger_state + self.finger_embedding.weight[None]

        uv, in_frame = project_fingertips(hand.position[:, -1], intrinsics, camera_from_base, image_size)
        bias = None
        if c.use_projection:
            bias = projection_bias(uv, in_frame, grid_size, image_size, c.sigma_patches, c.prior_floor)
            # null 是“没有可用视觉证据”的退路，不给它中心区域的优先权。
            null_bias = torch.where(in_frame.any(1), math.log(c.prior_floor), 0.0)[..., None]
            bias = torch.cat((bias, null_bias), -1)
        read, attention = self.local_reader(finger_state, visual, valid, bias)
        # 不能仅把 attention 输出当成交互状态；残差明确保留力与运动。
        local = self.local_norm(finger_state + self.local_fusion(torch.cat((finger_state, read), -1)))
        fingers = self.finger_norm(self.finger_fusion(local))
        global_hand = fingers.mean(1, keepdim=True)
        scene, _ = self.scene_reader(self.scene_queries[None].expand(b, -1, -1), visual, valid)
        # 场景、五指、整体手物关系、原始手状态四条路径一起交给 VLA。
        tokens = self.output_projection(torch.cat((scene, fingers, global_hand, finger_state), 1))
        return {
            "vla_tokens": tokens,
            "scene_tokens": scene,
            "local_tokens": local,
            "finger_tokens": fingers,
            "global_hand_token": global_hand,
            "hand_state_tokens": finger_state,
            "attention_maps": attention[..., :-1].reshape(b, c.num_fingers, v, *grid_size),
            "null_attention": attention[..., -1],
            "projected_uv": uv,
            "projection_in_frame": in_frame,
        }
