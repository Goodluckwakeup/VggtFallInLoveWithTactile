"""当前双手方案的完整条件编码链，不经过历史 GRU 或全场景直通分支。"""
import torch
from torch import nn
from ..geometry.local_neighborhood import fingertip_patch_neighborhood
from ..geometry.projection import project_fingertips
from .tactile_readout import SharedFingerReadout
from .hand_identity import TactileSummaryHandIdentity
from .hand_view_selection import select_hand_local_candidates
from .local_geometry_reader import SharedLocalGeometryReader
from .handwise_fusion import HandwiseInteractionFusion
from .condition_adapters import SharedHandConditionAdapters
from .feature_fusion import MultiLayerFeatureFusion
from .v1 import FingerFusion


class BimanualConditionEncoder(nn.Module):
    def __init__(self, hidden_dim, heads, expert_dim=1024, tactile_dim=1536,
                 visual_dim=2048, feature_layers=(23,)):
        super().__init__()
        if hidden_dim <= 0 or heads <= 0 or hidden_dim % heads:
            raise ValueError("hidden width must divide attention heads")
        if tuple(feature_layers) not in ((23,), (4, 11, 17, 23)):
            raise ValueError("unsupported VGGT feature layers")
        self.feature_layers = tuple(feature_layers)
        self.readout = SharedFingerReadout(tactile_dim, hidden_dim, heads)
        self.hand_identity = TactileSummaryHandIdentity(hidden_dim)
        self.visual = (nn.Sequential(nn.LayerNorm(visual_dim), nn.Linear(visual_dim, hidden_dim))
                       if len(feature_layers) == 1 else
                       MultiLayerFeatureFusion(visual_dim, hidden_dim, feature_layers))
        self.view_identity = nn.Embedding(3, hidden_dim)
        self.relative_position = nn.Sequential(nn.Linear(2, hidden_dim), nn.GELU(),
                                                nn.Linear(hidden_dim, hidden_dim))
        self.reader = SharedLocalGeometryReader(nn.Linear(hidden_dim, hidden_dim),
                         nn.MultiheadAttention(hidden_dim, heads, batch_first=True))
        self.fusion = HandwiseInteractionFusion(FingerFusion(hidden_dim, heads, layers=1))
        def adapter():
            return nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, expert_dim))
        self.adapters = SharedHandConditionAdapters(adapter(), adapter())

    def forward(self, tactile_outputs, features, feature_valid, fingertip_positions,
                fingertip_valid, intrinsics, camera_from_base, grid_size, image_size):
        if len(tactile_outputs) != 2 or features.shape[1] != 3:
            raise ValueError("two tactile hands and three jointly encoded VGGT views required")
        b = features.shape[0]
        if fingertip_positions.shape != (b, 2, 5, 3) or fingertip_valid.shape != (b, 2, 5):
            raise ValueError("tip positions/validity must be B,2,5,3 and B,2,5")
        if fingertip_valid.dtype != torch.bool:
            raise ValueError("tip validity must be boolean")
        if feature_valid.shape != features.shape[:3] or feature_valid.dtype != torch.bool:
            raise ValueError("feature_valid must be B,3,N bool")
        summaries, valid = zip(*(self.readout(out.latent, out.address.finger_id)
                                  for out in tactile_outputs))
        summary_valid = torch.stack(valid, 1)
        summary = self.hand_identity(torch.stack(summaries, 1), summary_valid)
        expanded = feature_valid[..., None] if features.ndim == 4 else feature_valid[..., None, None]
        visual = self.visual(features.masked_fill(~expanded, 0).to(summary.dtype))
        # 投影使用机器人基座系和逐帧外参；K 必须对应 VGGT 缩放裁剪后的针孔图像。
        positions = fingertip_positions.masked_fill(~fingertip_valid[..., None], 0).flatten(1, 2)
        uv, in_frame = project_fingertips(positions, intrinsics, camera_from_base, image_size)
        uv = uv.transpose(1, 2).reshape(b, 2, 5, 3, 2)
        in_frame = in_frame.transpose(1, 2).reshape(b, 2, 5, 3) & fingertip_valid[..., None]
        indices, local_valid, relative = fingertip_patch_neighborhood(uv, in_frame, grid_size, image_size, radius=1)
        selected = select_hand_local_candidates(visual, indices, local_valid)
        # 同一套视角索引用于特征、相对位置和有效性，防止右腕误用左腕坐标。
        view_ids = selected['view_ids']
        view_selection = view_ids.reshape(b, 2, 5, 2, 9)
        relative = relative.gather(3, view_selection[..., None].expand(-1, -1, -1, -1, -1, 2)).flatten(3, 4)
        bi = torch.arange(b, device=features.device)[:, None, None, None]
        patch_valid = feature_valid[bi, view_ids, selected['patch_indices'].clamp_min(0)]
        candidate_valid = selected['local_valid'] & patch_valid
        local = selected['local'] + self.view_identity(view_ids) + self.relative_position(relative.to(summary.dtype))
        local = local.masked_fill(~candidate_valid[..., None], 0)
        interaction, interaction_valid = self.reader(summary, local, summary_valid, candidate_valid)
        interaction = self.fusion(interaction, interaction_valid)
        result = self.adapters(summary, interaction, summary_valid, interaction_valid)
        result.update(projected_uv=uv, local_valid=candidate_valid,
                      local_indices=selected['patch_indices'], view_ids=view_ids)
        return result
