"""第 45 步：全局/左腕/右腕联合编码后，逐手选择两路局部候选。"""
import torch


def select_hand_local_candidates(features, patch_indices, candidate_valid):
    """features: [B,3,N,D]，固定视角顺序为全局、左腕、右腕。

    patch_indices/valid: [B,2,5,3,K]，由标定投影模块提供。
    输入特征应已完成单层投影或四层融合。本函数不负责鱼眼投影。
    """
    if features.ndim != 4 or features.shape[1] != 3 or features.shape[2] < 1:
        raise ValueError("features must be B,3,N,D with N > 0")
    if (patch_indices.ndim != 5 or patch_indices.shape[:4] != (features.shape[0], 2, 5, 3)
            or patch_indices.dtype != torch.long):
        raise ValueError("patch_indices must be B,2,5,3,K int64")
    if candidate_valid.shape != patch_indices.shape or candidate_valid.dtype != torch.bool:
        raise ValueError("candidate_valid must match patch_indices and be bool")
    # 手轴左、右；视角身份保留原编号，右腕不能误标为左腕。
    view_ids = torch.tensor([[0, 1], [0, 2]], device=features.device)
    selection = view_ids[None, :, None, :, None].expand(
        features.shape[0], 2, 5, 2, patch_indices.shape[-1])
    indices = patch_indices.gather(3, selection)
    valid = candidate_valid.gather(3, selection)
    valid = valid & (indices >= 0) & (indices < features.shape[2])
    batch = torch.arange(features.shape[0], device=features.device)[:, None, None, None, None]
    # 只提取选定两路的邻域，不先构造三路 K/V 再靠 attention mask 排除。
    local = features[batch, selection, indices.clamp(0, features.shape[2] - 1)]
    local = local.masked_fill(~valid[..., None], 0)
    return {
        "local": local.flatten(3, 4),
        "local_valid": valid.flatten(3, 4),
        "view_ids": selection.flatten(3, 4),
        "patch_indices": indices.flatten(3, 4),
    }
