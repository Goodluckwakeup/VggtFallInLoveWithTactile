"""第 48 步：以已校正的指尖投影为中心选择 3×3 patch。"""
import torch
from .projection import patch_centers


def fingertip_patch_neighborhood(uv, projection_valid, grid_size, image_size, radius=1):
    """uv 为 [...,2]，其前缀可为 B,手,指,视角；半径默认 1。

    像素坐标/网格必须对应 VGGT 实际输入。这里只检查画内有效性，
    不判断遮挡或真实接触，也不进行鱼眼校正。
    """
    if uv.shape[-1] != 2 or projection_valid.shape != uv.shape[:-1] or projection_valid.dtype != torch.bool:
        raise ValueError("uv and boolean projection_valid shapes disagree")
    if not isinstance(radius, int) or radius < 0:
        raise ValueError("radius must be a nonnegative integer")
    gh, gw = grid_size
    height, width = image_size
    centers = patch_centers(grid_size, image_size, uv.device, torch.float32)
    p = uv.float()
    valid = (projection_valid & torch.isfinite(p).all(-1)
             & (p[..., 0] >= 0) & (p[..., 0] <= width - 1)
             & (p[..., 1] >= 0) & (p[..., 1] <= height - 1))
    p = p.masked_fill(~valid[..., None], 0)
    size = p.new_tensor([width / gw, height / gh])
    center = torch.floor((p + 0.5) / size).long()
    step = torch.arange(-radius, radius + 1, device=p.device)
    dy, dx = torch.meshgrid(step, step, indexing="ij")
    xy = center[..., None, :] + torch.stack((dx, dy), -1).reshape(-1, 2)
    inside = (valid[..., None] & (xy[..., 0] >= 0) & (xy[..., 0] < gw)
              & (xy[..., 1] >= 0) & (xy[..., 1] < gh))
    indices = xy[..., 1] * gw + xy[..., 0]
    # 越界候选用 -1 和有效性 mask 表示，不将其变成重复边缘 patch。
    indices = indices.masked_fill(~inside, -1)
    relative = (centers[indices.clamp_min(0)] - p[..., None, :]) / size
    return indices, inside, relative.masked_fill(~inside[..., None], 0)
