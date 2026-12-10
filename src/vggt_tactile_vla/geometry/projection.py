import math
import torch
from torch import Tensor


def force_components(normal: Tensor, tangent: Tensor, angle: Tensor,
                     normal_sign: float = 1.0) -> Tensor:
    """角度为弧度，从传感器 +x 朝 +y；输出仍在传感器坐标系。

    若传感器轴和指尖轴不重合，调用方需再乘 R_tip_from_sensor。
    normal_sign 应根据“作用在手上的力”及传感器压缩正方向设置。
    """
    if normal_sign not in (-1.0, 1.0):
        raise ValueError("normal_sign must be +1 or -1")
    return torch.stack((tangent * angle.cos(), tangent * angle.sin(),
                        normal_sign * normal), dim=-1)


def patch_centers(grid_size, image_size, device, dtype):
    """按行展开 patch 中心；像素中心坐标为 0..W-1，顺序与特征必须一致。"""
    gh, gw = grid_size
    height, width = image_size
    if min(gh, gw, height, width) <= 0:
        raise ValueError("grid and image sizes must be positive")
    y = (torch.arange(gh, device=device, dtype=dtype) + 0.5) * height / gh - 0.5
    x = (torch.arange(gw, device=device, dtype=dtype) + 0.5) * width / gw - 0.5
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    return torch.stack((xx, yy), -1).reshape(-1, 2)


def project_fingertips(position_base: Tensor, intrinsics: Tensor,
                       camera_from_base: Tensor, image_size):
    """B,F,3 -> B,V,F,2。输入为去畸变且完成裁剪缩放后的相机内参。

    外参是 T_camera<-base，不能误传 T_base<-camera。
    in_frame 仅表示正深度且投影在画面内，不表示无遮挡或发生接触。
    """
    b, f, xyz = position_base.shape
    v = intrinsics.shape[1]
    if xyz != 3 or intrinsics.shape != (b, v, 3, 3):
        raise ValueError("invalid position or intrinsics shape")
    if camera_from_base.shape != (b, v, 4, 4):
        raise ValueError("camera_from_base must be B,V,4,4")
    # 标定运算使用 float32，避免半精度投影及平方距离溢出。
    p, k, t = position_base.float(), intrinsics.float(), camera_from_base.float()
    if not all(torch.isfinite(x).all() for x in (p, k, t)):
        raise ValueError("positions and calibration must be finite")
    camera_points = torch.einsum("bvij,bfj->bvfi", t[..., :3, :3], p)
    camera_points = camera_points + t[..., :3, 3].unsqueeze(2)
    homogeneous = torch.einsum("bvij,bvfj->bvfi", k, camera_points)
    depth = camera_points[..., 2]
    uv = homogeneous[..., :2] / homogeneous[..., 2:].clamp_min(1e-6)
    height, width = image_size
    in_frame = ((depth > 1e-6) & torch.isfinite(uv).all(-1)
                & (uv[..., 0] >= 0) & (uv[..., 0] <= width - 1)
                & (uv[..., 1] >= 0) & (uv[..., 1] <= height - 1))
    # 无效投影返回零位置，并必须配合 in_frame 使用，不能当成左上角真值。
    return torch.where(in_frame[..., None], uv, torch.zeros_like(uv)), in_frame


def projection_bias(uv: Tensor, in_frame: Tensor, grid_size, image_size,
                    sigma_patches=2.0, floor=0.02):
    """输出 B,F,V*N 的软注意力偏置；保留远处特征，不做硬局部裁剪。"""
    if sigma_patches <= 0 or not 0 < floor < 1:
        raise ValueError("invalid spatial prior parameters")
    centers = patch_centers(grid_size, image_size, uv.device, torch.float32)
    gh, gw = grid_size
    height, width = image_size
    patch_wh = uv.new_tensor([width / gw, height / gh])
    delta = (centers[None, None, None] - uv.float().unsqueeze(-2)) / patch_wh
    distance2 = delta.square().sum(-1)
    prior = floor + (1.0 - floor) * torch.exp(-distance2 / (2 * sigma_patches**2))
    bias = prior.log()
    bias = torch.where(in_frame[..., None], bias, math.log(floor))
    # 所有视角都没有有效投影时，退回无位置偏置的全局读取。
    any_in_frame = in_frame.any(dim=1)
    bias = torch.where(any_in_frame[:, None, :, None], bias, torch.zeros_like(bias))
    return bias.permute(0, 2, 1, 3).flatten(2)
