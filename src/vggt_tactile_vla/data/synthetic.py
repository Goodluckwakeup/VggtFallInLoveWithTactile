"""仅用于接口和梯度检查；随机数据不代表机器人数据，不用于效果结论。"""
import torch


def synthetic_batch(config, batch_size=2, history=4, language_dim=24, horizon=3, action_dim=7):
    b, t, f, v = batch_size, history, config.num_fingers, config.num_views
    gh, gw, height, width = 4, 4, 56, 56
    position = torch.zeros(b, t, f, 3)
    position[..., 0] = torch.linspace(-0.15, 0.15, f)
    position[..., 2] = 1.0
    k = torch.tensor([[60., 0., 27.5], [0., 60., 27.5], [0., 0., 1.]])
    extrinsic = torch.eye(4).repeat(b, v, 1, 1)
    extrinsic[:, :, 0, 3] = torch.linspace(0, -0.1, v)
    return {
        "feature_layers": torch.tensor(config.feature_layers).repeat(b, 1),
        "features": torch.randn(b, v, gh * gw, len(config.feature_layers), config.feature_dim)
        if len(config.feature_layers) > 1 else torch.randn(b, v, gh * gw, config.feature_dim),
        "feature_valid": torch.ones(b, v, gh * gw, dtype=torch.bool),
        "position": position,
        "rotation": torch.eye(3).repeat(b, t, f, 1, 1),
        "linear_velocity": torch.randn(b, t, f, 3) * 0.01,
        "angular_velocity": torch.randn(b, t, f, 3) * 0.01,
        "force": torch.randn(b, t, f, 3),
        "intrinsics": k.repeat(b, v, 1, 1),
        "camera_from_base": extrinsic,
        "grid_size": torch.tensor([gh, gw]).repeat(b, 1),
        "image_size": torch.tensor([height, width]).repeat(b, 1),
        "language_tokens": torch.randn(b, 6, language_dim),
        "language_valid": torch.ones(b, 6, dtype=torch.bool),
        "action_chunk": torch.randn(b, horizon, action_dim),
    }
