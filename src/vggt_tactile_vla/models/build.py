"""组装入口；缺少预训练权重时明确失败，绝不静默使用随机主干。"""
from pathlib import Path
import torch
from torch import nn
from .vggt_backbone import FrozenVGGTFeatures
from .tactile_readout import FrozenLingBotFeatures
from .bimanual_condition import BimanualConditionEncoder
from .pi05_conditioned import ConditionedPi05
from .bimanual_policy import BimanualTactileVLA


def assemble_policy(vggt, lingbot, pi05, *, hidden_dim, heads, feature_layers=(23,),
                    lingbot_variant='small_clip16', history_frames=16,
                    training_strategy='frozen_expert_warmup', stage=1):
    if not pi05.pi05 or pi05.config.action_dim <= 0 or pi05.config.action_horizon != 50:
        raise ValueError("pi05 requires positive action dimension and horizon 50")
    # 主版本 Small-clip16；保留 Tiny/十帧作为显式对照，不靠猜测权重形状切换模型。
    variants = {'small_clip16': (384, 4, 16), 'tiny': (192, 2, 10)}
    if lingbot_variant not in variants:
        raise ValueError("supported LingBot variants: small_clip16, tiny")
    width, tubelet, frames = variants[lingbot_variant]
    if (lingbot.config.embed_dim, lingbot.config.depth, lingbot.config.tubelet_size,
        tuple(lingbot.config.output_layers), history_frames) != (width, 12, tubelet, (2, 5, 8, 11), frames):
        raise ValueError("LingBot configuration/history disagree with selected variant")
    return BimanualTactileVLA(FrozenVGGTFeatures(vggt, layers=feature_layers),
        FrozenLingBotFeatures(lingbot, history_frames), BimanualConditionEncoder(hidden_dim, heads,
        expert_dim=pi05.action_in_proj.out_features, tactile_dim=lingbot.target_dim,
        feature_layers=feature_layers), ConditionedPi05(pi05, training_strategy=training_strategy, stage=stage))


def load_pi05_for_38_actions(weight_path, *, dtype='bfloat16', robot_action_dims=None):
    from safetensors import safe_open
    from safetensors.torch import load_model
    from openpi.models.pi0_config import Pi0Config
    from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
    path = Path(weight_path)
    if not path.is_file():
        raise FileNotFoundError(f"matched pi05 PyTorch weights required: {path}")
    with safe_open(str(path), framework='pt') as state:
        keys = set(state.keys())
        if 'time_mlp_in.weight' not in keys or 'action_time_mlp_in.weight' in keys:
            raise ValueError("checkpoint is not the expected pi05 architecture")
    # 先按原始 32 维严格恢复，再明确替换两个动作投影，避免宽松加载掩盖其他错误。
    config = Pi0Config(pi05=True, action_dim=32, action_horizon=50, dtype=dtype,
                      pytorch_compile_mode=None)
    base = PI0Pytorch(config)
    unused_head = 'paligemma_with_expert.gemma_expert.lm_head.weight'
    if unused_head not in keys:
        base.paligemma_with_expert.gemma_expert.lm_head = nn.Identity()
    load_model(base, str(path), strict=True)
    width = base.action_in_proj.out_features
    base.action_in_proj = nn.Linear(38, width)
    base.action_out_proj = nn.Linear(width, 38)
    if robot_action_dims is not None:
        from .robot_action_interface import install_robot_interfaces
        install_robot_interfaces(base,robot_action_dims)
    action_dim=max(robot_action_dims.values()) if robot_action_dims else 38
    # 重新构造冻结 dataclass，更新实际前向和采样读取的动作维度。
    base.config = Pi0Config(pi05=True, action_dim=action_dim, action_horizon=50, dtype=dtype,
                           pytorch_compile_mode=None)
    return base


def build_from_local_weights(*, pi05_weights, lingbot_bundle, vggt_weights,
                             hidden_dim, heads, feature_layers=(23,), device='cpu',
                             lingbot_variant='small_clip16', history_frames=16, robot_action_dims=None,
                    training_strategy='frozen_expert_warmup', stage=1):
    paths = [Path(pi05_weights), Path(lingbot_bundle)/'encoder.pt',
             Path(lingbot_bundle)/'config.json', Path(vggt_weights)]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"missing pretrained files: {missing}")
    from tactile_jepa_inference import load_encoder
    from vggt.models.vggt import VGGT
    # 官方完整 checkpoint 可含预测头；只严格加载 aggregator，明确列出不使用的头。
    vggt = VGGT(enable_camera=False, enable_point=False, enable_depth=False, enable_track=False)
    state = torch.load(vggt_weights, map_location='cpu', weights_only=True)
    unused = [key for key in state if not key.startswith('aggregator.')]
    if any(not key.startswith(('camera_head.', 'point_head.', 'depth_head.', 'track_head.')) for key in unused):
        raise ValueError("unexpected VGGT checkpoint keys")
    vggt.aggregator.load_state_dict({k.removeprefix('aggregator.'): v for k, v in state.items()
                                    if k.startswith('aggregator.')}, strict=True)
    pi05 = load_pi05_for_38_actions(pi05_weights, robot_action_dims=robot_action_dims)
    lingbot = load_encoder(lingbot_bundle)
    model = assemble_policy(vggt, lingbot, pi05, hidden_dim=hidden_dim, heads=heads,
                            feature_layers=feature_layers, lingbot_variant=lingbot_variant,
                            history_frames=history_frames, training_strategy=training_strategy, stage=stage).to(device)
    return model
