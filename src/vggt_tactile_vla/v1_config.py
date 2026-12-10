"""第一版新增模块配置；不覆盖官方 π₀ 的层数、宽度和动作窗口。"""
from dataclasses import asdict, dataclass
import json
from pathlib import Path


@dataclass
class V1Config:
    feature_dim: int = 2048
    feature_layers: tuple[int, ...] = (4, 11, 17, 23)
    hidden_dim: int = 256
    expert_dim: int = 1024
    num_heads: int = 8
    num_fingers: int = 5
    num_views: int = 2
    history_seconds: float = 0.5
    neighborhood_radius: int = 2
    interaction_layers: int = 1
    tactile_attention: bool = True
    relative_position: bool = True
    state_visual_fusion: bool = False
    use_tactile: bool = True
    position_scale: float = 1.0
    velocity_scale: float = 1.0
    angular_velocity_scale: float = 1.0
    force_scale: float = 10.0

    def __post_init__(self):
        self.feature_layers = tuple(self.feature_layers)
        if self.feature_layers not in ((23,), (4, 11, 17, 23)):
            raise ValueError("V1 supports H23 or H4/H11/H17/H23")
        if (self.num_fingers, self.num_views) != (5, 2):
            raise ValueError("V1 uses five fingers and global/side VGGT views")
        if self.hidden_dim <= 0 or self.num_heads <= 0 or self.hidden_dim % self.num_heads:
            raise ValueError("hidden_dim must be positive and divisible by num_heads")
        if self.neighborhood_radius < 1 or self.interaction_layers < 1:
            raise ValueError("neighborhood must contain multiple patches; at least one fusion layer")
        for key in ("feature_dim", "expert_dim", "history_seconds", "position_scale",
                    "velocity_scale", "angular_velocity_scale", "force_scale"):
            if getattr(self, key) <= 0:
                raise ValueError(f"{key} must be positive")

    @classmethod
    def load(cls, path):
        return cls(**json.loads(Path(path).read_text()))

    def to_dict(self):
        return asdict(self)
