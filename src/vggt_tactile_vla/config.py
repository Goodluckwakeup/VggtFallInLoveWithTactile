from dataclasses import asdict, dataclass
import json
from pathlib import Path


@dataclass
class ModelConfig:
    feature_dim: int = 2048
    feature_layers: tuple[int, ...] = (4, 11, 17, 23)
    hidden_dim: int = 256
    vla_dim: int = 1024
    num_heads: int = 8
    num_fingers: int = 5
    num_views: int = 2
    scene_tokens: int = 32
    finger_layers: int = 2
    sigma_patches: float = 2.0
    prior_floor: float = 0.02
    position_scale: float = 1.0
    velocity_scale: float = 1.0
    angular_velocity_scale: float = 1.0
    force_scale: float = 10.0
    use_projection: bool = True
    use_tactile: bool = True

    def __post_init__(self):
        self.feature_layers = tuple(self.feature_layers)
        if (not self.feature_layers or len(set(self.feature_layers)) != len(self.feature_layers)
                or any(type(i) is not int or not 0 <= i < 24 for i in self.feature_layers)):
            raise ValueError("feature_layers must contain unique layer indices in 0..23")
        for name in ("feature_dim", "hidden_dim", "vla_dim", "num_heads",
                     "num_fingers", "num_views", "scene_tokens", "finger_layers"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.hidden_dim % self.num_heads:
            raise ValueError("hidden_dim must be divisible by num_heads")
        if not 0 < self.prior_floor < 1:
            raise ValueError("prior_floor must be between 0 and 1")
        for name in ("sigma_patches", "position_scale", "velocity_scale",
                     "angular_velocity_scale", "force_scale"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")

    @classmethod
    def load(cls, path):
        return cls(**json.loads(Path(path).read_text()))

    def to_dict(self):
        return asdict(self)
