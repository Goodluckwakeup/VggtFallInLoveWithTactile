from pathlib import Path
import torch
from torch.utils.data import Dataset

from ..models.interaction import HandHistory


class CachedInteractionDataset(Dataset):
    """每个 .pt 是一个样本的纯 Tensor 字典，格式见 docs/data_contract.md。"""
    def __init__(self, root):
        self.paths = sorted(Path(root).glob("*.pt"))
        if not self.paths:
            raise ValueError(f"no .pt samples found in {root}")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        sample = torch.load(self.paths[index], map_location="cpu", weights_only=True)
        required = {"features", "position", "rotation", "linear_velocity", "angular_velocity",
                    "force", "intrinsics", "camera_from_base", "grid_size", "image_size",
                    "language_tokens", "action_chunk"}
        if not isinstance(sample, dict) or not required.issubset(sample):
            raise ValueError(f"missing fields in {self.paths[index]}")
        if not all(isinstance(value, torch.Tensor) for value in sample.values()):
            raise ValueError("sample must be a Tensor-only dictionary")
        return sample


def interaction_forward(model, batch):
    """统一训练与推理调用；一个 batch 的图像尺寸和 patch 网格必须相同。"""
    layer_ids = batch.get("feature_layers")
    expected = model.config.feature_layers
    if layer_ids is None:
        if len(expected) > 1:
            raise ValueError("multi-layer cached data must include feature_layers")
    else:
        expected_tensor = layer_ids.new_tensor(expected)
        if (layer_ids.shape != (batch["features"].shape[0], len(expected))
                or not (layer_ids == expected_tensor).all()):
            raise ValueError("cached feature_layers disagree with model config or order")
    sizes = {}
    for key in ("grid_size", "image_size"):
        values = batch[key]
        if values.ndim != 2 or values.shape[1] != 2 or not (values == values[:1]).all():
            raise ValueError(f"{key} must be identical B,2 entries within a batch")
        sizes[key] = tuple(int(x) for x in values[0].tolist())
    hand = HandHistory(**{key: batch[key] for key in (
        "position", "rotation", "linear_velocity", "angular_velocity", "force")})
    return model(batch["features"], hand, batch["intrinsics"], batch["camera_from_base"],
                 **sizes, feature_valid=batch.get("feature_valid"))
