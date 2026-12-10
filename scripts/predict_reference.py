"""离线生成动作数组，绝不向机器人发送命令。"""
import argparse
from pathlib import Path
import torch

from vggt_tactile_vla import ModelConfig, InteractionModel
from vggt_tactile_vla.data.cached_dataset import interaction_forward
from vggt_tactile_vla.models.reference_policy import ReferenceActionHead


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--sample", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    destination = Path(args.output)
    if destination.exists():
        raise FileExistsError(destination)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = dict(checkpoint["config"])
    # 旧版 checkpoint 没有层配置且始终使用 H23；不能按新的四层默认值加载。
    config.setdefault("feature_layers", [23])
    model = InteractionModel(ModelConfig(**config))
    head = ReferenceActionHead(**checkpoint["head_config"])
    model.load_state_dict(checkpoint["model"])
    head.load_state_dict(checkpoint["head"])
    model.eval()
    head.eval()
    sample = torch.load(args.sample, map_location="cpu", weights_only=True)
    batch = {key: value.unsqueeze(0) for key, value in sample.items()}
    with torch.no_grad():
        result = interaction_forward(model, batch)
        actions = head(result["vla_tokens"], batch["language_tokens"], batch.get("language_valid"))
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"normalized_action_chunk": actions[0], "projected_uv": result["projected_uv"][0],
                "projection_in_frame": result["projection_in_frame"][0],
                "attention_maps": result["attention_maps"][0],
                "null_attention": result["null_attention"][0]}, destination)
    print(f"Saved offline prediction: {destination}")


if __name__ == "__main__":
    main()
