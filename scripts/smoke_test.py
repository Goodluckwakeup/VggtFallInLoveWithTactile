"""运行：python scripts/smoke_test.py；只检查合成数据上的前反向传播。"""
import json
import argparse
import torch
from vggt_tactile_vla import ModelConfig, InteractionModel
from vggt_tactile_vla.data.cached_dataset import interaction_forward
from vggt_tactile_vla.data.synthetic import synthetic_batch
from vggt_tactile_vla.models.reference_policy import ReferenceActionHead


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=("h23", "multilayer"), default="multilayer")
    args = parser.parse_args()
    torch.manual_seed(7)
    torch.set_num_threads(2)
    config = ModelConfig(feature_dim=48, hidden_dim=32, vla_dim=64,
                         num_heads=4, scene_tokens=8, finger_layers=1,
                         feature_layers=(23,) if args.variant == "h23" else (4, 11, 17, 23))
    model = InteractionModel(config)
    head = ReferenceActionHead(64, 24, 7, 3, hidden_dim=32, heads=4)
    batch = synthetic_batch(config)
    result = interaction_forward(model, batch)
    prediction = head(result["vla_tokens"], batch["language_tokens"], batch["language_valid"])
    loss = torch.nn.functional.mse_loss(prediction, batch["action_chunk"])
    loss.backward()
    assert torch.isfinite(loss)
    for module in (model.visual_projection, model.history_encoder, model.local_reader, model.finger_fusion):
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters())
    print(json.dumps({"mode": "synthetic_smoke_only", "variant": args.variant,
                      "vla_tokens": list(result["vla_tokens"].shape),
                      "attention_maps": list(result["attention_maps"].shape),
                      "action_chunk": list(prediction.shape), "loss": loss.item(),
                      "backward": "passed"}, indent=2))


if __name__ == "__main__":
    main()
