"""训练参考动作头及交互模块；不是已有预训练 VLA 的后训练脚本。"""
import argparse
import json
from pathlib import Path
import torch
from torch.utils.data import DataLoader

from vggt_tactile_vla import ModelConfig, InteractionModel
from vggt_tactile_vla.data.cached_dataset import CachedInteractionDataset, interaction_forward
from vggt_tactile_vla.models.reference_policy import ReferenceActionHead


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.json")
    parser.add_argument("--train-dir", required=True)
    parser.add_argument("--val-dir", required=True)
    parser.add_argument("--output", default="outputs/reference")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--no-projection", action="store_true")
    parser.add_argument("--no-tactile", action="store_true")
    args = parser.parse_args()
    if Path(args.train_dir).resolve() == Path(args.val_dir).resolve():
        raise ValueError("train and validation directories must differ")
    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0:
        raise ValueError("epochs, batch-size and lr must be positive")
    torch.manual_seed(args.seed)
    config = ModelConfig.load(args.config)
    config.use_projection = config.use_projection and not args.no_projection
    config.use_tactile = config.use_tactile and not args.no_tactile
    datasets = {"train": CachedInteractionDataset(args.train_dir), "val": CachedInteractionDataset(args.val_dir)}
    loaders = {split: DataLoader(data, batch_size=args.batch_size, shuffle=split == "train")
               for split, data in datasets.items()}
    sample = datasets["train"][0]
    head_config = dict(token_dim=config.vla_dim, language_dim=sample["language_tokens"].shape[-1],
                       action_dim=sample["action_chunk"].shape[-1], horizon=sample["action_chunk"].shape[0],
                       hidden_dim=config.hidden_dim, heads=config.num_heads)
    model = InteractionModel(config).to(args.device)
    head = ReferenceActionHead(**head_config).to(args.device)
    parameters = list(model.parameters()) + list(head.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=args.lr)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    # 防止无意覆盖已有实验。恢复训练尚未实现，应使用新的输出目录。
    if (output / "best.pt").exists() or (output / "metrics.jsonl").exists():
        raise FileExistsError("output contains a previous run; choose a new directory")
    (output / "config.json").write_text(json.dumps(config.to_dict(), indent=2))
    (output / "run.json").write_text(json.dumps(vars(args), indent=2))
    best = float("inf")
    for epoch in range(args.epochs):
        metrics = {"epoch": epoch + 1}
        for split, loader in loaders.items():
            training = split == "train"
            model.train(training)
            head.train(training)
            total, count = 0., 0
            with torch.set_grad_enabled(training):
                for batch in loader:
                    batch = {k: v.to(args.device) for k, v in batch.items()}
                    result = interaction_forward(model, batch)
                    actions = head(result["vla_tokens"], batch["language_tokens"], batch.get("language_valid"))
                    if actions.shape != batch["action_chunk"].shape:
                        raise ValueError("inconsistent action dimensions")
                    loss = torch.nn.functional.mse_loss(actions, batch["action_chunk"])
                    if not torch.isfinite(loss):
                        raise ValueError("nonfinite loss: check features, language, actions and calibration")
                    if training:
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(parameters, 1.0)
                        optimizer.step()
                    size = actions.shape[0]
                    total += loss.item() * size
                    count += size
            metrics[f"{split}_mse"] = total / count
        if metrics["val_mse"] < best:
            best = metrics["val_mse"]
            torch.save({"model": model.state_dict(), "head": head.state_dict(),
                        "config": config.to_dict(), "head_config": head_config,
                        "epoch": epoch + 1, "val_mse": best}, output / "best.pt")
        with (output / "metrics.jsonl").open("a") as stream:
            stream.write(json.dumps(metrics) + "\n")
        print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
