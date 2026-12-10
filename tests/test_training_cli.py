import json
import os
from pathlib import Path
import subprocess
import sys
import torch
import pytest

from vggt_tactile_vla import ModelConfig
from vggt_tactile_vla.data.synthetic import synthetic_batch


@pytest.mark.parametrize("layer_ids", [(23,), (4, 11, 17, 23)])
def test_train_checkpoint_and_offline_predict(tmp_path, layer_ids):
    """真实走完训练入口、验证、checkpoint 保存与加载；数据是合成的。"""
    root = Path(__file__).resolve().parents[1]
    config = ModelConfig(feature_dim=24, hidden_dim=16, vla_dim=32,
                         num_heads=4, scene_tokens=4, finger_layers=1, feature_layers=layer_ids)
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config.to_dict()))
    for split in ("train", "val"):
        directory = tmp_path / split
        directory.mkdir()
        batch = synthetic_batch(config, batch_size=2)
        for i in range(2):
            torch.save({key: value[i] for key, value in batch.items()}, directory / f"{i}.pt")
    env = {**os.environ, "PYTHONPATH": str(root / "src"), "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}
    output = tmp_path / "run"
    trained = subprocess.run([sys.executable, "scripts/train_reference.py", "--config", str(config_path),
                              "--train-dir", str(tmp_path / "train"), "--val-dir", str(tmp_path / "val"),
                              "--output", str(output), "--epochs", "1", "--batch-size", "2"],
                             cwd=root, env=env, capture_output=True, text=True, timeout=60)
    assert trained.returncode == 0, trained.stderr
    assert (output / "best.pt").exists()
    if layer_ids == (23,):
        # 兼容本工程最初生成的 H23 checkpoint：其 config 中没有 feature_layers。
        legacy = torch.load(output / "best.pt", weights_only=True)
        del legacy["config"]["feature_layers"]
        torch.save(legacy, output / "best.pt")
    metrics = json.loads((output / "metrics.jsonl").read_text())
    assert metrics["val_mse"] >= 0
    predicted = tmp_path / "prediction.pt"
    result = subprocess.run([sys.executable, "scripts/predict_reference.py", "--checkpoint", str(output / "best.pt"),
                             "--sample", str(tmp_path / "val/0.pt"), "--output", str(predicted)],
                            cwd=root, env=env, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    values = torch.load(predicted, weights_only=True)
    assert values["normalized_action_chunk"].shape == (3, 7)
    assert torch.isfinite(values["normalized_action_chunk"]).all()
