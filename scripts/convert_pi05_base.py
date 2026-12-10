"""使用固定版本 openpi 的官方张量映射，严格转换 π₀.₅ 权重。"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import shutil

os.environ.setdefault("JAX_PLATFORMS", "cpu")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--openpi-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import torch
    from safetensors.torch import save_model
    from openpi.models.pi0_config import Pi0Config
    from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
    source = args.openpi_root / "examples/convert_jax_model_to_pytorch.py"
    spec = importlib.util.spec_from_file_location("official_converter", source)
    converter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(converter)
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("Conversion output must be empty")
    torch.set_num_threads(4)
    print("Restoring pi05_base on CPU", flush=True)
    params = converter.slice_initial_orbax_checkpoint(str(args.checkpoint), "float32")
    config = Pi0Config(pi05=True, pytorch_compile_mode=None)
    model = PI0Pytorch(config)
    # 动作专家只输出连续动作，不使用词表 LM head；移除官方未使用的头。
    model.paligemma_with_expert.gemma_expert.lm_head = torch.nn.Identity()
    vision, expert_arrays = converter.slice_paligemma_state_dict(
        params["paligemma_params"], model.paligemma_with_expert.paligemma.config)
    expert = converter.slice_gemma_state_dict(
        expert_arrays, converter.openpi.models.gemma.get_config("gemma_300m"),
        num_expert=1, checkpoint_dir="pi05_base", pi05=True)
    projections = {}
    for key in ("action_in_proj", "action_out_proj",
                "time_mlp_in", "time_mlp_out"):
        values = params["projection_params"][key]
        weight, bias = values["kernel"], values["bias"]
        if isinstance(weight, dict):
            weight, bias = weight["value"], bias["value"]
        projections[f"{key}.weight"] = torch.from_numpy(weight).T
        projections[f"{key}.bias"] = torch.from_numpy(bias)
    missing, unexpected = model.load_state_dict({**vision, **expert, **projections}, strict=False)
    tied = "paligemma_with_expert.paligemma.lm_head.weight"
    if set(missing) != {tied} or unexpected:
        raise RuntimeError(f"Incomplete conversion: {missing=}, {unexpected=}")
    pg = model.paligemma_with_expert.paligemma
    assert pg.lm_head.weight.data_ptr() == pg.language_model.embed_tokens.weight.data_ptr()
    args.output.mkdir(parents=True, exist_ok=True)
    save_model(model, str(args.output / "model.safetensors"))
    if (args.checkpoint / 'assets').is_dir():
        shutil.copytree(args.checkpoint / 'assets', args.output / 'assets')
    (args.output / 'config.json').write_text(json.dumps(dict(
        pi05=True, action_dim=config.action_dim, action_horizon=config.action_horizon,
        note='Original pretrained width 32; project loader explicitly adapts action projections to 38.'
    ), indent=2) + '\n')
    report = dict(model="pi05_base", pi05=True, action_dim=config.action_dim,
                  action_horizon=config.action_horizon, source=str(args.checkpoint.resolve()),
                  openpi_revision=subprocess.check_output(
                      ["git", "-C", str(args.openpi_root), "rev-parse", "HEAD"], text=True).strip(),
                  converter_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  missing_tied_keys=missing, unexpected_keys=unexpected)
    (args.output / "conversion.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
