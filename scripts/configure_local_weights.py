"""完整校验下载文件后生成本机路径配置，保留原有实验配置快照。"""
import argparse
import hashlib
import json
from pathlib import Path
import struct

from download_pretrained_weights import ROOT, verify, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT/'weights')
    parser.add_argument('--output', type=Path, default=ROOT/'configs/bimanual_pi05.local.json')
    args = parser.parse_args()
    weights = args.root.resolve()
    manifest_path = ROOT/'configs/pretrained_weights.json'
    manifest = json.loads(manifest_path.read_text())
    verified = []
    for entry in manifest['files']:
        if not verify(weights/entry['path'], entry):
            raise RuntimeError('Missing or invalid weight: '+entry['path'])
        verified.append(dict(path=entry['path'], size=entry['size'], sha256=entry['sha256'], status='verified'))
    with (weights/'pi05_base_pytorch/model.safetensors').open('rb') as source:
        header_size = struct.unpack('<Q', source.read(8))[0]
        if header_size > 16*1024**2:
            raise ValueError('Unexpected safetensors header size')
        header = json.loads(source.read(header_size))
    for key, shape in {'action_in_proj.weight': [1024, 32],
                       'action_out_proj.weight': [32, 1024],
                       'time_mlp_in.weight': [1024, 1024],
                       'time_mlp_out.weight': [1024, 1024]}.items():
        if header.get(key, {}).get('shape') != shape:
            raise ValueError('Unexpected pi05 tensor: '+key)
    if 'action_time_mlp_in.weight' in header:
        raise ValueError('pi0 checkpoint is incompatible with pi05')
    manifest_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    base = json.loads((ROOT/'configs/bimanual_pi05.json').read_text())
    config = {key: base[key] for key in ('architecture', 'hidden_dim', 'heads', 'feature_layers',
              'stage', 'lingbot_variant', 'tactile_history_frames', 'training_strategy')}
    config.update(status='local_pretrained_files_sha256_verified_no_training',
        pi05_weights=str(weights/'pi05_base_pytorch/model.safetensors'),
        vggt_weights=str(weights/'vggt_1b/model.pt'),
        lingbot_bundle=str(weights/'lingbot_touch_small_clip16'),
        weights_root=str(weights), checkpoints_root=str(ROOT/'checkpoints'),
        logs_root=str(ROOT/'logs'), tokenizer_cache_root=str(weights/'tokenizer_cache'),
        pi05_source_format='community_openpi_pytorch_conversion',
        pi05_conversion_status='external_conversion_not_reproduced_locally',
        weights_manifest_sha256=manifest_hash)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, config)
    write_json(weights/'verification_report.json', dict(
        manifest_sha256=manifest_hash, files=verified,
        pi05_header_check=dict(status='passed', tensor_count=len(header)-('__metadata__' in header),
            original_action_dim=32, expert_width=1024, full_network_strict_load=False,
            equivalence_to_official_jax_not_independently_checked=True)))
    print(args.output.resolve())


if __name__ == '__main__':
    main()
