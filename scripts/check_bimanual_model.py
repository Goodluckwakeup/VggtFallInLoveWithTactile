"""检查新版契约与权重；--build 仅组装预训练模型，不训练、不生成数据。"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for path in ('src', 'third_party/openpi/src', 'third_party/vggt', 'third_party/lingbot-touch'):
    sys.path.insert(0, str(ROOT/path))


def check_contracts(root):
    def load(name):
        return json.loads((root/'configs'/name).read_text())
    c = load('bimanual_pi05.json')
    a = load('action_contract.json')
    v = load('camera_contract.json')
    g = load('geometry_contract.json')
    t = load('tactile_history_contract.json')
    s = load('tactile_sampling_contract.json')
    if (a['backbone'], a['action_horizon'], a['action_dim'], a['executed_steps_per_replan']) != ('pi05', 50, 38, 5):
        raise ValueError('action contract disagrees with assembled first model')
    if v['view_order'] != ['global', 'left_wrist', 'right_wrist'] or not v['vggt']['joint_encoding']:
        raise ValueError('camera contract disagrees with model')
    if g['local_neighborhood_radius'] != 1 or c['feature_layers'] not in ([23], [4, 11, 17, 23]):
        raise ValueError('geometry contract disagrees with model')
    if g['feature_projection_dim'] != c['hidden_dim']:
        raise ValueError('confirmed internal widths disagree')
    if s['points_per_finger'] != 32 or s['spatial_aggregation'] != 'none':
        raise ValueError('tactile sampling contract disagrees with model')
    expected = {'small_clip16': (16, 4), 'tiny': (10, 2)}[c['lingbot_variant']]
    if (t['history_frames'], t['tubelet_size'], t['episode_start_padding']) != (*expected, 'repeat_first_frame'):
        raise ValueError('tactile history contract disagrees with model')
    if c['tactile_history_frames'] != t['history_frames']:
        raise ValueError('model and dataset history lengths disagree')
    # 未定字段必须继续作为数据接入的阻塞项显示，不能用假标定悄悄补齐。
    pending = {name: [key for key, value in contract.items() if value is None]
               for name, contract in [('action', a), ('camera', v), ('geometry', g), ('history', t), ('sampling', s)]}
    pending['camera_preprocessing'] = [k for k, val in v['image_preprocessing'].items() if val is None]
    return c, pending


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build', action='store_true')
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    config, pending = check_contracts(ROOT)
    missing = [k for k in ('pi05_weights', 'vggt_weights')
               if not config[k] or not Path(config[k]).is_file()]
    bundle = Path(config['lingbot_bundle'])
    if not all((bundle/name).is_file() for name in ('config.json', 'encoder.pt')):
        missing.append('lingbot_bundle')
    report = dict(contract_check='passed', missing_weights=missing, pending_data=pending,
                  full_pretrained_model_built_this_invocation=False, training_started=False)
    previous = ROOT/f"logs/full_pretrained_{config['training_strategy']}_verification.json"
    if previous.is_file():
        verification = json.loads(previous.read_text())
        report['last_full_pretrained_test'] = {
            'status': verification.get('status'), 'report': str(previous),
            'input_kind': verification.get('input_kind'),
            'matches_training_strategy': verification.get('training_strategy') == config['training_strategy'],
            'matches_current_weight_paths': verification.get('weight_paths') == {
                key: config[key] for key in ('pi05_weights','vggt_weights','lingbot_bundle')},
            'note': 'historical test result; this contract check does not rerun the model'}
    if args.build:
        if missing:
            parser.error(f'缺少匹配权重：{missing}；不会使用随机主干替代')
        from vggt_tactile_vla.models.build import build_from_local_weights
        model = build_from_local_weights(pi05_weights=config['pi05_weights'],
            lingbot_bundle=config['lingbot_bundle'], vggt_weights=config['vggt_weights'],
            hidden_dim=config['hidden_dim'], heads=config['heads'],
            feature_layers=tuple(config['feature_layers']), device=args.device,
            lingbot_variant=config['lingbot_variant'], history_frames=config['tactile_history_frames'])
        model.set_stage(config['stage'], config['training_strategy'])
        report.update(full_pretrained_model_built_this_invocation=True,
                      trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
    logs = Path(config['logs_root'])
    logs.mkdir(parents=True, exist_ok=True)
    (logs/'bimanual_build_check.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
