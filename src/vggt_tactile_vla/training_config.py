"""Validated YAML configuration for the current multi-robot training entries."""
import copy
import math
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / 'configs/training/bench2dex.yaml'
# Keep schema independent of the editable default YAML, so typos there also fail.
SCHEMA = {
    'schema_version': int,
    'runtime': dict(seed=int, loader_seed=int, validation_seed=int, threads=int,
                    autocast_dtype=str, trainable_dtype=str, jax_platforms=str,
                    cuda_allocator=str, tokenizer_cache=str),
    'model': dict(pi05_weights=str, vggt_weights=str, lingbot_bundle=str,
                  hidden_dim=int, heads=int, feature_layers=list,
                  lingbot_variant=str, history_frames=int, training_strategy=str),
    'data': dict(raw_root=str, registry=str, assets=str, smoke_manifest=str, full_manifest=str, action_horizon=int),
    'optimizer': dict(betas=list, eps=float, weight_decay=float, foreach=bool,
                      fused=bool, grad_clip=float, expert_lr=float),
    'stages': {i: dict(new_lr=float, warmup_updates=int, updates=int) for i in (1, 2)},
    'smoke': dict(run_name=str, checkpoint_root=str, log_root=str, limit=int),
    'full': dict(run_name=str, checkpoint_root=str, log_root=str, microbatch=int,
                 effective_batch=int, workers=int, max_token_len=int,
                 validation_interval=int, checkpoint_interval=int, stage2_snapshot_interval=int, end_lr_ratio=float),
}


def load_training_config(path=DEFAULT):
    path = Path(path).resolve()
    config = yaml.safe_load(path.read_text())
    # Older offline YAML files receive the new retention policy without changing training.
    if isinstance(config, dict) and isinstance(config.get('full'), dict):
        config['full'].setdefault('stage2_snapshot_interval', 5000)
    if isinstance(config, dict) and isinstance(config.get('data'), dict):
        config['data'].setdefault('raw_root', '../Bench2Dex')
    template = SCHEMA

    def check(value, reference, prefix=''):
        if not isinstance(value, dict):
            raise ValueError(f'{prefix or "configuration"} must be a mapping')
        if set(value) != set(reference):
            raise ValueError(f'{prefix}: missing={set(reference)-set(value)}, unknown={set(value)-set(reference)}')
        for key, expected in reference.items():
            actual = value[key]
            name = f'{prefix}.{key}' if prefix else str(key)
            if isinstance(expected, dict):
                check(actual, expected, name)
            elif expected is bool:
                if type(actual) is not bool:
                    raise ValueError(f'{name} must be boolean')
            elif expected in (int, float):
                if isinstance(actual, bool) or not isinstance(actual, (int, float)) or not math.isfinite(actual):
                    raise ValueError(f'{name} must be finite numeric')
                if expected is int and type(actual) is not int:
                    raise ValueError(f'{name} must be integer')
            elif not isinstance(actual, expected):
                raise ValueError(f'{name} has invalid type')
    check(config, template)
    if config['runtime']['autocast_dtype'] != 'bfloat16' or config['runtime']['trainable_dtype'] != 'float32':
        raise ValueError('Current trainer requires bfloat16 autocast and float32 trainable parameters')
    if any(config['runtime'][k] < 0 for k in ('seed','loader_seed','validation_seed')):
        raise ValueError('Seeds must be nonnegative')
    if config['schema_version'] != 1:
        raise ValueError('Unsupported training configuration schema')
    model, data, full, opt = (config[k] for k in ('model', 'data', 'full', 'optimizer'))
    if model['history_frames'] != 16 or data['action_horizon'] != 50 or model['lingbot_variant'] != 'small_clip16':
        raise ValueError('Current data adapter requires Small-clip16, 16 history frames and 50 actions')
    if model['training_strategy'] != 'frozen_expert_warmup':
        raise ValueError('Unsupported training strategy')
    if model['hidden_dim'] <= 0 or model['heads'] <= 0 or model['hidden_dim'] % model['heads']:
        raise ValueError('hidden_dim must be positive and divisible by heads')
    layers = model['feature_layers']
    if not layers or len(set(layers)) != len(layers) or any(type(i) is not int or not 0 <= i < 24 for i in layers):
        raise ValueError('feature_layers must be unique indices in 0..23')
    if len(opt['betas']) != 2 or any(type(x) not in (int, float) or not 0 <= x < 1 for x in opt['betas']):
        raise ValueError('optimizer.betas must contain two values in [0,1)')
    if opt['foreach'] and opt['fused']:
        raise ValueError('AdamW foreach and fused cannot both be enabled')
    if any(opt[k] <= 0 for k in ('eps', 'grad_clip', 'expert_lr')) or opt['weight_decay'] < 0:
        raise ValueError('Invalid optimizer values')
    if full['microbatch'] < 1 or full['effective_batch'] < 1 or full['effective_batch'] % full['microbatch']:
        raise ValueError('effective_batch must be divisible by microbatch')
    if any(full[k] < 1 for k in ('max_token_len', 'validation_interval', 'checkpoint_interval', 'stage2_snapshot_interval')) or full['workers'] < 0:
        raise ValueError('Invalid loader or checkpoint intervals')
    if not 0 < full['end_lr_ratio'] <= 1 or config['smoke']['limit'] < 0 or config['runtime']['threads'] < 1:
        raise ValueError('Invalid scheduler, smoke limit or thread count')
    for stage in config['stages'].values():
        if stage['updates'] < 1 or stage['warmup_updates'] < 0 or stage['new_lr'] <= 0:
            raise ValueError('Invalid stage settings')
    for section, keys in {'model': ('pi05_weights', 'vggt_weights', 'lingbot_bundle'),
                          'runtime': ('tokenizer_cache',),
                          'data': ('raw_root', 'registry', 'assets', 'smoke_manifest', 'full_manifest'),
                          'smoke': ('checkpoint_root', 'log_root'),
                          'full': ('checkpoint_root', 'log_root')}.items():
        for key in keys:
            value = Path(config[section][key]).expanduser()
            config[section][key] = str(value if value.is_absolute() else ROOT / value)
    return config


def optimizer_kwargs(config):
    options = copy.deepcopy(config['optimizer'])
    return {k: tuple(v) if k == 'betas' else v for k, v in options.items()
            if k in ('betas', 'eps', 'weight_decay', 'foreach', 'fused')}


def resume_settings_match(saved, current):
    """Retention frequency does not change optimizer updates or random state."""
    saved, current = copy.deepcopy(saved), copy.deepcopy(current)
    for config in (saved, current):
        if isinstance(config, dict) and isinstance(config.get('full'), dict):
            config['full'].pop('stage2_snapshot_interval', None)
        # Raw source location is not a training hyperparameter; data fingerprint is checked separately.
        if isinstance(config, dict) and isinstance(config.get('data'), dict):
            config['data'].pop('raw_root', None)
    return saved == current
