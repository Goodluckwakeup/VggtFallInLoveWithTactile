"""One YAML entry for smoke checks and full training. Environment is set before Torch imports."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
# Package __init__ exports model classes and imports Torch. Bootstrap this pure
# configuration module directly so no model runtime is loaded in the launcher.
_spec = importlib.util.spec_from_file_location('training_config_bootstrap',
                                              ROOT / 'src/vggt_tactile_vla/training_config.py')
_config_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_config_module)
DEFAULT = _config_module.DEFAULT
load_training_config = _config_module.load_training_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT)
    parser.add_argument('--mode', choices=('smoke', 'full'), default='smoke')
    parser.add_argument('--stage', type=int, choices=(1, 2), required=True)
    parser.add_argument('--initialize-from', type=Path)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--run-name')
    parser.add_argument('--limit', type=int, help='Smoke tasks only; default from YAML')
    parser.add_argument('--check', action='store_true', help='Validate config and paths without GPU execution')
    args = parser.parse_args()
    config = load_training_config(args.config)
    if args.resume and args.mode == 'smoke':
        parser.error('Smoke verifies save/load internally; --resume belongs to full training')
    if args.initialize_from and args.resume:
        parser.error('--initialize-from and --resume are mutually exclusive')
    runtime = config['runtime']
    env = os.environ.copy()
    env.update(JAX_PLATFORMS=runtime['jax_platforms'], OPENPI_DATA_HOME=runtime['tokenizer_cache'],
               PYTORCH_CUDA_ALLOC_CONF=runtime['cuda_allocator'])
    # Prevent inherited ROS/shared OpenPI/PYTHONPATH from shadowing this repository.
    env['PYTHONPATH'] = os.pathsep.join(str(ROOT / p) for p in (
        'src', 'third_party/openpi/src', 'third_party/openpi/packages/openpi-client/src',
        'third_party/lingbot-touch', 'third_party/vggt'))
    command = [sys.executable, str(ROOT / ('scripts/smoke_pathway26.py' if args.mode == 'smoke'
                                          else 'scripts/train_bench2dex_all.py')),
               '--training-config', str(args.config.resolve()), '--stage', str(args.stage)]
    if args.run_name:
        command += ['--run-name', args.run_name]
    if args.limit is not None:
        if args.mode != 'smoke' or args.limit < 0:
            parser.error('--limit must be nonnegative and used with smoke')
        command += ['--limit', str(args.limit)]
    initial = args.initialize_from
    if args.stage == 2 and not (initial or args.resume):
        settings = config[args.mode]
        initial = Path(settings['checkpoint_root']) / ('stage1.pt' if args.mode == 'smoke'
                                                      else settings['run_name'] + '_stage1/latest.pt')
    for flag, value in (('--initialize-from', initial), ('--resume', args.resume)):
        if value:
            command += [flag, str(value.resolve())]
    required = [config['data']['registry'], config['data']['assets'],
                config['data']['smoke_manifest' if args.mode == 'smoke' else 'full_manifest'],
                config['model']['pi05_weights'], config['model']['vggt_weights'],
                str(Path(config['model']['lingbot_bundle']) / 'encoder.pt'),
                runtime['tokenizer_cache']]
    if initial:
        required.append(str(initial))
    if args.resume:
        required.append(str(args.resume))
    missing = [p for p in required if not Path(p).exists()]
    if args.check:
        print(json.dumps(dict(config=config, command=command, missing_paths=missing), indent=2))
        return 1 if missing else 0
    if missing:
        parser.error('Missing paths: ' + ', '.join(missing))
    return subprocess.call(command, cwd=ROOT, env=env)


if __name__ == '__main__':
    sys.exit(main())
