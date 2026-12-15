"""Verify training imports resolve from the venv and the pinned project sources."""
import hashlib
import importlib
import importlib.metadata
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]


def main():
    prefix = Path(sys.prefix).resolve()
    if sys.prefix == sys.base_prefix:
        raise RuntimeError('Run this check with .venv/bin/python -I')
    origins = {}
    for name in ('torch', 'torchvision', 'numpy', 'h5py', 'scipy', 'yaml', 'pytest', 'transformers',
                 'jax', 'flax', 'orbax.checkpoint', 'sentencepiece', 'safetensors'):
        module = importlib.import_module(name)
        path = Path(module.__file__).resolve()
        if not path.is_relative_to(prefix):
            raise RuntimeError(f'{name} escaped venv: {path}')
        origins[name] = str(path.relative_to(prefix))
    for name in ('openpi', 'openpi_client', 'tactile_jepa_inference', 'vggt', 'vggt_tactile_vla'):
        module = importlib.import_module(name)
        path = Path(module.__file__).resolve() if module.__file__ else Path(next(iter(module.__path__))).resolve()
        if not path.is_relative_to(ROOT):
            raise RuntimeError(f'{name} resolved outside project: {path}')
        origins[name] = str(path.relative_to(ROOT))
    from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
    from openpi.models.tokenizer import PaligemmaTokenizer
    from transformers.models.siglip import check
    if not check.check_whether_transformers_replace_is_installed_correctly():
        raise RuntimeError('OpenPI Transformers patch check failed')
    record = json.loads((prefix / 'project_environment.json').read_text())
    target = prefix / 'lib/python3.11/site-packages/transformers'
    for patch in record['transformer_patches']:
        if hashlib.sha256((target / patch['file']).read_bytes()).hexdigest() != patch['sha256']:
            raise RuntimeError('Transformer patch hash mismatch')
    print(json.dumps(dict(python=sys.version, prefix=str(prefix), base_prefix=sys.base_prefix,
                          torch=importlib.import_module('torch').__version__,
                          cuda_build=importlib.import_module('torch').version.cuda,
                          imports=origins, patch_files_verified=len(record['transformer_patches'])), indent=2))


if __name__ == '__main__':
    main()
