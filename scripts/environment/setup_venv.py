"""Create an isolated venv by snapshotting the tested packages or installing their lock."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]


def run(command):
    subprocess.run([str(x) for x in command], check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--python', type=Path, default=Path(sys.executable))
    p.add_argument('--venv', type=Path, default=ROOT / '.venv')
    p.add_argument('--bundle-python', action='store_true', help='Copy the Python base runtime into runtime/python311 (snapshot mode)')
    p.add_argument('--mode', choices=('snapshot', 'install'), default='install')
    p.add_argument('--source-site', type=Path, help='Tested site-packages to copy, snapshot mode only')
    a = p.parse_args()
    if a.venv.exists():
        raise FileExistsError('Refusing to overwrite an existing venv: ' + str(a.venv))
    if a.mode == 'snapshot' and not a.source_site:
        p.error('--source-site is required for snapshot')
    version = subprocess.check_output([str(a.python), '-I', '-c', 'import sys;print(f"{sys.version_info.major}.{sys.version_info.minor}")'], text=True).strip()
    if version != '3.11':
        p.error('The tested environment requires Python 3.11')
    if a.bundle_python:
        if a.mode != 'snapshot':
            p.error('--bundle-python requires snapshot mode')
        source_base = Path(subprocess.check_output([str(a.python), '-I', '-c',
                           'import sys;print(sys.base_prefix)'], text=True).strip())
        bundled = ROOT / 'runtime/python311'
        if bundled.exists():
            raise FileExistsError('Bundled Python already exists: ' + str(bundled))
        (bundled / 'bin').mkdir(parents=True)
        (bundled / 'lib').mkdir()
        shutil.copy2(a.python.resolve(), bundled / 'bin/python3.11')
        for source in (source_base / 'lib').glob('*.so*'):
            if source.is_symlink():
                (bundled / 'lib' / source.name).symlink_to(source.readlink())
            else:
                shutil.copy2(source, bundled / 'lib' / source.name)
        run(['rsync', '-a', '--exclude=site-packages', '--exclude=__pycache__', '--exclude=*.pyc',
             str(source_base / 'lib/python3.11') + '/', str(bundled / 'lib/python3.11') + '/'])
        a.python = bundled / 'bin/python3.11'
    run([a.python, '-I', '-m', 'venv', '--copies', a.venv])
    python = a.venv / 'bin/python'
    site = Path(subprocess.check_output([str(python), '-I', '-c',
                 'import sysconfig;print(sysconfig.get_path("purelib"))'], text=True).strip())
    if a.mode == 'snapshot':
        # Copy regular package files, never symlink to the shared environment.
        # Exclude shared editable sources and their metadata; local sources are registered below.
        run(['rsync', '-a', '--exclude=__pycache__', '--exclude=*.pyc',
             '--exclude=_openpi*.pth', '--exclude=openpi-*.dist-info',
             '--exclude=openpi_client-*.dist-info', str(a.source_site) + '/', str(site) + '/'])
        # pytest was installed separately for the pathway verification.
        test_deps = ROOT / 'runtime/test_deps'
        if test_deps.exists():
            run(['rsync', '-a', '--exclude=__pycache__', '--exclude=bin', str(test_deps) + '/', str(site) + '/'])
    else:
        run([python, '-I', '-m', 'pip', 'install', '--index-url', 'https://pypi.tuna.tsinghua.edu.cn/simple',
             '--extra-index-url', 'https://download.pytorch.org/whl/cu126',
             '-r', ROOT / 'requirements/training.lock.txt'])
    # Official OpenPI modifications are applied only to this venv's private Transformers copy.
    patch = ROOT / 'third_party/openpi/src/openpi/models_pytorch/transformers_replace'
    target = site / 'transformers'
    if not target.is_dir():
        raise FileNotFoundError('transformers missing from venv')
    patched = []
    for source in sorted(patch.rglob('*.py')):
        relative = source.relative_to(patch)
        dest = target / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, dest)
        patched.append(dict(file=str(relative), sha256=hashlib.sha256(dest.read_bytes()).hexdigest()))
    paths = ['src', 'third_party/openpi/src', 'third_party/openpi/packages/openpi-client/src',
             'third_party/lingbot-touch', 'third_party/vggt']
    (site / 'vggt_tactile_project.pth').write_text(''.join(str(ROOT / x) + '\n' for x in paths))
    # A venv normally inherits PYTHONPATH from the shell. Remove common machine-specific paths
    # during project execution via scripts/train.py; do not change the user's shell configuration.
    record = dict(mode=a.mode, base_runtime_bundled=a.bundle_python, source_site=str(a.source_site) if a.source_site else None,
                  python=str(python), include_system_site_packages=False,
                  openpi_revision=subprocess.check_output(['git', '-C', str(ROOT / 'third_party/openpi'),
                                                           'rev-parse', 'HEAD'], text=True).strip(),
                  transformer_patches=patched)
    (a.venv / 'project_environment.json').write_text(json.dumps(record, indent=2) + '\n')
    print('Created:', a.venv)


if __name__ == '__main__':
    main()
