#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
dataset=${1:-../Bench2Dex}
if [[ ! -d "$dataset/teleopdata/dataset" || ! -f "$dataset/download_manifest.json" ]]; then
    echo '请指定含 teleopdata 和 download_manifest.json 的 Bench2Dex 目录' >&2
    exit 1
fi
test -f linux_files.json
if [[ -d venv ]]; then
    if [[ -e .venv || -L .venv ]]; then echo '已有 .venv，请检查目录' >&2; exit 1; fi
    mv venv .venv
fi
test -d .venv
chmod u+x runtime/python311/bin/python3.11
runtime/python311/bin/python3.11 -I - <<'PY'
from pathlib import Path
import os,json
root=Path.cwd()
doc=json.loads(Path('linux_files.json').read_text())
def local(name):
    path=Path(name)
    assert not path.is_absolute() and '..' not in path.parts
    return path
for key,source in sorted(doc['moved'].items(),key=lambda x:len(x[0]),reverse=True):
    p=local('.venv/' + source[5:] if source.startswith('venv/') else source)
    if p.exists():
        dst=p.with_name(local(key).name)
        if dst.exists():raise FileExistsError(dst)
        p.rename(dst)
for key,(source,symbolic) in doc['links'].items():
    p=local(key)
    if symbolic:
        assert not Path(source).is_absolute() and (p.parent/source).resolve().is_relative_to(root)
        if p.is_symlink() and os.readlink(p)==source:continue
        p.symlink_to(source)
    else:
        src=local(source.removeprefix('VggtFallInLoveWithTactile/'))
        if not p.exists():os.link(src,p)
import hashlib
for key,(_,digest,mode) in doc['files'].items():
    p=local(key)
    if not p.is_file():raise FileNotFoundError(p)
    if mode & 0o111:p.chmod(mode|0o600)
    if key.startswith('weights/'):
        with p.open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=digest:raise ValueError('权重校验失败 '+key)
print('Linux links, executables and weights verified')
PY
cfg=configs/training/server.local.yaml
backup=$(mktemp)
cp "$cfg" "$backup"
trap 'cp "$backup" "$cfg"; rm -f "$backup"' EXIT
runtime/python311/bin/python3.11 -I scripts/portable_server.py bootstrap --dataset "$dataset"
cp "$backup" "$cfg"
.venv/bin/python -I -c 'from vggt_tactile_vla.training_config import load_training_config; print(load_training_config("configs/training/server.local.yaml")["full"])'
