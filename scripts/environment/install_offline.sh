#!/usr/bin/env bash
set -euo pipefail
disk_dir=$(cd -- "$(dirname -- "$0")" && pwd -P)
dest=${1:?请指定服务器 Linux 磁盘上的新工作目录}
args=()
if [[ $# -gt 1 ]]; then args+=(--dataset "$(realpath "$2")"); fi
mkdir -p "$dest"
dest=$(realpath "$dest")
repo="$dest/VggtFallInLoveWithTactile"
if [[ -e "$repo" ]]; then echo "目录已存在，请选择新位置以保留已有训练记录 $repo" >&2; exit 1; fi
cd "$disk_dir"
sha256sum -c SHA256SUMS
tar -xf training_bundle.tar -C "$dest"
cp -R code/src code/scripts code/configs "$repo/"
cd "$repo"
runtime/python311/bin/python3.11 -I scripts/portable_server.py bootstrap "${args[@]}"
.venv/bin/python -I -c 'from vggt_tactile_vla.training_config import load_training_config; print(load_training_config("configs/training/server.local.yaml")["full"])'
echo "环境检查通过，工程位于 $repo"
