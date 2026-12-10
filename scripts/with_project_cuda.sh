#!/usr/bin/env bash
# 只为本次命令选择与已加载内核模块一致的用户态库，不修改系统库或 shell 配置。
set -euo pipefail
if [ "$#" -eq 0 ]; then
    echo "用法：bash scripts/with_project_cuda.sh <命令> [参数...]" >&2
    exit 2
fi
task_driver_version=$(sed -n 's/.*Kernel Module  *\([0-9.]*\).*/\1/p' /proc/driver/nvidia/version)
task_driver_root="/ET3DLAB/revo_tactlie/vggt_tactile_vla/runtime/nvidia-${task_driver_version}/lib"
if [ -f "${task_driver_root}/libcuda.so.1" ] && [ -f "${task_driver_root}/libnvidia-ml.so.1" ]; then
    export LD_LIBRARY_PATH="${task_driver_root}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
elif ! nvidia-smi >/dev/null 2>&1; then
    echo "CUDA 驱动仍不匹配，且缺少当前内核 ${task_driver_version} 的项目专用库。" >&2
    exit 1
fi
exec "$@"
