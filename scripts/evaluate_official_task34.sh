#!/usr/bin/env bash
# 官方场景锚点取自测试集；保持官方物理、控制频率和成功判据。
set -euo pipefail
cd /home/wz/vggt_tactile_vla
export VK_ICD_FILENAMES=/ET3DLAB/revo_tactlie/vggt_tactile_vla/runtime/nvidia-580.178.04/project_nvidia_icd.json
exec bash scripts/with_project_cuda.sh /home/shiyc/miniconda3/envs/unitree_sim_env/bin/python -u scripts/run_bench2dex_evaluation.py \
  --task scenes/34_fridge_wine_interhand_pour.yaml --policy-type REMOTE \
  --policy-name VGGT_TACTILE_PI05 --robot-key multi_ur5_rh5dg2_with_flange --remote-port 9017 \
  --enable-rgb --headless --num-episodes 1 --episode-steps 1000 \
  --anchor-hdf5 /ET3DLAB/revo_tactlie/bench2dex/teleopdata/dataset/34_fridge_wine_interhand_pour/replay-generalization/episode_000012.hdf5 \
  --output-dir /home/wz/vggt_tactile_vla/logs/closed_loop/step15000_run1 \
  --kit_args '--portable-root /ET3DLAB/revo_tactlie/vggt_tactile_vla/runtime/isaac --/app/tokens/cache=/ET3DLAB/revo_tactlie/vggt_tactile_vla/runtime/isaac/cache --/app/tokens/data=/ET3DLAB/revo_tactlie/vggt_tactile_vla/runtime/isaac/data --/app/tokens/logs=/ET3DLAB/revo_tactlie/vggt_tactile_vla/runtime/isaac/logs' "$@"
