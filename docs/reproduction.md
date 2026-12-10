# 环境与复现说明

本仓库保存研究原型及首次实验结果，不包含大模型权重、数据、标定产物或 Isaac Sim 安装。脚本仍使用研究机路径；换机器必须先适配路径，不可直接将示例命令当作完整安装器。

## 上游源码

克隆时使用 `--recurse-submodules`；已有克隆执行 `git submodule update --init --recursive`。固定版本见 `.gitmodules` 和 `third_party/` 的 gitlink。

Bench2Dex 官方源码：https://github.com/Bench2Dex/Bench2Dex （实际源地址及锁定版本见 THIRD_PARTY_NOTICES.md）。数据和资产使用各自官方发布版本；当前资产 HF revision 为 bf65215f844d1fca30750e4cc70d7266650abf0a。

## Python 和仿真

训练/推理使用 Python 3.11.17、PyTorch 2.7.1（当前安装版本）；官方仿真使用独立 Isaac Sim 5.1 环境。两进程通过本机 9017 端口通信。OpenPI 的 PyTorch 路线要求其固定版本文档指定的 Transformers 替换实现（含 adaRMSNorm），不能用任意 stock Transformers 替代。

先按上游安装匹配依赖，再 `python -m pip install -e '.[dev]'`。`pyproject.toml` 仅声明基础模块依赖；完整模型还需要 OpenPI、LingBot、VGGT 及其依赖，数据处理需要 h5py、Pillow、opencv-python-headless，视频转码需要 imageio-ffmpeg。

## 必须适配的路径

- `configs/bimanual_pi05.json`：π₀.₅、VGGT、LingBot 权重。
- `src/vggt_tactile_vla/data/bench2dex_dataset.py`：数据、缓存、URDF、标定布局和元数据。
- `scripts/train_bimanual_stage1.py`：tokenizer 缓存及附加 Python 依赖目录。
- `scripts/serve_bench2dex_policy.py` 与 `evaluation/bench2dex_bridge.py`：官方仓库、动作映射和标定布局。
- `scripts/run_bench2dex_evaluation.py`、`evaluate_official_task34.sh`：Bench2Dex、Isaac Python、输出和 Vulkan 配置。
- `scripts/inspect_evaluation_video.py`：视频依赖目录。

`with_project_cuda.sh` 是研究机驱动用户态库不匹配时的局部解决方案。驱动正常的机器不需要复制该机器的库，更不要将未知驱动库写入系统。

## 数据与训练

数据来源为 Bench2Dex task34 的 replay-generalization 示范。按同源轨迹组划分 train/val/test=40/5/5，共 80/10/10 文件。归一化仅使用训练集有效帧。

依次审查 `scripts/data/audit_bench2dex_wine.py`、`calibrate_rh5dg2_lingbot.py`、`prepare_bench2dex_training.py`；TacMap 几何映射是本项目适配，不是 LingBot 官方传感器标定。

```bash
python scripts/train_bimanual_stage1.py --stage 1 --updates 2000 --microbatch 8 --workers 4 --run-name YOUR_STAGE1
python scripts/train_bimanual_stage1.py --stage 2 --initialize-from /YOUR/STAGE1/best.pt --updates 30000 --microbatch 8 --workers 4 --run-name YOUR_STAGE2
```

原实验 Stage 2 计划 30000 步，但按用户要求在 15000 步保存后停止；上面命令不会自动提前停止。有效 batch 为 64，训练超参数记录见 `results/training/`。权重未上传，下载代码不能直接复现当前视频中的策略。

## 官方闭环评测

1. 准备官方任务资产、测试场景锚点和已训练权重。
2. 在模型环境启动 `scripts/serve_bench2dex_policy.py --checkpoint ...`。
3. 在仿真环境执行适配后的 `scripts/evaluate_official_task34.sh`。
4. 用 `scripts/inspect_evaluation_video.py PATH.mp4` 检查录屏并转成 H.264。

启动器动态插入观测/录屏桥接，使用精确文本锚点检查；上游版本变化会拒绝运行，应核对接口而非删除检查。使用官方成功判据，不以离线动作误差替代任务成功率。

## 历史文件

`train_reference.py`、单手 `InteractionModel`、UniVTAC 场景工具及早期文档保留作设计历史。UniVTAC 历史资产没有发布，相关脚本需要另行取得上游资产；当前实验主线为 Bench2Dex 双手模型。旧文档的“尚未训练”等日期状态由当前 README 和评测报告覆盖。
