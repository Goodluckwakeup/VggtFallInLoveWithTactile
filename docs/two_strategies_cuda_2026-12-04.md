# 双策略实现与 CUDA 调试

日期：2026-12-04。用户要求保留新旧两套逻辑，第一版使用新版，然后完成 CUDA debug。本次仅数值验证，不执行 optimizer.step，不生成训练数据。

## 策略选择

| 行为 | 新版 frozen_expert_warmup（默认） | 旧版 legacy_vlm_mask |
| --- | --- | --- |
| Stage 1 图像/语言 | 保留全部原始输入 | 不输入图像与任务文本，仅保留原生状态前缀 |
| Stage 1 预训练专家与时间 MLP | 冻结 | 训练 |
| Stage 1 新增条件模块 | 训练 | 训练 |
| 38 维随机动作输入/输出投影 | 作为新增模块训练 | 训练 |
| Stage 2 | 完整输入，训练专家与新增模块 | 完整输入，训练专家与新增模块 |
| VLM / VGGT / LingBot | 始终冻结 | 始终冻结 |

保留现有双手结构：每手 5 触觉＋5 交互，合计 20×1024 条件 tokens。没有引入压缩双手 tokens 的额外层。动作投影是在 32→38 接口替换时随机初始化，明确归入新增模块，冻结专家指预训练权重部分。

构建时使用 `build_from_local_weights(..., training_strategy='frozen_expert_warmup', stage=1)`。默认配置 `configs/bimanual_pi05.json` 已选新版，旧版对照配置为 `configs/bimanual_pi05_legacy.json`。`set_stage(stage, training_strategy=None)` 支持阶段切换及显式更换策略，并清除上阶段遗留梯度。更换阶段后必须重新构建优化器参数组；实际训练器的恢复逻辑还需处理新解冻参数的优化器状态。策略应随训练配置保存，不能只凭参数 state_dict 推断。

冻结专家只关闭参数梯度，不关闭其计算图；两类条件仍通过专家收到 flow loss 梯度。预训练 VLM 始终 eval，冻结阶段专家也 eval。新旧策略都保留已有动作损失，没有增加辅助反馈机制。

## CUDA 根因与恢复范围

系统已加载内核模块 580.178.04，但磁盘上用户态 CUDA/NVML 库为 580.196.07，导致 NVML mismatch 和 PyTorch CUDA 初始化错误 804。当前用户无免密 sudo。未替换系统库、卸载内核模块或重启。

从 NVIDIA 官方下载匹配版本：
https://download.nvidia.com/XFree86/Linux-x86_64/580.178.04/NVIDIA-Linux-x86_64-580.178.04.run

只执行 `--extract-only`，将匹配的 libcuda、libnvidia-ml、PTX JIT、NVVM、gpucomp 库存入数据盘：
`/ET3DLAB/revo_tactlie/vggt_tactile_vla/runtime/nvidia-580.178.04/lib`。

下载来源、安装包与库 SHA256 记录于该 runtime 目录下的 `source.json`。`scripts/with_project_cuda.sh` 读取当前内核版本，只给子进程设置对应的 LD_LIBRARY_PATH。将来内核版本变化后不会继续强行加载旧版本：有对应项目库则使用，否则检查系统 nvidia-smi。

```bash
bash scripts/with_project_cuda.sh nvidia-smi
bash scripts/with_project_cuda.sh /ET3DLAB/revo_tactlie/revo2_pi05_contact/venv/bin/python scripts/test_full_pretrained_model.py --strategy frozen_expert_warmup
bash scripts/with_project_cuda.sh /ET3DLAB/revo_tactlie/revo2_pi05_contact/venv/bin/python scripts/test_full_pretrained_model.py --strategy legacy_vlm_mask
```

这是项目进程范围的 CUDA 恢复。普通 shell 中直接调用系统 nvidia-smi 仍可能报原错误；不能声称全机驱动问题已永久修复。系统永久修复需要管理员使用户态库与运行中的内核模块一致。

## 验证

CPU 回归已通过 49 项，覆盖新旧输入规则、冻结参数、跨冻结专家的条件梯度、阶段往返与优化器参数集合。完整 GPU 结果分别记录在 `logs/full_pretrained_frozen_expert_warmup_verification.json` 和 `logs/full_pretrained_legacy_vlm_mask_verification.json`，本文件后续追加实测状态。

容量数值只针对 batch=1 的连通测试，没有 Adam 状态，不能作为最大训练 batch 或任务成功率。首轮超参仍见 `stage1_hyperparameters_2026-12-04.md`；其早前“代码尚未切换、CUDA 不可用”状态已由本次实现和项目启动器覆盖。

## 最终实测结果

两套全尺寸策略的 Stage 1/2 前向反向及 10 步动作采样全部通过，输出 [1,50,38]，执行前缀 [1,5,38]。新 CUDA 入口下回归 49 passed（仅 oneDNN 的非失败警告）。

| 策略 | 全尺寸验证 | Stage 1 峰值 allocated | 专家梯度 L1 |
| --- | --- | --- | --- |
| frozen_expert_warmup | 通过 | 10.423 GiB | 0.000 |
| legacy_vlm_mask | 通过 | 11.152 GiB | 1609.788 |

新策略 Stage 1 中新增各模块及两个动作投影梯度非零、专家参数无梯度；Stage 2 专家梯度恢复。损失与梯度仅是数值连通性诊断，不是训练效果。系统全局环境仍未变更，后续 GPU 命令使用项目启动器。
