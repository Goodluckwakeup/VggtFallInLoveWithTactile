# VGGT × LingBot-Touch × π₀.₅ 双手操作模型

当前版本采用冻结的 **LingBot-Touch Small-clip16（16 帧历史）** 和双手 UR5＋RH5DG2，三路 RGB（固定、左腕、右腕），通过触觉逐指摘要读取 VGGT 局部几何，再以 **10 个触觉＋10 个交互 token** 条件化 π₀.₅ 动作专家。

**已完成初步模型组装与全尺寸预训练主干联合数值验证；尚未进行真实数据训练及任务评测。** 内部 token 宽度 256，正式动作专家条件宽度 1024，预测 50×38 动作并返回前 5 步执行前缀。

## 当前入口

- [全尺寸预训练验证结果](docs/full_pretrained_verification_2026-12-03.md)：实际 GPU 前向/反向、显存、采样耗时和边界。
- [模型组装与验证说明](docs/model_build_2026-12-03.md)：最新实现状态、接口、测试边界与未完成项。
- [架构决策](docs/architecture_decisions.md)：用户确认的设计历史，后续修订覆盖早期决定。
- [两阶段训练讨论](docs/training_strategy_discussion_2026-12-03.md)：保留历史讨论；当前新旧策略与 CUDA 启动方式见下方更新。
- [当前配置](configs/bimanual_pi05.json)：预训练路径、内部宽度及阶段。
- [组装代码](src/vggt_tactile_vla/models/build.py)：严格加载匹配权重，不用随机主干替代缺失权重。
- [主模型](src/vggt_tactile_vla/models/bimanual_policy.py)：条件编码、动作损失、采样与分组学习率。

## 检查

```bash
python3 scripts/check_bimanual_model.py
PYTHONPATH=src:third_party/openpi/src:third_party/lingbot-touch /ET3DLAB/revo_tactlie/revo2_pi05_contact/venv/bin/python -m pytest -q --ignore=tests/test_training_cli.py
```

检查不会启动正式训练。匹配的 π₀.₅、VGGT 和 LingBot 权重路径已经配置。`python scripts/check_bimanual_model.py --build` 可重新组装；`python scripts/test_full_pretrained_model.py` 可运行 GPU 数值验证。相机标定、触觉规范化和真实数据适配仍需完成。

代码和日志保存在本工程；权重及 checkpoint 位于 `/ET3DLAB/revo_tactlie/vggt_tactile_vla/` 对应目录。Small-clip16、VGGT 官方权重及转换后的 π₀.₅ 权重均已就绪；Tiny 权重保留作对照。用户已自行清理旧 π₀，当前不再依赖它。

## 历史参考代码

`train_reference.py`、`InteractionModel`、`default.json` 和 `v1.py` 是历史原型，不是当前训练入口。原始说明保存在 [历史 README](docs/legacy_reference_readme.md)。旧测试通过不代表当前完整预训练模型已通过验证。

## 2026-12-04：两套训练策略

默认 `configs/bimanual_pi05.json` 使用 `frozen_expert_warmup`：Stage 1 保留完整观测、冻结预训练专家，训练新增条件模块和 38 维动作投影；Stage 2 开放专家。`configs/bimanual_pi05_legacy.json` 保留 `legacy_vlm_mask`：Stage 1 屏蔽图像/任务文本而训练专家，Stage 2 恢复完整输入。两套都冻结 VLM、VGGT、LingBot。

构造器 `build_from_local_weights(..., training_strategy=..., stage=1)` 显式选择；`model.set_stage(2)` 切换阶段。切换阶段后重新生成优化器参数组，不复用旧参数列表。默认不启动训练。

若系统 NVIDIA 用户态库与运行内核不一致，使用项目独立入口：

```bash
bash scripts/with_project_cuda.sh nvidia-smi
bash scripts/with_project_cuda.sh /ET3DLAB/revo_tactlie/revo2_pi05_contact/venv/bin/python scripts/test_full_pretrained_model.py --strategy frozen_expert_warmup
# 对照旧逻辑：同一验证命令改为 --strategy legacy_vlm_mask
```

这些命令只做数值验证，无 optimizer.step，不生成训练数据。详细状态见 [双策略与 CUDA 调试](docs/two_strategies_cuda_2026-12-04.md)。
