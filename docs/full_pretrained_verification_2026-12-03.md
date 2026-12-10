> **2026-12-04 补充：** 最新 `logs/full_pretrained_verification.json` 已是 Small-clip16 的全尺寸数值验证：真实三个主干、16 帧触觉，旧 Stage 1/2 反向与采样通过，未做 optimizer 更新。Small 旧 Stage 2 峰值 allocated 11.3613 GiB；回归日志 `logs/regression_small_clip16.log` 为 48 passed。下方 Tiny 数值是较早历史结果。两套历史测试均不验证 12 月 4 日新提出的“冻结专家预热”训练策略，后者尚待实现和测试。

# 全尺寸预训练模型测试结果

日期：2026-12-03。结论：全尺寸模型的数值前向、反向、冻结规则和动作采样通过；没有执行 optimizer.step、生成训练数据集或进行任务成功率评测。

## 权重与模型

- π₀.₅：使用用户提供的官方 JAX/Orbax `pi05_base`，经 `scripts/convert_pi05_base.py` 和本地固定版本 OpenPI 的官方张量映射转换。转换只允许缺少共享的 PaliGemma lm_head 键，并验证它与词嵌入确实共享存储；无其他 missing/unexpected keys。正式 loader 严格恢复 32 维预训练模型，再显式重新初始化两个 38 维动作投影。
- VGGT：官方 `facebook/VGGT-1B`，revision `860abec7937da0a4c03c41d3c269c366e82abdf9`。发现机器上已有候选文件后，逐字节 SHA256 与官方 Hugging Face LFS 值核对一致，再独立复制到本项目数据盘，复制后再次校验；没有修改其他项目文件。SHA256 为 `d15bf50a8615c8225ed48b51ea5cac673d82442ec0309036df555a053253afe0`。仅加载 aggregator，首轮 H23，不运行预测头。
- LingBot-Touch：真实 Tiny 官方权重，固定版本和哈希见搭建记录；左右手分别编码。
- 动作专家：**18 层、1024 维**。本次没有缩小网络、没有用 VGGT 替身。条件内部宽度 256，输出 `[1,20,1024]`。
- 模型总参数 4,270,785,174；可训练参数 432,881,958。三个主干中只有动作专家参与梯度，视觉语言主干、VGGT 和 LingBot 冻结。

权重路径均在 `/ET3DLAB/revo_tactlie/vggt_tactile_vla/weights/`：`pi05_base_pytorch/model.safetensors`、`vggt_1b/model.pt`、`lingbot_touch_tiny/`。转换源仍保留，模型配置已更新。

## 本次检查及发现的修复

首次 GPU BF16 测试发现逐指注意力输出为 BF16，而 Query 生成的输出容器为 FP32，index_copy 类型不匹配。修复为回填前显式对齐 dtype，保留梯度；局部视觉读取同样做兼容处理。没有关闭 GPU 混合精度或 detach 训练路径来绕过错误。原始失败记录保存在 `logs/full_pretrained_first_attempt.*`。

新增 CPU BF16 回归测试使用原生算子关闭 oneDNN，以兼容本机 CPU 不支持相应 oneDNN BF16 backward 的限制；GPU 测试仍使用 CUDA BF16。共 **42 项测试通过**，有一条与 Intel GPU/oneDNN TF32 可用性有关的提示，不影响通过。按照用户暂不训练的要求，未运行历史 reference training CLI 测试。

实际完整主模型检查：

- 两阶段均输出 20 个有效条件，最终 loss 有限；梯度均为有限值。
- 触觉读出、触觉 Adapter、局部视觉读取、五指融合、交互 Adapter、动作专家及两个动作投影均有非零梯度。
- 冻结模块的 requires_grad 为 False 且没有梯度；优化器分组没有重复或遗漏可训练参数。
- Stage 2 以 10 次 Euler 去噪产生 `[1,50,38]` 动作，前 5 步为 `[1,5,38]`，数值有限。
- Stage 1 图像/任务文本隔离、状态保留及 P/O/A 掩码同时由回归测试覆盖。

## 显存与耗时

设备：NVIDIA GeForce RTX 4090，约 48 GiB 显存。batch=1；VGGT 三路 518×518、VLM 三路 224×224；十帧触觉、每指 32 点。CUDA BF16 autocast。单次同步测量，不是稳定性或吞吐基准。

| 检查 | 耗时 | 峰值已分配显存 |
|---|---:|---:|
| Stage 1 前向＋反向 | 0.915 秒 | 11.07 GiB |
| Stage 2 前向＋反向 | 0.306 秒 | 11.28 GiB |
| Stage 2 全链路编码＋10 步动作采样 | 0.542 秒 | 10.29 GiB |

峰值保留显存达到 11.44 GiB。首次运行的预热影响使两阶段耗时不能直接比较。没有创建或更新 Adam 优化器状态，因此这些数值不是完整训练显存预算；更大 batch 和真实数据流水线仍需另测。

0.542 秒采样耗时高于已选的 5/20=0.25 秒名义重规划间隔。同步暂停仿真可以做算法验证，但目前不能声称达到实时 4 Hz；前缀计算优化、异步调度或去噪步数调整需另行测试，不能在本次检查中擅自改变动作执行步数。

## 验证边界与下一步

本次是**内存中的数值测试输入**，没有使用真实任务标定和归一化，也没有生成/保存训练数据。图像尺寸仅为此次测试设置，不替代待确定的数据预处理契约。新增交互模块及 38 维动作投影仍未训练，输出动作不能直接作为可执行策略。

下一步是实际 Bench2Dex 数据适配：选定相机键与去畸变参数、真实触觉量及 canonical 坐标/归一化、十指模板映射、动作标签时间对齐、数据分组划分和窗口有效性。之后才能评估训练收敛与闭环成功率。

## 重现与证据

```bash
/ET3DLAB/revo_tactlie/revo2_pi05_contact/venv/bin/python scripts/test_full_pretrained_model.py
PYTHONPATH=src:third_party/openpi/src:third_party/lingbot-touch /ET3DLAB/revo_tactlie/revo2_pi05_contact/venv/bin/python -m pytest -q --ignore=tests/test_training_cli.py
```

- `logs/full_pretrained_verification.json`：参数规模、测试结果、梯度、显存、计时和权重路径。
- `logs/full_pretrained_verification.log`：实际测试输出。
- `logs/pi05_conversion.log`：转换过程；数据盘 `pi05_base_pytorch/conversion.json` 保存张量映射源码哈希和键检查。
- `logs/regression_after_full_pretrained.log`：42 项回归结果。
- `logs/bimanual_build_check.json`：配置一致性及仍待确定的数据字段；该脚本未传 --build 时不重复加载模型，其历史测试结果字段另行标记。
