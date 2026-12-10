> **Small-clip16 更新（2026-12-03，第 58 步）：** 用户已确认主版本从 Tiny/十帧升级为 Small-clip16/十六帧。触觉特征输入变为 1536 维，内部 256 和专家条件 20×1024 不变。旧 Tiny 验证日志另存 `logs/full_pretrained_tiny_verification.*`；本文件较早的 Tiny/十帧说明为历史状态。最终测试结果见全尺寸报告。

> **全尺寸验证更新（2026-12-03）：** 三个真实预训练主干已严格加载，18 层/1024 维 π₀.₅ 动作专家的 Stage 1/2 前向反向及 10 步动作采样通过，42 项回归测试通过。修复了 BF16 回填类型不一致问题。数据接入与任务效果尚未验证；详见 [全尺寸测试报告](full_pretrained_verification_2026-12-03.md)。以下较早的“权重待配置/仅小尺寸验证”描述是历史状态。

# 当前模型初步搭建与验证

日期：2026-12-03。用户要求先搭建模型，不启动正式训练、不生成训练数据。

## 审计结论与本次修复

本次开始前：默认导出的 InteractionModel、train_reference.py、README 和 default.json 仍为单手 GRU/全场景直通原型；v1.py 也是单手两相机 GRU 版本。第 40–56 步新增模块与契约大多尚未组装，不能称为完成新版模型。原有 33 项非训练 CLI 测试通过，并不能证明最新架构已实现。

本次新增独立的当前主模型路径，不删除历史参考实验。入口为 models/build.py 与 scripts/check_bimanual_model.py。以下标记“已实现”均指代码组装与已描述测试，不代表完整规模预训练模型已在真实机器人数据上运行。

## 当前链路

```text
三路已预处理 RGB → 冻结 VGGT aggregator → H23（保留四层对照）
                                              ↓
当前指尖基座坐标 + 三相机逐帧外参/K → 指尖投影 → 每视角 3×3 邻域
                                              ↓
                  左手只读全局/左腕，右手只读全局/右腕
                                              ↓
归一化双手触觉 → 冻结 LingBot Tiny，各手分别编码 10 帧×5 指×32 点
                         ↓ 官方 finger_id 地址
                 共享逐指注意力读出：每指一个摘要
                         ↓ 加手别身份
             ┌───────────┴────────────────────┐
             ↓                                ↓
        触觉 Adapter               Q → 局部视觉 Cross-Attention
             ↓                                ↓
       10 个触觉 token                 单层五指 Self-Attention
             │                       两手分别调用、参数共享
             │                                ↓
             │                          交互 Adapter
             │                                ↓
             └─────────────── 10 个交互 token ─┘
                                      ↓
原生 π₀.₅ 视觉语言/状态前缀 → 条件化 π₀.₅ 动作专家
                                      ↓
                              50×38 动作，取前 5 步
```

没有运动 GRU、全局 VGGT 直通、整手额外摘要、触觉强制残差或额外触觉 self-attention。保留参数共享的两类 Adapter；不跨手做五指融合，双手协调交给专家。

## 实现文件

| 文件 | 内容 |
|---|---|
| `models/tactile_readout.py` | 官方 LingBot 冻结封装、固定两手输入验证、5 个共享 Query、按官方地址逐指读出 |
| `models/bimanual_condition.py` | 读出到 20 条件的完整组装、投影、三视角身份、相对二维位置、按手选择候选、共享单层融合 |
| `models/pi05_conditioned.py` | 真实 OpenPI 前缀/动作嵌入接口、P/O/A 掩码、flow matching 损失、Euler 采样、Stage 1/2 |
| `models/bimanual_policy.py` | 冻结主干到动作预测的主模型；分组学习率接口；返回完整 50 步及前 5 步 |
| `models/build.py` | 严格本地权重加载及组装，不默默退回随机主干 |
| `configs/bimanual_pi05.json` | 当前独立配置及数据盘路径；缺失权重路径为 null |
| `scripts/check_bimanual_model.py` | 校验确认过的契约，报告未定字段；可选仅组装预训练模型 |

内部宽度 256 已经用户确认。8 heads、LayerNorm+Linear Adapter 作为可配置工程默认，尚未逐项确认，也不代表最优超参数。送入正式专家时仍为 `[B,20,1024]`。小尺寸测试另用较窄维度降低验证成本。

## Stage 1/2

`set_stage(1)` 使用官方 tokenizer 对空任务文本与同一归一化状态构造前缀，不执行 VLM 图像嵌入，不读取含任务文本的 prompt。VGGT 图像继续正常输入。这样避免已经混合图像/语言的 VLM 状态位置泄漏被屏蔽的信息。

`set_stage(2)` 恢复三路 VLM 图像与原任务/状态 prompt。两个阶段都训练专家和新增模块，冻结 VLM/VGGT/LingBot；尚未确认的进一步解冻不自动实施。优化器参数组显式区分预训练专家和新增模块（包括重新初始化的动作投影），学习率由调用方提供。没有 optimizer.step、阶段自动切换或正式数据训练循环。

P/O/A 注意力：P 只读 P，O 读 P/O，A 读 P/O/A；区块内部双向可见。未提供“条件 KV 可跨去噪步直接缓存”的优化：专家 adaRMSNorm 会使条件位置也依赖流时间，初版每个去噪步显式重算 Transformer，仅复用输入嵌入。不能据此承诺实时 4 Hz。

## 权重和源码

LingBot 推理源码：`third_party/lingbot-touch`，提交 `dec8025b212e7099b235cc2ef13a4921a7e59545`。未修改官方实现。它公开声明的环境版本与本机不同，本次实际验证了本机推理可执行，未宣称正式环境完全匹配。

LingBot Tiny 权重：`/ET3DLAB/revo_tactlie/vggt_tactile_vla/weights/lingbot_touch_tiny/`，固定 HF revision `f23969ccd4b6bba2163e69cc05a577455a075fe9`；encoder.pt 为 21,859,018 bytes，SHA256 `ddb8b435963348fff5b8a83bb48f995978dc8841d82f87be007c775bf5a88055`。按官方 load_encoder 严格加载。config、权重及 source.json 同目录。

π₀.₅ 和 VGGT 的当前配置权重路径尚未提供；未将已有 pi0-base 当作 π₀.₅，未删除或修改它。π₀.₅ loader 先以原始 32 维严格恢复，然后明确重建 38 维动作输入/输出投影；其余不匹配不允许忽略。VGGT 只加载 aggregator，忽略的键必须属于四个已知预测头，不执行预测头。

## 验证范围

本次最终执行结果：**41 项通过**，未运行历史训练 CLI 测试。日志位于 `logs/bimanual_verification_2026-12-03.json`；配置检查结果位于 `logs/bimanual_build_check.json`。

新增测试覆盖：H23/四层条件编码、逐指地址隔离、局部左右视角隔离、全无效视觉、不含 NaN、两路条件梯度到共享读出、P/O/A 掩码、Stage 1 输入隔离与状态保留、真实 OpenPI joint-attention/adaRMSNorm/flow loss/Euler 采样、严格权重适配、优化器参数不重复不遗漏。

整链测试使用真实 LingBot Tiny 权重、缩小宽度/层数/词表且随机初始化的实际 OpenPI/Transformers 模型，以及测试用 VGGT 替身。不是完整规模预训练 π₀.₅+VGGT 的效果验证。仅前向/反向，不更新参数、不生成数据集。正式损失下降、GPU 峰值和任务成功率均未测。

运行（不更改共享环境）：

```bash
python3 scripts/check_bimanual_model.py
PYTHONPATH=src:third_party/openpi/src:third_party/lingbot-touch /ET3DLAB/revo_tactlie/revo2_pi05_contact/venv/bin/python -m pytest -q --ignore=tests/test_training_cli.py
```

## 尚未完成

- 当前相机实际键、腕部去畸变输出 K/尺寸、两主干预处理及 patch 有效区域聚合；测试解释器无 cv2，未改动共享环境。
- 十指模板映射、触觉原始量、固定归一化与 canonical 坐标。输入要求显式符合官方标量/三轴接口；不能把仿真深度当作物理力。
- 真实缺失观测策略：编码器不能用 NaN/零力伪造有效历史；起始重复首帧的已有索引接口尚待数据加载器消费。
- 完整 Bench2Dex 数据适配、训练集统计、动作标签时间对齐、末尾窗口处理和按轨迹划分。
- 完整预训练主干联合前向、GPU 显存/速度验证；Stage 1 时长及学习率、Stage 2 的联合范围与最终超参数确认。
- 38→48 mimic 执行映射、仿真闭环与实际 5 步重规划调度；当前仅返回执行前缀，不操作机器人。

## π₀.₅ 权重到位更新（2026-12-03）

用户已自行删除旧 π₀ 并换成 π₀.₅。已核查 `/ET3DLAB/revo_tactlie/vggt_tactile_vla/weights/pi05_base/`：29 项下载报告文件均存在且大小匹配；本次未独立重新计算完整校验和。源格式为官方 JAX/Orbax，尚未转换成当前 PyTorch loader 所需 safetensors。`bimanual_pi05.json` 记录源路径、格式与待转换状态，`pi05_weights` 保留 null，避免误传目录。项目数据盘中的 `pi0_base_pytorch` 已不存在，不再视为需保留的现有权重；不恢复旧模型。完整加载与联合前向仍待验证。

## LingBot Small 候选讨论（2026-12-03，未替换主配置）

用户询问能否采用更大版本。官方公开 Tiny 和 Small；Small 有 clip16/clip32 配套权重，tubelet=4。按当前官方源码实例化并计数（没有加载 Small 权重）：Tiny 5,455,488 参数、192 宽、四层拼接 768 维；Small 21,755,904 参数、384 宽、四层拼接 1536 维。记录见 logs/lingbot_variant_comparison.json。

建议候选为 Small-clip16，保持每指 32 点、两手共享冻结编码器；逐指读出输入宽度适配到 1536，读出摘要仍 256，专家条件仍 20×1024。历史需由十帧调整为十六帧，20 Hz 首末间隔从 0.45 秒变为 0.75 秒，tubelet 覆盖从两帧变为四帧。每手内部 token 数从 800 改为 640，但模型变宽，不能据此推断耗时下降。

参数与当前 GPU 余量支持可运行的初步判断，Small 的实际显存、速度及任务效果仍未测。未擅自改变已确认的历史长度、加载器或主模型配置，等待用户确定是否采用此候选。来源：https://huggingface.co/robbyant/lingbot-touch-small 和其中 LingBot-Touch-Small-clip16/config.json。
