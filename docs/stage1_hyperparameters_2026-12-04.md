> **2026-12-04 后续实现更新：** 新旧两套逻辑均已实现，默认新版冻结专家预热；38 维随机动作投影按新增模块训练，沿用双手共 20 条件 tokens。项目专用 CUDA 库已恢复 GPU 使用，新版全尺寸前向/反向及采样通过。旧的待实现/驱动阻塞描述为历史状态，最新以 [双策略与 CUDA 调试](two_strategies_cuda_2026-12-04.md) 为准；仍未启动训练。

# 首次实验：Stage 1 超参设计

日期：2026-12-04。本文是方案，不是已运行的训练结果。用户要求暂不开始训练；没有更新模型参数、生成数据或启动训练进程。机器当前 CUDA 不可用，因此不填写未经实测的最大 microbatch。

## 训练语义与实现差异

采用用户最新方案：Stage 1 冻结 π₀.₅ 已预训练动作专家、VLM、LingBot-Touch 和 VGGT；只训练新增模块。Stage 2 再以较小学习率开放动作专家。两阶段保留原始图像、语言、机器人状态输入，不沿用旧版 Stage 1 屏蔽图像和任务文本的机制。

用原有 flow-matching 动作损失训练，不新增几何或触觉辅助损失。冻结专家应设置参数 requires_grad=False，但不能把专家前向放在 no_grad 中，也不能 detach 条件 tokens。必须检查两类 Adapter、逐指读出、Query、局部视觉交互与五指融合都收到梯度，冻结参数没有梯度。

**当前模型代码尚未切换至这套训练语义。** `ConditionedPi05.set_stage()` 目前仅切换输入遮蔽，不管理专家冻结。旧全尺寸数值测试的 Stage 1 专家有梯度；它证明旧结构连通，不能证明本方案已经实现或测试通过。本轮仅生成设计配置 `configs/stage1_warmup_proposal.json`，不把它作为可执行训练入口。

两项待确认：

- 当前双手实现为每手 5 个触觉＋5 个交互，合计 20 个 1024 维条件 tokens。用户新描述为 5＋5，需要明确是每手还是总数；不擅自压缩。
- 38 维动作输入/输出投影因底座原始 32 维接口被替换，属于随机初始化的新模块。建议 Stage 1 同样训练这两层；冻结的范围是已预训练专家。若连随机动作投影也冻结，将明显限制新条件对动作映射的适配。此例外等待用户确认。

Query 仍只由触觉生成；指尖位置仅供投影选邻域，机器人状态走底座原生路线。新方案不自动新增运动历史状态字段。

## 推荐首轮数值

| 项目 | 首轮建议 | 依据与边界 |
| --- | --- | --- |
| 优化器 | AdamW | 沿用 OpenPI 类型 |
| 新增模块峰值学习率 | 1e-4 | 自定义初值，不是官方最优值；随机初始化模块比预训练专家可用更大学习率 |
| betas / eps | (0.9, 0.95) / 1e-8 | OpenPI 默认 |
| weight decay | 1e-10 | 沿用 OpenPI 的近乎零衰减，第一轮减少额外调参 |
| 全局梯度裁剪 | 1.0 | 在梯度累计完成后裁剪一次全部可训练参数 |
| 有效 batch | 64 | 单卡 microbatch × 累计次数；待实测选择组合 |
| 更新次数上限 | 1,000 | 短预热预算，共 64,000 次窗口采样；不是 64,000 个不同窗口 |
| warmup | 100 次更新 | 从 peak/101 线性升至峰值，之后余弦降至 1e-5 |
| 精度 | BF16 autocast；可训练参数与 Adam 状态 FP32 | 冻结权重保留加载器支持的混合存储；损失归约 FP32；不使用 GradScaler |
| 验证 | 每 100 次更新，开始前也验证 | 固定最多 256 个验证窗口，每窗口固定两组噪声/时间样本 |
| 保存 | 每 250 次更新及结束；保存验证最优 | 保留 latest 与 best；不重复保存三套冻结主干 |
| 初始随机种子 | 42；验证 43 | 第一轮检查可训练性，尚不能代替多种子效果实验 |

学习率日程与日志 step 均以 optimizer update 计数，不以 microbatch 计数。每个 microbatch 的均值损失除以累计次数后反传，累计完成再 clip、step、清梯度；有效 batch 不满时需按实际样本数归一化。首次实验不额外叠加 EMA，以便直接比较参数和验证结果；这是与官方 LIBERO 配置的一个明确差异。

第一轮不直接复用 10,000 步 warmup：它已超过整个短预热预算。也不直接运行 30,000 或 200,000 步。Stage 1 不要求已冻结的专家充分使用触觉；应检查梯度、条件幅值与验证趋势。若持续无改善，先排查对齐和随机动作投影，而不是单纯增加步数。Stage 2 只预留参考：预训练专家 1e-5、新增模块 5e-5，具体时长后续讨论。

## 参考配置与不可直接照搬的部分

用户提到 “openvtla”，目前未确认精确对应项目；此处暂按 **OpenVLA** 查阅，未将两者名称当成已确认同义词。

- [OpenPI 官方 pi05_libero 配置](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/training/config.py)：batch 256、峰值 5e-5、warmup 10,000、训练 30,000 次更新；衰减终点同为 5e-5，EMA 0.999。该任务配置 horizon=10，与本项目已定 50 步不同，不能照搬。以本地 checkout `215abfb217dbac7d5f1273282331b9b1866c0479` 为复现依据。
- [OpenPI 优化器](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/training/optimizer.py)：AdamW betas=(0.9,0.95)、eps=1e-8、weight_decay=1e-10、clip=1.0。官方 PyTorch 入口也读取这些参数。
- [OpenVLA 官方微调脚本](https://github.com/openvla/openvla/blob/main/vla-scripts/finetune.py)：默认 batch 16、lr=5e-4、累计 1、max_steps=200,000，主要为 LoRA 微调。它的模型、动作目标和训练参数集合与本项目不同；这些数值只提供参考范围，不能据此推断我们可用的 batch 或最佳学习率。

## 4090 使用方案与当前阻碍

历史记录中本机 4090 显存为 49,140 MiB，不能按常见 24 GB 型号直接估算。目前 `nvidia-smi` 报 driver/library version mismatch：内核模块 580.178.04，用户态 CUDA/NVML 库 580.196.07，PyTorch 无法初始化 CUDA。有限本地库检索未找到可用的旧版本库。本轮未修改驱动、重启机器或替换系统库。

因此 microbatch 和梯度累计次数在配置中保留 null。恢复 CUDA 后，按下列方式完成**不更新权重**的容量测试：

1. 使用实际三视角输入、Small 的 16 帧历史、50×38 动作窗口。初始数值形状沿用已通过连通测试的 VGGT 518×518、VLM 224×224；正式预处理、标定和相机尺寸仍需对齐数据合同，不为挤 batch 擅自降分辨率。
2. 按新冻结规则做前向/反向；可训练参数 FP32。预留完整 Adam 一阶/二阶状态，避免只测前向反向低估训练显存。禁止 optimizer.step，测试前后核对参数未改变。
3. 尝试 microbatch=1、2、4、8、16、32、64；OOM 后释放本次对象，不把异常当成机器故障。每个候选预热 3 轮、计时 10 轮，以 CUDA 同步后的窗口吞吐比较，记录 allocated/reserved 峰值。
4. 最大 reserved 不超过实际总显存 90%，在安全候选中选吞吐最佳的 batch，并保持有效 batch 64，例如 8×8 或 16×4。它们是示例，不是测量结果。
5. 默认不开 torch.compile，先测试不使用梯度检查点的吞吐；只有内存限制阻碍更好吞吐时再对比 checkpointing。梯度累计本身不会提高单次 GPU 利用率。
6. 数据加载先设 workers=4、prefetch=2、pin_memory、persistent_workers，再对比 workers=8。记录数据等待时间，确认瓶颈是 GPU 计算还是 HDF5 解码/预处理。几何增强必须同步更新 K/投影；首轮不启用未配套标定变换的随机裁剪或翻转。

12 月 3 日 Small 的旧策略 batch=1 反向峰值约 11.36 GiB，没有 Adam 状态，不能外推为新策略的最大 batch 或整轮训练时间。本轮不承诺 GPU 利用率 100%，以实际样本吞吐和显存余量为准。

## 验证与数据前提

固定验证集只来自训练外的原始轨迹组；同源 replay/视觉变体不能跨集合。40/5/5 分组仍是候选，尚未用户确认，不能当作最终划分。归一化统计只使用训练组；动作标签时间对齐、窗口末尾掩码、标定、触觉物理量与空间采样合同仍需落实，不因超参文件完成就宣称数据已可训练。

验证记录原条件、条件清零和批内条件打乱三种 flow-matching loss，共用同一噪声/时间以减少随机误差。清零与打乱可能引入分布偏移，只是条件敏感性诊断，不等同于成功率提升；真正效果仍需后续对照训练与闭环评测。优先按轨迹组采样并在组内抽窗口，避免长轨迹及高相关相邻帧主导 batch。

日志放 `/home/wz/vggt_tactile_vla/logs/stage1_first_experiment`；checkpoint 放 `/ET3DLAB/revo_tactlie/vggt_tactile_vla/checkpoints/stage1_first_experiment`。保存可训练模块、optimizer、scheduler、随机数状态、配置、数据划分及冻结权重 revision/hash，以支持恢复。今天不创建训练 checkpoint。

## Small-clip16 下载结果

已完整下载，无需重复传输。目录 `/ET3DLAB/revo_tactlie/vggt_tactile_vla/weights/lingbot_touch_small_clip16`，encoder.pt 为 87,060,996 bytes，config.json 为 518 bytes，约 87.06 MB（83.03 MiB）。本轮重新核对 SHA256：`97548a05f82c7149702f283dbd21c37b635b82bcc9679cf02fedca57ca3b8db2`。

12 月 3 日真实 Small 权重已严格加载并完成旧策略的全尺寸前向、反向、动作采样。该历史记录不代表今天新 Stage 1 已验证。新阶段代码切换、两项待确认决定及 GPU 驱动一致性解决后，才能进行新策略的容量与梯度测试；仍需用户后续指示才开始训练。
