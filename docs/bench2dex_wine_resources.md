# Bench2Dex 倒酒任务：数据与服务器核查

初次核查：2026-12-01；下载完成及全量静态审核：2026-12-02。任务：`34_fridge_wine_interhand_pour`。

## 数据来源与大小

- 数据：`Bench2Dex/teleopdata@513a4600d09216596e7cfd885f6b05a27d204107`。
- 代码：`Bench2Dex/Bench2Dex@1adaa1be0bb462dd3d4425110cdd614b933992c9`，本地按需稀疏检出，未安装或运行仿真。
- 下载目录：`/ET3DLAB/revo_tactlie/bench2dex/teleopdata/dataset/34_fridge_wine_interhand_pour/`。
- 清单：`/ET3DLAB/revo_tactlie/bench2dex/metadata/wine_task_manifest_513a4600.json`。

| 部分 | 文件数 | 字节 | GiB |
|---|---:|---:|---:|
| 原始记录 `origin-generalization` | 100 | 429,726,648 | 0.4002 |
| 多模态回放 `replay-generalization` | 100 | 18,083,693,953 | 16.8418 |
| 合计 | 200 | 18,513,420,601 | 17.2420 |

合计约 18.51 GB（十进制）。这些是 HDF5 文件的下载大小，RGB/触觉已经在 HDF5 内部压缩，不需要整体解压后才能读取。下载脚本支持断点续传，逐文件检查大小及远端 LFS SHA256；动态进度和最终结果见 `teleopdata/download_report.json`，传输日志见 `metadata/download.log`。清单不包含其他 25 个任务、完整仿真场景资产或基础模型权重。

原始 100 个文件只有 50 个不同 SHA256。抽查 `episode_000000.hdf5` 与 `_1` 回放：关节位置、动作（含相同无效值）、模拟步编号相同，但场景随机化和 RGB 不同。不能按 100 条独立示范随机拆分；需按原始轨迹/种子对不同视觉版本分组划分，避免泄漏。全量静态审核已确认 100 个回放对应 50 组相同关节/动作/时间轨迹，每组两个版本。

## 下载完成与全量静态审核

2026-12-02 已完成 200/200 文件下载，全部通过大小与 LFS SHA256 校验，无失败、无遗留 `.part`。最终报告：`teleopdata/download_report.json`；全量静态审核：`metadata/replay_audit.json`。

| 审核项 | 结果 |
|---|---:|
| 回放文件 / 轨迹分组 | 100 / 50（每组两个版本） |
| 总回放帧数 | 74,862 |
| 采样频率 | 全部 20 Hz |
| 含非有限动作值的帧 | 100 |
| 综合有效性不通过的帧 | 200 |
| 非有限关节状态帧 | 0 |
| 返航及之后帧 | 2,352 |
| 有效且位于返航前的帧 | 72,410 |
| 连续有效的 50 帧候选窗口 | 67,510 |
| 有效返航前动作的 mimic 最大重建误差 | 1.1920929e-7 rad |

无效帧与返航帧存在交集，不能直接将两项数量相加作为丢弃量。候选窗口计数尚未加入最终观测/动作对齐与触觉历史规则，不是已批准的训练样本数。100 个回放均记录 `success=True`、`demo_eligible=False`、`collection_mode=scripted_hold`；后两项有采集器固定写入因素，不能据此直接淘汰全部数据。未执行动态回放、训练或数据划分。

## 已读取的真实回放样本

`episode_000000.hdf5` 与 `_1` 已通过下载校验并读取：

- 816 帧，采集约 20 Hz；记录 `physics_dt=1/60 s`、`step_stride=3`。
- 六路 640×480 RGB：胸前、俯视、左右外部相机、左右腕部；RGB 为编码后的字节数组。两个腕部相机为鱼眼，其他四路为针孔相机，包含标定。
- 十个指尖区域；每区有 `[816,240,240]` 的 uint8 TacMap、float32 法向射线深度、bool 接触有效性 mask。
- `action/commanded` 和 `robot/qpos` 均为 `[816,48]`；动作语义为绝对关节位置。
- 官方主动关节表为 38 主动＋10 耦合关节。HDF5 关节顺序与 URDF 表不同，必须按名称映射，不能直接套用固定数组下标。映射核查见 `metadata/action_mapping_audit.json`。
- 已取回对应 URDF 并核对首个样本的 814 帧有效动作：按十条 mimic 规则重建耦合目标，最大误差为 `1.1920929e-7 rad`。这验证该样本的动作可由主动关节重建，不代表已通过动态执行回放。细节见 `metadata/sample_mimic_reconstruction.json`。
- 示例有 2 帧无效动作，包含非有限值；不能直接作为有效训练标签。
- `homing_start_sim_step=34177`，此前 802 帧；训练样本和归一化需按官方要求去掉返航动作及之后帧。
- 示例 `success=True`、`demo_eligible=False`、`collection_mode=scripted_hold`。当前采集器有固定写入后两项的代码，不能单独用它们判定示范质量；需结合原始轨迹、动作有效性及回放验证。
- 单个样本仅三类触觉数组完全展开就约 2.63 GiB。训练应按时间窗口读取，避免一次装入所有解压帧。

结构与摘要分别存于 `metadata/replay_sample_schema.json` 和 `metadata/replay_sample_summary.json`。上述是样本检查，不代表已完成整个数据集的动态回放验证。

## 服务器实测

| 资源 | 核查结果 |
|---|---|
| GPU | 单张 NVIDIA GeForce RTX 4090；驱动报告总显存 49,140 MiB，PyTorch 报告可见总显存约 48,499 MiB |
| 当时 GPU 占用 | 约 150 MiB；尚未启动训练 |
| 内存 | 约 125 GiB 总量，约 118 GiB available |
| CPU | Intel Core Ultra 7 270K Plus，24 个逻辑 CPU |
| 数据盘 | `/ET3DLAB` 下载前约 1.30 TiB 可用 |
| 系统盘 | `/home/wz` 所在分区约 54 GiB 可用，使用率约 94% |
| 已有仿真环境 | `unitree_sim_env` 中 Isaac Sim 5.1.0、torch 2.7.0+cu128、h5py 3.16.0；Isaac Lab 包元数据为 0.54.3，未确认等同官方要求的 v2.3.2 |

GPU 显存数值来自服务器实际查询，不按常见零售版 4090 的 24 GB 猜测。原始资源记录保存在 `metadata/server_resources.json`。已有环境仅作盘点，未修改其他工程的依赖。

## 资源结论与边界

1. **下载与存储足够。** 此任务约 17.24 GiB，远小于数据盘剩余空间；数据、环境缓存和新权重应放数据盘。
2. **数据预处理具备资源。** 按窗口读取 HDF5；保留压缩数据，不把完整 RGB/触觉全部展开为常驻内存。
3. **选定的部分微调路线有可行性，但尚未实测显存。** 用户已确认冻结 LingBot-Touch、VGGT 和 π₀.₅ 视觉语言主干，训练预训练动作专家及新增模块。首轮应以小 batch、bf16、必要的 activation checkpointing 和明确的触觉采样规模做实测。
4. **不能保证当前机器可直接进行全量微调。** 本地 openpi README 给出的单卡参考为推理 >8 GB、LoRA >22.5 GB、全量微调 >70 GB；这是底座参考值，不包含本项目新增编码器与模块。该版本 PyTorch 路径还没有原生 LoRA 支持，不能直接拿 LoRA 数值当成现成可运行配置。
5. **最新方案已压缩动作专家的触觉条件。** 用户确认 Tiny、每指 32 个输入采样点，并撤回完整时空 tokens 直通。按 20 Hz 下 0.5 秒约 10 帧估算，每手编码器内部有约 800 个时空 tokens，经同指地址 mask 的注意力读出后为每手五个摘要；动作专家新增条件为双手共 10 个触觉＋10 个交互 tokens。这显著减少动作专家侧的序列开销，但仍需实测训练峰值。输入采样依然影响冻结触觉编码器的计算量；不能默认将 240×240 原图每个位置都变为独立 token。
6. **VGGT 缓存必须另算。** 若每帧保存两视角、37×37 patch、四层、2048 维、bf16 特征，每个观测约 42.8 MiB；80,000 个观测约 3.26 TiB，超过目前数据盘余量。该数值是假定 518×518 输入的估算，实际取决于预处理与帧数。不要因为原始数据只有 17 GiB 就默认全量四层缓存也放得下。
   缓存边界应放在冻结模块输出处；逐指读出、Adapter 和交互模块仍需训练，不能预先缓存它们的输出后跳过梯度。Tiny 双手完整输出按 1,600 tokens×768 维×bf16 估计，每个历史窗口约 2.34 MiB，80,000 个窗口约 183 GiB（尚不含元数据）；改成 20 个动作条件 tokens 不代表冻结编码器输出缓存也只有 20 个 tokens。此处仅为容量估计，未决定生成全量缓存。
7. **底座与动作接口需要更新。** 用户已将底座改为匹配的官方 π₀.₅；现存项目 `pi0_base_pytorch` 是 π₀。旧项目配置引用的 `revo2_pi05_contact/weights/pi05_base_pytorch` 当前不存在，该 weights 目录为空。已确认预测 38 个主动关节并按 mimic 规则还原 48 个目标；38 维超过默认 32 维，尚需实现投影层适配。
   Bench2Dex 已提供该路线：`policy/pi05/deploy_policy.yml` 默认 `use_active_dof: true`，部署代码按机器人主动自由度设置模型维度；`training/weight_loaders.py` 的 `LenientCheckpointWeightLoader` 加载匹配权重，对维度不匹配的投影保留随机初始化。其训练配置使用 `Pi0Config(pi05=True)`，不应沿用网页中将 π₀.₅ 写为 pi0_fast 的错误表述。该加载器是 Bench2Dex 的 JAX 实现，迁移到本项目 PyTorch 时需显式核对允许重初始化的参数白名单，不能任意跳过不匹配权重。
8. **闭环环境尚未就绪。** 已核实机器人资产目录约 0.131 GiB，并按需取得输入几何资料；未下载全部对象、背景和场景依赖，未完成仿真启动。任务倾倒成功条件目前是瓶子姿态及对杯位置等几何条件，不等于液体流动、倒入体积或洒漏质量验证。

## 下载续跑

```bash
cd /home/wz/vggt_tactile_vla
python3 -u scripts/data/download_bench2dex_wine.py \
  --manifest /ET3DLAB/revo_tactlie/bench2dex/metadata/wine_task_manifest_513a4600.json \
  --output /ET3DLAB/revo_tactlie/bench2dex/teleopdata \
  --workers 12
```

不要在已有下载进程仍运行时重复执行相同目标目录的下载命令。已有最终文件会重新校验；校验失败不会静默覆盖，未完成的 `.part` 文件可续传。
