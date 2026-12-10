# VGGT Fall in Love with Tactile

**VGGT × LingBot-Touch × π₀.₅：以指尖投影建立局部视觉—触觉对应的双手操作研究原型。**

当前已完成 Stage 1（2000 步）和 Stage 2（15000 步）的首次训练，并在 **Bench2Dex 官方 Fridge Wine Interhand Pour 环境**中完成闭环评测。当前结果尚未证明方法有效：同一测试场景的三种随机种子均未完成任务。

## 模型思路

![模型架构](docs/figures/architecture_teacher_2026-12-08.png)

- 三路 RGB：固定相机、左腕和右腕。腕部鱼眼在送入模型前去畸变。
- 冻结 VGGT，用 H23 特征；多层融合实现作为研究备选。
- 冻结 LingBot-Touch Small-clip16，编码 16 帧触觉历史，经可训练逐指读出得到 10 个触觉 token。
- 指尖三维位置通过相机标定投影到图像，选取局部 patch；左手只读取固定＋左腕视角，右手只读取固定＋右腕视角。
- 触觉生成 Query，读取局部 VGGT 特征；每只手内部用一层 self-attention 融合五指信息。
- 10 个触觉 token＋10 个交互 token，经 Adapter 映射到 1024 维，条件化 π₀.₅ 动作专家。内部宽度为 256。
- 保留原有视觉语言和状态路径，输出 50×38 关节目标，每次执行前 5 步。

[架构与讲解](docs/architecture_teacher_brief_2026-12-08.md) · [设计决策历史](docs/architecture_decisions.md) · [复现与路径说明](docs/reproduction.md)

## 评测视频与结果

使用官方任务、物理环境及成功判据；视频是模型实时观测下的闭环操作，不是示范回放。每段视频最长 50 秒，左到右为固定、左腕、右腕原始 RGB。

| 评测 | 随机种子 | 官方记录曾达到的阶段 | 完整视频 |
|---|---:|---|---|
| 首次测试 | 103400000 | 开门、取瓶；整体失败 | [播放](videos/step15000_initial.mp4) |
| 重复 1 | 103400101 | 开门、取瓶；整体失败 | [播放](videos/step15000_seed103400101.mp4) |
| 重复 2 | 103400102 | 无；整体失败 | [播放](videos/step15000_seed103400102.mp4) |
| 重复 3 | 103400103 | 开门；整体失败 | [播放](videos/step15000_seed103400103.mp4) |

[评测报告](docs/evaluation_2026-12-09.md) · [结构化结果](results/closed_loop/summary.json)

**范围：**固定测试集 `episode_000012.hdf5` 场景锚点。三次重复为 0/3，不能解释为整个 benchmark 的成功率。阶段达标是官方累计判据，不保证最终保持抓持。倒酒判据是几何条件，不是液体仿真。Stage 2 的 1700 步和 Stage 1 的 2000 步版本尚未完成闭环比较。

## 工程结构

```text
src/vggt_tactile_vla/  模型、几何投影、数据适配、官方评测桥接
configs/              架构与数据契约（含历史版本）
scripts/              训练、转换、数据审计、评测和视频处理
scripts/data/         数据准备与历史仿真工具
tests/               单元与缩小网络集成测试
docs/                架构、训练和实验说明
results/             精选实验指标与运行配置
videos/              完整闭环评测 MP4
third_party/         固定版本的官方 Git 子模块
```

## 使用

```bash
git clone --recurse-submodules https://github.com/Goodluckwakeup/VggtFallInLoveWithTactile.git
cd VggtFallInLoveWithTactile
# 环境、预训练权重与数据准备见 docs/reproduction.md
python -m pip install -e '.[dev]'
PYTHONPATH=src:third_party/openpi/src:third_party/lingbot-touch python -m pytest -q
```

这是研究机器的工程快照，**并非下载即运行的发行版**。训练、数据和 Isaac Sim 脚本仍包含本机绝对路径；请先按复现说明适配。权重、checkpoint、数据集、仿真资产、环境和驱动库不随仓库发布。单元测试通过不等于任务成功。

## 训练

Stage 1 保留原有视觉语言条件，冻结预训练主干与动作专家，训练新增模块和 38 维动作投影；Stage 2 继续训练新增模块，并以较低学习率更新完整动作专家。两阶段均冻结 VLM、VGGT 和 LingBot。

当前入口是 `scripts/train_bimanual_stage1.py --stage 1/2`，实际超参数保存在 `results/training/`。`legacy_vlm_mask` 和早期单手模型仅作为历史备选，不代表本次结果。

## 限制与来源

RH5DG2 TacMap 到 LingBot 的输入是本项目的几何适配；深度派生标量不等同于牛顿力。几何检查通过并不证明跨传感器预训练表征有效。尚未完成无触觉、无几何等消融，也未证明相对底座的收益。

参见 [第三方来源与许可证说明](THIRD_PARTY_NOTICES.md)。上游代码通过子模块引用，各自许可证继续适用；权重及数据使用条件应另行查阅上游。
