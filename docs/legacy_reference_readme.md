# VGGT × 五指触觉：手物交互表征

这是一个可运行、尚未在机器人数据上训练的 PyTorch 研究工程。目标是沿着以下主线实现模型：

**双视角图像 → VGGT 隐式场景几何表征 → 各指尖局部交互 → 五指融合 → 场景表征＋手物交互＋语言 → 动作。**

VGGT 只提供隐藏特征，不运行 Depth Head、Point Head，也不生成点云。指尖投影到图像的设计被明确保留为软注意力先验。

## 工程结构

采用机器人策略研究仓库常用的 `src` 包布局，将模型、数据、几何、配置、运行脚本和测试分离；不依赖 ROS，也没有机器人控制命令。

```text
vggt_tactile_vla/
├── pyproject.toml
├── configs/                          # default / multilayer / h23
├── src/vggt_tactile_vla/
│   ├── config.py
│   ├── geometry/projection.py       # 力分解、指尖投影、软空间先验
│   ├── models/
│   │   ├── vggt_backbone.py         # 冻结 VGGT，只读取 aggregator
│   │   ├── feature_fusion.py        # 四层对应 patch 的可训练融合
│   │   ├── interaction.py           # 指尖历史、局部读取、五指融合
│   │   └── reference_policy.py      # 独立的参考动作头
│   └── data/
│       ├── cached_dataset.py        # 离线特征数据集
│       └── synthetic.py             # 仅用于代码验证的随机数据
├── scripts/
│   ├── smoke_test.py
│   ├── train_reference.py
│   └── predict_reference.py
├── tests/
└── docs/
    ├── architecture.md
    ├── data_contract.md
    └── experiments.md
```

## 快速运行

在本目录使用 Python 3.10+，建议创建独立环境：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python scripts/smoke_test.py
python scripts/smoke_test.py --variant h23
python -m pytest -q
```

若已有 PyTorch 环境，也可以不安装本包，使用 `PYTHONPATH=src python ...`。项目开发时用已有的 PyTorch 2.5.1 CPU 环境运行测试，没有修改其他工程的依赖。

`smoke_test.py` 使用小尺寸随机特征和随机语言向量，只验证接口及梯度。它不代表已加载 VGGT、语言模型或已获得操作能力。

## 模型与接口

默认配置：VGGT 特征维度 2048，交互隐藏维度 256，输出维度 1024，五个指尖、两个视角。

保留两个独立版本，投影引导可以在任一版本中开启或关闭：

| 版本 | 配置 | 特征路径 |
|---|---|---|
| H23 单层基线 | `configs/h23.json` | H23 → LayerNorm → Linear |
| 四层融合（默认） | `configs/multilayer.json`，与 `default.json` 相同 | H4/H11/H17/H23 → 各层独立归一化与投影 → 同一 patch 拼接 → 融合 |

四层融合发生在我们自己的可训练模块内，不执行 Point/Depth Head，也不使用 DPT 内部解码特征。每层 2048 维先投影到 256 维，四层拼接为 1024 维，再融合为 256 维。空间 token 数不变，但参数量增加；做消融时应报告这一差异。

- 每个指尖：18 维状态 → 共享 GRU → 状态 Query。
- 视觉读取：Query 查询双视角 patch tokens，指尖投影提供有下限的高斯空间先验。
- 局部融合：读出的视觉信息与指尖状态融合，保留状态残差。
- 五指融合：两层 Transformer，保留五个输出 token，均值池化得到一个整体 token。
- 场景支路：32 个可学习 Query 压缩全场景特征，不受指尖局部先验限制。
- VLA 接口：32 个场景＋5 个五指融合＋1 个整体交互＋5 个直接手状态，共 **43 个 token**。

输出 `vla_tokens: [B,43,D_vla]` 应接入所选 VLA 的 adapter 或 action expert 的条件输入。**仅维度匹配不等于可以直接塞进任何 VLA；其注意力掩码、位置编码、动作专家接口仍需按实际基础模型适配。** 当前未选定、未接入任何现成预训练 VLA。

查看 [模型结构与设计理由](docs/architecture.md)、[输入数据约定](docs/data_contract.md)、[实验与验证边界](docs/experiments.md)。

## 读取真实 VGGT 特征

先按官方仓库准备依赖并加载权重，再传入模型实例：

```python
from vggt_tactile_vla.models.vggt_backbone import FrozenVGGTFeatures

# vggt 是你已加载预训练权重的 VGGT 实例；本工程不自动下载大模型。
from vggt_tactile_vla import ModelConfig
config = ModelConfig.load("configs/multilayer.json")  # 单层用 configs/h23.json
extractor = FrozenVGGTFeatures(vggt, layers=config.feature_layers)
features, grid_size = extractor(images)  # images: [B,2,3,H,W]，RGB，范围 [0,1]
# 四层输出 [B,2,N,4,2048]；H23 单层输出 [B,2,N,2048]。
```

封装调用官方 `aggregator(images)`，依据返回的 `patch_start_idx` 去掉特殊 tokens；不调用模型整体 forward。接口依据 [VGGT 官方模型](https://github.com/facebookresearch/vggt/blob/main/vggt/models/vggt.py) 和 [官方 aggregator](https://github.com/facebookresearch/vggt/blob/main/vggt/models/aggregator.py) 核对。真实权重与 GPU 路径尚未在本工程环境运行。

## 用自己的数据训练参考策略

先按数据约定导出 `.pt` 样本，按轨迹/物体实例分为训练与验证集。动作应使用训练集确定的尺度归一化。

```bash
python scripts/train_reference.py \
  --config configs/default.json \
  --train-dir data/train --val-dir data/val \
  --output outputs/reference --device cuda

python scripts/predict_reference.py \
  --checkpoint outputs/reference/best.pt \
  --sample data/val/example.pt \
  --output outputs/prediction.pt
```

参考训练入口训练交互模型及一个小型 Transformer 动作块解码器，适合验证数据流。它不是预训练 VLA 的后训练替代品。输出动作仍为数据集约定的归一化值；真实部署必须使用同一动作定义与反归一化。

`--no-projection` 和 `--no-tactile` 分别关闭空间先验或力输入，用相同配置、数据划分、种子和训练预算做对照。

训练单层版时使用 `--config configs/h23.json`，四层版使用 `--config configs/multilayer.json`，并提供对应的缓存特征。四层缓存需包含顺序一致的 `feature_layers=[4,11,17,23]`；单层旧缓存和旧 checkpoint 仍可用于 H23 版。四层缓存不能直接传给 H23 配置，需先提取层轴中对应 H23 的切片。

## 已完成的验证

在 PyTorch 2.5.1 CPU 环境中：

- 测试覆盖 H23 与四层融合两个版本，包括力分解、投影、回退、全视觉失效、各层梯度、消融开关、层顺序检查、权重恢复及训练/离线推理流程；具体结果见 `docs/verification.md`。
- 两个版本均有小尺寸 smoke test；输出 token 数和维度一致。
- H23 交互模块参数量为 3,575,296；四层版本为 5,424,128（不包含 VGGT 或动作头）。
- VGGT 封装使用替身模块验证只调用 aggregator；未加载真实 VGGT 权重。所有上述验证都不能替代真实数据训练、标定核验和机器人闭环评估。
