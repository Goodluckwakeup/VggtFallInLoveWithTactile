# 数据盘环境与 YAML 训练入口

工程实际位置：`/media/ws3/8294741c-8248-4deb-9dd5-39e200d5dcda/wz/VggtFallInLoveWithTactile`。
原路径 `/home/ws3/wz/VggtFallInLoveWithTactile` 是指向该目录的入口链接。源码、Git记录、未提交修改、权重和数据均已迁移；迁移前做了全量rsync内容校验，最后同步后另核对4,941个小文件的SHA256。当前数据清单的绝对路径及4个内部软链接已修正。历史报告的旧路径保留为实验历史。

## 日常使用

```bash
cd /home/ws3/wz/VggtFallInLoveWithTactile
source .venv/bin/activate
python -I scripts/train.py --config configs/training/bench2dex.yaml --mode smoke --stage 1 --check
```

`-I` 防止机器原有ROS、其他OpenPI和PYTHONPATH影响解释器。启动器会给训练子进程设置本仓库源码路径、JAX CPU、tokenizer缓存与CUDA显存分配参数，无需手写一长串环境变量。

实际训练冒烟入口：

```bash
python -I scripts/train.py --mode smoke --stage 1
python -I scripts/train.py --mode smoke --stage 2
```

Stage 2默认读取YAML指定检查点目录中的`stage1.pt`；也可用`--initialize-from /path/to/stage1.pt`明确指定。`--limit 2`仅检查两个任务；省略时按YAML默认遍历26个任务。每任务一次更新，加保存恢复后一次更新，不能用此结果报告验证性能。检查点在`checkpoints/pathway26_yaml/`，日志和实际生效YAML在`logs/pathway26/yaml_pathway26/stage1/`、`stage2/`。

## 配置的职责

唯一默认训练配置为 [configs/training/bench2dex.yaml](../configs/training/bench2dex.yaml)。不再依赖本机JSON权重配置来启动新版训练。

| 部分 | 控制内容 |
|---|---|
| runtime | 模型/数据加载种子、验证种子、线程、精度契约、JAX和CUDA参数、tokenizer缓存 |
| model | 三主干权重、hidden_dim、heads、VGGT层、LingBot规格、训练策略 |
| data | 本体注册表、几何资产、冒烟/正式数据清单、动作长度契约 |
| optimizer | AdamW betas、eps、weight decay、foreach/fused、裁剪阈值、专家学习率 |
| stages | 两阶段新模块学习率、warmup和正式更新步数 |
| smoke/full | 各自的输出目录、正式批量/累积与loader、验证及保存间隔 |

YAML路径均相对仓库根目录解析；未知字段、错误类型、非有限数值、不兼容批量或输入契约会明确报错。Small-clip16的16帧历史、50步动作和当前混合精度是已实现的固定契约，不能只改数字就切换模型。正式训练保留原有2,000/30,000更新、microbatch=8、effective batch=64的配置作为工程预设；此参数组合没有在当前4090上完成正式长训验证。冒烟仍为batch=1且不使用正式warmup调度。

正式训练入口：

```bash
python -I scripts/train.py --mode full --stage 1 --check
# 准备真正的完整数据及独立划分后：
python -I scripts/train.py --mode full --stage 1
python -I scripts/train.py --mode full --stage 2
# 同阶段恢复：
python -I scripts/train.py --mode full --stage 1 --resume checkpoints/bench2dex_all_yaml_stage1/latest.pt
```

当前尚无`data/bench2dex_all/prepared/manifest.json`，正式`--check`会报告这个缺项；不能把26条冒烟数据当作正式训练/验证集。旧历史单手、RH5DG2专用配置与报告保持原样，不能用这个多机器人入口直接恢复。新版正式检查点记录YAML设置，恢复时会检查配置一致性；无YAML元数据的旧检查点需要明确迁移。

## 环境是怎样封装的

`.venv`使用Python 3.11.15、Torch 2.7.1+cu126、TorchVision 0.22.1+cu126、Transformers 4.53.2；`include-system-site-packages=false`。实际依赖包由已经跑通的环境复制成独立文件，未使用指向共享包的软链接。Python基础解释器、标准库及配套运行库也在工程的`runtime/python311/`，不再借用原Conda环境。操作系统、NVIDIA驱动等系统依赖仍由本机提供。

OpenPI固定子模块的5个Transformers替换文件只补入`.venv`，逐文件记录SHA256；不会修改共享环境。OpenPI/OpenPI-client、LingBot和VGGT源码通过本地`.pth`指向本仓库子模块。`scripts/environment/check_venv.py`核对这些导入来源和补丁哈希。

```bash
python -I scripts/environment/check_venv.py
python -I -m pip check
JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -I -m pytest -q
```

本机采用现有包快照，包含原环境其他已安装包；[环境记录](../results/environment_snapshot_2026-12-15.json)列出分发版本。[requirements/training.lock.txt](../requirements/training.lock.txt)固定实际训练与测试所需依赖闭包的104个版本，用于在新Linux x86_64机器上安装。公开Git不包含venv二进制、权重、数据或tokenizer。

新工作副本的重建方式（目标`.venv`必须不存在，子模块需已检出固定版本）：

```bash
python3.11 scripts/environment/setup_venv.py --python /path/to/python3.11 --mode install
```

安装默认优先使用清华PyPI镜像，CUDA版Torch来自官方cu126索引，安装后自动补入固定OpenPI文件。此轮验证的是本机快照封装，尚未在另一台全新机器执行下载重建。不能保证直接把venv目录复制到不同系统即可使用；迁移路径后应重建venv与源码路径注册。

若另一台机器已有经过验证的同版环境，也可复制快照及Python基础运行时：

```bash
python3.11 scripts/environment/setup_venv.py --python /path/to/tested/bin/python --mode snapshot --source-site /path/to/tested/lib/python3.11/site-packages --bundle-python
```

数据盘内`checkpoints/pathway26_geometry_fixed/`另保存了上轮几何修复验证的检查点，与本次YAML运行输出分开。

本机最终验证：`pip check`通过；72 passed / 3 skipped；新venv与YAML入口的Stage 1、Stage 2均完成26任务更新及保存恢复后的一次更新。跳过项依赖历史机器资产路径，实际本机三主干与26条数据另由GPU检查覆盖。
