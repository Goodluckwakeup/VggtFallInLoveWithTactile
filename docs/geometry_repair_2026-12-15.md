# 26任务回放几何修复与训练通路验证

本次目标是26任务各一条、覆盖12种构型的真实数据训练冒烟测试。修复适用于新版多机器人预处理入口；不代表全量数据、正式训练效果或闭环成功率已经验证。机器可读结果见 [geometry_repair](../results/geometry_repair_2026-12-15.json)。

## 基座是怎样推回来的

约定 `T_X_Y` 把Y坐标变到X坐标。HDF5记录 `T_world_camera`；URDF与关节状态提供 `T_base_wrist(q)`；安装配置提供 `T_wrist_camera`。于是：

```text
T_base_camera(q) = T_base_wrist(q) @ T_wrist_camera
T_world_base = T_world_camera @ inverse(T_base_camera(q))
```

代码还显式处理了原始相机轴与光学相机轴的变换，不能直接把四维矩阵按名字拼起来。左腕、右腕应分别推出相同的基座；基座固定时，全轨迹的结果也应固定。这两个约束同时用于验证，避免“双腕一起漂移却彼此一致”被误判通过。

## 四个任务为什么失败

完整文件哈希和字段检查通过，重新下载episode也未消除问题。核查固定版本的官方回放代码发现，`inject_camera_buffers_into_hdf5` 更新相机图像、内参和外参，却保留采集阶段的 `meta/camera_definitions`。因此这些元数据未必描述回放图像实际使用的挂载。部分任务记录的分辨率也与回放图像不同。

官方源码固定于 [ef3bbc6](https://github.com/Bench2Dex/Bench2Dex/tree/ef3bbc61446d3bcd0694ab66641a5e992e59031a)，配置来源及SHA256保存在 [候选配置表](../configs/bench2dex/replay_camera_profiles.json)。源码依据见 [回放写入函数](https://github.com/Bench2Dex/Bench2Dex/blob/ef3bbc61446d3bcd0694ab66641a5e992e59031a/utils/replay_support.py) 和 [相机默认配置](https://github.com/Bench2Dex/Bench2Dex/blob/ef3bbc61446d3bcd0694ab66641a5e992e59031a/configs/collect/default.yaml)。

| 样本范围 | 通过验证的挂载 | 与相机外参配对的关节 |
|---|---|---|
| 原先其余22任务 | 文件原挂载 | `qpos[max(t-1,0)]` |
| 06 水果装碗 | 官方回放配置，保留本轨迹随机化增量 | `qpos[max(t-1,0)]` |
| 61 药品鞋盒收纳 | 官方回放配置，保留本轨迹随机化增量 | `qpos[max(t-1,0)]` |
| 62 鞋盒配件收纳 | 官方回放配置，保留本轨迹随机化增量 | `qpos[max(t-1,0)]` |
| 51 马桶倒清洁剂 | 数据恢复的固定LEAP挂载 | `qpos[t]` |

这些是本次文件的验证结果，不能按任务名称给整个数据集统一硬编码偏移。

## 马桶任务的标定证据

任务51不能靠当前官方LEAP默认挂载解释。用episode000000的40帧联合估计一个固定世界基座和两个固定腕部挂载，其余648帧留作检查；没有逐帧拟合。去掉本episode随机化增量并四舍五入后，挂载为：

```text
left:  parent=link7,       xyz=[0.05, 0.04,-0.03], rpy=[-0.1571, 0.314,-1.571]
right: parent=multi_link7, xyz=[0.05,-0.04,-0.03], rpy=[-0.1571,-0.314,-1.571]
```

再用原先下载的独立episode000047_1的520帧验证，固定参数仍通过严格检查。前一帧偏移的拟合在留出帧上失败，当前帧偏移通过。这是**从数据恢复的标定**，不是找到了一份官方旧配置。报告保留拟合帧、源文件哈希、留出误差和独立轨迹证书：[可复现标定结果](../results/task51_reproducible_calibration_2026-12-15.json)。工具 `scripts/data/recover_wrist_mount_profile.py` 不自动修改配置表。

## 工程处理

`resolve_replay_geometry` 依次检查原元数据、固定版本官方配置、有独立证据的恢复配置，并比较当前帧和前一帧两种关系。先筛选，再检查所有有限有效帧的双腕基座一致性与整轨迹基座稳定性；平移阈值1毫米，旋转阈值0.001弧度。没有候选通过就报错，不放宽阈值、不静默跳过。

正式预处理 `prepare_bench2dex_all.py` 已接入该解析器。缓存签名增加几何版本和配置SHA256，旧缓存明确拒绝复用；每条缓存写入几何证书。只有投影几何使用匹配后的关节状态，原始state、action与tactile标签保持原记录。

本次检查证明的是**记录外参与FK的数值一致性**，尚未独立证明RGB曝光时刻与触觉物理时刻对齐，也没有像素级指尖真值。投影叠加图仅做定性检查，不能当作接触位置精度指标。

## 训练检查范围和复现

运行环境使用本地pi05环境，隔离目录 `runtime/python_deps` 放置与固定OpenPI版本匹配的Transformers替换层，未修改共享环境。实际加载VGGT、LingBot、π₀.₅三个预训练主干和12构型动作头。π₀.₅社区格式转换文件已全网络严格加载，但仍未与官方JAX源逐张量比对。

```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python scripts/data/download_samples12_modelscope.py --manifest configs/bench2dex/samples26_modelscope.json --root data/bench2dex_pathway26
python scripts/data/prepare_pathway26.py
python scripts/smoke_pathway26.py --stage 1 --checkpoint-root /tmp/vggt_pathway26_fixed_checkpoints
python scripts/smoke_pathway26.py --stage 2 --initialize-from /tmp/vggt_pathway26_fixed_checkpoints/stage1.pt --checkpoint-root /tmp/vggt_pathway26_fixed_checkpoints
```

下载使用26条清单，数据继续魔搭直连、不走代理。资产和12份布局需先准备；本地路径配置为 `configs/bimanual_pi05.local.json`。命令中的Python需使用匹配的运行环境，权重、数据和隔离依赖不会随Git提交。

两阶段使用真实16帧触觉历史、视觉输入、50步动作监督和flow loss，每个任务执行一次更新；检查loss和梯度有限、冻结主干无梯度、选中动作头确实变化。两阶段均已完成26次更新，随后保存参数、优化器及Torch随机状态，读取恢复并再执行一次更新；没有验证与不中断运行逐位等价。Stage 2首次使用AdamW默认foreach时显存不足，改用 `foreach=False` 降低临时显存；恢复前销毁原优化器并回收显存，同时使用可扩展显存分配段。最终检查通过，没有改变模型和参数精度。

冒烟数据只有每任务一条，全部供通路检查，不构造虚假的验证集。正式训练入口明确拒绝此清单。正式开训仍需完整下载、按同源轨迹组划分数据，并逐文件通过几何检查。64项回归测试通过，3项依赖旧机器资产路径的测试跳过；真实本机模型和26条数据另由上述GPU冒烟检查覆盖。
