# UniVTAC 双任务环境验收

当前范围：现有 PiPER-X + Revo2 左手、连接器、D405，两个任务场景、专家轨迹与三路多模态记录。用户要求先通过 WebRTC 审核轨迹，再讨论多样性并批量生成。下方保留历史检查记录；最新状态见末节。

## 启动

```bash
cd /home/wz/vggt_tactile_vla
/home/shiyc/miniconda3/envs/unitree_sim_env/bin/python scripts/data/preview_univtac.py --task put_bottle_in_shelf
# 退出上一个进程后查看钥匙任务：
/home/shiyc/miniconda3/envs/unitree_sim_env/bin/python scripts/data/preview_univtac.py --task pull_out_key
```

WebRTC 地址 `100.86.110.122`，信令 TCP `49100`，视频 `47998`。等待 `UNIVTAC_REVIEW_READY` 后连接。一次只运行一个串流服务。画面中的 UniVTAC 面板支持 Run/Pause、固定/随机 reset、12 个主动关节滑条和 Snapshot。默认物理暂停以便查看。滑条单位 rad，不是自动避障控制器，请小幅调节。Reset 会恢复机器人和物体；物体仅 reset 时重定位。

离线检查：同样命令追加 `--self-test`，不启动串流。输出在 `logs/data_generation/<task>_<UTC>/`，含三相机 PNG 和 JSON 状态。原有传感 adapter 的调试快照列明确标注 `N,N,deg`；它不是最终训练 schema，正式数据接口将另行转换 rad 并记录 finger 映射。

## 来源及适配

- UniVTAC isaac51 固定提交 `d541e5568227ca3b66104d294f63c80acad7c52c`；来源、下载 URL、逐文件 SHA256 在 `assets/univtac/manifest.json`。
- 原始 `BottleLift.usd`、`Shelf.usd`、`Key.usd`、`KeySlot.usd` 原样保存，许可证随附。四资产 metersPerUnit=1、Z-up，无外部 USD 引用。根位置按原任务加同一桌面平移，不缩放。
- 瓶子直径 0.05 m、高 0.15 m；架子包围盒 0.5×0.5×0.5 m。钥匙座包围盒 0.1×0.1×0.055 m。尺寸来自 USD 而非目测。
- 放瓶子任务保留瓶子 y ±0.03 m、架子 x ±0.05 m 重置扰动。钥匙保留座 xy ±0.005 m、座 yaw ±45°、钥匙相对 yaw [-90°,-45°]。
- 当前机器人/灵巧手替换原任务夹爪；UIPC 物体接触改为现有 PhysX。质量密度沿用任务默认（瓶子 1000、钥匙 10 kg/m³）；钥匙密度不是钢材密度，不能声称实机质量匹配。
- 架子本轮固定，钥匙座保持固定。静态夹具使用原三角网格碰撞以保留孔洞；动态物体使用凸分解。原瓶子任务架子为动态物体，这是明确的预览阶段差异。
- 钥匙资产只有碰撞网格，没有锁芯关节；没有增加按时间切换的解锁规则。旋转阻力/可拔角度仍需物理实验验证。
- 不调用上游安装脚本，不修改现有机器人资产和 USB 配置。新入口通过配置引用旧工程，尚非独立可分发包。

## 验收边界

脚本 smoke 检查：三次 fixed/random/fixed reset，各推进 240 步；三相机输出非空、物体状态和五指 proxy 有限。physics_dt=1/240 s，交互控制间隔 8 步（30 Hz）；不表示相机已按训练频率完成同步采集验收。

本轮不以静态环境通过代替任务成功。后续必须检查：可达性、碰撞与抓握、钥匙旋转/轴向阻挡曲线、瓶子放稳与松手撤离、五指接触区域内外测试，以及最终数据适配和真实 batch。无接触时零力正常。

## 本次实际结果（2026-11-26）

- 放瓶环境最终检查：`logs/data_generation/put_bottle_in_shelf_20261126T093009Z/`。
- 钥匙环境最终检查：`logs/data_generation/pull_out_key_20261126T093030Z/`。
- 两任务各 3 次重置、每次 240 物理步；全部完成。最大臂关节误差约 0.002063 rad，最大关节速度约 0.000147 rad/s；三路 RGB 非空且保存。
- 全局/侧面原图 960×720，腕部 1280×720，尚未统一为最终训练预处理规格。
- 起始手未接触目标，五指输出零力；本项不能证明任务接触阶段的力正确。
- 串流与 UI 有限帧启动到 READY：`logs/data_generation/webrtc_smoke.log`；未连接 Windows 客户端，不宣称端到端网络显示通过。
- 初次 reset 发现 USD 四元数 float/double 类型冲突，已修复。初始旧 USB 姿态靠近架子，已仅在新配置把 joint1 改为 0.7 rad，并加臂误差与稳定速度断言。主视角改为架子开口侧。
- 以上仅环境验收。任务成功率、钥匙阻力曲线、自动示范、训练 batch 仍未验证。

## 五指瓶身抓握变更（用户要求，2026-11-26）

放瓶子任务不再以三指方案作为交付目标。规划同时使用 thumb/index/middle/ring/pinky 的官方传感表面参考点，约束在瓶身圆柱段（局部 z 0.022–0.095 m，半径 0.025 m），不抓瓶颈。抓握时按不同高度分布五指接触；不要求接近前和松手后继续受力。

增加物理验收：区域内接触点与合力 >0.05 N 同时成立，记录五指并发受力最长连续时间；抬升末 0.5 s 若五指共同受力不足 80%，不继续放置。阈值是仿真诊断参数，不是硬件标定。

首轮五指物理诊断：`/ET3DLAB/revo_tactlie/vggt_tactile_vla/data/univtac_two_tasks_v2/diagnostics/put_bottle_in_shelf_20261127T075430Z/`。实际抬升 0.0800 m，五指共同受力连续 3.0 s，峰值合力约 [8.56,3.75,3.11,2.70,2.34] N。接触报告只有五指 touch collider 与瓶子、瓶子与桌面的碰撞对。

第一轮完整放置失败（机械臂受架子阻挡）；第二轮换到 robot-side 分支，五指抓握/抬升再次通过，但旧垂直抬升目标 IK 不可达。第三轮将高位 waypoint 向前移 0.05 m，以保持原瓶身抓握和目标架子位置。完整任务以最新物理报告为准，不能用抓握通过替代放置通过。

旧三指代码快照保存在 `logs/data_generation/three_finger_baseline_source/` 便于回退比较；不是当前五指要求的替代交付。现有钥匙任务仍单独推进。

五指完整轨迹最终诊断（v5）：`/ET3DLAB/revo_tactlie/vggt_tactile_vla/data/univtac_two_tasks_v2/diagnostics/put_bottle_in_shelf_20261127T080219Z`。5760 个物理采样（24 s）；五指共同持续受力最长 7.8 s。全程目标与机器人接触对仅包含五个 touch collider，另有桌面/架子支撑。放置、松手、撤离后瓶子直立，末态线/角速度均为零。完整张开六个主动手关节后，沿瓶身到腕部方向退出，避免相机扫碰。

该轨迹仍为 `accepted_for_training=false`：只有阶段 RGB，尚非完整多模态训练数据；独立支撑/穿透判定与多随机种子成功率尚未验收，钥匙任务仍未完成。


## 2026-11-27 审核轨迹与回放

当前只生成审核/诊断回合，不批量生产、不自动加入训练。最新选择及状态：`logs/data_generation/review_manifest.json`。

瓶子审核回合：`/ET3DLAB/revo_tactlie/vggt_tactile_vla/data/univtac_two_tasks_v2/diagnostics/put_bottle_in_shelf_20261128T043320Z/episode.h5`。目录名为 UTC 时间。25 s，6000 个物理采样，三相机各 750 帧。五指瓶身接触最长连续 7.179 s。先在架内松开指腹，再撤手，最后完全打开，消除了旧版张开拇指时扫到架底的问题。该回合中目标/机器人接触仅为五指 touch collider；没有机器人/架子接触报告。末 1 s 整瓶网格在原始架子内腔、距底面约 0.0502 mm、直立、速度稳定、五指接触清零。支撑由几何间隙和重力下松手稳定性推断，没有声称测得架子的支撑反力。

原始 HDF5 分组：`physics` (240 Hz 测得的关节、12 维指令、基座系掌部位姿、指尖位置/速度、五指力)、`control` (30 Hz，指令零阶保持8步)、`images` (global/wrist/side 原始 uint8)、`calibration` (ROS 光学系内外参)、`privileged` (物体真值，仅诊断)。四元数 wxyz；触觉 N,N,rad；指序 thumb/index/middle/ring/little，来源 pinky 重命名有记录。记录器先采观测，再执行本控制周期动作。方向无效时必须使用 direction_valid，不能把零角度当成真实方向。

三个固定/随腕相机显式启用了位姿刷新；旧版缺失刷新导致零四元数的回合保留为失败。原始图像 960×720 / 1280×720 / 960×720，尚未做模型预处理。图像/时间戳/实测 state/指令保持/力投影/方向/坐标变换检查由独立脚本执行：

```bash
cd /home/wz/vggt_tactile_vla
/home/shiyc/miniconda3/envs/unitree_sim_env/bin/python scripts/data/audit_episode.py /ET3DLAB/revo_tactlie/vggt_tactile_vla/data/univtac_two_tasks_v2/diagnostics/put_bottle_in_shelf_20261128T043320Z/episode.h5
```

报告及可视化在回合 `audit/` 中：`report.json`、`tactile_curves.png`、`three_camera_projection.jpg`。格式检查不代替实机触觉标定或成功率统计。

通过 WebRTC 审核保存轨迹（一次只启一个串流进程）：

```bash
cd /home/wz/vggt_tactile_vla
/home/shiyc/miniconda3/envs/unitree_sim_env/bin/python scripts/data/preview_univtac.py \
  --task put_bottle_in_shelf \
  --replay /ET3DLAB/revo_tactlie/vggt_tactile_vla/data/univtac_two_tasks_v2/diagnostics/put_bottle_in_shelf_20261128T043320Z/episode.h5
```

等待 `UNIVTAC_REPLAY_READY`，客户端 Server `100.86.110.122`、Signal `49100`、Stream `47998`。面板 Play / Pause 开始或暂停，Restart 恢复回合初态。仅起点写状态，后续重新执行关节指令并由物理推进，不是逐帧瞬移工件。追加 `--replay-once --livestream 0` 可做有限物理回归并输出 `replay_report.json`。

生成一个固定瓶子审核回合：

```bash
/home/shiyc/miniconda3/envs/unitree_sim_env/bin/python scripts/data/preview_univtac.py --task put_bottle_in_shelf --grasp-probe --full-task --record
```

此命令不是批量生成命令。随机化范围、正式数量、训练导出及划分尚未验收。钥匙原始密度10 kg/m³对应网格质量约0.044 g；8500 kg/m³（约37.5 g）仅为单独金属质量诊断变体，非实测值，不静默替换原配置。已发现原质量下部分接触点偏离传感表面毫米级，不能靠放大覆盖容差掩盖。钥匙完整旋转/止挡/拔出和验收仍在调试，不能当作已完成轨迹。


## 2026-11-28 数据规模调研与待讨论预算

这是一份待用户确认的预算，不代表已经授权批量生产。按用户顺序：完成物理/多模态/回放验证 → 用户看 WebRTC → 确定位移范围与数量 → 正式生成。

研究依据（2026-11-28 核对一手来源）：

- [UniVTAC 论文 IV-A 和附录 B](https://arxiv.org/html/2602.10093v1)：每任务50条完整示范训练、100次闭环测试；不是π₀在本项目上的数据充分性证明。
- [UniVTAC 官方采集文档](https://github.com/univtac/UniVTAC/blob/main/docs/Collection.md)：采集默认目标是每任务100条成功回合，区别于论文实际训练所取的50条。
- [Physical Intelligence 的 openpi 发布说明](https://www.pi.website/blog/openpi)：其微调实验使用约1–20小时数据，并明确结果随平台/任务而异。不能把它转换为固定条数要求，也不能把增加采样帧率当作增加独立示范。

本项目建议（工程判断，不是论文规定）：基于预训练π₀微调，首轮每任务200训练+25验证+25离线测试=250条，两任务总500条；训练取嵌套50/100/200子集测数据效率。按当前约25秒/回合估算，400条训练示范约2.8小时。模型闭环测试另外使用每任务至少100个未见初态/种子，不与25条离线测试回合混为一谈。按场景初态分组划分，近重复轨迹不能跨集合。归一化只用训练集。

低成本替代：先每任务100条（80/10/10），两任务总200条，观察闭环学习曲线后追加。几何/接触失败、受力超限、碰撞和异常图像均保留拒收原因，不混入成功BC。

存储粗估：当前全分辨率三路RGB+LZF HDF5约每条1.5–2 GB，500条约0.8–1 TB，尚需给失败尝试与训练缓存留余量。此处是磁盘空间，不是训练显存。最终估计以两任务完整录制文件大小为准。

初始位移验收使用物体和夹具整体在世界XY轴±3 mm的中心/四角测试，保持装配关系、z高度、角度、质量和相机不变。这只是小范围可行性验收，不是500条生产数据的充分多样性设计。后续可以逐级扩至更大范围；瓶子/架子还支持分别平移并重算放置目标；钥匙与槽保持配对，不随机破坏初始插入关系。连续随机范围不存在由有限几个测试点给出的绝对成功保证，每条生成仍须过独立物理质量检查。

新增 `scripts/data/generate_univtac.py`：`--stage validate` 检查中心/四角，`--stage collect --count N` 生成每任务N条通过检查的原始候选数据，自动记录失败与断点状态；不会自动将候选数据声明为已批准训练数据。程序冻结运行源码并记录配置哈希；数据和记录均写数据盘。当前只执行validate，正式collect配额尚未确定。

已将原始 NVIDIA Grid USD 和三张纹理按原字节缓存在 `assets/vendor/isaac51_grid/`，来源和SHA256在其manifest中；避免网络暂时不可达导致仿真启动失败。旧工程只增加可选 `ground_usd_path` 配置入口，未设置该字段的其他任务保持原行为。


## 2026-11-28 钥匙完整记录与回归结果

最新钥匙审核回合：`/ET3DLAB/revo_tactlie/vggt_tactile_vla/data/univtac_two_tasks_v2/diagnostics/pull_out_key_20261128T150710Z/episode.h5`。
21.6 s，5184个物理采样、三相机各648帧；文件1.728 GB。旋转至止挡、回退、拔出并保持通过物理判据，钥匙最低点高于槽顶15.50 mm，末1秒双指承载比例100%。峰值合力拇指5.386 N、食指7.948 N，其他三指无接触输出零符合此任务。机器人与钥匙接触对只包含拇指/食指官方touch碰撞面，没有机器人/夹具接触。

`audit_episode.py` 全部格式检查通过；重新创建场景、恢复起点后逐步执行记录关节指令的物理回放通过：最大关节偏差0.001668 rad、物体位置偏差0.1028 mm。止挡独立外力测试另有报告；没有将外力测试当作专家示范。触觉仍为未经实机标定的接触力proxy。

本回合使用单独审核配置 `configs/sim/univtac_key_review.json`：钥匙金属密度假设8500 kg/m³（约37.5 g）、原始尺寸与网格不变，精细凸分解；不是原始低密度资产的等动力学复现。仍等待人工审核，不自动加入训练。

```bash
cd /home/wz/vggt_tactile_vla
/home/shiyc/miniconda3/envs/unitree_sim_env/bin/python scripts/data/preview_univtac.py \
  --task pull_out_key \
  --replay /ET3DLAB/revo_tactlie/vggt_tactile_vla/data/univtac_two_tasks_v2/diagnostics/pull_out_key_20261128T150710Z/episode.h5
```

当前瓶子1.879 GB/回合、钥匙1.728 GB/回合，按每任务250条粗算901.8 GB原始数据，尚不含失败和训练缓存。当前数据盘可用约1.4 TiB，生产前需要复查剩余空间；500条是待确认预算。


## 审核批次：每任务10条及操作视频

用户已选择先各10条，审阅视频后再讨论/启动正式批量。最终瓶子采用松开0.45 rad加笛卡尔直线撤手，中心/四角±3 mm回归5/5通过；钥匙同范围4/5通过，(+3,-3) mm出现食指非传感器外壳接触，已剔除。有限边界测试不保证连续范围每次成功，每个候选仍执行独立验收；失败不计入配额，不降低接触质量门槛。

新增 `export_review_video.py` 和生成器 `--review-videos`：将完整三相机记录同步拼成 global/wrist/side 视频，30fps、1倍速；原始HDF5不变。完整钥匙回合实际导出/逐帧解码验证648帧、21.6s成功；静态编译与CLI检查通过。视频编码不改变机器人动作速度。根目录 `review_index.html` 只列通过检查的候选，仍待人工审核。

```bash
cd /home/wz/vggt_tactile_vla
set -o pipefail
mkdir -p /ET3DLAB/revo_tactlie/vggt_tactile_vla/data/univtac_two_tasks_v2/review10_each_xy3mm_v1
/home/shiyc/miniconda3/envs/unitree_sim_env/bin/python -u scripts/data/generate_univtac.py \
  --stage collect --task both --count 10 --assembly-mm 3 --seed-start 10000 \
  --max-attempts 40 --review-videos \
  --root /ET3DLAB/revo_tactlie/vggt_tactile_vla/data/univtac_two_tasks_v2/review10_each_xy3mm_v1 \
  2>&1 | tee -a /ET3DLAB/revo_tactlie/vggt_tactile_vla/data/univtac_two_tasks_v2/review10_each_xy3mm_v1/generation.log
```

每任务最多40次尝试，目标各10条合格候选，共20条。完整记录约36GB，另留失败尝试空间。默认低于50GB剩余空间时在新回合前停止，保留已有文件；相同源码/配置可用同一命令续跑。失败原因保存在generation_status.json。不自动划分或批准为训练集。本命令交由用户终端执行，助手未启动这20条采集。


## 2026-11-29 瓶子单独 XY ±5 cm 首轮检查

架子固定，瓶子只在世界 X/Y 平移，高度、角度、质量和控制保持原设置。采样为中心和四角，不是 IID 随机成功率实验。5条中3条完成放置，仅2条通过全部质量检查：中心与(-5,+5)cm通过；(-5,-5)cm抬升后拇指有效区域无承载；(+5,-5)cm完成放置但接触拇指非传感器外壳；(+5,+5)cm机械臂link4碰架子，下降时触觉15.49N触发停止。未降低验收阈值或自动重试替换失败。整个±5cm范围尚不适合直接批量生产。

原始记录及报告：`/ET3DLAB/revo_tactlie/vggt_tactile_vla/data/univtac_two_tasks_v2/bottle_xy50mm_review_v1/`。全部5个三视角视频及索引已复制到 `/home/wz/vggt_tactile_vla/vedio/bottle_xy50mm_review_v1/`；失败视频带诊断标记，仅用于审核。逐帧解码和复制SHA256校验通过；旧20条审核数据未修改。

新增生成器 `--object-only --range-mm 50`（仅瓶子任务），配置与状态分别记录object/assembly位移。复测用新目录：
```bash
/home/shiyc/miniconda3/envs/unitree_sim_env/bin/python /home/wz/vggt_tactile_vla/scripts/data/generate_univtac.py --stage validate --task put_bottle_in_shelf --object-only --range-mm 50 --record-validation --review-videos --root /ET3DLAB/revo_tactlie/vggt_tactile_vla/data/univtac_two_tasks_v2/bottle_xy50mm_review_repeat
```
未通过的完整回合可用export_review_video.py加--diagnostic-failure导出；未完成回合需显式--allow-incomplete，会带INCOMPLETE标记，不当作成功数据。
