# Bench2Dex 十二种本体：独立关节与统一动作槽位映射审计

日期：2026-12-12。用途：下一轮架构讨论；本次没有修改动作头或启动训练。

## 1. 结论与证据边界

**十二种本体的 URDF 均已读取，全部非固定关节均已映射到左右臂、手指运动链或手部公共关节。** 本文件给出可复查的原始名称、链位置、驱动覆盖、mimic 公式和 active 表差异。

**这是结构映射审计，不是已经完成正方向标定的跨手解剖语义映射。** `chain1/2/...` 表示同一根手指从近端到远端的运动链次序，不能直接等同为 MCP/PIP/DIP；不同手的同一 chain 序号也不能直接共享一个语义槽位。URDF axis 是关节局部轴，不能仅凭 xyz 的正负认定屈曲方向。

关键发现：

- 五种本体的顶层 active 表与“当前 URDF 非固定、非 mimic、驱动正则覆盖”推导结果不一致。同一份官方 YAML 的 groups 分组 active_joint_names 并集也与顶层存在这五处差异。候选上限为 60，旧表上限为 56。两者都不能不经核查就作为最终监督维度。
- Schunk 的 Finger_Spread 是共享驱动，能通过 mimic 影响其他手指；不能复制成几个独立侧摆监督。
- 左右手必须从触觉 site 的真实 link 祖先链确定；原始文件可能先排右手。
- Allegro 和 LEAP 各只有四条手指链，小指应缺失；Orca/Shadow 还有手内腕关节，不能误塞进机械臂或某根手指。
- 本次样本元数据仅覆盖 Sharpa 与 RH5DG2；其余十种没有本次 HDF5 交叉验证。所有本体尚未做本次 USD 运行时、逐关节视觉运动和统一正方向验证。

## 2. 数据来源和复现

- [官方源码固定版本](https://github.com/Bench2Dex/Bench2Dex/tree/1adaa1be0bb462dd3d4425110cdd614b933992c9)：`robots/active_dof_maps.yml`、`robots/<robot_key>.py`、`collector/tacmap_configs.py`。
- [官方资产固定版本](https://huggingface.co/datasets/Bench2Dex/Assets/tree/bf65215f844d1fca30750e4cc70d7266650abf0a)：每种本体 URDF。资产仅下载到数据盘。
- 项目注册表：`configs/bench2dex/embodiments.json`。
- 完整机器可读证据：[joint_mapping_audit.json](audits/bench2dex_joint_mapping_2026-12-12.json)，含每个关节的局部轴、限位、原点、mimic 和源文件 SHA256。
- CPU 复现：`python3 scripts/data/audit_bench2dex_joint_mapping.py`。不依赖 Isaac 初始化。

## 3. 十二种本体总览

“候选”是静态推导的独立驱动集合；“旧表”是官方顶层 active 表。手部数量包含手内腕。

| 本体 | 单侧臂 | 单侧手部候选 | 双侧旧表 | 双侧候选 | 全部非固定 | mimic | 一致性 |
|---|---:|---:|---:|---:|---:|---:|---|
| IIWA7 + Sharpa | 7 | 22 | 54 | 58 | 58 | 0 | 有差异 |
| Jaka ZU7 + DexHand021 | 6 | 20 | 52 | 52 | 52 | 0 | 静态一致 |
| Panda + Allegro | 7 | 16 | 32 | 46 | 46 | 0 | 有差异 |
| Panda + Orca | 7 | 17 | 40 | 48 | 48 | 0 | 有差异 |
| RM65 + Revo2 | 6 | 6 | 24 | 24 | 34 | 10 | 静态一致 |
| UR5 + RH56DFX | 6 | 6 | 24 | 24 | 36 | 12 | 静态一致 |
| UR5 + RH5DG2 | 6 | 13 | 38 | 38 | 48 | 10 | 静态一致 |
| UR5 + Schunk | 6 | 9 | 30 | 30 | 52 | 22 | 静态一致 |
| UR5 + Shadow | 6 | 24 | 56 | 60 | 60 | 0 | 有差异 |
| UR5 + Wuji | 6 | 20 | 52 | 52 | 52 | 0 | 静态一致 |
| xArm7 + Ability | 7 | 6 | 26 | 26 | 34 | 8 | 静态一致 |
| xArm7 + LEAP | 7 | 16 | 40 | 46 | 46 | 0 | 有差异 |

```mermaid
flowchart LR
  U[URDF 关节与 mimic] --> A[按指尖 link 反查运动链]
  T[触觉 site 左右手及指身份] --> A
  A --> B[左右臂 / 五指 / 手内腕 / 共享驱动]
  C[驱动正则与 active 表] --> D[独立候选与差异审计]
  B --> D
  D --> E[动作名称与 USD 运行时核对]
  E --> F[解剖语义与方向标定]
  F --> G[最终统一槽位与 mask]
```

## 4. 建议的统一槽位规则（讨论稿）

| 区域 | 槽位规则 | 当前证据状态 |
|---|---|---|
| 左右机械臂 | 每侧 J1–J7，按从基座到法兰的链顺序；六轴臂 J7 无效 | 链顺序已核对；不同臂的 Jn 不等价，保留本体身份 |
| 拇指 | CMC 屈伸/侧摆、MCP 屈伸/侧摆、IP | 具名关节提供线索，数字关节和对掌轴需几何核对 |
| 四长指 | MCP 屈伸/侧摆、PIP、DIP；小指可有掌弓 | 链身份已核对，不能强行把不同结构压成相同四轴 |
| 手内腕 | 独立于机械臂的腕轴区域 | Orca 一轴、Shadow 两轴；跨本体轴语义待标定 |
| 共享协同驱动 | 独立 hand.spread 等槽位 | Schunk Finger_Spread 必须保留一份监督 |
| 从动关节 | 不给独立动作监督，按 mimic 拓扑恢复 | 本次已逐项提取公式 |
| 存在但旧表排除的关节 | 标记 unresolved，不能假装物理不存在 | 等数据、USD 与控制接口核对后决定监督 mask |

因此暂不锁定 64/80/94 维。先确定解剖槽位加共享驱动的容纳规则；最大原始动作维度不等于语义空间所需维度。

```mermaid
flowchart TD
  A[统一动作向量] --> L[左侧]
  A --> R[右侧]
  L --> B[机械臂 J1-J7]
  L --> W[手内腕]
  L --> F[拇指 食指 中指 无名指 小指]
  L --> S[共享张开等协同驱动]
  R --> Q[与左侧同一槽位定义]
  F --> M[有独立控制且完成验证: mask=1]
  F --> N[缺失或从动: mask=0]
```

状态输入和动作输出应采用同一语义顺序，归一化仍按机器人统计。缺失、从动与“未核实”须在配置中区分原因，不能仅靠数值 0 区分。

## 5. 十二种本体逐项映射

下面每项先列左右臂和五指链，再列每个非固定关节。`A`=旧表和静态候选一致；`Δ`=静态独立候选但旧表排除；`M`=URDF mimic；`P`=未被驱动覆盖。候选监督不是最终训练许可。局部 axis、限位和完整原点见 JSON。

### 5.1 IIWA7 + Sharpa

本体键：`multi_iiwa7_with_sharpa`。URDF：`Robots_p/kuka+sharpa/multi_iiwa7_with_sharpa.urdf`。

| 部位 | 左侧原始名称（近端 → 远端） | 右侧原始名称（近端 → 远端） |
|---|---|---|
| 机械臂 | `A1` → `A2` → `A3` → `A4` → `A5` → `A6` → `A7` | `multi_A1` → `multi_A2` → `multi_A3` → `multi_A4` → `multi_A5` → `multi_A6` → `multi_A7` |
| 拇指祖先链（含手内公共关节） | `left_thumb_CMC_FE` → `left_thumb_CMC_AA` → `left_thumb_MCP_FE` → `left_thumb_MCP_AA` → `left_thumb_IP` | `multi_right_thumb_CMC_FE` → `multi_right_thumb_CMC_AA` → `multi_right_thumb_MCP_FE` → `multi_right_thumb_MCP_AA` → `multi_right_thumb_IP` |
| 食指祖先链（含手内公共关节） | `left_index_MCP_FE` → `left_index_MCP_AA` → `left_index_PIP` → `left_index_DIP` | `multi_right_index_MCP_FE` → `multi_right_index_MCP_AA` → `multi_right_index_PIP` → `multi_right_index_DIP` |
| 中指祖先链（含手内公共关节） | `left_middle_MCP_FE` → `left_middle_MCP_AA` → `left_middle_PIP` → `left_middle_DIP` | `multi_right_middle_MCP_FE` → `multi_right_middle_MCP_AA` → `multi_right_middle_PIP` → `multi_right_middle_DIP` |
| 无名指祖先链（含手内公共关节） | `left_ring_MCP_FE` → `left_ring_MCP_AA` → `left_ring_PIP` → `left_ring_DIP` | `multi_right_ring_MCP_FE` → `multi_right_ring_MCP_AA` → `multi_right_ring_PIP` → `multi_right_ring_DIP` |
| 小指祖先链（含手内公共关节） | `left_pinky_CMC` → `left_pinky_MCP_FE` → `left_pinky_MCP_AA` → `left_pinky_PIP` → `left_pinky_DIP` | `multi_right_pinky_CMC` → `multi_right_pinky_MCP_FE` → `multi_right_pinky_MCP_AA` → `multi_right_pinky_PIP` → `multi_right_pinky_DIP` |

旧表 54 维；静态独立候选 58 维；mimic 0 维。

**冲突关节：** `left_pinky_CMC`, `left_thumb_MCP_AA`, `multi_right_pinky_CMC`, `multi_right_thumb_MCP_AA`。这些关节在本次 URDF 中不是 mimic，且被驱动配置覆盖；不能以旧表未列入为由判定为耦合。

样本核对：`dataset/08_frypan_stand_pour/multi_iiwa7_with_sharpa/replay-generalization/episode_000014_1.hdf5`：[575, 58]，名称集合一致=True

| 原始关节（Isaac 名称） | 结构位置 | 状态 | 从动恢复公式 / 候选动作 |
|---|---|---|---|
| `A1` | `left.arm.J1` | A | 原生关节位置目标；统一正方向待核对 |
| `A2` | `left.arm.J2` | A | 原生关节位置目标；统一正方向待核对 |
| `A3` | `left.arm.J3` | A | 原生关节位置目标；统一正方向待核对 |
| `A4` | `left.arm.J4` | A | 原生关节位置目标；统一正方向待核对 |
| `A5` | `left.arm.J5` | A | 原生关节位置目标；统一正方向待核对 |
| `A6` | `left.arm.J6` | A | 原生关节位置目标；统一正方向待核对 |
| `A7` | `left.arm.J7` | A | 原生关节位置目标；统一正方向待核对 |
| `left_thumb_CMC_FE` | `left.thumb.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `left_thumb_CMC_AA` | `left.thumb.chain2` | A | 原生关节位置目标；统一正方向待核对 |
| `left_thumb_MCP_FE` | `left.thumb.chain3` | A | 原生关节位置目标；统一正方向待核对 |
| `left_thumb_MCP_AA` | `left.thumb.chain4` | Δ | 原生关节位置目标；统一正方向待核对 |
| `left_thumb_IP` | `left.thumb.chain5` | A | 原生关节位置目标；统一正方向待核对 |
| `left_index_MCP_FE` | `left.index.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `left_index_MCP_AA` | `left.index.chain2` | A | 原生关节位置目标；统一正方向待核对 |
| `left_index_PIP` | `left.index.chain3` | A | 原生关节位置目标；统一正方向待核对 |
| `left_index_DIP` | `left.index.chain4` | A | 原生关节位置目标；统一正方向待核对 |
| `left_middle_MCP_FE` | `left.middle.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `left_middle_MCP_AA` | `left.middle.chain2` | A | 原生关节位置目标；统一正方向待核对 |
| `left_middle_PIP` | `left.middle.chain3` | A | 原生关节位置目标；统一正方向待核对 |
| `left_middle_DIP` | `left.middle.chain4` | A | 原生关节位置目标；统一正方向待核对 |
| `left_ring_MCP_FE` | `left.ring.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `left_ring_MCP_AA` | `left.ring.chain2` | A | 原生关节位置目标；统一正方向待核对 |
| `left_ring_PIP` | `left.ring.chain3` | A | 原生关节位置目标；统一正方向待核对 |
| `left_ring_DIP` | `left.ring.chain4` | A | 原生关节位置目标；统一正方向待核对 |
| `left_pinky_CMC` | `left.pinky.chain1` | Δ | 原生关节位置目标；统一正方向待核对 |
| `left_pinky_MCP_FE` | `left.pinky.chain2` | A | 原生关节位置目标；统一正方向待核对 |
| `left_pinky_MCP_AA` | `left.pinky.chain3` | A | 原生关节位置目标；统一正方向待核对 |
| `left_pinky_PIP` | `left.pinky.chain4` | A | 原生关节位置目标；统一正方向待核对 |
| `left_pinky_DIP` | `left.pinky.chain5` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_A1` | `right.arm.J1` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_A2` | `right.arm.J2` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_A3` | `right.arm.J3` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_A4` | `right.arm.J4` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_A5` | `right.arm.J5` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_A6` | `right.arm.J6` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_A7` | `right.arm.J7` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_right_thumb_CMC_FE` | `right.thumb.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_right_thumb_CMC_AA` | `right.thumb.chain2` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_right_thumb_MCP_FE` | `right.thumb.chain3` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_right_thumb_MCP_AA` | `right.thumb.chain4` | Δ | 原生关节位置目标；统一正方向待核对 |
| `multi_right_thumb_IP` | `right.thumb.chain5` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_right_index_MCP_FE` | `right.index.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_right_index_MCP_AA` | `right.index.chain2` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_right_index_PIP` | `right.index.chain3` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_right_index_DIP` | `right.index.chain4` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_right_middle_MCP_FE` | `right.middle.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_right_middle_MCP_AA` | `right.middle.chain2` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_right_middle_PIP` | `right.middle.chain3` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_right_middle_DIP` | `right.middle.chain4` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_right_ring_MCP_FE` | `right.ring.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_right_ring_MCP_AA` | `right.ring.chain2` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_right_ring_PIP` | `right.ring.chain3` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_right_ring_DIP` | `right.ring.chain4` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_right_pinky_CMC` | `right.pinky.chain1` | Δ | 原生关节位置目标；统一正方向待核对 |
| `multi_right_pinky_MCP_FE` | `right.pinky.chain2` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_right_pinky_MCP_AA` | `right.pinky.chain3` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_right_pinky_PIP` | `right.pinky.chain4` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_right_pinky_DIP` | `right.pinky.chain5` | A | 原生关节位置目标；统一正方向待核对 |

### 5.2 Jaka ZU7 + DexHand021

本体键：`multi_jaka_zu7_dexhand021_with_flange`。URDF：`Robots_p/jaka_zu7+dexhand021/urdf/Multi_jaka_zu7_dexhand021_with_flange_with_flange.urdf`。

| 部位 | 左侧原始名称（近端 → 远端） | 右侧原始名称（近端 → 远端） |
|---|---|---|
| 机械臂 | `l_joint_1` → `l_joint_2` → `l_joint_3` → `l_joint_4` → `l_joint_5` → `l_joint_6` | `joint_1` → `joint_2` → `joint_3` → `joint_4` → `joint_5` → `joint_6` |
| 拇指祖先链（含手内公共关节） | `l_f_joint1_1` → `l_f_joint1_2` → `l_f_joint1_3` → `l_f_joint1_4` | `r_f_joint1_1` → `r_f_joint1_2` → `r_f_joint1_3` → `r_f_joint1_4` |
| 食指祖先链（含手内公共关节） | `l_f_joint2_1` → `l_f_joint2_2` → `l_f_joint2_3` → `l_f_joint2_4` | `r_f_joint2_1` → `r_f_joint2_2` → `r_f_joint2_3` → `r_f_joint2_4` |
| 中指祖先链（含手内公共关节） | `l_f_joint3_1` → `l_f_joint3_2` → `l_f_joint3_3` → `l_f_joint3_4` | `r_f_joint3_1` → `r_f_joint3_2` → `r_f_joint3_3` → `r_f_joint3_4` |
| 无名指祖先链（含手内公共关节） | `l_f_joint4_1` → `l_f_joint4_2` → `l_f_joint4_3` → `l_f_joint4_4` | `r_f_joint4_1` → `r_f_joint4_2` → `r_f_joint4_3` → `r_f_joint4_4` |
| 小指祖先链（含手内公共关节） | `l_f_joint5_1` → `l_f_joint5_2` → `l_f_joint5_3` → `l_f_joint5_4` | `r_f_joint5_1` → `r_f_joint5_2` → `r_f_joint5_3` → `r_f_joint5_4` |

旧表 52 维；静态独立候选 52 维；mimic 0 维。

样本核对：本次无该本体 HDF5 样本证据，仅完成静态核对。

| 原始关节（Isaac 名称） | 结构位置 | 状态 | 从动恢复公式 / 候选动作 |
|---|---|---|---|
| `joint_1` | `right.arm.J1` | A | 原生关节位置目标；统一正方向待核对 |
| `joint_2` | `right.arm.J2` | A | 原生关节位置目标；统一正方向待核对 |
| `joint_3` | `right.arm.J3` | A | 原生关节位置目标；统一正方向待核对 |
| `joint_4` | `right.arm.J4` | A | 原生关节位置目标；统一正方向待核对 |
| `joint_5` | `right.arm.J5` | A | 原生关节位置目标；统一正方向待核对 |
| `joint_6` | `right.arm.J6` | A | 原生关节位置目标；统一正方向待核对 |
| `r_f_joint1_1` | `right.thumb.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `r_f_joint1_2` | `right.thumb.chain2` | A | 原生关节位置目标；统一正方向待核对 |
| `r_f_joint1_3` | `right.thumb.chain3` | A | 原生关节位置目标；统一正方向待核对 |
| `r_f_joint1_4` | `right.thumb.chain4` | A | 原生关节位置目标；统一正方向待核对 |
| `r_f_joint2_1` | `right.index.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `r_f_joint2_2` | `right.index.chain2` | A | 原生关节位置目标；统一正方向待核对 |
| `r_f_joint2_3` | `right.index.chain3` | A | 原生关节位置目标；统一正方向待核对 |
| `r_f_joint2_4` | `right.index.chain4` | A | 原生关节位置目标；统一正方向待核对 |
| `r_f_joint3_1` | `right.middle.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `r_f_joint3_2` | `right.middle.chain2` | A | 原生关节位置目标；统一正方向待核对 |
| `r_f_joint3_3` | `right.middle.chain3` | A | 原生关节位置目标；统一正方向待核对 |
| `r_f_joint3_4` | `right.middle.chain4` | A | 原生关节位置目标；统一正方向待核对 |
| `r_f_joint4_1` | `right.ring.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `r_f_joint4_2` | `right.ring.chain2` | A | 原生关节位置目标；统一正方向待核对 |
| `r_f_joint4_3` | `right.ring.chain3` | A | 原生关节位置目标；统一正方向待核对 |
| `r_f_joint4_4` | `right.ring.chain4` | A | 原生关节位置目标；统一正方向待核对 |
| `r_f_joint5_1` | `right.pinky.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `r_f_joint5_2` | `right.pinky.chain2` | A | 原生关节位置目标；统一正方向待核对 |
| `r_f_joint5_3` | `right.pinky.chain3` | A | 原生关节位置目标；统一正方向待核对 |
| `r_f_joint5_4` | `right.pinky.chain4` | A | 原生关节位置目标；统一正方向待核对 |
| `l_joint_1` | `left.arm.J1` | A | 原生关节位置目标；统一正方向待核对 |
| `l_joint_2` | `left.arm.J2` | A | 原生关节位置目标；统一正方向待核对 |
| `l_joint_3` | `left.arm.J3` | A | 原生关节位置目标；统一正方向待核对 |
| `l_joint_4` | `left.arm.J4` | A | 原生关节位置目标；统一正方向待核对 |
| `l_joint_5` | `left.arm.J5` | A | 原生关节位置目标；统一正方向待核对 |
| `l_joint_6` | `left.arm.J6` | A | 原生关节位置目标；统一正方向待核对 |
| `l_f_joint1_1` | `left.thumb.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `l_f_joint1_2` | `left.thumb.chain2` | A | 原生关节位置目标；统一正方向待核对 |
| `l_f_joint1_3` | `left.thumb.chain3` | A | 原生关节位置目标；统一正方向待核对 |
| `l_f_joint1_4` | `left.thumb.chain4` | A | 原生关节位置目标；统一正方向待核对 |
| `l_f_joint2_1` | `left.index.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `l_f_joint2_2` | `left.index.chain2` | A | 原生关节位置目标；统一正方向待核对 |
| `l_f_joint2_3` | `left.index.chain3` | A | 原生关节位置目标；统一正方向待核对 |
| `l_f_joint2_4` | `left.index.chain4` | A | 原生关节位置目标；统一正方向待核对 |
| `l_f_joint3_1` | `left.middle.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `l_f_joint3_2` | `left.middle.chain2` | A | 原生关节位置目标；统一正方向待核对 |
| `l_f_joint3_3` | `left.middle.chain3` | A | 原生关节位置目标；统一正方向待核对 |
| `l_f_joint3_4` | `left.middle.chain4` | A | 原生关节位置目标；统一正方向待核对 |
| `l_f_joint4_1` | `left.ring.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `l_f_joint4_2` | `left.ring.chain2` | A | 原生关节位置目标；统一正方向待核对 |
| `l_f_joint4_3` | `left.ring.chain3` | A | 原生关节位置目标；统一正方向待核对 |
| `l_f_joint4_4` | `left.ring.chain4` | A | 原生关节位置目标；统一正方向待核对 |
| `l_f_joint5_1` | `left.pinky.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `l_f_joint5_2` | `left.pinky.chain2` | A | 原生关节位置目标；统一正方向待核对 |
| `l_f_joint5_3` | `left.pinky.chain3` | A | 原生关节位置目标；统一正方向待核对 |
| `l_f_joint5_4` | `left.pinky.chain4` | A | 原生关节位置目标；统一正方向待核对 |

### 5.3 Panda + Allegro

本体键：`multi_panda_with_allegro`。URDF：`Robots_p/panda+allegro/multi_panda_with_allegro.urdf`。

| 部位 | 左侧原始名称（近端 → 远端） | 右侧原始名称（近端 → 远端） |
|---|---|---|
| 机械臂 | `panda_joint1` → `panda_joint2` → `panda_joint3` → `panda_joint4` → `panda_joint5` → `panda_joint6` → `panda_joint7` | `multi_panda_joint1` → `multi_panda_joint2` → `multi_panda_joint3` → `multi_panda_joint4` → `multi_panda_joint5` → `multi_panda_joint6` → `multi_panda_joint7` |
| 拇指祖先链（含手内公共关节） | `joint_12_0` → `joint_13_0` → `joint_14_0` → `joint_15_0` | `multi_joint_12_0` → `multi_joint_13_0` → `multi_joint_14_0` → `multi_joint_15_0` |
| 食指祖先链（含手内公共关节） | `joint_0_0` → `joint_1_0` → `joint_2_0` → `joint_3_0` | `multi_joint_0_0` → `multi_joint_1_0` → `multi_joint_2_0` → `multi_joint_3_0` |
| 中指祖先链（含手内公共关节） | `joint_4_0` → `joint_5_0` → `joint_6_0` → `joint_7_0` | `multi_joint_4_0` → `multi_joint_5_0` → `multi_joint_6_0` → `multi_joint_7_0` |
| 无名指祖先链（含手内公共关节） | `joint_8_0` → `joint_9_0` → `joint_10_0` → `joint_11_0` | `multi_joint_8_0` → `multi_joint_9_0` → `multi_joint_10_0` → `multi_joint_11_0` |
| 小指祖先链（含手内公共关节） | 缺失 | 缺失 |

旧表 32 维；静态独立候选 46 维；mimic 0 维。

**冲突关节：** `joint_0_0`, `joint_11_0`, `joint_15_0`, `joint_3_0`, `joint_4_0`, `joint_7_0`, `joint_8_0`, `multi_joint_0_0`, `multi_joint_11_0`, `multi_joint_15_0`, `multi_joint_3_0`, `multi_joint_4_0`, `multi_joint_7_0`, `multi_joint_8_0`。这些关节在本次 URDF 中不是 mimic，且被驱动配置覆盖；不能以旧表未列入为由判定为耦合。

样本核对：本次无该本体 HDF5 样本证据，仅完成静态核对。

| 原始关节（Isaac 名称） | 结构位置 | 状态 | 从动恢复公式 / 候选动作 |
|---|---|---|---|
| `panda_joint1` | `left.arm.J1` | A | 原生关节位置目标；统一正方向待核对 |
| `panda_joint2` | `left.arm.J2` | A | 原生关节位置目标；统一正方向待核对 |
| `panda_joint3` | `left.arm.J3` | A | 原生关节位置目标；统一正方向待核对 |
| `panda_joint4` | `left.arm.J4` | A | 原生关节位置目标；统一正方向待核对 |
| `panda_joint5` | `left.arm.J5` | A | 原生关节位置目标；统一正方向待核对 |
| `panda_joint6` | `left.arm.J6` | A | 原生关节位置目标；统一正方向待核对 |
| `panda_joint7` | `left.arm.J7` | A | 原生关节位置目标；统一正方向待核对 |
| `joint_0_0` | `left.index.chain1` | Δ | 原生关节位置目标；统一正方向待核对 |
| `joint_1_0` | `left.index.chain2` | A | 原生关节位置目标；统一正方向待核对 |
| `joint_2_0` | `left.index.chain3` | A | 原生关节位置目标；统一正方向待核对 |
| `joint_3_0` | `left.index.chain4` | Δ | 原生关节位置目标；统一正方向待核对 |
| `joint_4_0` | `left.middle.chain1` | Δ | 原生关节位置目标；统一正方向待核对 |
| `joint_5_0` | `left.middle.chain2` | A | 原生关节位置目标；统一正方向待核对 |
| `joint_6_0` | `left.middle.chain3` | A | 原生关节位置目标；统一正方向待核对 |
| `joint_7_0` | `left.middle.chain4` | Δ | 原生关节位置目标；统一正方向待核对 |
| `joint_8_0` | `left.ring.chain1` | Δ | 原生关节位置目标；统一正方向待核对 |
| `joint_9_0` | `left.ring.chain2` | A | 原生关节位置目标；统一正方向待核对 |
| `joint_10_0` | `left.ring.chain3` | A | 原生关节位置目标；统一正方向待核对 |
| `joint_11_0` | `left.ring.chain4` | Δ | 原生关节位置目标；统一正方向待核对 |
| `joint_12_0` | `left.thumb.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `joint_13_0` | `left.thumb.chain2` | A | 原生关节位置目标；统一正方向待核对 |
| `joint_14_0` | `left.thumb.chain3` | A | 原生关节位置目标；统一正方向待核对 |
| `joint_15_0` | `left.thumb.chain4` | Δ | 原生关节位置目标；统一正方向待核对 |
| `multi_panda_joint1` | `right.arm.J1` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_panda_joint2` | `right.arm.J2` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_panda_joint3` | `right.arm.J3` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_panda_joint4` | `right.arm.J4` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_panda_joint5` | `right.arm.J5` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_panda_joint6` | `right.arm.J6` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_panda_joint7` | `right.arm.J7` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_joint_0_0` | `right.index.chain1` | Δ | 原生关节位置目标；统一正方向待核对 |
| `multi_joint_1_0` | `right.index.chain2` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_joint_2_0` | `right.index.chain3` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_joint_3_0` | `right.index.chain4` | Δ | 原生关节位置目标；统一正方向待核对 |
| `multi_joint_4_0` | `right.middle.chain1` | Δ | 原生关节位置目标；统一正方向待核对 |
| `multi_joint_5_0` | `right.middle.chain2` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_joint_6_0` | `right.middle.chain3` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_joint_7_0` | `right.middle.chain4` | Δ | 原生关节位置目标；统一正方向待核对 |
| `multi_joint_8_0` | `right.ring.chain1` | Δ | 原生关节位置目标；统一正方向待核对 |
| `multi_joint_9_0` | `right.ring.chain2` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_joint_10_0` | `right.ring.chain3` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_joint_11_0` | `right.ring.chain4` | Δ | 原生关节位置目标；统一正方向待核对 |
| `multi_joint_12_0` | `right.thumb.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_joint_13_0` | `right.thumb.chain2` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_joint_14_0` | `right.thumb.chain3` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_joint_15_0` | `right.thumb.chain4` | Δ | 原生关节位置目标；统一正方向待核对 |

### 5.4 Panda + Orca

本体键：`multi_panda_with_orca`。URDF：`Robots_p/panda+orca/multi_panda_with_orca.urdf`。

| 部位 | 左侧原始名称（近端 → 远端） | 右侧原始名称（近端 → 远端） |
|---|---|---|
| 机械臂 | `panda_joint1` → `panda_joint2` → `panda_joint3` → `panda_joint4` → `panda_joint5` → `panda_joint6` → `panda_joint7` | `multi_panda_joint1` → `multi_panda_joint2` → `multi_panda_joint3` → `multi_panda_joint4` → `multi_panda_joint5` → `multi_panda_joint6` → `multi_panda_joint7` |
| 拇指祖先链（含手内公共关节） | `left_wrist` → `left_thumb_mcp` → `left_thumb_abd` → `left_thumb_pip` → `left_thumb_dip` | `right_wrist` → `right_thumb_mcp` → `right_thumb_abd` → `right_thumb_pip` → `right_thumb_dip` |
| 食指祖先链（含手内公共关节） | `left_wrist` → `left_index_abd` → `left_index_mcp` → `left_index_pip` | `right_wrist` → `right_index_abd` → `right_index_mcp` → `right_index_pip` |
| 中指祖先链（含手内公共关节） | `left_wrist` → `left_middle_abd` → `left_middle_mcp` → `left_middle_pip` | `right_wrist` → `right_middle_abd` → `right_middle_mcp` → `right_middle_pip` |
| 无名指祖先链（含手内公共关节） | `left_wrist` → `left_ring_abd` → `left_ring_mcp` → `left_ring_pip` | `right_wrist` → `right_ring_abd` → `right_ring_mcp` → `right_ring_pip` |
| 小指祖先链（含手内公共关节） | `left_wrist` → `left_pinky_abd` → `left_pinky_mcp` → `left_pinky_pip` | `right_wrist` → `right_pinky_abd` → `right_pinky_mcp` → `right_pinky_pip` |

旧表 40 维；静态独立候选 48 维；mimic 0 维。

**冲突关节：** `left_index_abd`, `left_middle_abd`, `left_pinky_abd`, `left_ring_abd`, `right_index_abd`, `right_middle_abd`, `right_pinky_abd`, `right_ring_abd`。这些关节在本次 URDF 中不是 mimic，且被驱动配置覆盖；不能以旧表未列入为由判定为耦合。

样本核对：本次无该本体 HDF5 样本证据，仅完成静态核对。

| 原始关节（Isaac 名称） | 结构位置 | 状态 | 从动恢复公式 / 候选动作 |
|---|---|---|---|
| `panda_joint1` | `left.arm.J1` | A | 原生关节位置目标；统一正方向待核对 |
| `panda_joint2` | `left.arm.J2` | A | 原生关节位置目标；统一正方向待核对 |
| `panda_joint3` | `left.arm.J3` | A | 原生关节位置目标；统一正方向待核对 |
| `panda_joint4` | `left.arm.J4` | A | 原生关节位置目标；统一正方向待核对 |
| `panda_joint5` | `left.arm.J5` | A | 原生关节位置目标；统一正方向待核对 |
| `panda_joint6` | `left.arm.J6` | A | 原生关节位置目标；统一正方向待核对 |
| `panda_joint7` | `left.arm.J7` | A | 原生关节位置目标；统一正方向待核对 |
| `left_wrist` | `left.hand.common.left_wrist` | A | 原生关节位置目标；统一正方向待核对 |
| `left_thumb_mcp` | `left.thumb.chain2` | A | 原生关节位置目标；统一正方向待核对 |
| `left_thumb_abd` | `left.thumb.chain3` | A | 原生关节位置目标；统一正方向待核对 |
| `left_thumb_pip` | `left.thumb.chain4` | A | 原生关节位置目标；统一正方向待核对 |
| `left_thumb_dip` | `left.thumb.chain5` | A | 原生关节位置目标；统一正方向待核对 |
| `left_index_abd` | `left.index.chain2` | Δ | 原生关节位置目标；统一正方向待核对 |
| `left_index_mcp` | `left.index.chain3` | A | 原生关节位置目标；统一正方向待核对 |
| `left_index_pip` | `left.index.chain4` | A | 原生关节位置目标；统一正方向待核对 |
| `left_middle_abd` | `left.middle.chain2` | Δ | 原生关节位置目标；统一正方向待核对 |
| `left_middle_mcp` | `left.middle.chain3` | A | 原生关节位置目标；统一正方向待核对 |
| `left_middle_pip` | `left.middle.chain4` | A | 原生关节位置目标；统一正方向待核对 |
| `left_ring_abd` | `left.ring.chain2` | Δ | 原生关节位置目标；统一正方向待核对 |
| `left_ring_mcp` | `left.ring.chain3` | A | 原生关节位置目标；统一正方向待核对 |
| `left_ring_pip` | `left.ring.chain4` | A | 原生关节位置目标；统一正方向待核对 |
| `left_pinky_abd` | `left.pinky.chain2` | Δ | 原生关节位置目标；统一正方向待核对 |
| `left_pinky_mcp` | `left.pinky.chain3` | A | 原生关节位置目标；统一正方向待核对 |
| `left_pinky_pip` | `left.pinky.chain4` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_panda_joint1` | `right.arm.J1` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_panda_joint2` | `right.arm.J2` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_panda_joint3` | `right.arm.J3` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_panda_joint4` | `right.arm.J4` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_panda_joint5` | `right.arm.J5` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_panda_joint6` | `right.arm.J6` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_panda_joint7` | `right.arm.J7` | A | 原生关节位置目标；统一正方向待核对 |
| `right_wrist` | `right.hand.common.right_wrist` | A | 原生关节位置目标；统一正方向待核对 |
| `right_thumb_mcp` | `right.thumb.chain2` | A | 原生关节位置目标；统一正方向待核对 |
| `right_thumb_abd` | `right.thumb.chain3` | A | 原生关节位置目标；统一正方向待核对 |
| `right_thumb_pip` | `right.thumb.chain4` | A | 原生关节位置目标；统一正方向待核对 |
| `right_thumb_dip` | `right.thumb.chain5` | A | 原生关节位置目标；统一正方向待核对 |
| `right_index_abd` | `right.index.chain2` | Δ | 原生关节位置目标；统一正方向待核对 |
| `right_index_mcp` | `right.index.chain3` | A | 原生关节位置目标；统一正方向待核对 |
| `right_index_pip` | `right.index.chain4` | A | 原生关节位置目标；统一正方向待核对 |
| `right_middle_abd` | `right.middle.chain2` | Δ | 原生关节位置目标；统一正方向待核对 |
| `right_middle_mcp` | `right.middle.chain3` | A | 原生关节位置目标；统一正方向待核对 |
| `right_middle_pip` | `right.middle.chain4` | A | 原生关节位置目标；统一正方向待核对 |
| `right_ring_abd` | `right.ring.chain2` | Δ | 原生关节位置目标；统一正方向待核对 |
| `right_ring_mcp` | `right.ring.chain3` | A | 原生关节位置目标；统一正方向待核对 |
| `right_ring_pip` | `right.ring.chain4` | A | 原生关节位置目标；统一正方向待核对 |
| `right_pinky_abd` | `right.pinky.chain2` | Δ | 原生关节位置目标；统一正方向待核对 |
| `right_pinky_mcp` | `right.pinky.chain3` | A | 原生关节位置目标；统一正方向待核对 |
| `right_pinky_pip` | `right.pinky.chain4` | A | 原生关节位置目标；统一正方向待核对 |

### 5.5 RM65 + Revo2

本体键：`multi_rm_65_with_revo2`。URDF：`Robots_p/rm_65+BrainCo/urdf/muitl_rm_65_with_revo2_.urdf`。

| 部位 | 左侧原始名称（近端 → 远端） | 右侧原始名称（近端 → 远端） |
|---|---|---|
| 机械臂 | `l_joint1` → `l_joint2` → `l_joint3` → `l_joint4` → `l_joint5` → `l_joint6` | `joint1` → `joint2` → `joint3` → `joint4` → `joint5` → `joint6` |
| 拇指祖先链（含手内公共关节） | `left_thumb_metacarpal_joint` → `left_thumb_proximal_joint` → `left_thumb_distal_joint` | `right_thumb_metacarpal_joint` → `right_thumb_proximal_joint` → `right_thumb_distal_joint` |
| 食指祖先链（含手内公共关节） | `left_index_proximal_joint` → `left_index_distal_joint` | `right_index_proximal_joint` → `right_index_distal_joint` |
| 中指祖先链（含手内公共关节） | `left_middle_proximal_joint` → `left_middle_distal_joint` | `right_middle_proximal_joint` → `right_middle_distal_joint` |
| 无名指祖先链（含手内公共关节） | `left_ring_proximal_joint` → `left_ring_distal_joint` | `right_ring_proximal_joint` → `right_ring_distal_joint` |
| 小指祖先链（含手内公共关节） | `left_pinky_proximal_joint` → `left_pinky_distal_joint` | `right_pinky_proximal_joint` → `right_pinky_distal_joint` |

旧表 24 维；静态独立候选 24 维；mimic 10 维。

样本核对：本次无该本体 HDF5 样本证据，仅完成静态核对。

| 原始关节（Isaac 名称） | 结构位置 | 状态 | 从动恢复公式 / 候选动作 |
|---|---|---|---|
| `joint1` | `right.arm.J1` | A | 原生关节位置目标；统一正方向待核对 |
| `joint2` | `right.arm.J2` | A | 原生关节位置目标；统一正方向待核对 |
| `joint3` | `right.arm.J3` | A | 原生关节位置目标；统一正方向待核对 |
| `joint4` | `right.arm.J4` | A | 原生关节位置目标；统一正方向待核对 |
| `joint5` | `right.arm.J5` | A | 原生关节位置目标；统一正方向待核对 |
| `joint6` | `right.arm.J6` | A | 原生关节位置目标；统一正方向待核对 |
| `right_thumb_metacarpal_joint` | `right.thumb.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `right_thumb_proximal_joint` | `right.thumb.chain2` | A | 原生关节位置目标；统一正方向待核对 |
| `right_thumb_distal_joint` | `right.thumb.chain3` | M | q = 1 × `right_thumb_proximal_joint` + (0) |
| `right_index_proximal_joint` | `right.index.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `right_index_distal_joint` | `right.index.chain2` | M | q = 1.155 × `right_index_proximal_joint` + (0) |
| `right_middle_proximal_joint` | `right.middle.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `right_middle_distal_joint` | `right.middle.chain2` | M | q = 1.155 × `right_middle_proximal_joint` + (0) |
| `right_ring_proximal_joint` | `right.ring.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `right_ring_distal_joint` | `right.ring.chain2` | M | q = 1.155 × `right_ring_proximal_joint` + (0) |
| `right_pinky_proximal_joint` | `right.pinky.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `right_pinky_distal_joint` | `right.pinky.chain2` | M | q = 1.155 × `right_pinky_proximal_joint` + (0) |
| `l_joint1` | `left.arm.J1` | A | 原生关节位置目标；统一正方向待核对 |
| `l_joint2` | `left.arm.J2` | A | 原生关节位置目标；统一正方向待核对 |
| `l_joint3` | `left.arm.J3` | A | 原生关节位置目标；统一正方向待核对 |
| `l_joint4` | `left.arm.J4` | A | 原生关节位置目标；统一正方向待核对 |
| `l_joint5` | `left.arm.J5` | A | 原生关节位置目标；统一正方向待核对 |
| `l_joint6` | `left.arm.J6` | A | 原生关节位置目标；统一正方向待核对 |
| `left_thumb_metacarpal_joint` | `left.thumb.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `left_thumb_proximal_joint` | `left.thumb.chain2` | A | 原生关节位置目标；统一正方向待核对 |
| `left_thumb_distal_joint` | `left.thumb.chain3` | M | q = 1 × `left_thumb_proximal_joint` + (0) |
| `left_index_proximal_joint` | `left.index.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `left_index_distal_joint` | `left.index.chain2` | M | q = 1.155 × `left_index_proximal_joint` + (0) |
| `left_middle_proximal_joint` | `left.middle.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `left_middle_distal_joint` | `left.middle.chain2` | M | q = 1.155 × `left_middle_proximal_joint` + (0) |
| `left_ring_proximal_joint` | `left.ring.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `left_ring_distal_joint` | `left.ring.chain2` | M | q = 1.155 × `left_ring_proximal_joint` + (0) |
| `left_pinky_proximal_joint` | `left.pinky.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `left_pinky_distal_joint` | `left.pinky.chain2` | M | q = 1.155 × `left_pinky_proximal_joint` + (0) |

### 5.6 UR5 + RH56DFX

本体键：`multi_ur5_rh56dfx_with_flange`。URDF：`Robots_p/ur5+RH56DFX/urdf/Multi_UR5_RH56DFX_with_flange.urdf`。

| 部位 | 左侧原始名称（近端 → 远端） | 右侧原始名称（近端 → 远端） |
|---|---|---|
| 机械臂 | `L_arm_shoulder_pan_joint` → `L_arm_shoulder_lift_joint` → `L_arm_elbow_joint` → `L_arm_wrist_1_joint` → `L_arm_wrist_2_joint` → `L_arm_wrist_3_joint` | `shoulder_pan_joint` → `shoulder_lift_joint` → `elbow_joint` → `wrist_1_joint` → `wrist_2_joint` → `wrist_3_joint` |
| 拇指祖先链（含手内公共关节） | `left_thumb_1_joint` → `left_thumb_2_joint` → `left_thumb_3_joint` → `left_thumb_4_joint` | `right_thumb_1_joint` → `right_thumb_2_joint` → `right_thumb_3_joint` → `right_thumb_4_joint` |
| 食指祖先链（含手内公共关节） | `left_index_1_joint` → `left_index_2_joint` | `right_index_1_joint` → `right_index_2_joint` |
| 中指祖先链（含手内公共关节） | `left_middle_1_joint` → `left_middle_2_joint` | `right_middle_1_joint` → `right_middle_2_joint` |
| 无名指祖先链（含手内公共关节） | `left_ring_1_joint` → `left_ring_2_joint` | `right_ring_1_joint` → `right_ring_2_joint` |
| 小指祖先链（含手内公共关节） | `left_little_1_joint` → `left_little_2_joint` | `right_little_1_joint` → `right_little_2_joint` |

旧表 24 维；静态独立候选 24 维；mimic 12 维。

样本核对：本次无该本体 HDF5 样本证据，仅完成静态核对。

| 原始关节（Isaac 名称） | 结构位置 | 状态 | 从动恢复公式 / 候选动作 |
|---|---|---|---|
| `shoulder_pan_joint` | `right.arm.J1` | A | 原生关节位置目标；统一正方向待核对 |
| `shoulder_lift_joint` | `right.arm.J2` | A | 原生关节位置目标；统一正方向待核对 |
| `elbow_joint` | `right.arm.J3` | A | 原生关节位置目标；统一正方向待核对 |
| `wrist_1_joint` | `right.arm.J4` | A | 原生关节位置目标；统一正方向待核对 |
| `wrist_2_joint` | `right.arm.J5` | A | 原生关节位置目标；统一正方向待核对 |
| `wrist_3_joint` | `right.arm.J6` | A | 原生关节位置目标；统一正方向待核对 |
| `right_thumb_1_joint` | `right.thumb.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `right_thumb_2_joint` | `right.thumb.chain2` | A | 原生关节位置目标；统一正方向待核对 |
| `right_thumb_3_joint` | `right.thumb.chain3` | M | q = 1.1425 × `right_thumb_2_joint` + (0) |
| `right_thumb_4_joint` | `right.thumb.chain4` | M | q = 0.7508 × `right_thumb_3_joint` + (0.1) |
| `right_index_1_joint` | `right.index.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `right_index_2_joint` | `right.index.chain2` | M | q = 1.1169 × `right_index_1_joint` + (-0.15) |
| `right_middle_1_joint` | `right.middle.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `right_middle_2_joint` | `right.middle.chain2` | M | q = 1.1169 × `right_middle_1_joint` + (-0.15) |
| `right_ring_1_joint` | `right.ring.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `right_ring_2_joint` | `right.ring.chain2` | M | q = 1.1169 × `right_ring_1_joint` + (-0.15) |
| `right_little_1_joint` | `right.pinky.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `right_little_2_joint` | `right.pinky.chain2` | M | q = 1.1169 × `right_little_1_joint` + (-0.15) |
| `L_arm_shoulder_pan_joint` | `left.arm.J1` | A | 原生关节位置目标；统一正方向待核对 |
| `L_arm_shoulder_lift_joint` | `left.arm.J2` | A | 原生关节位置目标；统一正方向待核对 |
| `L_arm_elbow_joint` | `left.arm.J3` | A | 原生关节位置目标；统一正方向待核对 |
| `L_arm_wrist_1_joint` | `left.arm.J4` | A | 原生关节位置目标；统一正方向待核对 |
| `L_arm_wrist_2_joint` | `left.arm.J5` | A | 原生关节位置目标；统一正方向待核对 |
| `L_arm_wrist_3_joint` | `left.arm.J6` | A | 原生关节位置目标；统一正方向待核对 |
| `left_index_1_joint` | `left.index.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `left_index_2_joint` | `left.index.chain2` | M | q = 1.1169 × `left_index_1_joint` + (-0.15) |
| `left_middle_1_joint` | `left.middle.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `left_middle_2_joint` | `left.middle.chain2` | M | q = 1.1169 × `left_middle_1_joint` + (-0.15) |
| `left_ring_1_joint` | `left.ring.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `left_ring_2_joint` | `left.ring.chain2` | M | q = 1.1169 × `left_ring_1_joint` + (-0.15) |
| `left_little_1_joint` | `left.pinky.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `left_little_2_joint` | `left.pinky.chain2` | M | q = 1.1169 × `left_little_1_joint` + (-0.15) |
| `left_thumb_1_joint` | `left.thumb.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `left_thumb_2_joint` | `left.thumb.chain2` | A | 原生关节位置目标；统一正方向待核对 |
| `left_thumb_3_joint` | `left.thumb.chain3` | M | q = 1.1425 × `left_thumb_2_joint` + (0) |
| `left_thumb_4_joint` | `left.thumb.chain4` | M | q = 0.7508 × `left_thumb_3_joint` + (0.1) |

### 5.7 UR5 + RH5DG2

本体键：`multi_ur5_rh5dg2_with_flange`。URDF：`Robots_p/ur5+RH5DG2/urdf/Multi_UR5_RH5DG2_with_flange.urdf`。

| 部位 | 左侧原始名称（近端 → 远端） | 右侧原始名称（近端 → 远端） |
|---|---|---|
| 机械臂 | `L_arm_shoulder_pan_joint` → `L_arm_shoulder_lift_joint` → `L_arm_elbow_joint` → `L_arm_wrist_1_joint` → `L_arm_wrist_2_joint` → `L_arm_wrist_3_joint` | `shoulder_pan_joint` → `shoulder_lift_joint` → `elbow_joint` → `wrist_1_joint` → `wrist_2_joint` → `wrist_3_joint` |
| 拇指祖先链（含手内公共关节） | `left_thumb_yaw_joint` → `left_thumb_mcp_joint` → `left_thumb_pip_joint` → `left_thumb_dip_joint` | `right_thumb_yaw_joint` → `right_thumb_mcp_joint` → `right_thumb_pip_joint` → `right_thumb_dip_joint` |
| 食指祖先链（含手内公共关节） | `left_index_pitch_joint` → `left_index_mcp_joint` → `left_index_pip_joint` → `left_index_dip_joint` | `right_index_pitch_joint` → `right_index_mcp_joint` → `right_index_pip_joint` → `right_index_dip_joint` |
| 中指祖先链（含手内公共关节） | `left_middle_pitch_joint` → `left_middle_mcp_joint` → `left_middle_pip_joint` → `left_middle_dip_joint` | `right_middle_pitch_joint` → `right_middle_mcp_joint` → `right_middle_pip_joint` → `right_middle_dip_joint` |
| 无名指祖先链（含手内公共关节） | `left_ring_mcp_joint` → `left_ring_pip_joint` → `left_ring_dip_joint` | `right_ring_mcp_joint` → `right_ring_pip_joint` → `right_ring_dip_joint` |
| 小指祖先链（含手内公共关节） | `left_pinky_mcp_joint` → `left_pinky_pip_joint` → `left_pinky_dip_joint` | `right_pinky_mcp_joint` → `right_pinky_pip_joint` → `right_pinky_dip_joint` |

旧表 38 维；静态独立候选 38 维；mimic 10 维。

样本核对：`dataset/07_citrus_plate_loading/replay-generalization/episode_000043.hdf5`：[502, 48]，名称集合一致=True

| 原始关节（Isaac 名称） | 结构位置 | 状态 | 从动恢复公式 / 候选动作 |
|---|---|---|---|
| `shoulder_pan_joint` | `right.arm.J1` | A | 原生关节位置目标；统一正方向待核对 |
| `shoulder_lift_joint` | `right.arm.J2` | A | 原生关节位置目标；统一正方向待核对 |
| `elbow_joint` | `right.arm.J3` | A | 原生关节位置目标；统一正方向待核对 |
| `wrist_1_joint` | `right.arm.J4` | A | 原生关节位置目标；统一正方向待核对 |
| `wrist_2_joint` | `right.arm.J5` | A | 原生关节位置目标；统一正方向待核对 |
| `wrist_3_joint` | `right.arm.J6` | A | 原生关节位置目标；统一正方向待核对 |
| `right_thumb_yaw_joint` | `right.thumb.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `right_thumb_mcp_joint` | `right.thumb.chain2` | A | 原生关节位置目标；统一正方向待核对 |
| `right_thumb_pip_joint` | `right.thumb.chain3` | M | q = 1.0853 × `right_thumb_mcp_joint` + (0) |
| `right_thumb_dip_joint` | `right.thumb.chain4` | A | 原生关节位置目标；统一正方向待核对 |
| `right_index_pitch_joint` | `right.index.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `right_index_mcp_joint` | `right.index.chain2` | A | 原生关节位置目标；统一正方向待核对 |
| `right_index_pip_joint` | `right.index.chain3` | A | 原生关节位置目标；统一正方向待核对 |
| `right_index_dip_joint` | `right.index.chain4` | M | q = 1.1232 × `right_index_pip_joint` + (0) |
| `right_middle_pitch_joint` | `right.middle.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `right_middle_mcp_joint` | `right.middle.chain2` | A | 原生关节位置目标；统一正方向待核对 |
| `right_middle_pip_joint` | `right.middle.chain3` | A | 原生关节位置目标；统一正方向待核对 |
| `right_middle_dip_joint` | `right.middle.chain4` | M | q = 1.1232 × `right_middle_pip_joint` + (0) |
| `right_ring_mcp_joint` | `right.ring.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `right_ring_pip_joint` | `right.ring.chain2` | A | 原生关节位置目标；统一正方向待核对 |
| `right_ring_dip_joint` | `right.ring.chain3` | M | q = 1.1232 × `right_ring_pip_joint` + (0) |
| `right_pinky_mcp_joint` | `right.pinky.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `right_pinky_pip_joint` | `right.pinky.chain2` | A | 原生关节位置目标；统一正方向待核对 |
| `right_pinky_dip_joint` | `right.pinky.chain3` | M | q = 1.1232 × `right_pinky_pip_joint` + (0) |
| `L_arm_shoulder_pan_joint` | `left.arm.J1` | A | 原生关节位置目标；统一正方向待核对 |
| `L_arm_shoulder_lift_joint` | `left.arm.J2` | A | 原生关节位置目标；统一正方向待核对 |
| `L_arm_elbow_joint` | `left.arm.J3` | A | 原生关节位置目标；统一正方向待核对 |
| `L_arm_wrist_1_joint` | `left.arm.J4` | A | 原生关节位置目标；统一正方向待核对 |
| `L_arm_wrist_2_joint` | `left.arm.J5` | A | 原生关节位置目标；统一正方向待核对 |
| `L_arm_wrist_3_joint` | `left.arm.J6` | A | 原生关节位置目标；统一正方向待核对 |
| `left_thumb_yaw_joint` | `left.thumb.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `left_thumb_mcp_joint` | `left.thumb.chain2` | A | 原生关节位置目标；统一正方向待核对 |
| `left_thumb_pip_joint` | `left.thumb.chain3` | M | q = 1.0853 × `left_thumb_mcp_joint` + (0) |
| `left_thumb_dip_joint` | `left.thumb.chain4` | A | 原生关节位置目标；统一正方向待核对 |
| `left_index_pitch_joint` | `left.index.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `left_index_mcp_joint` | `left.index.chain2` | A | 原生关节位置目标；统一正方向待核对 |
| `left_index_pip_joint` | `left.index.chain3` | A | 原生关节位置目标；统一正方向待核对 |
| `left_index_dip_joint` | `left.index.chain4` | M | q = 1.1232 × `left_index_pip_joint` + (0) |
| `left_middle_pitch_joint` | `left.middle.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `left_middle_mcp_joint` | `left.middle.chain2` | A | 原生关节位置目标；统一正方向待核对 |
| `left_middle_pip_joint` | `left.middle.chain3` | A | 原生关节位置目标；统一正方向待核对 |
| `left_middle_dip_joint` | `left.middle.chain4` | M | q = 1.1232 × `left_middle_pip_joint` + (0) |
| `left_ring_mcp_joint` | `left.ring.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `left_ring_pip_joint` | `left.ring.chain2` | A | 原生关节位置目标；统一正方向待核对 |
| `left_ring_dip_joint` | `left.ring.chain3` | M | q = 1.1232 × `left_ring_pip_joint` + (0) |
| `left_pinky_mcp_joint` | `left.pinky.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `left_pinky_pip_joint` | `left.pinky.chain2` | A | 原生关节位置目标；统一正方向待核对 |
| `left_pinky_dip_joint` | `left.pinky.chain3` | M | q = 1.1232 × `left_pinky_pip_joint` + (0) |

### 5.8 UR5 + Schunk

本体键：`multi_ur5_schunk_hand_with_flange`。URDF：`Robots_p/ur5+schunk_hand/urdf/Multi_UR5_schunk_hand_with_flange.urdf`。

| 部位 | 左侧原始名称（近端 → 远端） | 右侧原始名称（近端 → 远端） |
|---|---|---|
| 机械臂 | `L_arm_shoulder_pan_joint` → `L_arm_shoulder_lift_joint` → `L_arm_elbow_joint` → `L_arm_wrist_1_joint` → `L_arm_wrist_2_joint` → `L_arm_wrist_3_joint` | `shoulder_pan_joint` → `shoulder_lift_joint` → `elbow_joint` → `wrist_1_joint` → `wrist_2_joint` → `wrist_3_joint` |
| 拇指祖先链（含手内公共关节） | `left_hand_Thumb_Opposition` → `left_hand_Thumb_Flexion` → `left_hand_j3` → `left_hand_j4` | `right_hand_Thumb_Opposition` → `right_hand_Thumb_Flexion` → `right_hand_j3` → `right_hand_j4` |
| 食指祖先链（含手内公共关节） | `left_hand_index_spread` → `left_hand_Index_Finger_Proximal` → `left_hand_Index_Finger_Distal` → `left_hand_j14` | `right_hand_index_spread` → `right_hand_Index_Finger_Proximal` → `right_hand_Index_Finger_Distal` → `right_hand_j14` |
| 中指祖先链（含手内公共关节） | `left_hand_Middle_Finger_Proximal` → `left_hand_Middle_Finger_Distal` → `left_hand_j15` | `right_hand_Middle_Finger_Proximal` → `right_hand_Middle_Finger_Distal` → `right_hand_j15` |
| 无名指祖先链（含手内公共关节） | `left_hand_j5` → `left_hand_ring_spread` → `left_hand_Ring_Finger` → `left_hand_j12` → `left_hand_j16` | `right_hand_j5` → `right_hand_ring_spread` → `right_hand_Ring_Finger` → `right_hand_j12` → `right_hand_j16` |
| 小指祖先链（含手内公共关节） | `left_hand_j5` → `left_hand_Finger_Spread` → `left_hand_Pinky` → `left_hand_j13` → `left_hand_j17` | `right_hand_j5` → `right_hand_Finger_Spread` → `right_hand_Pinky` → `right_hand_j13` → `right_hand_j17` |

旧表 30 维；静态独立候选 30 维；mimic 22 维。

**共享驱动：** `Finger_Spread` 虽位于小指祖先链，却通过 `index_spread`、`ring_spread` 的 mimic 控制食指和无名指。最终语义槽位应设为手级共享张开，而非小指独占侧摆。`Thumb_Opposition` 还通过 `j5` 影响其他链，应保留原控制自由度并记录耦合影响。

样本核对：本次无该本体 HDF5 样本证据，仅完成静态核对。

| 原始关节（Isaac 名称） | 结构位置 | 状态 | 从动恢复公式 / 候选动作 |
|---|---|---|---|
| `shoulder_pan_joint` | `right.arm.J1` | A | 原生关节位置目标；统一正方向待核对 |
| `shoulder_lift_joint` | `right.arm.J2` | A | 原生关节位置目标；统一正方向待核对 |
| `elbow_joint` | `right.arm.J3` | A | 原生关节位置目标；统一正方向待核对 |
| `wrist_1_joint` | `right.arm.J4` | A | 原生关节位置目标；统一正方向待核对 |
| `wrist_2_joint` | `right.arm.J5` | A | 原生关节位置目标；统一正方向待核对 |
| `wrist_3_joint` | `right.arm.J6` | A | 原生关节位置目标；统一正方向待核对 |
| `right_hand_Thumb_Flexion` | `right.thumb.chain2` | A | 原生关节位置目标；统一正方向待核对 |
| `right_hand_Thumb_Opposition` | `right.thumb.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `right_hand_j5` | `right.hand.common.right_hand_j5` | M | q = 1 × `right_hand_Thumb_Opposition` + (0) |
| `right_hand_j3` | `right.thumb.chain3` | M | q = 1.01511 × `right_hand_Thumb_Flexion` + (0) |
| `right_hand_j4` | `right.thumb.chain4` | M | q = 1.44889 × `right_hand_Thumb_Flexion` + (0) |
| `right_hand_Index_Finger_Distal` | `right.index.chain3` | A | 原生关节位置目标；统一正方向待核对 |
| `right_hand_Index_Finger_Proximal` | `right.index.chain2` | A | 原生关节位置目标；统一正方向待核对 |
| `right_hand_j14` | `right.index.chain4` | M | q = 1.045 × `right_hand_Index_Finger_Distal` + (0) |
| `right_hand_Middle_Finger_Proximal` | `right.middle.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `right_hand_Middle_Finger_Distal` | `right.middle.chain2` | A | 原生关节位置目标；统一正方向待核对 |
| `right_hand_j15` | `right.middle.chain3` | M | q = 1.0454 × `right_hand_Middle_Finger_Distal` + (0) |
| `right_hand_Ring_Finger` | `right.ring.chain3` | A | 原生关节位置目标；统一正方向待核对 |
| `right_hand_j12` | `right.ring.chain4` | M | q = 1.3588 × `right_hand_Ring_Finger` + (0) |
| `right_hand_j16` | `right.ring.chain5` | M | q = 1.42093 × `right_hand_Ring_Finger` + (0) |
| `right_hand_Pinky` | `right.pinky.chain3` | A | 原生关节位置目标；统一正方向待核对 |
| `right_hand_j13` | `right.pinky.chain4` | M | q = 1.3588 × `right_hand_Pinky` + (0) |
| `right_hand_j17` | `right.pinky.chain5` | M | q = 1.42307 × `right_hand_Pinky` + (0) |
| `right_hand_index_spread` | `right.index.chain1` | M | q = 0.5 × `right_hand_Finger_Spread` + (0) |
| `right_hand_ring_spread` | `right.ring.chain2` | M | q = 0.5 × `right_hand_Finger_Spread` + (0) |
| `right_hand_Finger_Spread` | `right.pinky.chain2` | A | 原生关节位置目标；统一正方向待核对 |
| `L_arm_shoulder_pan_joint` | `left.arm.J1` | A | 原生关节位置目标；统一正方向待核对 |
| `L_arm_shoulder_lift_joint` | `left.arm.J2` | A | 原生关节位置目标；统一正方向待核对 |
| `L_arm_elbow_joint` | `left.arm.J3` | A | 原生关节位置目标；统一正方向待核对 |
| `L_arm_wrist_1_joint` | `left.arm.J4` | A | 原生关节位置目标；统一正方向待核对 |
| `L_arm_wrist_2_joint` | `left.arm.J5` | A | 原生关节位置目标；统一正方向待核对 |
| `L_arm_wrist_3_joint` | `left.arm.J6` | A | 原生关节位置目标；统一正方向待核对 |
| `left_hand_Thumb_Flexion` | `left.thumb.chain2` | A | 原生关节位置目标；统一正方向待核对 |
| `left_hand_Thumb_Opposition` | `left.thumb.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `left_hand_j5` | `left.hand.common.left_hand_j5` | M | q = 1 × `left_hand_Thumb_Opposition` + (0) |
| `left_hand_j3` | `left.thumb.chain3` | M | q = 1.01511 × `left_hand_Thumb_Flexion` + (0) |
| `left_hand_j4` | `left.thumb.chain4` | M | q = 1.44889 × `left_hand_Thumb_Flexion` + (0) |
| `left_hand_Index_Finger_Distal` | `left.index.chain3` | A | 原生关节位置目标；统一正方向待核对 |
| `left_hand_Index_Finger_Proximal` | `left.index.chain2` | A | 原生关节位置目标；统一正方向待核对 |
| `left_hand_j14` | `left.index.chain4` | M | q = 1.045 × `left_hand_Index_Finger_Distal` + (0) |
| `left_hand_Middle_Finger_Proximal` | `left.middle.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `left_hand_Middle_Finger_Distal` | `left.middle.chain2` | A | 原生关节位置目标；统一正方向待核对 |
| `left_hand_j15` | `left.middle.chain3` | M | q = 1.0454 × `left_hand_Middle_Finger_Distal` + (0) |
| `left_hand_Ring_Finger` | `left.ring.chain3` | A | 原生关节位置目标；统一正方向待核对 |
| `left_hand_j12` | `left.ring.chain4` | M | q = 1.3588 × `left_hand_Ring_Finger` + (0) |
| `left_hand_j16` | `left.ring.chain5` | M | q = 1.42093 × `left_hand_Ring_Finger` + (0) |
| `left_hand_Pinky` | `left.pinky.chain3` | A | 原生关节位置目标；统一正方向待核对 |
| `left_hand_j13` | `left.pinky.chain4` | M | q = 1.3588 × `left_hand_Pinky` + (0) |
| `left_hand_j17` | `left.pinky.chain5` | M | q = 1.42307 × `left_hand_Pinky` + (0) |
| `left_hand_index_spread` | `left.index.chain1` | M | q = 0.5 × `left_hand_Finger_Spread` + (0) |
| `left_hand_ring_spread` | `left.ring.chain2` | M | q = 0.5 × `left_hand_Finger_Spread` + (0) |
| `left_hand_Finger_Spread` | `left.pinky.chain2` | A | 原生关节位置目标；统一正方向待核对 |

### 5.9 UR5 + Shadow

本体键：`multi_ur5_shadow_hand_with_flange`。URDF：`Robots_p/ur5+shadow_hand/urdf/Multi_UR5_shadow_hand_with_flange.urdf`。

| 部位 | 左侧原始名称（近端 → 远端） | 右侧原始名称（近端 → 远端） |
|---|---|---|
| 机械臂 | `L_arm_shoulder_pan_joint` → `L_arm_shoulder_lift_joint` → `L_arm_elbow_joint` → `L_arm_wrist_1_joint` → `L_arm_wrist_2_joint` → `L_arm_wrist_3_joint` | `shoulder_pan_joint` → `shoulder_lift_joint` → `elbow_joint` → `wrist_1_joint` → `wrist_2_joint` → `wrist_3_joint` |
| 拇指祖先链（含手内公共关节） | `l_WRJ2` → `l_WRJ1` → `l_THJ5` → `l_THJ4` → `l_THJ3` → `l_THJ2` → `l_THJ1` | `WRJ2` → `WRJ1` → `THJ5` → `THJ4` → `THJ3` → `THJ2` → `THJ1` |
| 食指祖先链（含手内公共关节） | `l_WRJ2` → `l_WRJ1` → `l_FFJ4` → `l_FFJ3` → `l_FFJ2` → `l_FFJ1` | `WRJ2` → `WRJ1` → `FFJ4` → `FFJ3` → `FFJ2` → `FFJ1` |
| 中指祖先链（含手内公共关节） | `l_WRJ2` → `l_WRJ1` → `l_MFJ4` → `l_MFJ3` → `l_MFJ2` → `l_MFJ1` | `WRJ2` → `WRJ1` → `MFJ4` → `MFJ3` → `MFJ2` → `MFJ1` |
| 无名指祖先链（含手内公共关节） | `l_WRJ2` → `l_WRJ1` → `l_RFJ4` → `l_RFJ3` → `l_RFJ2` → `l_RFJ1` | `WRJ2` → `WRJ1` → `RFJ4` → `RFJ3` → `RFJ2` → `RFJ1` |
| 小指祖先链（含手内公共关节） | `l_WRJ2` → `l_WRJ1` → `l_LFJ5` → `l_LFJ4` → `l_LFJ3` → `l_LFJ2` → `l_LFJ1` | `WRJ2` → `WRJ1` → `LFJ5` → `LFJ4` → `LFJ3` → `LFJ2` → `LFJ1` |

旧表 56 维；静态独立候选 60 维；mimic 0 维。

**冲突关节：** `LFJ5`, `THJ3`, `l_LFJ5`, `l_THJ3`。这些关节在本次 URDF 中不是 mimic，且被驱动配置覆盖；不能以旧表未列入为由判定为耦合。

**不要照搬真实 Shadow 手的通用自由度说法：** 本次 Bench2Dex URDF 的手指关节没有 mimic 标签；是否存在 USD 层额外耦合需另外核对。

样本核对：本次无该本体 HDF5 样本证据，仅完成静态核对。

| 原始关节（Isaac 名称） | 结构位置 | 状态 | 从动恢复公式 / 候选动作 |
|---|---|---|---|
| `shoulder_pan_joint` | `right.arm.J1` | A | 原生关节位置目标；统一正方向待核对 |
| `shoulder_lift_joint` | `right.arm.J2` | A | 原生关节位置目标；统一正方向待核对 |
| `elbow_joint` | `right.arm.J3` | A | 原生关节位置目标；统一正方向待核对 |
| `wrist_1_joint` | `right.arm.J4` | A | 原生关节位置目标；统一正方向待核对 |
| `wrist_2_joint` | `right.arm.J5` | A | 原生关节位置目标；统一正方向待核对 |
| `wrist_3_joint` | `right.arm.J6` | A | 原生关节位置目标；统一正方向待核对 |
| `WRJ2` | `right.hand.common.WRJ2` | A | 原生关节位置目标；统一正方向待核对 |
| `WRJ1` | `right.hand.common.WRJ1` | A | 原生关节位置目标；统一正方向待核对 |
| `FFJ4` | `right.index.chain3` | A | 原生关节位置目标；统一正方向待核对 |
| `FFJ3` | `right.index.chain4` | A | 原生关节位置目标；统一正方向待核对 |
| `FFJ2` | `right.index.chain5` | A | 原生关节位置目标；统一正方向待核对 |
| `FFJ1` | `right.index.chain6` | A | 原生关节位置目标；统一正方向待核对 |
| `MFJ4` | `right.middle.chain3` | A | 原生关节位置目标；统一正方向待核对 |
| `MFJ3` | `right.middle.chain4` | A | 原生关节位置目标；统一正方向待核对 |
| `MFJ2` | `right.middle.chain5` | A | 原生关节位置目标；统一正方向待核对 |
| `MFJ1` | `right.middle.chain6` | A | 原生关节位置目标；统一正方向待核对 |
| `RFJ4` | `right.ring.chain3` | A | 原生关节位置目标；统一正方向待核对 |
| `RFJ3` | `right.ring.chain4` | A | 原生关节位置目标；统一正方向待核对 |
| `RFJ2` | `right.ring.chain5` | A | 原生关节位置目标；统一正方向待核对 |
| `RFJ1` | `right.ring.chain6` | A | 原生关节位置目标；统一正方向待核对 |
| `LFJ5` | `right.pinky.chain3` | Δ | 原生关节位置目标；统一正方向待核对 |
| `LFJ4` | `right.pinky.chain4` | A | 原生关节位置目标；统一正方向待核对 |
| `LFJ3` | `right.pinky.chain5` | A | 原生关节位置目标；统一正方向待核对 |
| `LFJ2` | `right.pinky.chain6` | A | 原生关节位置目标；统一正方向待核对 |
| `LFJ1` | `right.pinky.chain7` | A | 原生关节位置目标；统一正方向待核对 |
| `THJ5` | `right.thumb.chain3` | A | 原生关节位置目标；统一正方向待核对 |
| `THJ4` | `right.thumb.chain4` | A | 原生关节位置目标；统一正方向待核对 |
| `THJ3` | `right.thumb.chain5` | Δ | 原生关节位置目标；统一正方向待核对 |
| `THJ2` | `right.thumb.chain6` | A | 原生关节位置目标；统一正方向待核对 |
| `THJ1` | `right.thumb.chain7` | A | 原生关节位置目标；统一正方向待核对 |
| `L_arm_shoulder_pan_joint` | `left.arm.J1` | A | 原生关节位置目标；统一正方向待核对 |
| `L_arm_shoulder_lift_joint` | `left.arm.J2` | A | 原生关节位置目标；统一正方向待核对 |
| `L_arm_elbow_joint` | `left.arm.J3` | A | 原生关节位置目标；统一正方向待核对 |
| `L_arm_wrist_1_joint` | `left.arm.J4` | A | 原生关节位置目标；统一正方向待核对 |
| `L_arm_wrist_2_joint` | `left.arm.J5` | A | 原生关节位置目标；统一正方向待核对 |
| `L_arm_wrist_3_joint` | `left.arm.J6` | A | 原生关节位置目标；统一正方向待核对 |
| `l_WRJ2` | `left.hand.common.l_WRJ2` | A | 原生关节位置目标；统一正方向待核对 |
| `l_WRJ1` | `left.hand.common.l_WRJ1` | A | 原生关节位置目标；统一正方向待核对 |
| `l_FFJ4` | `left.index.chain3` | A | 原生关节位置目标；统一正方向待核对 |
| `l_FFJ3` | `left.index.chain4` | A | 原生关节位置目标；统一正方向待核对 |
| `l_FFJ2` | `left.index.chain5` | A | 原生关节位置目标；统一正方向待核对 |
| `l_FFJ1` | `left.index.chain6` | A | 原生关节位置目标；统一正方向待核对 |
| `l_MFJ4` | `left.middle.chain3` | A | 原生关节位置目标；统一正方向待核对 |
| `l_MFJ3` | `left.middle.chain4` | A | 原生关节位置目标；统一正方向待核对 |
| `l_MFJ2` | `left.middle.chain5` | A | 原生关节位置目标；统一正方向待核对 |
| `l_MFJ1` | `left.middle.chain6` | A | 原生关节位置目标；统一正方向待核对 |
| `l_RFJ4` | `left.ring.chain3` | A | 原生关节位置目标；统一正方向待核对 |
| `l_RFJ3` | `left.ring.chain4` | A | 原生关节位置目标；统一正方向待核对 |
| `l_RFJ2` | `left.ring.chain5` | A | 原生关节位置目标；统一正方向待核对 |
| `l_RFJ1` | `left.ring.chain6` | A | 原生关节位置目标；统一正方向待核对 |
| `l_LFJ5` | `left.pinky.chain3` | Δ | 原生关节位置目标；统一正方向待核对 |
| `l_LFJ4` | `left.pinky.chain4` | A | 原生关节位置目标；统一正方向待核对 |
| `l_LFJ3` | `left.pinky.chain5` | A | 原生关节位置目标；统一正方向待核对 |
| `l_LFJ2` | `left.pinky.chain6` | A | 原生关节位置目标；统一正方向待核对 |
| `l_LFJ1` | `left.pinky.chain7` | A | 原生关节位置目标；统一正方向待核对 |
| `l_THJ5` | `left.thumb.chain3` | A | 原生关节位置目标；统一正方向待核对 |
| `l_THJ4` | `left.thumb.chain4` | A | 原生关节位置目标；统一正方向待核对 |
| `l_THJ3` | `left.thumb.chain5` | Δ | 原生关节位置目标；统一正方向待核对 |
| `l_THJ2` | `left.thumb.chain6` | A | 原生关节位置目标；统一正方向待核对 |
| `l_THJ1` | `left.thumb.chain7` | A | 原生关节位置目标；统一正方向待核对 |

### 5.10 UR5 + Wuji

本体键：`multi_ur5_wuji_with_flange`。URDF：`Robots_p/ur5+wuji/urdf/Multi_UR5_wuji_with_flange.urdf`。

| 部位 | 左侧原始名称（近端 → 远端） | 右侧原始名称（近端 → 远端） |
|---|---|---|
| 机械臂 | `L_arm_shoulder_pan_joint` → `L_arm_shoulder_lift_joint` → `L_arm_elbow_joint` → `L_arm_wrist_1_joint` → `L_arm_wrist_2_joint` → `L_arm_wrist_3_joint` | `shoulder_pan_joint` → `shoulder_lift_joint` → `elbow_joint` → `wrist_1_joint` → `wrist_2_joint` → `wrist_3_joint` |
| 拇指祖先链（含手内公共关节） | `left_finger1_joint1` → `left_finger1_joint2` → `left_finger1_joint3` → `left_finger1_joint4` | `right_finger1_joint1` → `right_finger1_joint2` → `right_finger1_joint3` → `right_finger1_joint4` |
| 食指祖先链（含手内公共关节） | `left_finger2_joint1` → `left_finger2_joint2` → `left_finger2_joint3` → `left_finger2_joint4` | `right_finger2_joint1` → `right_finger2_joint2` → `right_finger2_joint3` → `right_finger2_joint4` |
| 中指祖先链（含手内公共关节） | `left_finger3_joint1` → `left_finger3_joint2` → `left_finger3_joint3` → `left_finger3_joint4` | `right_finger3_joint1` → `right_finger3_joint2` → `right_finger3_joint3` → `right_finger3_joint4` |
| 无名指祖先链（含手内公共关节） | `left_finger4_joint1` → `left_finger4_joint2` → `left_finger4_joint3` → `left_finger4_joint4` | `right_finger4_joint1` → `right_finger4_joint2` → `right_finger4_joint3` → `right_finger4_joint4` |
| 小指祖先链（含手内公共关节） | `left_finger5_joint1` → `left_finger5_joint2` → `left_finger5_joint3` → `left_finger5_joint4` | `right_finger5_joint1` → `right_finger5_joint2` → `right_finger5_joint3` → `right_finger5_joint4` |

旧表 52 维；静态独立候选 52 维；mimic 0 维。

样本核对：本次无该本体 HDF5 样本证据，仅完成静态核对。

| 原始关节（Isaac 名称） | 结构位置 | 状态 | 从动恢复公式 / 候选动作 |
|---|---|---|---|
| `shoulder_pan_joint` | `right.arm.J1` | A | 原生关节位置目标；统一正方向待核对 |
| `shoulder_lift_joint` | `right.arm.J2` | A | 原生关节位置目标；统一正方向待核对 |
| `elbow_joint` | `right.arm.J3` | A | 原生关节位置目标；统一正方向待核对 |
| `wrist_1_joint` | `right.arm.J4` | A | 原生关节位置目标；统一正方向待核对 |
| `wrist_2_joint` | `right.arm.J5` | A | 原生关节位置目标；统一正方向待核对 |
| `wrist_3_joint` | `right.arm.J6` | A | 原生关节位置目标；统一正方向待核对 |
| `right_finger1_joint1` | `right.thumb.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `right_finger1_joint2` | `right.thumb.chain2` | A | 原生关节位置目标；统一正方向待核对 |
| `right_finger1_joint3` | `right.thumb.chain3` | A | 原生关节位置目标；统一正方向待核对 |
| `right_finger1_joint4` | `right.thumb.chain4` | A | 原生关节位置目标；统一正方向待核对 |
| `right_finger2_joint1` | `right.index.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `right_finger2_joint2` | `right.index.chain2` | A | 原生关节位置目标；统一正方向待核对 |
| `right_finger2_joint3` | `right.index.chain3` | A | 原生关节位置目标；统一正方向待核对 |
| `right_finger2_joint4` | `right.index.chain4` | A | 原生关节位置目标；统一正方向待核对 |
| `right_finger3_joint1` | `right.middle.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `right_finger3_joint2` | `right.middle.chain2` | A | 原生关节位置目标；统一正方向待核对 |
| `right_finger3_joint3` | `right.middle.chain3` | A | 原生关节位置目标；统一正方向待核对 |
| `right_finger3_joint4` | `right.middle.chain4` | A | 原生关节位置目标；统一正方向待核对 |
| `right_finger4_joint1` | `right.ring.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `right_finger4_joint2` | `right.ring.chain2` | A | 原生关节位置目标；统一正方向待核对 |
| `right_finger4_joint3` | `right.ring.chain3` | A | 原生关节位置目标；统一正方向待核对 |
| `right_finger4_joint4` | `right.ring.chain4` | A | 原生关节位置目标；统一正方向待核对 |
| `right_finger5_joint1` | `right.pinky.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `right_finger5_joint2` | `right.pinky.chain2` | A | 原生关节位置目标；统一正方向待核对 |
| `right_finger5_joint3` | `right.pinky.chain3` | A | 原生关节位置目标；统一正方向待核对 |
| `right_finger5_joint4` | `right.pinky.chain4` | A | 原生关节位置目标；统一正方向待核对 |
| `L_arm_shoulder_pan_joint` | `left.arm.J1` | A | 原生关节位置目标；统一正方向待核对 |
| `L_arm_shoulder_lift_joint` | `left.arm.J2` | A | 原生关节位置目标；统一正方向待核对 |
| `L_arm_elbow_joint` | `left.arm.J3` | A | 原生关节位置目标；统一正方向待核对 |
| `L_arm_wrist_1_joint` | `left.arm.J4` | A | 原生关节位置目标；统一正方向待核对 |
| `L_arm_wrist_2_joint` | `left.arm.J5` | A | 原生关节位置目标；统一正方向待核对 |
| `L_arm_wrist_3_joint` | `left.arm.J6` | A | 原生关节位置目标；统一正方向待核对 |
| `left_finger1_joint1` | `left.thumb.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `left_finger1_joint2` | `left.thumb.chain2` | A | 原生关节位置目标；统一正方向待核对 |
| `left_finger1_joint3` | `left.thumb.chain3` | A | 原生关节位置目标；统一正方向待核对 |
| `left_finger1_joint4` | `left.thumb.chain4` | A | 原生关节位置目标；统一正方向待核对 |
| `left_finger2_joint1` | `left.index.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `left_finger2_joint2` | `left.index.chain2` | A | 原生关节位置目标；统一正方向待核对 |
| `left_finger2_joint3` | `left.index.chain3` | A | 原生关节位置目标；统一正方向待核对 |
| `left_finger2_joint4` | `left.index.chain4` | A | 原生关节位置目标；统一正方向待核对 |
| `left_finger3_joint1` | `left.middle.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `left_finger3_joint2` | `left.middle.chain2` | A | 原生关节位置目标；统一正方向待核对 |
| `left_finger3_joint3` | `left.middle.chain3` | A | 原生关节位置目标；统一正方向待核对 |
| `left_finger3_joint4` | `left.middle.chain4` | A | 原生关节位置目标；统一正方向待核对 |
| `left_finger4_joint1` | `left.ring.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `left_finger4_joint2` | `left.ring.chain2` | A | 原生关节位置目标；统一正方向待核对 |
| `left_finger4_joint3` | `left.ring.chain3` | A | 原生关节位置目标；统一正方向待核对 |
| `left_finger4_joint4` | `left.ring.chain4` | A | 原生关节位置目标；统一正方向待核对 |
| `left_finger5_joint1` | `left.pinky.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `left_finger5_joint2` | `left.pinky.chain2` | A | 原生关节位置目标；统一正方向待核对 |
| `left_finger5_joint3` | `left.pinky.chain3` | A | 原生关节位置目标；统一正方向待核对 |
| `left_finger5_joint4` | `left.pinky.chain4` | A | 原生关节位置目标；统一正方向待核对 |

### 5.11 xArm7 + Ability

本体键：`multi_xarm7_with_ability`。URDF：`Robots_p/xarm+ability/multi_xarm7_with_ability.urdf`。

| 部位 | 左侧原始名称（近端 → 远端） | 右侧原始名称（近端 → 远端） |
|---|---|---|
| 机械臂 | `xarm_l_joint1` → `xarm_l_joint2` → `xarm_l_joint3` → `xarm_l_joint4` → `xarm_l_joint5` → `xarm_l_joint6` → `xarm_l_joint7` | `multi_xarm_r_joint1` → `multi_xarm_r_joint2` → `multi_xarm_r_joint3` → `multi_xarm_r_joint4` → `multi_xarm_r_joint5` → `multi_xarm_r_joint6` → `multi_xarm_r_joint7` |
| 拇指祖先链（含手内公共关节） | `thumb_q1` → `thumb_q2` | `multi_thumb_q1` → `multi_thumb_q2` |
| 食指祖先链（含手内公共关节） | `index_q1` → `index_q2` | `multi_index_q1` → `multi_index_q2` |
| 中指祖先链（含手内公共关节） | `middle_q1` → `middle_q2` | `multi_middle_q1` → `multi_middle_q2` |
| 无名指祖先链（含手内公共关节） | `ring_q1` → `ring_q2` | `multi_ring_q1` → `multi_ring_q2` |
| 小指祖先链（含手内公共关节） | `pinky_q1` → `pinky_q2` | `multi_pinky_q1` → `multi_pinky_q2` |

旧表 26 维；静态独立候选 26 维；mimic 8 维。

样本核对：本次无该本体 HDF5 样本证据，仅完成静态核对。

| 原始关节（Isaac 名称） | 结构位置 | 状态 | 从动恢复公式 / 候选动作 |
|---|---|---|---|
| `xarm_l_joint1` | `left.arm.J1` | A | 原生关节位置目标；统一正方向待核对 |
| `xarm_l_joint2` | `left.arm.J2` | A | 原生关节位置目标；统一正方向待核对 |
| `xarm_l_joint3` | `left.arm.J3` | A | 原生关节位置目标；统一正方向待核对 |
| `xarm_l_joint4` | `left.arm.J4` | A | 原生关节位置目标；统一正方向待核对 |
| `xarm_l_joint5` | `left.arm.J5` | A | 原生关节位置目标；统一正方向待核对 |
| `xarm_l_joint6` | `left.arm.J6` | A | 原生关节位置目标；统一正方向待核对 |
| `xarm_l_joint7` | `left.arm.J7` | A | 原生关节位置目标；统一正方向待核对 |
| `index_q1` | `left.index.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `index_q2` | `left.index.chain2` | M | q = 1.05851 × `index_q1` + (0) |
| `middle_q1` | `left.middle.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `middle_q2` | `left.middle.chain2` | M | q = 1.05851 × `middle_q1` + (0) |
| `ring_q1` | `left.ring.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `ring_q2` | `left.ring.chain2` | M | q = 1.05851 × `ring_q1` + (0) |
| `pinky_q1` | `left.pinky.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `pinky_q2` | `left.pinky.chain2` | M | q = 1.05851 × `pinky_q1` + (0) |
| `thumb_q1` | `left.thumb.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `thumb_q2` | `left.thumb.chain2` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_xarm_r_joint1` | `right.arm.J1` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_xarm_r_joint2` | `right.arm.J2` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_xarm_r_joint3` | `right.arm.J3` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_xarm_r_joint4` | `right.arm.J4` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_xarm_r_joint5` | `right.arm.J5` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_xarm_r_joint6` | `right.arm.J6` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_xarm_r_joint7` | `right.arm.J7` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_index_q1` | `right.index.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_index_q2` | `right.index.chain2` | M | q = 1.05851 × `multi_index_q1` + (0) |
| `multi_middle_q1` | `right.middle.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_middle_q2` | `right.middle.chain2` | M | q = 1.05851 × `multi_middle_q1` + (0) |
| `multi_ring_q1` | `right.ring.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_ring_q2` | `right.ring.chain2` | M | q = 1.05851 × `multi_ring_q1` + (0) |
| `multi_pinky_q1` | `right.pinky.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_pinky_q2` | `right.pinky.chain2` | M | q = 1.05851 × `multi_pinky_q1` + (0) |
| `multi_thumb_q1` | `right.thumb.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_thumb_q2` | `right.thumb.chain2` | A | 原生关节位置目标；统一正方向待核对 |

### 5.12 xArm7 + LEAP

本体键：`multi_xarm7_with_leap`。URDF：`Robots_p/xarm+leap/multi_xarm7_with_leap.urdf`。

| 部位 | 左侧原始名称（近端 → 远端） | 右侧原始名称（近端 → 远端） |
|---|---|---|
| 机械臂 | `joint1` → `joint2` → `joint3` → `joint4` → `joint5` → `joint6` → `joint7` | `multi_joint1` → `multi_joint2` → `multi_joint3` → `multi_joint4` → `multi_joint5` → `multi_joint6` → `multi_joint7` |
| 拇指祖先链（含手内公共关节） | `leap_l_12` → `leap_l_13` → `leap_l_14` → `leap_l_15` | `multi_leap_r_12` → `multi_leap_r_13` → `multi_leap_r_14` → `multi_leap_r_15` |
| 食指祖先链（含手内公共关节） | `leap_l_1` → `leap_l_0` → `leap_l_2` → `leap_l_3` | `multi_leap_r_1` → `multi_leap_r_0` → `multi_leap_r_2` → `multi_leap_r_3` |
| 中指祖先链（含手内公共关节） | `leap_l_5` → `leap_l_4` → `leap_l_6` → `leap_l_7` | `multi_leap_r_5` → `multi_leap_r_4` → `multi_leap_r_6` → `multi_leap_r_7` |
| 无名指祖先链（含手内公共关节） | `leap_l_9` → `leap_l_8` → `leap_l_10` → `leap_l_11` | `multi_leap_r_9` → `multi_leap_r_8` → `multi_leap_r_10` → `multi_leap_r_11` |
| 小指祖先链（含手内公共关节） | 缺失 | 缺失 |

旧表 40 维；静态独立候选 46 维；mimic 0 维。

**冲突关节：** `leap_l_0`, `leap_l_4`, `leap_l_8`, `multi_leap_r_0`, `multi_leap_r_4`, `multi_leap_r_8`。这些关节在本次 URDF 中不是 mimic，且被驱动配置覆盖；不能以旧表未列入为由判定为耦合。

样本核对：本次无该本体 HDF5 样本证据，仅完成静态核对。

| 原始关节（Isaac 名称） | 结构位置 | 状态 | 从动恢复公式 / 候选动作 |
|---|---|---|---|
| `joint1` | `left.arm.J1` | A | 原生关节位置目标；统一正方向待核对 |
| `joint2` | `left.arm.J2` | A | 原生关节位置目标；统一正方向待核对 |
| `joint3` | `left.arm.J3` | A | 原生关节位置目标；统一正方向待核对 |
| `joint4` | `left.arm.J4` | A | 原生关节位置目标；统一正方向待核对 |
| `joint5` | `left.arm.J5` | A | 原生关节位置目标；统一正方向待核对 |
| `joint6` | `left.arm.J6` | A | 原生关节位置目标；统一正方向待核对 |
| `joint7` | `left.arm.J7` | A | 原生关节位置目标；统一正方向待核对 |
| `leap_l_0` | `left.index.chain2` | Δ | 原生关节位置目标；统一正方向待核对 |
| `leap_l_1` | `left.index.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `leap_l_2` | `left.index.chain3` | A | 原生关节位置目标；统一正方向待核对 |
| `leap_l_3` | `left.index.chain4` | A | 原生关节位置目标；统一正方向待核对 |
| `leap_l_4` | `left.middle.chain2` | Δ | 原生关节位置目标；统一正方向待核对 |
| `leap_l_5` | `left.middle.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `leap_l_6` | `left.middle.chain3` | A | 原生关节位置目标；统一正方向待核对 |
| `leap_l_7` | `left.middle.chain4` | A | 原生关节位置目标；统一正方向待核对 |
| `leap_l_8` | `left.ring.chain2` | Δ | 原生关节位置目标；统一正方向待核对 |
| `leap_l_9` | `left.ring.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `leap_l_10` | `left.ring.chain3` | A | 原生关节位置目标；统一正方向待核对 |
| `leap_l_11` | `left.ring.chain4` | A | 原生关节位置目标；统一正方向待核对 |
| `leap_l_12` | `left.thumb.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `leap_l_13` | `left.thumb.chain2` | A | 原生关节位置目标；统一正方向待核对 |
| `leap_l_14` | `left.thumb.chain3` | A | 原生关节位置目标；统一正方向待核对 |
| `leap_l_15` | `left.thumb.chain4` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_joint1` | `right.arm.J1` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_joint2` | `right.arm.J2` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_joint3` | `right.arm.J3` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_joint4` | `right.arm.J4` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_joint5` | `right.arm.J5` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_joint6` | `right.arm.J6` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_joint7` | `right.arm.J7` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_leap_r_0` | `right.index.chain2` | Δ | 原生关节位置目标；统一正方向待核对 |
| `multi_leap_r_1` | `right.index.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_leap_r_2` | `right.index.chain3` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_leap_r_3` | `right.index.chain4` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_leap_r_4` | `right.middle.chain2` | Δ | 原生关节位置目标；统一正方向待核对 |
| `multi_leap_r_5` | `right.middle.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_leap_r_6` | `right.middle.chain3` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_leap_r_7` | `right.middle.chain4` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_leap_r_8` | `right.ring.chain2` | Δ | 原生关节位置目标；统一正方向待核对 |
| `multi_leap_r_9` | `right.ring.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_leap_r_10` | `right.ring.chain3` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_leap_r_11` | `right.ring.chain4` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_leap_r_12` | `right.thumb.chain1` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_leap_r_13` | `right.thumb.chain2` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_leap_r_14` | `right.thumb.chain3` | A | 原生关节位置目标；统一正方向待核对 |
| `multi_leap_r_15` | `right.thumb.chain4` | A | 原生关节位置目标；统一正方向待核对 |

## 6. 接入训练前仍要解决的三个问题

1. **五处 active 表冲突。** 对照对应 HDF5 动作与 USD 的实际驱动/耦合定义；若数据记录了完整可控目标，不能按旧表静默丢列。即使某条演示的关节没有变化，也不能据此判为从动。
2. **统一语义与正方向。** 对数字命名的轴及拇指特殊结构，用 FK 小幅扰动、关节局部坐标和图像核对，确定 FE/AA/对掌语义、零点与 sign；结果应写入显式映射，不由网络猜测。
3. **训练和执行闭环一致。** 按 action_names 读取，mask 有效维度，反归一化和逆映射，再按拓扑恢复 mimic；检查原生→统一→原生往返，以及左右手不互换。

本次没有将任何 `Δ` 自动加入或删除训练监督，也没有把结构 chain 编号作为已经验证的跨机器人共享语义。
