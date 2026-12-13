# 十二种本体动作与触觉接口验证交接（2026-12-13）

本次完成动作维度修正、官方资产几何适配及真实冻结 Small-clip16 编码器 CPU 数值验证。未启动 GPU 或训练，未制作全集训练缓存。

## 动作接口结论

采用共享动作专家＋机器人独立投影层。注册表已修正；按名称取列，不按 HDF5 原始数组位置取列。以下是独立驱动动作维度，HDF5 完整向量仍可含从动关节。

| 机器人 | 旧维度 | 修正维度 | 编码器两手 token 数 |
|---|---:|---:|---|
| multi_iiwa7_with_sharpa | 54 | 58 | 640 / 640 |
| multi_jaka_zu7_dexhand021_with_flange | 52 | 52 | 640 / 640 |
| multi_panda_with_allegro | 32 | 46 | 512 / 512 |
| multi_panda_with_orca | 40 | 48 | 640 / 640 |
| multi_rm_65_with_revo2 | 24 | 24 | 640 / 640 |
| multi_ur5_rh56dfx_with_flange | 24 | 24 | 640 / 640 |
| multi_ur5_rh5dg2_with_flange | 38 | 38 | 640 / 640 |
| multi_ur5_schunk_hand_with_flange | 30 | 30 | 640 / 640 |
| multi_ur5_shadow_hand_with_flange | 56 | 60 | 640 / 640 |
| multi_ur5_wuji_with_flange | 52 | 52 | 640 / 640 |
| multi_xarm7_with_ability | 26 | 26 | 640 / 640 |
| multi_xarm7_with_leap | 40 | 46 | 512 / 512 |

最大动作维度 60。依据：URDF 非固定非 mimic＋机器人驱动正则，并逐项核对 USD PhysicsRevoluteJoint 的 angular drive、非零限位及未显式禁用。五处冲突已消解为采用驱动与资产定义，不采用冲突的顶层 active 列表。保留 legacy_active_joint_names 供审计。

URDF mimic 仍由项目 expand_action 按拓扑恢复；USD 文件没有 mimic 字段不能证明其运行时自动恢复。未进行本次仿真运行，因此报告不声明动态跟踪或物理成功。

## 触觉验证结论

- 十二种真实官方点位／法向资产已补齐；布局在数据盘 `data/bench2dex_all/layouts`。
- 两手固定五指槽位，每指 32 点；Allegro/LEAP 缺失小指 coverage=False，其余存在指覆盖有效。
- 坐标有限、绝对值小于 2、采样索引不重复；生成时做可逆几何变换检查。RH5DG2 保留旧布局。
- 实际加载 Small-clip16 encoder.pt，在 CPU 对每种手输入零接触和受控压力脉冲；两手输出均有限且响应有差异。五指手每手 640 tokens，四指手每手 512 tokens，特征宽度 1536。
- 这验证几何与编码器数值接口可运行。脉冲为合成输入，并非真实接触样本；全部机器人真实时序的语义保真度及预训练表征对动作的收益尚未证明。
- PCA 长轴方向和左手镜像属于工程适配假设；尚未完成逐传感器图像叠加或接触方向标定。此项应作为实验风险记录，不能标成官方传感器标定通过。

## 交给其他对话的接口约定

1. 使用当前 configs/bench2dex/embodiments.json；旧注册表、旧规范化统计和旧预处理 manifest 不能混用，新动作维度要求重新计算。
2. 使用数据盘布局；触觉标量深度除以每条 episode 的 max_distance_m，输入 Z∈[0,1]，XY=0，模态 visuotactile。
3. 原始触觉分辨率必须匹配布局 map_shape；数据若有降采样应显式重采样／重生成索引，禁止直接套用。
4. 真实 HDF5 名称与模态检查、全集预处理、完整模型 CUDA 联调由另一个对话完成；本次只覆盖接口任务。

## 证据与复现

- 注册表：configs/bench2dex/embodiments.json。
- logs/interface_validation_2026-12-13/action_report.json：每个独立动作的 USD drive 与限位。
- logs/interface_validation_2026-12-13/usd_layers.json 和 *.usda：12 组 USD 主文件／物理层导出。
- logs/interface_validation_2026-12-13/tactile_report.json：24 个手编码结果。
- scripts/data/check_bench2dex_usd_constraints.py：CPU USD 层导出，需配置 Isaac 自带 USD Python 与动态库路径。
- scripts/data/finalize_bench2dex_action_check.py：逐关节 USD 证据验证与注册表状态更新。
- scripts/data/validate_bench2dex_tactile.py：真实预训练编码器 CPU 检查。

请注意：本报告的“完成”指本次静态与数值接口交付，不代表跨传感器学习效果已实验验证。
