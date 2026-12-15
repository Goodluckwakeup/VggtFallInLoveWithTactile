# 当前 TacMap → LingBot-Touch 输入转换

本页解释现有代码，不表示本次已运行训练或十二本体联合前向。

1. 读取 HDF5 的 `robot/tactile/distance_along_normal_m/<site>`，保留其米制深度标量。它不是标定的牛顿力，也不是直接输入的 RGB 触觉照片。
2. 每指从静态传感表面固定选择 32 点；采样索引来自对应本体布局。瞬时接触不会改变选点。输入图分辨率须与布局的 `map_shape` 一致，不可跨分辨率套索引。
3. 对选点值计算 `s = clip(depth / max_distance_m, 0, 1)`，其中范围来自当前 episode 的 `robot/tactile/meta/max_distance_m`；组成信号 `[0, 0, s]`，使用 `visuotactile` 模态入口。这三个通道不是采样点的三维空间坐标。
4. 另行提供采样点的 `pos_xyz` 和静态 `coverage`。点坐标由真实传感表面几何映射到 LingBot canonical-right 参考空间；多本体布局生成器使用左手镜像、表面法向、PCA 长轴、平移和尺度匹配。RH5DG2 可以复用先前布局。该映射是工程适配，PCA 方向及跨传感器语义仍需验证。
5. 取当前及之前共 16 帧，初始不足时复制本轨迹首帧。两手信号合计 `[B,2,16,5,32,3]`；冻结的同一个 Small-clip16 编码器分别处理左右手。

单手编码器接收：

| 输入 | 形状/值 |
|---|---|
| signal | `[B,16,5,32,3]` |
| pos_xyz | `[5,32,3]`，与信号独立的点位置 |
| coverage | `[5,32]` bool，表示几何覆盖而非是否接触 |
| modality | `visuotactile` |

Allegro/LEAP 缺失小指，保留槽位但设置 `coverage=False`，编码器会剔除对应点，不能把零填充值当作真实触觉。

Small 的 tubelet_size=4，将 16 帧分为四组时间片。五指手每手得到 `4×5×32=640` 个 tokens；四指手为 512 个。四层输出拼接后宽度为 1536。随后共享的可训练同指读出将其压缩为每指 256 维摘要；该摘要既直接条件化动作专家，也产生局部 VGGT 读取 Query。

代码入口：

- `src/vggt_tactile_vla/data/bench2dex_interfaces.py`：采样与信号归一化。
- `scripts/data/build_bench2dex_layouts.py`：几何坐标映射与覆盖布局。
- `src/vggt_tactile_vla/data/bench2dex_multitask.py`：因果历史和双手信号组装。
- `src/vggt_tactile_vla/models/tactile_readout.py`：冻结编码器与同指读出。

新机器上的原始 HDF5 下载完成不代表布局、归一化缓存或训练环境已经准备完成。相关联调等待用户后续指令。
