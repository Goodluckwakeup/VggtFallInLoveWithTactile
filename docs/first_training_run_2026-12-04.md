# 首次两阶段实验

用户批准 Stage 1 2,000 次优化器更新、Stage 2 30,000 次更新，并要求后台运行。有效 batch 64，microbatch 8、梯度累计 8。Stage 1 新增模块峰值 lr=1e-4、warmup 100；Stage 2 新增模块 5e-5、预训练专家 1e-5、warmup 1000；各阶段余弦降至峰值 10%。VLM、VGGT、LingBot 始终冻结。

后台入口 scripts/background_first_experiment.py：等真实 Stage 1 单步检查完成，再执行 Stage 2 单步检查，两者成功后启动 scripts/run_first_two_stages.py。正式 Stage 1 成功完成 2000 步后，以其 best.pt（不存在则 latest.pt）初始化 Stage 2。检查和正式训练各有独立目录；检查权重不作为正式训练起点。异常停止后续流程。

初次真实样本检查发现原 200 token 上限会截断长任务指令与状态组成的前缀，已提升到 256，停止旧检查并重新运行 v2。此变更不改变网络宽度或预训练权重形状。

训练数据 53,846 个窗口，验证 6,822，测试 6,842，按 40/5/5 原始轨迹组划分，同源视觉变体不跨组。两阶段采样量分别约等于 2.38 和 35.66 次完整训练窗口量；采用组均衡有放回采样，不等同精确 epoch 遍历。

RH5DG2 几何适配存于数据盘 data/rh5dg2_lingbot_calibration_v1，属于实验性工程标定，不是官方传感器标定。已有坐标不变性与图像投影检查，迁移效果需要训练对照验证。触觉采用法向接触深度/固定 15 mm 范围，不能解释为已标定三维力。

状态：logs/two_stage_2026-12-04/launch_status.json（检查及总流程），status.json（正式阶段）。日志：同目录 background.log、stage2_preflight.log、stage1.log、stage2.log；逐步指标：logs/stage{1,2}_first_2026-12-04/metrics.jsonl。权重：/ET3DLAB/revo_tactlie/vggt_tactile_vla/checkpoints/stage{1,2}_first_2026-12-04/。

初始时长参考：Stage 1 约十小时量级，Stage 2 数天量级。不是完成承诺，以真实更新吞吐为准。后台运行不意味着助手能在没有新对话时主动发送进度消息；进度持续写入日志。

## 2026-12-08 用户修订

用户要求 Stage 2 到 15,000 步停止并测试，覆盖原 30,000 步预算。运行中的训练代码不热更新；独立守护 scripts/stop_at_15000_and_evaluate.py 等待第 15k 步验证事件（此前 latest.pt 已原子保存），暂停并核对保存步数，固定 step_15000.pt，退出训练和旧监督进程，再自动执行离线测试。不会改变当前学习率日程。

测试对比验证最优 best.pt 与 step_15000.pt，在固定 256 个测试窗口计算正常／清零／打乱条件的 flow loss，并在固定 64 窗口计算 10 步采样动作误差。动作误差为归一化空间误差，不是闭环成功率；条件扰动也可能造成分布偏移，不能单凭它证明模态的因果贡献。状态与结果位于 logs/stop_at_15000/。
