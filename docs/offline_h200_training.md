VGGT × Tactile × pi0.5 服务器训练包

在移动硬盘 Bench2Dex_Training 目录中运行以下命令。将 /your/linux/workspace 换成服务器本地 Linux 磁盘上的工作目录。

    bash install.sh /your/linux/workspace
    cd /your/linux/workspace/VggtFallInLoveWithTactile

安装前在 code/configs/training/server.local.yaml 的 data.raw_root 指定原始数据目录；相对路径以安装后的工程根目录为基准。也兼容将数据目录作为安装脚本第二个参数传入并写回YAML。
脚本校验归档、解包、应用 code 目录下的 src、scripts、configs，并重新生成 Python 路径。已有同名工程时会停止以保护训练记录。
可以直接查看或修改 code/configs/training/server.local.yaml。安装时此文件会复制到服务器。两阶段默认 microbatch 和 effective_batch 都为 128，累积 1 次，单卡运行。H200 尚未实测。

1. 完整预处理（首次需要，读取2900条replay，可能耗时较长）：
   .venv/bin/python -I scripts/portable_server.py prepare
   默认缓存保存在工程data/bench2dex_all/prepared，需在服务器预留充足空间。
   几何异常会停止并报告，不会自动跳过；重复执行可复用此前通过的缓存。
   必须准备成功且生成具有train/val/test划分的manifest后才能正式训练。

2. 开始两阶段训练：
   .venv/bin/python -I scripts/portable_server.py stage1
   .venv/bin/python -I scripts/portable_server.py stage2
   Stage2默认读取Stage1的latest.pt。
   参数文件：configs/training/server.local.yaml；无需更改Python源码。
   日志：logs/bench2dex_all_yaml_stage1（或stage2）
   检查点：checkpoints/bench2dex_all_yaml_stage1（或stage2）
   恢复：.venv/bin/python -I scripts/train.py --config configs/training/server.local.yaml --mode full --stage 1 --resume checkpoints/bench2dex_all_yaml_stage1/latest.pt

附加检查：
   .venv/bin/python -I scripts/train.py --config configs/training/server.local.yaml --mode smoke --stage 1
   .venv/bin/python -I scripts/train.py --config configs/training/server.local.yaml --mode smoke --stage 2

环境边界：包来自Linux x86_64，Python3.11.15、Torch2.7.1 CUDA12.6；目标机器须提供兼容NVIDIA驱动、BF16 GPU及兼容系统动态库。
未知服务器环境不能保证二进制直接兼容；bootstrap会先检查。

检查点保留：latest.pt 每250步覆盖保存，best.pt 每100步验证且改善时覆盖保存；阶段末也执行验证与latest保存。
Stage 2 额外按 full.stage2_snapshot_interval（默认5000）保留 step_005000.pt 至 step_030000.pt，共6份，不滚动删除。
两阶段完成默认共10个checkpoint文件（不含基础权重）。编号快照包含可训练参数、优化器与恢复状态，仍依赖基础权重。
旧服务器YAML缺少新字段时默认5000；仅调整该保留间隔不影响已有checkpoint恢复，其余训练设置仍严格匹配。
更新离线服务器需要同步 scripts/train_bench2dex_all.py 与 src/vggt_tactile_vla/training_config.py；正在运行的进程需从checkpoint恢复后才会使用新逻辑。

2026-12-17 用户确认：第一阶段 updates 改为5000，warmup仍为100；第二阶段保持30000步、warmup1000。服务器batch128/累积1、第二阶段每5000步保留快照不变。请在启动新训练前使用更新后的server.local.yaml；已有checkpoint恢复仍严格检查训练步数等设置。

原始数据路径已统一为data.raw_root，详见docs/upload_folder.md。prepare不再读取旧runtime/server_paths.json。
