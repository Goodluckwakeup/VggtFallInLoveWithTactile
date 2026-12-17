VGGT × Tactile × pi0.5 服务器训练包

在移动硬盘 Bench2Dex_Training 目录中运行以下命令。将 /your/linux/workspace 换成服务器本地 Linux 磁盘上的工作目录。

    bash install.sh /your/linux/workspace
    cd /your/linux/workspace/VggtFallInLoveWithTactile

安装脚本默认从移动硬盘同级 Bench2Dex 读取数据。若已复制到服务器，可将数据目录作为第二个参数传入。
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
