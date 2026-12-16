VGGT × Tactile × pi0.5 服务器训练包

1. 将归档解包到服务器Linux文件系统（ext4/xfs），不要直接在exFAT盘中解包。
   sha256sum -c SHA256SUMS
   mkdir -p /your/linux/workspace
   tar -xf training_bundle.tar -C /your/linux/workspace
   cd /your/linux/workspace/VggtFallInLoveWithTactile

2. 用包内Python重建路径并检查环境（无需联网）：
   runtime/python311/bin/python3.11 -I scripts/portable_server.py bootstrap --dataset /实际挂载位置/Bench2Dex
   此命令仅写入服务器本地配置和venv路径。GPU默认为单卡H200，按用户指定microbatch=128、effective batch=128、梯度累积1次，两阶段相同。
   不进行自动档位探测。H200显存实际占用待首次运行确认；当前入口不是DDP训练。

3. 完整预处理（首次需要，读取2900条replay，可能耗时较长）：
   .venv/bin/python -I scripts/portable_server.py prepare
   默认缓存保存在工程data/bench2dex_all/prepared，需在服务器预留充足空间。
   几何异常会停止并报告，不会自动跳过；重复执行可复用此前通过的缓存。
   必须准备成功且生成具有train/val/test划分的manifest后才能正式训练。

4. 开始两阶段训练：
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
未知服务器环境不能保证二进制直接兼容；bootstrap会先检查。若不兼容，使用requirements/training.lock.txt与scripts/environment/setup_venv.py在目标机重建（详见docs/venv_training.md）。
完整数据已做2900条文件存在与大小核对；没有把完整数据预处理/长训宣称为已完成。26条样本已在原服务器通过两阶段真实训练冒烟。
