# 上传文件夹到离线训练服务器

上传整个 VggtFallInLoveWithTactile 目录到服务器本地的 Linux 文件系统。上传工具请选择二进制传输并包含隐藏文件。目录内已有独立的 venv、runtime、weights、third_party、代码和调试样本。无需上传 training_bundle.tar 或单独的 code 目录。

把正式数据放在服务器可访问的位置。需要 Bench2Dex/download_manifest.json 和 Bench2Dex/teleopdata/dataset 下的 replay-generalization 文件。可上传已有数据或直接挂载移动硬盘。工程目录中的 26 条样本仅供调试。

首次在服务器进入工程目录，执行以下命令，将 /data/Bench2Dex 换成实际数据路径。若与工程同级且名为 Bench2Dex，可省略该参数。

    bash setup_linux.sh /data/Bench2Dex

在服务器上执行这一步。脚本将 venv 改名为 .venv，恢复 exFAT 无法保存的 Linux 链接和执行权限，逐项检查预训练文件，重新生成本机路径，检查 CUDA 和 BF16，并保留 configs/training/server.local.yaml 的训练参数。使用 Linux x86_64、兼容驱动和系统库，无需下载依赖。

检查通过后依次执行，每一步成功再进行下一步。

    .venv/bin/python -I scripts/portable_server.py prepare
    .venv/bin/python -I scripts/portable_server.py stage1
    .venv/bin/python -I scripts/portable_server.py stage2

首次 prepare 检查完整数据、几何和划分。失败时请保留错误输出，已完成的缓存可复用。两阶段默认单卡直接 batch 128，梯度累积 1 次。H200 尚未实测该批量的显存占用。运行日志写入 logs，训练检查点写入 checkpoints。
