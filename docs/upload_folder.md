# 上传文件夹到离线训练服务器

上传整个 VggtFallInLoveWithTactile 目录到服务器本地的 Linux 文件系统。上传工具请选择二进制传输并包含隐藏文件。目录内已有独立的 venv、runtime、weights、third_party、代码和调试样本。无需上传 training_bundle.tar 或单独的 code 目录。

把正式数据放在服务器可访问的位置。需要 Bench2Dex/download_manifest.json 和 Bench2Dex/teleopdata/dataset 下的 replay-generalization 文件。可上传已有数据或直接挂载移动硬盘。工程目录中的 26 条样本仅供调试。

首次在服务器进入工程目录，先按下文设置 configs/training/bench2dex.yaml 的 data.raw_root，再执行：

    bash setup_linux.sh

在服务器上执行这一步。脚本将 venv 改名为 .venv，恢复 exFAT 无法保存的 Linux 链接和执行权限，逐项检查预训练文件，重新生成本机路径，检查 CUDA 和 BF16，并保留 configs/training/bench2dex.yaml 的训练参数。使用 Linux x86_64、兼容驱动和系统库，无需下载依赖。

检查通过后依次执行，每一步成功再进行下一步。

    .venv/bin/python -I scripts/portable_server.py prepare
    .venv/bin/python -I scripts/portable_server.py stage1
    .venv/bin/python -I scripts/portable_server.py stage2

首次 prepare 检查完整数据、几何和划分。失败时请保留错误输出，已完成的缓存可复用。两阶段默认单卡直接 batch 128，梯度累积 1 次。H200 尚未实测该批量的显存占用。运行日志写入 logs，训练检查点写入 checkpoints。

原始数据目录统一在 configs/training/bench2dex.yaml 中设置：

```yaml
data:
  raw_root: /data/Bench2Dex
```

在已有 data 段中修改 raw_root，不要删除其他字段。支持绝对路径；相对路径以工程根目录为基准，默认 ../Bench2Dex。
先修改此项，再执行 bash setup_linux.sh。初始化不会重置batch、学习率或训练步数。
prepare直接读取此YAML，不再读取runtime/server_paths.json。原有setup_linux.sh路径参数仍兼容，会将路径写回YAML。
新服务器仍须初始化一次以修复离线环境；单纯配置路径不能替代初始化。

唯一训练配置为 configs/training/bench2dex.yaml。旧server.local.yaml已退役，不再被入口读取；后续只修改bench2dex.yaml。
