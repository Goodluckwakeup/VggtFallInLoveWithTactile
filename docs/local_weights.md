# 镜像优先的本地权重准备

固定版本、文件大小、SHA256、首选镜像与后备地址保存在 [`configs/pretrained_weights.json`](../configs/pretrained_weights.json)。文件默认保存到仓库 `weights/`；大权重和本机绝对路径配置由 Git 忽略。

| 资源 | 本地路径 | 来源与范围 |
|---|---|---|
| π₀.₅ OpenPI PyTorch | `weights/pi05_base_pytorch/model.safetensors` | HF 镜像的 `yyshi0619/pi05-base-pytorch` 社区格式转换，约 14.47GB |
| 原版 VGGT-1B | `weights/vggt_1b/model.pt` | ModelScope `facebook/VGGT-1B`，约 5.03GB，官方 HF 发布同一 SHA256 |
| LingBot Small-clip16 | `weights/lingbot_touch_small_clip16/{config.json,encoder.pt}` | 官方 ModelScope，与项目历史实训权重 SHA256 一致，约 87MB |
| PaliGemma tokenizer | `weights/tokenizer_cache/big_vision/paligemma_tokenizer.model` | 官方 `big_vision` GCS 固定对象版本，约 4.3MB；另核对官方 MD5 |

π₀.₅ **不是本项目之前机器上自行转换的产物**。其模型卡声明从官方 `pi05_base/params` 转换，未微调；本地可验证下载 SHA256、safetensors 参数名称和形状，尚未与官方 JAX 原始张量逐一比对。该转换的动作专家保留未使用的词表头；当前 loader 会按 checkpoint 是否含有该头处理。下载校验与完整模型严格加载、前向验证是不同层次。

来源：[π₀.₅ 转换说明](https://huggingface.co/yyshi0619/pi05-base-pytorch)、[原版 VGGT](https://huggingface.co/facebook/VGGT-1B)、[LingBot 官方镜像](https://modelscope.cn/models/Robbyant/lingbot-touch-small)。模型及其组成部分仍适用上游条款，下载不改变许可证。

## 下载、续传与验证

只需要 Python 3.10+ 标准库，无需先安装完整训练环境：

```bash
python3 scripts/download_pretrained_weights.py
```

如果本机需要 HTTP 代理，用 `--proxy http://127.0.0.1:PORT` 显式指定实际端口。否则沿用当前环境的代理设置；国内镜像是否经过代理应按实际网络选择。

脚本优先使用清单中的镜像，分段检查 HTTP `Content-Range`，在同一 `.part` 文件中写入，不额外拼接一份完整大文件。状态保存为 `.download.json`；远端中断时保留完整块，并续传已接收的块内前缀。最终仅在大小和完整 SHA256 都通过后，才将 `.part` 改为正式文件名。已有正式文件校验失败会报错，不自动覆盖。不要同时启动两个进程下载同一个目标文件。

```bash
# 指定单个资源，并发与代理
python3 scripts/download_pretrained_weights.py \
  --only pi05_base_pytorch/model.safetensors --workers 8 \
  --proxy http://127.0.0.1:PORT

# 完整检查七个文件；报告保存在 weights/verification_report.json
python3 scripts/download_pretrained_weights.py --verify-only
```

七个文件合计约 19.59GB，另需少量下载状态空间。脚本要求至少保留 2GiB 余量；初次传输需准备足够磁盘空间。

## 生成本机配置

```bash
# 再次核对完整 SHA256 后，生成被 Git 忽略的本机绝对路径配置
python3 scripts/configure_local_weights.py
export OPENPI_DATA_HOME="$PWD/weights/tokenizer_cache"
```

生成 `configs/bimanual_pi05.local.json`。原 `configs/bimanual_pi05.json` 及历史实验配置保持原有记录。全集训练入口支持 `--config configs/bimanual_pi05.local.json`；历史单机器人训练器仍固定读取默认配置及旧数据路径，需后续专门适配后再运行。

权重中已包含 π₀.₅ 的视觉语言骨干，不需要再下载独立 PaliGemma 大模型权重。`OPENPI_DATA_HOME` 必须在启动前设置，才能让上游 tokenizer 使用本地缓存；单纯生成 JSON 不会修改进程环境。

本步骤不安装匹配的 OpenPI / Transformers 替换环境、不准备机器人数据或触觉布局，也不启动训练或仿真。完整模型联调仍是后续工作。
