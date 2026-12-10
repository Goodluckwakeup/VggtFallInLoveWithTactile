# 第三方来源

本项目引用上游代码与预训练模型；不将它们宣称为本项目原创。下列源码以固定版本 Git 子模块引用，不复制权重。

| 项目 | 来源 | 固定提交 |
|---|---|---|
| openpi | https://github.com/Physical-Intelligence/openpi.git | `215abfb217dbac7d5f1273282331b9b1866c0479` |
| lingbot-touch | https://github.com/Robbyant/lingbot-touch.git | `dec8025b212e7099b235cc2ef13a4921a7e59545` |
| vggt | https://github.com/facebookresearch/vggt.git | `a288dd0f14786c93483e45524328726ab7b1b4ce` |

上游许可证见 openpi 的 `LICENSE` 与 `LICENSE_GEMMA.txt`、LingBot-Touch 的 `LICENSE` 与 `THIRD_PARTY_NOTICES.md`、VGGT 的 `LICENSE.txt`。代码、权重与数据许可可能不同，需分别遵守。

官方评测依赖 [Bench2Dex](https://github.com/Bench2Dex/Bench2Dex)，固定提交 `1adaa1be0bb462dd3d4425110cdd614b933992c9`；任务场景和成功判据来自该项目。资产来自 [Bench2Dex/Assets](https://huggingface.co/datasets/Bench2Dex/Assets)，revision `bf65215f844d1fca30750e4cc70d7266650abf0a`。仓库视频是该环境中的模型评测录屏；官方模型资产、纹理及示范数据未随仓库分发。

历史 UniVTAC 工具依赖上游场景资产，本次不包含这些资产。NVIDIA Isaac Sim 和本机驱动库不在本仓库中分发。

本次未替用户选择本项目自有代码的开源许可证；仓库公开可见不代表自动授予任何开源许可证。
