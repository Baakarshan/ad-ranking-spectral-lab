# 广告精排中的统一建模与谱诊断

在淘宝展示广告和快手短视频上比较序列与非序列特征交互、谱软化、稠密参数扩展和推理成本。研究协议与验收指标见 [项目说明](docs/project-brief.md)。

在 Linux 上执行 `bash scripts/prefetch.sh` 校验并准备两个 RecZoo 官方数据压缩包。原始数据、视觉嵌入和检查点放在本地 work/ 下。完整实验入口为 `bash scripts/run.sh`。

正式矩阵共 19 次，依次为淘宝横评 5 次、淘宝稠密缩放 4 次、快手组件对照 6 次、淘宝多种子补测 4 次。入口在项目虚拟环境中先做数据校验、100 步冒烟和双卡吞吐试速，然后从已有检查点续跑。进度保存在 `work/progress.json` 与 `work/current.json`。详细模型口径见 [实现说明](docs/implementation.md)。
