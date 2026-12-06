# 第三方组件与许可（发布前请核对）

本项目自身代码采用 MIT 许可（见 LICENSE）。**打包成 exe 分发时**，exe 里打包了以下第三方库，
按它们的许可证要求需要保留版权声明：

| 组件 | 许可 | 说明 |
| --- | --- | --- |
| NumPy | BSD-3-Clause | 必需；需随分发附带其许可文本 |
| Pillow | MIT-CMU (HPND) | 导出 GIF / 渲染用；需附带许可文本 |
| Tkinter / Tcl-Tk | BSD 类（Tcl/Tk License） | Python 自带 GUI；如果分发 Python 运行时需附带 |
| PyTorch（可选） | BSD-3-Clause | 仅在使用 `--backend torch` 或打包版包含它时才需要 |

## 参考项目（未复制代码）

写作过程中参考过 `snake-ai-master`（**Apache License 2.0**）的**项目结构与思路**（gym + stable-baselines3 的蛇 AI 实现）。
本项目所有代码（环境、网络、训练循环、界面）都是从零写的，**没有复制该项目的源码**，因此不需要附带它的许可文本。
如果之后打算直接复用其中任何代码片段，必须：
1. 保留该文件原有的 Apache-2.0 头部与许可文本；
2. 在 README 中注明来源与修改；
3. 提供其 LICENSE 副本与 NOTICE（若该项目有 NOTICE 文件）。
Apache-2.0 与 MIT 可以共存于同一发行物，但被引入的 Apache-2.0 文件仍然受 Apache-2.0 约束。
