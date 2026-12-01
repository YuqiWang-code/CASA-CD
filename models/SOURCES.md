# Sources

本树只保留 Run1（CASA-STRAC）需要的代码；历史实现见 git 历史与 `docs/`。

- **骨干**：`model/mobilenet_v2.py` 从 [WDMF-Net](https://github.com/LYT-Works/WDMF-Net)（revision `453c549`）的 MobileNetV2 特征提取改写，使用 ImageNet 预训练 `mobilenet_v2-b0353104.pth`，取到 320 通道。共享编码器同时给 TAR/DCR 与 SSR/STRAC 的 128² stem（16ch）。
- **重参数化**：`model/str_reparam.py`、`str_dcr.py`、`str_tar.py`、`layers/temporal_spatial_rep.py` 的多分支折叠遵循项目保留的 [STR-RepNet](others/STR-RepNet) 参考；`cg` TAR 的竞争门（`g=σ(1×1(pos−neg))`，零初始化）是项目设计，不是外来组件。
- **子像素精化（SSR）**：把 128² 的 4bpp 预测经 `PixelShuffle` 直接拼成 256² 的做法参考 ESPCN（[Shi et al., CVPR 2016](https://arxiv.org/abs/1609.05158)）与后续高效超分/分割头设计；`PixelUnshuffle` 分支、SSR 的 112 列融合与新增头初始化是项目设计。SSR 不使用 coarse-logit 旁路或零初始化 γ，这一点与 Run13 的 FineRefine 有意不同。
- **跨日期/跨尺度注意力**：双时相交叉注意力用于变化检测的背景见 ChangeFormer（[Bandara & Patel, IEEE TGRS 2022](https://arxiv.org/abs/2201.01266)）与 ICIF-Net（[Fang et al., IEEE TGRS 2022](https://arxiv.org/abs/2107.07745)）的跨尺度融合；本树的 Q 全分辨率、K/V 两级压缩、双向（A→B / B→A）非对称结构是项目设计。
- **原型压缩**：用少量软原型概括 KV token 的思路与可变形/原型注意力及 token 合并（[ToMe, ICLR 2023](https://arxiv.org/abs/2210.09461)）同源；本树的 `w⁺=softmax(z)`、`w⁻=softmax(−z)` 双原型、`z` 用 change guide 的 per-cell 标准化打分、以及 `fixed` 棋盘格对照，都是项目自己的设计，不复现上述方法。
- **注意力实现**：`F.scaled_dot_product_attention` 见 [PyTorch 文档](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)；缩放只做一次 `1/√8`，无 dropout、无 FFN、无相对位置表。
- **变化检测任务与局部结构**：Zang et al., CVPR 2025（特征频谱视角）、OpenDPR, CVPR 2026 提供机制背景；均不构成本树组件的直接来源，也不声称可迁移的 SOTA 数字。
- **训练协议**：Adam 分组（encoder/body 耦合 L2，`context.*` 解耦 wd）使用 [PyTorch Adam](https://docs.pytorch.org/docs/stable/generated/torch.optim.Adam.html) 的逐组设置，与服务器版本一致；四级深监督与 guide 系数是项目冻结协议，不是本轮的注意力创新。

本地归档论文索引见 [`../docs/参考文献/文献索引.md`](../docs/参考文献/文献索引.md)。
