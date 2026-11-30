# Sources

本树只保留 Run13（HRA-LSD）需要的代码；历史实现见 git 历史与 `docs/`。

- **骨干**：`model/mobilenet_v2.py` 从 [WDMF-Net](https://github.com/LYT-Works/WDMF-Net)（revision `453c549`）的 MobileNetV2 特征提取改写，使用 ImageNet 预训练 `mobilenet_v2-b0353104.pth`，取到 320 通道。共享编码器同时给 TAR/DCR 与 HRA-LSD 的 stem（16ch,128²）。
- **重参数化**：`model/str_reparam.py`、`str_dcr.py`、`str_tar.py` 的多分支折叠遵循项目保留的 [STR-RepNet](others/STR-RepNet) 参考；`cg` TAR 的竞争门（`g=σ(1×1(pos−neg))`，零初始化）是项目设计，不是外来组件。
- **双曲算子**：曲率 −1 的 Lorentz 坐标与 `lift(z)=[√(1+‖z‖²), z]` 参考 [Hypformer, KDD 2024](https://arxiv.org/abs/2407.01290)；归一化 Minkowski 和作为 extrinsic/chordal centroid 的用法参考 [Law et al., ICML 2019](https://proceedings.mlr.press/v97/law19a.html)（不声称与 squared-geodesic center 等价）。`Log_M` 与平行移动采用标准闭式，`xi=0.5(‖δz‖²−δt²)` 稳定式与近零展开参考 [Mishne et al., ICML 2023](https://proceedings.mlr.press/v202/mishne23a.html) 的数值讨论。双曲视觉的算子级背景见 HCNN（ICLR 2024）、LResNet（KDD 2025）与双曲视觉综述（IJCV 2024）；本轮只用局部质心/Log/PT，不实现完整双曲卷积、残差或激活。
- **局部变化分解**：把区域一致变化与局部细节分开的动机参考 [Frequency-Aware Feature Fusion, TPAMI 2024](https://doi.org/10.1109/TPAMI.2024.3449959)（区分类内不一致与边界细节），以及 [DiffRegCD, WACV 2026](https://arxiv.org/abs/2501.07536) 一类"配准/差异分解"思路；CASA 的 3×3 均匀质心、共同锚 Log 差分与语义门是项目设计，不是上述方法的复现。
- **变化检测任务与局部结构**：Zang et al., CVPR 2025（特征频谱视角）、Hyperbolic Anomaly Detection, CVPR 2024、OpenDPR, CVPR 2026 提供机制背景；均不构成本树组件的直接来源，也不声称可迁移的 SOTA 数字。
- **训练协议**：Adam 分组（encoder/body 耦合 L2，`context.*` 解耦 wd）使用 [PyTorch Adam](https://docs.pytorch.org/docs/stable/generated/torch.optim.Adam.html) 的逐组设置，与服务器版本一致；四级深监督与 guide 系数是项目冻结协议，不是几何创新。

本地归档论文索引见 [`../docs/参考文献/文献索引.md`](../docs/参考文献/文献索引.md)。
