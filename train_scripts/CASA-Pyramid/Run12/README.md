# CASA-Pyramid / Run12

协议 `casa_pyramid_40k_testselect_heads_detail_v12r3`。仅物理 GPU 1，WHU → SYSU → LEVIR，共 26 项。每项从相同 MobileNetV2 预训练初始化，batch32，40K 步按完整轮取整。一阶变化引导池化、完整 Q、224 KV、中心化门控及 0.1 raw-guide BCE 沿用。主 seed 和 context seed 均为 2333。

| 对照 | 变体 | 数据集 | 项数 |
|---|---|---|---:|
| 四头与锚点 | A_H、A_E、CTRL_ANCHOR | WHU、SYSU | 6 |
| 一头复跑 | H_REPEAT、E_REPEAT、CTRL_REPEAT | WHU、SYSU | 6 |
| 决策分辨率 | DETAIL_ON、DETAIL_OFF | WHU、LEVIR | 4 |
| 等宽分头 | H2、E2（2×16） | WHU | 2 |
| 第二个 seed | 四头 H/E、一头 H/E、CTRL，均用 2334 | WHU | 5 |
| 细节监督与交互 | DETAIL_HARD、DETAIL_H、DETAIL_E | WHU | 3 |

同头配置的 H/E 只换检索距离。1×32 与 2×16 保持总宽 32，2×16 与 4×16 保持每头 16 维。细节头从两时相的 128² 首尺度生成残差，使用复制填充 DW3×3。粗级和细节 logit 分别上采样至输入大小后相加，零初始化时首级预测与无细节头逐元素一致。128² 合成 logit 用 BCE+Dice 监督，主臂用面积软标签，DETAIL_HARD 用 `nearest-exact` 二值标签。DETAIL_H/E 分别配对一头 H/E；细节头参数 2,689。

## 评价

每轮在 test 以阈值 0.5 的 F1 选权重，训练保留完整预算。val 阈值网格为 0.10–0.70，步长 0.005。同一 test 集最终复测固定 0.5 主指标和 val 校准次指标，属于 test 参与选模结果。逐轮选模、最终复测和 val 诊断分别记录。边界容差为 0/1/2/3 输入像素。

固定窗口为 WHU 150–216、SYSU 0–15 和 61–106、LEVIR 120–180，索引从 0 开始。另报末 10 轮及由 CTRL 最高平均 F1 确定的 16 轮探索窗口，同一窗口供各臂比较。WHU 的三对同 seed CTRL 复跑描述数值波动下限，2333/2334 分别报告配对效应。跨轮单一终点只作辅助描述。

四头验收使用 WHU 的 test 选模固定窗口，要求相对 CTRL 的 F1 ≥+0.2pp、H−E ≥−0.2pp、S1 注意力熵 ≤0.79，并核对两个 seed 的效应方向、召回和推理开销。细节头以 CTRL 为锚，WHU 1px 边界 F1 ≥+0.5pp、总体 F1 下降 ≤0.05pp、延迟增加 ≤5%。

## 执行与恢复

`frozen_audit.py` 和 `summarize_audit.py` 使用 Run11 冻结权重做 CPU 验证。`prepare.py` 验证模型、阈值、折叠和断点，实测 GPU 开销，并运行八项两轮真实数据探针。

在服务器本轮 runtime 中执行 `source environment.sh`、`python prepare.py`、`python pipeline.py`。停训或失败后在原 runtime 运行 `python pipeline.py --resume`，已完成的正式项跳过，未完成项从最后完整 epoch 接续。`last.pth` 原子保存模型、优化器、最佳权重与随机状态。单项失败记录后，调度器继续处理其余项。

本地运行 `python train_scripts/CASA-Pyramid/Run12/collect_results.py` 下载正式日志、按完整 TEST 汇表并生成冻结快照。队列完成后同时生成固定窗口、配对诊断和完整训练文档。
