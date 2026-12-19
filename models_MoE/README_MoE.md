# CASA-MoE 探索线

普通RGB双时相、全监督遥感二值变化检测。探索双曲检索、欧式检索、时相频率证据和TAR的互补性，兼顾精度与实际推理开销。工作源码为`models_MoE/`，与主线`models/`独立。

## 当前阶段 · Run3 完成

<!-- CASA_MOE_RUN3_RESULTS_START -->

Run3 于北京时间 2026-11-01 07:06:26 完成，6/6 项均取得完整 `TEST RESULTS`，队列无失败。六项部署折叠检查全部通过，最大绝对差为 2.44×10⁻⁶，二值预测一致。

| 数据集 | TAR 对照 F1 | 静态融合 F1 | 动态融合 F1 | 动态相对 TAR | 动态相对静态 |
|---|---:|---:|---:|---:|---:|
| LEVIR | 91.0300% | 91.1575% | **91.1689%** | +0.1389 pp | +0.0113 pp |
| SYSU | 82.3185% | 83.1967% | **83.7186%** | +1.4001 pp | +0.5219 pp |

服务器最终结果已核验。完整日志导出、Excel 汇表及附带最终指标的冻结 TXT 待归档。

<!-- CASA_MOE_RUN3_RESULTS_END -->

动态融合在两库均取得本轮最高 F1，超过静态融合的差值主要来自 SYSU。相对 Run2 的动态版，LEVIR 和 SYSU 分别提高 0.1040 和 0.1550 个百分点。

SYSU 后期泛化仍是薄弱项。动态版在第 8 轮达到 83.72%，末轮降至 80.85%。同期训练主损失从 1.094 降至 0.247，test 损失从 1.997 升至 3.513。最佳轮首个 test batch 的 H/E 四层残差余弦为 0.9986–0.9999，两个检索专家在该批样本上仍输出高度相似的内容。

### 结构

共享MobileNetV2 → 四尺度公共时相表示 → H/E/W/T四候选 → 粗到细路由与单一DCR → 共享预测头。

| 路径 | 设计 |
|---|---|
| H 双曲检索 | 完整Q、224个跨尺度KV、32维Lorentz距离、欧式V |
| E 欧式检索 | 与H共享原型、QK/V/out、尺度偏置与增益，仅距离与温度不同 |
| W 小波 | 对线性投影的带符号时相差做Haar；浅层高频零LL重建，深层低频差异 |
| T 时相融合 | 原生编码特征上的完整TAR，独立候选 |
| 路由 | 读取本层LN(X)、LN(TAR)及已计算的粗层LN(D)，逐位置四权重 |

Run3 将 TAR 特征加入路由输入，新增 4096 个参数。H/E 各自计算注意力，再合并为一次 AV 和输出投影，诊断时分开读出两个专家。四路均稠密执行。

### 训练与运行

LEVIR 和 SYSU 各跑动态融合、TAR 对照及可学习常量融合。2026-10-31 13:21:47 在物理 GPU0 单路串行启动，按 LEVIR → SYSU 执行，历时 17 小时 44 分 39 秒。调度预留至少 1 GiB 空闲显存。

协议 `casa_moe_40k_candidate_evidence_v3` 使用 batch 32、seed 2333、40K 步按完整 epoch 上取整及四级 BCE+Dice＋0.2 共同 guide。Adam 全网学习率 5e-4，warmup 200 步后采用 poly 0.9，context 卷积和线性权重采用解耦 WD 1e-4。正式训练从 MobileNetV2 预训练骨干初始化，每 epoch 按 test F1 选模，表中分数来自同一 test 集复测。

| 配置 | 训练参数M | 部署参数M |
|---|---:|---:|
| TAR-only | 2.110613 | 1.935617 |
| 可学习常量融合 | 2.212023 | 2.100452 |
| 动态空间融合 | 2.224247 | 2.112676 |

结构检查已覆盖合并/分离读出的输出与全部输入、参数、路由梯度等价，Haar重建、零时差W、公共初始化、TAR-only精确等价和部署折叠。动态版batch32 GPU进程峰值实测13156MiB，容量足够单路训练。验证使用train/val，六项三轮探针通过后正式启动。

日志：`/home/yqwang/outputs/CASA-CD/CASA-MoE/Run3`；权重：`/share_datasets/yqwang/checkpoints/CASA-CD/CASA-MoE/Run3`。冻结源码为`runtime/20261031_125233`及本轮`source_code.tar.gz`。当前工作源码不用于直接复现旧轮次。

[模型说明](README.md) · [Run3 脚本](../train_scripts/CASA-MoE/Run3/README.md) · [审查与启动记录](../docs/experiments/CASA-MoE/Run3/README.md) · [冻结源码快照](../docs/temporary/models_and_metrics_CASA-MoE_Run3.txt)

## Run2结果

2026-10-31 10:27:23 CST完成6/6项，无失败。

| 数据集 | TAR-only F1 (%) | 静态融合 F1 (%) | 动态融合 F1 (%) | 动态相对TAR (pp) |
|---|---:|---:|---:|---:|
| LEVIR | 91.0245 | 91.1507 | 91.0649 | +0.0405 |
| SYSU | 82.5655 | 82.7655 | 83.5636 | +0.9981 |

动态融合的收益集中于SYSU；LEVIR的1px边界F1相对TAR提高0.5383pp，但召回降低0.5497pp。SYSU动态版最佳至末轮训练损失继续下降，选模损失上升，说明后期泛化仍是共同薄弱项。H/E在SYSU最佳权重的四层残差余弦为0.9982–0.9995，几何互补仍需进一步证据。

[完整日志与曲线](../docs/experiments/CASA-MoE/Run2/README.md) · [冻结TXT](../docs/temporary/models_and_metrics_CASA-MoE_Run2.txt) · [脚本](../train_scripts/CASA-MoE/Run2/README.md)。本轮源码归档与指标保持独立。

## Run1结果

24/24项完成。动态MoE相对同轮CTRL的F1差值在LEVIR/SYSU/WHU/CDD为−0.2054/−0.6801/−0.1958/−0.0430pp。完整记录及当时四专家结构保存在[Run1日志](../docs/experiments/CASA-MoE/Run1/README.md)、[分析](../docs/experiments/CASA-MoE/Run1/analysis.md)和[冻结TXT](../docs/temporary/models_and_metrics_CASA-MoE_Run1.txt)。

## 研究原则与限制

目标数据集为LEVIR、SYSU、WHU、CDD；F1努力目标分别为92%、84%、95%、97.5%，不作为统一SOTA声明。允许为有效表征小幅增参，部署参数目标≤5M，同时实测延迟和显存。完整Q、压缩KV、结构简洁、收益可归因是固定原则。

单seed结果不足以证明稳定提升；test参与选模须明确标识。低参数量、路由熵或专家权重本身不证明有效性，整条MoE收益也不能全部归为双曲几何。所有专家稠密计算，不宣称稀疏加速。GPU0与其他任务共享，当前延迟测量用于容量和运行观察，不与独占GPU结果直接比较。WHU/CDD和删除专家实验根据首阶段证据安排。

## 结果收集

```powershell
python train_scripts/CASA-MoE/Run3/collect_results.py
python train_scripts/CASA-MoE/Run3/export_records.py
```

使用项目工具下载日志、汇表和更新实际运行源码的冻结 TXT。正式指标只取完整 `TEST RESULTS`，逐单元格保留全部历史指标。公开训练记录位于 `docs/experiments/CASA-MoE/`。
