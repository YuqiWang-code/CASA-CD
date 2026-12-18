# CASA-DualStream / Run1 源码说明

本目录是当前唯一保留的工作树，对应协议 `casa_dualstream_run1_v1`。金字塔四尺度特征（24/32/96/320 通道，64²/32²/16²/8²）经对称/反对称分解（`model/dual_tar.py`）→ 双流双曲检索上下文（`model/layers/dual_stream_context.py`）→ 每尺度 1×1 融合（128→64）→ DCR 解码器（`model/str_dcr.py`）→ 预测头。上下文保留完整 Q（5,440 个位置），只把 KV 压缩为每流 224 个类条件原型（两库合计 448 个），KV 内容来自类条件网格池化。

此前 Run1–Run13 / STRAC / CurvedTriOp / RepH 的模型、开关与测试已从本树移除，仅保留在 git 历史、`train_scripts/` 与 `docs/` 中。当前树只支持 DualStream Run1 的四个消融臂：

- `--module dualstream`：对称/反对称分解 + 双流双曲检索；
- `--module encoder`：不分解，拼接两期特征后直接 1×1 投影；
- `--decoder dcr`：保留可折叠 DCR 解码器；
- `--decoder plain`：无参数上采样残差解码器。

## 模块

| 文件 | 内容 |
|---|---|
| `model/casa_net.py` | `CASANet`：encoder、DualStream/EncoderFusion、上下文、融合、DCR/Plain 解码器、主头与可选 detail head；`switch_to_deploy()` |
| `model/dual_tar.py` | `RMSNorm`（无 bias）、`DualDecompositionStage`、`MultiScaleDualTAR`：`M=mean(proj_m(pre),proj_m(post))` 对称，`Δ=proj_d(pre)−proj_d(post)` 反对称；仅 Δ 由粗到细传播 |
| `model/layers/dual_stream_context.py` | `DualStreamContext`、`DualStreamFusion`、双曲距离与几何正则：224 个类条件原型/流、独立 Q/K/V/O、`L_orth`/`L_sep` |
| `model/str_dcr.py` | `RepDW3`/`RepPW1x1`/`RepPairFuse1x1` 折叠解码器与无参数 `PlainDecoder`；`build_decoder(decoder, dim=64)` |
| `model/str_reparam.py` | FP64 分支折叠（部署一致性） |
| `model/mobilenet_v2.py` | 共享 MobileNetV2 编码器，输出 stage1–4 四尺度特征 |
| `dataset/` | `A/B/label` 列表数据集与同步几何/颜色增广 |
| `model/metric_tool.py`、`operating_point.py` | 混淆矩阵指标与 121 点阈值扫描 |
| `train_CASA.py` | 训练、评估、部署折叠校验、manifest、`per_image_cm.npz` 与 `TEST RESULTS` |
| `test_CASA.py`、`test_data_pipeline.py` | 单元与数据管线测试（均在 CPU 直接运行通过） |

## 关键设计

- **分解**：M 不经过 TAR 传播或局部混融，只有 Δ 做由粗到细的双线性残差传播；四个尺度通道均为 64。分解对调换 P/Q 满足 `M(Q,P)=M(P,Q)`、`Δ(Q,P)=−Δ(P,Q)`（误差 `<1e-5`）。
- **双库检索**：guide 为 1×1 共享头，默认输入 `|RMSNorm(Δ)|`（`--dual-guide-input abs|raw`）；类别权重 `w ∝ (membership²)` 归一化，support 为加权 `membership²` 之和。每流独立 `q/k/v/o` 1×1 投影（无 bias），logits 为 `−d_L²/(2τ²) + log(support) + scale_bias`，尺度温度 `softplus(raw_temperature)×exp(scale_log_temperature)` 可学习。双曲距离用稳定的 `acosh(1+z²)` 形式计算，不依赖非线性收集。
- **几何正则**：由归一化后的两类原型切片计算 `L_orth=mean(cos²)` 与 `L_sep=mean(relu(margin−d_L)²)`；默认 `orth_weight=sep_weight=0.02`、`margin=0.5`、`radius=1.0`，只作为小权重正则，不强制所有 M/Δ 对跖。可通过 `--orth-weight`、`--sep-weight` 设为 0 关闭。
- **读回**：`M′_s = M_s + γ_s^M ⊙ U_s^M`、`Δ′_s = Δ_s + γ_s^Δ ⊙ U_s^Δ`（残差作用在原始流上，`U` 经独立 gate、中心化读出与位置通道）；γ 零初始化，因此 debug 模式下 context 等价于 no-op。
- **融合与解码**：每尺度 `Conv1x1([M′;Δ′], 128→64, bias=False)` 后送入 `DCRDecoder.forward_pyramid`；`PlainDecoder` 用无参数双线性上采样 + residual 替代 DCR。`--detail-head` 可选 128² 细节头（32→64→DW3→SiLU→1），默认关闭。

## 训练与测试

精度口径、数据协议、优化器组、学习率 warmup、评估与裁剪方式均与旧 Run7 对齐（seed 由脚本显式传入；本次 Run1 脚本使用 seed 2334 与 Run7 相同）。`--selection-split {test,val}` 默认 `val`；manifest 记录 `selection_split` / `independent_test`。若用 `test` 选模，不得称为独立盲测。

```bash
python models/test_CASA.py
python models/test_data_pipeline.py
```

训练、验证与结果收纳脚本统一位于 `train_scripts/CASA-DualStream/Run1/`；本轮已完成 8/8 任务，指标与代码快照在 `docs/temporary/CASA-DualStream/Run1/models_and_metrics_CASA-DualStream_Run1.txt`，结果与结论见根 `README.md`。旧 Run7 对照口径见 git 历史与 `docs/temporary/models_and_metrics_CASA-MinorGoal_Run7/`。

## 参数速查（训练 / 部署，M）

| module | decoder | trainable | deploy |
|---|---|---:|---:|
| dualstream | dcr | 2.004731 | 1.967152 |
| dualstream | plain | 1.923184 | 1.923184 |
| encoder | dcr | 1.953740 | 1.916161 |
| encoder | plain | 1.872193 | 1.872193 |

- `MultiScaleDualTAR`: 60,928；`DualStreamContext`: 17,711；`DualStreamFusion`: 32,768；DCR 部分为原可折叠参数。
- 部署折叠在 `strict_fp32_fold_v1` 下仅比较原始/折叠模型输出，容差 `2e-4`，并记录 `binary_disagreement`；当前 CPU 测试最大差约 `3e-7`。
- 模型测试覆盖：分解对称/反对称与梯度、context 零初始化 no-op、guide/投影/gate/温度/γ 梯度、几何损失、diagnostics、四臂构造与部署折叠、优化器分组与训练损失、指标/阈值、数据管线。
