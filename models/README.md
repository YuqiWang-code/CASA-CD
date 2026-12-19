# CASA-DualStream / Run2 源码说明

本目录对应当前唯一保留的工作树，协议为 `casa_dualstream_run2_v1`。四尺度 MobileNetV2 特征（24/32/96/320 通道，64²/32²/16²/8²）先经过 MCCD 分解（`model/dual_tar.py`），再按臂选择是否经过成对双曲原型注意力（`model/layers/hyperbolic_attention.py`），每尺度 `[M;D]` 经 128→64 的 1×1 融合后送入 DCR 解码器（`model/str_dcr.py`）。此前 Run1 的双库检索、读回、几何损失、Plain 解码器和 detail head 已从本树删除，Run1 以前版本只保留在 git 历史、`docs/` 和 `train_scripts/` 快照中。

## 四个消融臂

| 臂 | 分解 | 双曲成对注意力 | 融合 | 解码器 | 训练 / 部署参数 | 部署 GFLOPs |
|---|---|---|---:|---:|---:|---:|
| `ALL` | S2/S3 MCCD（S1/S4 均值差分） | 开 | `DualStreamFusion` | DCR | 1,991,181 / 1,953,537 | 0.9535 |
| `WO_ATTN` | S2/S3 MCCD（S1/S4 均值差分） | 关 | `DualStreamFusion` | DCR | 1,987,020 / 1,949,441 | 0.9392 |
| `WO_MCCD` | 所有尺度普通均值差分 | 开 | `DualStreamFusion` | DCR | 1,991,181 / 1,953,537 | 0.9609 |
| `BASE` | 不分解，编码器特征拼接投影 | 关 | `EncoderFusion` | DCR | 1,953,740 / 1,916,161 | 0.8781 |

输入均为两期 RGB 图像；`BASE` 只用编码器特征和 DCR，`EncoderFusion` 是喂入 DCR 64 通道所需的逐尺度投影接口。所有臂都使用 DCR，不包含其余解码器选项。

## 模块

| 文件 | 内容 |
|---|---|
| `model/casa_net.py` | `ARMS`、`EncoderFusion`、`DualStreamFusion`、`CASANet`：前向联合训练（`return_aux=True`）与四尺度概率输出，`switch_to_deploy()`，`diagnostics()` |
| `model/dual_tar.py` | `RMSNorm`、`mccd_terms`、`PlainDualDecompositionStage`、`MCCDDecompositionStage`、`MultiScaleDualTAR` |
| `model/layers/hyperbolic_attention.py` | `lorentz_lift`、`lorentz_distance`、`HyperbolicPairedAttention`；完整查询、分组锚点、成对距离对比和面积引导 |
| `model/str_dcr.py`、`model/str_reparam.py` | 仅保留可折叠 `DCRDecoder` 及其分支重参数化/折叠 |
| `model/mobilenet_v2.py` | 共享 MobileNetV2 编码器 |
| `dataset/` | `A/B/label` 数据集与同步几何/归一化增广 |
| `model/metric_tool.py`、`operating_point.py` | 混淆矩阵指标与 121 点阈值扫描 |
| `train_CASA.py` | 训练、验证/测试、部署折叠和 no-op 验证、manifest、`per_image_cm.npz`、`TEST RESULTS` |
| `test_CASA.py`、`test_data_pipeline.py` | CPU 单元与数据管线测试 |

## 结构说明

### MCCD（S2/S3）

- `m = (a + b) / 2`，`d = a - b`，`p = |a| - |b|`，`C = sign(m) * ReLU(|m| - |d|/2)`，`R = m - C`。
- S1、S4 使用普通均值/差分两路 1×1 无偏置投影与 RMSNorm；S2、S3 将 `[C; R]` 和 `[d; p]` 分别投影为 32+32 通道后拼接、各自 RMSNorm 到 64 通道。两种分解的参数量同为 60,928。
- 内容流 `M` 不跨尺度传播；差异流 `D` 从粗尺度到细尺度做双线性残差相加（`align_corners=False`），`D` 的奇对称性保留。
- `WO_MCCD` 关闭 MCCD 时，所有尺度使用普通均值/差分分解；`ALL` 与 `WO_ATTN` 在 S2/S3 启用 MCCD。

### 双曲成对原型注意力

- 每个尺度先对 `M`、`D` 做 RMSNorm，并共享 `W_M`、`W_D`（64→16，1×1，无偏置）；`u = W_M(M_hat)/4`，`v = |W_D(D_hat)|/4`。
- 每尺度有 8 组可学习锚点对 `(K, P+, P-)`，每组 3×16 个空间坐标，经曲率 −1 的 Lorentz 提升 `phi(x) = (sqrt(1+|x|²), x)`。初始化空间坐标 `N(0, 1/16)`（`std=0.25`），共 96 个锚点、1,536 个坐标参数。
- 注意力分数 `alpha_ij = softmax_j(-(H(Q_i, K_j) - 1) / 0.16)`，其中 `H(x,y) = -<x,y>_L = cosh d`；每组的成对距离对比为 `(H(X,P-) - H(X,P+)) / (H(X,P-) + H(X,P+))`，对 j 加权得到当前尺度证据 `e`。几何内积按 FP32 计算。
- 四个尺度的 `e` 经双线性上采样到输入分辨率取均值后，以主解码器 logits 的 detach 预测概率 `p(1-p)` 做空间归一化权重，对主 logits 做证据中心化：`z = z0 + e - sum_i w_i e_i`；权重路径不回传梯度，证据路径传梯度。
- 训练时每尺度加一个 1×1 面积引导头，对 `|D_hat|` 做面积 BCE（默认 `--guide-weight 0.1`）；引导头不造原型、不做检索。`switch_to_deploy()` 删除引导头（65 个参数），并折叠 DCR 分支。

### 训练、评估与部署

- 训练脚本为 `train_CASA.py`：`--arm` 选择四个臂，`--dataset-root`、`--pretrained`、`--seed`、`--attention-seed`、`--guide-weight`、`--selection-split {test,val}`（默认 `val`）等。主损失为各尺度 BCE+1−Dice，按尺度对目标下采样；仅注意力臂叠加 guide 损失。
- 默认训练设置落在脚本与 Run2 脚本中：40,000 steps、batch 32、基础学习率 5e-4、200 步 warmup、AdamW 风格权重衰减 1、优化器 Adam betas (0.9,0.99)、encoder/body/attention 分组；`selection_split=val` 时 `independent_test=true`。
- `--test`/评估输出四尺度概率、`per_image_cm.npz`、`operating_point.json`、`result.json` 与 `evaluation_manifest.json`；正式指标只抄录完整 `TEST RESULTS` 区块。
- 部署折叠只折叠 DCR 分支，`strict_fp32_fold_v1` 要求严格 FP32 输出最大绝对差 ≤2e-4 且二值差 0；`test_CASA.py`/`validate.py` 同时检查 no-op 初始化和被替换层梯度非零。

## 本地 CPU 检查

```powershell
python models/test_CASA.py
python models/test_data_pipeline.py
python train_scripts/CASA-DualStream/Run2/validate.py
python train_scripts/CASA-DualStream/Run2/prepare.py --fold-device cpu
```

`models/README.md` 只描述当前 Run2 工作树；Run2 四库分析背景见 [Run2 方案](../docs/temporary/CASA-DualStream/Run2/DualStream_Run2_四库分析与重构方案.md)，实验和服务器 staging 见 [Run2 README](../train_scripts/CASA-DualStream/Run2/README.md)。Run2 的 8 个正式任务已于 2026-12-19 全部完成，六指标、参数量与部署 GFLOPs 统一归档在 [根 README](../README.md) 的 Run2 结果节、[Run2 TXT 快照](../docs/temporary/CASA-DualStream/Run2/models_and_metrics_CASA-DualStream_Run2.txt) 和 [docs/experiment_metrics.xlsx](../docs/experiment_metrics.xlsx)。表中部署 GFLOPs 为 `switch_to_deploy()` 折叠图、FP32、batch=1、两期 256×256 输入，`fvcore 0.1.5.post20221221` 实测，1 MAC=1 FLOP，仅计支持算子（口径见根 README）。
