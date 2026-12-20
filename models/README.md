# CASA-DualStream / Run3 源码说明

本目录对应当前唯一保留的工作树，协议为 `casa_dualstream_run3_v1`。四尺度 MobileNetV2 特征（24/32/96/320 通道，64²/32²/16²/8²）先经过 MCCD-GP 分解（`model/dual_tar.py`），再按臂选择是否经过 GHPA-R3 成对双曲原型注意力（`model/layers/hyperbolic_attention.py`）；每尺度 `[M;D]` 经 128→64 融合后送入 DCR 解码器（`model/str_dcr.py`）。Run1 的双库检索、读回、几何损失、Plain 解码器和 detail head 已不在本树中；历史版本只保留在 git 历史、`docs/` 和 `train_scripts/` 快照里。

## 四个消融臂

| 臂 | 分解 / 传播 | GHPA-R3 | 融合 | 解码器 | 训练 / 部署参数 | 部署 GFLOPs |
|---|---|---|---:|---:|---:|---:|
| `ALL` | S2/S3 MCCD + MCCD-GP（S1/S4 均值差分 + 传播） | 开 | `DualStreamFusion` | DCR | 1,993,124 / 1,955,480 | 0.9566 |
| `WO_ATTN` | S2/S3 MCCD + MCCD-GP | 关 | `DualStreamFusion` | DCR | 1,988,943 / 1,951,364 | 0.9423 |
| `WO_MCCD` | 所有尺度普通均值差分 + MCCD-GP 传播（无 MCCD 局部算子） | 开 | `DualStreamFusion` | DCR | 1,993,124 / 1,955,480 | 0.9640 |
| `BASE` | 无分解/传播，编码器特征拼接投影 | 关 | `EncoderFusion` | DCR | 1,953,740 / 1,916,161 | 0.8781 |

输入均为两期 RGB 图像；`BASE` 只用编码器特征和 DCR，`EncoderFusion` 是喂入 DCR 64 通道所需逐尺度投影接口。所有臂只用 DCR。参数量来自本地 CPU 审计，部署参数量含 DCR 折叠与 guide 删除。部署 GFLOPs 于 2026-12-20 在服务器 GPU1 上用同一 `fvcore 0.1.5.post20221221` 支持算子口径实测（`switch_to_deploy()`、FP32、batch=1、两期各 `1×3×256×256`、1 MAC=1 FLOP；元素级/双曲等 unsupported 算子不计，报告见 `outputs/CASA-DualStream/Run3/analysis/flops/run3_deploy_flops.json`）。

## 模块

| 文件 | 内容 |
|---|---|
| `model/casa_net.py` | `ARMS`、`EncoderFusion`、`DualStreamFusion`、`CASANet`：前向联合训练（`return_aux=True`）与四尺度概率输出，`switch_to_deploy()`，`diagnostics()` |
| `model/dual_tar.py` | `RMSNorm`、`mccd_terms`、`PlainDualDecompositionStage`、`MCCDDecompositionStage`、`MultiScaleDualTAR`（MCCD-GP 门控/对齐传播） |
| `model/layers/hyperbolic_attention.py` | `lorentz_lift`、`lorentz_distance`、`HyperbolicPairedAttention`（GHPA-R3：锚点半径、投影尺度、校准证据、面积引导） |
| `model/str_dcr.py`、`model/str_reparam.py` | 仅保留可折叠 `DCRDecoder` 及其分支重参数化/折叠 |
| `model/mobilenet_v2.py` | 共享 MobileNetV2 编码器 |
| `dataset/` | `A/B/label` 数据集；Run3 同步几何/光度增强（4 个增强操作，互斥分支）、PyTorch 变换与 Dataset |
| `model/metric_tool.py`、`operating_point.py` | 混淆矩阵指标与 121 点阈值扫描 |
| `train_CASA.py` | Run3 训练、验证/测试、部署折叠与 no-op 验证、manifest、`per_image_cm.npz`、`TEST RESULTS` |
| `test_CASA.py`、`test_data_pipeline.py` | CPU 单元与数据管线测试（含 Run3 新结构/增强/AdamW/evidence 检查） |

## 结构说明

### MCCD-GP（S2/S3 MCCD；含门控传播）

- `m = (a + b) / 2`，`d = a - b`，`p = |a| - |b|`，`C = sign(m) * ReLU(|m| - |d|/2)`，`R = m - C`。
- S1、S4 使用普通均值/差分两路 1×1 无偏置投影与 RMSNorm；S2、S3 将 `[C; R]` 和 `[d; p]` 分别投影为 32+32 通道后拼接、各自 RMSNorm 到 64 通道。局部投影参数合计 60,928。
- 内容流 `M` 不传播；差异流 `D` 由粗到细：`D'_{i+1} = Up(D_{i+1})`（抛物线双线性，`align_corners=False`），再经 3×3 depthwise 对齐卷积（identity 初始化：中心 1、其余 0，bias 关闭）、尺度门 `g_i = σ(logit)`（初值 0.25/0.45/0.80）、RMSNorm：`D_i ← Norm(D_i + g_i · Conv(D'_{i+1}))`。这段 `prop_gate_logits`（3）+ `prop_norms`（3×64）+ `align_convs`（3×3×64 depthwise）增加 1,923 参数，总分解参数 **62,851**（MCCD 与普通均值/差分两种模式相同）。
- `WO_MCCD` 用普通均值/差分散射但仍使用同一传播门/对齐/归一化参数；`BASE` 不走 `dual_tar`。

### GHPA-R3 成对双曲原型注意力

- 每个尺度先对 `M`、`D` 做 RMSNorm；共享无偏置投影 `W_M/W_D: 64→16` 再乘各尺度、各方向的投影尺度 `exp(proj_log_scale[s])`（初值 0.25）。`u = W_M(M_hat)/4`（初值）、`v = |W_D(D_hat)|/4`（初值）；`X = phi(v)`、`Q = phi(u)`，`phi(x)=(sqrt(1+|x|²), x)`，曲率固定 −1。
- 每尺度 8 组锚点对 `(K, P+, P-)`，各组每个点 16 维空间坐标（初始化 `N(0, 1/16)`，std=0.25）；初始化后每点先沿 16 维归一，再乘该尺度可学习正值半径 `ρ_s = exp(anchor_log_radius_s)`（`anchor_log_radius` 零初始化、共 4 个参数，初值 `ρ_s = 1` 且严格为正），再经 Lorentz 提升。锚点参数合计 1,536。
- 注意力分数 `alpha_ij = softmax_j(-(H(Q_i,K_j) - 1)/0.16)`，`H(x,y)=-<x,y>_L=cosh d`；每组对比值 `m_ij=(H(X,P^-_ij)-H(X,P^+_ij))/(H(X,P^-_ij)+H(X,P^+_ij))`，加权证据 `e_i = Σ_j alpha_ij m_ij`。几何内积按 FP32 计算。
- 每尺度证据先做校准 `e~_s = exp(evidence_log_scale[s]) * e_s + evidence_bias[s]`（log_scale 初值 ln 2、bias 初值 0），再经双线性上采样到输入尺寸、四尺度等权平均。与 Run2 不同，Run3 **不再做空间加权中心化**，直接 `z = z0.float() + average(e~_s)`；证据路径与主路径都保留梯度。
- 训练时每尺度保留 1×1 面积引导头（`--guide-weight 0.1`，不造原型/不检索），并对四尺度校准证据 logits 加 BCE+soft Dice 监督（`--evidence-weight 0.1`，目标为面积下采样）。
- GHPA-R3 参数：**4,181 trainable**（norm 512、投影 2048、锚点1536、锚点半径4、投影尺度8、证据 scale/bias 8、引导头65），部署删除引导头后 **4,116**。`switch_to_deploy()` 还负责 DCR 分支折叠，输出需满足严格 FP32 最大差 ≤2e-4。

### 训练、数据增强与部署

- `train_CASA.py`：`--arm` 选择四臂，`--dataset-root`、`--pretrained`、`--seed`、`--attention-seed`、`--guide-weight`、`--evidence-weight`、`--selection-split {test,val}`（默认 `val`）等；`--resume` 要求已有 `last.pth` 与 `augmentation_report.json`，缺失或统计不一致均显式报错。
- Run3 优化器为 `AdamW(betas=(0.9,0.99), eps=1e-8)`，基础学习率 5e-4、200 步线性 warmup、40,000 steps、batch 32；`learning_rate` 在 warmup 后按 `(1 - step/total)^0.9` 多项式衰减（**不是余弦调度**）；encoder/body 权重衰减 0.01，attention 中的 Conv/Linear 投影权重衰减 0.01，其余 attention 参数（norm、锚点、尺度、半径、bias、logs）权重衰减 0。主损失为四尺度 BCE+1−Dice；注意力臂额外加 guide BCE 0.1 与 evidence BCE+soft Dice 0.1。
- 训练增强顺序：`Scale → CropBranch → RandomFlipH → RandomFlipV → RandomRotate90 → RandomExchange → PhotoBranch → Normalize → ToTensor`；val/test 仅 `Scale → Normalize → ToTensor`。两处分支均**互斥**：
  - 几何裁切：`SmallObjectCenterCrop` 0.25（窗口128–192，8连通域，优先面积1–32px小目标并按1/area加权；目标质心居中并夹紧；无小目标回退任意变化目标；空mask不裁） / `ZoomRandomCrop` 0.45（scale[0.8,1.0]） / 无裁切 0.30。
  - 光度增强：`SharedPhotometric` 0.50（两期共享参数，亮度±0.20、对比度±0.20、饱和度±0.15、gamma[0.8,1.2]） / `IndependentPhotometric` 0.30（每期独立，亮度±0.10、对比度±0.10、gamma[0.9,1.1]，无饱和度） / 无光度 0.20。顺序 gamma→brightness→contrast→saturation，float[0,1] 逐步裁剪。
- 选模：`--selection-split` 默认 `val`；Run3 若沿用 Run2 口径将用 val 选模、test 主阈值 0.5、`independent_test=true`；test 选模必须显式标注“test 参与选模”。正式指标只从完整 `TEST RESULTS` 区块抄录。
- 增强默认值唯一来源是 `casa_transforms.AUGMENTATION_DEFAULTS`；`train_CASA.DATA_PROTOCOL` 由基础协议合并该字典。`CropBranch` 的统计按实际结果分为 `small/fallback/empty/zoom/none`（Aug-4 内的空 mask 与无小目标回退不再并入 `small`），`PhotoBranch` 为 `shared/independent/none`。`write_augmentation_report` 要求 `crop`/`photo` 两组计数各自合计等于 `counted_samples`，校验后写 `scope="cumulative"`、`configured`、计数与比例；`train_CASA` 每个 epoch 累计更新并在续训时校验已有报告。
- 评估写 `per_image_cm.npz`（逐图 TP/FP/FN）、`operating_point.json`、`result.json`、`evaluation_manifest.json`；`switch_to_deploy()` 后严格 FP32 折叠≤2e-4、二值差 0，`test_CASA.py`/`validate.py` 同时检查 no-op 守卫和被替换层梯度；`validate.py` 另检查 AdamW 四组/权重衰减、MCCD-GP 参数、D3 identity 初始化与 loss 一致性。
- 切换部署时删除 guide 头（65 参数）并折叠 DCR；`BASE` 的 dual_tar/传播参数为 0/None，`WO_ATTN` 无 attention。

## 本地 CPU 检查

```powershell
python models/test_CASA.py
python models/test_data_pipeline.py
python train_scripts/CASA-DualStream/Run3/validate.py
$env:DUAL_ROOT = (Join-Path $PWD 'outputs/CASA-DualStream/Run3')
python train_scripts/CASA-DualStream/Run3/prepare.py --fold-device cpu
```

当前 `models/README.md` 只描述 Run3 工作树；Run3 方案见 [Run3 方案](../docs/temporary/CASA-DualStream/Run3/DualStream_Run3_四库分析与重构方案.md)，Run3 脚本与服务器流程见 [Run3 README](../train_scripts/CASA-DualStream/Run3/README.md)，完整指标见 [Run3 TXT 快照](../docs/temporary/CASA-DualStream/Run3/models_and_metrics_CASA-DualStream_Run3.txt)、[根 README](../README.md) 的 Run3 结果节和 [docs/experiment_metrics.xlsx](../docs/experiment_metrics.xlsx)。Run3 四臂 × LEVIR/SYSU 共 8 组已于 2026-12-20 在服务器 GPU1 全部完成并归档（`selection_split=val`、`independent_test=true`、test 主阈值 0.5；部署折叠最大差 1.31e-6 ≤ 2e-4，二值差均 0）。Run2 的 8 组正式结果仍作为历史归档保存在 [Run2 TXT 快照](../docs/temporary/CASA-DualStream/Run2/models_and_metrics_CASA-DualStream_Run2.txt) 与根 README 的 Run2 节。
