# CASA-DualStream / Run4 源码说明

本目录只保留当前 Run4 工作树（协议 `casa_dualstream_run4_v1`）：MobileNetV2 四尺度特征（24/32/96/320 通道，64²/32²/16²/8²）→ MCCD-GP 归一化门控残差传播（`model/dual_tar.py`，可关）→ GHPA-R4 能量半径双曲成对原型注意力与四尺度证据（`model/layers/hyperbolic_attention.py`，可关）→ 128→64 融合 → DCR 解码器（`model/str_dcr.py`）。`BASE` 只保留编码器特征投影接口与 DCR。旧 Run1/Run2/Run3 的 Plain 解码器、检索/读回/几何损失、加权中心化证据、detail head 均不在本树；旧版本见 git 历史与 `docs/temporary/`。

方案文档：[Run4 方案](../docs/temporary/CASA-DualStream/Run4/DualStream_Run4_四库分析与重构方案.md)；调度脚本说明：[Run4 README](../train_scripts/CASA-DualStream/Run4/README.md)；完整指标与源码快照：[Run4 TXT](../docs/temporary/CASA-DualStream/Run4/models_and_metrics_CASA-DualStream_Run4.txt)。Run4 已通过本地检查与服务器 GPU1 预检，并于 2026-12-21 09:46（UTC+8）在物理 GPU1 完成三槽 8 任务正式训练（`pipeline_status.json=complete`、`failed=[]`）。部署 GFLOPs 已在同次归档按 Run3 同一 `fvcore` 口径重测，结果与摘要见下表与方案 §10。

## 四个消融臂

| 臂 | 分解 / 传播 | GHPA-R4 | 融合 | 解码器 | 训练参数 | 部署参数 | 部署 GFLOPs | LEVIR F1 | SYSU F1 |
|---|---|---|---|---|---:|---:|---:|---:|---:|
| `ALL` | S2/S3 MCCD + MCCD-GP 传播（S1 普通投影，S4 能量半径差分投影） | 开 | `DualStreamFusion` | DCR | 1,993,124 | 1,955,480 | 0.9566 | 90.82 | 80.51 |
| `WO_ATTN` | 同 `ALL` 的 MCCD-GP | 关 | `DualStreamFusion` | DCR | 1,988,943 | 1,951,364 | 0.9423 | 90.73 | **81.29** |
| `WO_MCCD` | 全尺度普通均值/差分 + 普通门控传播；注意力半径全为 1 | 开 | `DualStreamFusion` | DCR | 1,993,124 | 1,955,480 | 0.9640 | 90.75 | 80.46 |
| `BASE` | 无分解/传播，编码器特征拼接投影 | 关 | `EncoderFusion` | DCR | 1,953,740 | 1,916,161 | 0.8781 | 90.66 | 81.12 |

`EncoderFusion`（60,416 参数）是 `BASE` 把两期编码器拼接特征接到 DCR 的 64 通道接口。四个臂均只用 DCR 解码器。参数量由本地 CPU 审计确认，部署参数量含 DCR 折叠与 guide 头删除。F1 为 `selection_split=val`、`independent_test=true`、test 主阈值 0.5、外部证据系数固定 1 的正式 `TEST RESULTS`（seed 2334）；部署 GFLOPs 为 `fvcore 0.1.5.post20221221` CPU、FP32、batch 1、两期各 `1×3×256²`、1 MAC=1 FLOP 的支持算子口径（unsupported_count 25/17/23/4，JSON 见 `outputs/CASA-DualStream/Run4/analysis/flops/run4_deploy_flops.json`）。测后结论：LEVIR 四臂极差 0.16 pp；SYSU `WO_ATTN` 名义最高，`ALL` 经 val 选出的 0.75 证据系数校准后 test F1 80.82%（`WO_MCCD` 继承得 80.65%），仍未超过 `WO_ATTN`/`BASE`；单 seed、无多 seed 方差或显著性，且本轮同时更新结构、EMA、编码器学习率、深监督与增强，不作单组件归因。

## 模块

| 文件 | 内容 |
|---|---|
| `model/casa_net.py` | `ARMS`、`EncoderFusion`、`DualStreamFusion`、`CASANet`：前向、辅助损失输出、四尺度概率、`switch_to_deploy()`、`diagnostics()` |
| `model/dual_tar.py` | `RMSNorm`、`mccd_terms`、`energy_radii`、`PlainDualDecompositionStage`、`MCCDDecompositionStage`、`MultiScaleDualTAR`（MCCD-GP 归一化门控残差传播 + 3×3 depthwise 对齐） |
| `model/layers/hyperbolic_attention.py` | `lorentz_lift`、`lorentz_distance`、`geodesic_content_score`、`HyperbolicPairedAttention`（GHPA-R4：等半径/可学习锚点半径、投影尺度、能量引导证据、四尺度面积引导） |
| `model/str_dcr.py`、`model/str_reparam.py` | 可折叠 DCR 解码器、重参数化与严格 FP32 部署折叠 |
| `model/mobilenet_v2.py` | 共享 MobileNetV2 编码器 |
| `dataset/casa_transforms.py`、`dataset/dataset.py` | 单一来源增强配置、四个互斥增强分支、分支统计与 Dataset/loader（`track_branches`） |
| `model/metric_tool.py`、`operating_point.py` | 混淆矩阵指标与 121 点阈值扫描 |
| `train_CASA.py` | Run4 训练/验证/测试、AdamW、SYSU EMA、证据校准、部署验证、manifest、逐图 TP/FP/FN 与 `TEST RESULTS` |
| `test_CASA.py`、`test_data_pipeline.py` | 模型结构/数值/梯度/折叠/EMA 与数据增强/报告/loader 单元测试 |

## 结构说明

### MCCD-GP（能量半径 + 归一化门控残差传播）

- 基础项：`m=(a+b)/2`，`d=a-b`，`p=|a|-|b|`，`C=sign(m)*ReLU(|m|-|d|/2)`，`R=m-C`。
- S2/S3：`M=N_m([W_C C; W_R R])`；`D_local=[N_d^signed(W_d d)·r_d; N_d^mag(W_p p)·r_p]` 分别为两个独立 32 通道 RMSNorm 组（共用 64 维 gain 的前/后半，先各自 RMSNorm 再乘 `r_d`/`r_p`），`r_d`/`r_p` 分别为差分流与绝对差流的局部 RMS 能量半径。S1、S4：普通投影 + 能量缩放（S1 不缩放）；S4 对差分投影 `D4 = RMSNorm(proj_d(d)) · r` 使用联合半径 `r`；M 不传播。
- 能量半径（`energy_radii`）：`S=mean_c(a²+b²)`，`r_d=sqrt(2/C)·||d||/sqrt(S+ε)`，`r_p=sqrt(2/C)·||p||/sqrt(S+ε)`，联合半径 `r=sqrt((||d||²+||p||²)/(C(S+ε)))`（`ε=1e-6`）；零输入通过 `safe_norm` 分支保持有限梯度并精确返回 0。
- 差分流从粗到细：`T_s = D_s^local + σ(θ_s)·DW3×3_s(Up(D_{s+1}))`；S3/S2/S1 先过 `RMSNorm_s`，S2/S3 再将归一化结果乘各自的 `r_s`（RMSNorm 在乘半径之前）；`σ(θ_s)` 初值 `[0.25, 0.45, 0.80]`，深度卷积 3×3 identity 初始化、bias 关闭、`align_corners=False`。M 仅做局部计算。分解/传播参数共 **62,851**（ALL/WO_ATTN/WO_MCCD 相同；BASE 不走该分支）。
- `WO_MCCD` 使用普通均值/差分走同一传播结构与门控，但不计算/使用能量半径（注意力半径全为 1）。

### GHPA-R4（能量半径双曲成对原型注意力）

- 每尺度先对 `M`、`D` 做上下文 RMSNorm；无偏置共享投影 `W_M/W_D: 64→16`，各方向乘可学习投影尺度 `exp(proj_log_scale[s,0/1])`（初值 0.25）。`u = W_M(M_hat)·scale_M`，`v = |W_D(D_hat)|·scale_D·r_att`（`r_att` 为 ALL 的 S2–S4 局部能量半径；S1 与 WO_MCCD 为 1）；`Q=phi(u)`，`X=phi(v)`，`phi(x)=(sqrt(1+||x||²),x)`，曲率固定 −1。
- 每尺度 8 组可学习锚点 `(K,P+,P-)`（`anchors` 形状 `4×8×3×16`，`N(0,1/16)` 初始化，std=0.25）；每组锚点先沿 16 维归一化得到方向，再乘该尺度正值半径 `ρ_s=exp(anchor_log_radius_s)`（零初始化，初值 `ρ_s=1`），再经 Lorentz 提升。锚点参数共 1,536。
- 内容权重：`G(H)=0.5·acosh(H)²`（`H≥1`；`x=H-1<1e-4` 用二阶展开 `x-x²/6`，常规分支 clamp 至 `1+1e-4`），`alpha=softmax_j(-G/0.16)`（对 8 组归一化）。成对对比：`c_g=(H(X,P^-)-H(X,P^+))/(H(X,P^-)+H(X,P^+))`；每尺度共享可学习仿射 `v_g=exp(γ_s)c_g+b_s`（`γ_s=ln2` 初始化、`b_s=0`）。
- 能量展开：`e0=Σ_g alpha_g v_g`（等价 `V+−V−`），`T=Σ_g alpha_g |v_g|`（等价 `V++V−`），`δ=r_att²/2`，`e=0.75e0+0.25(2δ−1)T`。四尺度各双线性上采样到输入分辨率后等权平均得到 `E`；**不做空间加权、不做 detach、不做中心化**。训练与主评估默认只计算当前证据，不计算辅助对照；仅 `evaluate_variants` 在校准候选评估时显式传入 `return_controls=True`，额外计算 `e_control=Σ alpha v` 与 `e_net=0.75e0+0.25(2δ−1)|e0|` 供 ALL 校准记录。
- 主路径 `z0` 四尺度 logits；`z=z0.float()+mean_s(Up(e_s))`。训练辅助损失：每尺度 `evidence_logits` 加面积下采样标签上的 BCE+soft Dice（`--evidence-weight 0.1`）；`guide_logits` 输入为 `abs(norm_d(D))` 的 1×1 卷积，面积 BCE（`--guide-weight 0.1`）。guide 不造原型、不检索；`switch_to_deploy()` 删除 guide 的 65 个参数。
- 注意力参数：**4,181 可训练**（norm 512、投影 2,048、锚点 1,536、锚点半径 4、投影尺度 8、证据仿射 8、guide 65）；部署 **4,116**。`switch_to_deploy()` 还负责 DCR 分支折叠，严格 FP32 最大差须 ≤2e-4，二值预测差为 0。

### 训练、选模与数据增强

- Run4 默认超参：AdamW `(β1,β2,ε)=(0.9,0.99,1e-8)`，基础 lr `5e-4`，线性 warmup 200 步，之后按 `(1-step/total)^0.9` 多项式衰减（**不是余弦**），总步数 40,000、batch 32；权重衰减 0.01（encoder/body/attention 的 Conv/Linear 权重），attention 其余参数权重衰减 0；`encoder_lr_mult` 默认 SYSU 0.25、LEVIR 1.0（`--encoder-lr-mult` 可覆盖）。数据特定训练配方一律记入 `run_manifest.json`。
- 主损失：四尺度 `BCE + (1−soft Dice)` 加权和；`--deep-supervision-weights` 默认 SYSU `[1,1,1,1]`、LEVIR `[1.5,1,1,0.5]`（校验四项非负且和为 4）。注意力臂再叠加 guide 面积 BCE 权重 0.1、四尺度 evidence BCE+soft Dice 权重 0.1。`training_losses` 返回 `(总损失, 主损失, 辅助损失)`。
- EMA：SYSU 默认开启（`--use-ema/--no-use-ema` 可覆盖），`EMA_DECAY=0.997`，从 step 200 开始；在线和 EMA 权重每个 epoch 在选模集上评估，按 F1 选更优（平局在线优先，同类型后一 epoch 覆盖），评估/选模细节写入 manifest 与 `result.json`。`ModelEMA` 更新所有浮点参数与浮点 buffer，整数 buffer 直接复制。
- 选模：`--selection-split {test,val}` 默认 `val`，`independent_test = (selection_split == "val")`；test 主阈值固定 0.5。`--resume` 要求已有 `last.pth` 且 checkpoint 自洽；累计增强分支计数与已训练 elapsed 秒从该 checkpoint 恢复（不再依赖 `augmentation_report.json`），旧 checkpoint 缺少/破坏累计字段或参数不匹配会显式报错。
- 训练后 val 校准：仅在 `ALL` 臂训练选出的权重上评估 `primary`（`z0+E`）、`primary_075`（`z0+0.75E`）、`control`、`control_075`、`net`；仅当 `primary_075` 的 val F1 严格高于 `primary` 才记录 `external_scale=0.75`，否则为 1.0。`ALL` 将决定原子写入同一数据集 `outputs/.../Run4/ALL/<dataset>/calibration_decision.json`；`WO_MCCD` 必须读取并继承该同数据集 `ALL` 决策（不自行选择、不重跑候选对照）。`result.json` 保留候选 val F1 与选模来源；test 仅一次前向，同时得到主指标与校准指标（由 `external_scale` 决定）。`WO_ATTN`/`BASE` 无注意力模块，不适用校准。
- 评估写出 `per_image_cm.npz`（逐图 TP/FP/FN）、`operating_point.json`、`result.json`、`evaluation_manifest.json`、`augmentation_report.json` 与完整 `TEST RESULTS` 区块；`ALL` 还写 `calibration_decision.json`，`WO_MCCD` 记录继承来源。部署切换后检查严格 FP32 折叠、`max_diff=max(per_scale_max_diff)`、二值差和 guide 删除。正式指标只取完整 `TEST RESULTS` 块。
- 数据增强配置单源：`AUGMENTATION_DEFAULTS` + `DATASET_AUGMENTATION`（`augmentation_version="run4_v1"`）：
  - 同步几何：`Scale → CropBranch → RandomFlipH → RandomFlipV → RandomRotate90 → RandomExchange → PhotoBranch → Normalize → ToTensor`；val/test 仅 `Scale → Normalize → ToTensor`。
  - 裁剪阶段三选一：`TargetObjectCrop` / `ZoomRandomCrop` / 原图。`LEVIR`：target 0.25（窗口边长 192–224，8 连通域面积 256–1023 px）、zoom 0.30（scale 0.90–1.00）、原图 0.45；`SYSU`：target 关闭（0）、zoom 0.35（scale 0.85–1.00）、原图 0.65。普通小目标仅按面积 256–1023 的 8 连通域均匀抽样，不再使用小目标 1/area 加权或回退；空 mask/无候选保持原图并分别计数；裁剪后双线性缩放图像、标签最近邻。
  - 光度阶段三选一：SharedPhotometric 0.50（两期共享 gamma→brightness→contrast→saturation，brightness ±0.20、contrast ±0.20、saturation ±0.15、gamma [0.80,1.20]） / IndependentPhotometric 0.30（每期独立 gamma→brightness→contrast，brightness ±0.10、contrast ±0.10、gamma [0.90,1.10]，无 saturation） / 无光度 0.20；所有变换在 float [0,1] 上按序执行并逐步裁剪。两个阶段内部互斥、阶段之间可组合。
  - 分支统计：每样本返回 `crop_tags`/`photo_tags` 与裁剪前后前景像素数；`CropBranch` 统计 `hit/empty/no_candidate/zoom/original`（`INVALID` 保护），`PhotoBranch` 统计 `shared/independent/none`；`write_augmentation_report` 校验两分支计数和等于样本数，并记录 `crop_foreground`（前/后/各分支）；`train_CASA` 每 epoch 打印 `[AUG-BRANCH]`，训练结束后写报告并随 `result.json` 归档；断点续训以 checkpoint 中累计计数为准。

## 本地检查

```powershell
python models/test_CASA.py
python models/test_data_pipeline.py
python train_scripts/CASA-DualStream/Run4/validate.py
$env:DUAL_ROOT = (Join-Path $PWD 'outputs/CASA-DualStream/Run4')
python train_scripts/CASA-DualStream/Run4/prepare.py --fold-device cpu
```

`test_CASA.py` 覆盖结构/对称性/数值稳定/前向梯度/部署折叠（四臂）、no-op 守卫（含 S4 能量半径）、默认关闭/显式开启证据对照、AdamW、训练损失、resume 计数/elapsed 与 ALL→WO_MCCD 校准继承；`test_data_pipeline.py` 覆盖增强确定性/范围、四项互斥分支、报告、Dataset 与 loader。若需查询正式训练状态，见 [Run4 脚本 README](../train_scripts/CASA-DualStream/Run4/README.md)；Run4 已于 2026-12-20 完成 staging、服务器 GPU1 预检并启动三槽 8 任务训练，2026-12-21 09:46（UTC+8）全部完成并归档，不要重复启动。

历史归档：Run3 见 [Run3 TXT 快照](../docs/temporary/CASA-DualStream/Run3/models_and_metrics_CASA-DualStream_Run3.txt) 与 [Run3 方案](../docs/temporary/CASA-DualStream/Run3/DualStream_Run3_四库分析与重构方案.md)，Run1/Run2 分别保存在 `docs/temporary/CASA-DualStream/Run1/` 与 `Run2/`。
