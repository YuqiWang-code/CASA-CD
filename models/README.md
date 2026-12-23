# CASA-DualStream / Run6 源码说明

本目录只保留当前 Run6 工作树（协议 `casa_dualstream_run6_v1`）：MobileNetV2 四尺度特征（24/32/96/320 通道，64²/32²/16²/8²）→ MCCD-GP 归一化门控残差传播（`model/dual_tar.py`）→ 可关闭的 GHPA-R6 双曲联合原型注意力（`model/layers/hyperbolic_attention.py`）→ 128→64 融合 → DCR 解码器（`model/str_dcr.py`）。五臂均保留 MCCD-GP 与 DCR；Run4/Run5 的 `BASE`/`EncoderFusion`、成对注意力、校准决策链和独立证据分类头不在本树，历史代码与归档保留在 git 历史与 `docs/temporary/`。

**状态（2026-12-23，正式 10 组完成并归档）**：Run6 已按 [首轮审核意见](../docs/temporary/CASA-DualStream/Run6/Run6_方案与代码审核意见.txt)、[复审意见](../docs/temporary/CASA-DualStream/Run6/Run6_方案与代码复审意见.txt) 修正代码/调度/工具与 [Run6 方案](../docs/temporary/CASA-DualStream/Run6/DualStream_Run6_GHPA优化与两库训练方案.md)，本地通过 `models/test_CASA.py`、`models/test_data_pipeline.py`、`tools/tests`（18 项）、`validate.py` 与独立 `.tmp/run6_preflight_20261223` 下的 `prepare.py --fold-device cpu --allow-synthetic-data`（合成数据仅本地接线验证）。Run6 runtime（base commit `e185190`，28 文件）上传后在 2026-12-23 05:13:50（UTC+8）通过真实数据 CUDA 预检，`pipeline.py` 以 3 槽仅用物理 GPU1 完成 10/10 任务于 21:04:24 完成（墙钟 15h50m34s；`seed=2334`、`selection_split=val`、`independent_test=true`、test 主阈值 0.5）。正式 test F1（LEVIR / SYSU）：`WO_ATTN` 90.79/81.75%、`R6_QNORM` 90.79/81.69%、`R6_MATCH` 90.99/81.69%、`R6_SCALE` 90.90/81.70%、`ALL` 90.78/81.53%；每任务日志恰有 1 个完整 `TEST RESULTS` 块、逐图产物与 `result.json` 齐全，两库同轮极差约 0.208/0.226 pp，单 seed 下 SYSU 注意力结构臂均未超过关闭注意力的 `WO_ATTN`。完整结果、指标表与快照见 [Run6 方案 §8](../docs/temporary/CASA-DualStream/Run6/DualStream_Run6_GHPA优化与两库训练方案.md)、[Run6 TXT 快照](../docs/temporary/CASA-DualStream/Run6/models_and_metrics_CASA-DualStream_Run6.txt)、[指标表](../docs/experiment_metrics.xlsx) 与根 [README.md](../README.md)；调度说明见 [Run6 README](../train_scripts/CASA-DualStream/Run6/README.md)。上一轮 Run5（`casa_dualstream_run5_v1`，8/8）已完成归档，其 runtime 保持冻结未动。

## 五个消融臂

| 臂 | 注意力配置 | 训练参数 | 部署参数 | 角色 |
|---|---|---:|---:|---|
| `WO_ATTN` | 关闭整条注意力与 guide | 1,988,943 | 1,951,364 | 同轮基线，MCCD-GP + DCR |
| `R6_QNORM` | 归一化查询 + 有界可学习半径；β=1,b=0；w=1/4 | 1,993,112 | 1,955,468 | 整条 GHPA+guide 相对 `WO_ATTN` 的净效应（含查询归一化/半径，不是 QNORM 单因子） |
| `R6_MATCH` | 同上 + 每尺度可学习 β/b；w=1/4 | 1,993,120 | 1,955,476 | 相对 `R6_QNORM` 的条件增量（β/b 匹配校准） |
| `R6_SCALE` | 同上 + 每尺度可学习 w；无 L_ev | 1,993,124 | 1,955,480 | **主要结构候选**；相对 `R6_MATCH` 的条件增量（尺度证据权重） |
| `ALL` | `R6_SCALE` 参数 + 训练期证据辅助损失 0.1 L_ev | 1,993,124 | 1,955,480 | 预先指定的辅助监督对照（与 `R6_SCALE` 参数相同） |

- `ARMS` 顺序为 `("WO_ATTN", "R6_QNORM", "R6_MATCH", "R6_SCALE", "ALL")`；10 组 = 五臂 × `LEVIR-CD-256` / `SYSU-CD-256`，训练 seed 与 attention seed 均为 2334。调度 `JOBS` 为 `ALL→R6_SCALE→R6_MATCH→R6_QNORM→WO_ATTN` × `LEVIR→SYSU`；方案 §5.2 的 01–10 编号映射由 `config.PLAN_JOB_IDS` 记录（LEVIR 01–05，SYSU 06–10，均按 `WO_ATTN/R6_QNORM/R6_MATCH/R6_SCALE/ALL`）。
- 参数量由本地 CPU 实测：四个注意力臂的注意力模块训练/部署参数分别为 `R6_QNORM` 4,169/4,104、`R6_MATCH` 4,177/4,112、`R6_SCALE` 与 `ALL` 4,181/4,116；部署参数量已包含 `switch_to_deploy()` 删除 guide 头与 DCR 折叠。`ALL` 与 `R6_SCALE` 参数逐项相同，仅训练损失多 0.1 L_ev。
- Run6 部署 GFLOPs 已按项目口径在服务器 `casacd` 环境实测（`fvcore==0.1.5.post20221221`、`switch_to_deploy()`、FP32、batch 1、两期各 `1×3×256²`、`1 MAC = 1 FLOP`，仅统计支持算子）：`WO_ATTN` 0.9423、`R6_QNORM`/`R6_MATCH`/`R6_SCALE`/`ALL` 0.9566 GFLOPs；`unsupported_count` `WO_ATTN/R6_QNORM/R6_MATCH/R6_SCALE/ALL` = 17/21/22/23/23。该口径不等于完整算术量或实际延迟，同值不表示支持算子集合相同；JSON 见服务器与本地 `outputs/CASA-DualStream/Run6/analysis/flops/run6_deploy_flops.json`。

## 模块

| 文件 | 内容 |
|---|---|
| `model/casa_net.py` | `ARMS`、`DualStreamFusion`、`CASANet`：五臂装配、前向、辅助输出、四尺度概率、`switch_to_deploy()`、`diagnostics()`；`_weighted_maps` 聚合四尺度证据 |
| `model/dual_tar.py` | `RMSNorm`、`mccd_terms`、`energy_radii`、`PlainDualDecompositionStage`、`MCCDDecompositionStage`、`MultiScaleDualTAR`（MCCD-GP 归一化门控残差传播 + 3×3 depthwise 对齐，62,851 参数） |
| `model/layers/hyperbolic_attention.py` | `lorentz_lift`、`lorentz_distance`、`unit`、`_unit_channels`、`HyperbolicJointAttention`（GHPA-R6：归一化查询 + 有界半径、每尺度 β/b、每尺度尺度权重、训练期 guide） |
| `model/str_dcr.py`、`model/str_reparam.py` | 可折叠 DCR 解码器、重参数化与严格 FP32 部署折叠 |
| `model/mobilenet_v2.py` | 共享 MobileNetV2 编码器 |
| `dataset/casa_transforms.py`、`dataset/dataset.py` | 单一来源增强配置（`augmentation_version="run5_v1"`，Run6 配方沿用）、SYSU 前景点裁剪、LEVIR 目标物体裁剪、互斥光度分支、分支统计与 Dataset/loader（`track_branches`） |
| `model/metric_tool.py`、`operating_point.py` | 混淆矩阵指标与 121 点 val 阈值扫描（0.10–0.70，步长 0.005） |
| `train_CASA.py` | Run6 训练/验证/test 单次前向、AdamW、EMA、online/EMA 各自最佳 `track_bests`、续训恢复/报告重建、部署验证、manifest、逐图 TP/FP/FN 与 `TEST RESULTS`；无外部证据校准路径 |
| `test_CASA.py`、`test_data_pipeline.py` | 结构/数值/梯度/守卫/折叠/EMA/监督与增强/报告/loader 单测；Run6 公式、边界、初始化等价、一步训练分离、配对诊断/恢复/元数据/逐图保存测试 |

## 结构说明

### MCCD-GP（与 Run5 相同）

- 基础项：`m=(a+b)/2`，`d=a-b`，`p=|a|-|b|`，`C=sign(m)*ReLU(|m|-|d|/2)`，`R=m-C`。
- S2/S3：`M=N_m([W_C C; W_R R])`；`D_local=[N_d^signed(W_d d)·r_d; N_d^mag(W_p p)·r_p]` 为两个独立 32 通道 RMSNorm 组（共用 64 维 gain 的前/后半，先各自 RMSNorm 再乘 `r_d`/`r_p`）。S1/S4：普通投影 + 能量缩放（S1 不缩放）；S4 对 `D4 = RMSNorm(proj_d(d)) · r` 使用联合半径 `r`；M 不传播。
- 能量半径（`energy_radii`）：`S=mean_c(a²+b²)`，`r_d=sqrt(2/C)·||d||/sqrt(S+ε)`，`r_p=sqrt(2/C)·||p||/sqrt(S+ε)`，联合半径 `r=sqrt((||d||²+||p||²)/(C(S+ε)))`（`ε=1e-6`）；零输入保持有限梯度并返回 0。
- 差分流从粗到细：`T_s = D_s^local + σ(θ_s)·DW3×3_s(Up(D_{s+1}))`；S3/S2/S1 先过 `RMSNorm_s`，S2/S3 再乘各自 `r_s`；`σ(θ_s)` 初值 `[0.25, 0.45, 0.80]`，3×3 depthwise 卷积 identity 初始化、无 bias、`align_corners=False`。五臂均使用 MCCD-GP。

### GHPA-R6（`R6_QNORM` / `R6_MATCH` / `R6_SCALE` / `ALL`）

- 每尺度对 `M/D` 做上下文 `RMSNorm`；共享无偏置投影 `W_M/W_D:64→16`。查询先按通道归一化方向再乘有界可学习半径：
  - `u_s=rho_M,s·unit(W_M(M_hat_s))`，`v_s=rho_D,s·r_s·unit(|W_D(D_hat_s)|)`；
  - `rho=exp(clamp(query_log_radius,-1.5,1.5))`，`query_log_radius` 形状 `[4,2]`，初值 0（即 `rho=1.0`，范围约 0.223–4.48）；`r_s` 为 MCCD 能量半径；`unit(x)=x/sqrt(||x||²+1e-6)`，几何计算在 FP32。
  - `R6_QNORM` 与 Run5 的投影区别：删除无界 `proj_log_scale`，改用上述两个有界半径标量/尺度。
- 每尺度 8 组三原型 `(K_g,P_g⁺,P_g⁻)`，共 96 个 16 维自由空间坐标（`prototypes` 形状 `4×8×3×16`，参数 1,536）；初始化按 Run5 语义以 `N(0,1/16)` 抽样后逐原型空间坐标归一化到单位长度（后续自由学习），前向不做原型归一化、不共享正负半径，照旧提升到曲率 −1 的 Lorentz 空间。
- 匹配与读出：
  - `m_g=clamp(H(Q,K_g),min=1)`，`h_g±=clamp(H(X,P_g±),min=1)`，`c_g±=log m_g + log h_g±`；
  - `R6_QNORM`：`β_s=1`，`b_s=0`；`R6_MATCH`/`R6_SCALE`/`ALL`：`β_s=exp(clamp(match_log_scale_s,-ln4,ln4))`（范围 `[0.25,4]`）、`b_s=2·tanh(match_bias_s/2)`（范围 `(-2,2)`），初值均 0。注意 `b_s` 固定时增大 `β_s` 会使匹配项总和下降、中性概率 `P0=1/(1+e^{b_s}Σexp(−β_s c))` 上升，因此 β/b 必须联合观察；
  - `a_g±=exp(b_s-β_s·c_g±)`，无参数中性项 `a_0=1`；`Z=1+Σ_g(a_g⁺+a_g⁻)`；`e_s=4·Σ_g(a_g⁺-a_g⁻)/Z`。
  - `R6_SCALE`/`ALL`：`w_s=softmax(scale_logits)_s`（初值 1/4）；`R6_QNORM`/`R6_MATCH` 固定 `w_s=1/4`（`evidence_weights()` 返回均匀）。`CASANet._weighted_maps` 计算 `E=Σ_s w_s·Up_bilinear(e_s)`，保持旧辅助字段 `evidence_mean` 为最终加权 `E`；`z=z0.float()+E`，不做空间加权、detach 或中心化。
  - 训练期 guide 同 Run5：对 `abs(norm_d(D))` 做 1×1 卷积并在平均池化标签上 BCE（`--guide-weight 0.1`）；`switch_to_deploy()` 删除 65 参数 guide 头。`R6_QNORM`/`R6_MATCH`/`R6_SCALE` 不计算 `L_ev`；`ALL` 额外对四尺度未加权 `evidence_logits` 上采样后算 BCE（`evidence_weight=0.1`，不增加推理参数/分支，只训练期使用）。`train_CASA.py --evidence-weight` 省略时按默认 None 的臂默认值解析（`ALL`=0.1，其余=0，`config.evidence_weight()` 复用 `EVIDENCE_WEIGHT`），显式值（含 0）覆盖并记录 `requested_evidence_weight/evidence_weight_source`，`WO_ATTN` 非零拒绝；模块元数据里的 evidence/guide 文案按实际生效权重生成，显式 0 不声称启用 `L_ev`。`L_ev` 对 `scale_logits` 的梯度为 0（`scale_logits` 只由融合主损失的 `E=Σw_sU_s(e_s)` 训练）。

## 训练配方、选模与增强

- 协议 `casa_dualstream_run6_v1`，全量官方训练集（SYSU 12,000 张、LEVIR 7,120 张）；batch 32、`drop_last=True`、请求 40,000 步并按整轮上限执行（SYSU 375 批/轮 → 40,125 步；LEVIR 222 批/轮 → 40,182 步）。
- AdamW `(β1,β2,ε)=(0.9,0.99,1e-8)`，主体基础 lr `5e-4`，200 步线性 warmup 后按 `(1-step/total)^0.9` 多项式衰减；`encoder_lr_mult` 默认 SYSU 0.25、LEVIR 1.0；权重衰减 0.01（encoder/body/attention 的 Conv/Linear 权重），其余注意力参数（含 query radius、match calibration、scale logits）权重衰减 0。
- 主损失（与 Run5 相同）：注意力臂 `w1*(0.8*B(z1,Y)+0.2*B(z0,Y))+Σ_{s=2..4} w_s*B(z_s,Y)`；`WO_ATTN` 为四尺度 `w1*B(z0,Y)+Σ_{s=2..4}w_s*B(z_s,Y)`；每项 `B=BCE+(1-soft Dice)`；`--deep-supervision-weights` 默认 SYSU `[1,1,1,1]`、LEVIR `[1.5,1,1,0.5]`。注意力臂加 `0.1*L_guide`（面积 BCE）；仅 `ALL` 再加 `0.1*L_ev`（四尺度上采样证据 BCE），其余臂默认 `evidence_weight=0`；无独立 evidence 分类头/校准链。
- EMA：两库默认开启（`--use-ema/--no-use-ema` 可覆盖），`EMA_DECAY=0.997`，从 step 200 开始；每 epoch 同时评估 online/EMA，按 val F1@0.5 取较高者（同分 online 优先，同类同分后一 epoch 覆盖）；`track_bests` 分别保留两轨最佳 `{epoch, val_f1}`，写入 checkpoint、`operating_point.json`、`evaluation_manifest.json` 和 `result.json`，续训时校验与全局 best 字段一致。
- 选模：`--selection-split {test,val}` 默认 `val`，`independent_test=(selection_split=="val")`；选择 test 时在日志/manifest/结果中注明“test 参与选模”，不得称独立盲测。test 主阈值固定 0.5 且只跑一次前向。训练结束后在 val 上写 `operating_point.json`（0.10–0.70，步长 0.005 共 121 点曲线），不参与选模。完整 `TEST RESULTS`、`per_image_cm.npz`、`result.json`、`evaluation_manifest.json`、`run_manifest.json` 均按轮写入，逐图保存/读回与评估清单校验被预检和单测覆盖。
- 数据增强单源（Run5 配方沿用）：`AUGMENTATION_DEFAULTS`（`augmentation_version="run5_v1"`）+ `DATASET_AUGMENTATION`；顺序 `Scale → CropBranch → RandomFlipH → RandomFlipV → RandomRotate90 → RandomExchange → PhotoBranch → Normalize → ToTensor`，val/test 仅 `Scale → Normalize → ToTensor`。
  - 裁剪三选一：SYSU `ForegroundPointCrop` 0.25（前景均匀抽点、窗长 144–200）/ `ZoomRandomCrop` 0.40（scale 0.80–1.00）/ 原图 0.35；LEVIR `TargetObjectCrop` 0.25（窗 192–224、8 连通域面积 256–1023 均匀抽样）/ zoom 0.30（scale 0.90–1.00）/ 原图 0.45。空 mask/无候选保持原图并分别计数。
  - 光度三选一：SharedPhotometric 0.50 / IndependentPhotometric 0.30 / 无光度 0.20。`BranchTrackedDataset` 返回 `crop_tags`/`photo_tags` 与裁剪前后前景数；累计计数随 checkpoint 保存/恢复（`augmentation_counts`），`elapsed_seconds` 同样按 checkpoint 累计；训练后写 `augmentation_report.json`。续训从 `last.pth` 恢复计数/耗时并由当前 epoch 计数重建报告，不沿用可能落后的旧报告（`restore_resume_augmentation_counts`）；诊断文件续训时截掉未完成 epoch 的尾部并去重（`reconcile_module_diagnostics`），`last_epoch_val_f1` 随 checkpoint 保存/恢复。
- 诊断：`module_diagnostics.jsonl` 记录每轮（固定 val 批、同次前向的同一模型标签）注意力熵、条件熵（总量标准化）、`P0`/正负质量/内容质量（`content_balance=mean(P+−P−)=mean(e_s)/4`，该标量含中性质量；`positive_content`/`negative_content`为未乘中性权重的质量）、四尺度 `e_s` 均值/标准差、query 半径、β/b、尺度权重、原型与内容查询几何（双曲距离、方向余弦差）、`paired_evidence_statistics`（`z0_counts`/`fused_counts` 各含 TP/FP/FN/TN，`image_mean_counts` 为逐图平均计数，`flips` 为四类翻转像素数）、`evidence_mean`（加权 E）和 `L_ev/L_guide/L_seg` 分项。训练期 loss/梯度累计在设备端，指定步/固定批才采样诊断；训练诊断的 `loss.source` 标为 `online_training_epoch_mean`，与固定验证批来源区分。仅作机制诊断，不参与选模或 test 调参，不能把诊断数值当作独立收益证明或收益证据。

## 本地检查（2026-12-23）

```powershell
python models/test_CASA.py
python models/test_data_pipeline.py
python train_scripts/CASA-DualStream/Run6/validate.py
python -m unittest discover -s tools/tests -p 'test_*.py'
$env:DUAL_ROOT = (Join-Path $PWD '.tmp/run6_preflight_local')
try { python train_scripts/CASA-DualStream/Run6/prepare.py --fold-device cpu --allow-synthetic-data }
finally { Remove-Item Env:DUAL_ROOT -ErrorAction SilentlyContinue }
```

- `test_CASA.py`：`CASA-DualStream Run6 model tests PASS`；覆盖五臂参数、Run6 公式（显式 17 项 softmax 等价/β-b 范围/e_s 有界）、`unit()` 零向量与半径初始化/clamp、初始化四注意力臂等价与一步后分离、L_ev 梯度与零权重逐位一致、96 原型/全部可训练新标量非零梯度、MCCD/注意力/S4 no-op 守卫、严格 FP32 部署折叠、EMA/恢复/增强报告/逐图保存、Run6 回归。
- `test_data_pipeline.py`：`CASA-DualStream Run6 data pipeline tests PASS`（Run6 沿用 Run5 数据配方回归）。
- `validate.py`：`[VALIDATE] CASA-DualStream Run6 audit passed`；五臂训练/部署参数分别为 `WO_ATTN` 1,988,943/1,951,364、`R6_QNORM` 1,993,112/1,955,468、`R6_MATCH` 1,993,120/1,955,476、`R6_SCALE`/`ALL` 1,993,124/1,955,480；折叠最大差均为 `2.384e-7`（≤2e-4）、二值差 0；MCCD/注意力/S4 能量守卫与梯度检查全部通过；AdamW 四组与权重衰减、EMA、增强/恢复/协议回归通过。
- `prepare.py --fold-device cpu --allow-synthetic-data`：`[READY-LOCAL-ONLY(requires real data + CUDA smoke/fold)] CASA-DualStream Run6 preflight passed: 10 jobs (5 arms x 2 datasets), real_data_checked=False, GPUs (1,)`；指定独立 `DUAL_ROOT` 时写出该目录下的 runtime（28 文件，逐文件 SHA-256 manifest）、`readiness.json`、`scheduling.json` 与 `preflight_artifacts/<dataset>/`（逐图 `per_image_cm.npz` 和 `evaluation_manifest.json`）；`--allow-synthetic-data` 只用于本地 CPU 接线验证，不会生成可上传的服务器 readiness（`real_data_checked=false`、`server_ready=false`、`smoke_device=cpu`）。最近一次本地预检（`.tmp/run6_preflight_20261223`）五臂 × 两库一步 CPU smoke 损失（LEVIR/SYSU）：`WO_ATTN 6.6083/6.5363`，`R6_QNORM`/`R6_MATCH`/`R6_SCALE` 均为 `6.9152/6.8390`，`ALL 6.9853/6.9090`（ALL 的 L_ev 分量 `0.7008/0.7005`）；预检折叠最大差：`WO_ATTN 2.682e-7`，其余四臂 `2.384e-7`，二值差 0。真实数据 CUDA 预检须加载正式 `C.PRETRAINED`、运行正式首步学习率调度、写读固定 val 首批逐图产物，才允许 `SERVER-READY`；本地合成结果不能作为服务器预检。
- 备注：本地预检用独立新 `DUAL_ROOT` 或新的 preflight 目录，避免旧 manifest/冻结 runtime 混入；环境变量 `DUAL_ROOT` 只应在该子 shell 临时设置，上传/准备前清除，`bootstrap.py` 固定使用服务器根而非本地环境变量。prepare 启动的测试会在 runtime 中产生 `__pycache__`（不入 manifest、不是失败）。服务器 Run6 runtime 已在真实数据 CUDA 预检（`readiness.json`: passed=true、real_data_checked=true、server_ready=true、fold_device=cuda）通过后完成 10/10 训练并保持冻结，不重跑/不覆盖；Run5 runtime/manifest 亦未动。
