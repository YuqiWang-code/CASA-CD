# CASA-DualStream / Run5 源码说明

本目录只保留当前 Run5 工作树（协议 `casa_dualstream_run5_v1`）：MobileNetV2 四尺度特征（24/32/96/320 通道，64²/32²/16²/8²）→ MCCD-GP 归一化门控残差传播（`model/dual_tar.py`）→ 可关闭的双曲注意力（`model/layers/hyperbolic_attention.py`）→ 128→64 融合 → DCR 解码器（`model/str_dcr.py`）。四臂均保留 MCCD 与 DCR；旧 Run1–Run4 的 `BASE`/`EncoderFusion`、校准决策链和独立证据分类损失不在本树，Run4 代码和历史快照保存在 git 历史与 `docs/temporary/`。Run5 已完成 8 组正式训练并归档（2026-12-22）。

方案文档：[Run5 方案](../docs/temporary/CASA-DualStream/Run5/DualStream_Run5_GHPA与两库训练方案.md)（§8 正式结果与结论）；调度脚本与验证命令：[Run5 README](../train_scripts/CASA-DualStream/Run5/README.md)；指标快照：[Run5 TXT 快照](../docs/temporary/CASA-DualStream/Run5/models_and_metrics_CASA-DualStream_Run5.txt)。Run5 已通过本地全部单测、`validate.py` 和 `prepare.py --fold-device cpu`，并在服务器物理 GPU1 完成预检与 8 组训练（2026-12-21 20:37:15 启动 → 2026-12-22 08:30:41 完成，`complete`、`failed=[]`，seed 2334，`selection_split=val`、`independent_test=true`、主阈值 0.5；部署折叠最大差 4.77e-7–1.37e-6、二值差 0）。正式 test F1（LEVIR / SYSU）：`ALL` 90.98 / 81.93、`TIED` 90.81 / 81.56、`R4_SUP` 90.92 / 81.53、`WO_ATTN` 90.76 / 82.38；完整指标/GFLOPs 见 [Run5 方案 §8](../docs/temporary/CASA-DualStream/Run5/DualStream_Run5_GHPA与两库训练方案.md)、[xlsx](../docs/experiment_metrics.xlsx) 与根 `README.md`。单 seed，WHU/CDD 未做 Run5 端到端训练。

## 四个消融臂

| 臂 | 分解 / 传播 | 注意力 | 训练参数 | 部署参数 | 部署 GFLOPs |
|---|---|---|---:|---:|---|
| `ALL` | MCCD-GP（全尺度保留） | 17 路联合检索，自由空间原型 | 1,993,112 | 1,955,468 | 0.9566 |
| `TIED` | 同 `ALL` | 17 路联合检索，正负原型共享每对半径 | 1,993,144 | 1,955,500 | 0.9566 |
| `R4_SUP` | 同 `ALL` | Run4 GHPA-R4 成对原型注意力 | 1,993,124 | 1,955,480 | 0.9566 |
| `WO_ATTN` | 同 `ALL` | 关闭（无 guide、无证据监督） | 1,988,943 | 1,951,364 | 0.9423 |

部署 GFLOPs 为服务器 `casacd` 环境 CPU 上 `switch_to_deploy()` + FP32 + batch 1 + 两期各 `1×3×256²` 的 `fvcore 0.1.5.post20221221` 支持算子口径（1 MAC = 1 FLOP；`unsupported_count` ALL/TIED/R4_SUP/WO_ATTN = 21/22/25/17）；同值不等于支持算子集合相同或实际延迟。JSON 见服务器与本地 `outputs/CASA-DualStream/Run5/analysis/flops/run5_deploy_flops.json`。

`ARMS` 顺序为 `("WO_ATTN", "R4_SUP", "TIED", "ALL")`；8 组 = 四臂 × `LEVIR-CD-256` / `SYSU-CD-256`，训练 seed 与 attention seed 均为 2334；调度 `JOBS` 为 `ALL→R4_SUP→TIED→WO_ATTN` × `LEVIR→SYSU`，方案 §6 编号由 `PLAN_JOB_IDS` 映射（SYSU 01–04 = `WO_ATTN/R4_SUP/TIED/ALL`，LEVIR 05–08 同序）。四臂参数由本地 CPU 审计实测；部署参数量含 `switch_to_deploy()` 删除 guide 头和 DCR 折叠。

## 模块

| 文件 | 内容 |
|---|---|
| `model/casa_net.py` | `ARMS`、`DualStreamFusion`、`CASANet`：四臂装配、前向、辅助输出、四尺度概率、`switch_to_deploy()`、`diagnostics()` |
| `model/dual_tar.py` | `RMSNorm`、`mccd_terms`、`energy_radii`、`PlainDualDecompositionStage`、`MCCDDecompositionStage`、`MultiScaleDualTAR`（MCCD-GP 归一化门控残差传播 + 3×3 depthwise 对齐，62,851 参数） |
| `model/layers/hyperbolic_attention.py` | `lorentz_lift`、`lorentz_distance`、`geodesic_content_score`、`HyperbolicPairedAttention`（Run4 GHPA-R4，4,181/4,116 参数）、`HyperbolicJointAttention`（Run5 联合注意，TIED 4,201/4,136、ALL 4,169/4,104 参数） |
| `model/str_dcr.py`、`model/str_reparam.py` | 可折叠 DCR 解码器、重参数化与严格 FP32 部署折叠 |
| `model/mobilenet_v2.py` | 共享 MobileNetV2 编码器 |
| `dataset/casa_transforms.py`、`dataset/dataset.py` | 单一来源增强配置、SYSU 前景点裁剪、LEVIR 目标物体裁剪、互斥光度分支、分支统计与 Dataset/loader（`track_branches`） |
| `model/metric_tool.py`、`operating_point.py` | 混淆矩阵指标与 121 点 val 阈值扫描（0.10–0.70，步长 0.005） |
| `train_CASA.py` | Run5 训练/验证/test 单次前向、AdamW、EMA、online/EMA 各自最佳 `track_bests` 与续训校验、增强报告/checkpoint 计数一致性、部署验证、manifest、逐图 TP/FP/FN 与 `TEST RESULTS`；无外部证据校准路径 |
| `test_CASA.py`、`test_data_pipeline.py` | 结构/数值/梯度/守卫/折叠/EMA/监督与增强/报告/loader 单测 |

## 结构说明

### MCCD-GP

- 基础项：`m=(a+b)/2`，`d=a-b`，`p=|a|-|b|`，`C=sign(m)*ReLU(|m|-|d|/2)`，`R=m-C`。
- S2/S3：`M=N_m([W_C C; W_R R])`；`D_local=[N_d^signed(W_d d)·r_d; N_d^mag(W_p p)·r_p]` 为两个独立 32 通道 RMSNorm 组（共用 64 维 gain 的前/后半，先各自 RMSNorm 再乘 `r_d`/`r_p`）。S1/S4：普通投影 + 能量缩放（S1 不缩放）；S4 对 `D4 = RMSNorm(proj_d(d)) · r` 使用联合半径 `r`；M 不传播。
- 能量半径（`energy_radii`）：`S=mean_c(a²+b²)`，`r_d=sqrt(2/C)·||d||/sqrt(S+ε)`，`r_p=sqrt(2/C)·||p||/sqrt(S+ε)`，联合半径 `r=sqrt((||d||²+||p||²)/(C(S+ε)))`（`ε=1e-6`）；零输入通过 `safe_norm` 保持有限梯度并返回 0。
- 差分流从粗到细：`T_s = D_s^local + σ(θ_s)·DW3×3_s(Up(D_{s+1}))`；S3/S2/S1 先过 `RMSNorm_s`，S2/S3 再乘各自 `r_s`；`σ(θ_s)` 初值 `[0.25, 0.45, 0.80]`，3×3 depthwise 卷积 identity 初始化、无 bias、`align_corners=False`。四臂均使用 MCCD-GP（无 `WO_MCCD` 臂）。

### R4_SUP：GHPA-R4（Run4 原始注意力的受监督对照）

- 每尺度对 `M/D` 做上下文 RMSNorm；共享无偏置投影 `W_M/W_D:64→16`，各方向乘可学习投影尺度，初值 0.25。`u=W_M(M̂)·scale_M`，`v=|W_D(D̂)|·scale_D·r_att`，`Q=φ(u)`，`X=φ(v)`，`φ(x)=(sqrt(1+||x||²),x)`，曲率 −1。
- 每尺度 8 组可学习锚点 `(K,P⁺,P⁻)`（`anchors` 4×8×3×16，初始化 `N(0,1/16)`）；每组归一化方向后乘该尺度正半径 `ρ_s=exp(anchor_log_radius_s)`（初始 `ρ_s=1`）再升到双曲空间。共 1,536 锚点参数。
- 内容权重 `G(H)=0.5·acosh(H)²`（`H≥1`；小量二阶展开，否则 clamp 至 `1+1e-4`），`α=softmax_g(-G/0.16)`；成对对比 `c_g=(H(X,P⁻)-H(X,P⁺))/(H(X,P⁻)+H(X,P⁺))`，经每尺度共享仿射 `v_g=exp(γ_s)c_g+b_s`（`γ_s=ln2,b_s=0`）后 `e0=Σα_g v_g`、`T=Σα_g|v_g|`，`δ=r_att²/2`，`e=0.75e0+0.25(2δ-1)T`。四尺度双线性上采样等权平均为 `E`，主路径 `z=z0.float()+E`。
- 训练辅助：`guide_logits` 由 `abs(norm_d(D))` 的 1×1 卷积输出，在平均池化到各尺度的标签上做 BCE（`--guide-weight 0.1`）；`evidence_logits` 返回给训练损失但不作独立分类监督。`switch_to_deploy()` 删除 65 参数的 guide 头。

### TIED / ALL：Run5 联合双曲注意力

- 每尺度先在共享投影尺度（初值 0.25）下得到 `u=W_M(M̂)·scale_M`、`v=|W_D(D̂)|·scale_D·r_att`，再提升为 `Q=φ(u)`、`X=φ(v)`（曲率 −1，FP32 几何计算）。
- 每尺度 8 组三原型 `(K_g,P_g⁺,P_g⁻)`，共 96 个原型。初始坐标同为 `N(0,1/16)` 后按每组 16 维归一化，使 TIED 与 ALL 在初始化时半径均为 1、前向一致：
  - `TIED`：`content_keys` 自由学习；正负原型共用每 `(scale,group)` 一个初始为 0 的 `diff_log_radius`，前向先将方向归一化再乘 `exp(diff_log_radius)`。
  - `ALL`：`prototypes`（4×8×3×16）全部自由学习空间坐标，方向与半径共同优化。
- 双曲内积 `m_g=H(Q,K_g)`、`h_g±=H(X,P_g±)`，均 clamp 下限 1。正/负候选与一个值为 0 的无参数中性候选共享同一归一化：`a_g±=1/(m_g h_g±)`，`Z=1+Σ_g(a_g⁺+a_g⁻)`，`e_g=4·Σ_g(a_g⁺-a_g⁻)/Z`。不能先对正负类各自 softmax（会让固定读出恒为 0）。四尺度双线性上采样等权平均为 `E`，`z=z0.float()+E`，不做空间加权、detach 或中心化。
- 训练辅助只保留 `guide_logits`（同 R4_SUP 的面积 BCE）。没有 evidence 独立分类损失、evidence 增益/偏置、外部证据系数或校准权重。`TIED` 训练/部署参数 4,201/4,136，`ALL` 4,169/4,104（均含 guide 65 参数，部署删除）。

## 训练配方、选模与增强

- 协议 `casa_dualstream_run5_v1`，全量官方训练集（SYSU 12,000 张、LEVIR 7,120 张）；batch 32、`drop_last=True`、请求 40,000 步并按整轮上限执行（SYSU 375 批/轮 → 40,125 步；LEVIR 222 批/轮 → 40,182 步）。
- AdamW `(β1,β2,ε)=(0.9,0.99,1e-8)`，主体基础 lr `5e-4`，200 步线性 warmup 后按 `(1-step/total)^0.9` 多项式衰减；`encoder_lr_mult` 默认 SYSU 0.25、LEVIR 1.0；权重衰减 0.01（encoder/body/attention 的 Conv/Linear 权重），其余 attention 参数权重衰减 0。
- 主损失：注意力臂为 `w1*(0.8*B(z1,Y)+0.2*B(z0,Y))+Σ_{s=2..4} w_s*B(z_s,Y)`；`WO_ATTN` 为四尺度 `w1*B(z0,Y)+Σ_{s=2..4} w_s*B(z_s,Y)`，其中每个 `B` 是 `BCE + (1-soft Dice)`。`--deep-supervision-weights` 默认 SYSU `[1,1,1,1]`、LEVIR `[1.5,1,1,0.5]`（校验四项非负且和为 4）。注意力臂另加 `0.1×` 四尺度 guide 面积 BCE；总损失 `L=L_seg+0.1*L_guide`。无独立 evidence 分类损失和校准路径。
- EMA：两库默认开启（`--use-ema/--no-use-ema` 可覆盖），`EMA_DECAY=0.997`，从 step 200 开始；每 epoch 在选模集同时评估 online 与 EMA，按 val F1@0.5 取较高者（同分 online 优先，同类同分后一 epoch 覆盖），保存选中单份模型；`track_bests` 分别保留两轨最佳 `{epoch, val_f1}`，写入 checkpoint、`operating_point.json`、`evaluation_manifest.json` 和 `result.json`，续训时校验与全局 best 字段一致。
- 选模：`--selection-split {test,val}` 默认 `val`，`independent_test = (selection_split=="val")`；test 主阈值固定 0.5 且只跑一次前向。训练结束后另在 val 上生成 `operating_point.json`（0.10–0.70、步长 0.005 共 121 点曲线、峰值与固定 0.5 工作点），不参与选模。完整 `TEST RESULTS` 区块、`per_image_cm.npz`（逐图 TP/FP/FN）、`result.json`、`evaluation_manifest.json`、`run_manifest.json` 均按轮写入。
- 数据增强单源：`AUGMENTATION_DEFAULTS`（`augmentation_version="run5_v1"`）+ `DATASET_AUGMENTATION`；顺序 `Scale → CropBranch → RandomFlipH → RandomFlipV → RandomRotate90 → RandomExchange → PhotoBranch → Normalize → ToTensor`，val/test 仅 `Scale → Normalize → ToTensor`。
  - 裁剪三选一：SYSU `ForegroundPointCrop` 0.25（前景区均匀抽点、整数窗长 144–200、偏移 ±⌊L/8⌋）/ `ZoomRandomCrop` 0.40（scale 0.80–1.00）/ 原图 0.35；LEVIR `TargetObjectCrop` 0.25（窗 192–224、8 连通域面积 256–1023 均匀抽样）/ zoom 0.30（scale 0.90–1.00）/ 原图 0.45。空 mask/无候选保持原图并分别计数。
  - 光度三选一：SharedPhotometric 0.50（两期共享 gamma→brightness→contrast→saturation，brightness ±0.20、contrast ±0.20、saturation ±0.15、gamma [0.80,1.20]）/ IndependentPhotometric 0.30（每期独立 gamma→brightness→contrast，brightness ±0.10、contrast ±0.10、gamma [0.90,1.10]，无 saturation）/ 无光度 0.20。
  - 分支统计：`BranchTrackedDataset` 返回 `crop_tags`/`photo_tags` 与裁剪前后前景数；累计计数随 checkpoint 保存/恢复（`augmentation_counts`），`elapsed_seconds` 同样基于 checkpoint 累计；每轮 `[AUG-BRANCH]` 打印并在训练结束后写 `augmentation_report.json`（校验裁剪/光度各分支计数和等于样本数）；续训时已有报告会与 checkpoint 计数交叉核对。

## 本地检查

```powershell
python models/test_CASA.py
python models/test_data_pipeline.py
python train_scripts/CASA-DualStream/Run5/validate.py
$env:DUAL_ROOT = (Join-Path $PWD 'outputs/CASA-DualStream/Run5')
python train_scripts/CASA-DualStream/Run5/prepare.py --fold-device cpu
```

2026-12-21 本地实测全部通过：四臂参数 1,988,943 / 1,993,124 / 1,993,144 / 1,993,112（部署 1,951,364 / 1,955,480 / 1,955,500 / 1,955,468）；部署折叠最大差 2.38e-7–2.98e-7、二值差 0；no-op 守卫（MCCD/注意力/S4 能量）、被替换层非零梯度、AdamW 分组、两轨 best 选择/恢复、增强报告与 checkpoint 一致性、续训/协议回归均通过；`prepare.py` 采用训练同源严格 FP32 `verify_deployment` 做预检折叠，并对 staged runtime 重算 28 文件哈希（篡改/缺/多/协议错误均拒绝）。`prepare.py` 在本地 `outputs/CASA-DualStream/Run5/` 写出 `runtime/`（models + 11 个 Run5 脚本，28 文件）、`runtime_manifest.json`、`readiness.json` 与预检产物。随后已上传服务器（runtime base commit `94a7cc2`，28 文件），于 2026-12-21 20:37:15 完成 GPU1 服务器预检并完成 8 组训练（2026-12-22 08:30:41；`failed=[]`）；结果与归档见 [Run5 README](../train_scripts/CASA-DualStream/Run5/README.md) 与 [Run5 方案 §8](../docs/temporary/CASA-DualStream/Run5/DualStream_Run5_GHPA与两库训练方案.md)。
