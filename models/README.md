# CASA-DualStream / Run7 源码说明

本目录只保留当前 Run7 工作树（协议 `casa_dualstream_run7_v1`）：MobileNetV2 四尺度编码器（24/32/96/320 通道，64²/32²/16²/8²）→ S2/S3 可选对称双时相交互（`B` 无；`L` 局部残差；`E`/`H` 再加压缩 KV 检索或 Lorentz 平行移动聚合）→ 四层 MCCD-GP 内容/差分分解与门控差异传播 → 四尺度 `[M;D]` 融合（`DualStreamFusion`）→ DCR 解码器与共享分类头。`--rank-weight 0.05` 是选项 `B_R/E_R/H_R` 使用的训练期同图难例排序目标，不是独立模型臂，不增加推理参数。

**状态（2026-12-26 归档）**：Run7 的模型、数据变换、训练入口及 `train_scripts/CASA-DualStream/Run7/` 脚本已完成实现、审核修订与本地复验（对齐卷积恒等初始化、部署折叠设备/dtype、S2/S3 交互保留 Conv+BN、每交互阶段独立种子、`unit_last_dim` 零向量安全归一、正式任务完整性校验、val F1 配对与等 FP 误检/深部漏检诊断、pipeline 显存调度和归档次序）。本地 `test_CASA.py`、`test_data_pipeline.py`、`tools/tests`（18 项）、`Run7/validate.py` 及独立目录 `Run7/prepare.py --fold-device cpu --allow-synthetic-data` 均通过。2026-12-25 04:42（UTC+8）上传 27 文件 runtime（base commit `a5b6e15`）并通过真实数据 CUDA 预检（`server_ready=true`、`real_data_checked=true`、`fold_device=cuda`，仅物理 GPU1）；04:45:49 启动正式队列，19:46:08 8/8 完成（`pipeline_status.json` complete、`failed=[]`，墙钟 15h00m19s）。正式 8 任务部署折叠最大差 4.17e-7–1.07e-6（二值预测差 0）；正式 test F1：LEVIR `B/L/E/H` 90.91/91.01/91.05/91.04，SYSU `B/B_R/E_R/H_R` 81.84/82.25/83.29/82.73；实测部署 GFLOPs `B/L/E/H` 0.9423/1.0189/1.0301/1.0386（CPU fvcore 支持算子口径）。结果与限制见根 [README](../README.md) 的 Run7 小节、[Run7 TXT 快照](../docs/temporary/CASA-DualStream/Run7/models_and_metrics_CASA-DualStream_Run7.txt)、[指标表](../docs/experiment_metrics.xlsx) 与下文；Run6 runtime `e185190` 与 Run6 10 组结果保持冻结归档，不与本轮混用。方案见 [Run7 方案](../docs/temporary/CASA-DualStream/Run7/DualStream_Run7_固定阈值F1优化与两库训练方案.md)，运行脚本见 [Run7 README](../train_scripts/CASA-DualStream/Run7/README.md)。

## 四臂与参数

| 臂 | 结构 | 训练参数 | 部署参数 | 角色 |
|---|---|---:|---:|---|
| `B` | Run3 `WO_ATTN` 风格：MCCD-GP + DCR，无时序交互 | 1,988,943 | 1,951,364 | 对照基线 |
| `L` | B + S2/S3 对称局部双时相残差交互 | 2,052,687 | 2,015,108 | 检验编码阶段局部交互 |
| `E` | L + 欧氏压缩 KV 分组检索聚合 | 2,058,831 | 2,021,252 | 与 H 同参数，检验分组检索 |
| `H` | L + 同一注意力权重的三步 Lorentz 平行移动聚合 | 2,058,831 | 2,021,252 | 曲率 κ=1（单位负曲率）几何传递 |

- 参数在本地 CPU 实测核对：交互层相对 B 的训练/部署增量均为 `L` 63,744、`E`/`H` 69,888。各臂训练与部署参数差额均为 37,579，来自 DCR 的 BN 折叠；S2/S3 交互保留 `ConvBNSiLU` 的 Conv+BN（不做交互层 BN 折叠，以保证一步更新后折叠误差仍 ≤2e-4），交互卷积及 `w_m`/`w_loc`/`w_ctx` 均保留，没有删除投影。
- 交互输出投影 `w_loc`（所有交互臂）及 `w_ctx`（E/H）零初始化，因此初始模型输出与 B 相同（no-op 对照）；`phi1`/`phi3` 和 `w_m` 按正常初始化，跨交互臂共享参数由相同规则与种子逐阶段配对。`validate.py` 检查零初始等价、打开/更新输出投影后新输出与对照不同、被替换层梯度非零；`prepare.py` 另用真实 bypass 路径验证交互层贡献；这些守卫对机制通路，不表示零初始模型在训练开始已有收益。
- 模型臂装配：`ARMS=("B","L","E","H")`，`ARM_INTERACTION_MODE={"B":None,"L":"local","E":"euclidean","H":"hyperbolic"}`；交互插入编码器 `features` 索引 6（S2）和 13（S3）；`DualStreamFusion` 四尺度 `[M;D]` 128→64；共享 1×1 头产生四尺度 logits，按输入分辨率双线性上采样。

## TemporalInteraction（S2/S3）

`model/temporal_interaction.py` 的 `TemporalInteraction(channels, mode)` 支持 `channels` 32（S2）或 96（S3），对称更新 `a'=a+r, b'=b-r`：

- 局部支路：`[f;g]=phi1([a;b])`，`m=(f+g)/2`，`d=f-g`，`plus=phi3([m;|d|;d])`，`minus=phi3([m;|d|;-d])`，`v=(plus-minus)/2`，局部残差 `r=w_loc(v)`。
- `L` 仅用局部残差；`E`/`H` 将 `n=w_m(m)`、`v` 和 `|v|` 按通道分为 4 组×8 维，键/值对 `n/d_k/|v|` 做 8×8 `adaptive_avg_pool2d` 压缩，得到每位置 64 个键/值槽。
- 4 组×8 维各自计算注意力：组内 8 维坐标经 `bounded_norm_map(x)=2x/sqrt(4+||x||²)` 后与 `unit_last_dim(|v|)` 拼成 16 维查询/键；logits 为查询-键点积乘 4，每组沿本组 64 个槽独立 softmax 得各自的 `alpha`（不把同一 `alpha` 复制给四组）；`unit_last_dim` 使用 `F.normalize(..., dim=-1, eps=1e-5)`，零值安全且保持梯度有限。`w_m` 与 `w_ctx` 是共享卷积参数，但每组的注意力分布与聚合按组独立计算；E/H 不引入独立 Q/K/V 投影。
- `E` 聚合压缩值 `d_k`；`H` 用同一 `alpha` 做三步 Lorentz 平行移动（`curvature=1`，矩阵形式，`curvature=0` 退化为 E），得到同形状聚合特征 `u`，再加 `r += w_ctx(u)`。两个聚合都是零初始化投影的残差，不改变原有解码器/输出头。
- `switch_to_deploy()` 只折叠 `phi1`/`phi3` 的 Conv+BN（严格 FP32、bias=True）；交互中无 ReLU/池化外的额外部署分支，也不删除未使用参数。

## MCCD-GP 与 DCR

- `model/dual_tar.py`：`mccd_terms` 计算 `m=(a+b)/2`、`d=a-b`、`p=|a|-|b|`、`C=sign(m)·ReLU(|m|-|d|/2)`、`R=m-C`；S2/S3 使用两个 32 通道组投影 `M=RMSNorm([W_C C; W_R R])`、`D_local=RMSNorm([W_d d; W_p p])`，S1/S4 使用普通均值/差分投影；各尺度 64 通道。差异流自粗到细 `D_s ← RMSNorm(D_s + sigmoid(g_s)·DWConv3×3(Up(D_{s+1})))`，深度卷积核中心初始为 1（恒等核），门初值 sigmoid(·)=0.25/0.45/0.80。与 Run6 不同，本树无能量半径计算或 GHPA 双曲原型注意力。
- `model/str_dcr.py`、`model/str_reparam.py`：DCR 深度可分离重参数化分支 + 1×1，`switch_to_deploy()` 在源参数设备与 dtype 上折叠 Conv+BN 并保持严格 FP32。本地 `validate.py` 四臂初始部署折叠最大差均为 `2.384e-7`，一步更新后最大差 2.38e-7–3.58e-7（均 ≤2e-4，二值差为 0）；本地合成 `prepare.py` 对 7 个 job label × 两库折叠最大差 `2.831e-7`（二值差 0），smoke 更新后折叠最大差 `2.384e-7`。

## 训练、数据与评估入口

- 协议/种子：`PROTOCOL="casa_dualstream_run7_v1"`、`SEED=2334`、`SELECTION="val"`、`independent_test=true`、test 主阈值 0.5。正式运行前不得用未运行计划值替代指标；若未来改用 `--selection-split test`，必须标注“test 参与选模”。
- 四库数据配置 `run7_v1`：`LEVIR-CD-256`、`SYSU-CD-256`、`WHU-CD-256`、`CDD-CD-256`。裁剪参数：SYSU 前景点 0.25/zoom 0.40/原图 0.35；LEVIR 目标物体 0.25/0.30/0.45；WHU 前景点 0.20/0.25/0.55；CDD 前景点 0.15/0.25/0.60（target/zoom/original）；光度分支 shared 0.50 / independent 0.30 / none 0.20，含翻转、90°旋转、时相交换；分支计数/报告恢复由训练脚本维护。本轮 8 个计划任务只覆盖 LEVIR/SYSU（SYSU：B、B_R、E_R、H_R；LEVIR：B、L、E、H）。
- 训练配方：初始模型 MobileNetV2 从指定预训练权重加载；`max_steps` 为 LEVIR 40,182、SYSU 40,125、WHU 40,145、CDD 40,248；batch 32；AdamW（betas 0.9/0.99、eps 1e-8、weight decay 0.01，encoder 组按 `encoder_lr_mult` 缩放；SYSU/CDD 0.25，LEVIR/WHU 1.0）；base lr 5e-4，前 200 步 warmup 后 `(1-step/total)^0.9` 衰减；深监督权重 LEVIR/WHU `[1.5,1,1,0.5]`、SYSU/CDD `[1,1,1,1]`；EMA decay 0.997，200 步后更新，每轮完整 val 同时评估 online/EMA 并按 val F1@0.5 选优。主损失为加权四尺度 BCE+Dice；排序任务额外加 `rank_weight * ranking_loss`。
- `ranking_loss`：将 256×256 logits/target 划分为不重叠 8×8 块（32×32 格），每图最多取 16 个最低正块（覆盖率≥0.9）与 16 个最高负块（覆盖率≤0.1），对 `softplus(r_neg-r_pos)` 求平均；无有效正负对的图像贡献可微零。仅训练使用，无参数/推理开销。
- CLI：`models/train_CASA.py --help` 提供 `--arm {B,L,E,H}`、`--rank-weight`、`--dataset-root`、`--output-dir`、`--checkpoint-dir`、`--pretrained`、`--seed`、`--selection-split {test,val}` 等 Run7 参数；正式命令由 `Run7/run_one.py` 生成。每个 job 写 `run_manifest.json`、`arch.json`、`deploy_check.json`、`result.json`、`evaluation_manifest.json`、`validation_diagnostics.json`；`per_image_cm.npz` 仅保存逐图 `index/tp/fp/fn`（及数据集、split、阈值、protocol/seed/arm/rank_weight 等标量元数据），不保存 TN 数组；评估日志只取完整 `TEST RESULTS` 块。
- 入口函数：`build_module_config(arm, rank_weight=0.0)`；`training_losses(..., weights=None, rank_weight=0.0)` 返回 `(total, seg, rank)`；`make_optimizer(model, encoder_lr_mult=1.0)`；`evaluate_test_once(model, loader, device, ...)`；`verify_deployment(model, image)` 返回部署折叠报告；`ModelEMA` 与 `restore_resume_augmentation_counts` 保留训练恢复口径。

## 本地验证（2026-12-25）

```powershell
python models/test_CASA.py
python models/test_data_pipeline.py
python -m unittest discover -s tools/tests
$env:DUAL_ROOT = (Join-Path (Get-Location) '.tmp\run7_review_20261225')
python train_scripts/CASA-DualStream/Run7/validate.py
python train_scripts/CASA-DualStream/Run7/prepare.py --fold-device cpu --allow-synthetic-data
```

- `test_CASA.py`：结构/参数、四臂初始化等价性与逐阶段种子（L/E/H 所有公共交互参数初始值直接比较）、对齐卷积恒等初始化、E/H 公式与 κ=0 退化、零向量归一化、no-op 与梯度、部署折叠在源参数设备/dtype 上创建（meta 设备回归）、初始及更新后严格 FP32 折叠（最大 3.58e-7，二值差 0）、EMA、排序损失、深监督、逐图指标与部署/manifest 字段；PASS。
- `test_data_pipeline.py`：run7_v1 四库配置、裁剪/光度互斥分支与报告恢复、逐图数据；PASS。
- `tools/tests`：指标/FLOPs 提取等 18 项通过。
- `Run7/validate.py`：四臂参数/协议/CLI/公式、初始化种子、零值与恒等守卫、初始折叠（2.384e-7）、一步更新后折叠（最大 3.58e-7）、交互/主体梯度、pipeline dry-run、pipeline 显存调度回归（`audit_pipeline_memory_regression`，外部占用+未兑现预留场景）与旧 Run6 token 清理检查；`[VALIDATE] Run7 audit passed`。
- `Run7/prepare.py --fold-device cpu --allow-synthetic-data`：独立目录生成 27 文件 runtime，8 个合成 smoke 任务通过（更新后折叠 2.384e-7、二值差 0；各交互臂真实 bypass 输出差 0.5727–0.8067，B/B_R 为 0），7 个 job label × 两库折叠最大差 2.831e-7、二值差 0；输出 `[READY-LOCAL-ONLY...]`、`real_data_checked=False`、`server_ready=False`。**这不是服务器真实数据/CUDA 预检，也不代表真实权重性能或 GFLOPs。**

- 服务器真实数据 CUDA 预检（2026-12-25 04:42，UTC+8，仅物理 GPU1）：`Run7/validate.py` 与 8 个 CUDA smoke、7 job label×两库折叠通过；初始折叠 1.788e-7、一步更新后最大 3.576e-7、smoke 更新后最大 6.557e-7、两库折叠最大 9.537e-7（二值差均 0），真实数据 bypass 输出差 3.024e-3–5.050e-3；`readiness.json` 记 `server_ready=true`、`real_data_checked=true`、`fold_device=cuda`、`gpus=[1]`、`runtime_prepared=true`。04:45:49 在 GPU1 启动 `pipeline.py` 正式队列，19:46:08 8/8 完成归档（`failed=[]`；单任务 3.31–4.09h），每任务一个完整 `TEST RESULTS` 块；正式 test 部署折叠最大差 4.17e-7–1.07e-6（二值差 0）。04:45 启动检查的两任务为 B/SYSU、B_R/SYSU，后续由显存预算/pipeline 按 priority 调度，未触碰 GPU0。

## Run7 正式结果（2026-12-25 完成，seed 2334、val 选模、test 阈值 0.5）

| 数据集 | 臂 | rank_weight | Test F1 (%) | Val F1 (%) | 最佳来源/epoch | 训练 / 部署参数 | 部署 GFLOPs |
|---|---|---:|---:|---:|---|---:|---:|
| LEVIR | `B` | 0 | 90.91 | 91.21 | online@176 | 1,988,943 / 1,951,364 | 0.9423 |
| LEVIR | `L` | 0 | 91.01 | 91.30 | online@157 | 2,052,687 / 2,015,108 | 1.0189 |
| LEVIR | `E` | 0 | 91.05 | 91.40 | online@149 | 2,058,831 / 2,021,252 | 1.0301 |
| LEVIR | `H` | 0 | 91.04 | 91.45 | EMA@114 | 2,058,831 / 2,021,252 | 1.0386 |
| SYSU | `B` | 0 | 81.84 | 81.12 | EMA@11 | 1,988,943 / 1,951,364 | 0.9423 |
| SYSU | `B_R` | 0.05 | 82.25 | 81.52 | online@7 | 1,988,943 / 1,951,364 | 0.9423 |
| SYSU | `E_R` | 0.05 | 83.29 | 82.56 | online@29 | 2,058,831 / 2,021,252 | 1.0301 |
| SYSU | `H_R` | 0.05 | 82.73 | 82.47 | online@43 | 2,058,831 / 2,021,252 | 1.0386 |

- 结论边界：LEVIR 四臂 90.91–91.05%（极差 0.138 pp）未达 92% 阶段目标；SYSU `E_R` 83.29% 最高并达 83% 阶段目标（`B_R−B` +0.408、`E_R−B_R` +1.040、`H_R−E_R` test −0.561/val −0.081 pp）。单 seed、两库、val 选模，无多 seed 方差/显著性结论；`*_R` 仅训练期 ranking loss，不增推理参数；WHU/CDD 未做 Run7 端到端训练。`B`/`H` 与 `L`/`E` 等 GFLOPs 为 fvcore 支持算子口径，不支持算子计数 11/12/18/19，仅成本参考；S2/S3 保留 Conv+BN、只折 DCR，`E/H` 参数量相同、部署无独立 Q/K/V 投影，`E/H` 各组独立 softmax。完整六指标、11 项配对差、full-val 诊断及限制见根 [README](../README.md) 的 Run7 小节、[Run7 TXT 快照](../docs/temporary/CASA-DualStream/Run7/models_and_metrics_CASA-DualStream_Run7.txt) 与 `docs/experiment_metrics.xlsx`（598 条数据行、145 行含 FLOPs）。Run6 的正式指标、参数、部署 GFLOPs 与归档路径仍以根 README 的 Run6 小节、[Run6 TXT 快照](../docs/temporary/CASA-DualStream/Run6/models_and_metrics_CASA-DualStream_Run6.txt) 与 `docs/experiment_metrics.xlsx` 为准；Run6 快照/runtime 未改。
