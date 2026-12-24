# CASA-DualStream / Run7 源码说明

本目录只保留当前 Run7 工作树（协议 `casa_dualstream_run7_v1`）：MobileNetV2 四尺度编码器（24/32/96/320 通道，64²/32²/16²/8²）→ S2/S3 可选对称双时相交互（`B` 无；`L` 局部残差；`E`/`H` 再加压缩 KV 检索或 Lorentz 平行移动聚合）→ 四层 MCCD-GP 内容/差分分解与门控差异传播 → 四尺度 `[M;D]` 融合（`DualStreamFusion`）→ DCR 解码器与共享分类头。`--rank-weight 0.05` 是选项 `B_R/E_R/H_R` 使用的训练期同图难例排序目标，不是独立模型臂，不增加推理参数。

**状态（2026-12-24）**：Run7 的模型、数据变换、训练入口及 `train_scripts/CASA-DualStream/Run7/` 脚本已完成实现，并通过本地校验：`models/test_CASA.py`、`models/test_data_pipeline.py`、`tools/tests`（18 项）、`Run7/validate.py`，以及独立临时目录下的 `Run7/prepare.py --fold-device cpu --allow-synthetic-data`（27 个 runtime 文件、8 个 smoke 任务、B/L/E/H 折叠一致性通过；`real_data_checked=false`，合成数据只用于本地 CPU 接线）。**尚未上传服务器、未使用真实数据做 CUDA 预检、未启动正式训练，暂无 Run7 正式指标或实测 GFLOPs**；不能把合成预检当成服务器预检。Run6 runtime（`e185190`）与 Run6 结果保持冻结归档，不与本轮混用。方案见 [Run7 方案](../docs/temporary/CASA-DualStream/Run7/DualStream_Run7_固定阈值F1优化与两库训练方案.md)，运行脚本见 [Run7 README](../train_scripts/CASA-DualStream/Run7/README.md)，最近正式归档结果见根 [README](../README.md) 与 Run6 文档。

## 四臂与参数

| 臂 | 结构 | 训练参数 | 部署参数 | 角色 |
|---|---|---:|---:|---|
| `B` | Run3 `WO_ATTN` 风格：MCCD-GP + DCR，无时序交互 | 1,988,943 | 1,951,364 | 对照基线 |
| `L` | B + S2/S3 对称局部双时相残差交互 | 2,052,687 | 2,014,980 | 检验编码阶段局部交互 |
| `E` | L + 欧氏压缩 KV 分组检索聚合 | 2,058,831 | 2,021,124 | 与 H 同参数，检验分组检索 |
| `H` | L + 同一注意力权重的三步 Lorentz 平行移动聚合 | 2,058,831 | 2,021,124 | 曲率 κ=1（单位负曲率）几何传递 |

- 参数在本地 CPU 实测核对：交互层相对 B 的训练/部署增量分别为 `L` 63,744/63,616、`E`/`H` 69,888/69,760。部署减少来自 `ConvBNSiLU` 折叠（移除 BN 参数）；交互卷积及 `w_m`/`w_ctx` 均保留，没有删除投影。
- 交互输出投影 `w_loc`（所有交互臂）及 `w_ctx`（E/H）零初始化，因此初始模型输出与 B 相同（no-op 对照）；`phi1`/`phi3` 和 `w_m` 按正常初始化。`validate.py` 检查非零输出投影时新输出与对照不同、被替换层梯度非零；这是对机制通路的守卫，不表示零初始模型在训练开始已有收益。
- 模型臂装配：`ARMS=("B","L","E","H")`，`ARM_INTERACTION_MODE={"B":None,"L":"local","E":"euclidean","H":"hyperbolic"}`；交互插入编码器 `features` 索引 6（S2）和 13（S3）；`DualStreamFusion` 四尺度 `[M;D]` 128→64；共享 1×1 头产生四尺度 logits，按输入分辨率双线性上采样。

## TemporalInteraction（S2/S3）

`model/temporal_interaction.py` 的 `TemporalInteraction(channels, mode)` 支持 `channels` 32（S2）或 96（S3），对称更新 `a'=a+r, b'=b-r`：

- 局部支路：`[f;g]=phi1([a;b])`，`m=(f+g)/2`，`d=f-g`，`plus=phi3([m;|d|;d])`，`minus=phi3([m;|d|;-d])`，`v=(plus-minus)/2`，局部残差 `r=w_loc(v)`。
- `L` 仅用局部残差；`E`/`H` 将 `n=w_m(m)`、`v` 和 `|v|` 按通道分为 4 组×8 维，键/值对 `n/d_k/|v|` 做 8×8 `adaptive_avg_pool2d` 压缩，得到每位置 64 个键/值槽。
- 查询/键使用 `bounded_norm_map(x)=2x/sqrt(4+||x||²)`（对末维空间坐标）拼接 `unit_last_dim(|v|)` 得到 16 维向量；logits 为查询-键点积乘 4，沿 64 个槽做 softmax，4 组共享同一权重 `alpha`。
- `E` 聚合压缩值 `d_k`；`H` 用同一 `alpha` 做三步 Lorentz 平行移动（`curvature=1`，矩阵形式，`curvature=0` 退化为 E），得到同形状聚合特征 `u`，再加 `r += w_ctx(u)`。两个聚合都是零初始化投影的残差，不改变原有解码器/输出头。
- `switch_to_deploy()` 只折叠 `phi1`/`phi3` 的 Conv+BN（严格 FP32、bias=True）；交互中无 ReLU/池化外的额外部署分支，也不删除未使用参数。

## MCCD-GP 与 DCR

- `model/dual_tar.py`：`mccd_terms` 计算 `m=(a+b)/2`、`d=a-b`、`p=|a|-|b|`、`C=sign(m)·ReLU(|m|-|d|/2)`、`R=m-C`；S2/S3 使用两个 32 通道组投影 `M=RMSNorm([W_C C; W_R R])`、`D_local=RMSNorm([W_d d; W_p p])`，S1/S4 使用普通均值/差分投影；各尺度 64 通道。差异流自粗到细 `D_s ← RMSNorm(D_s + sigmoid(g_s)·DWConv3×3(Up(D_{s+1})))`，深度卷积以恒等核初始化，门初值 sigmoid(·)=0.25/0.45/0.80。与 Run6 不同，本树无能量半径计算或 GHPA 双曲原型注意力。
- `model/str_dcr.py`、`model/str_reparam.py`：DCR 深度可分离重参数化分支 + 1×1，`switch_to_deploy()` 折叠 Conv+BN 并保持严格 FP32。本地 `validate.py` 四臂初始部署折叠最大差均为 `1.788e-7`（≤2e-4，二值差为 0）；本地合成 `prepare.py` 对 B/L/E/H 及其 `*_R` 任务折叠最大差均为 `2.980e-7`（二值差 0）。

## 训练、数据与评估入口

- 协议/种子：`PROTOCOL="casa_dualstream_run7_v1"`、`SEED=2334`、`SELECTION="val"`、`independent_test=true`、test 主阈值 0.5。正式运行前不得用未运行计划值替代指标；若未来改用 `--selection-split test`，必须标注“test 参与选模”。
- 四库数据配置 `run7_v1`：`LEVIR-CD-256`、`SYSU-CD-256`、`WHU-CD-256`、`CDD-CD-256`。裁剪参数：SYSU 前景点 0.25/zoom 0.40/原图 0.35；LEVIR 目标物体 0.25/0.30/0.45；WHU 前景点 0.20/0.25/0.55；CDD 前景点 0.15/0.25/0.60（target/zoom/original）；光度分支 shared 0.50 / independent 0.30 / none 0.20，含翻转、90°旋转、时相交换；分支计数/报告恢复由训练脚本维护。本轮 8 个计划任务只覆盖 LEVIR/SYSU（SYSU：B、B_R、E_R、H_R；LEVIR：B、L、E、H）。
- 训练配方：初始模型 MobileNetV2 从指定预训练权重加载；`max_steps` 为 LEVIR 40,182、SYSU 40,125、WHU 40,145、CDD 40,248；batch 32；AdamW（betas 0.9/0.99、eps 1e-8、weight decay 0.01，encoder 组按 `encoder_lr_mult` 缩放；SYSU/CDD 0.25，LEVIR/WHU 1.0）；base lr 5e-4，前 200 步 warmup 后 `(1-step/total)^0.9` 衰减；深监督权重 LEVIR/WHU `[1.5,1,1,0.5]`、SYSU/CDD `[1,1,1,1]`；EMA decay 0.997，200 步后更新，每轮完整 val 同时评估 online/EMA 并按 val F1@0.5 选优。主损失为加权四尺度 BCE+Dice；排序任务额外加 `rank_weight * ranking_loss`。
- `ranking_loss`：将 256×256 logits/target 划分为不重叠 8×8 块（32×32 格），每图最多取 16 个最低正块（覆盖率≥0.9）与 16 个最高负块（覆盖率≤0.1），对 `softplus(r_neg-r_pos)` 求平均；无有效正负对的图像贡献可微零。仅训练使用，无参数/推理开销。
- CLI：`models/train_CASA.py --help` 提供 `--arm {B,L,E,H}`、`--rank-weight`、`--data-root`、`--output-dir`、`--checkpoint-dir`、`--pretrained`、`--seed`、`--selection-split {test,val}` 等 Run7 参数；正式命令由 `Run7/run_one.py` 生成。每个 job 写 `run_manifest.json`、`arch.json`、`deploy_check.json`、`result.json`、`evaluation_manifest.json`（测试时含逐图 `per_image_cm.npz` 的 TP/FP/FN/FP/TN 等及部署字段），评估日志只取完整 `TEST RESULTS` 块。
- 入口函数：`build_module_config(arm, rank_weight=0.0)`；`training_losses(..., weights=None, rank_weight=0.0)` 返回 `(total, seg, rank)`；`make_optimizer(model, encoder_lr_mult=1.0)`；`evaluate_test_once(model, loader, device, ...)`；`verify_deployment(model, image)` 返回部署折叠报告；`ModelEMA` 与 `restore_resume_augmentation_counts` 保留训练恢复口径。

## 本地验证（2026-12-24）

```powershell
python models/test_CASA.py
python models/test_data_pipeline.py
python -m unittest discover -s tools/tests
$env:DUAL_ROOT = (Join-Path (Get-Location) '.tmp\run7_final_20261224_1752')
python train_scripts/CASA-DualStream/Run7/validate.py
python train_scripts/CASA-DualStream/Run7/prepare.py --fold-device cpu --allow-synthetic-data
```

- `test_CASA.py`：结构/参数、四臂初始化等价性（零输出投影）、E/H 公式与 κ=0 退化、no-op 与梯度、严格 FP32 折叠（≤5.97e-7）、EMA、排序损失、深监督、逐图指标与部署/manifest 字段；PASS。
- `test_data_pipeline.py`：run7_v1 四库配置、裁剪/光度互斥分支与报告恢复、逐图数据；PASS。
- `tools/tests`：指标/FLOPs 提取等 18 项通过。
- `Run7/validate.py`：四臂参数/协议/CLI/公式/kernel 守卫/初始折叠（1.788e-7）、pipeline dry-run 与旧 Run6 token 清理检查通过。
- `Run7/prepare.py --fold-device cpu --allow-synthetic-data`：独立目录生成 27 文件 runtime，8 个合成 smoke 任务通过（loss 6.5492–6.6561，rank 2.1397），B/L/E/H 折叠 2.980e-7，二值差 0；输出 `[READY-LOCAL-ONLY...]`、`real_data_checked=False`、`server_ready=False`。**这不是服务器真实数据/CUDA 预检，也不代表真实权重性能或 GFLOPs。**

Run6 的正式指标、参数、部署 GFLOPs 与归档路径仍以根 README 的 Run6 小节、[Run6 TXT 快照](../docs/temporary/CASA-DualStream/Run6/models_and_metrics_CASA-DualStream_Run6.txt) 与 `docs/experiment_metrics.xlsx` 为准；Run7 尚无正式结果，不修改指标表或 Run6 快照。
