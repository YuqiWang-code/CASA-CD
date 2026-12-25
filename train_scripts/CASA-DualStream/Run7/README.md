# CASA-DualStream / Run7

当前 `models/` 工作树与 `train_scripts/CASA-DualStream/Run7/` 对应固定阈值 F1 优化与两库训练方案（协议 `casa_dualstream_run7_v1`）：

- 方案文档：`docs/temporary/CASA-DualStream/Run7/DualStream_Run7_固定阈值F1优化与两库训练方案.md`（§2–§3 模型与互动结构；§4–§6 数据/训练/调度；§7–§8 基线、运行、正式结果与限制）。
- **状态（2026-12-26 归档）**：Run7 的模型、数据、训练入口与 Run7 脚本已完成实现、审核修订与本地复验（对齐卷积恒等初始化、部署折叠设备/dtype、S2/S3 交互保留 Conv+BN、逐交互阶段独立种子、`unit_last_dim` 零向量安全归一、正式任务完整性校验、val F1 配对与等 FP 误检/深部漏检诊断、pipeline 显存调度和结果归档次序）。本地 `test_CASA.py`、`test_data_pipeline.py`、`tools/tests`（18 项）、`validate.py` 及独立目录 `prepare.py --fold-device cpu --allow-synthetic-data` 均通过。2026-12-25 04:42（UTC+8）上传 27 文件 runtime（base commit `a5b6e15`）并通过真实数据 CUDA 预检（`server_ready=true`、`real_data_checked=true`、`fold_device=cuda`，仅物理 GPU1）；04:45:49 启动正式队列，19:46:08 8/8 完成归档（`failed=[]`，墙钟 15h00m19s）。正式 test F1（LEVIR / SYSU）：`B` 90.91 / 81.84、`L` 91.01 / —、`E` 91.05 / —、`H` 91.04 / —、`B_R` — / 82.25、`E_R` — / 83.29、`H_R` — / 82.73；实测部署 GFLOPs（CPU fvcore 支持算子口径）`B/L/E/H` 0.9423/1.0189/1.0301/1.0386。结果与限制见下文及根 README；Run6 正式结果与冻结 runtime（`e185190`）继续归档保留，不与本轮混用。
- 选模与测试：seed 2334、`selection_split=val`、`independent_test=true`；online 与 EMA 双轨按完整 val split 选模；test 固定主阈值 0.5，正式指标只从完整 `TEST RESULTS` 块取。若未来改用 `--selection-split test`，必须标注“test 参与选模”，不能称独立盲测。
- 所有正式实验只使用获授权服务器物理 GPU1（计划三槽）；2026-12-25 04:42 已按授权上传 27 文件 runtime、通过真实数据 CUDA 预检（仅 GPU1）并于 04:45 启动正式队列，19:46:08 全部 8 个计划任务完成（`DUAL_SLOTS=3` 是槽位上界，实际并发受 `HEADROOM=1024 MiB` 显存预算约束）。

## 模型臂

四个模型臂共享 MobileNetV2 四尺度编码器（输入两期拼接 6 通道，取 24/32/96/320 通道、64²/32²/16²/8² 特征）、MCCD-GP（`models/model/dual_tar.py`）、`DualStreamFusion` 与 DCR；分类头产生四尺度深监督 logits。B 与 L/E/H 的区别仅在编码器 `features[6]`（S2）与 `features[13]`（S3）之后是否插入时序交互；排序损失 `--rank-weight 0.05` 是独立训练目标开关，不增加任何推理参数。

| 模型臂 | 结构 | 训练参数 | 部署参数 | 说明 |
|---|---|---:|---:|---|
| `B` | MCCD-GP + `DualStreamFusion` + DCR，无时序交互 | 1,988,943 | 1,951,364 | 对照基线（Run3 `WO_ATTN` 风格） |
| `L` | B + S2/S3 对称局部双时相残差交互 | 2,052,687 | 2,015,108 | `w_loc` 零初值，输出可解释为对称残差 |
| `E` | L + 欧氏压缩 KV 分组检索聚合 | 2,058,831 | 2,021,252 | 8×8 池化 KV、4 组 ×8 维，各组独立 softmax 注意力 |
| `H` | L + 同一注意力权重的三步 Lorentz 负曲率平行移动 | 2,058,831 | 2,021,252 | κ=1（单位负曲率）；与 E 同参数，仅几何聚合不同 |

参数在本地 CPU 实测核对：相对 B，`L` 训练/部署增量均为 63,744，`E`/`H` 增量均为 69,888。部署参数少于训练参数 37,579 来自 DCR 的 BN 折叠；S2/S3 交互保留 `ConvBNSiLU` 的 Conv+BN（不做交互层 BN 折叠，以保证一步更新后部署折叠仍 ≤2e-4），交互卷积、`w_m`、`w_loc`、`w_ctx` 均保留，**E/H 不使用独立 Q/K/V 投影**：查询、键、值由 `phi1`/`phi3` 输出与分组压缩直接得到。

TemporalInteraction（`models/model/temporal_interaction.py`）对称更新 `a'=a+r, b'=b-r`：

- `phi1: [a;b]→[f;g]`（C→32，1×1）；`phi3: [m;|d|;±d]→plus/minus`（3×3）；`m=(f+g)/2`、`d=f-g`，局部残差 `v=(phi3(m,|d|,d)−phi3(m,|d|,−d))/2`，`r=w_loc(v)`。L 只使用局部残差。
- E/H 另用 `n=w_m(m)`、`v`、`|v|` 按通道分组为 4 组×8 维，做 8×8 `adaptive_avg_pool2d` 得到每位置 64 个压缩 KV 槽；查询/键由 `bounded_norm_map(x)=2x/sqrt(4+‖x‖²)`（末维 8 维空间坐标）与 `unit_last_dim(|v|)` 拼接成 16 维；`logits = einsum("bngd,bkgd->bgnk", q, k) * 4.0`，每组在 64 槽维独立 `softmax` 得 `alpha`。`w_m` 与 `w_ctx` 语义上是共享卷积参数，但各组独立计算 q/k 与注意力分布，不把同一 `alpha` 复制给四组；`unit_last_dim` 使用 `F.normalize(..., p=2, dim=-1, eps=1e-5)`，零输入安全且保持有限梯度。`E` 聚合压缩值 `d_k`；`H` 用同一 `alpha` 做三步单位负曲率（κ=1）Lorentz 平行移动聚合；`r += w_ctx(u)`。
- 输出投影 `w_loc`（所有交互臂）与 `w_ctx`（E/H）零初始化，因此初始输出与 B 相同（no-op 对照）；`phi1`/`phi3`、`w_m` 正常初始化，交互阶段按 `interaction_seed` 加阶段偏移独立初始化并保持跨臂共享参数配对。本地 `validate.py` 检查对齐卷积恒等核、零向量归一化、打开输出投影后的输出与对照不同、被替换层梯度非零；`prepare.py` 用真实 bypass 路径验证交互贡献。折叠时 **S2/S3 交互层保留 Conv+BN、不合并 `phi1`/`phi3`**，仅 DCR 可折叠层合并，严格 FP32；初始折叠最大差 2.384e-7，一步更新后最大差 3.576e-7（均 ≤2e-4，二值差 0）；交互层注册在 `interactions.` 下，优化器按名称只对 `encoder.` 前缀应用 `encoder_lr_mult`。

## 计划任务与顺序

`config.py` 定义 8 个计划任务（顺序即 priority）与 7 个 job label（B/L/E/H 及 `*_R` 后缀变量）；`*_R` 只添加 `rank_weight=0.05` 的排序损失：

| 顺序 | job label | 模型臂 | rank_weight | 数据集 |
|---:|---|---|---:|---|
| 01 | `B` | B | 0.0 | SYSU-CD-256 |
| 02 | `B_R` | B | 0.05 | SYSU-CD-256 |
| 03 | `E_R` | E | 0.05 | SYSU-CD-256 |
| 04 | `B` | B | 0.0 | LEVIR-CD-256 |
| 05 | `L` | L | 0.0 | LEVIR-CD-256 |
| 06 | `E` | E | 0.0 | LEVIR-CD-256 |
| 07 | `H` | H | 0.0 | LEVIR-CD-256 |
| 08 | `H_R` | H | 0.05 | SYSU-CD-256 |

本轮 8 个计划任务只覆盖 LEVIR/SYSU；模型/数据配置已支持 WHU/CDD，但尚无这两库的 Run7 正式训练授权或结果。`config.py` 的显存预算/预留：`B/B_R/L` 10,500 MiB、`E/E_R/H/H_R` 11,000 MiB，`HEADROOM=1024 MiB`；GPU1 32,607 MiB 下预算为 31,583 MiB，因此三个 10,500 MiB 任务可占三槽，但含任一 E/H 的三任务至少 32,000 MiB 超预算（任何含 E/H 的组合最多 2 并发）。`pipeline.py --dry-run` 的粗略时长估算按 `SLOTS=3` 排程，不代替 `fit()` 的显存预算判断。

## 数据与优化设置

`train_CASA.py` 的数据协议覆盖四库（`LEVIR-CD-256`、`SYSU-CD-256`、`WHU-CD-256`、`CDD-CD-256`）；增强配置版本为 `run7_v1`，参数由 `models/dataset/casa_transforms.py` 定义（缩放/旋转/裁剪/颜色、前景点/目标物体裁剪互斥分支与拍照分支等），训练脚本维护分支计数、报告恢复和校验。

| 数据集 | max_steps | encoder_lr_mult | 深监督权重 |
|---|---:|---:|---|
| LEVIR-CD-256 | 40,182 | 1.0 | [1.5, 1.0, 1.0, 0.5] |
| SYSU-CD-256 | 40,125 | 0.25 | [1.0, 1.0, 1.0, 1.0] |
| WHU-CD-256 | 40,145 | 1.0 | [1.5, 1.0, 1.0, 0.5] |
| CDD-CD-256 | 40,248 | 0.25 | [1.0, 1.0, 1.0, 1.0] |

训练配方：batch 32、AdamW（betas 0.9/0.99、eps 1e-8、weight decay 0.01，encoder 组按 `encoder_lr_mult` 缩放）、base lr 5e-4；前 200 步 warmup 后按 `(1 − step/total)^0.9` 衰减。主损失为加权四尺度 BCE + Dice（Dice 实现见 `train_CASA.py`）；`*_R` 额外加 `0.05 * ranking_loss(outputs[0], target)`。排序损失按不重叠 8×8 像素块池化 256×256 logits/target（32×32 网格），每图最多选 16 个最低正块（目标覆盖率≥0.9）与 16 个最高负块（覆盖率≤0.1），对 `softplus(r_neg − r_pos)` 求平均；无有效正负块对时为可微零，不增加模型参数或推理开销。

EMA 衰减 0.997、步数≥200 更新；每轮在完整 val split、固定阈值 0.5 上同时评估 online 与 EMA 并各自记录最佳 epoch/val F1；resume 恢复优化器/EMA/计数/诊断并校验。正式部署前 `switch_to_deploy()` 折叠可折叠层，以严格 FP32 最大差≤2e-4、二值预测差=0 验收。

## Run7 脚本

| 文件 | 作用 |
|---|---|
| `config.py` | 唯一配置源：协议、8 任务顺序、7 job labels、参数预算、四库步数/LR/深监督、`DUAL_SLOTS=3`、GPU1、`FORECAST_HOURS` |
| `run_one.py` | 单任务启动器：固定 `CUDA_VISIBLE_DEVICES`，以 `--arm <model_arm> --rank-weight <w>` 执行 `models/train_CASA.py`；不依赖默认阈值隐式行为 |
| `validate.py` | 本地审计：协议/配置/CLI/公式/四臂参数/逐阶段种子配对/对齐卷积恒等核/零向量归一化/零初值 no-op/打开输出投影后差异与梯度/初始与一步更新后部署折叠≤2e-4/EMA/排序与深监督损失/逐图指标/pipeline dry-run 与显存调度回归/旧 Run6 token 与 CLI 选项清理 |
| `prepare.py` | 预检器：staged runtime 逐文件 SHA-256 核对、8 任务 smoke（先做一步更新后再次折叠，验证 `phi1`/`phi3`/`w_m` 梯度、比较更新后部署误差及真实 bypass）、7 个 job label×两库折叠、逐图 `per_image_cm.npz`/`evaluation_manifest.json`/`validation_diagnostics.json`、readiness/scheduling；本地 CPU 合成需 `--allow-synthetic-data`，真实数据+CUDA 且 `runtime_prepared` 才允许 `server_ready` |
| `pipeline.py` | GPU1 调度：校验 readiness、按 priority/free memory budget/headroom 从 8 任务选就绪任务、写 `placement.json`/`pipeline_status.json`，支持 `--dry-run`/`--resume`、SIGTERM |
| `bootstrap.py` | 本地打包已冻结 `runtime/`、bundle 与逐文件 SHA-256 manifest 并上传服务器；已有 readiness 时不覆盖冻结 runtime（仅授权后使用） |
| `collect_results.py` | 下载产物、校验 8 任务完整性/部署/逐图证据、生成 comparison、增量 Excel 与 Run7 TXT 快照；默认要求全部任务完整后才归档 |
| `compare.py` | 读取本地 `result.json`/manifest 生成 `comparison.md`/`comparison.json`：11 项计划配对差（SYSU 5 组 + LEVIR 6 组，含 `B_R−B`、`L−B`、`E−L`、`H−L`、`H_R−B_R`、`E_R−B_R` 等，按 `PAIRS` 顺序），同时输出 test F1 与 val F1(`best_selection_f1`)/ΔVal F1；校验协议、steps/batch/encoder_lr_mult/深监督/rank_weight、逐图/部署/manifest/诊断字段 |
| `environment.sh` / `environment_probe.py` | 服务器环境激活/探测脚本；2026-12-25 已按授权用于真实数据 CUDA 预检与训练队列环境 |

## 本地验证结果（2026-12-25）

```powershell
python models/test_CASA.py
python models/test_data_pipeline.py
python -m unittest discover -s tools/tests
$env:DUAL_ROOT = (Join-Path (Get-Location) '.tmp\run7_review_20261225')
python train_scripts/CASA-DualStream/Run7/validate.py
python train_scripts/CASA-DualStream/Run7/prepare.py --fold-device cpu --allow-synthetic-data
```

- `test_CASA.py`：`CASA-DualStream Run7 model tests PASS`；覆盖四臂参数/结构、对齐卷积恒等核、逐阶段种子、E/H 及 κ=0 退化、零向量安全归一化、零初始化 no-op 和打开投影后的输出差/梯度、严格 FP32 折叠（各臂最大 2.98e-7/3.58e-7/3.58e-7/2.38e-7，二值差 0）、EMA、ranking loss、深监督、逐图 TP/FP/FN 与 evaluation manifest。
- `test_data_pipeline.py`：PASS；覆盖 `run7_v1` 四库配置、互斥增强与报告恢复、数据读取。
- `tools/tests`：18 项通过（指标/FLOPs 解析工具）。
- `validate.py`：四臂参数 B/L/E/H = 1,988,943/1,951,364、2,052,687/2,015,108、2,058,831/2,021,252、2,058,831/2,021,252；初始部署折叠最大差均 2.384e-7，一步更新后最大差 3.576e-7（二值差 0）；pipeline 显存调度回归通过；`[VALIDATE] Run7 audit passed`。
- `prepare.py --fold-device cpu --allow-synthetic-data`：独立目录生成 27 文件 runtime，8 个合成 smoke 通过（更新后折叠 2.384e-7、二值差 0；各交互臂真实 bypass 输出差 0.5727–0.8067，B/B_R 为 0），7 个 job label×两库合成折叠最大差 `2.831e-7`、二值差 0；写出 `readiness.json` 标记 `[READY-LOCAL-ONLY(requires real data + CUDA smoke/fold)]`、`real_data_checked=false`、`server_ready=false`。该结果只验证本地接线/公式/脚本契约，不代表真实数据预检或正式训练。

## 服务器预检与正式训练结果（2026-12-25 完成并归档）

- 04:42（UTC+8）在物理 GPU1 执行 `source environment.sh && CUDA_VISIBLE_DEVICES=1 python prepare.py --fold-device cuda`（日志远端 `Run7/preflight_server.log`），`PREFLIGHT_EXIT=0`、`[READY-SERVER-READY]`：runtime 27 文件 SHA-256 通过；validate 初始折叠 1.788e-7、一步更新后折叠最大 3.576e-7（二值差 0）；CUDA smoke 8 任务更新后折叠最大 6.557e-7（二值差 0），真实数据交互臂 bypass 输出差 3.024e-3–5.050e-3；7 个 job label × 两库折叠最大 9.537e-7（二值差 0）；`server_ready=true`、`real_data_checked=true`、`fold_device=cuda`、`gpus=[1]`。
- 04:45 通过 `outputs/remote_cmds/launch_remote.py` 启动 `pipeline.py`，日志 `/home/yqwang/outputs/CASA-CD/CASA-DualStream/Run7/pipeline_stdout.log`。启动后 active 为 `B/SYSU-CD-256`、`B_R/SYSU-CD-256` 两任务并行（各预留 10,500 MiB；总显存预算 31,583 MiB、HEADROOM 1,024 MiB），GPU1 用量 18,709/32,607 MiB；GPU0 未触碰。后续任务由调度器按预算与 priority 启动，未重复启动或修改冻结 runtime。
- 2026-12-25 19:46:08（UTC+8）全部 8/8 完成（`pipeline_status.json` status=`complete`、active={}、`failed=[]`、`stopped=[]`；墙钟 15h00m19s，单任务 3.31–4.09h）。每任务日志恰有 1 个完整 `TEST RESULTS` 块，`exit_code=0`，`run_manifest.json`/`result.json`/`evaluation_manifest.json`/`deploy_check.json`/`per_image_cm.npz`/`validation_diagnostics.json` 齐全；正式 8 任务部署折叠最大差 4.17e-7–1.07e-6（≤2e-4，二值预测差 0）。104 个产物下载后 `compare.py` 校验 `complete=true`、`issues=[]`（`outputs/CASA-DualStream/Run7/comparison.md`/`comparison.json`），已增量写入 `docs/experiment_metrics.xlsx`（598 条数据行、145 行含 FLOPs；Run7 8 行）并生成 [Run7 TXT 快照](../../../docs/temporary/CASA-DualStream/Run7/models_and_metrics_CASA-DualStream_Run7.txt)（13 源码 + 598 指标行）。

| 任务（顺序） | 臂 | rank_weight | Test F1 (%) | Val F1 (%) | 最佳来源/epoch | 训练 / 部署参数 | 部署 GFLOPs |
|---|---|---:|---:|---:|---|---:|---:|
| SYSU `B` | B | 0 | 81.84 | 81.12 | EMA@11 | 1,988,943 / 1,951,364 | 0.9423 |
| SYSU `B_R` | B | 0.05 | 82.25 | 81.52 | online@7 | 1,988,943 / 1,951,364 | 0.9423 |
| SYSU `E_R` | E | 0.05 | 83.29 | 82.56 | online@29 | 2,058,831 / 2,021,252 | 1.0301 |
| LEVIR `B` | B | 0 | 90.91 | 91.21 | online@176 | 1,988,943 / 1,951,364 | 0.9423 |
| LEVIR `L` | L | 0 | 91.01 | 91.30 | online@157 | 2,052,687 / 2,015,108 | 1.0189 |
| LEVIR `E` | E | 0 | 91.05 | 91.40 | online@149 | 2,058,831 / 2,021,252 | 1.0301 |
| LEVIR `H` | H | 0 | 91.04 | 91.45 | EMA@114 | 2,058,831 / 2,021,252 | 1.0386 |
| SYSU `H_R` | H | 0.05 | 82.73 | 82.47 | online@43 | 2,058,831 / 2,021,252 | 1.0386 |

- 配对差（Test / Val，pp）：SYSU `B_R−B` +0.408/+0.398、`E_R−B_R` +1.040/+1.033、`H_R−E_R` −0.561/−0.081、`E_R−B` +1.447/+1.431、`H_R−B_R` +0.478/+0.952；LEVIR `L−B` +0.091/+0.092、`E−L` +0.047/+0.096、`H−E` −0.011/+0.058、`H−L` +0.036/+0.154、`E−B` +0.138/+0.188、`H−B` +0.127/+0.246。
- 结论与限制：LEVIR 四臂 90.91–91.05%（0.138 pp 极差）未达 92%，单 seed 不能支持稳健机制归因；SYSU `E_R` 83.29% 最高并达 83% 阶段目标，`H_R−E_R` test 低 0.561 pp 但 val 仅低 0.081 pp，`H_R` 等 FP 深部 FN（5.94M vs 6.24M）与 P@R80/P@R90/peak F1 略高，单 seed 不能判定两种聚合的稳定胜负；`*_R` 的 0.05 ranking loss 仅训练期、不增推理参数；部署 GFLOPs 为 CPU fvcore 支持算子口径（unsupported_count B/L/E/H=11/12/18/19），不是完整算术量或延迟。WHU/CDD 未做 Run7 端到端训练；完整六指标、full-val 诊断表见根 [README](../../../README.md) 的 Run7 小节与 `Run7/comparison.md`。Run6 归档与冻结 runtime `e185190` 保持不变。

## 目录与归档状态

- `models/` 当前工作树是 Run7（13 个 Python 源文件）；`models/model/layers/` 旧 Run6 GHPA 模块已从工作树移除，历史见 git 与 Run6 冻结 runtime。
- Run6 正式结果、Run6 runtime 与归档保持冻结，详见根 `README.md` Run6 小节、`docs/temporary/CASA-DualStream/Run6/`；Run6 10 组正式指标与 GFLOPs 不受本轮影响，仍以 Run6 TXT 快照与 xlsx 为准。
- 本地验证临时产物在 git 忽略的 `.tmp/`；2026-12-25 04:42 按用户授权上传 27 文件 runtime（base commit `a5b6e15`）至服务器 `/home/yqwang/outputs/CASA-CD/CASA-DualStream/Run7/runtime` 并通过真实数据 CUDA 预检（`readiness.json`：`server_ready=true`、`real_data_checked=true`、`fold_device=cuda`、`gpus=[1]`、`runtime_prepared=true`），04:45:49 启动 `pipeline.py` 正式训练队列；19:46:08 全部 8/8 完成归档（`pipeline_status.json` complete、`failed=[]`）。正式输出目录 `/home/yqwang/outputs/CASA-CD/CASA-DualStream/Run7/<JOB>/<DATASET>/`，权重 `/share_datasets/yqwang/checkpoints/CASA-CD/CASA-DualStream/Run7/<JOB>/<DATASET>/`，GFLOPs JSON 为 `Run7/analysis/flops/run7_deploy_flops.json`；本地已下载 104 产物、生成 `comparison.md`/`comparison.json`，并更新 `docs/experiment_metrics.xlsx` 与本轮 TXT 快照。Run7 runtime 已冻结、队列已完成，不要重复启动或原地修改；Run6 runtime `e185190` 与归档保持冻结。
