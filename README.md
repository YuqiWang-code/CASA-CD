# CASA-CD

普通 RGB 双时相影像的全监督遥感二值变化检测，在 LEVIR、SYSU、WHU、CDD 上比较精度与推理、可学习参数开销。**当前模型工作树为 CASA-DualStream / Run7**（协议 `casa_dualstream_run7_v1`：四臂 `B/L/E/H` 共享 MobileNetV2 编码器、MCCD-GP、DualStreamFusion 与 DCR；`L` 在编码器 S2/S3 加对称局部双时相交互，`E` 再加欧氏压缩 KV 分组检索聚合，`H` 以同一注意力权重做三步 Lorentz 负曲率平行移动；`--rank-weight 0.05` 为 `*_R` 任务的训练期难例排序目标，不增推理参数）。2026-12-24 完成 Run7 模型、数据、训练入口与 `train_scripts/CASA-DualStream/Run7/` 脚本的本地实现，2026-12-25 按审核意见修复并重新本地验证通过（`models/test_CASA.py`、`models/test_data_pipeline.py`、`tools/tests` 18 项、`Run7/validate.py`、独立目录 `Run7/prepare.py --fold-device cpu --allow-synthetic-data` 均通过；四臂训练/部署参数 1,988,943–2,058,831 / 1,951,364–2,021,252，初始折叠最大差 2.384e-7，一步更新后折叠最大差 3.576e-7，合成预检折叠最大差 2.831e-7）；2026-12-25 04:42（UTC+8）上传 27 文件 runtime 并通过真实数据 CUDA 预检（`server_ready=true`、`real_data_checked=true`、`fold_device=cuda`，仅物理 GPU1），04:45 启动正式训练队列，19:46:08 8/8 完成并归档（`failed=[]`，墙钟约 15h00m；seed 2334、val 选模、`independent_test=true`、test 主阈值 0.5）。正式 test F1（LEVIR / SYSU）：`B` 90.91 / 81.84、`L` 91.01 / —、`E` 91.05 / —、`H` 91.04 / —、`B_R` — / 82.25、`E_R` — / 83.29、`H_R` — / 82.73；LEVIR 四臂 90.91–91.05% 未达 92% 阶段目标，SYSU 最高 `E_R` 83.29% 达 83% 阶段目标。实测部署 GFLOPs（CPU `fvcore` 支持算子口径）：`B` 0.9423、`L` 1.0189、`E` 1.0301、`H` 1.0386**。方案见 [Run7 方案](docs/temporary/CASA-DualStream/Run7/DualStream_Run7_固定阈值F1优化与两库训练方案.md)、[Run7 README](train_scripts/CASA-DualStream/Run7/README.md) 与 [模型说明](models/README.md)；正式结果见下文 [Run7 小节](#当前模型工作树casa-dualstream--run7正式-8-组完成并归档)、[Run7 TXT 快照](docs/temporary/CASA-DualStream/Run7/models_and_metrics_CASA-DualStream_Run7.txt) 与 [指标表](docs/experiment_metrics.xlsx)。**上一轮完成并归档的主线为 Run6**（`casa_dualstream_run6_v1`：五臂 `WO_ATTN/R6_QNORM/R6_MATCH/R6_SCALE/ALL`；2026-12-23 物理 GPU1 三槽完成 seed 2334 的 10/10 正式训练，LEVIR F1 90.78%–90.99%、SYSU 81.53%–81.75%，SYSU 注意力臂均未超过 `WO_ATTN`，两库未达阶段目标；完整结果见下文 [Run6 小节](#上一轮完成并归档主线casa-dualstream--run6正式-10-组完成并归档)、[Run6 方案](docs/temporary/CASA-DualStream/Run6/DualStream_Run6_GHPA优化与两库训练方案.md)、[Run6 TXT 快照](docs/temporary/CASA-DualStream/Run6/models_and_metrics_CASA-DualStream_Run6.txt) 与 [指标表](docs/experiment_metrics.xlsx)）。**再上一轮归档为 Run5**（8/8，LEVIR 90.76%–90.98%、SYSU 最高 82.38%）；**更早 Run4**（8/8）；更早 Run3、Run2、Run1、Run7/MinorGoal、CASA-STRAC / CurvedTriOp 等均为历史归档。

CASA-STRAC / Run1（`casa_strac_run1_v1`）已按用户决定停训：SYSU 上没有任何机制门通过、注意力相对 REFINE ≈ 0、引导式原型分配没有可测收益；结果见 [Run1 结果快照](docs/temporary/CASA-STRAC_Run1_results/)，其 `train_scripts/`、`tools/` 目录仅作归档，不能对当前 `models/` 直接运行（模型需从 `392f2db` 取回）。

## 项目定位与研究原则

- 面向 211 高校硕士小论文：先证明模块有效、机制连贯、收益可归因，再争取领先指标。F1 努力目标 LEVIR ≥ 92、SYSU ≥ 84、WHU ≥ 95、CDD ≥ 97.5（研究目标，不是已核实 SOTA 界限）。
- 贡献聚焦"保持完整 Q、只压缩 KV"的两条线：双曲压缩 QKV 与普通变化感知上下文压缩 QKV。参数目标 ≤ 5M，当前部署约 2M；较少参数不等于更快推理。
- 结构须对应可验证问题，避免无关组件、特殊激活与额外几何运算堆叠；不把损失、剪枝、量化包装成创新。改动前核对日志与冻结源码，改动后用真实数据短训检查。
- 同轮各组共用骨干、增强、优化、预算与选模规则，专用监督单独记录。选模口径由 `--selection-split` 决定：test 选模的结果必须标注"test 参与选模"，不得称独立盲测；跨轮比较只用同轮配对差。
- 正式指标只取完整 `TEST RESULTS` 区块，主阈值 0.5，次指标阈值在 val 校准；部署检查 `strict_fp32_fold_v1`（首级最大差 ≤ 2e-4，记录二值差）。

## 项目导航

| 内容 | 位置 |
|---|---|
| 当前模型 / 训练 / 测试 | [models/](models/)，入口 `model/casa_net.py` 与 `train_CASA.py`（当前 Run7 工作树；2026-12-25 正式 8 组完成并归档；见 [models/README.md](models/README.md)、[Run7 方案](docs/temporary/CASA-DualStream/Run7/DualStream_Run7_固定阈值F1优化与两库训练方案.md) 与 [Run7 README](train_scripts/CASA-DualStream/Run7/README.md)；最近上一轮归档为 [Run6 README](train_scripts/CASA-DualStream/Run6/README.md)） |
| 各轮实验矩阵与调度 | [train_scripts/CASA-DualStream/Run7/](train_scripts/CASA-DualStream/Run7/)（当前 8/8 完成并归档）、[train_scripts/CASA-DualStream/Run6/](train_scripts/CASA-DualStream/Run6/)（上一轮完成归档）、[train_scripts/CASA-DualStream/Run5/](train_scripts/CASA-DualStream/Run5/)（再上一轮归档）、[train_scripts/CASA-DualStream/Run4/](train_scripts/CASA-DualStream/Run4/)（更早归档）、[train_scripts/CASA-DualStream/Run3/](train_scripts/CASA-DualStream/Run3/)、[train_scripts/CASA-DualStream/Run2/](train_scripts/CASA-DualStream/Run2/)、[train_scripts/CASA-DualStream/Run1/](train_scripts/CASA-DualStream/Run1/)（历史归档）、[train_scripts/CASA-MinorGoal/](train_scripts/CASA-MinorGoal/)、[train_scripts/CASA-Pyramid/](train_scripts/CASA-Pyramid/) 下的 `RunN/` |
| 服务器与环境 | [.codex/STATE.md](.codex/STATE.md)、[.codex/SERVER.md](.codex/SERVER.md)、`.codex/status.py` |
| 指标、曲线、冻结源码 | `outputs/<tag>/<Run>/`，[指标表](docs/experiment_metrics.xlsx)、[TXT 快照](docs/temporary/) |
| 下载 / 汇表 / 导出工具 | [tools/](tools/) |
| MoE 探索线 | [models_MoE/](models_MoE/)、[README_MoE.md](models_MoE/README_MoE.md) |

代码仓库 [YuqiWang-code/CASA-CD](https://github.com/YuqiWang-code/CASA-CD)，训练服务器 RSML-3。工作约定见 [AGENTS.md](AGENTS.md)。

## 当前模型工作树：CASA-DualStream / Run7（正式 8 组完成并归档）

- **状态与归档（2026-12-26）**：2026-12-24 按 [Run7 方案](docs/temporary/CASA-DualStream/Run7/DualStream_Run7_固定阈值F1优化与两库训练方案.md) 完成 `models/`、数据变换与 `train_scripts/CASA-DualStream/Run7/` 脚本的本地实现；2026-12-25 按审核意见修正对齐卷积初始化、部署折叠设备/dtype、S2/S3 交互保留 Conv+BN、每阶段独立初始化种子、`unit_last_dim` 零向量安全归一、正式任务完整性校验、val 配对与等 FP 误检/深层漏检诊断、pipeline 显存调度和结果归档次序。本地复验通过 `models/test_CASA.py`、`models/test_data_pipeline.py`、`tools/tests`（18 项）、`Run7/validate.py`（含流水线显存调度回归）及独立目录 `Run7/prepare.py --fold-device cpu --allow-synthetic-data`。2026-12-25 04:42（UTC+8）上传 27 文件冻结 runtime（base commit `a5b6e15`）并通过真实数据 CUDA 预检（`server_ready=true`、`real_data_checked=true`、`fold_device=cuda`，仅物理 GPU1）；04:45:49 启动正式队列，19:46:08 完成（`pipeline_status.json`: `complete`、8 completed、`failed=[]`、`stopped=[]`、`active={}`，墙钟 15h00m19s，单任务 3.31–4.09h）。每任务日志恰有 1 个完整 `TEST RESULTS` 块、`exit_code=0`，`result.json`/`run_manifest.json`/`evaluation_manifest.json`/`deploy_check.json`/`per_image_cm.npz`/`validation_diagnostics.json` 齐全；8 任务正式部署折叠最大差 4.17e-7–1.07e-6（≤2e-4，二值预测差 0）。104 个产物下载后 `compare.py` 校验 `complete=true`、`issues=[]`，Run7 8 行已写入 `docs/experiment_metrics.xlsx`（598 条数据行、145 行含 FLOPs）和 [Run7 TXT 快照](docs/temporary/CASA-DualStream/Run7/models_and_metrics_CASA-DualStream_Run7.txt)（13 个源码文件 + 598 指标行），本地与服务器 GFLOPs JSON 为 `Run7/analysis/flops/run7_deploy_flops.json`。队列已完成，不要重复启动；Run7 runtime 冻结，不原地修改；Run6 runtime `e185190` 与归档保持冻结。
- **结构**：`B` 为 MobileNetV2 四尺度特征 → MCCD-GP（4 层、门控粗到细差异传播，无双曲注意力/能量半径）→ `DualStreamFusion` → DCR；`L` 在编码器 S2/S3 之后增加对称局部双时相交互（`phi1`/`phi3` 与零初始化 `w_loc`）；`E` 在此基础上增加按 4 组×8 维池化为 8×8 KV 的完整查询分组检索；`H` 与 `E` 共享同一注意力权重，仅将值聚合换为三步 κ=1 Lorentz 负曲率平行移动；`E/H` 使用零初始化 `w_ctx` 残差。`*_R` 只增加 `0.05 × ranking_loss`（8×8 像素块难例排序，不改推理图/参数）；`E/H` 不做独立 Q/K/V 投影，各组独立 softmax，S2/S3 交互保留 Conv+BN。
- **四臂训练/部署参数与实测 GFLOPs**：

  | 臂 | 训练 / 部署参数 | 相对 `B` 增量 | 部署 GFLOPs | unsupported_count |
  |---|---:|---:|---:|---:|
  | `B` | 1,988,943 / 1,951,364 | — | 0.9423 | 11 |
  | `L` | 2,052,687 / 2,015,108 | +63,744 / +63,744 | 1.0189 | 12 |
  | `E` | 2,058,831 / 2,021,252 | +69,888 / +69,888 | 1.0301 | 18 |
  | `H` | 2,058,831 / 2,021,252 | +69,888 / +69,888 | 1.0386 | 19 |

  部署比训练少 37,579 参数（DCR 的 BN 折叠）；S2/S3 交互保留 Conv+BN（不折叠，以保证一步更新后折叠仍 ≤2e-4），交互卷积与 `w_m/w_loc/w_ctx` 均保留。GFLOPs 为 CPU `fvcore 0.1.5.post20221221` 对部署模型、FP32、batch=1、两期各 `1×3×256×256` 的支持算子统计（返回值已是 GFLOPs，不再除 1e9；unsupported 算子按臂不同，只作诊断/成本参考，不等同完整算术量或推理延迟）。
- **数据与训练配置**：Run7 `run7_v1` 覆盖 LEVIR/SYSU/WHU/CDD；本轮计划只含 LEVIR/SYSU 两库共 8 任务（SYSU：`B/B_R/E_R/H_R`；LEVIR：`B/L/E/H`，按 priority 顺序）。seed 2334、val 选模、`independent_test=true`、test 主阈值 0.5；AdamW（wd 0.01，lr 5e-4，warmup 200，poly 0.9）、深监督权重 LEVIR/WHU `[1.5,1,1,0.5]`、SYSU/CDD `[1,1,1,1]`、encoder 学习率倍率 SYSU/CDD 0.25、LEVIR/WHU 1.0；batch 32、num_workers 1，EMA decay 0.997（200 步起），online/EMA 双轨按完整 val F1@0.5 选模；排程 `DUAL_SLOTS=3` 为槽位上限、GPU1 显存预算 31,583 MiB、`HEADROOM=1024 MiB`，含 `E/H` 的三任务组合超预算，实际最多 2 并发。
- **本地/预检验证**：本地 `test_CASA.py`（覆盖四臂参数/结构、恒等核、E/H 公式及 κ=0 退化、零向量归一化、no-op/梯度、meta 设备折叠、初始/更新后严格 FP32 折叠、EMA、排序损失、深监督、逐图指标、部署/manifest 字段）PASS；`test_data_pipeline.py` PASS；`tools/tests` 18 项 OK；`Run7/validate.py` 通过（含 `audit_pipeline_memory_regression` 与旧 Run6 token/CLI 清理）；独立目录合成 `prepare.py --fold-device cpu --allow-synthetic-data` 生成 27 runtime 文件、8 个 smoke 与 7 job label×两库折叠通过，明确输出 `real_data_checked=False`、`server_ready=False`，不能当作真实数据/CUDA 预检。服务器真实数据 CUDA 预检（04:42）8 个 smoke、7 job label×两库折叠、真实 bypass 差 3.024e-3–5.050e-3 均通过；正式 8 任务部署折叠最大差：LEVIR `B` 7.7486e-7、`L` 1.0729e-6、`E` 8.3447e-7、`H` 1.0431e-6，SYSU `B` 4.1723e-7、`B_R` 4.7684e-7、`E_R` 5.3644e-7、`H_R` 4.7684e-7，二值预测差均为 0。
- **正式 test 结果**（`seed=2334`、`selection_split=val`、`independent_test=true`、test 主阈值 0.5；每任务完整 `TEST RESULTS` 块）：

  | 数据集 | 臂 | rank_weight | Test F1 (%) | Val F1 (%) | 选模来源/最佳 epoch | 训练 / 部署参数 | 部署 GFLOPs |
  |---|---|---:|---:|---:|---|---:|---:|
  | LEVIR | `B` | 0 | 90.91 | 91.21 | online@176 | 1,988,943 / 1,951,364 | 0.9423 |
  | LEVIR | `L` | 0 | 91.01 | 91.30 | online@157 | 2,052,687 / 2,015,108 | 1.0189 |
  | LEVIR | `E` | 0 | 91.05 | 91.40 | online@149 | 2,058,831 / 2,021,252 | 1.0301 |
  | LEVIR | `H` | 0 | 91.04 | 91.45 | EMA@114 | 2,058,831 / 2,021,252 | 1.0386 |
  | SYSU | `B` | 0 | 81.84 | 81.12 | EMA@11 | 1,988,943 / 1,951,364 | 0.9423 |
  | SYSU | `B_R` | 0.05 | 82.25 | 81.52 | online@7 | 1,988,943 / 1,951,364 | 0.9423 |
  | SYSU | `E_R` | 0.05 | 83.29 | 82.56 | online@29 | 2,058,831 / 2,021,252 | 1.0301 |
  | SYSU | `H_R` | 0.05 | 82.73 | 82.47 | online@43 | 2,058,831 / 2,021,252 | 1.0386 |

  | 数据集 | 臂 | Recall (%) | Precision (%) | OA (%) | F1 (%) | IoU (%) | Kappa (%) |
  |---|---|---:|---:|---:|---:|---:|---:|
  | LEVIR | `B` | 89.93 | 91.92 | 99.08 | 90.91 | 83.34 | 90.43 |
  | LEVIR | `L` | 90.10 | 91.93 | 99.09 | 91.01 | 83.49 | 90.53 |
  | LEVIR | `E` | 89.85 | 92.29 | 99.10 | 91.05 | 83.57 | 90.58 |
  | LEVIR | `H` | 90.17 | 91.93 | 99.10 | 91.04 | 83.56 | 90.57 |
  | SYSU | `B` | 77.37 | 86.86 | 91.90 | 81.84 | 69.26 | 76.65 |
  | SYSU | `B_R` | 82.22 | 82.27 | 91.63 | 82.25 | 69.85 | 76.77 |
  | SYSU | `E_R` | 80.02 | 86.83 | 92.43 | 83.29 | 71.36 | 78.40 |
  | SYSU | `H_R` | 78.14 | 87.89 | 92.30 | 82.73 | 70.54 | 77.80 |

  完整数值见 [Run7 TXT 快照](docs/temporary/CASA-DualStream/Run7/models_and_metrics_CASA-DualStream_Run7.txt)、[指标表](docs/experiment_metrics.xlsx)、`outputs/CASA-DualStream/Run7/comparison.md` 与各任务 `result.json`。

- **同轮配对 F1 差（左 − 右，pp；Test / Val）**：

  | 对比 | LEVIR Test / Val | SYSU Test / Val |
  |---|---:|---:|
  | 同臂/基线对：`B_R − B` | — | +0.408 / +0.398 |
  | `E_R − B_R` | — | +1.040 / +1.033 |
  | `H_R − E_R` | — | −0.561 / −0.081 |
  | `E_R − B` | — | +1.447 / +1.431 |
  | `H_R − B_R` | — | +0.478 / +0.952 |
  | `L − B` | +0.091 / +0.092 | — |
  | `E − L` | +0.047 / +0.096 | — |
  | `H − E` | −0.011 / +0.058 | — |
  | `H − L` | +0.036 / +0.154 | — |
  | `E − B` | +0.138 / +0.188 | — |
  | `H − B` | +0.127 / +0.246 | — |

- **full-val 诊断（选模后，阈值固定 0.5；辅助定位，不参与选模）**：

  | 任务 | AP | P@R80 | P@R90 | peak F1 | fixed TP/FP/FN | deep interior FN | equal-FP deep FN | small miss | boundary / interior net TP |
  |---|---|---:|---:|---:|---:|---|---:|---:|---:|---|
  | LEVIR `B` | 0.9652 | 0.9722 | 0.9242 | 0.9121 | 2,542,271/216,075/273,997 | 10,762 | 10,762.000 | 0.1256 | 496,394 / 1,880,795 |
  | LEVIR `L` | 0.9678 | 0.9720 | 0.9257 | 0.9132 | 2,546,815/215,864/269,453 | 2,762 | 2,759.042 | 0.1260 | 495,571 / 1,891,493 |
  | LEVIR `E` | 0.9662 | 0.9729 | 0.9274 | 0.9141 | 2,551,363/215,427/264,905 | 2,873 | 2,872.000 | 0.1256 | 495,623 / 1,891,766 |
  | LEVIR `H` | 0.9695 | 0.9731 | 0.9282 | 0.9147 | 2,554,837/216,007/261,431 | 3,170 | 3,170.000 | 0.1231 | 496,525 / 1,894,542 |
  | SYSU `B` | 0.8962 | 0.8356 | 0.7241 | 0.8197 | 43,485,677/7,283,508/12,952,121 | 6,766,134 | 6,766,134.000 | 0.6204 | 1,677,360 / 40,833,849 |
  | SYSU `B_R` | 0.8919 | 0.8235 | 0.7230 | 0.8153 | 47,048,978/11,938,234/9,388,820 | 4,150,140 | 6,666,192.870 | 0.6122 | 1,744,220 / 44,061,769 |
  | SYSU `E_R` | 0.8947 | 0.8488 | 0.7304 | 0.8270 | 45,830,748/8,760,786/10,607,050 | 5,455,564 | 6,238,042.641 | 0.5694 | 1,802,055 / 42,877,938 |
  | SYSU `H_R` | 0.8917 | 0.8519 | 0.7425 | 0.8299 | 45,053,989/7,763,156/11,383,809 | 5,657,975 | 5,944,765.876 | 0.6064 | 1,771,958 / 42,258,893 |

  口径：`deep interior FN` 为固定 0.5 阈值、距变化边界>3px 的假阴性数；`equal-FP deep FN` 在等 FP 时按 B 基线 FP@0.5 插值（可非整数）；`small miss` 为小连通域完全漏检率（LEVIR）或大连通域内部漏检率（SYSU）；`boundary/interior net TP` 为相对基线 B 的净增 TP。数值用于理解各臂行为，单 seed 不据此宣称显著性。
- **结论与限制**：
  - **LEVIR：四臂仅 0.138 pp 极差，未达 92% 阶段目标。** `E` 91.05% / `H` 91.04% / `L` 91.01% 均高于 `B` 90.91%，但幅度 +0.09–0.14 pp；单 seed 下不能声称稳定机制收益。`L−B` 固定阈值深部 FN 10,762→2,762（边界净 TP −823、内部净 TP +10,698），说明局部交互主要改善内部变化召回，同时有小幅边界精度权衡；`E/H` 的 AP（0.9662/0.9695）和 peak F1 较 B/ L 更高但与相对基线差属同一量级，`H` 相对 `L` test +0.036、val +0.154，`E` 相对 `L` test +0.047、val +0.096。
  - **SYSU：`E_R` 83.29% 最高且达 83% 阶段目标。** `B_R` 82.25%（`B_R−B` +0.408 test/+0.398 val，为排序损失这一单因子对照）→ `E_R` 83.29%（`E_R−B_R` +1.040/+1.033，同时增加局部交互+欧氏检索）；`E_R−B` +1.447/+1.431；`H_R` 82.73%（`H_R−B_R` +0.478/+0.952）。`H_R−E_R` 的 test 差 −0.561 pp（val 差仅 −0.081 pp），但 `H_R` 在等 FP 深部 FN（5.94M vs 6.24M）、P@R80/P@R90 与 peak F1 上略高；`E_R` 有最低 `small miss`（0.5694）和最高边界净 TP（1,802,055）。单 seed 下不能把 test/val 的小差解释为稳定的欧氏/双曲胜负。
  - **代价与口径**：相对 B，`L` 训练/部署 +63,744 参数、部署 GFLOPs +0.0766（+8.13%）；`E/H` 各 +69,888 参数、GFLOPs +0.0877/+0.0963（+9.31%/+10.22%）；`E/H` 参数量相同，`H` 相对 `E` GFLOPs +0.0085（+0.83%，支持算子口径）。`*_R` 仅训练期 ranking loss，不增参数/图。所有结论仅 seed 2334、单 seed、val 选模、两库；无多 seed 方差或显著性检验，WHU/CDD 未做 Run7 端到端训练。GFLOPs 仅为 fvcore 支持算子口径，不能当实测延迟。
- **归档与路径**：本地 `outputs/CASA-DualStream/Run7/`（含 104 个下载产物、`comparison.md`/`comparison.json`、`analysis/flops/run7_deploy_flops.json`）；服务器 `/home/yqwang/outputs/CASA-CD/CASA-DualStream/Run7/`（runtime 27 文件、base `a5b6e15`，冻结），权重 `/share_datasets/yqwang/checkpoints/CASA-CD/CASA-DualStream/Run7/<JOB>/<DATASET>/`。指标表 `docs/experiment_metrics.xlsx`（598 条数据行、145 行含 FLOPs；Run7 8 行）、Run7 TXT 快照（13 源码 + 598 指标行）与本 README 已同步；Run6 runtime `e185190`、Run6 10 组结果及其快照保持冻结。

## 上一轮完成并归档主线：CASA-DualStream / Run6（正式 10 组完成并归档）

- **状态与运行**：2026-12-23 按[首轮审核意见](docs/temporary/CASA-DualStream/Run6/Run6_方案与代码审核意见.txt)与[复审意见](docs/temporary/CASA-DualStream/Run6/Run6_方案与代码复审意见.txt)完成代码、调度、工具与文档修订，本地通过 `models/test_CASA.py`、`models/test_data_pipeline.py`、`tools/tests`（18 项）、`Run6/validate.py` 与独立目录预检 `Run6/prepare.py --fold-device cpu --allow-synthetic-data`（合成数据只作本地 CPU 接线验证）。Run6 runtime（base commit `e185190`，28 文件，bundle 221,781 bytes）于 2026-12-23 02:34 上传并冻结；GPU1 被 xymao 外部任务占用期间由服务器 `wait_and_start.sh` 每 30 秒检查并排队。2026-12-23 05:13:50（UTC+8）真实数据 CUDA 预检通过（`readiness.json`: `passed=true`、`real_data_checked=true`、`server_ready=true`、`fold_device=cuda`、10 jobs；LEVIR train/val/test 7,120/1,024/2,048，SYSU 12,000/4,000/4,000），随即启动 `pipeline.py`（3 槽、仅物理 GPU1）。10/10 正式任务于 21:04:24 完成（墙钟 15h50m34s；逐任务约 3h35m–4h18m），每任务日志恰有 1 个完整 `TEST RESULTS` 块且 `exit_code=0`，逐图 `per_image_cm.npz`、`evaluation_manifest.json`、`run_manifest.json`、`deploy_check.json`、`result.json` 齐全。远端旧 runtime `e185190` 的 `compare.py` 曾错误要求 `run_manifest.json` 顶层 `protocol`（实际写在 `config` 内），导致 `pipeline_status.json` 将 10 个 `exit_code=0` 任务记为 `failed`；当前工作树的 compare 已修复该协议校验与配对百分点显示，用下载的正式产物重新校验得到 `complete=true`、`issues=[]`、10/10 complete。服务器冻结 runtime 未被修改，也未重复启动队列；GPU0 外部任务未触碰。
- **模型**：MobileNetV2 四尺度特征 → MCCD-GP（全部五臂保留）→ 可关闭的 GHPA-R6：`WO_ATTN` 关闭整条注意力与 guide；`R6_QNORM` 对内容/差分投影先 `unit()` 按通道归一化方向再乘有界可学习半径（`query_log_radius` 初值 0 即半径 1.0，clamp ±1.5；差分仍乘 MCCD 能量半径 `r_s`），无 β/b/w；`R6_MATCH` 加每尺度可学习逆温度 β=exp(clamp(raw, ±ln4)) 与中性偏移 b=2·tanh(raw/2)，softmax 读出为 `exp([b−β·c_g, 0])`；`R6_SCALE` 加每尺度证据权重 softmax w（初值 1/4），`E=Σ_s w_s·Up(e_s)`；`ALL` 与 `R6_SCALE` 参数逐项相同，仅训练损失增加 `0.1 L_ev`（四尺度 `e_s` 上采样后的 BCE，对 `scale_logits` 梯度为 0，不增推理参数/分支）。原型恢复 Run5 初始化语义：每尺度 8 组三原型共 96 个自由 16 维坐标，从 `N(0,1/16)` 抽样后逐原型归一到单位长度再自由学习，前向不归一化；17 路联合 softmax 读出，无旧外部证据校准链。训练沿用 Run5：AdamW、两库 EMA（decay 0.997、step 200 起，online/EMA 各自 `track_bests`）、val 选模、`independent_test=true`、test 主阈值 0.5、SYSU 前景点裁剪 / LEVIR 目标裁剪互斥增强、无测试参与选模；诊断在固定 val 批与同次前向的同一模型标签（online/EMA）下记录条件熵/P0/正负质量/内容质量、paired TP/FP/FN/TN 与翻转计数、逐图均值、证据均值及原型几何，训练 loss 与固定验证批来源分开；续训从 checkpoint 恢复计数并重建增强报告、截断未完成诊断文件尾部并去重。
- **预检与正式验证**：本地单测（模型、数据管线、工具 18 项）与 `validate.py`、合成接线预检全部通过；服务器真实数据 CUDA 预检十组通过。`validate.py` 五臂折叠最大差 2.384e-7（≤2e-4，二值差 0）；正式 test 部署折叠最大差 3.58e-7–1.13e-6（≤2e-4），二值预测差均为 0。正式 test 结果（`seed=2334`，`selection_split=val`，`independent_test=true`，主阈值 0.5；每任务一个完整 `TEST RESULTS` 块）：

  | 臂（`--arm`） | 注意力配置 | 训练 / 部署参数 | 部署 GFLOPs | LEVIR F1 (%) | SYSU F1 (%) |
  |---|---|---:|---:|---:|---:|
  | `ALL` | `R6_SCALE` + 训练期 `0.1 L_ev` | 1,993,124 / 1,955,480 | 0.9566 | 90.78 | 81.53 |
  | `R6_SCALE` | QNORM + β/b + 每尺度证据权重 w | 1,993,124 / 1,955,480 | 0.9566 | 90.90 | 81.70 |
  | `R6_MATCH` | QNORM + 每尺度 β/b | 1,993,120 / 1,955,476 | 0.9566 | **90.99** | 81.69 |
  | `R6_QNORM` | 查询方向归一化 + 有界半径 | 1,993,112 / 1,955,468 | 0.9566 | 90.79 | 81.69 |
  | `WO_ATTN` | 关闭整条注意力与 guide | 1,988,943 / 1,951,364 | 0.9423 | 90.79 | **81.75** |

  | 臂 | 数据集 | Recall (%) | Precision (%) | OA (%) | F1 (%) | IoU (%) | Kappa (%) |
  |---|---|---:|---:|---:|---:|---:|---:|
  | `ALL` | LEVIR-CD-256 | 89.91 | 91.66 | 99.07 | 90.78 | 83.11 | 90.29 |
  | `ALL` | SYSU-CD-256 | 80.02 | 83.10 | 91.45 | 81.53 | 68.82 | 75.97 |
  | `R6_SCALE` | LEVIR-CD-256 | 90.12 | 91.70 | 99.08 | 90.90 | 83.32 | 90.42 |
  | `R6_SCALE` | SYSU-CD-256 | 80.93 | 82.49 | 91.45 | 81.70 | 69.07 | 76.13 |
  | `R6_MATCH` | LEVIR-CD-256 | 90.27 | 91.71 | 99.09 | 90.99 | 83.46 | 90.51 |
  | `R6_MATCH` | SYSU-CD-256 | 80.45 | 82.97 | 91.50 | 81.69 | 69.05 | 76.16 |
  | `R6_QNORM` | LEVIR-CD-256 | 89.61 | 92.00 | 99.07 | 90.79 | 83.13 | 90.30 |
  | `R6_QNORM` | SYSU-CD-256 | 80.51 | 82.90 | 91.49 | 81.69 | 69.04 | 76.14 |
  | `WO_ATTN` | LEVIR-CD-256 | 89.95 | 91.65 | 99.07 | 90.79 | 83.14 | 90.30 |
  | `WO_ATTN` | SYSU-CD-256 | 76.92 | 87.24 | 91.90 | 81.75 | 69.14 | 76.58 |

  完整六指标见 [Run6 TXT 快照](docs/temporary/CASA-DualStream/Run6/models_and_metrics_CASA-DualStream_Run6.txt)、[指标表](docs/experiment_metrics.xlsx) 与各任务 `result.json`；同轮配对 F1 差见 `outputs/CASA-DualStream/Run6/comparison.md`。

- **同轮配对 F1 差值（左 − 右，pp）**：

  | 对比 | LEVIR-CD-256 | SYSU-CD-256 |
  |---|---:|---:|
  | `ALL − WO_ATTN` | −0.015 | −0.226 |
  | `ALL − R6_SCALE` | −0.124 | −0.176 |
  | `ALL − R6_QNORM` | −0.011 | −0.157 |
  | `R6_SCALE − WO_ATTN` | +0.110 | −0.050 |
  | `R6_SCALE − R6_MATCH` | −0.083 | +0.011 |
  | `R6_MATCH − R6_QNORM` | +0.197 | +0.007 |
  | `R6_QNORM − WO_ATTN` | −0.004 | −0.069 |

  选模来源与最佳 epoch：LEVIR `ALL` online(112)、`R6_SCALE` EMA(107)、`R6_MATCH` EMA(136)、`R6_QNORM` online(156)、`WO_ATTN` EMA(114)；SYSU `ALL` online(7)、`R6_SCALE` online(8)、`R6_MATCH` online(8)、`R6_QNORM` online(7)、`WO_ATTN` EMA(12)。`operating_point.json` 记录 val 上校准曲线，不参与选模（主表 test 阈值固定 0.5）。

- **GFLOPs 口径**：服务器 `casacd` 环境 `fvcore 0.1.5.post20221221` 的 `flop_count`，模型先 `switch_to_deploy()`，FP32、batch=1、两期各 `1×3×256×256`；CPU 支持算子口径，1 MAC = 1 FLOP，返回值已为 GFLOPs。`unsupported_count` `WO_ATTN/R6_QNORM/R6_MATCH/R6_SCALE/ALL` = 17/21/22/23/23；仅统计支持算子，不等于完整算术量或推理延迟，同值 0.9566 不表示支持算子集合相同。JSON 见 `outputs/CASA-DualStream/Run6/analysis/flops/run6_deploy_flops.json` 与服务器同路径；相对 `WO_ATTN`，其余四臂部署多 4,104 参数、GFLOPs 多 0.0143（支持算子口径）。
- **结论（单 seed 点估计；WHU/CDD 未做 Run6 端到端训练）**：
  - **LEVIR：五臂落在 0.208 pp 内，无法区分结构。** `R6_MATCH` 90.99% 最高、`R6_SCALE` 90.90%、`R6_QNORM` 和 `WO_ATTN` 均 90.79%、`ALL` 90.78%；最高仅比关闭注意力的 `WO_ATTN` 高 0.197 pp，单 seed 下不能据此声称注意力机制或 `L_ev` 有可辩护净收益，未达 91% 阶段目标。
  - **SYSU：本轮不支持注意力结构正收益。** `WO_ATTN` 81.75% 最高；`R6_SCALE` 81.70%（相对 `WO_ATTN` −0.050 pp）、`R6_MATCH` 81.69%（−0.062 pp）、`R6_QNORM` 81.69%（−0.069 pp）、`ALL` 81.53%（−0.226 pp）均低于 `WO_ATTN`。`WO_ATTN` Precision 87.24%、Recall 76.92%，注意力四臂 Precision 82.49–83.10%、Recall 80.02–80.93%：表现为更保守的阈值权衡，而不是 F1 净提升；未达 83% 阶段目标。
  - **配对与跨轮参考**：`ALL − R6_SCALE` 在两库分别为 −0.124/−0.176 pp；`R6_SCALE − WO_ATTN` 为 +0.110/−0.050 pp。相对上一轮 Run5（跨轮只作参考）：LEVIR Run6 最高 90.99% 与 Run5 最高 90.98% 基本持平；SYSU Run6 最高 81.75% 低于 Run5 `WO_ATTN` 82.38%（Run5 亦仅单 seed）。跨轮配方/实现与随机性不同，不能把差异归因于单一结构；单 seed 结果不支持显著性或稳定性结论。
  - **代价与口径**：`ALL` 与 `R6_SCALE` 参数相同（`L_ev` 仅在训练期额外约束，不增部署参数/推理分支）；注意力四臂相对 `WO_ATTN` 训练多 4,169–4,181、部署多 4,104–4,116 参数，部署 GFLOPs 多 0.0143（+1.52%，按 fvcore 支持算子口径，不作为实际延迟）。正式数值取自 10 任务各 1 个完整 `TEST RESULTS` 块，val 选模（`independent_test=true`），test 主阈值 0.5；两库均为单 seed，无多 seed 方差或显著性检验；WHU/CDD 未做 Run6 端到端训练；未做训练后原型几何/注意力权重/半径机制探针，机制诊断只作定位、不证明收益。
- **归档与路径**：完整结果在根 [Run6 TXT 快照](docs/temporary/CASA-DualStream/Run6/models_and_metrics_CASA-DualStream_Run6.txt)、[指标表](docs/experiment_metrics.xlsx)（当前全表 598 条数据行、145 行含 FLOPs，含 Run7 8 行；Run6 10 行）、[Run6 方案 §8](docs/temporary/CASA-DualStream/Run6/DualStream_Run6_GHPA优化与两库训练方案.md) 与 [Run6 README](train_scripts/CASA-DualStream/Run6/README.md)；本地 `outputs/CASA-DualStream/Run6/`，服务器 `/home/yqwang/outputs/CASA-CD/CASA-DualStream/Run6/`，权重 `/share_datasets/yqwang/checkpoints/CASA-CD/CASA-DualStream/Run6/`。历史设计与审核修订见 `docs/temporary/CASA-DualStream/Run6/`；Run5 runtime 保持冻结，未覆盖。
- **命名区分**：下方历史实验中的 CASA-MinorGoal `Run6` 是“边缘梯度落点”探针，与当前 CASA-DualStream / Run6 无关。

## 上一轮主线：CASA-DualStream / Run5（已完成，2026-12-22）

- 设计与实现边界见 [DualStream_Run5_GHPA与两库训练方案.md](docs/temporary/CASA-DualStream/Run5/DualStream_Run5_GHPA与两库训练方案.md)（§8 为正式结果与结论）；源码说明见 [models/README.md](models/README.md)，完整指标/模型快照归档为 [Run5 TXT 快照](docs/temporary/CASA-DualStream/Run5/models_and_metrics_CASA-DualStream_Run5.txt) 与 [docs/experiment_metrics.xlsx](docs/experiment_metrics.xlsx)。实验脚本与运行说明在 [train_scripts/CASA-DualStream/Run5/](train_scripts/CASA-DualStream/Run5/)。
- 模型：MobileNetV2 四尺度特征 → MCCD-GP 能量半径归一化门控残差传播（四臂均保留）→ 可关闭的双曲注意力：`WO_ATTN` 关闭整条注意力与 guide；`R4_SUP` 保留 Run4 GHPA-R4（稳定测地内容分数、等半径锚点、每尺度投影尺度/仿射、正负证据 `0.75e0+0.25(2δ−1)T`）；`TIED`/`ALL` 使用 Run5 17 路联合检索（8 组内容键 × 正/负差分原型 + 值为 0 的中性项，共享分母；四尺度证据等权上采样到主路径；`TIED` 正负原型共享每对半径，ALL 全部自由坐标）→ `DualStreamFusion` → DCR。四臂均无独立 evidence 分类监督、外部证据系数或校准链，仅注意力臂保留面积引导头 loss（`--guide-weight 0.1`）。
- 训练配方：全量官方 train（SYSU 12,000 张、LEVIR 7,120 张），batch 32、`drop_last=True`；请求 40,000 步并按整轮上限执行（LEVIR 40,182 步、SYSU 40,125 步）；AdamW `(0.9,0.99,eps=1e-8)`，基础 lr `5e-4`，200 步 warmup 后多项式衰减 `(1−step/total)^0.9`；`encoder_lr_mult` SYSU 0.25 / LEVIR 1.0；主干与注意力 Conv/Linear 权重衰减 0.01，其余注意力参数为 0；主损失为加权四尺度 `BCE + (1−soft Dice)`，注意力臂最高尺度拆分为 `0.8*B(z1,Y)+0.2*B(z0,Y)`，深监督权重 SYSU `[1,1,1,1]` / LEVIR `[1.5,1,1,0.5]`；两库默认 EMA（decay 0.997，step 200 起），每个 epoch 同时评估 online/EMA 并按 val F1@0.5 择优（同分保留 online 优先规则），`track_bests` 分别记录两轨最佳并随 checkpoint 保存/恢复。增强为 SYSU 前景点裁剪 0.25 / zoom 0.40 / 原图 0.35、LEVIR 目标物体裁剪 0.25 / zoom 0.30 / 原图 0.45，光度共享 0.50 / 独立 0.30 / 无 0.20（另翻转、90° 旋转、时相交换）；`--selection-split` 默认 `val`，test 主阈值固定 0.5。
- **预检与运行**：本地单测/`validate.py`/`prepare.py --fold-device cpu` 通过；本地 runtime（base commit `94a7cc2`，28 文件）于 2026-12-21 上传服务器；GPU1 被外部任务占用期间由 `wait_and_start.sh` 排队（18:18 启动）。2026-12-21 20:37:15 服务器 `prepare.py --fold-device cuda` 通过（四臂 smoke、guide/EMA 检查、折叠最大差 2.68e-7–2.98e-7、二值差 0），随即启动 `pipeline.py` 三槽队列（仅物理 GPU1；显存预留 `WO_ATTN` 10,000、`R4_SUP`/`TIED`/`ALL` 各 10,500 MiB）。2026-12-22 08:30:41 全部 8 组完成（`pipeline_status.json` status=`complete`、`failed=[]`，实际墙钟约 11h53m）。每任务日志恰好 1 个完整 `TEST RESULTS` 块；正式 test 折叠最大差 4.77e-7–1.37e-6（≤2e-4），二值预测差均为 0。
- 四臂、实测训练/部署参数、部署 GFLOPs 与正式 test F1（`seed=2334`，`selection_split=val`，`independent_test=true`，test 主阈值 0.5）：

  | 臂（`--arm`） | 注意力模式 | 训练 / 部署参数 | 部署 GFLOPs | LEVIR F1 | SYSU F1 |
  |---|---|---:|---:|---:|---:|
  | `ALL` | Run5 联合检索（17 路，完全自由原型） | 1,993,112 / 1,955,468 | 0.9566 | **90.98** | 81.93 |
  | `R4_SUP` | Run4 GHPA-R4 成对原型 | 1,993,124 / 1,955,480 | 0.9566 | 90.92 | 81.53 |
  | `TIED` | Run5 联合检索，正负原型共享每对半径 | 1,993,144 / 1,955,500 | 0.9566 | 90.81 | 81.56 |
  | `WO_ATTN` | 关闭（无 guide、无证据监督） | 1,988,943 / 1,951,364 | 0.9423 | 90.76 | **82.38** |

- **GFLOPs 口径**：`switch_to_deploy()` 部署折叠图、FP32、batch=1、两期各 `1×3×256×256`，在服务器 `casacd` 环境以 CPU 执行 `fvcore 0.1.5.post20221221` 的 `flop_count`（1 MAC = 1 FLOP；仅统计支持算子，`unsupported_count` ALL/R4_SUP/TIED/WO_ATTN = 21/25/22/17；JSON 见服务器与本地 `outputs/CASA-DualStream/Run5/analysis/flops/run5_deploy_flops.json`）。该数值不等于完整算术量或实际延迟；同数值 0.9566 的臂仍可能因支持算子集合不同而有微小未计入项差异，不作 “ALL 比 TIED 更省” 的推断。

### Run5 结果（test；协议 `casa_dualstream_run5_v1`，seed 2334，`selection_split=val`，`independent_test=true`，主阈值 0.5）

| 臂 | 数据集 | Recall (%) | Precision (%) | OA (%) | F1 (%) | IoU (%) | Kappa (%) |
|---|---|---|---:|---:|---:|---:|---:|
| `ALL` | LEVIR-CD-256 | 90.19 | 91.79 | 99.09 | **90.98** | 83.46 | 90.50 |
| `ALL` | SYSU-CD-256 | 80.97 | 82.91 | 91.58 | 81.93 | 69.39 | 76.44 |
| `R4_SUP` | LEVIR-CD-256 | 90.28 | 91.57 | 99.08 | 90.92 | 83.36 | 90.44 |
| `R4_SUP` | SYSU-CD-256 | 79.62 | 83.54 | 91.50 | 81.53 | 68.83 | 76.01 |
| `TIED` | LEVIR-CD-256 | 90.49 | 91.13 | 99.07 | 90.81 | 83.17 | 90.32 |
| `TIED` | SYSU-CD-256 | 79.82 | 83.38 | 91.49 | 81.56 | 68.87 | 76.03 |
| `WO_ATTN` | LEVIR-CD-256 | 89.69 | 91.85 | 99.07 | 90.76 | 83.08 | 90.27 |
| `WO_ATTN` | SYSU-CD-256 | 79.90 | 85.02 | 91.94 | **82.38** | 70.03 | 77.16 |

同轮配对 F1 差值（左 − 右，pp；完整表见 `outputs/CASA-DualStream/Run5/comparison.md`）：

| 对比 | LEVIR-CD-256 | SYSU-CD-256 |
|---|---:|---:|
| `ALL − WO_ATTN` | +0.225 | −0.446 |
| `ALL − R4_SUP` | +0.061 | +0.396 |
| `ALL − TIED` | +0.174 | +0.368 |
| `TIED − R4_SUP` | −0.113 | +0.028 |
| `R4_SUP − WO_ATTN` | +0.165 | −0.842 |

选模来源与最佳 epoch：LEVIR `ALL` EMA(132)、`R4_SUP` EMA(105)、`TIED` online(150)、`WO_ATTN` EMA(142)；SYSU 四臂均为 online：`ALL`(7)、`R4_SUP`(8)、`TIED`(8)、`WO_ATTN`(12)。`operating_point.json` 另保存 val 上 0.10–0.70（步长 0.005，121 点）工作点曲线，不参与选模；Run5 无外部证据校准分支。

**结论（单 seed 点估计；WHU/CDD 未做 Run5 端到端训练）：**

- **LEVIR：四臂落在 0.225 pp 内，无法区分结构。** `ALL` 90.98%、`R4_SUP` 90.92%、`TIED` 90.81%、`WO_ATTN` 90.76%，最高仅比关闭注意力的 `WO_ATTN` 高 0.225 pp；单 seed 下不能据此声称联合检索或 GHPA-R4 有稳定收益，也未达到本轮 91% 阶段目标。
- **SYSU：本轮不支持联合双曲注意力的正收益。** 关闭整条注意力的 `WO_ATTN` 82.38% 最高；`ALL` 81.93%（ALL−WO_ATTN −0.446 pp）、`TIED` 81.56%、`R4_SUP` 81.53%（R4_SUP−WO_ATTN −0.842 pp）。`ALL` 相对 `TIED` 在 LEVIR/SYSU 分别高 0.174/0.368 pp，`TIED` 对 `R4_SUP` 仅 −0.113/+0.028 pp；但两库均单 seed 且 SYSU 各注意力臂仍低于 `WO_ATTN`，不能宣称注意力或半径参数化产生可辩护的净收益。
- **相对 Run4（跨轮只作参考）**：同名 `ALL` 的 LEVIR 由 90.82 升至 90.98（+0.162 pp）、SYSU 由 80.51 升至 81.93（+1.422 pp）；Run5 同时更换了注意力与监督（移除独立证据监督/校准）、两库 EMA 与增强配方，没有同配方单因子对照，不能把变化归因于单一组件。
- **代价**：相对 `WO_ATTN`，`ALL` 训练多 4,169 参数、部署多 4,104 参数，部署 GFLOPs 多 0.0143（+1.52%）；`TIED` 相对 `ALL` 训练/部署多 32 参数。GFLOPs 为 `fvcore` 支持算子口径（CPU 实测，1 MAC=1 FLOP），不等于完整算术量或推理延迟。
- **口径与限制**：正式数值取自 8 任务各 1 个完整 `TEST RESULTS` 块，val 选模（`independent_test=true`）、test 主阈值 0.5；两库均为单 seed，无多 seed 方差或显著性检验；WHU/CDD 未做 Run5 端到端训练；未做训练后的原型几何/注意力权重/半径机制探针，结论限于正式 test 指标、参数、GFLOPs、选模与可复现性。

## 更早主线：CASA-DualStream / Run4（已完成，2026-12-21）

- 设计与实现边界见 [DualStream_Run4_四库分析与重构方案.md](docs/temporary/CASA-DualStream/Run4/DualStream_Run4_四库分析与重构方案.md)（§10 为正式结果与结论）；源码说明见 [models/README.md](models/README.md)，完整指标/模型快照归档为 [Run4 TXT 快照](docs/temporary/CASA-DualStream/Run4/models_and_metrics_CASA-DualStream_Run4.txt) 与 [docs/experiment_metrics.xlsx](docs/experiment_metrics.xlsx)。实验脚本与运行说明在 [train_scripts/CASA-DualStream/Run4/](train_scripts/CASA-DualStream/Run4/)。
- 模型：MobileNetV2 四尺度特征 → MCCD-GP 能量半径归一化门控残差传播（S2/S3 两个独立 32 通道 RMSNorm 组后乘局部半径；S4 使用联合半径；`WO_MCCD` 退化为普通均值/差分与普通传播且注意力半径恒为 1）→ 可关闭的 GHPA-R4（`G(H)=0.5·acosh(H)²` 稳定测地内容分数、等半径锚点与每尺度可学投影尺度、正负证据分离输出 `e=0.75e0+0.25(2δ−1)T`、四尺度等权证据残差，模型默认只算当前证据、仅 `ALL` 校准评估显式计算对照）→ `DualStreamFusion` → DCR。`BASE` 仅 `EncoderFusion` + DCR；`WO_ATTN` 关闭注意力并移除 guide/evidence 辅助损失。
- 训练配方：AdamW `(0.9,0.99,eps=1e-8)`，基础 lr `5e-4`，200 步线性 warmup 后 `(1−step/total)^0.9` 多项式衰减；40,000 步、batch 32；主体/注意力 Conv/Linear 权重衰减 0.01、其余注意力参数为 0；`encoder_lr_mult` 默认 SYSU 0.25 / LEVIR 1.0；主损失为加权四尺度 `BCE + (1−soft Dice)`，深监督权重 SYSU `[1,1,1,1]` / LEVIR `[1.5,1,1,0.5]`（和为 4）；注意力臂另加 `guide 0.1` 与 `evidence 0.1`。EMA 仅 SYSU 默认开启（decay 0.997、step 200 起），每个 epoch 同时评估在线与 EMA、按 val F1 选优（同分在线优先）；`--selection-split` 默认 `val`，`independent_test=true`。训练增强为裁剪阶段三选一（LEVIR target 0.25 / zoom 0.30 / 原图 0.45；SYSU target 0 / zoom 0.35 / 原图 0.65，LEVIR target 窗 192–224、面积 256–1023 的 8 连通域均匀抽样）与光度阶段三选一（两期共享 0.50 / 两期独立 0.30 / 无 0.20），另保留翻转、90° 旋转与时相交换；详见 `models/dataset/casa_transforms.py`。
- 四臂、实测参数、部署 GFLOPs 与正式 test F1（主阈值 0.5，外部校准系数固定 1）：

  | 臂（`--arm`） | 分解 / 传播 | GHPA-R4 | 训练 / 部署参数 | 部署 GFLOPs | LEVIR F1 | SYSU F1 |
  |---|---|---:|---:|---:|---:|---:|
  | `ALL` | S2/S3 MCCD + 能量半径 MCCD-GP | 开 | 1,993,124 / 1,955,480 | 0.9566 | **90.82** | 80.51 |
  | `WO_ATTN` | 同 ALL | 关 | 1,988,943 / 1,951,364 | 0.9423 | 90.73 | **81.29** |
  | `WO_MCCD` | 普通均值/差分 + 普通传播，半径=1 | 开 | 1,993,124 / 1,955,480 | 0.9640 | 90.75 | 80.46 |
  | `BASE` | 无分解/传播，编码器融合 | 关 | 1,953,740 / 1,916,161 | 0.8781 | 90.66 | 81.12 |

- **预检与运行**：本地 `models/test_CASA.py`、`models/test_data_pipeline.py`、Run4 `validate.py` 与 `prepare.py --fold-device cpu` 通过；runtime 从工作树 staging 后，在服务器 GPU1 完成 `prepare.py --fold-device cuda` 预检（四臂真实一步 smoke、部署折叠 ≤3.3e-7、逐图评估与 `readiness.json`）。正式 8 任务于 2026-12-20 22:21 启动、2026-12-21 09:46 完成（物理 GPU1 三槽并行，总时长约 11h25m；`pipeline_status.json` 为 `complete`、`failed=[]`；实际优化步数 LEVIR 40,182、SYSU 40,125）。每任务日志仅含 1 个完整 `TEST RESULTS` 块，`selection_split=val`、`independent_test=true`、test 主阈值 0.5；部署折叠最大差 4.77e-7–1.13e-6（≤2e-4），二值预测差均为 0，逐图 TP/FP/FN 存在各任务 `per_image_cm.npz`。结果与脚本路径：`outputs/CASA-DualStream/Run4/<ARM>/<DATASET>/`、服务器 `/home/yqwang/outputs/CASA-CD/CASA-DualStream/Run4/`、checkpoints `/share_datasets/yqwang/checkpoints/CASA-CD/CASA-DualStream/Run4/`。
- **GFLOPs 口径**：`switch_to_deploy()` 部署折叠图、FP32、batch=1、两期各 `1×3×256×256`，在服务器 `casacd` 环境以 CPU 执行 `fvcore 0.1.5.post20221221` 的 `flop_count`（与 Run3 同口径；`1 MAC = 1 FLOP`，仅统计支持算子，`unsupported_count` ALL/WO_ATTN/WO_MCCD/BASE = 25/17/23/4，元素级、双曲与逐元素算子等不计，记录于服务器 `/home/yqwang/outputs/CASA-CD/CASA-DualStream/Run4/analysis/flops/run4_deploy_flops.json`）。该数值不等于完整算术量或实际延迟；`WO_MCCD` 的数值高于 `ALL` 是同一口径下支持算子集合不同所致。

### Run4 结果（test；协议 `casa_dualstream_run4_v1`，seed 2334，`selection_split=val`，`independent_test=true`，主阈值 0.5）

| 臂 | 数据集 | Recall (%) | Precision (%) | OA (%) | F1 (%) | IoU (%) | Kappa (%) |
|---|---|---:|---:|---:|---:|---:|---:|
| `ALL` | LEVIR-CD-256 | 90.87 | 90.78 | 99.06 | **90.82** | 83.19 | 90.33 |
| `ALL` | SYSU-CD-256 | 74.87 | 87.07 | 91.45 | 80.51 | 67.38 | 75.07 |
| `WO_ATTN` | LEVIR-CD-256 | 89.93 | 91.54 | 99.06 | 90.73 | 83.03 | 90.23 |
| `WO_ATTN` | SYSU-CD-256 | 75.95 | 87.42 | 91.75 | **81.29** | 68.47 | 76.03 |
| `WO_MCCD` | LEVIR-CD-256 | 90.36 | 91.15 | 99.06 | 90.75 | 83.07 | 90.26 |
| `WO_MCCD` | SYSU-CD-256 | 76.90 | 84.36 | 91.19 | 80.46 | 67.30 | 74.79 |
| `BASE` | LEVIR-CD-256 | 89.49 | 91.85 | 99.06 | 90.66 | 82.91 | 90.16 |
| `BASE` | SYSU-CD-256 | 75.93 | 87.08 | 91.67 | 81.12 | 68.24 | 75.81 |

同轮配对 F1 差值（左 − 右，pp；完整表见 `outputs/CASA-DualStream/Run4/comparison.md`）：

| 对比 | LEVIR-CD-256 | SYSU-CD-256 |
|---|---:|---:|
| `ALL − WO_ATTN` | +0.095 | −0.777 |
| `ALL − WO_MCCD` | +0.069 | +0.052 |
| `ALL − BASE` | +0.163 | −0.613 |
| `WO_ATTN − BASE` | +0.068 | +0.164 |
| `WO_MCCD − BASE` | +0.094 | −0.665 |

**证据校准（仅 `ALL` 在 val 选择，`WO_MCCD` 继承同数据集 `ALL` 决定；主表仍固定系数 1）：**

- LEVIR：`ALL` val 上 `primary` F1 0.912662 vs `primary_075` 0.912559，后者未严格更优，`external_scale=1.0`；test 校准 F1 与主表同为 90.82%。`WO_MCCD` 继承 1.0，校准 F1 90.75%。
- SYSU：`ALL` val 上 `primary` 0.805118 vs `primary_075` 0.808957，严格更优，选 `external_scale=0.75`；test 校准 F1 80.82%（相对主表 +0.315 pp，Recall/Precision 75.67/86.73%），仍低于 `WO_ATTN` 81.29% 与 `BASE` 81.12%。`WO_MCCD` 继承 0.75，校准 F1 80.65%（主表 80.46%，+0.193 pp）。`WO_ATTN`/`BASE` 无注意力证据，不做外部校准。

**结论（单 seed 点估计；WHU/CDD 未做 Run4 端到端训练，详见下）：**

- **SYSU：本轮不支持 Run4 结构的正收益。** `WO_ATTN` 81.29%（有 MCCD-GP、无注意力）高于 `ALL` 80.51%（ALL−WO_ATTN −0.777 pp）与 `WO_MCCD` 80.46%；`BASE` 81.12% 也高于 `ALL`（+0.613 pp）。打开注意力并把局部能量送入证据的 `ALL` 反而低于关闭注意力的 `WO_ATTN`，且 `ALL` 的主结果与 0.75 校准结果（80.82%）均未超过 `WO_ATTN`/`BASE`；关闭 MCCD 后开注意力的 `WO_MCCD` 比 `BASE` 低 0.665 pp、仅比 `ALL` 高 0.052 pp。`ALL` 的 Recall 仅 74.87%，明显低于 `WO_ATTN` 的 75.95%、`BASE` 的 75.93% 及 Run3 `ALL` 的 81.29%。结合单 seed、单轮与同轮配方变化，不能把 SYSU 退化归因于某一个公式或组件，但可以确定本轮未形成可辩护的 SYSU 提升。
- **LEVIR：四臂名义差在 0.16 pp 内，无法区分结构。** `ALL` 90.82%、`WO_MCCD` 90.75%、`WO_ATTN` 90.73%、`BASE` 90.66%，最大配对差 `ALL−BASE` +0.163 pp；单 seed 下不能据排序声称任何模块或证据校准有效。`ALL` 距项目 LEVIR 92% 目标仍有差距。
- **相对 Run3（跨轮只作参考）**：同名臂 LEVIR 全部提高（`ALL +0.47`、`WO_ATTN +0.48`、`WO_MCCD +0.32`、`BASE +0.50` pp），但 SYSU `ALL` 下降 1.79 pp、`WO_ATTN` 下降 0.97 pp，`WO_MCCD`（−0.02）与 `BASE`（−0.04）基本不变。Run4 同时改变了分解/传播、注意力证据和 SYSU 训练配方（EMA、编码器学习率倍率、深监督与增强），没有同配方单因子对照，不能把变化分开归因；且两轮均为单 seed。
- **代价**：Run4 参数量与部署 GFLOPs 与 Run3 对应臂逐项相同（参数量见上表，GFLOPs 均同口径重测）。相对 `BASE`，`ALL` 训练多 39,384 参数（+2.02%）、部署多 39,319 参数（+2.05%）、部署 GFLOPs 多 0.0785（+8.94%）；注意力相对 `WO_ATTN` 多 4,181 训练 / 4,116 部署参数与 0.0143 GFLOPs（+1.52%），本轮对应 SYSU F1 −0.777 pp、LEVIR +0.095 pp。`WO_MCCD` 与 `ALL` 参数相同，但受支持算子口径影响 GFLOPs 为 0.9640（> ALL 0.9566）。
- **口径与限制**：正式数值取自 8 个任务各 1 个完整 `TEST RESULTS` 块，val 选模（`independent_test=true`）、test 主阈值 0.5；SYSU 最佳权重来自 EMA（best epoch 6–14），LEVIR 均为在线权重（best epoch 141–175）。单 seed 无多 seed 方差/显著性检验；WHU/CDD 仅做历史分布分析、无 Run4 端到端训练；本轮未做训练后传播门/半径/证据机制探针，因此只报告精度、参数量、GFLOPs、校准与可复现性结论。部署折叠最大误差 1.13e-6（≤2e-4）、二值预测差均为 0。

## 上一轮主线：CASA-DualStream / Run3（已完成，2026-12-20）

- 设计与实现边界见 [DualStream_Run3_四库分析与重构方案.md](docs/temporary/CASA-DualStream/Run3/DualStream_Run3_四库分析与重构方案.md)；源码说明见 [models/README.md](models/README.md)，完整指标/模型快照归档为 [Run3 TXT 快照](docs/temporary/CASA-DualStream/Run3/models_and_metrics_CASA-DualStream_Run3.txt) 与 [docs/experiment_metrics.xlsx](docs/experiment_metrics.xlsx)。实验脚本与运行说明在 [train_scripts/CASA-DualStream/Run3/](train_scripts/CASA-DualStream/Run3/)。
- 模型与训练：MobileNetV2 四尺度特征 → MCCD-GP 流分解（S2/S3 MCCD，S1/S4 均值/差分；差异流经 `RMSNorm(D_i + g_i·DWConv3x3(Up(D_{i+1})))` 传播）→ 可关闭的 GHPA-R3 等半径锚点注意力（等半径约束、每尺度可学习投影尺度、证据仿射校准、直接残差 `z=z0+mean(Up(e))`）→ `DualStreamFusion` → DCR。主损失四尺度 BCE+1−Dice；注意力臂加 `guide 0.1` 与 `evidence 0.1`；优化器 `AdamW(betas=(0.9,0.99), eps=1e-8)`，主体权重衰减 0.01、注意力无衰减组 0；训练加入共享光度 0.50 / 独立光度 0.30 / 放大裁剪 0.45 / 小目标中心裁剪 0.25 四项互斥分支，保留原有翻转、旋转、时相交换。`BASE` 仅编码器 `EncoderFusion` + DCR。
- 四臂、实测参数与部署 GFLOPs：

| 臂（`--arm`） | 分解 / 传播 | GHPA-R3 | 训练 / 部署参数 | 部署 GFLOPs |
|---|---|---:|---:|---:|
| `ALL` | S2/S3 MCCD + MCCD-GP | 开 | 1,993,124 / 1,955,480 | 0.9566 |
| `WO_ATTN` | S2/S3 MCCD + MCCD-GP | 关 | 1,988,943 / 1,951,364 | 0.9423 |
| `WO_MCCD` | 全尺度普通均值/差分 + MCCD-GP | 开 | 1,993,124 / 1,955,480 | 0.9640 |
| `BASE` | 无分解/传播，编码器融合 | 关 | 1,953,740 / 1,916,161 | 0.8781 |

- **预检与运行**：本地 `models/test_CASA.py`、`models/test_data_pipeline.py`、Run3 `validate.py` 与 `prepare.py --fold-device cpu` 通过；服务器 GPU1 预检通过（四臂一步 smoke 折叠检查最大差 4.17e-7，runtime manifest 完整）。训练 2026-12-19 22:50:38 启动、2026-12-20 09:45:41 全部完成（8/8，`failed=[]`，GPU1 三槽并行，总时长 10h55m；实际优化步数 LEVIR 40,182、SYSU 40,125）。正式 8 任务 `TEST RESULTS` 仅各含 1 个完整块，部署折叠最大差 1.31e-6（≤2e-4）、二值预测差均为 0，所有任务 `selection_split=val`、`independent_test=true`、test 主阈值 0.5。结果本地/服务器路径为 `outputs/CASA-DualStream/Run3/<ARM>/<DATASET>/` 与 `/home/yqwang/outputs/CASA-CD/CASA-DualStream/Run3/`。
- **GFLOPs 口径**：`switch_to_deploy()` 部署折叠图、FP32、batch=1、两期各 `1×3×256×256`，服务器 GPU1 上 `fvcore 0.1.5.post20221221` 的 `flop_count` 实测（`1 MAC = 1 FLOP`，仅支持算子；元素级/双曲等 unsupported 不计，记录于 `outputs/CASA-DualStream/Run3/analysis/flops/run3_deploy_flops.json`）。该口径与历史表一致，不等同完整算术量或延迟；MCCD 含较多 fvcore 不支持的逐元素算子，故 `WO_MCCD` 的 GFLOPs 数值反而略高于 `ALL`。

### Run3 结果（test；协议 `casa_dualstream_run3_v1`，seed 2334，`selection_split=val`，`independent_test=true`，主阈值 0.5）

| 臂 | 数据集 | Recall (%) | Precision (%) | OA (%) | F1 (%) | IoU (%) | Kappa (%) |
|---|---|---:|---:|---:|---:|---:|---:|
| `ALL` | LEVIR-CD-256 | 89.07 | 91.66 | 99.03 | 90.35 | 82.40 | 89.84 |
| `ALL` | SYSU-CD-256 | 81.29 | 83.34 | 91.76 | **82.30** | 69.93 | 76.93 |
| `WO_ATTN` | LEVIR-CD-256 | 88.82 | 91.73 | 99.02 | 90.25 | 82.24 | 89.74 |
| `WO_ATTN` | SYSU-CD-256 | 82.34 | 82.19 | 91.63 | 82.26 | 69.87 | 76.78 |
| `WO_MCCD` | LEVIR-CD-256 | 89.43 | 91.46 | 99.04 | **90.43** | 82.53 | 89.92 |
| `WO_MCCD` | SYSU-CD-256 | 76.95 | 84.35 | 91.20 | 80.48 | 67.34 | 74.81 |
| `BASE` | LEVIR-CD-256 | 88.68 | 91.70 | 99.01 | 90.16 | 82.09 | 89.64 |
| `BASE` | SYSU-CD-256 | 77.59 | 85.07 | 91.50 | 81.16 | 68.29 | 75.69 |

同轮配对 F1 差值（左 − 右，pp；完整表见 `outputs/CASA-DualStream/Run3/comparison.md`）：

| 对比 | LEVIR-CD-256 | SYSU-CD-256 |
|---|---:|---:|
| `ALL − WO_ATTN` | +0.096 | +0.039 |
| `ALL − WO_MCCD` | −0.083 | +1.821 |
| `ALL − BASE` | +0.187 | +1.145 |
| `WO_ATTN − BASE` | +0.091 | +1.106 |
| `WO_MCCD − BASE` | +0.270 | −0.676 |

**结论（单 seed 点估计；WHU/CDD 未做端到端训练，详见下）：**

- **SYSU：ALL 最佳但两层结构的作用不同。** ALL F1 82.30%，相对 BASE 81.16% 高 1.145 pp；WO_ATTN（有 MCCD-GP、无注意力）82.26%，相对 BASE 高 1.106 pp，与 ALL 仅差 0.039 pp。相反，WO_MCCD（无 MCCD、开注意力）80.48%，比 BASE 低 0.676 pp。这说明本轮 SYSU 的增益主要与 MCCD-GP 分解有关，GHPA-R3 边际贡献在单次运行中不可分辨；注意力不能在缺少 MCCD 时单独补回收益。ALL Recall 81.29% 已接近 WO_ATTN 82.34%，但 Precision 更高（83.34% vs 82.19%）。
- **LEVIR：四臂无结构结论。** F1 90.16–90.43%，极差 0.27 pp；WO_MCCD 名义最高 90.43%，ALL 90.35%，BASE 90.16%。单 seed 下不能据排序声称任何模块收益。
- **相对 Run2（跨轮只作参考）**：Run3 四臂在 SYSU 均高于 Run2 同名臂（+0.13～+1.43 pp；ALL 81.55→82.30，+0.75 pp），但在 LEVIR 均略低于 Run2 同名臂（−0.06～−0.37 pp；ALL 90.59→90.35，−0.24 pp）。因此 `ALL` 未达到 Run3 方案中预设的“LEVIR 不低于 Run2 ALL 0.9059”门槛；且 Run3 同时改变了分解/传播、注意力、AdamW 与数据增强，**不能把 SYSU 的跨轮差异归因于单个模块或增强**。同轮对比中 `ALL`（90.35%）相对 `WO_MCCD`（90.43%）和 `WO_ATTN`（90.25%）差异均很小。
- **代价**：`ALL` 相对 `BASE` 训练多 39,384 参数（+2.02%）、部署多 39,319 参数（+2.05%）、部署 GFLOPs 多 0.0785（+8.94%）；注意力本身相对 `WO_ATTN` 增加 4,181 训练 / 4,116 部署参数与 0.0143 GFLOPs（+1.52%），对应 SYSU 精度 +0.039 pp、LEVIR +0.096 pp。相对 Run2，`ALL` 训练/部署参数各多 1,943，GFLOPs +0.0031（+0.33%）；`BASE` 不变。
- **口径与限制**：以上全部为同轮同 seed（2334）、同预算 40K steps、val 选模、`independent_test=true`、test 主阈值 0.5 的正式 `TEST RESULTS`；单 seed，无多 seed 方差/显著性检验，模块收益结论只能作为点估计。WHU/CDD 没有 Run3 端到端训练；本轮也没有完成训练后的机制探针复核（如传播门、锚点半径、证据幅度），因此只报告精度、参数与可复现性结论。部署折叠最大误差 1.31e-6 ≤ 2e-4，二值差均为 0。

## 上一轮主线：CASA-DualStream / Run2（已完成，2026-12-19）

- 设计与冻结特征证据见 [DualStream_Run2_四库分析与重构方案.md](docs/temporary/CASA-DualStream/Run2/DualStream_Run2_四库分析与重构方案.md)（§7 为当前实现边界、实测参数、GFLOPs 与四臂）；附加导出表见 [Run2_附加导出表.md](docs/temporary/CASA-DualStream/Run2/Run2_附加导出表.md)，源码说明见 [models/README.md](models/README.md)，完整指标/模型快照归档为 [Run2 TXT 快照](docs/temporary/CASA-DualStream/Run2/models_and_metrics_CASA-DualStream_Run2.txt) 与 [docs/experiment_metrics.xlsx](docs/experiment_metrics.xlsx)。实验脚本在 [train_scripts/CASA-DualStream/Run2/](train_scripts/CASA-DualStream/Run2/)。
- 模型：MobileNetV2 四尺度特征 → S2/S3 MCCD（S1/S4 普通均值/差分；仅差异流自顶向下传播）→ 可选的成对双曲锚点注意力（完整空间查询、每尺度 8 组 `K/P+/P-`、固定温度 0.16、FP32 几何与中心化证据残余）→ 每尺度 `[M;D]` 128→64 融合 → DCR。旧双库检索、读回、`L_orth`/`L_sep`、plain/detail 分支不在当前树。
- 四臂、实测参数与部署 GFLOPs：

| 臂（`--arm`） | 分解 | 双曲注意力 | 训练 / 部署参数 | 部署 GFLOPs |
|---|---|---:|---:|---:|
| `ALL` | MCCD（S2/S3） | 开 | 1,991,181 / 1,953,537 | 0.9535 |
| `WO_ATTN` | MCCD（S2/S3） | 关 | 1,987,020 / 1,949,441 | 0.9392 |
| `WO_MCCD` | 普通均值/差分 | 开 | 1,991,181 / 1,953,537 | 0.9609 |
| `BASE` | 无（编码器 + `EncoderFusion`） | 关 | 1,953,740 / 1,916,161 | 0.8781 |

- **预检与运行**：本地 `models/test_CASA.py`、`models/test_data_pipeline.py`、`validate.py` 与 `prepare.py --fold-device cpu` 通过；runtime 从当前工作树 staging 后，服务器 GPU1 预检四臂 smoke/部署折叠通过（预检最大绝对差 ≤2.98e-7；正式 8 任务最大 1.10e-6，均 ≤2e-4，二值输出差均 0；MCCD/双曲注意力 no-op 守卫与被替换层梯度非零）。8 任务只用物理 GPU1（未触碰 GPU0 无关进程），`pipeline.py` 01:42:38 启动、12:25:52 全部完成（8/8，`failed=[]`；实际 optimizer step：LEVIR 40,182、SYSU 40,125）。完整日志与结果在 `outputs/CASA-DualStream/Run2/<ARM>/<DATASET>/`（远端 `/home/yqwang/outputs/CASA-CD/CASA-DualStream/Run2/` 与本地已下载归档）。
- **GFLOPs 口径**：部署折叠图（`switch_to_deploy()` 后）、FP32、batch=1、输入两期各 1×3×256×256，在服务器 GPU1 上用 `fvcore 0.1.5.post20221221` 的 `flop_count` 实测（模型文件见服务器 `Run2/analysis/flops/run2_deploy_flops.json`）；`fvcore` 按 **1 MAC = 1 FLOP** 计，仅统计其支持算子（Run2 以卷积为主；元素级、双曲几何等 unsupported 操作不计入，不支持算子类数各臂 ALL 19 / WO_ATTN 11 / WO_MCCD 18 / BASE 4）。该口径与历史表格一致，不等同于完整算术指令数或实测延迟/显存。

### Run2 结果（test；协议 `casa_dualstream_run2_v1`，seed 2334，`selection_split=val`，`independent_test=true`，主阈值 0.5）

| 臂 | 数据集 | Recall (%) | Precision (%) | OA (%) | F1 (%) | IoU (%) | Kappa (%) |
|---|---|---:|---:|---:|---:|---:|---:|
| `ALL` | LEVIR-CD-256 | 90.16 | 91.03 | 99.05 | 90.59 | 82.80 | 90.09 |
| `ALL` | SYSU-CD-256 | 81.52 | 81.57 | 91.30 | **81.55** | 68.85 | 75.86 |
| `WO_ATTN` | LEVIR-CD-256 | 89.70 | 91.56 | 99.05 | **90.62** | 82.85 | 90.12 |
| `WO_ATTN` | SYSU-CD-256 | 78.16 | 83.70 | 91.26 | 80.84 | 67.84 | 75.18 |
| `WO_MCCD` | LEVIR-CD-256 | 89.48 | 91.52 | 99.04 | 90.49 | 82.63 | 89.99 |
| `WO_MCCD` | SYSU-CD-256 | 78.15 | 82.67 | 90.99 | 80.35 | 67.15 | 74.51 |
| `BASE` | LEVIR-CD-256 | 88.38 | 92.22 | 99.03 | 90.26 | 82.25 | 89.75 |
| `BASE` | SYSU-CD-256 | 75.32 | 84.68 | 90.97 | 79.72 | 66.29 | 73.94 |

同轮配对差值（左 − 右，pp；由完整 `TEST RESULTS` 计算，另存于 `outputs/CASA-DualStream/Run2/comparison.md`）：

| 对比 | LEVIR-CD-256 | SYSU-CD-256 |
|---|---:|---:|
| `ALL − WO_ATTN` | −0.029 | +0.713 |
| `ALL − WO_MCCD` | +0.099 | +1.199 |
| `ALL − BASE` | +0.331 | +1.824 |
| `WO_ATTN − BASE` | +0.360 | +1.111 |
| `WO_MCCD − BASE` | +0.232 | +0.625 |

**结论（单 seed 点估计，口径限制见下）：**

- **SYSU：两个模块边缘增量均为正，`ALL` 最佳。** `ALL` F1 81.55%，比 `WO_ATTN` 高 0.71、比 `WO_MCCD` 高 1.20、比 `BASE` 高 1.82 pp；去掉任一分量均下降。`ALL` 相对 `BASE` 主要把 Recall 从 75.32% 提到 81.52%（Precision 84.68% → 81.57%），净得 F1；`WO_ATTN`、`WO_MCCD` 也分别比 `BASE` 高 1.11、0.63 pp。
- **LEVIR：四臂处于同一水平，差异不足以区分结构。** F1 仅跨 0.36 pp（90.26–90.62%）；`WO_ATTN` 最高 90.62%，`ALL` 90.59%（相对 `WO_ATTN` −0.03、相对 `BASE` +0.33），`WO_MCCD` 90.49%、`BASE` 90.26%。注意力在 MCCD 上无正增量（−0.03 pp），在普通分解上有 +0.23 pp；该数据集上不能据单次结果宣称注意力或 MCCD 的独立收益。
- **成本与收益**：`ALL` 比 `BASE` 部署多 37,376 参数（+1.95%）、训练多 37,441 参数，增加 0.0754 GFLOPs（+8.59%）；相对 `WO_ATTN`，注意力模块增加 4,096 部署参数、0.0143 GFLOPs（+1.52%）。正式任务部署折叠最大误差 1.10e-6（≤2e-4），二值输出差均为 0；`WO_MCCD` 部署参数与 `ALL` 相同（1,953,537），GFLOPs 为 0.9609。
- **口径与限制**：以上为同轮同 seed（2334）、同训练预算、val 选模、`independent_test=true`、test 主阈值 0.5 的正式 `TEST RESULTS` 结果；单 seed，无多 seed 方差/误差条或显著性检验，不可将小幅差异直接当作结构显著性。跨轮仅作参考：Run1 `WO_DUALSTREAM` 与 Run2 `BASE` 名义结构/参数量一致，但 SYSU F1 82.16% vs 79.72%、LEVIR 90.52% vs 90.26%，提示单 seed/初始化路径的波动不可忽略，不用跨轮基线差声称绝对提升。

## 上一轮主线：CASA-DualStream / Run1（已完成，2026-12-18）

- 设计：[CASA-DualStream_Run1_models改造设计.md](docs/temporary/过去的想法和快照/CASA-DualStream_Run1_models改造设计.md)（实现结果见 §13）；模型说明：[models/README.md](models/README.md)。
- 模型：`DualStream` = 对称/反对称分解 `T,Δ` → Δ 跨尺度传播 → 双流双库（448 原型，欧氏值 + 双曲几何 logits）→ 每尺度 `Conv1x1([M';Δ'])` → DCR；消融 `--module {dualstream,encoder}`、`--decoder {dcr,plain}`。
- 四臂 × 两数据集（SYSU-CD-256、LEVIR-CD-256，seed 2334，val 选模，`independent_test=true`，主阈值 0.5）共 8 个任务全部完成，协议 `casa_dualstream_run1_v1`，脚本在 [train_scripts/CASA-DualStream/Run1/](train_scripts/CASA-DualStream/Run1/)，结果目录 `outputs/CASA-DualStream/Run1/<ARM>/<DATASET>/`。

| 臂 | `--module` | `--decoder` | trainable / deploy |
|---|---|---|---:|
| FULL | dualstream | dcr | 2,004,731 / 1,967,152 |
| WO_DUALSTREAM | encoder | dcr | 1,953,740 / 1,916,161 |
| WO_DCR | dualstream | plain | 1,923,184 / 1,923,184 |
| BASE | encoder | plain | 1,872,193 / 1,872,193 |

### Run1 结果（test，val 选模）

| 臂 | 数据集 | F1 (%) | R / P (%) | OA (%) | IoU (%) | Kappa (%) | val 校准 F1 @τ | best epoch |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| FULL | SYSU-CD-256 | 80.17 | 78.30 / 82.15 | 90.87 | 66.91 | 74.25 | 80.33 @0.295 | 32 |
| WO_DUALSTREAM | SYSU-CD-256 | **82.16** | 80.09 / 84.34 | 91.80 | 69.72 | 76.84 | 82.52 @0.300 | 7 |
| WO_DCR | SYSU-CD-256 | 75.83 | 73.31 / 78.54 | 88.98 | 61.07 | 68.71 | 76.05 @0.325 | 33 |
| BASE | SYSU-CD-256 | 73.01 | 68.15 / 78.61 | 88.12 | 57.49 | 65.44 | 74.10 @0.245 | 17 |
| FULL | LEVIR-CD-256 | **90.59** | 89.83 / 91.36 | 99.05 | 82.80 | 90.09 | 90.59 @0.545 | 166 |
| WO_DUALSTREAM | LEVIR-CD-256 | 90.52 | 89.49 / 91.58 | 99.05 | 82.69 | 90.02 | 90.52 @0.480 | 148 |
| WO_DCR | LEVIR-CD-256 | 89.40 | 88.26 / 90.57 | 98.93 | 80.83 | 88.84 | 89.40 @0.500 | 162 |
| BASE | LEVIR-CD-256 | 88.25 | 86.49 / 90.09 | 98.83 | 78.97 | 87.63 | 88.26 @0.480 | 152 |

配对差值（左 − 右，pp；同轮同 seed，仅点估计）：

| 对比 | SYSU-CD-256 | LEVIR-CD-256 |
|---|---:|---:|
| DCR at encoder（WO_DUALSTREAM − BASE） | +9.154 | +2.274 |
| DCR at DualStream（FULL − WO_DCR） | +4.342 | +1.189 |
| DualStream at plain（WO_DCR − BASE） | +2.825 | +1.149 |
| DualStream at DCR（FULL − WO_DUALSTREAM） | −1.987 | +0.064 |

- **DCR 是主要增益来源**：在 encoder 上加入 DCR 两库分别 +9.15 / +2.27 pp，在 DualStream 上加入 DCR +4.34 / +1.19 pp，方向两库一致；部署仅增加 43,968 参数（训练 +81,547）。
- **DualStream 在当前结果中不能证明有效/可叠加**：plain decoder 下比 BASE +2.83 / +1.15 pp，但已有 DCR 时比 WO_DUALSTREAM −1.99 / +0.06 pp；SYSU 上 FULL 为 80.17，低于不带 DualStream 的 82.16，LEVIR 上两者基本持平（90.59 vs 90.52）。收益依赖 decoder，未通过“独立有效且可叠加”的判定。
- **尚未达到研究目标且低于上一轮参考**：本轮最好点仍低于目标（SYSU ≥ 84、LEVIR ≥ 92）；与 Run7（`TAR_HRA` 83.02 / 90.71，不同代码/协议，仅跨轮参考）相比，SYSU 与 LEVIR 均未提升。结论只针对本轮单 seed（seed 2334）与 val 选模口径，无多 seed 误差条或显著性检验；每任务 val 选最优 epoch 后 test 复测，test 不参与选模。
- **部署折叠**：8 任务 `strict_fp32_fold_v1` 最大输出差 ≤ 1.04e-6（容差 2e-4），二值预测差为 0。val 校准阈值只带来小幅 F1 变化，不改变上述排序结论。
- **产物**：指标表 [docs/experiment_metrics.xlsx](docs/experiment_metrics.xlsx)、本轮 TXT 快照 [models_and_metrics_CASA-DualStream_Run1.txt](docs/temporary/CASA-DualStream/Run1/models_and_metrics_CASA-DualStream_Run1.txt)、[comparison.md](outputs/CASA-DualStream/Run1/comparison.md)；训练/比较/汇表脚本见 [train_scripts/CASA-DualStream/Run1/](train_scripts/CASA-DualStream/Run1/)。服务器当前无本项目训练的残留进程，GPU1 已空闲。

## 上一轮基线：CASA-MinorGoal / Run7（历史）

> 以下为 2026-12-02 的上一轮基线结果，对应代码保留在 git 历史 `9387821`；当前 `models/` 已切换为 DualStream 干净树。

把类条件池化从"先在切空间求均值、再 lift"改为"先 lift 到 Lorentz、再求 Klein 加权重心"（K 与 V 都走这条路），并删掉 TAR 中 `β·D_s` 的可学习缩放。两处都是零参数增量（流形池化是纯几何操作，删 β 让每个 `cg` 臂少 4 个参数）。

四臂 2×2（seed 2334、val 选模、test τ=0.5）：

| arm | 模块 | TAR | 池化 | SYSU F1 | Δ | LEVIR F1 | Δ | 训练 / 部署参数（M） |
|---|---|---|---|---|---:|---:|---:|---:|---|
| `CTRL` | none | reparam | euclid | 81.392 | — | 90.885 | — | 2.0471 / 1.9358 |
| `TAR_ONLY` | none | cg | euclid | 81.995 | +0.603 | 91.095 | +0.209 | 2.0935 / 2.0438 |
| `HRA_ONLY` | manifold | diff | lorentz | 82.533 | +1.141 | 90.851 | −0.035 | 1.9618 / 1.9234 |
| `TAR_HRA` | manifold | cg | lorentz | **83.016** | **+1.625** | 90.713 | −0.172 | 2.1113 / 2.0617 |

池化轴补跑（固定 `manifold + cg + lorentz`，只切 `--prototype-pooling`，SYSU 单库 seed 2334）：`POOL_EUCLID` **83.212** vs `POOL_LORENTZ` 82.824（**−0.387**，参数逐位相同）。

三条结论：

1. **两个模块有用但不可加。** SYSU 三条 Δ 全过门（TAR +0.603、HRA +1.141、联合 +1.625，噪声 0.32 pp），但 0.603+1.141 > 1.625：TAR_ONLY 是纯精度、HRA_ONLY 是纯召回，两者修的是同一段边界。
2. **LEVIR 三条全在噪声内**（+0.209 / −0.035 / −0.172），有效域只有 SYSU。
3. **压缩位置不是杠杆。** 把池化搬进双曲面 −0.387 pp；与 `EUCLID_ALL` 82.504 / `EDGE_ALL` 82.258 方向一致。可行的表述是"双曲几何的作用在打分，不在内容压缩"。

产物：[Run7 快照](docs/temporary/models_and_metrics_CASA-MinorGoal_Run7/)（代码 + 指标 + 结构图）· [实验脚本](train_scripts/CASA-MinorGoal/Run7/) · [指标表](docs/experiment_metrics.xlsx)。

## TAR 消融：CASA-TAR-Ablation / Run1 → Run2

TAR（`--tar-variant cg`）需要一个专门的消融证明它本身有效。两条都跑完了，**结论是否定的**：
旧 change-gate 结构在 SYSU 上注意力贡献≈0（Run1），把它重建为严格对称门控后仍然没过预注册门
（Run2）。因此 TAR 目前只能写成"不劣化 + 边界更稳"，不能写成精度来源。

**Run1（旧 `ChangeGateTARStage`，7 臂 × 2 seed × 2 库 = 28 任务，协议 `casa_tar_ablation_run1_v1`）**
在 Run7 主线上只改 TAR：`TAR_CG`（旧门控主对照）、`TAR_DIFF`（`|P−Q|` 单 1×1）、`TAR_SPP/SPP1`、
`TAR_NOCONTRAST`、`TAR_NOGATE`（门固定 0.5）、`TAR_NOPROP`（关差分传播）。SYSU 上
`CG−DIFF` +0.20/+0.24、`NOCONTRAST` −0.11/+0.21、`NOGATE` −0.11/+0.33、`NOPROP` +0.52/+0.04、
`CG−SPP` +0.58/+0.04，全部未达 +0.36 pp；只有 `FULL−SPP` 过门。判定 **fail**——旧 TAR 的收益
来自"差分内容进入融合"这一角色，不来自门控/传播，且其注意力近似常数。

**Run2（重建为对称门控 `SymCGStage`，4 臂 × 2 seed × 2 库 = 16 任务，协议 `casa_tar_ablation_run2_v1`）**
`models/` 由此改写：差分支 `SiLU(1×1[|P−Q|])`、内容支 `SiLU(1×1[P+Q])`，门只读差分并把内容按背景
开关融合，外加自粗向细闭环与 α 门控精炼。四臂共用逐位一致的初始化，单因子只关一个开关
（`SYMCG` / `DIFF` / `SYMCG_NOGATE` / `SYMCG_NOPROP`），GPU0 双槽 24 h 跑完（预估 28 h），
16/16 任务完整、0 失败、部署折叠 4.8e-07–2.3e-05 且二值差异 0。

| 臂（val F1 %） | SYSU 2334 / 2335 | LEVIR 2334 / 2335 |
|---|---|---|
| `SYMCG`（对称门控 TAR） | 81.69 / 81.67 | 91.49 / 91.55 |
| `DIFF`（最小 `|P−Q|` TAR） | 82.05 / 81.50 | 91.45 / 91.33 |
| `SYMCG_NOGATE`（门固定 0.5） | 81.97 / 81.82 | 91.67 / 91.41 |
| `SYMCG_NOPROP`（关闭环传播） | 81.67 / 81.94 | 91.58 / 91.54 |

预注册对照（candidate−reference，pp，按 seed、按库判，噪声 0.36）：

| 对照 | SYSU 2334 / 2335 | LEVIR 2334 / 2335 | 判定 |
|---|---|---|---|
| `content_context`（SYMCG−DIFF） | −0.37 / +0.17 | +0.04 / +0.22 | fail |
| `learned_gate`（SYMCG−NOGATE） | −0.29 / −0.15 | −0.18 / +0.13 | fail |
| `propagation`（SYMCG−NOPROP） | +0.01 / −0.27 | −0.09 / +0.01 | fail |

四条臂在 SYSU 上挤在 81.50–82.05（0.55 pp），差异全在噪声尺度内；LEVIR 的三个 "pass" 只是
"不劣化"（≥ −0.36）。守卫里唯一明确成立的是**边界保护**：相对 `DIFF`，BF1@2 SYSU +1.61/+1.95、
LEVIR +0.37/+0.47，BF1@1 SYSU +1.28/+1.64、LEVIR +1.07/+0.79，两库两 seed 全正。

**小目标诊断（`diagnose_small_objects.py`，val，阈值 0.5，1–16 px GT 连通域，8 邻接）**：

| 指标（SYMCG−DIFF，pp） | SYSU 2334 / 2335 | LEVIR 2334 / 2335 |
|---|---|---|
| 组件召回 | +3.06 / **−2.04** | +2.78 / +1.85 |
| 像素召回 | +1.09 / **−2.18** | +4.18 / +3.41 |
| 背景 FP 率 | −0.23 / −0.68 | −0.04 / +0.03 |

门限是"召回最多掉 1.00 pp、背景 FP 最多涨 0.05 pp"，SYSU 2335 掉 2.04/2.18 pp → **fail**。
同时这组数字暴露了主干本身的短板：1–16 px 组件的绝对召回只有 SYSU 14–18%、LEVIR 6–9%，
两个 TAR 都一样——TAR 既没有修好小目标，也没能稳定保住它。

TEST（描述性，val 选模，不参与判定）：SYSU `SYMCG` 82.52/82.97 vs `DIFF` 81.94/82.30
（+0.58/+0.67），LEVIR 91.15/91.21 vs 90.88/90.77（+0.27/+0.44）。TEST 端一致正差、val 端判不死，
与 Run1 同形态；不能据此改判。参数：`SYMCG` 2.021047 / 1.970916 M（训练/部署），`DIFF`
1.973683 / 1.923808 M，多出的 47 k 换来的是边界 F1，不是总 F1。

所以本轮的正式表述是：**对称 TAR 在以 F1 为主判据的预注册门里未被验证（fail）；可辩护的收益是
边界 F1 的稳定提升与"不劣化"，以及 SYSU 最高 epoch 偏早（13–46，过拟合早停）这一训练动力学事实**。
若要继续，方向应是把判据换成边界/小目标加权，或在数据侧放大 1–16 px 组件，而不是再加门控参数。

产物：[Run2 结果与对照](docs/temporary/CASA-TAR-Ablation_Run2/README.md) · [逐臂指标快照](docs/temporary/models_and_metrics_CASA-TAR-Ablation_Run2.txt) · [实验脚本](train_scripts/CASA-TAR-Ablation/Run2/) · [预注册协议](train_scripts/CASA-TAR-Ablation/Run2/PROTOCOL.md) · [Run1 协议](train_scripts/CASA-TAR-Ablation/Run1/PROTOCOL.md) · [指标表](docs/experiment_metrics.xlsx)。

**代码状态（2026-12-09）**：判定 fail 后，`models/` 的 TAR 已回退到 Run1 的 `ChangeGateTARStage`（对应提交 `c96db41`）；`SymCGStage` 只保留在 `train_scripts/CASA-TAR-Ablation/Run2/`、本轮快照与 git `034c985` 中，不再出现在工作树的主线上。

## 已停训：CASA-STRAC / Run1（2026-12-02）

Run13 诊断把 128² 主预测的问题定位为：证据只有"stem 差值 + DCR 最细层语义上采样"，时间单向（`|A−B|`）、空间 3×3。Run1 因此换掉 128² 头，用一个 5 臂单因子矩阵验证（已归档）：

- **SSR**：`Concat(U, T0, R, C)`（112 通道）→ `1×1 + BN → SiLU → RepLocalBlock(32) → 1×1(32→4) → PixelShuffle`，主 logits 直接出 256²，无 coarse 旁路 / 零初始化 γ / 额外插值。
- **STRAC**：完整 Q（每方向 16384 个位置）+ 两级压缩 KV（512 + 32 个软原型 token，每 cell 两个原型由 G1/G2 变化引导打分池化）+ 双向跨时相（A→B / B→A）；每个 query 只看 8 局部 + 32 全局，4 头 × 8 维，`F.scaled_dot_product_attention`。
- **五臂**：`LEGACY`（Run13 FineRefine 对照）/ `REFINE`（只换 SSR）/ `STRAC_FIXED`（棋盘格固定分配）/ `STRAC_PLAIN`（关双向时相重参数化值）/ `STRAC_FULL`；部署参数 2,025,667 / 2,030,422 / 2,042,758，STRAC 三臂训练参数 2,096,540（plain 2,092,060）。

结果（20 项中完成 9 项；SYSU 全，LEVIR 只有 `LEGACY-2334`）：

| 臂 | SYSU val 2334 / 2335 | SYSU TEST 2334 / 2335 |
|---|---|---|
| LEGACY | 80.92 / 81.12 | 81.60 / 81.17 |
| REFINE | — / 81.34 | — / 82.22 |
| STRAC_FIXED | 81.48 / 81.57 | 81.70 / 83.03 |
| STRAC_PLAIN | — / 81.69 | — / 82.51 |
| STRAC_FULL | 81.65 / 81.32 | 82.57 / 83.31 |

对照（val，pp）：SSR REFINE−LEGACY +0.23（未达 +0.36）、attention FULL−REFINE −0.02、guide FULL−FIXED +0.17/−0.25、rep FULL−PLAIN −0.36、final FULL−LEGACY +0.73/+0.21（2335 未过 +0.59）。保护门同样未过：BF1@2 −1.55/−1.98 pp、背景 FP +1.38 pp（超 +0.05 上限）。即 TEST 上的高 F1 来自更松的预测（更高召回、更差边界与小目标召回），不是结构收益。LEVIR `LEGACY-2334` 为 val 91.57 / test 91.10。

[结果快照与逐任务日志](docs/temporary/CASA-STRAC_Run1_results/README.md) · [预注册协议](train_scripts/CASA-STRAC/Run1/PROTOCOL.md) · [审核与生产预检报告](docs/temporary/CASA-STRAC_Run1_post_review_report.md)。

## MinorGoal 线的其余关键结论

**Run2：三 seed 配对（差分 KV 是唯一双库显著的改动）**

| 数据集 | CTRL（三 seed） | SPP（三 seed） | DIFF（三 seed） | DIFF−CTRL |
|---|---|---|---|---|
| WHU | 93.6234 / 93.6438 / 93.1478（均 93.4717） | 93.6925 / 93.8540 / 93.5517（93.6994） | 94.3468 / 94.4244 / 93.6808（94.1507） | **+0.679**（sd 0.130，LCB +0.460） |
| SYSU | 81.7290 / 82.0917 / 81.8966（81.9058） | 82.7915 / 82.2689 / 82.3727（82.4777） | 82.6630 / 82.7106 / 82.5949（82.6562） | **+0.750**（sd 0.164，LCB +0.474） |

门限 Δ*：WHU 0.36、SYSU 0.47（t(0.95,2)=2.92）。SPP 单独不显著（WHU +0.228 LCB −0.056；SYSU +0.572 仅方向性）；多尺度窗口本身不承载收益——`SPP1` 单 1×1 与 `DIFF_NOSPP` 去 SPP 后 SYSU 分别 82.7656 / **83.4440**（对 DIFF +0.78）。也就是说起作用的是差分内容，不是 1×1/3×3/5×5/7×7 的窗口集。[Run2 结果](train_scripts/CASA-MinorGoal/Run2/README.md)

**Run1（单 seed 首验）**：SYSU `SPP` +1.062 pp、`DIFF` +0.934 pp；WHU `DIFF` +0.723 pp、`SPP` +0.069（噪声内）；LEVIR 全在噪声内。部署参数 1.936 → 1.996（SPP）→ 2.007 M（DIFF），batch-1 延迟 5.880 → 5.987 → **8.883 ms（DIFF +51%）**，所以 DIFF 只在 WHU 值这个代价。[Run1 结果](train_scripts/CASA-MinorGoal/Run1/README.md)

**Run3（归因）**：`ARM_C/SYSU` 83.3700（对同 seed SPP **+1.101**、对 CTRL +1.28），而 `ARM_C/WHU` 93.5646（−0.289）——符号随库翻转，且只有 seed 2334。`--support pixel` 82.4219（−0.948，R/P 双降，不是阈值偏移）。`DETAIL/LEVIR` 总 F1 91.2611 过门、内部 F1 96.7172 过门，但 **≤0 px 边界 F1 60.6399 < 62.486 未过**：128² 双时相拼接支路对边界无效。

**Run6（CASA-MinorGoal 历史边缘梯度落点探针，与当前 CASA-DualStream Run6 无关）**：`EDGE_ALL` 与逐位同配置的 `EDGE_TAP_CUT` 复跑差 **0.832 pp**，所以"切断边缘梯度回写"方向可信（`EDGE_FULL` 82.006 为五条最低），幅度（+1.1 pp）不可信；尺度与几何都不是杠杆（EDGE_FINE +0.093、EUCLID_ALL +0.246，噪声内）。LEVIR 同配置 91.009，与 Run5 三条同 seed 相差 0.02 pp——作用域只有 SYSU 边界带。`models/` 默认改为 `edge_detach="retrieval"`。[Run6](train_scripts/CASA-MinorGoal/Run6/)

**Run8（CD²-TAR 解耦）**：SYSU `CTRL` 81.41 → `TAR_ONLY` 82.06（+0.64）→ `HRA_ONLY` 81.85（+0.44）→ `TAR_HRA` **82.15（+0.74）**；LEVIR 三项都在噪声内。小目标（<1k px）SYSU F1 0.332 → 0.389 全部来自精度（P 0.29→0.39），LEVIR 则来自召回（0.574→0.610）。

**Run9（换骨干）**：`HRA_ONLY` 在四个冻结块上全部塌方（SYSU −3.12/−4.24、LEVIR −10.38/−18.25 pp），同一模块在 VMamba 解冻块 SYSU +1.31；冻结本身的代价比模块差大一个量级（VMamba LEVIR 81.43→90.70）。SYSU 最优是 ViT-B 冻结 82.52，LEVIR 最优是 VMamba 解冻 90.70——检索模块依赖骨干更新，不能冻结着用。

**Run11（几何三轴归因）**：

| 数据集 | CTRL | LOCAL | H32 | E32 | E32_HV | H224 |
|---|---:|---:|---:|---:|---:|---:|
| SYSU F1（%） | 82.6111 | 82.3869 | 82.1771 | 82.2663 | 82.9001 | 82.5183 |
| LEVIR F1（%） | 90.9736 | 91.0341 | 90.9454 | 90.8750 | 91.0048 | 90.9598 |

四个检索臂与 CTRL/LOCAL 的差全部在 −0.22~+0.63 pp，两库符号不一致，预注册 +0.59 门限无一通过；H32 与 E32 打平（三轴不可分）；H224（224 KV）只比 H32 高 0.34 hp（SYSU 两 seed 同号），却多 1.7 GB 峰值显存——**32 KV 够用**；HRA 比 CTRL 多 17.7K 训练参数、约 0.9 GB 显存，是纯成本。[Run11](train_scripts/CASA-MinorGoal/Run11/PROTOCOL.md)

**Run12R（局部时相关系差分）**：SYSU `CTRL` 82.601 → `POINT` 81.886 → `H_REL` 82.178——把浅层中心差直接加到 128² logits 会掉点；八邻域关系项相对直接差分有 +0.59 的验证增益，但没把精度带过 CTRL。每臂只新增 864 参数。

**Run13（HRA-LSD，最后一条 HRA 线）**：两时相 16ch/128² stem 在 Lorentz 上求共同质心 `M`，分解为区域变化 `U_L=Log_M(C_B)−Log_M(C_A)`、中心总变化 `U_C`、局部细节 `U_H=U_C−U_L`，再由语义条件 `G=0.25+0.75σ(gate([S,h]))` 决定写回量，`ΔF` 以零初始化 γ 加到 FineRefine 隐特征。四臂 `CTRL/E_LOW/E_FULL/H_FULL`，三臂 +3,584 参数（2,075,860 / 2,029,251），CTRL 2,072,276 / 2,025,667；门限 E_LOW−CTRL ≥ +0.59、E_FULL−E_LOW ≥ +0.36、H_FULL−E_FULL ≥ +0.36。结果是诊断上局部变化分解在 val 上没有可测贡献，这条线被 Run1 替代；Run13 源码保留在 git 历史（`2884491` 及之前），当前 `models/` 不含 `hra_lsd.py`。

## CASA-Pyramid 历史线（归档）

**Run16（TAR / DCR 消融，三个历史版本 × WHU/SYSU）**

| 版本 | 臂 | WHU Δ（pp） | SYSU Δ（pp） |
|---|---|---:|---:|
| Run1 | `TAR_DIFF` / `DCR_SINGLE` | +0.126 / −0.337 | +0.410 / −1.034 |
| Run4 | `TAR_DIFF` / `DCR_SINGLE` | +0.807 / +0.596 | −0.379 / −3.159 |
| Run10 | `TAR_DIFF` / `DCR_SINGLE` | −0.005 / −0.547 | +1.468 / +0.347 |

TAR 六项平均 **+0.405 pp**，且换成固定 `|P−Q|` 后训练参数 2.047125 → 1.943949 M、部署 1.935810 → 1.905602 M，延迟不变——它是"可折叠等价实现"，不是精度来源。DCR 六项平均 **−0.689 pp**（四负两正，最差 Run4/SYSU −3.159），"平均有效、逐库逐基线报告"。

**Run15（三个历史版本同口径复现）**：Run10 的 `matched` 与 `hyperbolic` 参数形状、初始化、读出、门控逐位一致，只把测地距离换成欧氏：WHU +0.334、SYSU −0.009 pp。三个独立实现的同构配对差全部跨零（Run14 12 对均值 −0.167，sd 0.64）。SYSU 上的正增益来自"加了一个 context 模块"：Run10 三臂 +1.596/+1.605/+1.583，彼此差 ≤0.03 pp，而它的控制臂 81.0951 是最弱基线。

**Run14（配对 seed 与去模块臂）**：四库 H−E 12 组配对均值 **−0.167 pp**（sd 0.64，t=−0.90）。去掉 TAR 学习式混合：WHU −0.297 / SYSU +0.181 / LEVIR −0.242；去掉 DCR 多级解码：WHU −0.212 / SYSU −0.611 / LEVIR −0.876（唯一两轮都稳定为负）。

**Run13（TAR/DCR 可折叠多分支）**：`TAR_PLAIN`/`DCR_PLAIN` 六项 Δ 全部在复跑跨度内（WHU +0.144/+0.094，SYSU −0.181/−0.227，LEVIR −0.044/+0.097）；折叠后三臂部署参数同为 1,935,810，batch-1 延迟 3.678 / 3.680 / 3.672 ms。

**Run12（四头双曲与细节头）**：WHU 单头双曲在两个 seed 上比匹配欧式高 +0.118 / +0.330 pp；四头双曲两个 seed 均低于单头；软标签细节头使总 F1 与 1px 边界 F1 下降 0.504 / 0.460，硬标签边界 +0.247、总 F1 −0.127（test 选模）。部署参数：CTRL 2.0471/1.9358，单头 QKV 2.0584/1.9471，四头 QKV 2.0651/1.9537；单头 QKV 净增 11,284 参数。RTX 5090 batch-1 中位延迟 3.72 / 6.56 / 6.13 ms（CTRL / 单头双曲 / 单头欧式）。

**Run11（一阶 guide 内容池化）**：24/24；SYSU `H_SIMPLE` 相对同轮 CTRL **+0.50 pp**（主要来自误报减少），WHU `E_SIMPLE` 1px 边界 F1 **+0.62 pp**；内部正样本加权让三种结构的内部召回均下降。

**Run10（几何归属与空间检索）**：12/12；四库平均 F1 相对 CTRL 双曲 −0.2199 / 匹配欧式 −0.0291 pp，WHU 双曲 −0.6195；未形成整体改善，Run4 继续作为正向基线。

**Run7–Run9（Pyramid）**：Run7 8/8，LEVIR +0.026 / SYSU +0.093 / WHU −0.220 / CDD −0.047，四库等权 −0.037；参数 2.058409/1.947094 vs CTRL 2.047125/1.935810。Run8 4/4，检索监督使 SYSU +0.1589、WHU −0.2072（WHU 1px 边界 −1.0802）。Run9 停止、0 项完整 TEST，冻结权重干预 F1 91.08 / 91.13 / 90.83（完整 / 关全局 / 关局部）。

**Run4 / Run5（保留基线）**

| 数据集 | Run4 CTRL | Run4 双曲 / 普通 | Run5 CTRL | Run5 双曲 / 普通 |
|---|---:|---|---:|---|
| LEVIR | 90.9482 | +0.168 / +0.195 | 91.0562 | +0.037 / +0.176 |
| SYSU | 82.3165 | +0.459 / +0.576 | 82.6402 | −0.308 / +0.300 |
| WHU | 94.1891 | +0.419 / +0.536 | 94.3515 | +0.080 / +0.141 |
| CDD | 96.9150 | +0.023 / −0.015 | 96.9524 | −0.047 / −0.080 |

Run4 是正向结果（普通版前三库略高于双曲版），Run5 数值稳定但未证明平方选择优于 Run4 的组合；Run5 的普通版四库均高于双曲版。RTX 5090 batch-1 延迟：Run4 CTRL/H/E 3.83 / 6.79 / 5.78 ms，Run5 3.75 / 6.83 / 5.84 ms。

## 固定训练与评价设置

| 设置 | 值 |
|---|---|
| 输入 / batch / seed | RGB 256×256 / 32 / 2334（Run4、Run3、Run2；attention_seed 2334） |
| 初始化 | MobileNetV2 预训练；每项全新初始化；各组共同路径初值一致 |
| 读取与归一化 | A/B 各自 BGR→RGB，保持时相顺序；除 255；ImageNet 均值 (.485,.456,.406)、标准差 (.229,.224,.225) |
| resize / mask | 图像双线性、标签最近邻；标签 gray ≥ 128 |
| 裁剪 / 翻转 / 旋转 | Run4 裁剪三选一：LEVIR 小目标中心裁剪 0.25 / 放大随机裁剪 0.30 / 不裁剪 0.45（中心裁剪 8 连通域面积 256–1023、裁后缩放 192–224；放大 zoom 0.9–1）；SYSU 中心裁剪 0 / 放大随机裁剪 0.35 / 不裁剪 0.65；水平/垂直翻转各 0.5；0/90/180/270 均匀；A/B/标签同步；val/test 不裁剪。Run3 裁剪为 0.25/0.45/0.30（仅 LEVIR 中心裁剪） |
| 光度增强 | Run4 光度三选一：两期共享 0.50（亮度±0.20、对比度±0.20、饱和度±0.15、gamma 0.8–1.2）/ 两期独立 0.30（亮度±0.10、对比度±0.10、gamma 0.9–1.1）/ 无 0.20；亮度/对比度/饱和度为加性区间，gamma 为乘法区间，执行顺序 gamma→亮度→对比度→饱和度，详见 `models/dataset/casa_transforms.py` |
| 时相交换 | 训练 0.5 概率交换 A/B，标签保持空间对应 |
| 优化器 | Run4：AdamW，lr 5e-4，betas (.9,.99)，eps 1e-8；Run3 同（Run2 及更早为 Adam+L2） |
| Weight decay | Run4：encoder/body 与 attention 的 Conv/Linear 投影 0.01，attention 无衰减组为 0；Run3 同；其余历史设置见 Run2/Run1 节 |
| 学习率 / 预算 | 前 200 步 warmup，之后 poly^0.9；40K 步按完整 epoch 上取整；Run4 编码器学习率倍率 SYSU 0.25、LEVIR 1.0（Run3 均为 1.0） |
| 主 / 辅助损失 | Run4：四级 BCEWithLogits + soft Dice 加权求和，权重 SYSU `[1,1,1,1]`、LEVIR `[1.5,1,1,0.5]`；注意力臂另加 guide BCE 0.1 与 evidence BCE+soft Dice 0.1。Run3 为四级等权 + guide 0.1 + evidence 0.1；历史 Run2 无 evidence、无检索损失 |
| 精度 | FP32、AMP 关闭；cuDNN TF32 开、matmul TF32 关、benchmark 开 |
| 评估 / 选模 | 每 epoch 在 `--selection-split` 指定划分评估，第一级 F1 最高选 best；Run4 在 SYSU 同时评估在线与 EMA 并按 val 选模（同分优先在线；EMA 仅 SYSU 开启，decay 0.997、step 200 起），LEVIR 仅在线 |
| 最终结果 | 折叠 best 后 test 复测，主阈值 0.5；val 选模记 `independent_test=true` |
| 部署检查 | `strict_fp32_fold_v1`：关 TF32，首级最大差 ≤ 2e-4 并记录二值差 |

| 数据集 | Train / Val / Test | epoch / 实际步数 |
|---|---|---:|
| LEVIR-CD-256 | 7,120 / 1,024 / 2,048 | 181 / 40,182 |
| SYSU-CD-256 | 12,000 / 4,000 / 4,000 | 107 / 40,125 |
| WHU-CD-256 | 5,947 / 743 / 744 | 217 / 40,145 |
| CDD-CD-256 | 10,000 / 2,998 / 3,000 | 129 / 40,248 |

参考 [ChangeMamba 2024 官方训练脚本](https://github.com/ChenHongruixuan/ChangeMamba/blob/72597fa4a1fde0bffa94c94302a6dc848898be13/changedetection/script/train_MambaBCD.py)（test 参与选模、每 500 步按 Kappa 选模）；本项目为每 epoch、按 F1。该设置不代表 RSCD 统一规范。

## 历史版本与归档

| 轮次 | 保留结论 | 材料 |
|---|---|---|
| CASA-Pyramid Run3 | 配对双库、双曲差异检索；SYSU/CDD 小幅收益，建筑库不足，共同 LR/loss 同时变化 | [记录](docs/experiments/CASA-Pyramid/Run3/README.md) |
| CASA-Pyramid Run2 | 224KV、共享 Q/K 与欧式 V；LEVIR/WHU 受益，SYSU 下降 | [记录](docs/experiments/CASA-Pyramid/Run2/README.md) |
| CASA-Pyramid Run1 | TAR 后 128KV 跨尺度检索；结构初验，四库收益不一致 | [记录](docs/experiments/CASA-Pyramid/Run1/README.md) |
| 早期 CASA / CASA-WDMF | 模块、优化与几何经验保留在各轮冻结 TXT | [快照](docs/temporary/) · [指标表](docs/experiment_metrics.xlsx) |

指标表当前含 598 条正式数据记录（含 Run7 8 条、Run6 10 条、Run5 8 条、Run4 8 条、Run3 8 条；其中 145 行含 FLOPs）；Run7 已正式运行并归档，本轮已增 8 行与 Run7 TXT 快照；历史冻结 TXT 使用对应运行源码，最新归档快照为 Run7。结构图由 `outputs/pptx/build_*.py` 生成、成图放 `docs/`。

## 已知限制

- 多数双曲对照是单 seed 或两 seed；Run7、Run6、Run5、Run4、Run3 均为单 seed、val 选模；Run11 为单 seed 且 test 选模后同集复测，跨轮只比同轮配对差。Run7 的 LEVIR 四臂 90.91–91.05%（0.138 pp 极差，未达 92%）、SYSU `E_R` 83.29% 虽达 83% 阶段目标但 `H_R−E_R` test 仅 −0.561 pp / val −0.081 pp，不能判定稳定几何胜负；Run6 的 SYSU 注意力结构臂未超过 `WO_ATTN`、LEVIR 五臂 0.208 pp 极差；Run5 的 SYSU 注意力臂未超过 `WO_ATTN`、LEVIR 四臂 0.225 pp 极差；Run4 的 SYSU 无正收益、LEVIR 四臂 0.16 pp 极差；以及 Run3 的 SYSU 提升与 LEVIR 小幅回落，均未做多 seed/显著性检验；WHU/CDD 未进行 Run7/Run6/Run5/Run4/Run3 端到端训练。
- Run4 同时更新了能量半径分解/传播与 GHPA-R4 证据、SYSU 的 EMA/编码器学习率倍率、深监督权重和增强配方，单轮没有同配方单因子对照，因此只能报告整轮效果与同轮配对差，不能把跨轮变化归因于单个组件；证据校准系数由 val 选择，test 主表固定系数 1，校准结果另报。
- 每区域每类一个原型可能合并不同外观；空间中心化可能削弱大面积同类变化需要的共享信息。
- 模块收益按同轮配对评价，边界、内部召回与总体 F1 分开报告；SYSU 后期选模损失上升（过拟合）在多个轮次出现。
- Run7 的 `83.016` 是弱控制臂（81.392）下的配对增益，不能与历史上 83.37（Run3 `ARM_C`）直接比。
