# RepH v7 MCS-Rep 研究结论（2026-12-14 / P2 更新 2026-12-16）

方案：`docs/temporary/RepH/RepH_v7_MCS-Rep_双曲中点形变结构重参数化_完整研究与执行方案.md`。
本轮完成：MCS 新算子实现（`models_RepH/Code/`）、数学/梯度/部署/成本自检 M1–M6、服务器 Run7 的 S0 快速检查、P1 全部 18 个 8K 任务与 P2 全部 24 个 40K×3 seeds 确认任务（两者均 `--val-only --selection-split val`，无 test）。
未做：D7 深度诊断、I1 变体、test 锁定评价；未改动主模型与既有主线。

## 0. 结论速览

- **MCS 实现通过全部数值与工程门**：M1–M6 共 170 项断言 + M5 129 行稳定性扫描全部通过（M1 几何恒等/合法性/重建/交换最差 3.6e-12；M2 解析导数 1.8e-10、反对称扰动一阶零；M3 中点闭式 vs 独立参考 6.1e-12，而 naive 相对误差中位数 3.16；M4 部署折叠 66 项 0 失败、资产 1026/2050/2050；M5 129 行无 NaN/Inf、FP32 折叠 2.5e-7、Taylor 2.8e-14；M6 整网集成 60 项：零头等价、梯度通路、部署折叠 0 翻转）；`tests/test_mcs.py` 8 项通过；18/18 P1 任务部署最大概率差 ≤3.2e-6、二值翻转 0。
- **P1 结果（8K，seed 2333，val-only）**：LEVIR 上 9 臂相对 CTRL 全部在 +0.06…+0.22 pp（噪声内）；SYSU 上可学习度量臂一致为正：MCS E-plain **+0.89 pp**、MCS H-plain **+0.86 pp**、MCS E-rep +0.82 pp、CTH-v6 H-plain +0.80 pp；MCS E/H-fixed ≈0（−0.00/+0.02 pp）。
- **机制归因**：SYSU 增益来自**可学习的相对位移度量 W**（plain−fixed = +0.89 pp，576 个几何参数），不是双曲几何 H（H−E = −0.04 pp，两库同向为负）、不是低秩重参数化（rep−plain = −0.07 pp，H-rep 更差 −0.44 pp）、也不是 evidence 头本身（fixed≈0）。
- **预设门判定**：`H > E ≥ +0.3 pp（至少一库）` 不通过；`Rep > Plain ≥ +0.3 pp` 不通过；`整体 vs CTRL` 仅在 SYSU 一库达到 +0.89 pp（单种子 8K），LEVIR +0.17 pp → 记为**待确认的正面信号**，不是稳定结论，不进入正式 test（P2 确认未复现，见下）。
- **效率对照**：MCS plain 部署仅 576 个几何参数（vs CTH-v6 1728 几何+空间，其 E-plain 在 SYSU 只 +0.45 pp），且折叠为单矩阵 `W^T J W` 无运行时 AD 分支；MAC 0.92M vs CTH 2.54M（按方案 §8 预算口径，含 evidence 头）。
- **P2 确认（40K×3 seeds，val-only，24/24 完成，2026-12-16 06:58）**：
  - SYSU val F1 均值±std：CTRL 0.80881±0.00145；MCS-E-plain 0.81029±0.00286（Δ +0.15±0.42 pp）；MCS-H-plain 0.81064±0.00237（Δ +0.18±0.38 pp）；CTH-v6-H-plain 0.81000±0.00336（Δ +0.12±0.21 pp）。
  - LEVIR val F1 均值±std：CTRL 0.91495±0.00008；MCS-E-plain 0.91456±0.00042（Δ −0.04±0.04 pp）；MCS-H-plain 0.91497±0.00029（Δ +0.00±0.02 pp）；CTH-v6-H-plain 0.91483±0.00049（Δ −0.01±0.05 pp）。
  - → P1 的 SYSU +0.89/+0.86/+0.80 pp **未复现**（3 种子均值仅 +0.12…+0.18 pp，种子间 std 0.21–0.42 pp，与臂间差同量级）；LEVIR 全部在 ±0.05 pp 内。**P2 确认门（SYSU ≥+0.5 pp 且 LEVIR ≥−0.3 pp）不通过 → NO-GO**：不进 test / 部署替代实验；MCS 仅作为「可学习度量形变」的轻量实现留档（576 几何参数、单核折叠、部署概率差 ≤3.2e-6、二值翻转 0）。
- **建议**：P2 已执行并确认 NO-GO；不再为 MCS/CTH 开新训练，MCS 算子本身可留作后续「可学习度量形变」研究的干净底座。

## 1. 研究问题与设计回顾

- 旧线（Run6 CTH）的 SYSU H-Plain +0.81 pp 需要归因：是双曲、空间核、还是可学习度量？
- 本轮 MCS（Metric-Compatible Shape deformation）：
  - 相对位移 `v = δ_z − ...`（Poincaré/Klein 稳定式），中点形变 `y' = exp_y(W v)`，`W` 为同级 8 维组上的线性映射；
  - **E 族**：`W = exp(S)` 对称，`d = 4 sinh²(|W v|/2)`；**H 族**：`W = S`，保 Lorentz 结构，`W` 为对角+反对称，距离用双曲中点闭式（= `4 asinh²(|Wv|)`）；
  - **plain**：完整 `W`（每级每组 `d×d` 对称参数）；**rep**：多分支 `I + Σ a_k a_k^T` 形式的重参数化（同函数族、低秩初始化 W=I）；**fixed**：零几何参数，仅 evidence 头（1024 参数，零初始化残差）；
  - 接入点：`features_a[1:]` 的 32²@32ch（第 1 级）与 16²@96ch（第 2 级），共 4+12=16 个 8 维组；残差注入 T，zero-init head。

## 2. 实现与自检（M1–M6）

新增/修改（`models_RepH/Code/`）：
- `model/layers/mcs_geometry.py`：lift、`midpoint_half_displacement`（稳定 dt/h/den 形式 + 小 q 泰勒）、`d2_from_q`、`sym_from_upper`、`boost_matrix`、`explicit_pair`；
- `model/layers/mcs_rep.py`：`ARMS`（8 臂）、`MCSMetricLevel`（fixed/plain/rep × E/H）、`MCSDeployLevel`、`MultiScaleMCS`、折叠与部署资产；
- `model/casa_net.py`：`mcs_arm`/`mcs_scales` 接入、forward residual、`switch_to_deploy`；
- `train_CASA.py`：`--mcs-arm/--mcs-scale-file`、manifest 记录 `mcs_arm/mcs_scales/mcs_assets`、无 dec 优化器组、全程 TF32 关闭与 float32_matmul_precision=highest；
- `tools/calibrate_mcs.py`、`tools/diagnose_cth_v7.py`、`tools/profile_mcs.py`、`tests/test_mcs.py`；`Simulation/MCS_Rep/` 与 `train_scripts/CASA-RepH/Run7_MCSRep/` 的执行/汇总/作图脚本。

自检（`Simulation/MCS_Rep/results/`，实现口径与方案 §9 的 M1–M6 编号对应关系见下）：

| 项 | 实际内容（实现） | 结果 |
|---|---|---|
| M1 | 中点参考系/距离恒等：显式 Boost、逆 Boost 重建、Lorentz 内积、未来双曲面合法、A/B 交换、W=I 与任意对称 W | 30/30；最差 boost 8.4e-15、合法性 3.6e-12、重建 4.3e-14、H 恒等 2.1e-14、E 恒等 0、交换 0；负 h 率 0 |
| M2 | 对称形变一阶响应：D_H/D_E 方向导数 vs 中心差分、autograd、rank-1 α/a 梯度、反对称一阶零、gradcheck | 8/8；反对称一阶 1.78e-10；无失败 |
| M3 | 中点闭式消融：shipped `from_pair+d2_from_q` vs 教科书 `4 asinh²(√((<x,y>−1)/2))` vs naive 欧氏半差 | 6/6；A/B 相对误差 6.1e-12；naive 中位相对误差 3.16（证明中点项必需） |
| M4 | 严格折叠与独立部署：fixed/plain/rep × E/H × B=1/4、错误对照（去 α、错上三角、换组、符号）、重建加载、资产账 | 66/66；部署系数 fixed 1026、plain/rep 2050；训练参数 fixed 1024、plain 1600、rep 1744 |
| M5 | 数值包络：半径 {0.5,2,5,8} × 扰动 {0,1e-3,0.1,1} × E/H × plain/rep × fp32/fp64，折叠一致、Taylor 分支、负 q、有限性 | 129/129；nonfinite 0；FP32 折叠 2.5e-7；FP64 2.8e-14；Taylor 2.8e-14；负 q 0 |
| M6 | 整网集成：同种子零头前向=CTRL（各级输出）、raw logits=forward、梯度到 encoder/几何/evidence、switch_to_deploy 去掉全部几何参数且概率/原始 logit/二值一致 | 60/60；零失败 |
| tests | `tests/test_mcs.py`（形状、零和、中心化、初始化、资产、合法性、梯度、固定前向） | 8 项通过（服务器 env） |

注：方案 §9 的 M3（真实冻结特征探针：E/H Fixed/Plain/Rep、E-SoftRead/H-Chord、T-only/T+E/T+H）与 M5（合成背景/扰动干扰、真实特征近重复对）在本轮**未执行**，实现版把编号用于「中点消融」与「数值包络」；M1/M2/M4/M6 与方案 §9 的 M1/M2/M4/M6 对应。方案 §8 的 MAC 0.92M/2.54M 为静态口径，本轮未重测 MAC/延迟。

## 3. P1 结果

协议：LEVIR-CD-256 / SYSU-CD-256，8K steps（LEVIR 8214 / SYSU 8250），seed 2333，`--val-only --selection-split val`，FP32、TF32 关，GradMultAdam lr 5e-4（poly 0.9），wd 1e-4（backbone）/0（MCS+evidence），B=32，ImageNet 归一化，S0 实测标定（SYSU 0.3487/0.5155，LEVIR 0.3011/0.4918），模型按 val best epoch 选。**所有 18 任务部署一致性：max|Δp| ≤ 3.2e-6，二值翻转 0。**

### 3.1 val F1（best epoch）

| 臂 | 几何+evidence 参数 | LEVIR F1 | Δ pp | SYSU F1 | Δ pp |
|---|---|---:|---:|---:|---:|
| CTRL (`none`) | 0 | 0.9070 | +0.00 | 0.8068 | +0.00 |
| CTH-v6 E-plain | 2752 | 0.9081 | +0.11 | 0.8112 | +0.45 |
| CTH-v6 H-plain | 2752 | 0.9084 | +0.14 | 0.8147 | +0.80 |
| MCS E-fixed | 1024 | 0.9076 | +0.06 | 0.8068 | −0.00 |
| MCS H-fixed | 1024 | 0.9078 | +0.08 | 0.8070 | +0.02 |
| MCS E-plain | 1600 | 0.9088 | +0.17 | 0.8157 | **+0.89** |
| MCS H-plain | 1600 | 0.9084 | +0.14 | 0.8153 | **+0.86** |
| MCS E-rep | 1744 | 0.9092 | +0.22 | 0.8150 | +0.82 |
| MCS H-rep | 1744 | 0.9082 | +0.12 | 0.8109 | +0.42 |

（CTRL 为同轮新训练 A0，不是 Run6 CTRL；Δ 相对同库 CTRL。）

### 3.2 关键对照

| 对照 | LEVIR Δ pp | SYSU Δ pp | 读法 |
|---|---:|---:|---|
| E-plain − E-fixed | +0.12 | +0.89 | 学习 W 的净贡献 |
| H-plain − H-fixed | +0.06 | +0.84 | 学习 W 的净贡献（H 读出） |
| H-plain − E-plain | −0.04 | −0.04 | 双曲几何/读出无额外优势 |
| E-rep − E-plain | +0.05 | −0.07 | 重参数化无收益 |
| H-rep − H-plain | −0.02 | −0.44 | 重参数化在 H 下更差 |
| MCS E-plain − CTRL | +0.17 | +0.89 | 整网：仅 SYSU 一库 >0.3 pp |
| CTH-v6 H-plain − CTRL | +0.14 | +0.80 | 旧正向信号在同轮复现 |
| MCS E-plain − CTH-v6 E-plain | +0.07 | +0.44 | 更少参数、更好 |

SYSU 的 Recall/Precision 变化（CTRL 79.10/82.32 → MCS E-plain 79.92/83.28，MCS H-plain 79.96/83.17，CTH-v6 H-plain 79.72/83.31）显示增益是精确率与召回率同向小幅提升，不是阈值偏移换来的；LEVIR 各臂 recall/precision 变动 ≤0.4 pp。

### 3.3 逐任务部署一致性

18/18 `EXACT PASS`：部署折叠 `max|Δp| ∈ [2.7e-7, 3.2e-6]`，logit 差 ≤1.4e-5，二值翻转 0（见 `results/P1_cloud/p1_summary.csv` 的 `deploy_max_diff/deploy_logit_max_diff/binary_disagreement`）。

## 4. 判定与机制结论

对照方案 §13 预设决策门：

1. **双曲候选门（H-Plain − E-Plain ≥ +0.3 pp 至少一库）**：**不通过**（−0.04/−0.04 pp）。在本实现下，E 族可学习度量与 H 族等效，双曲度量的特殊结构没有带来额外收益。⇒ 不能宣称「双曲几何有效」；若后续要保留 H，必须有新的机制证据（例如不同读出/正交方向或双曲 TAR），而不是继续在同一形态上加分支。
2. **重参数化候选门（H-Rep − H-Plain / E-Rep − E-Plain ≥ +0.3 pp）**：**不通过**（E：+0.05/−0.07；H：−0.02/−0.44）。⇒ rank-1 展开在 8K 预算下没有正收益，H 下还明显负向；不进入 P2 主推。
3. **整网候选门**：仅 SYSU 一库相对 CTRL 达 +0.89 pp（E-plain）/+0.86 pp（H-plain），LEVIR +0.17/+0.14 pp，且为单种子 8K。按 §12 应记为**待确认发现**，不能称稳定提升；也不满足「两库」一致性要求。
4. **机制解释（本轮最重要的信息）**：
   - 增益的最小充分结构是**每级每组一个可学习的 8×8 移位映射 W**（576 参数），把「相对位移」做线性形变后再放回双曲中点/指数映射；
   - 证据头（1024 参数、零初始化）单独只带来 +0.06/+0.08 pp（LEVIR）与 ≈0（SYSU），说明残差头本身不是 SYSU 增益的来源；
   - CTH-v6 H-plain 的 +0.80 pp 在同轮复现，但 CTH-v6 E-plain 仅 +0.45 pp，而 MCS E-plain 用 576 几何参数达到 +0.89 pp ⇒ CTH 的 51 组、三支与空间核不是该增益的必要因素；「E/H 之间的差」在 CTH 里偏大（+0.35 pp）而 MCS 里为 ~0，提示旧 CTH 的 H 增益更可能来自其 H 分支特有的读出/数值尺度，而不是双曲性本身。
   - 因此，如果保留「可学习度量形变」作为研究方向，干净底座是 **MCS-E-plain**；双曲（H）与重参数化（rep）在当前证据下都不贡献。

## 5. P2 确认结果与最终判定

- **P2 执行记录（2026-12-15 11:05 启动，按用户指令仅用 GPU 1；12:05 起 `SLOTS=3` 并行，共约 27 GB 显存）**：`jobs_P2.json` 24 任务 = SYSU 4 臂（`CTRL`、`MCS-E-plain`、`MCS-H-plain`、`CTH-v6-H-plain`）× seeds {2333,2334,2335}（先跑）+ LEVIR 同一 4 臂 × 3 seeds；40K 步从 ImageNet 预训练权重起（不接 8K）、`--val-only --selection-split val`、seed 2333 与前轮同值。状态 `pipeline_P2_status.json`（completed，24/24，0 失败），`P2_DONE` 写入 2026-12-16 06:58（历时 19 h 53 min）。生成了 `results/p2_summary.csv`（24 行）与 `results/p2_means.csv`（8 行）。

| 数据集 | 臂 | F1 mean ± std (3 seeds) | Δ vs CTRL (pp) | per-seed F1 | recall | precision |
|---|---|---|---|---|---|---|
| SYSU | CTRL | 0.80881 ± 0.00145 | — | 0.8072 / 0.8091 / 0.8101 | 0.7821 | 0.8377 |
| SYSU | MCS-E-plain | 0.81029 ± 0.00286 | +0.15 ± 0.42 | 0.8136 / 0.8085 / 0.8088 | 0.7959 | 0.8255 |
| SYSU | MCS-H-plain | 0.81064 ± 0.00237 | +0.18 ± 0.38 | 0.8134 / 0.8093 / 0.8092 | 0.7853 | 0.8387 |
| SYSU | CTH-v6-H-plain | 0.81000 ± 0.00336 | +0.12 ± 0.21 | 0.8071 / 0.8092 / 0.8137 | 0.7908 | 0.8304 |
| LEVIR | CTRL | 0.91495 ± 0.00008 | — | 0.9150 / 0.9149 / 0.9149 | 0.9087 | 0.9213 |
| LEVIR | MCS-E-plain | 0.91456 ± 0.00042 | −0.04 ± 0.04 | 0.9146 / 0.9141 / 0.9150 | 0.9119 | 0.9172 |
| LEVIR | MCS-H-plain | 0.91497 ± 0.00029 | +0.00 ± 0.02 | 0.9152 / 0.9147 / 0.9150 | 0.9104 | 0.9196 |
| LEVIR | CTH-v6-H-plain | 0.91483 ± 0.00049 | −0.01 ± 0.05 | 0.9151 / 0.9143 / 0.9151 | 0.9127 | 0.9170 |

- **解释**：P1 的单种子 8K SYSU 正向（+0.89/+0.86/+0.80 pp）在 40K×3 seeds 下回归到 +0.12…+0.18 pp，远低于 +0.5 pp 确认门；种子间 std（0.21–0.42 pp）与臂间差同量级 → 该正向是种子×预算噪声，不是稳定增益。LEVIR 四臂全在 ±0.05 pp 内（CTRL std 8e-5）。
- **工程一致性**：24/24 部署 max|Δp| ≤ 3.2e-6、logit ≤ 1.9e-5、二值翻转 0；best_epoch 范围 2–178（val 选模，存在选择偏差）。
- **最终判定**：P2 确认门（SYSU ≥ +0.5 pp 且 LEVIR ≥ −0.3 pp）**不通过 → NO-GO**，按方案 §14 归档：不进入 test，不开展部署替代；CTH-v6 / MCS 不再进入新训练。MCS 新算子与 M1–M6 自检/脚本可作为后续「可学习度量形变」研究的干净底座保留。
- 可选 D7 诊断（未做）：在 42 个 checkpoint 上输出分桶/证据消融/梯度/谱，用于解释噪声来源，但不改变本轮判定。

## 6. 产物与复现

- 本地仿真：`models_RepH/Simulation/MCS_Rep/`（`m1_geometry.py` … `m6_realbatch.py`、`run_all.py`、`results/`、`figures/`）。
- 训练/汇总/作图：`train_scripts/CASA-RepH/Run7_MCSRep/`（`pipeline.py`、`run_one.sh`、`jobs_P1.json`、`collect_p1.py`、`plot_p1.py`、`make_table.py`；P2：`jobs_P2.json`、`collect_p2.py`、`plot_p2.py`，`STAGE` 环境变量切换 P1/P2）。
- 代码：`models_RepH/Code/model/layers/mcs_geometry.py`、`mcs_rep.py`、`model/casa_net.py`、`models_RepH/Code/train_CASA.py`、`tools/calibrate_mcs.py`、`tools/diagnose_cth_v7.py`、`tools/profile_mcs.py`、`tests/test_mcs.py`。
- 服务器：`/home/yqwang/outputs/CASA-CD/CASA-RepH/Run7/`（18 个 P1 任务 + 24 个 P2 任务、`results/p1_summary.csv`、`results/p2_summary.csv`、`results/p2_means.csv`、`logs/pipeline_P2.log`）；汇总副本在 `Simulation/MCS_Rep/results/P1_cloud/p1_summary.csv` 与 `results/P2_cloud/p2_{summary,means}.csv`。
- 图表：`Simulation/MCS_Rep/figures/p1_val_f1.png`、`p1_deploy.png`（`plot_p1.py`）、`p2_val_f1.png`（`plot_p2.py`，3 种子均值±std + 逐种子散点）。

## 7. 局限与说明

- P1 是 8K 步、单 seed、val-only；没有 test 结果，不能称正式精度或稳定提升；`best_epoch` 在 val 上选，存在选择偏差。
- Manifest 的 `protocol` 字段沿用 `rep_h_v6_cth_v1` 常量（代码里统一 proto 常量未改），本轮臂由 `mcs_arm/cth_arm` 字段区分；实际配置以各任务 `run_manifest.json` 的 `mcs_arm/mcs_assets/mcs_scales/cth_arm` 为准。
- 未做 D7（分桶/消融）；P2 已完成（2026-12-16 06:58，24/24，val-only）；未测部署延迟（仅按方案 §8 的静态 MAC 口径）；未运行 I1 变体。
- P2 与 P1 均为 val 口径（`--val-only`，无 test loader），所有数字只代表 val 选模；不称正式精度。
- 本结论只对应 `models_RepH/Code` 的 v7 实现与 Run7 服务器结果；不涉及主模型/主线的任何改动。
