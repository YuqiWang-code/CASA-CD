# CASA-DualStream / Run6　GHPA 查询归一化、匹配校准、尺度证据加权与证据辅助监督

**目标仍是单模型、单次前向、阈值 0.5 的变化类全局 F1。** 阶段目标与 Run5 相同：LEVIR 过 91%，SYSU 过 83%。Run6 沿用 Run5 已归档的配方与评估口径，**不加载 Run5 权重续训**（主干从 ImageNet 初始化，其余模块重新初始化），**不重构主干、不改 MCCD-GP、不改 DCR、不改编码器/解码器**；只对双曲联合原型注意力（GHPA）做三处参数化修正，并给 `ALL` 臂增加一项训练期的证据辅助监督（不增加推理参数与推理分支），采用五臂、两库、同 seed 的对照结构。

**状态（2026-12-23，正式 10 组完成并归档）**：`models/` 与 `train_scripts/CASA-DualStream/Run6/` 已按 [首轮审核意见](Run6_方案与代码审核意见.txt) 与 [复审意见](Run6_方案与代码复审意见.txt) 完成两轮修订，本地 `models/test_CASA.py`、`models/test_data_pipeline.py`、`tools/tests`（18 项）、`validate.py` 与全新目录 `.tmp/run6_preflight_20261223` 下的 `prepare.py --fold-device cpu --allow-synthetic-data`（合成仅作本地 CPU 接线，`real_data_checked=false`）通过。Run6 runtime（base commit `e185190`，28 文件、bundle 221,781 bytes）于 2026-12-23 02:31 上传服务器；`wait_and_start.sh` 等待 xymao 外部 GPU1 占用结束后，于 05:13:50（UTC+8）通过真实数据 CUDA 预检（`readiness.json`: `passed=true`、`real_data_checked=true`、`server_ready=true`、`fold_device=cuda`、10 jobs）并启动 `pipeline.py`（3 槽、仅物理 GPU1）；10/10 于 21:04:24 完成（墙钟 15h50m34s），每任务恰有 1 个完整 `TEST RESULTS` 块、`exit_code=0`，逐图 `per_image_cm.npz`、`evaluation_manifest.json`、`run_manifest.json`、`deploy_check.json`、`result.json` 齐全。远端旧 runtime 的 compare 顶层 `protocol` 校验 bug 令 `pipeline_status.json` 把 10 组记入 failed（全部 exit_code=0）；当前工作树已修复该 bug 与F1 百分点显示，下载产物复核 `complete=true`、`issues=[]`。正式 test F1（LEVIR/SYSU，val 选模、`independent_test=true`、主阈值 0.5）：`WO_ATTN` 90.79/81.75%、`R6_QNORM` 90.79/81.69%、`R6_MATCH` 90.99/81.69%、`R6_SCALE` 90.90/81.70%、`ALL` 90.78/81.53%；实测部署 GFLOPs `WO_ATTN` 0.9423、其余 0.9566。完整结果、最佳轮、部署折叠/参数、选择来源、限制与归档路径见 §8 与根 [README.md](../../../../README.md)。§1.1 的 Run5 指标来自 Run5 已完成的完整 `TEST RESULTS` 块；其余固定权重的诊断探针只用于指导 Run6 设计，不能当作新的端到端测试结果；诊断脚本与产物在 `outputs/CASA-DualStream/Run5/analysis/run6_probe/` 与 `outputs/CASA-DualStream/Run6/<ARM>/<DATASET>/module_diagnostics.jsonl`（outputs 不入 git）。

| 设计 | Run5 ALL | Run6 ALL（本方案） |
|---|---|---|
| 查询构造 | $Q=L(\eta_M W_M\widehat M)$，$X=L(\eta_D r_{\rm att}|W_D\widehat D|)$，两路投影尺度无界、逐尺度独立学习 | 先归一化方向，再乘**有界**的可学习半径（初值 1.0，范围约 0.22–4.48）：$u_s=\rho_{M,s}\operatorname{unit}(W_M\widehat M_s)$，$v_s=\rho_{D,s}r_s\operatorname{unit}(|W_D\widehat D_s|)$ |
| 匹配锐度与中性先验 | 倒数匹配 $a_g^\pm=1/(m_gh_g^\pm)$，等价于固定逆温度 1、中性项权重恒为 1 | 每尺度可学习逆温度 $\beta_s$ 与中性偏移 $b_s$：$a_g^\pm=\exp(b_s-\beta_s(\log m_g+\log h_g^\pm))$，中性项仍为 1 |
| 尺度证据聚合 | $\tfrac14\sum_s U_s(e_s)$，四级等权 | 每尺度可学习权重 $w_s=\operatorname{softmax}(\lambda)_s$（初值 1/4），$E=\sum_s w_sU_s(e_s)$ |
| 原型与几何 | 自由空间坐标、Lorentz 提升、17 项联合归一化、±4 读出；初始化从 `N(0,1/16)` 抽样后逐原型归一到单位长度 | 沿用 Run5 的**单位长度初始化**（一次采样后归一化，随后自由学习；不共享半径、不改维度/组数/曲率/17项读出）；当前权重与 Run5 同类同初始化 |
| 监督与训练 | AdamW、EMA、两库增强、最高空间分辨率主输出 0.8/0.2 + guide 0.1 | 沿用全部训练配方；`ALL` 只新增训练期证据辅助项 $0.1L_{\rm ev}$，不新增推理参数、推理分支、阈值或后处理 |

**审核后的工作假设（2026-12-22 修订）。** Run5 中 GHPA 冻结读出的净影响很小（完整 val：SYSU `z0` 81.4395%、`z0+E` 81.4142%；LEVIR 91.3505%、91.3390%），独立训练后的 SYSU 精度损失大于召回收益（test `ALL−WO_ATTN` −0.446 pp，召回 +1.07 pp、精度 −2.11 pp）。现有证据**不足以**把“半径失衡、中性项过强、梯度不足”认定为已查明的三个原因；本方案只把它们作为可检验的工作假设。建议以 **`R6_SCALE` 为主要结构候选**，`ALL` 作为预先指定的 0.1 `L_ev` 辅助监督对照；以同轮、同库、val 选模、test 阈值 0.5 的变化类 F1 为主判据，证据 E 的幅值、相关性与梯度仅用于解释结果，不作主判据。MCCD-GP 未发现会导致数值或结构失效的硬伤，本轮不改，避免与 GHPA 的改动混淆归因。

---

## 1　Run5 正式结果与瓶颈定位

### 1.1　Run5 两库正式 test 结果

表来自 Run5 方案 §8.2（`casa_dualstream_run5_v1`，seed 2334，val 选模，`independent_test=true`，test 主阈值 0.5，完整 `TEST RESULTS`）。

| 臂 | 数据集 | Recall (%) | Precision (%) | OA (%) | F1 (%) | IoU (%) | Kappa (%) |
|---|---|---:|---:|---:|---:|---:|---:|
| ALL | LEVIR-CD-256 | 90.19 | 91.79 | 99.09 | **90.98** | 83.46 | 90.50 |
| ALL | SYSU-CD-256 | 80.97 | 82.91 | 91.58 | 81.93 | 69.39 | 76.44 |
| R4_SUP | LEVIR-CD-256 | 90.28 | 91.57 | 99.08 | 90.92 | 83.36 | 90.44 |
| R4_SUP | SYSU-CD-256 | 79.62 | 83.54 | 91.50 | 81.53 | 68.83 | 76.01 |
| TIED | LEVIR-CD-256 | 90.49 | 91.13 | 99.07 | 90.81 | 83.17 | 90.32 |
| TIED | SYSU-CD-256 | 79.82 | 83.38 | 91.49 | 81.56 | 68.87 | 76.03 |
| WO_ATTN | LEVIR-CD-256 | 89.69 | 91.85 | 99.07 | 90.76 | 83.08 | 90.27 |
| WO_ATTN | SYSU-CD-256 | 79.90 | 85.02 | 91.94 | **82.38** | 70.03 | 77.16 |

同轮配对差值（左 − 右，pp）：LEVIR `ALL−WO_ATTN +0.225`、`ALL−R4_SUP +0.061`、`ALL−TIED +0.174`；SYSU `ALL−WO_ATTN −0.446`、`ALL−R4_SUP +0.396`、`ALL−TIED +0.368`。最佳轮：LEVIR `ALL` EMA(132)、`R4_SUP` EMA(105)、`TIED` online(150)、`WO_ATTN` EMA(142)；SYSU 四臂均 online：`ALL`(7)、`R4_SUP`(8)、`TIED`(8)、`WO_ATTN`(12)。

**先排除一个误会：主干不是弱项。** 关闭整条注意力与 guide 的 `WO_ATTN` 在 LEVIR 有 90.76%、SYSU 有 82.38%（SYSU 反而是四臂最高），说明 MobileNetV2 + MCCD-GP + DualStreamFusion + DCR 已经能打；注意力的目标是**在保住 SYSU 召回的前提下减少误报、同时保留 LEVIR 已有的召回收益**，而不是用注意力替代解码器。Run5 中 LEVIR 四臂极差仅 0.225 pp，SYSU 所有注意力臂都低于 `WO_ATTN`，说明当前 GHPA 至少在 SYSU 上没有给出可辩护的净收益。

在完整 val 上检查同一模型 $z_0\to z_0+E$ 的配对决策时，可直接看四种翻转是否有利：令基线 $z_0$ 的 F1 为 $F_0$（0–1），$\Delta TP=FN\to TP-TP\to FN$，$\Delta FP=TN\to FP-FP\to TN$。同一批标签上

$$
F_1(z_0+E)>F_0\iff (2-F_0)\Delta TP>F_0\Delta FP .
$$

这同时区分“正负修正抵消”与“决策未变”，但并不单独回答独立训练的结构收益；结构主对照仍是 `R6_SCALE−WO_ATTN`。等召回/精度只在 val 上分析，选模仍只用 val，test 仅保留阈值 0.5 的最终口径。

### 1.2　冻结证据：$E$ 太弱、偏负、和 $z_0$ 几乎重合

对 Run5 的四份 test 权重在固定小样本上做冻结探针（`local_probe.json`，各库 test 前 64 张，CPU FP32，输入仅做验证/测试变换；**不是全库正式指标**）。记 $z$ 为融合后 logit，$z_0$ 为主头 logit，$E=z-z_0$。

| 数据集 / 臂 | $z_0$ std | $E$ 均值 | $E$ std | $E$ std / $z_0$ std | 仅 $z_0$ F1 (%) | $z_0+E$ F1 (%) |
|---|---:|---:|---:|---:|---:|---:|
| SYSU / ALL | 4.922 | −0.125 | 0.182 | 3.7% | 80.61 | 80.69 |
| SYSU / R4_SUP | 4.827 | −0.231 | 0.306 | 6.3% | 81.23 | 81.45 |
| LEVIR / ALL | 6.519 | −0.553 | 0.268 | 4.1% | 90.64 | 90.63 |
| LEVIR / R4_SUP | 5.890 | −0.839 | 0.431 | 7.3% | 89.90 | 89.93 |

主干 $z_0$ 的动态范围是 4.8–6.5 个 logit 单位，而注意力证据 $E$ 的 std 只有 0.18–0.43；两个库、两个注意力臂的 $E$ 均值都为负（−0.125 到 −0.839）。这些只是冻结观测，不能据此断言 SYSU 差距来源于证据偏负：独立训练模型之间 `ALL−WO_ATTN` 在 SYSU 是召回 +1.07 pp、精度 −2.11 pp、F1 −0.446 pp，而固定 Run5 `ALL` 权重在完整 val 上旁路 E 仅使 F1 升 0.0253 pp；前者比较两个独立训练模型，后者只改变同一模型的读出。并且 −0.125 是 logit 单位、−0.446 是百分点，数值量级不可直接比较。冻结观测可提示的只是：

- 对已经置信的主头像素，$E$ 几乎不可能跨过阈值，翻不动；
- 在边界/弱响应像素上，$E$ 的微小偏移可能把少量真正变化压成 FN；
- SYSU 注意力臂低于关掉注意力的 `WO_ATTN` 是正式配对结果，需由重新训练后的同轮对照判断能否修正；不能把其全部归因于 $E$ 偏负。

对冻结权重再做**不重训的读出重加权**（`attention_sweep.py`，仅 16 张 test 子样本）：逆温度 $\alpha$、公共 logit 偏置 $\beta$ 与输出增益 $g$ 的网格搜索在 SYSU 最佳只比 $z_0+E$ 高 0.031 pp（83.077→83.108，且最佳点落在偏强的 $\alpha=2,\beta=2.1$），LEVIR 最佳仅 89.263，低于仅主头 89.278。该小样本观察只说明没有找到稳定的推理端后处理收益，不足以单独证明训练参数化是根因；历史 test 子集结果只作已有观察，后续调参和对照使用 train/val，最终效果必须由重新训练的同轮实验判断。

#### 1.2.1　补充诊断：冻结权重的梯度/原型/半径探针（只作机制监控假设）

为给 Run6 的结构选择提供线索，2026-12-22 对 Run5 `ALL` 冻结权重补做了三项本地小样本诊断（`extra_diagnostics.py` / `extra_diagnostics.json`，8 张 val 图，CPU FP32，**不是正式指标**）。各项只用于检查实现与监控，不能单独作为“已查明瓶颈”或增益归因；主判据仍是端到端 val 选模的 test F1。

**（a）单次主输出 BCE 反向的按模块梯度范数**（`loss=F.binary_cross_entropy_with_logits(logits[0], Y)`；不同实现/精度下绝对值会变）：

| 库 / ALL | encoder | dual_tar | attention | attention 内 prototypes / proj_m / proj_d | decoder+head | attention / encoder |
|---|---:|---:|---:|---|---:|---:|
| SYSU | 5.8041 | 0.3166 | 0.0159 | 0.0041 / 0.0013 / 0.0152 | 1.7179 | 0.27% |
| LEVIR | 0.1249 | 0.0113 | 0.0010 | 0.0001 / 0.0001 / 0.0010 | 0.0745 | 0.80% |

该表只说明固定权重、单次反向下的总 L2 范数量级：注意力可学习参数约 4,104 个，编码器约 181 万个，L2 比会受参数量、损失缩放、训练阶段与优化器共同影响，**不能直接证明训练中注意力“梯度不足”或无法学习**。同样，$K$ 只与 $Q$ 比较、$P^\pm$ 只与 $X$ 比较，将内容空间的 $Q,K$ 同步正交旋转时模型输出不变而 $K$ 到 $P^\pm$ 的距离可改变，因此“$K$ 到 $P^+/P^-$ 等距”不能证明原型无类别语义；应改用同类查询的正负距离差及其对误报/漏检的区分能力判断。

**（b）冻结原型的双曲几何**（`ALL`，每尺度 8 组三点的均值；$d$ 为双曲测地距离，$c$ 为方向余弦）：

| 库 / 尺度 | $d(K,P^+)$ | $d(K,P^-)$ | $d(P^+,P^-)$ | $c(K,P^+)$ | $c(K,P^-)$ | $c(P^+,P^-)$ | $\|K\|/\|P^+\|/\|P^-\|$ |
|---|---:|---:|---:|---:|---:|---:|---|
| SYSU S1 | 1.418 | 1.341 | 1.383 | −0.146 | −0.059 | −0.058 | 0.99 / 1.07 / 1.01 |
| SYSU S2 | 1.370 | 1.292 | 1.431 | −0.008 | −0.065 | −0.168 | 1.03 / 1.13 / 0.93 |
| SYSU S3 | 1.376 | 1.318 | 1.442 | 0.086 | 0.026 | −0.124 | 1.09 / 1.15 / 0.96 |
| SYSU S4 | 1.469 | 1.222 | 1.461 | −0.120 | 0.161 | −0.141 | 1.05 / 1.11 / 1.01 |
| LEVIR S1 | 1.417 | 1.410 | 2.151 | −0.173 | 0.002 | −0.427 | 0.48 / 1.54 / 1.53 |
| LEVIR S2 | 1.710 | 1.572 | 1.975 | 0.048 | 0.074 | −0.419 | 1.50 / 1.51 / 1.25 |
| LEVIR S3 | 1.630 | 1.491 | 1.834 | −0.047 | −0.000 | −0.370 | 1.16 / 1.40 / 1.16 |
| LEVIR S4 | 1.458 | 1.239 | 1.488 | −0.088 | 0.135 | −0.186 | 1.04 / 1.13 / 0.99 |

表中原型方向与半径只反映这 8 张 val 图上的冻结读数，不能据此断言原型“无语义”或应当归一化。Run6 保持原型自由坐标与 17 项联合读出，并按审核恢复 Run5 的单位长度初始化（上表为 Run5 实际权重）；是否增加直接监督由 §4.4 的预注册 `ALL` 对照检验。

**（c）查询方向归一化探针的更正（2026-12-22 审核）**：旧探针 `extra_diagnostics.py` 第 23–24、116–117 行对 `[B,16,H,W]` 直接 `sum(-1)`，错误地按图像**宽度**归一化（S1/S4 分别跨 64/8 列），混入空间位置与分辨率；因此旧表中的“归一化后 `corr(E,z0)` 降至 0.63–0.71”属于维度错误，**撤回该结论**。正式 `HyperbolicJointAttention` 用 `dim=1` 按通道归一化，与设计一致。按通道重算（同一 8 张 val、同一 Run5 权重、$\rho=1$）并与完整 val 对照如下：

| 数据集 | 8 张 val：Run5 原式 | 8 张 val：旧探针按宽度（错误） | 8 张 val：按通道正确 | 8 张 val：按通道时 $E$ std | 完整 val：Run5 → 按通道 |
|---|---:|---:|---:|---:|---|
| SYSU | 0.8581 | 0.6594 | 0.8579 | 0.1505 | 0.8581 → 0.8591 |
| LEVIR | 0.8438 | 0.7075 | 0.8415 | 0.2327 | 0.7315 → 0.7246 |

按通道正确归一化后相关性基本不变（完整 val 两库变化都小于 0.007），没有“明显降低冗余”的证据；S1 的能量半径 $r_1=1$，归一化还会丢弃大部分投影模长信息。故本方案保留 $\rho=1$ 作为统一初值，但**不宣称它最优**；且 `R6_QNORM−WO_ATTN` 同时引入整条注意力与 guide，不能证明有界半径优于无界投影尺度（单因子有界半径对照不在本轮十组内）。完整 val 上仅改读出的 F1（%）如下（$\rho=1$、$\beta=1$、$b=0$，差异流保留 $r_s$；固定权重）：

| 数据集 | 图数 | 仅 $z_0$ | 原 $z_0+E$ | 双路归一化 | 仅内容归一化 |
|---|---:|---:|---:|---:|---:|
| SYSU | 4,000 | 81.4395 | 81.4142 | 81.4169 | 81.4132 |
| LEVIR | 1,024 | 91.3505 | 91.3390 | 91.3401 | 91.3405 |

冻结读出对 F1 的净影响很小，只反映当前权重；新结构必须靠重新训练后的同轮对照检验，不能用冻结探针宣称收益或失败。

### 1.3　冻结探针：中性项概率偏高，注意力接近均匀

对 Run5 `ALL` 权重取 16 张 test 图（`attention_stats.py`），统计每尺度 17 个候选（8 组正、8 组负、1 个中性）的 softmax 分布、查询半径和类别概率质量：

| 观测量（按 S1/S2/S3/S4） | SYSU ALL | LEVIR ALL |
|---|---|---|
| 注意力熵（最大 $\ln 17=2.833$） | 2.75 / 2.73 / 2.67 / 2.59 | 2.53 / 2.44 / 2.47 / 2.58 |
| 中性项概率 | 0.162 / 0.167 / 0.201 / 0.244 | 0.287 / 0.284 / 0.285 / 0.248 |
| 正类概率质量 | 0.404 / 0.427 / 0.377 / 0.342 | 0.296 / 0.295 / 0.273 / 0.328 |
| 负类概率质量 | 0.434 / 0.406 / 0.423 / 0.415 | 0.418 / 0.421 / 0.443 / 0.424 |
| 内容查询半径 $\|u_s\|$ | 0.443 / 0.742 / 0.805 / 1.189 | 0.193 / 0.763 / 1.121 / 1.239 |
| 差异查询半径 $\|v_s\|$ | 1.033 / 0.877 / 1.316 / 1.691 | **4.170** / 2.595 / 2.381 / 1.911 |

可以把这些数字直接还原成几何原因。Run5 的匹配权重

$$
a_g^\pm=\frac{1}{m_gh_g^\pm},\qquad m_g=H(Q,K_g)\ge1,\quad h_g^\pm=H(X,P_g^\pm)\ge1,\qquad Z=1+\sum_g(a_g^++a_g^-).
$$

Run5 公式下中性项 logit 为 0，而每个匹配项 $a_g^\pm\le1$，因此中性项是单个最大候选项（实测概率 0.162–0.287；其余 71.3%–83.8% 的质量仍分给正负两类）。16 个匹配项靠数量分摊了多数质量，但类内差异相对有限；更关键的是 $e_s=4(P^+-P^-)$ 是两类概率质量之差，$P^+,P^-$ 已是归一化概率时**不能再除一次 $Z$**。下列是冻结观测，不据此把每项现象都当作已证实原因：

- 表中 SYSU 有 3 个尺度负类质量高于正类（S2 为正类更高），LEVIR 4 个尺度均为负类更高；
- LEVIR S1 差异查询模长 4.17、内容查询 0.193，SYSU S1 内容查询 0.443；两库/尺度投影尺度差异大；
- 冻结观测可以提出“匹配校准与尺度聚合是否值得”的假设，但证据不足以断言中性项过强或查询半径失衡是 F1 下降的已查明原因。

**中性先验与温度的精确定义（审核补充）**：设 $c_j=\log m_j+\log h_j$，$j$ 遍历 16 个非中性匹配项，$S=\sum_j\exp(-\beta c_j)$，$q_j=\exp(-\beta c_j)/S$，则当前 17 项 softmax 可精确写成

$$
P_0=\frac{1}{1+e^{b}S},\qquad
e_s=4(1-P_0)\Big(\sum_{j\in+}q_j-\sum_{j\in-}q_j\Big).
$$

$b$ 只改变非中性候选的总质量；$\beta$ 增大时 16 项内部更集中，但在 $b$ 固定时 $S$ 不会增大，中性概率反而不降；$\beta,b$ 都不改变候选排序；$\beta=1,b=0$ 才严格还原 Run5 读出。尺度权重 $w_s$ 是跨全数据共享的 4 个标量，不能按图像或像素选择尺度，某个尺度 std 大也不代表它更可靠。

分尺度看 $e_s$ 的统计（`local_probe.json`，每项为 $e_s$ 的 (std, mean)，按 S1/S2/S3/S4）：

| 探针 | 尺度 1 | 尺度 2 | 尺度 3 | 尺度 4 |
|---|---|---|---|---|
| SYSU / ALL / test | (.176, −.124) | (.110, +.087) | (.242, −.171) | (.323, −.292) |
| LEVIR / ALL / test | (.410, −.571) | (.407, −.534) | (.330, −.686) | (.260, −.421) |
| SYSU / R4_SUP / test | (.130, −.070) | (.151, +.182) | **(.691, −.454)** | (.580, −.582) |
| LEVIR / R4_SUP / test | (.902, −1.226) | (.569, −.475) | **(.789, −1.146)** | (.261, −.507) |

四级证据的符号、幅度和信噪差异很大，固定 $1/4$ 等权会把强尺度与弱尺度混在一起；这是 Run6 加入可学习尺度权重的动机假设。注意 R4_SUP 的证据幅度比 ALL 大，但它的正式 F1 在 LEVIR/SYSU 分别为 90.92/81.53，低于 ALL 的 90.98/81.93；两者均为单 seed 单次观测，不能据此推断统计显著性或随机波动的“大小”。因此 Run6 **不回到 R4 读出**，而是在 ALL 的 17 项联合读出内部修参数化。

### 1.4　训练曲线与其它约束

- SYSU 四臂最佳轮都只有 7–12 轮（全部 online），之后继续训练 40,000 步但 val F1 不再创新高；LEVIR 最佳轮到 105–150。这说明 SYSU 的早期达峰/过拟合是**全臂共有的训练现象**，不是 GHPA 独有；Run6 沿用 Run5 的逐轮选模与配方，不用改变学习率/增强来“配合”注意力，以免无法归因。
- Run5 `ALL` 与 `WO_ATTN` 训练/部署参数差 4,169/4,104、部署 GFLOPs 差 0.0143（Run5 §8.1）。Run6 实测：`WO_ATTN` 0.942338 GFLOPs，`R6_QNORM/R6_MATCH/R6_SCALE/ALL` 均 0.956617 GFLOPs（四注意力臂较 `WO_ATTN` +0.014279，约 +1.52%；`fvcore` 支持算子口径，`unsupported_count` 17/21/22/23/23；输出见 `outputs/CASA-DualStream/Run6/analysis/flops/run6_deploy_flops.json`）。
- 两库均是单 seed；Run5 的差异不能当作统计显著结论。Run6 在**同配方同 seed**下以 `R6_SCALE` 为主要结构候选、`ALL` 为辅助监督对照；SYSU 上 Run5 最佳臂是关闭注意力的 `WO_ATTN`（82.38%），本轮必须把这一点作为同轮对照报告；保留五臂和十组预算以检验相邻对照的条件增量。

### 1.5　瓶颈归纳

以下保留为**待检验假设**，不是已定位的根因；审核结论是不能把冻结探针的幅值、相关性或总梯度范数直接当成 F1 下降的证明。

1. **匹配读出假设：** Run5 固定逆温度与中性先验使 17 项分布较平；每尺度 $\beta_s,b_s$ 作为读出校准候选，预期影响注意力锐度/弃权，但 $\beta$ 与 $b$ 的联合效应需按 $P_0=1/(1+e^bS)$ 检查，不能单独把中性概率变化当成功。
2. **查询模长假设：** Run5 两路投影尺度无界且两库差异大（LEVIR S1 差异 4.17、内容 0.19；SYSU S1 内容 0.44）；Run6 用单位方向 + 有界长度因子 $\rho$（初值 1.0），并保留能量半径 $r_s$。这是结构与优化假设，不预设方向归一化必然改善相关或 F1。
3. **尺度聚合假设：** 四尺度 $e_s$ 的分布不同；可学习全数据共享权重 $w_s$ 是否优于均匀 $1/4$ 需由 `R6_SCALE−R6_MATCH` 检验；单个尺度的 std 大不代表更可靠。
4. **辅助监督假设：** `L_ev` 会给原型、投影、β、b 直接梯度，但对尺度权重 $\lambda$ 的梯度为 0（$\lambda$ 只由融合主损失训练）；每库 64 张 val 按原序分 8 批测得 0.1 `L_ev` 相对 `L_seg` 的注意力参数梯度范数比中位数为 SYSU 0.66、LEVIR 3.15，说明权重 0.1 不代表梯度占比 10%，也可能压过主损失。`ALL` 只作为预注册辅助监督对照，不预设它优于 `R6_SCALE`。
5. **MCCD-GP 与继续方向：** `WO_ATTN` 在 SYSU 是 Run5 最高臂（82.38%），且 MCCD 数值/部署检查完整（§2）；Run6 不改 MCCD/DCR/增强，若 GHPA 改动仍不能提供可辩护净收益，应在后续轮次另设单因子实验，不把本轮失败直接归因于 MCCD。

---

## 2　MCCD-GP 硬伤审计（Run6 不做修改）

本节只回答“当前 MCCD 有没有硬伤、值不值得本轮改”，结论是**未发现硬伤，Run6 保持 `models/model/dual_tar.py` 的前向、初始化和参数完全不变**。

### 2.1　计算链路与结构图

```text
两期同尺度特征 a,b（C_s 通道，s=1..4：24 / 32 / 96 / 320）
        │
        ├─ S1（索引 0）：普通均值/差分
        │     m=(a+b)/2，d=a−b
        │     各自 1×1→64（无偏置）→ RMSNorm64 → M₁,D₁；r₁=1
        │
        ├─ S2、S3（索引 1、2）：MCCD 分解
        │     m=(a+b)/2，d=a−b，p=|a|−|b|
        │     C=sign(m)·ReLU(|m|−|d|/2)，R=m−C
        │       C ─1×1→32 ─┐ concat → RMSNorm64 → M_s
        │       R ─1×1→32 ─┘
        │       d ─1×1→32 → 分组 RMSNorm32 × gain × r_d ─┐ concat → D_s^local (64)
        │       p ─1×1→32 → 分组 RMSNorm32 × gain × r_p ─┘
        │     能量半径：r_d=√(2/C)·‖d‖/√(S+ε)，r_p 同理，
        │             r=√((‖d‖²+‖p‖²)/(C·(S+ε)))，S=(Σa²+Σb²)/C
        │
        └─ S4（索引 3）：普通均值/差分 + 能量半径缩放
              m/d 经 1×1→64 + RMSNorm64；D₄ ← r₄·D₄；r₄ 为合并能量半径
        │
        ▼ coarse→fine 差异传播（只对 D）
   D₄ ──Up(align_corners=False)──┐
                                ▼
   D₃ = RMSNorm(D₃^local + σ(g₂)·Align₃(Up(D₄)))，再乘局部 r₃（S3）
   D₂ = RMSNorm(D₂^local + σ(g₁)·Align₂(Up(D₃)))，再乘局部 r₂（S2）
   D₁ = RMSNorm(D₁^local + σ(g₀)·Align₁(Up(D₂)))       （S1 不乘半径）
   Align_s：depthwise 3×3，初始化为恒等（中心 1、其余 0）；
   g₀,g₁,g₂ 初值为 .25/.45/.80（logit 参数化）
        │
        ▼
   M₁..M₄, D₁..D₄（各 64 通道）、能量半径 r₁..r₄ → DualStreamFusion / GHPA-R6
```

### 2.2　逐项硬伤检查

| 检查项 | 结论和依据 |
|---|---|
| 分解恒等式 | `C=sign(m)·ReLU(|m|−|d|/2)`，`R=m−C`，按构造 $C+R=m$；`sign(0)=0` 时 $C=R=0$，与 $m=0$ 一致；无对不齐的符号或广播。 |
| 时相对称性 | $m$ 对两期交换不变；$d=a-b$ 与 $p=|a|-|b|$ 均反号，故 $|d|,|p|$ 不变；$C=\operatorname{sign}(m)\operatorname{ReLU}(|m|-|d|/2)$、$R=m-C$ 及能量半径与交换无关（故 $|p|$ 不变，而非 $p$ 不变）。结合 GHPA 的 $|W_D\widehat D|$ 后证据对两期交换对称。主路的 $D$ 保留符号，供解码器学习有时序方向的变化，属设计选择而非错误。 |
| 参数等量 | S2/S3 的 4 个 $1\times1$ 32 通道卷积为 $4\cdot32\cdot C=128C$ 权重，与普通分解的 2 个 64 通道卷积 $2\cdot64\cdot C=128C$ 相等；RMSNorm 增益同样复用 64 维。四级分解参数合计 **60,928**，MCCD 与普通分解参数完全相等。 |
| 能量半径有界 | 由 $\|d\|^2\le 2(\|a\|_2^2+\|b\|_2^2)=2CS$ 得 $r_d\le2$、$r_p\le2$、$r\le2$，无除零（$S+\varepsilon$，零输入走 `safe_norm`）。上界偏松（实际 S2–S4 的 $r_s$ 可达约 $\sqrt2$）；对 Run5 WO_ATTN 在 8 张 test 图上抽样：S1=1，S2–S4 半径落在 0.24–1.40（均值 0.83–1.15），未出现发散。注意 Run6 差异查询模长上界约为 $\rho_{D,\max}\sqrt2\approx6.34$，$4.48$ 只约束可学长度因子。 |
| 传播稳定性 | 含 3 个 3×3 depthwise 对齐卷积（`align_convs`，恒等初始化使初始传播无额外空间失真）和 3 个门控标量/3 个 RMSNorm；先上采样再 depthwise 对齐，局部项与门控传播项先相加再 RMSNorm，S2/S3 传播后乘本级局部半径以保持本尺度能量单位。反传有限，没有 NaN/Inf；参数总计 1,923（3 gate + 3×64 norm + 3×64×9 depthwise）。 |
| 部署一致性 | MCCD 只有 1×1 卷积、RMSNorm、插值和逐元素运算，无重参数化分支需要折叠；`switch_to_deploy` 空操作。Run5 部署检查最大误差 4.77e-7–1.37e-6，远低于 2e-4。 |
| 从消融结果看是否“坏” | Run5 `WO_ATTN`（保留 MCCD-GP、关注意力）在 LEVIR/SYSU 为 90.76/82.38；LEVIR 四臂极差 0.225 pp，SYSU 注意力臂反而更低。没有证据表明 MCCD 本身在数值上拖垮模型；关闭注意力的强基线说明先把 GHPA 修好更重要。 |

**不是硬伤、但可在未来单独验证的局限（Run6 不做）：**

1. S1 最高分辨率与 S4 的 M 仍走普通线性均值/差分投影；只有 S2/S3 使用 $C/R$ 内容条件分解。这可能损失高分辨率的“伪变化/阴影”内容判别，但改动会改变最高分辨率特征和全部下游模块，必须作为独立单因子实验。
2. 差异传播的门控是**每条传播边一个标量，共 3 个**（$\sigma(g_0),\sigma(g_1),\sigma(g_2)$；初值 0.25/0.45/0.80，非严格无门初始）；未来可尝试极小成本的每通道门控或对传播增益加约束，但会引入额外参数与新变量，不应与 Run6 的 GHPA 改动同时进行。
3. `sign(m)` 在 $m=0$ 的子梯度为 0；实际特征几乎不精确为 0，且已用 `safe_norm` 处理零能量；不构成数值风险。
4. 组内 RMSNorm 把 32 维两组各自标准化再乘能量半径；这是能量解耦的设计核心，未见尺度漂移或死亡通道。

**结论：** MCCD-GP 没有发现算术错误、参数不守恒、数值爆炸、部署不可折叠或梯度断链等硬伤；Run6 **不改 `dual_tar.py`，不改 S1–S4 的分解配置、传播门控和能量半径**。上述延后项留给 Run7 在 GHPA 修好后做单独消融，避免本轮多因子同时变而失去归因。

---

## 3　Run6 端到端前向结构

```text
两期 RGB (1×3×256²)
        │
        ▼
共享 MobileNetV2（ImageNet 预训练）
  → 四尺度特征对 (f_a,f_b)：24 / 32 / 96 / 320 通道，64² / 32² / 16² / 8²
        │
        ▼
MCCD-GP（§2，与 Run5 完全相同）
  M_s, D_s（各 64 通道） + 差异能量半径 r_s（S1=1）
        │
        ├──────────────────────────────┬──────────────────────────────────┐
         ▼                              ▼                                  ▼
 [M_s;D_s] 128 通道           GHPA-R6（单一模块，四尺度共享同一条 1×1      共享 guide 1×1：
        │                      投影与 guide；每尺度有各自的归一化参数、      |D̂|→1（仅训练）
        │                      原型和相应标量；见 §4）
        ▼                              │                                  │
 DualStreamFusion 128→64              ▼                                  ×0.1
  （1×1 无偏置，无 RMSNorm）        e_s（64²/32²/16²/8²）              面积 BCE
        │                              │
        ▼                       U_s 双线性上采样到 256²
 DCR 解码器（4 尺度深度可分离分支）           │
        │                       E = Σ_s w_s·U_s(e_s)
        ▼                       （R6_SCALE/ALL：w=softmax(λ)；R6_QNORM/R6_MATCH：w=1/4）
 共享 1×1 主头 → z₀,z₂,z₃,z₄
        │
        └──────────────► z = z₀ + E ──► sigmoid ──► 变化概率
                            │
                            └─ 仅训练：ALL 增加 L_ev=0.1·mean_s BCE(U_s(e_s),Y)
```

- 主干、MCCD、DualStreamFusion、DCR、主头、四尺度深监督、guide 的面积 BCE 全部与 Run5 相同；`WO_ATTN` 臂不构建 GHPA、不计算 guide，直接使用 $z_0$。
- `R6_QNORM`、`R6_MATCH`、`R6_SCALE`、`ALL` 都启用同一 GHPA-R6 类，仅按臂打开不同的可学习参数/损失（§4、§5）。`R6_QNORM` 与 Run5 `ALL` 的差异为查询方向归一化/有界半径重参数化；`R6_MATCH` 再加 β、b；`R6_SCALE` 再加尺度权重；`ALL` 在 `R6_SCALE` 基础上仅增加训练期证据 BCE 辅助损失（参数与 `R6_SCALE` 完全相同）。
- guide 头输入仍是 $\widehat D_s$ 的绝对值（`d_hat.abs()`），只提供面积辅助监督，不参与原型匹配或证据读出；`L_ev` 直接监督已有的 $e_s$（上采样到标签分辨率），是额外训练项，不进入部署图、不新增推理参数或推理算子。部署时删除 guide 的 65 个参数，其余新增标量保留。

---

## 4　GHPA-R6：四处局部改进

保留 Run5 的 17 项联合检索、Lorentz 内积、8 组 × 3 原型、±4/0 读出、guide 和"完整 Q、压缩 KV"的结构；只改动以下四处（前三处是结构参数化，第四处是仅训练用的辅助监督）。所有几何计算仍在 FP32 下进行。

### 4.1　修正一：查询方向归一化 + 有界可学习半径

**Run5 的做法：**

$$
Q_s=L(\eta_{M,s}W_M\widehat M_s),\qquad
X_s=L(\eta_{D,s}r_s|W_D\widehat D_s|),
\qquad \eta_{M,s},\eta_{D,s}=\exp(\text{proj\_log\_scale}_{s,\cdot}).
$$

$\eta$ 与输入投影幅度相乘后共同决定查询坐标模长。Run5 冻结权重观察到两库/两尺度模长差异大（§1.3：LEVIR S1 $\|v\|=4.17,\|u\|=0.193$；SYSU S1 $\|u\|=0.443）。这提示“无界投影尺度可能让不同尺度的匹配几何不一致”，但不能仅凭冻结读数断言它已造成精度损失；Run6 将其作为可检验的结构假设。

**Run6 改为先取方向、再乘独立有界半径：**

$$
u_s=\rho_{M,s}\,\operatorname{unit}(W_M\widehat M_s),\qquad
v_s=\rho_{D,s}\,r_s\,\operatorname{unit}(|W_D\widehat D_s|),
\qquad
Q_s=L(u_s),\quad X_s=L(v_s),
$$

其中

$$
\operatorname{unit}(x)=\frac{x}{\sqrt{\|x\|_2^2+\varepsilon}},\qquad \varepsilon=10^{-6},
$$

$$
\rho_{M,s},\rho_{D,s}=\exp\!\left(\operatorname{clamp}(\theta_{M,s},\theta_{D,s};\,-1.5,\,1.5)\right)\in[0.223,\,4.48],
$$

$\theta_{M,s},\theta_{D,s}$ 为替换原 `proj_log_scale` 的 8 个标量，**初值 $\log(1.0)=0$**，因此初始空间坐标模长为 1.0（差异分支再乘 $r_s$）。$r_s$ 仍由 MCCD 提供（S1 为 1），保留能量强度对分类的影响；绝对值仍放在 $W_D$ 之后，保持两期交换对称。单位空间向量 $k$ 的 Lorentz 提升为 $L(k)=(\sqrt2,k)$；带 $\varepsilon$ 的 `unit()` 在零输入处输出零（不是 NaN）。原型 $K_g,P_g^\pm$ 继续直接学习 16 维空间坐标，**初始化按审核恢复 Run5 的逐原型单位长度语义**（先按 `init_variance=1/16` 采样，再令每个原型 $(1,\mathbf{k})$ 在空间 16 维坐标归一化为单位向量；不注册额外 buffer、不改变部署参数或前向公式），保持自由坐标与正负类可分性，不把原型方向锁死。

**为什么初值取 1.0 而不是 0.5（2026-12-22 审核更正）：** 原稿依据旧探针“归一化使 corr 从 0.84–0.86 降到 0.63–0.71”不成立：旧探针错误地按宽度归一化（§1.2.1(c)），按通道更正后完整 val corr 基本不变（SYSU 0.8581→0.8591、LEVIR 0.7315→0.7246），该论证撤回。初值 1.0 仅作为与 Run5 模长量级相近、避免初始过度压缩的**设计先验**，不是已证明最优；也不把 $\rho$ 当作测地半径：$\rho$ 是 16 维空间坐标的长度因子，双曲测地半径是 $\operatorname{asinh}(\|u\|)$，Lorentz 内积对方向余弦的导数为 $-\|u\|\|k\|$，不能直接把 $\rho$ 代入 $\sinh$ 当灵敏度公式。实际差异查询模长还乘能量半径 $r_s$（S2–S4 的 $r_s$ 上界约 $\sqrt2$），$4.48$ 只约束可学长度因子，故差异查询模长上界约 $6.34$。由此：

- 用 **unit 方向**去掉逐像素、无界的投影幅度，把查询方向与尺度长度因子分开；
- 用**初值 1.0、逐尺度有界可学习长度因子**提供尺度自由度；`R6_QNORM−WO_ATTN` 同时增加整条 GHPA 与 guide，只检验整条注意力路径，不能单独证明有界半径优于无界投影尺度（十个任务不包含该单因子对照）；
- $r_s$ 继续保留 MCCD 的能量强度，方向归一化后不是完全丢失强度信息，但 $r_s$ 本身也是可学系统的函数，需在实验中观测。

参数个数与 Run5 的 `proj_log_scale` 完全相同（8 个），不增加预算。

### 4.2　修正二：每尺度可学习逆温度与中性先验

**Run5 的做法：** $a_g^\pm=1/(m_gh_g^\pm)=\exp(-[\log m_g+\log h_g^\pm])$，等价于逆温度固定为 1、中性项 logit 固定为 0。每个匹配项在数值上 $\le1$，中性项永远是单个最大候选项；模型没有可学参数把分布变尖，也无法在训练中决定"匹配项应当更容易胜过中性项"还是"应更保守"。

**Run6 对每尺度引入两个标量** $\beta_s$（逆温度）与 $b_s$（匹配相对于中性项的先验 logit 偏移）：

$$
m_g=\max(H(Q_s,K_g),1),\qquad
h_g^\pm=\max(H(X_s,P_g^\pm),1),
$$

$$
c_g^\pm=\log m_g+\log h_g^\pm,
\qquad
a_g^\pm=\exp\!\left(b_s-\beta_s c_g^\pm\right),\qquad a_0=1,
$$

$$
Z_s=1+\sum_{g=1}^{8}\left(a_g^++a_g^-\right),
\qquad
e_s=4\,\frac{\sum_{g=1}^{8}(a_g^+-a_g^-)}{Z_s}.
$$

这恰好是 17 个候选（8 正、8 负、1 中性）在同一组 logit 下的 softmax：设 $c_j$ 为 16 个非中性匹配项按正/负展开后的 $c_g^\pm$，softmax 输入精确为

$$
[\,b_s-\beta_s c_1,\ldots,b_s-\beta_s c_{16},\,0\,],
$$

匹配项 logit 为 $b_s-\beta_s c_g^\pm$，中性项 logit 为 0。因此 $e_s=4(P^+-P^-)\in(-4,4)$：

- $\beta_s=1$ 且 $b_s=0$ 时才严格还原同一查询下的 Run5 读出（$a_g^\pm=1/(m_gh_g^\pm)$）；初始化 $\beta_s=1,b_s=0$ 使新公式在给定归一化查询下从 Run5 的读出方式出发，不引入突变。
- $\beta_s>0$ 与公共偏置 $b_s$ 都不改变软 max 的相对形式，16 个匹配项之间仍按 $-c_j$ 排序、$b_s$ 对 16 项内部排序无影响；它们可以让匹配项相对中性项换位。单个匹配项超过中性项的条件是 $b_s>\beta_s c_j$；16 个匹配项的总质量超过中性项的条件是 $e^{b_s}\sum_j e^{-\beta_s c_j}>1$，$b_s>0$ 对后者既非充分也非必要。$\beta_s>1$ 在 $b_s$ 固定时使 $S=\sum_j e^{-\beta_s c_j}$ 变小、$P_0=1/(1+e^{b_s}S)$ 变大，通常**提高**中性质量，而不是自动压过中性项，必须与 $b_s$ 联合解释。中性项仍无参数、不产生额外特征图。
- 参数化与初始化：
  $$
  \beta_s=\exp\!\left(\operatorname{clamp}(\gamma_s,-\ln4,\ln4)\right)\in[0.25,4],\quad \gamma_s\text{ 初值 }0,
  $$
  $$
  b_s=2\tanh(\delta_s/2)\in(-2,2),\quad \delta_s\text{ 初值 }0.
  $$
  这两个界限防止训练早期温度/先验发散；在初值附近梯度非零，不依赖硬饱和。
- 与 Run5 的读出上限关系：Run5 因为 $a\le1$ 有 $|e_s|\le32/9\approx3.56$；Run6 允许 $b_s>0$ 后 $|e_s|<4$。这是本轮需要说明的一个轻微上限放宽（仍严格小于 4，且 $b_s\in(-2,2)$ 保证不溢出）；主头 $|z_0|\ge4$ 的像素仍不可能被注意力单独翻转，风险可控。
- 只对 `R6_MATCH`、`R6_SCALE` 与 `ALL` 分配这 8 个参数（4 个 $\gamma_s$ + 4 个 $\delta_s$）；`R6_QNORM` 固定 $\beta=1,b=0$，不创建参数，以保持可精确对比的层内消融。若启用 §4.4 的 `L_ev`，它直接作用于 $e_s$，可为同尺度的原型、投影、$\beta_s,b_s$ 提供额外梯度；但 `L_ev` 不经过尺度权重 $w_s$，对 $\lambda_s$ 的梯度严格为 0，不能声称辅助监督训练了尺度权重。

**为什么不拆成内容/差异两支温度或每原型温度：** 当前每尺度只用 2 个标量分别调整匹配项相对尺度（$\beta_s$）和相对中性项（$b_s$），先检验“联合校准是否有条件增量”；拆两支会增加 4 参数并引入额外消融，每原型温度则会增加 32–48 个参数并提高过拟合风险。这符合“局部优化、不要重构”的原则。

### 4.3　修正三：尺度证据的可学习权重

**Run5：** $E=\tfrac14\sum_s U_s(e_s)$，四尺度等权平均。§1.3 的冻结读数中各级 $e_s$ 的 std 和均值差异大（例如 LEVIR R4_SUP S3 std 0.789，S4 0.261；SYSU R4_SUP S3 0.691，S1 0.130），提示等权平均可能让贡献偏向某些尺度；这是待检验的尺度聚合假设，不是已查明的误差原因。

**Run6 对 `R6_SCALE` 与 `ALL` 臂加入 4 个尺度 logit** $\lambda_s$（初值 0）：

$$
w_s=\operatorname{softmax}(\lambda)_s,\qquad
E=\sum_{s=1}^{4}w_s\,U_s(e_s),\qquad z=z_0+E.
$$

- $w_s\ge0$、$\sum_sw_s=1$，初值为均匀 $1/4$，因此初始 $E$ 与等权平均完全一致；它为原有四张证据图重新分配贡献，不增加特征图。
- 由于每个 $|e_s|<4$（凸组合仍 $<4$），$|E|<4$ 的残差安全上界保持不变；不需要额外的输出 gate、缩放或校准分支。
- `R6_QNORM` 与 `R6_MATCH` 固定 $w_s=1/4$（不创建 $\lambda$），`R6_SCALE` 与 `ALL` 学这 4 个参数。这样 `R6_SCALE−R6_MATCH` 单独衡量尺度权重的增量；`ALL−R6_SCALE` 则只衡量 §4.4 的证据辅助损失（两者参数完全相同）。

### 4.4　修正四：训练期证据辅助监督（EVL，只作用于 ALL）

**动机与证据边界：** §1.2.1 的冻结诊断只提供机制线索：单次主损失反向的注意力参数梯度明显弱于编码器；每库已有 64 张 val 按原序分 8 批测得 0.1 $L_{\rm ev}$ 与实际 $L_{\rm seg}$ 在注意力参数上的梯度范数比中位数为 SYSU 0.66、LEVIR 3.15（余弦中位数 0.012、0.120，排除 guide），说明 0.1 的损失权重**不代表只贡献 10% 的梯度**，LEVIR 上辅助梯度有可能占主导。Run6 因此在 `ALL` 臂增加一项只作用于已有 $e_s$ 的训练期 BCE 辅助损失，作为预先指定的辅助监督对照；它不新增任何参数、推理算子或部署张量，是否带来净收益由 `ALL−R6_SCALE` 的 val-selected test F1 判断。

**定义：** 对四个尺度的证据图 $e_s\in(-4,4)$ 先按主路径的同一方式双线性上采样到标签分辨率，再与原始二值标签 $Y$ 计算逐像素 BCE：

$$
L_{\rm ev}
=\frac{1}{4}\sum_{s=1}^{4}
\operatorname{BCEWithLogits}\!\left(U_s(e_s),\,Y\right),
\qquad
L_{\rm total}=L_{\rm seg}+0.1L_{\rm guide}+0.1L_{\rm ev}
\quad(\text{仅 ALL}).
$$

- `L_ev` 直接把 $e_s$ 当作证据 logit 监督，目标符号和平滑程度由现有 $U_s$、±4 读出自然给出；权重 0.1 与 guide 相同量级，可通过 `--evidence-weight` 配置，但 Run6 主实验固定为 0.1、不逐库调参。`train_CASA.py` 省略该参数时按臂解析（`ALL` 取 0.1，其余臂取 0）；显式传入时按实际值记录 `requested_evidence_weight` 与 `active_evidence_weight`（`WO_ATTN` 非零直接拒绝）。官方 `run_one.py` 对 `ALL` 显式传 0.1、其余臂传 0。
- 该损失只通过已有的 `auxiliary["evidence_logits"]` 进入训练循环；`WO_ATTN` 没有证据图，其余臂默认权重为 0、不计算该损失。仅 `ALL` 与 `R6_SCALE` 参数完全相同，以 `ALL−R6_SCALE` 单独衡量训练期证据辅助损失的增量。
- 训练损失改成 `L_seg + 0.1 L_guide + 0.1 L_ev`，但验证/测试损失仍用原来的分割损失评估（不改变 `evaluate`/选模口径）；部署时 $L_{\rm ev}$、guide 和所有辅助分支都不参与前向。
- **可检验预期与计算图：** `L_ev` 直接给原型、$W_M/W_D$、上下文 RMSNorm、$\beta_s,b_s$ 提供与标签对齐的梯度；`scale_logits` 只出现在 $E=\sum w_s U_s(e_s)$ 的融合输入中，$L_{\rm ev}$ 不经 $w_s$，故 $\partial L_{\rm ev}/\partial\lambda=0$，尺度权重仍只由融合主损失学习，保留这一梯度分工。辅助损失是否让 `ALL` 的 $E$ 校准得更好、或反而重复主头/压过主损失，均由同轮 `ALL−R6_SCALE` 与诊断判断，不预设净收益。
- **主要风险：** $L_{\rm ev}$ 可能把 $e_s$ 学成第二个分割头而与 $z_0$ 重复，或让 $E$ 幅度过大压过 $z_0$。约束是 $|e_s|<4$、$|E|<4$、权重 0.1、且 `ALL`/`R6_SCALE` 同参数可直接比较；训练中监控 $E$ 与 $z_0$ 的相关、std 比、翻转 pixel 数和 $z_0$ 单独 F1。若出现 $E$ 主导导致 F1 下降，只记录诊断并按方案调整后续轮次权重，**不在 test 上改参/调阈值**。

### 4.5　GHPA-R6 完整流程与参数化

```text
每尺度 s（1..4），输入 M_s, D_s (64 通道)，r_s：
─────────────────────────────────────────────────────────────────────────────
  M_s ──RMSNorm──► W_M (1×1, 64→16) ──unit()──× ρ_{M,s} ──► u_s ──L(u)──► Q_s
 D_s ──RMSNorm──► W_D (1×1, 64→16) ──|·|─unit()─× ρ_{D,s}×r_s ──► v_s ──L(v)──► X_s

 可学习原型（8 组 × 3，16 维自由坐标；初值：N(0,1/16) 抽样后逐原型空间坐标归一化为单位长度）：
   K_g = L(k_g),  P_g⁺ = L(p_g⁺),  P_g⁻ = L(p_g⁻),  g=1..8

  每个位置 i：
    m_g   = max(H(Q_i, K_g), 1)
    h_g±  = max(H(X_i, P_g±), 1)
    c_g±  = log m_g + log h_g±
    a_g±  = exp( b_s − β_s · c_g± )            中性项 a₀ = 1
    Z_s   = 1 + Σ_g (a_g⁺ + a_g⁻)
    e_s   = 4 · Σ_g (a_g⁺ − a_g⁻) / Z_s       ∈ (−4, 4)

 参数（按臂启用）：
   θ_{M,s}, θ_{D,s}（query_log_radius，8 个，初值 log 1.0，clamp [−1.5,1.5]）
   γ_s（match_log_scale，4 个，初值 0；β_s=exp(clamp(γ_s,−ln4,ln4))）
   δ_s（match_bias，4 个，初值 0；b_s=2·tanh(δ_s/2)）
   λ_s（scale_logits，4 个，初值 0；w_s=softmax(λ)_s）

 证据输出：
   e_1..e_4 ──U_s 双线性上采样(align_corners=False) 到 256²──► E = Σ_s w_s·U_s(e_s)
   z = z₀ + E  ──► sigmoid ──► 变化概率

 训练专用：guide_s = Conv1×1(64→1)(|D̂_s|)，L_guide = BCE(area_head, area_target)，权重 0.1
 训练专用（仅 ALL）：L_ev = (1/4) Σ_s BCEWithLogits(U_s(e_s), Y)，权重 0.1
 部署：删除 guide；其余全部保留，无重参数化折叠项
─────────────────────────────────────────────────────────────────────────────
```

**步长/初始化不变性说明：** `R6_QNORM`、`R6_MATCH`、`R6_SCALE`、`ALL` 的 $(\beta,b,w)$ 在初始化时分别是 $(1,0,1/4)$；因此四臂在**未更新参数时**的前向读取值相同（等价于只用新的归一化查询与半径），而 `L_ev` 只在 `ALL` 的训练损失中出现，不改变初始前向。这不是缺陷，而是与 Run5 的 TIED/ALL 同源初始化约定一致：新增标量从恒等映射出发，训练开始后其梯度驱动分化和消融；测试/预检需要显式验证"初始化等价 + 一步更新后输出分离 + 新参数梯度非零"，并单独检查 `ALL` 的 `L_ev` 梯度。

### 4.6　明确不改、不加的内容

- **原型**：仍为 8 组 × 3 个 16 维自由坐标，共 1,536 个参数；初始化按 Run5 语义先以 N(0,1/16) 抽样并逐向量单位化，随后前向不做原型归一化、不共享正负半径、不增减组数/维度/曲率。
- **检索公式骨架**：保留完整 Q、16 个正负匹配项 + 1 个中性项、同一归一化和 ±4 读出；不回到 R4 的组内 softmax，不做每类各自归一化（会使固定值读出恒为零，Run5 §3.4 的恒等关系仍适用）。
- **MCCD、DCR、融合层、编码器**：零改动；`deep supervision` 权重、`guide` 权重、训练增强、AdamW、EMA、选模全部保持 Run5 设置。
- **不增加**：独立的证据分类头/校准分支、边界辅助损失、额外解码器/特征层、测试时阈值搜索、per-image 后处理，也不训练时修改选模阈值。唯一新增训练项是 §4.4 对既有 $e_s$ 的 BCE 辅助损失（权重 0.1，仅 `ALL`，不增加推理参数/算子）；所有新增推理参数均是可解释的逐尺度标量：8 个半径 + 8 个匹配校准 + 4 个尺度权重。

---

## 5　Run6 训练配方与五臂

### 5.1　配方（主体与 Run5 相同）

为避免多因子混杂，Run6 **只替换 GHPA 类、证据组合方式，并给 `ALL` 加训练期证据辅助损失**；其余训练配置逐项沿用 Run5 §4–§5：

- 两库官方 train 全量端到端训练，val 选模，test 固定阈值 0.5；`selection_split=val`、`independent_test=true`；seed 与 attention seed 均为 2334。训练 seed/样本顺序/增强随机序列/选模同 Run5。
- 监督：`WO_ATTN` 为 $L_{\rm seg}$；`R6_QNORM`/`R6_MATCH`/`R6_SCALE` 为 $L=L_{\rm seg}+0.1L_{\rm guide}$；`ALL` 额外加训练期证据监督 $0.1L_{\rm ev}$（§4.4），即 $L=L_{\rm seg}+0.1L_{\rm guide}+0.1L_{\rm ev}$。`L_ev` 只从已有 `auxiliary["evidence_logits"]` 计算，不改变验证/测试损失函数与选模口径；融合输出与原始主头按 Run5 在**最高空间分辨率主输出**处拆分训练（SYSU 0.8/0.2，LEVIR 1.2/0.3）；主输出至 S4 权重 SYSU (1,1,1,1)，LEVIR (1.5,1,1,0.5)；四级辅助头深监督不变。
- 优化器 AdamW，$\beta=(0.9,0.99)$，$\epsilon=10^{-8}$；编码器/主体/注意力卷积权重衰减 0.01，其他注意力参数（Run6 的半径/匹配/尺度权重共 20 个标量，替换原 8 个投影尺度参数、净增 12 个）权重衰减 0；主体峰值学习率 $5\times10^{-4}$（SYSU 编码器倍率 0.25，LEVIR 倍率 1.0），200 步线性 warmup，后接 $(1-\text{step}/\text{total})^{0.9}$ 多项式衰减；batch 32，请求 40,000 步，按整轮上限执行。`L_ev` 不新增优化器参数；`--evidence-weight` 默认按臂解析（省略时 `ALL`=0.1、其余=0；显式值按实际记录并校验 `WO_ATTN`=0），官方 `run_one.py` 对 `ALL` 显式传 0.1、其余传 0。
- 两库 EMA 0.997、第 200 步起更新；每轮同时比较 online/EMA 的 val F1@0.5，同分优先 online，同类同分取较晚轮；训练增强、SYSU 前景裁剪 / LEVIR 建筑裁剪、光度分支全部不变。
- 监控值（不参与选模）：新参数初值/终值 $\rho_{M,s},\rho_{D,s},\beta_s,b_s,w_s$，每尺度 $e_s$ 的均值/std/条件熵、中性概率 $P_0$ 与正负类概率质量、`attention_entropy`/`content_probability`、`content_balance`（注意 `content_balance=mean(P^+−P^-)=mean(e_s)/4`，仍含中性质量影响，不代表去掉中性归一化后的正负分离），固定 val 批上 $z_0$ 与融合 $z$ 的 `z0_counts/fused_counts` 与 `flips{tp_to_fn,fn_to_tp,fp_to_tn,tn_to_fp}`、`image_mean_counts`、`means`（`z0_std/evidence_std/std比/correlation/evidence_abs` 及按标签的 `evidence_positive/evidence_negative` 均值），注意力/编码器梯度范数比（说明梯度来源为 online 训练），原型间几何（$d(K,P^\pm),d(P^+,P^-)$ 与原型余弦）、`L_ev/L_seg/L_guide` 分项。诊断 loss 标注来源为 online 训练轮均值，模型标签与梯度来源分别标注；最终入选权重只对完整 val 再做一次配对统计；写入 `module_diagnostics.jsonl`/分析目录，不外推为按标签准确率、分尺度翻转率或查询到正负原型余弦差，也不作为 test 调参依据。

### 5.2　五臂、参数预算与十组任务

每库五臂，均保留 MCCD-GP、DualStreamFusion 与 DCR；建议协议 **`casa_dualstream_run6_v1`**。

| 顺序（展示） | 臂 | GHPA 配置 | 训练参数 | 部署参数 | 相对 WO_ATTN 新增（训练/部署） |
|---|---|---|---:|---:|---:|
| 01 / 06 | `WO_ATTN` | 无注意力、无 guide | 1,988,943 | 1,951,364 | — |
| 02 / 07 | `R6_QNORM` | 归一化查询+有界半径；β=1,b=0；w=1/4；无 L_ev | 1,993,112 | 1,955,468 | 4,169 / 4,104 |
| 03 / 08 | `R6_MATCH` | `R6_QNORM` + 学习 β_s,b_s；w=1/4；无 L_ev | 1,993,120 | 1,955,476 | 4,177 / 4,112 |
| 04 / 09 | `R6_SCALE` | `R6_QNORM` + 学习 β_s,b_s + 学习 w_s；无 L_ev | 1,993,124 | 1,955,480 | 4,181 / 4,116 |
| 05 / 10 | **`ALL`** | `R6_SCALE` + 训练期 L_ev（权重 0.1） | **1,993,124** | **1,955,480** | 4,181 / 4,116 |

- 核对：`R6_QNORM` 的 4,169 个注意力训练参数 = RMSNorm 512 + 投影 2,048 + 原型 1,536 + 半径 8 + guide 65；部署删除 guide 后 4,104。`R6_MATCH` 加密 8 个标量，`R6_SCALE`/`ALL` 再加 4 个尺度权重；**`ALL` 与 `R6_SCALE` 参数完全相同**（`L_ev` 无参数），两者只差训练损失，`ALL` 不是参数更多的模型。`WO_ATTN` 与 `R6_QNORM` 的参数量与 Run5 `WO_ATTN`、`ALL` 相同（但 `R6_QNORM` 的参数语义已改变，跨轮只作参考）；Run6 `ALL` 比 Run5 `ALL` 只多 12 个可训练/部署标量。
- GFLOPs 已按项目口径在 `casacd` 环境用 `fvcore==0.1.5.post20221221`、部署折叠、FP32、batch 1、两期 $1\times3\times256^2$ 实测：`WO_ATTN` 0.942338、`R6_QNORM`/`R6_MATCH`/`R6_SCALE`/`ALL` 均 0.956617 GFLOPs；该口径只统计 fvcore 支持算子（`unsupported_count` 17/21/22/23/23），不表示真实延迟或完整算术量。实测 JSON 见 `outputs/CASA-DualStream/Run6/analysis/flops/run6_deploy_flops.json`。
- 编号/比较顺序：`WO_ATTN` 用于同轮基线和整条注意力路径的净价值；`R6_QNORM−WO_ATTN` 同时增加整条 GHPA（归一化查询版）与 guide，只能回答“加入该注意力路径有没有净收益”，不能单独证明查询归一化；`R6_MATCH−R6_QNORM` 检验 β/b（修正二）；`R6_SCALE−R6_MATCH` 检验尺度权重（修正三）；`ALL−R6_SCALE` 检验训练期证据监督（修正四，参数相同）。以 `R6_SCALE` 为主要结构候选、`ALL` 为辅助监督对照；跨轮 Run5 `ALL` 与 Run5 最佳臂（SYSU 为 `WO_ATTN` 82.38%）只作参考，不做同轮严格归因。
- 10 组任务映射：`WO_ATTN/R6_QNORM/R6_MATCH/R6_SCALE/ALL × LEVIR/SYSU`（01–05 LEVIR、06–10 SYSU），已于 2026-12-23 05:13:50–21:04:24（UTC+8）在服务器物理 GPU1 三槽完成；沿用 Run5 独立 runtime/预检/调度/归档流程，未覆盖 Run5 冻结 runtime。训练后已按项目约定更新根 `README.md`、`models/README.md`、`docs/experiment_metrics.xlsx`、Run6 TXT 快照与本文件 §8 正式结果（见 §8.1）。

---

## 6　实现接口与验证计划

> 本节是 Run6 的实现接口与验证计划；截至 2026-12-23 已按[首轮审核意见](Run6_方案与代码审核意见.txt)与[复审意见](Run6_方案与代码复审意见.txt)完成两轮实现、工具/预检修订、本地 CPU 验证与正式 10 组训练/归档（`models/` 当前树协议 `casa_dualstream_run6_v1`；`train_scripts/CASA-DualStream/Run6/` 为五臂/10 jobs；未修改任何历史轮次 runtime）。本文件 §8.1 记录正式指标、实测 GFLOPs、最佳轮与归档；§1.1 的 Run5 指标仍为已归档正式结果。

| 位置 | Run6 改动 |
|---|---|
| `models/model/layers/hyperbolic_attention.py` | 在 `HyperbolicJointAttention`（或新的 R6 类，旧 R4/ TIED 可按项目归档策略移除）中：删除 `proj_log_scale`；新增 `query_log_radius [4,2]`（**初值 log 1.0**，clamp [−1.5,1.5]）；实现 §4.1 的 `unit()` 归一化与 `|W_D D̂|` 归一化；按臂创建 `match_log_scale [4]`、`match_bias [4]`、`scale_logits [4]`（初值均 0，`R6_QNORM` 不创建后两者，`R6_MATCH` 不创建 `scale_logits`，`R6_SCALE`/`ALL` 全创建）；`forward` 输出四尺度 $e_s$、`evidence_logits` 和 `evidence_weights()`（或把权重放入 auxiliary），保留 `guide` 和 `switch_to_deploy` 删除 guide 的逻辑。 |
| `models/model/casa_net.py` | `ARMS = ("WO_ATTN","R6_QNORM","R6_MATCH","R6_SCALE","ALL")`（按运行脚本顺序）；构造 GHPA-R6 并传入臂标志；将 `_mean_maps` 改为 `_weighted_maps`：`E=Σ_s w_s U_s(e_s)`，均匀臂用 $w=1/4$；保持 `z0`、`evidence_mean`（改为加权后的最终 $E$，兼容旧字段名）、`evidence_logits`、`guide_logits` 的 aux 入口；`WO_ATTN` 不创建注意力；除 `evidence` 加权外不改变主路径。 |
| `models/train_CASA.py` | 改协议为 `casa_dualstream_run6_v1`、五臂 choices/默认参数；新增 `--evidence-weight`（默认 `None`，按臂解析：`ALL`=0.1/其余=0，显式值（含 0）覆盖并记录来源）；`config.evidence_weight()` 复用 `EVIDENCE_WEIGHT`；`training_losses` 在 `auxiliary["evidence_logits"]` 存在且权重 >0 时增加 `1 * weight * mean_s BCEWithLogits(U_s(e_s), Y)`（默认 `ALL` 权重 0.1），其余臂与 Run5 损失严格一致；确认新标量进入 `attention_no_decay` 组；`arch.json`/`run_manifest.json`/`build_module_config` 按实际生效权重生成 evidence/guide 文案并记录臂、协议、参数数、请求/生效权重、来源与 `L_ev` 目标，R6_MATCH 记录匹配校准生效公式；`--selection-split test` 时注明 test 参与选模；`WO_ATTN` 的顶层目标按实际主头监督记录；训练/选模/EMA/增强/输出格式除 `L_ev` 外不改。 |
| `models/test_CASA.py` / `test_data_pipeline.py` | 增补 §6.1 的公式/参数/边界/对称性/无操作守卫测试；数据管线测试只做回归。 |
| `train_scripts/CASA-DualStream/Run6/` | 复制 Run5 的 11 个脚本（`config.py`、调度、预检、bootstrap、收集等）并改协议、Run6 路径、五臂/10 jobs，其中 `ALL` 的 evidence_weight=0.1、其余为 0；使用新的 Run6 runtime，保留 Run5 runtime 冻结。 |
| 文档与快照 | 已完成两轮修订与正式运行同步：`models/README.md`、`models/SOURCES.md`、`train_scripts/CASA-DualStream/Run6/README.md`、根 `README.md`、`AGENTS.md`、本文件 §6/§8、`.codex/STATE.md`、`docs/experiment_metrics.xlsx`（590 条数据行、137 行含 FLOPs）与 `docs/temporary/CASA-DualStream/Run6/models_and_metrics_CASA-DualStream_Run6.txt`（14 源码文件 + 590 指标行）。outputs/权重/凭据不入 git。 |

### 6.1　必须通过的形式化检查（本地 + 服务器预检）

按项目约定，Run6 新代码在启动正式训练前必须同时满足：

1. **参数计数**：五臂训练/部署参数严格等于 §5.2（`WO_ATTN` 1,988,943/1,951,364；`R6_QNORM` 1,993,112/1,955,468；`R6_MATCH` 1,993,120/1,955,476；`R6_SCALE` 与 `ALL` 均为 1,993,124/1,955,480）；部署后 guide 65 个参数删除，其余新增标量保留；`ALL` 与 `R6_SCALE` 参数逐项相同。
2. **公式等价与数值稳定**：
   - `R6_QNORM` 在归一化查询下与显式 17 项 softmax（$\beta=1,b=0$）的 $e_s$ 最大误差 $\le10^{-6}$；
   - `R6_MATCH` 的显式 logit 形式 `softmax(concat(Σ a±, 1))` 与 $4(P^+-P^-)$ 一致；检验 $\beta\in[0.25,4]$、$b\in(-2,2)$、$|e_s|<4$、缩放后 $|E|<4$（随机输入和极端 logit 两种）；
   - `unit()` 在零向量附近无 NaN/Inf，FP32 几何计算；`query_log_radius` 初值检查输出半径=1.0，clamp 后半径∈[0.223,4.48]；两期交换后 $E$ 的最大绝对差经固定输入检查为 0（引导头和 $|W_D\widehat D|$ 保持对称）；
   - `L_ev`：对 `ALL`，`U_s(e_s)` 上采样到标签尺寸后与目标算 BCE 必须有穷且梯度非零；`evidence_weight=0` 时 `training_losses` 与 Run5/无 `L_ev` 分支逐位一致；`WO_ATTN` 不计算 `L_ev`；验证/测试损失路径不变；
   - 梯度：`query_log_radius`、`match_log_scale`、`match_bias`、`scale_logits`（各自启用的臂）、原型、投影、RMSNorm、guide 在初始化时梯度有限且非零；至少检查 96 个原型坐标梯度非零；同时检查 `ALL` 下 `evidence_logits` 经 `L_ev` 的梯度与原型坐标非零。
3. **初始化等价与分离**：四个注意力臂在初始化时因 $(\beta=1,b=0,w=1/4)$ 而前向一致（同 Run5 TIED/ALL 的约定），必须在测试中记录这一等价；执行一步训练（或给新标量加入微小扰动）后，`R6_MATCH` 与 `R6_QNORM`、`R6_SCALE` 与 `R6_MATCH`、`ALL` 与 `R6_SCALE` 的输出必须出现非零差异（`ALL` 还须检查 `L_ev` 的训练总损失与非零权重一致），且新参数确实更新。
4. **无操作守卫**：打开 GHPA-R6 与 `WO_ATTN` 的输出差异非零；替换/新增模块的对照注入输出差异非零；MCCD/注意力的 no-op 检查沿用 Run5，不依赖零初始化。
5. **部署折叠一致性**：`switch_to_deploy()` 后严格 FP32 折叠最大差 ≤ $2\times10^{-4}$（预计与 Run5 同量级，仍以实测为准），二值预测差 0；guide 已删除，无新增折叠算子。
6. **训练 smoke 与兼容**：五臂 × 两库各一真实步前向/反向/优化器步（`ALL` 使用 `evidence_weight=0.1`，其余 0）、优化器分组检查（新标量在 `attention_no_decay`，权重衰减 0）、EMA 一步、增强报告/续训计数与逐图 TP/FP/FN 保存回归通过；`prepare.py --fold-device cuda` 仅用物理 GPU1 与真实数据，加载正式 `C.PRETRAINED`、执行正式首步学习率调度、复用正式逻辑写读固定 val 首批 `per_image_cm.npz` 与 `evaluation_manifest.json`（test 查入口）并记录 `real_data_checked=true`、`server_ready=true`，预检通过后才启动 `pipeline.py`。本地 `--allow-synthetic-data` 只作 CPU 接线回归，产出 `real_data_checked=false`、`server_ready=false`，pipeline 拒绝据此启动。
7. **诊断输出**：每轮/每库把 §5.1 的注意力统计、半径、β/b/w、分尺度证据、梯度比例、原型几何、`L_ev/L_seg/L_guide` 分项及 `model_kind` 写入分析产物；诊断须在固定 val 批次与记录标签一致的 online/EMA 模型上同次前向取得，训练期 loss 标 `online_training_epoch_mean`；续训从 checkpoint 计数重建增强报告、截断未完成诊断尾部并去重；不参与选模，也绝不根据 test 改公式/阈值。
8. **数据与脚本覆盖回归**：`R6_MATCH` 元数据必须记录实际 `exp(b_s−β_s c_g)`；`--evidence-weight` 省略/显式覆盖（含显式 0）与 `WO_ATTN` 非零拒绝；非均匀尺度权重、`return_aux=False` 与 `True` 预测一致性、`L_ev` 对 `scale_logits` 无梯度、交换两期后 `ALL` 的 `E` 最大差为 0、恢复/诊断/逐图保存回归；真实库数据（非仅合成）至少一次 CPU/GPU 前向反传、逐图 `per_image_cm.npz` 与评估清单落盘；下载脚本覆盖 `.jsonl/.npz`，Excel 重建后保留历史 `FLOPs(G)`，compare/collect 校验十组完整、六指标一致、逐图复算与源码归档绑定。

### 6.2　Run6 不修改的验证基线

`models/dataset/`、`dual_tar.py`、`mobilenet_v2.py`、`str_dcr.py`、`str_reparam.py`、`metric_tool.py` 保持 Run5 行为；`test_CASA.py`/`test_data_pipeline.py` 中原有的 Run5 数据、MCCD、解码器、部署折叠回归必须继续全部通过。Run6 的改动应能用 `git diff --stat` 限定在 GHPA、`casa_net.py`、`train_CASA.py`、测试、Run6 脚本和文档内，若出现主干文件改动需重新评估是否仍在“局部优化”范围内。

---

## 7　预期收益、判定标准与风险

### 7.1　预期机制（不是保证的数值）

1. **归一化查询 + 半径初值 1.0** 把查询方向与无界投影尺度解耦，并保留归一化后的能量半径 $r_s$。审核更正后的完整 val 冻结读出显示按通道归一化并不明显降低 `corr(E,z0)`（仅变化 <0.007），因此不再假设它会减少主头冗余；1.0 只是设计先验。重训后看 `R6_QNORM−WO_ATTN`（整条注意力+guide 的净效应，不是 QNORM 单独效应）。
2. **$\beta_s,b_s$** 让每尺度能调整匹配项之间（$\beta$）及相对中性先验（$b$）的 softmax 分配；两者作用可耦合，$\beta$ 增大在 $b$ 固定时通常提高中性概率，故不能单独把“中性质量下降”作为成功。观察 `R6_MATCH−R6_QNORM` 的端到端 F1 和校准诊断。
3. **尺度权重** 主要候选为 `R6_SCALE`：仅 4 个全数据共享标量，不能按图像/像素自适应；`R6_SCALE−R6_MATCH` 检验尺度聚合是否有条件增量。若权重集中到单一尺度或不出增益，应如实报告，不把改善归因于“自适应选择”。
4. **证据辅助监督（EVL）** 预期提高证据梯度（但 0.1 权重在 LEVIR 的相对梯度范数可大于主损失），可能加剧与主头重复或压过主损失；`ALL` 预注册为这一辅助监督的对照，用 `ALL−R6_SCALE` 判断是否值得使用。无论正负只据同轮 val 选模后的 test F1 下结论。
5. MCCD-GP、DCR、融合层、增强/优化器设置保持不变（除 `ALL` 的 `L_ev` 与统一原型初始化），因此 `R6_VAR−WO_ATTN`（同轮）可作为整条注意力路径净收益，但单 seed、单库设置不作显著性/普遍性宣称；与 Run5 的跨轮差值只作参考。

### 7.2　判定标准

- **主判定**：以同轮同库、val 选模、固定 test 阈值 0.5 的全局变化类 F1 为主：先看主要结构候选 `R6_SCALE` 相对 `WO_ATTN` 的净变化，以及 `ALL−R6_SCALE` 的辅助监督对照；同时报告与 Run5 `ALL` 及 Run5 最佳臂（SYSU 为 `WO_ATTN` 82.38%）的跨轮参考差值（阶段目标是 SYSU 83%、LEVIR 91%）。若两库中 `WO_ATTN` 仍高于所有注意力臂，则不能宣称 GHPA 的净收益已被证明。
- **消融判定**：`R6_QNORM−WO_ATTN`（整条 GHPA+guide，非 QNORM 单因子）、`R6_MATCH−R6_QNORM`（β/b 条件增量）、`R6_SCALE−R6_MATCH`（尺度权重条件增量）、`ALL−R6_SCALE`（参数相同的辅助损失对照）逐级判断；某级无增量时保留该事实，不把多级叠加的差值冒充单因子收益；也保留五臂 10 组预算，不为本轮额外加臂。
- **正式报告**：只取完整 `TEST RESULTS` 块与 test 逐图 TP/FP/FN；报告 F1、R/P、OA、IoU、Kappa、参数量/GFLOPs（实测后）、最佳轮、val 工作点曲线；交叉引用同轮的 `WO_ATTN` 与 Run5 结果，但不把 test 用于选模或阈值优化。
- **失败即诊断，不追改 test**：若某臂不升，先查同批/同模型的诊断（权重、$P_0$/β/b、$E$ 幅值、翻转像素、梯度比），但**不预设根因**，也不在 test 上调参或阈值；合理负结果与无增量如实报告。

### 7.3　风险与应对

- **过度自信/饱和**：$b_s>0$、$\beta_s>1$ 和 `L_ev` 都可能让 $e_s$ 接近 ±4，边界小目标被过度平滑或整体翻转；风险被 $\beta\in[0.25,4]$、$b\in(-2,2)$、$|E|<4$、`L_ev` 权重 0.1 约束，但训练中仍可能学向边界。监控 $e_s$ 的 std、$E$ 与 $z_0$ 的 std 比/相关、翻转像素、SYSU 边界召回和 LEVIR 空图 FP；若大面积翻转或 $E$ 幅度接近上限，先分析诊断，不在 test 上调参。
- **证据监督与主头重复**：`L_ev` 可能把 $e_s$ 训成第二个分割头，导致 `ALL` 只是重复 $z_0$ 而不增加互补信息，或反过来压过 $z_0$；用 `ALL−R6_SCALE`、`z0` 单独 F1 vs 融合 F1、$E$ 与 $z_0$ 相关与梯度比例判断。若重复或过强，Run6 保持 0.1 不变并如实报告，后续轮次再按单因子调权重；不在 test 上改。
- **尺度权重塌缩**：softmax 可能把权重集中到一个尺度，丢失多尺度互补；$|E|<4$ 安全但有容量损失。保留均匀消融和逐尺度诊断作为判据；若塌缩，后续可加极小的权重熵正则或温度，但**不作为 Run6 预设改动**，避免引入新的调参因子。
- **训练动力学变化**：查询归一化改变了梯度尺度和几何分布；有界长度因子是设计选择，初值 1.0 与 Run5 模长量级相近，旧稿关于 0.5 与 1.0 的角度信息比较随错误宽度归一化探针一并撤回，本轮不设该单因子对照，需监控早期 val 曲线和半径终值。`L_ev` 只在 `ALL` 中启用，训练损失权重 0.1；Run6 不随之更改学习率/EMA/增强，以免无法分离归因；按 Run5 既有早期选模应对 SYSU 早峰。
- **主干/MCCD 上限**：若 GHPA 改动后仍无法超过 `WO_ATTN`，只能说明该修改未证明净收益，**不能据此认定瓶颈在 MCCD 或编码器**；后续若要检验 MCCD，须另设同轮单因子实验，而不是在本轮把 MCCD 和注意力一起改大。
- **范围与泛化限制**：本轮只有 LEVIR/SYSU，WHU/CDD 未训练；仅单 seed 2334，无方差/显著性检验；GFLOPs 已实测（fvcore 支持算子口径）；小样本探针只用于选择设计，不得当作正式指标。WHU/CDD 的 Run6 结果不在本方案承诺范围内。

---

## 8　参考、诊断产物与复现入口

- Run5 方案与正式结果：[Run5 方案 §8](../Run5/DualStream_Run5_GHPA与两库训练方案.md)、[Run5 TXT 快照](../Run5/models_and_metrics_CASA-DualStream_Run5.txt)、根 [README.md](../../../../README.md)、[实验指标表](../../../experiment_metrics.xlsx)。
- 当前模型代码：[hyperbolic_attention.py](../../../../models/model/layers/hyperbolic_attention.py)、[casa_net.py](../../../../models/model/casa_net.py)、[dual_tar.py](../../../../models/model/dual_tar.py)、[train_CASA.py](../../../../models/train_CASA.py)。
- Run5 正式日志与逐图结果：本地 `outputs/CASA-DualStream/Run5/<ARM>/<DATASET>/`（`train_log.txt`、`result.json`、`operating_point.json` 等标准产物，无 `per_image_cm.npz`）；逐图 npz 实际在 `outputs/CASA-DualStream/Run5/analysis/run6_probe/per_image_cm/<ARM>_<DATASET>.npz`。服务器正式目录 `/home/yqwang/outputs/CASA-CD/CASA-DualStream/Run5/`，权重 `/share_datasets/yqwang/checkpoints/CASA-CD/CASA-DualStream/Run5/`。
- 本轮诊断脚本与产物（outputs，不入 git）：`outputs/CASA-DualStream/Run5/analysis/run6_probe/probe_local.py`、`local_probe.json`（64 图/库的 z0、E、分尺度统计）、`attention_stats.py`（16 图/库的熵、中性概率、半径、类别质量）、`attention_sweep.py`（冻结读出重加权探针）、`extra_diagnostics.py`/`extra_diagnostics.json`（8 图/库的按模块梯度、原型几何、固定半径查询扫描）。`extra_diagnostics.py` 是沿用错误宽度归一化假设的历史探针，**不能**复现本文件修正后的统计表；归档模型须从 Run5/runtime/models 导入。这些均是**固定小样本冻结诊断**，不等价于端到端重训结果；历史 test 子集只作已有观察，后续调参/对照使用 train/val。
### 8.1　Run6 正式结果与归档（2026-12-23）

- **运行**：协议 `casa_dualstream_run6_v1`、seed 2334、`selection_split=val`、`independent_test=true`、test 主阈值 0.5。五臂均保留 MCCD-GP 与 DCR；`WO_ATTN` 关闭注意力与 guide；`R6_QNORM` 为按通道归一化查询方向+有界半径；`R6_MATCH` 加每尺度 β/b；`R6_SCALE` 加每尺度 softmax 尺度权重；`ALL` 与 `R6_SCALE` 参数相同，训练期另加 `0.1 L_ev`。沿用 Run5 的两库深监督、编码器倍率、互斥增强、AdamW、两库 EMA（.997、step 200 起）与逐轮 val 选模。
- **时间线（UTC+8）**：2026-12-23 02:31 runtime 上传；02:34:09 等待 GPU1；05:13:50 真实数据 CUDA 预检通过并启动 `pipeline.py`；21:04:24 全部任务完成（10/10、`exit_code=0`，10 个完整 `TEST RESULTS` 块，墙钟 15h50m34s）。部署折叠最大差 3.58e-7–1.13e-6、二值差 0（≤2e-4）；逐图 `per_image_cm.npz` 已由 `compare.py` 复算 TP/FP/FN 通过。
- **正式 test 指标（完整 `TEST RESULTS` 块；F1/R/P/OA/IoU/Kappa）**：

| 数据集 | 臂 | 选模来源@最佳轮 | 选中 val F1 | F1 | Recall | Precision | OA | IoU | Kappa | 训练/部署参数 | GFLOPs |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| LEVIR | `WO_ATTN` | ema@114 | 0.91323 | **0.90792** | 0.89947 | 0.91653 | 0.99071 | 0.83137 | 0.90302 | 1,988,943 / 1,951,364 | 0.9423 |
| LEVIR | `R6_QNORM` | online@156 | 0.91380 | 0.90788 | 0.89607 | 0.92002 | 0.99074 | 0.83131 | 0.90301 | 1,993,112 / 1,955,468 | 0.9566 |
| LEVIR | `R6_MATCH` | ema@136 | 0.91188 | **0.90985** | 0.90268 | 0.91714 | 0.99089 | 0.83461 | 0.90505 | 1,993,120 / 1,955,476 | 0.9566 |
| LEVIR | `R6_SCALE` | ema@107 | 0.91270 | 0.90902 | 0.90115 | 0.91702 | 0.99081 | 0.83321 | 0.90418 | 1,993,124 / 1,955,480 | 0.9566 |
| LEVIR | `ALL` | online@112 | 0.91366 | 0.90777 | 0.89911 | 0.91660 | 0.99069 | 0.83112 | 0.90287 | 1,993,124 / 1,955,480 | 0.9566 |
| SYSU | `WO_ATTN` | ema@12 | 0.81284 | **0.81755** | 0.76917 | 0.87242 | 0.91904 | 0.69140 | 0.76579 | 1,988,943 / 1,951,364 | 0.9423 |
| SYSU | `R6_QNORM` | online@7 | 0.81312 | 0.81686 | 0.80508 | 0.82898 | 0.91487 | 0.69041 | 0.76142 | 1,993,112 / 1,955,468 | 0.9566 |
| SYSU | `R6_MATCH` | online@8 | 0.81367 | 0.81693 | 0.80450 | 0.82975 | 0.91497 | 0.69052 | 0.76157 | 1,993,120 / 1,955,476 | 0.9566 |
| SYSU | `R6_SCALE` | online@8 | 0.81170 | 0.81704 | 0.80931 | 0.82493 | 0.91453 | 0.69068 | 0.76129 | 1,993,124 / 1,955,480 | 0.9566 |
| SYSU | `ALL` | online@7 | 0.81361 | 0.81528 | 0.80018 | 0.83097 | 0.91449 | 0.68817 | 0.75968 | 1,993,124 / 1,955,480 | 0.9566 |

- **同轮配对差（百分点，原始 F1 差 ×100，由 `compare.py` 生成）**：LEVIR/SYSU：`ALL−WO_ATTN` −0.015/−0.226；`ALL−R6_SCALE` −0.124/−0.176；`ALL−R6_QNORM` −0.011/−0.157；`R6_SCALE−WO_ATTN` +0.110/−0.050；`R6_SCALE−R6_MATCH` −0.083/+0.011；`R6_MATCH−R6_QNORM` +0.197/+0.007；`R6_QNORM−WO_ATTN` −0.004/−0.069。两库五臂极差 0.208/0.226 pp；LEVIR 四注意力臂与 `WO_ATTN` 的差均很小（单 seed 不构成显著性结论），SYSU 各注意力结构臂均未超过关闭注意力的 `WO_ATTN`。`R6_MATCH` 为 LEVIR 观测最高、`WO_ATTN` 为 SYSU 最高；主要结构候选 `R6_SCALE` 相对 `WO_ATTN` 在 LEVIR +0.110 pp、SYSU −0.050 pp，证据辅助 `ALL` 低于 `R6_SCALE`，不能宣称结构/辅助监督带来可辩护净收益。两库均未达阶段目标（91%/83%），且仅单 seed、只有 LEVIR/SYSU；不以 test 调参/选阈值，跨轮仅参考。
- **GFLOPs 实测口径**：`fvcore==0.1.5.post20221221`、`switch_to_deploy()` 后部署图、FP32、batch=1、输入两期 1×3×256×256，`1 MAC=1 FLOP`，返回 `flops` 已是 GFLOPs；该口径只统计 fvcore 支持算子，`unsupported_count` 依 `WO_ATTN/R6_QNORM/R6_MATCH/R6_SCALE/ALL` 为 17/21/22/23/23（各臂支持算子集合不同，数值不表示真实延迟）。结果：`WO_ATTN` 0.942338、`R6_QNORM`/`R6_MATCH`/`R6_SCALE`/`ALL` 均为 0.956617 GFLOPs；R6 四注意力臂较 `WO_ATTN` +0.014279（约 +1.52%）。实测 JSON：
  `outputs/CASA-DualStream/Run6/analysis/flops/run6_deploy_flops.json`（已同步本地，outputs 不入 git）。
- **归档产物**：本地 `outputs/CASA-DualStream/Run6/<ARM>/<DATASET>/`（`train_log.txt`、`result.json`、`evaluation_manifest.json`、`per_image_cm.npz`、`run_manifest.json`、`arch.json`、`deploy_check.json`、`module_diagnostics.jsonl` 等）；汇总 `outputs/CASA-DualStream/Run6/comparison.json`/`comparison.md`、`analysis/flops/run6_deploy_flops.json`；服务器根 `/home/yqwang/outputs/CASA-CD/CASA-DualStream/Run6/`（runtime `e185190` 保持冻结，含 readiness/pipeline 日志）。文档：`docs/temporary/CASA-DualStream/Run6/models_and_metrics_CASA-DualStream_Run6.txt`（14 源码文件 + 590 指标行快照）、`docs/experiment_metrics.xlsx`（590 条数据行，137 行含 FLOPs，Run6 10 行含完整指标/参数/GFLOPs）、根 `README.md` Run6 小节、`models/README.md`、`train_scripts/CASA-DualStream/Run6/README.md` 与 `.codex/STATE.md`。Run5 runtime 与归档保持冻结，未覆盖、未重跑。
- **诊断与限制**：正式产物中的 `selected_evidence` 为固定 val 全量（LEVIR 1024 图/32 批、SYSU 4000 图/125 批）加载最佳权重结果，`module_diagnostics.jsonl` 记录训练期采样；含 `z0_counts`/`fused_counts` 的 TP/FP/FN/TN、四类翻转、image-level 均值、E/z0 均值与标准差/相关、原型几何等，只作机制诊断，不作提升判据。`ALL` 的 `L_ev` 仅在训练期生效（`evidence_weight=0.1`，其它臂为 0 且无证据目标）；`R6_SCALE` 与 `ALL` 参数量相同。诊断说明与字段边界见 §5.1；复核脚本与产物路径：
  - 原始 model/test：`models/test_CASA.py`、`models/test_data_pipeline.py`、`models/README.md`、`models/SOURCES.md`；
  - Run6 脚本/调度/验证：`train_scripts/CASA-DualStream/Run6/config.py`、`prepare.py`、`pipeline.py`、`wait_and_start.sh`、`validate.py`、`bootstrap.py`、`collect_results.py`、`compare.py`、`run_one.py`、`environment.sh`、`environment_probe.py`、`README.md`；
  - Run5 冻结归档参考与探针：[Run5 方案 §8](../Run5/DualStream_Run5_GHPA与两库训练方案.md)、[Run5 TXT 快照](../Run5/models_and_metrics_CASA-DualStream_Run5.txt)、`outputs/CASA-DualStream/Run5/analysis/run6_probe/`（历史固定权重诊断，不能复现 §6 修正统计表）。
- **局限**：仅 LEVIR/SYSU、单 seed 2334，WHU/CDD 未训练；无多 seed/方差/显著性检验；GFLOPs 为 fvcore 支持算子口径；诊断均为历史或本轮观测，不能据此断言因果机制；`compare.py` 的项目协议校验/百分点显示修复已进入当前工作树，远端冻结 runtime `e185190` 中仍为旧版（其 `pipeline_status.json` 的 failed 列表是 bug 产物；10 组实际 exit_code=0 且下载产物复核通过）。

- **后续维护**：正式结果只从完整 `TEST RESULTS` 块生成；如需重跑 `extract_metrics_to_excel.py`，应在之后按 `outputs/CASA-DualStream/Run6/analysis/flops/run6_deploy_flops.json` 回填 Run6 10 行 FLOPs 并重新生成/核对 TXT 快照。Run6 runtime `e185190` 与 Run5 runtime 均保持冻结；如未来复测，必须使用新的 runtime 并保留本次归档。