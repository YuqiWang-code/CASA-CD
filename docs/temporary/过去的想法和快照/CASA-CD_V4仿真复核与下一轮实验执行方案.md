# CASA-CD：V4 仿真复核、问题修复与下一轮实验执行方案

> 版本：2026-11-26，基准仓库 `YuqiWang-code/CASA-CD`，main@`38c7342cb2789d80f5c375a9f52e858ff6b3b8ba`。本文件是下一轮的科研执行任务书，而不是新实验结果。优先于旧版任务书中与本文件冲突的部分；保留历史实验及原始日志。本文所列新增实验、阈值与实现建议均为待执行设计。

## 0. 本轮任务与最终目标

CASA-CD 当前任务为普通 RGB 双时相遥感影像的全监督二值变化检测，目标是在 LEVIR-CD-256、SYSU-CD-256、WHU-CD-256、CDD-CD-256 上兼顾检测性能和真实部署效率。当前 CASA-MinorGoal Run10 的主要检索机制是 ManifoldContext（下文也称 HRA），不是早期 Poincaré 版 HyperbolicCompressedQKV。此次讨论严格对应当前 Lorentz 实现，历史结果不得直接混用。

**本轮最重要的目标不是继续证明半径有无语义，而是确定有限 K/V 原型压缩造成的任务损失，并验证双曲几何是否提供了超过欧氏方法的独立贡献。**

本轮执行顺序：

1. P0：核实 V4 运行口径，修复 S7b 的重复缩放和一致性检查，重新生成真实特征诊断（S7c）。
2. P0：在原 checkpoint 上实施 S9a 的 K/V 池化独立反事实；同时完成真实距离、温度、V 聚合的归因。优先于复杂自适应结构开发。
3. P0：实施 S8b 真实特征的同预算、自适应原型划分，重点比较 K 驱动与 V 驱动的分配，并通过 S9b 追踪实际预测。
4. P1：S13a-1 的支持度先验反事实及 S13a-0 的真实公式梯度验证；不将 bug 修复包装成论文创新。
5. P1：完成已有 C2c/C3b/R1b/R2b 中仍影响结论的最小修复。停止扩展纯抽象几何的实验矩阵。
6. P2：根据以上证据决定是否需要 S10（几何适用条件）、S11（联合失真机制）或 S12（流形局部卷积）。不得在尚无证据时同时开启。

当前任务仅授权诊断与仿真实验设计。执行者如未获得新的明确训练授权，不启动新一轮训练、不停止活动队列、不改写冻结 runtime、不覆盖 checkpoint、不使用 test 做任何选样、调参、机制选择或反事实比较。可以在独立工具目录实现诊断，不修改活动训练模型。

## 1. 当前模型与必须统一的数学口径

### 1.1 数据流及现有配置

按基准提交的 `models/model/layers/hyperbolic_context.py`、`manifold_context.py`、`pyramid_context.py`、`class_pooling.py` 与 `train_scripts/CASA-MinorGoal/Run10/config.py`：

```text
RGB A/B → 共享编码器/HFEA → TAR 融合特征 T_s + 时相差分 D_s
                     ├─ LN(T_s) → qk 投影 → Q（保留所选尺度全部查询位置）
                     └─ LN(D_s) → guide sigmoid → p_s
                                ├─ p_s 与 1-p_s → 类条件分配权重
                                ├─ qk 投影 → K 成员 → Lorentz 池化 → K 原型
                                ├─ v 投影 → V 成员 → Lorentz 池化 → V 原型
                                └─ 同分配权重的内容均值 → prototype_occupancy
Q,K + temperature + support + source_bias → logits → softmax
  → Lorentz V 聚合 → retrieved / discrepancy / gate / level → update
  → gamma_context × update + 原特征 + local residual → DCR → 预测
```

四级特征空间尺寸为 64²、32²、16²、8²；当前配置 heads=1、head_dim=32。R_FULL 四尺度全部 Q；R_RES 仅后两尺度 Q；R_COMPACT 四尺度 Q、32 个 KV 原型；R_LEAN 仅后两尺度 Q、32 个 KV 原型。R_FULL/R_RES 的每尺度网格为 8/4/4/4，总区域数 112，总原型数 224；R_COMPACT/R_LEAN 为 2/2/2/2，总区域数 16，总原型数 32。每个区域一对 change/background 原型，顺序为 `[r0c0,r0c1,r1c0,r1c1,...]`，其中源码 `class_assignments` 第 0 类对应 p，第 1 类对应 1-p。不能把数字类编号当作标签 0=背景、1=变化而直接使用。

Run10 四个检索臂的池化和注意力 V 聚合均设置为 Lorentz。R_FULL/R_RES 使用名义 mass；R_COMPACT/R_LEAN 使用 confidence，因此历史跨臂结果同时受预算、检索尺度和先验影响，不能直接归因于单个变量。当前源码中的 ManifoldContext `support_term` 会覆盖父类产生的 support：非 confidence 分支实际使用独立 `support_head` 的 pooled sigmoid，不等于 ESS 或真实类别质量。

### 1.2 半径和坐标：只能缩放一次

令投影原始向量为 a，实际送入 Lift 的空间向量为 z。曲率 -1 下：

$$L(z)=(\sqrt{1+\|z\|_2^2},z),\quad \rho(z)=\operatorname{asinh}(\|z\|_2).$$

| 张量 | 实际几何坐标 z | 半径计算 |
|---|---|---|
| Q | qk(LN(T))/√d | asinh(norm(z)) |
| K member | qk(LN(D))/√d | asinh(norm(z)) |
| K proto | Lorentz 重心的空间分量 | asinh(norm(z)) |
| V member | v(LN(D))，不除 √d | asinh(norm(z)) |
| V proto | Lorentz 重心的空间分量 | asinh(norm(z)) |

`asinh(norm(a)/sqrt(d))` 仅适用于尚未缩放的 Q/K 原始投影 a；禁止用于已经 Lift 或已缩放的 z。V 原始投影不走 Q/K 缩放路径。Lorentz 空间分量不是原点 Log 映射后的切向向量。

对非负权重 w，令 $M=\sum_i w_i$，$X_i=L(z_i)$，$S=\sum_iw_iX_i$，则 Lorentz 重心空间坐标为：

$$c_H=S_{1:}/\sqrt{S_0^2-\|S_{1:}\|^2}.$$

当权重归一化且所有成员半径相同为 ρ 时，$A=\|\sum_iw_i u_i\|$，$u_i=z_i/\|z_i\|$，有 $\rho_{pool}=\operatorname{atanh}(A\tanh\rho)$。它只在等半径条件下精确成立；方向不一致会导致收缩，但收缩不是语义信息丢失的充分条件。

真实注意力 logits：

$$\ell_{qi}=-d^2(q,k_i)/(2\tau_{s,h}^2)+\log(s_i)+b_{h,s,t}-\log N_t,$$

其中 $s_i$ 是 support，t 是源尺度，$N_t$ 是该源尺度的实际原型数，$\tau_{s,h}$ 从 checkpoint 提取，不固定套用 0.4696。H/E 对照均以同一 z 空间坐标为基础，使用平方距离。当前源码 `aggregate` 的 Lorentz V 聚合是对 $L(v_i)$ 加权并归一化，再取空间坐标，而非 Log 映射。不得替换成不同坐标形式却仍称为只改几何。

## 2. 已有实验结论：哪些成立，哪些必须撤回

本节数值均来自仓库已有日志与报告，未独立重跑。具体源码问题在第 3 节逐项列出。

| 证据 | 当前可以保留的结论 | 不允许的进一步推断 |
|---|---|---|
| C1/R1b 数学检查 | Lorentz Lift、半径表达式、等半径收缩公式成立；半径与原始投影范数单调相关 | 随机初始化权重的谱上界就是已训练模型的上界；半径必然编码层级或变化语义 |
| R2b 四库替身特征 | val 40 对/库的人工影像统计特征半径 AUC 为 0.4304/0.4933/0.4811/0.5200（LEVIR/SYSU/WHU/CDD），缺少一致的正向变化语义 | 训练后的 HRA 半径没有信息；人工影像池化保留率就是模型池化保留率 |
| C3b 合成对照 | 低噪声档差分内容与双曲度量有条件性正面结果，D-H vs D-E +2.52 pp AUC；高噪声档 −0.67 pp，区间跨 0 | 差分普适增益 +22.84 pp；AUC 增益可直接等同 F1；噪声是已独立归因的原因 |
| C2c 合成检索 | 在构造的半径档和固定温度下，平方测地与平方欧氏可产生不同软权重与 V 加权输出 | 当前 17–39% V 差是实际模型差异；98–99% 几何作用已被温度吸收；JS=0 证明归一化无效 |
| S7b 真实探针 | 4 个 R_FULL checkpoint，48 张 train/120 张 val；guide 联合范数/半径的点估计无稳定增益。报告 16 个尺度中 P3-P1 约 −0.21 至 +0.17 pp AUC | 半径绝对无独立信息；已完成置信区间检验；深层或困难区域没有额外贡献 |
| S7b 池化统计 | SYSU 的 V 保留率在报告中低于 K，提示优先诊断 V | 报告中的 K/V 绝对半径和保留率已经正确；半径收缩等于语义丢失；V 是唯一决定 readout 的量 |
| S8 合成 | 在有 GT 的原型划分与不完全匹配的预算/候选规则下，自适应方法有降低重构误差的可能 | 已证明可部署的自适应方法；双曲划分优于欧氏；已验证 32 原型性能 |
| S13a-0 | confidence + 零初始化确实形成零梯度路径；最小实例的 weight 梯度为 0 | 非零初始化或 LogSigmoid 必然提升 F1；候选梯度范数可直接作为真实任务优劣排序 |

### 2.1 C2c 与 S7b 的关键数值

C2c 的 κ=0 合成结果：SYSU 构造档 top-1 一致 97.3%，JS 距离 0.0562，V 相对 RMS 0.170；LEVIR 构造档 89.9%、0.1069、0.386；EQUAL 档 100%、0.0056、0.016。Vrel 的分母为 H 输出 RMS；不是权重变化百分比，更不是预测差异。κ=0.2 的 SYSU/LEVIR 档分别为 0.249/0.646。上述 K 档由 Q×池化保留率构造，非独立实测，温度拟合算法也有误，故只能作合成现象观察。

S7b 报告的 K/V 半径保留比分别为：LEVIR 2334：0.797/0.772；LEVIR 2335：0.808/0.784；SYSU 2334：0.855/0.546；SYSU 2335：0.801/0.668。SYSU 2334 的 V s1/s2 分别报告 0.467/0.444。**这些数值因重复缩放尚不能用于结论或模型设计的定量门槛。** 只保留“V 侧可能存在值得追踪的压缩现象”这一假设。

S13a-0 报告的梯度范数：confidence zero 0；confidence Kaiming 3.929；share zero 2.768；logsigmoid zero 5.536。最小实验证明零点失活，不是任务收益实验，且当前对照没有全部使用模型真实的 log(support) 接口。

### 2.2 当前决策

- 暂停 OEM、径向重锚、扩大半径、可学习曲率、以半径层级作为主要创新；依据是目前投资优先级，而不是数学上证明无效。
- 保留双曲距离与 Lorentz 聚合，等待真实 S9 的强欧氏对照。
- 保留差分内容机制，但不再把旧 H2 数字作为真实 K/V 收益的依据。
- 优先验证 V 池化、V 聚合、压缩分配；K 也必须独立对照，不能先验认定 V 更重要。
- 修复 confidence 实现是独立工程任务，不与几何创新合并。

## 3. 阶段 A：已有仿真的最小必要修复

### A0. 冻结源码、checkpoint 与协议核对（阻断项）

基准代码 `train_scripts/CASA-MinorGoal/Run10/config.py` 的 PROTOCOL 为 `casa_minor_run10_lean_v1`，但 S7B_REPORT 中记录 manifest protocol 为 `casa_pyramid_40k_testselect_heads_detail_v12r3`。这可能是 manifest 复用、命名遗留或实际运行来源差异；不能仅凭字符串判断哪个正确，也不能因 strict load 成功就跳过核查。

逐 checkpoint 读取该轮原始 manifest、source archive 或冻结 runtime、实际启动命令、对应日志的训练/选模配置，核对 arm、seed、dataset、head_dim、heads、grid_sizes、retrieval_scales、support_mode、pooling、aggregation、数据划分、实际温度和选模来源。确认文件归属和训练是否完成；若未完成，记录 checkpoint epoch/step、诊断标记为阶段性，不与最终结果混合。若 manifest 缺失或 selection_split 无法确认，明确标为未核实，不伪造。代码 `s7b_capture.py` 目前只是 print manifest，并没有强制检查；若实际为 test-selected，停止用该 checkpoint 进行机制选择。

将核查记录保存 `runtime_inventory.json`，不新增校验和框架。训练资源遵守活动队列，不抢占 RTX5090。可先用 CPU 对 4–8 图进行数值核对。

### A1. S7b 半径重复缩放（必须重算 S7c）

文件：`tools/simulation/s7b_capture.py`，函数 `radius_of`、`pool_rows_for`、`run`（约 73、214、227、429 行）。已有源码已明确 `points` 是实际 Lift 输入；Q 从 `project_queries` 返回 Lorentz 点。现代码把已缩放 z 再除 √d：

```python
# 错误（针对已经进入真实几何路径的 z）
rho = torch.asinh(space.norm(dim=-1) / math.sqrt(space.shape[-1]))
# 正确
rho = torch.asinh(space.double().norm(dim=-1))
# 对实际 Lorentz 点 X 的交叉验证（浮点误差允许）
rho2 = torch.acosh(X[..., 0].double().clamp_min(1.0))
```

Q、Kmember、Kproto、Vmember、Vproto 一律使用正确公式。对 Q/K 原始投影可额外记录 `norm(a)` 和 `asinh(norm(a)/sqrt(d))`，V 原始投影记录 `norm(a)`。保留字段名 `raw_proj_norm`、`z_norm`、`rho`，禁止把 z 范数叫原始投影范数。

池化保留比使用同区域同类别权重的 `rho_proto / sum(w_norm*rho_member)`；同时报告全局加权总比、逐区域比的中位和分位，零分母区域跳过并记数。绝不能将 Q 半径乘 K 的保留比换算 K 半径。K/Q 来自不同特征流。

注意：不能对报告中已汇总的平均半径简单乘 √d 或通过非线性逆变换精确恢复。应重新采集 FP32 张量并计算，已有 FP16 dump 只供预览。

### A2. S7b 采集、parity 与探针补齐

现有代码有以下具体缺口：

- `parity["kv"]`、`parity["support"]` 初始化为 0 后未比较；`plain[0]` 只比较第一级；aux 若是字典，`zip` 迭代键而非张量值，必须递归按键比较。
- 二值 parity 使用 raw logit >0.5，正式评价应 `logit > 0`（等价 sigmoid >0.5）。S7b 诊断中的额外插值应与该轮实际 `evaluate` 路径一致，不擅自改变 logits/概率的插值顺序。若主输出已是 256² 不再额外插值。
- `ctx.collect_diag` 被设置 True 却没有恢复，和文档“保持不变”不完全一致。上下文管理器必须保存并恢复该状态；所有 hook 保持原返回值。
- `tau` 只取第一个元素，当前 heads=1 不影响该配置，但应明确记录 head 维。`pool_rows_for` 中 weights reshape 为 b*h 在 h>1 时不成立；当前 h=1 能运行，建议用 `weights[:, None].expand(...)` 后再 reshape 或保持 B,h 广播。
- `P0_guide_prob` 与 `P1_guide_logit` 实际都输入同一 logit；分别采集实际 guide 原始 logits 与 sigmoid 概率。多 head 平均半径与平均范数不严格一一对应；当前 h=1 的点级单调性不等于联合线性探针逐位一致。
- P5 的方向由同一图的 guide 概率构造参考方向，不是独立方向探针。可保留为 `guide_conditioned_direction`，额外加仅由 train 学得的方向或中心。
- 当前 `if y.min()!=y.max()` 导致探针排除全背景/全变化图；全局评价必须包括这些图，逐图 AUC 才跳过单类图，报告有效图数及原始类别比例。
- 抽样列表是随机取样后写 stratum，不是分层抽样；scene_id 仅剥除尾部数字，需按每库真实命名规范核实，不把错误 scene_id 当独立原始场景。
- FP16 NPZ 不能用于严格 FP32 parity；在线反事实优先重新 forward。必要缓存仅保存实际任务所需 FP32 张量（可分图压缩文件，不落全量注意力矩阵）。

真实一致性验证分两层：原模型无干预 vs 原模型 Recorder；原模型 Recorder vs 重建 BASE。前者检查插桩，后者才检查手工重建是否正确。每个 checkpoint 至少 4 张图，四级 logits 最大绝对差、首级二值差、aux 每项、K/V/support、关键中间张量分别记录。对两次 Recorder 的中间比较必须实际计算，不能拿默认零占位。首级 max abs ≤2e-4，二值差必须报告；优先要求 0，非零核对是否只在阈值附近，不能自动忽略。这个容差是诊断复现约定，不是新模型精度门槛。失败先修 BASE，不进入其他臂。

### A3. C2c 距离、温度与先验修复（限于必要 sanity）

文件 `docs/simulation/hyperbolic_v4/c2c_retrieval_v4.m`。

1. 平方测地/平方欧氏和固定相同温度已经修正，保留该部分。RHO 的 k 由旧 S7 Q×ratio 计算，删除“实测 K”字样，改用 S7c 直接测得的每尺度 Kproto 半径分布（含 CV、分位数）；Q/K 不能共用统计。若未取得正确数据，只标 synthetic。合成的尺度 token 数 56/56/56/56 不是 R_FULL 的 128/32/32/32，匹配后才能用于尺度偏置模拟。
2. `absorb_resid` 将 LH/LE 拉平后做全局中心化，未消除逐行偏置。使用逐行中心化、train/dev 拟合一个正标量 a，val 固定 a 评价。报告未拟合与拟合后 logit RMS、相对动态范围、JS、V 输出差和 top-1；不能把残差/跨度=1% 写成“99% 的几何贡献被吸收”。
3. `geo_norm` 当前将 z 除范数后乘回 `sinh(rQ/rK)`（本来就是该范数），所以 JS=0 是恒等测试。若要测等壳干预，使用固定目标 `sinh(rho_target)`，例如每尺度固定为原始 checkpoint 的中位半径；另外全尺度等壳作数学 sanity。不要重新乘 √d。
4. `corr` 用总体协方差与样本标准差混合，理想 Spearman 可能成为 (n−1)/n，224 键为约 0.9955。改成中心化点积/两个 L2 范数，保留平均秩处理，恒定向量标 NaN。JS 使用自然对数时上界 sqrt(log 2)，如需 0–1 可除以 sqrt(log 2)，必须统一定义；JS 距离不是百分比。
5. A2 已重新生成特征和标签，保留。当前 `priorCnt=-log(nPer)` 对全部键相同，必然被 softmax 消除，不能作为跨尺度证据。采用真实不均等 count 128/32/32/32，支持度按每区域类别预测质量构造，分别测试 `-log N_t` 与 learned bias。对类先验的全局常数只改变二分类质量对数比的截距；真实每原型不同的先验可能改变排序。不要推广。当前 AP=1 的合成任务太容易，且固定 λ=1 无 dev 选择；只作 sanity。若保留扫描，dev 场景选 λ∈{0,0.25,0.5,1,2}，独立 eval；含伪变化与弱变化；同一 p 跨几何共享场景，跨 p 使用配对随机数，报告 AP、Precision/Recall、平衡准确率。

温度回归最小实现：

```python
# LH, LE shape [..., Q, K]；仅 distance logits，不含先验
h = LH - LH.mean(-1, keepdim=True)
e = LE - LE.mean(-1, keepdim=True)
a = (h_train * e_train).sum() / e_train.square().sum().clamp_min(1e-12)
assert a > 0  # 否则明确报告不可标定，不能把负温度作为正常模型
# 原 LE 已使用 H 的 tau；若 a>0，则 tau_E=tau_H/sqrt(a)
LE_cal = a * LE
# 对 val 的完整 logits：LE_cal + 原 support log + 原 source_bias
```

上面 `h_train/e_train` 指 train/dev 数据各行中心化后的张量，实际实现可累积点积与平方和，不必保存巨型矩阵。不得把温度同时作用到 support/bias。可以用 train 直接拟合最小 JS 作为补充，但同一协议使用同一标定方法，val 不用于拟合。当前 C2c 0.9%/2.0% 残差在修复前不得作最终结论。**不要求在此阶段再扩大量 κ 或曲率扫参；真正的检验在 S9a。**

### A4. C3b 及 R1b/R2b 的收尾

C3b：噪声档 σ=[0.70,0.35,0.20] 与 seeds=[11,12,13] 一一对应。补 3×3 交叉（9 组合，每组合 30 场景），同 seed 固定基础外观、标签、变化方向、独立噪声基样本，只改变 σ。原型 fit/eval 互斥；每个 content 的两几何共享原型；oracle 若 fit 半无正/负类，使用预定义 fallback 或标为无效并报数量，不能默默用 NaN/零向量。AUC 并列分数使用平均秩，AP 按同阈值分组，报告 scene-macro 与 pooled、弱变化召回、场景配对 CI。另做一次固定 Q（例如共同融合表征）、只切换 K/V 内容来源的对照，才能回答实际模型差分 K/V 作用。此实验优先级低于真实 S9。

R1b：核对样本数日志（2 万/20 万）、明确 raw_proj 与 z，随机谱界只针对对应 W/gamma/beta；无需继续扫随机上界。R2b：核对 `pool_radius_vec` 返回 norm(z) 是否在调用处统一转 asinh；分子、分母必须同为 ρ。真实影像替身只用于背景性证据，不再扩展为模型结论。C1-C6 的 Poincaré 坐标欧氏对照需换为 z 欧氏或明确坐标诊断，后续真实 S9 已覆盖其核心问题。未修旧数值统一标为历史待校正；不覆盖原日志。

## 4. S7c：真实 checkpoint 特征诊断（必须完成）

### 4.1 实验对象、样本与运行方式

优先沿用已核实的 Run10 R_FULL 两库、两个种子：SYSU、LEVIR，2334、2335。首先对每 checkpoint 4 图通过 A0/A1/A2，再用 8–16 图验证张量和统计，最后扩至已有固定样本清单 48 train + 120 val；如果旧清单无法复原，重新生成独立清单并记录差异。对每库尽量保留全背景、弱/小面积变化、中等变化和大变化图，分层只依据 train/val 标签；使用同一清单比较所有臂。抽样统计应与完整 val 分开表述；最终主要证据优先扩展到完整 val，不能将有意富集困难图的 F1 当作总体 F1。

R_COMPACT、R_LEAN、R_RES 仅在相应 checkpoint 来源核实后补充诊断。优先做同一 R_FULL checkpoint 上的预算反事实，而不是把不同模型的权重差异误认为压缩差异。WHU、CDD 暂不要求新训练；若没有对应协议的 checkpoint，仅在后续模型确定后纳入四库正式评价。

建议新增独立工具 `tools/simulation/s7c_capture.py`，复用 S7b 已正确的 train/val 分离、strict load、确定性预处理和样本记录，不重写整套训练框架。所有运行基于实际冻结源码，不导入工作区的同名模型替代。首次执行前核对服务器队列；CPU 线程限制沿用 8，避免影响活动训练。

### 4.2 必须采集的数据

每张图、每尺度记录实际 forward 的下列张量（只在需要诊断或反事实时保存）；优先利用 hook 或同一实例的可逆包装，不改变原方法返回值。

| 环节 | 张量及字段 | 用途 |
|---|---|---|
| 输入及标签 | filename、scene_id、split、GT、原始首级 logits | 分组、评价及对齐 |
| 输入特征 | TAR 原特征、LN(TAR)、LN(D)、各自 raw projection | 固定 Q，仅改变 K/V 或压缩 |
| guide | 原始 logit、sigmoid p、每区域 p/1−p 的未归一化质量与归一化权重 | 原型分配及先验 |
| Q | q_z、q_t、实际每尺度每头 τ | 距离与温度对照 |
| K/V member | 实际 Lift 输入 z，带 source_scale、原空间位置、head | 重建不同原型及完整注意力 |
| K/V proto | 空间坐标、Lorentz 时间坐标（V 若只输出空间部分可重建时间坐标） | 半径、重构与池化替换 |
| 原型元数据 | prototype_occupancy、support、scale_bias、source count、class_id、region_id | 保证原型与先验正确对应 |
| 注意力 | 距离 logits、先验 logit、最终 logits 的分块统计 | 分离距离和先验效应 |
| readout | aggregate、retrieved、discrepancy、gate、gated、level、update、gamma_context、实际回写张量 | 判断差异是否进入解码器 |

注意：原型类别顺序实际为 change、background，不能依 GT 数值重排；不同分配臂须同步改变 K/V 和 prototype_occupancy/support 的区域索引。独立替换池化时则必须锁定所有这些元数据。

### 4.3 S7c-A：半径语义的最终确认

探针使用 train 图拟合标准化参数、权重及必要正则化，在独立 val 评价。若要选择超参，train 内按原始场景再划 train-fit/dev，不在 val 反复选最佳。对所有探针共用同一像素索引，保存像素到图/原始场景的映射。至少记录：

| 探针 | 输入 | 目的 |
|---|---|---|
| P0 | guide 概率 p | 原始排序基线 |
| P1 | guide 原始 logit | 可校准基线 |
| P2 | ρ(Q) | 单独半径判别能力 |
| P3 | guide logit + ρ(Q) | 半径增量信息 |
| P4 | guide logit + ||z_Q|| | 范数对照，不声称和 P3 联合线性结果必然相同 |
| P5 | train 拟合的方向特征（单位 z、或 train 类中心距离差） | 方向独立信息 |
| P6 | guide logit + 方向特征 | 与半径增量比较 |

P5 若用完整 d=32 的方向向量，要说明维数/正则化差异，增加等维方向对照；不要拿使用同一图 guide 构造的方向与独立半径探针直接作归因。ρ 和方向分别包含幅度和方向信息，但具体任务价值需测量。P0/P1 的排序在未发生数值饱和时等价，这是 sanity 而不是两个独立增益。

指标：ROC-AUC、AP、BCE/NLL（可选）、固定阈值 Precision/Recall/F1。整体 pooled 指标包括单类图；逐图 AUC 只计算同时含正负类的图。按原始场景配对 bootstrap 95% CI（建议 2000 次），保留每图分数或重采样所需统计，不能以像素作为独立样本。另做在 guide 不确定区和模型 FP/FN 区的诊断：guide 不确定区用 train 预定义阈值（如 p∈[0.2,0.8]），FP/FN 按原模型固定 0.5 决策产生的 GT 对照进行错误分析，勿将 GT 或错误类别输入预测机制。按尺度用区域前景占比作为软标签/分层辅助，主探针仍使用预先规定的二值投影规则，报告小目标因多数阈值被抹去的比例。

判定：若 P3−P1 的 AUC/AP 在两库两 seed 没有一致正向证据，且困难区域也未表现可重复增益，继续暂停径向创新。即便个别区域存在增益，也优先验证它是否影响真实注意力或下游，而非立即增加新半径头。不能因 CI 含 0 声称严格等价；必要时预先定义等效边界并专门检验。

### 4.4 S7c-B：K/V 压缩与二次聚合的真实损失

对每个区域 R、类别 c、head、scale，用真实归一化权重 \(\bar w_i=w_i/M\) 计算：

- 成员半径与原型半径（均值、中位、分位数，成员全局 CV、池内 CV、原型间 CV 分开）。
- 加权方向一致性 \(A=\|\sum_i\bar w_i z_i/\|z_i\|\|\)，零向量方向单独处理。
- ESS = \(1/\sum_i\bar w_i^2\)，同时报 ESS/实际成员数 P；ESS 是权重集中度，不是独立样本数的统计证明。
- 空间重构失真 \(\sum_i\bar w_i\|z_i-c\|^2\)，测地平方失真，Lorentz 弦代价及方向余弦误差；按类别平衡聚合与按真实质量聚合均报告。
- 每个原型的代表性：GT 只在评价时计算前景纯度、对变化连通域的覆盖、弱变化/边界成员重构误差。高低变化权重由 p 决定，不得把 GT 当作原型分配。

同时在注意力层记录 V 压缩前后及后续加权聚合的空间范数、ρ、cosine、RMS、绝对误差、读出幅度和残差幅度。单独报告 `retrieved`、`discrepancy`、`gated`、`update`、`gamma_context*update` 的 RMS 与原特征 RMS 比值；level 分支亦报告。只有当 V 失真与真实预测损失对应时，才能主张 V 压缩是任务瓶颈。K/V 不同投影量纲，绝对 SSE 不可跨 K 与 V 直接比较。

### 4.5 S7c 输出与通过条件

输出 `runtime_inventory.json`、`samples.json`、`parity.json`、`radius_stats.csv`、`pool_stats.csv`、`probe_scores.csv`、`probe_paired_ci.csv`、`readout_stats.csv`、`S7C_REPORT.md`。报告必须将旧错误统计与新统计分开，说明 V/K 收缩排序是否仍成立，并明确任何与冻结源码/manifest 不一致之处。四个 checkpoint 的插桩一致性与模型来源核对通过后才进入后续反事实。

## 5. S9a：先做真实注意力反事实，再决定压缩创新（最高科研优先级）

本节优先于复杂自适应实现。理由：如果简单替换 V 池化或温度标定就能消除差异，不需要设计复杂几何划分；如果模块在真实下游几乎没有任务影响，则进一步追求重构误差下降也可能无意义。

### 5.1 统一反事实框架

在同一个 eval checkpoint、相同输入、相同原型预算和 query scales 下执行在线 FP32 forward。只替换指定算子，模型其余参数、guide、TAR、DCR、head、局部 residual、support、温度、scale bias 不变。使用同一份原型成员及权重；不要把现成 `prototype_pooling=euclidean` 开关直接视为 E-KV，因为该开关还可能改变 occupancy 构造或投影路径。实现单一反事实接口，在实际 `manifold_keys_and_values` / `attention_logits` / `aggregate` 边界替换，首先用 BASE 重建确认完全一致。

在原 checkpoint 上替换算子属于冻结反事实，是机制敏感性诊断，不是公平训练后的最终模型性能。下降可能来自分布失配；提升只是候选信号，不应直接写成该方法正式有效。只有后续相同协议从预训练初始化训练才能确证。

基线一致性：逐 checkpoint 4 图的四级输出、实际 K/V、support、最终 attention、readout 全部对齐。首级 max abs≤2e-4，二值差按原评估 `logit>0`；未通过则不报告各替换臂效果。记录首次经过各模块的位置和 tensor shape、实际 dtype，验证无干预路径无副作用。

### 5.2 S9a-0：检索分支是否对任务真的有贡献

| 臂 | 干预 |
|---|---|
| BASE | 完整原始模型 |
| NOCTX | 仅令 gamma_context × update 为 0；保留原特征与 local residual |
| UNIFORM | attention 权重改为全原型均匀，其他读出不改 |
| PRIOR-ONLY（诊断） | 保留 support 与 source_bias，去掉距离 logits |
| DIST-ONLY（诊断） | 仅去掉 support/尺度偏置，保留距离及温度 |

UNIFORM、PRIOR-ONLY、DIST-ONLY 为故意破坏或分解检索的诊断，不是新的可训练架构。可先运行 BASE/NOCTX，再按必要性补其他三臂。记录整体与小目标、边界、伪变化的 FP/FN，注意力熵与 query 间变化，gamma_context、回写 RMS。gamma 小、熵大本身不能证明失活；必须看同 checkpoint 的真实预测差异。

若 NOCTX 与 BASE 在两库绝大部分图几乎一致，则先分析支路梯度与回写被门控的原因，而不是继续压缩几何；如果 NOCTX 明显变差，检索确实值得优化。

### 5.3 S9a-1：K/V 池化独立 2×2（必做）

令同一组成员权重的欧氏坐标原型为 $c_E=\sum_i\bar w_i z_i$，Lorentz 原型为 $c_H=\operatorname{spatial}(\Pi_L(\sum_i\bar w_i L(z_i)))$。K 的 z 已缩放，V 的 z 未缩放；K 的欧氏原型仍通过 Lift 表示，供固定的双曲距离检索，V 的欧氏原型直接作为空间向量，供固定的 Lorentz 聚合。只改变成员到原型的池化几何，不能改成员分配或 query。

| 实验 | K 池化 | V 池化 | 距离 | 注意力 V 聚合 |
|---|---|---|---|---|
| HH-P（BASE） | H | H | H | H |
| EH-P（E-K） | E | H | H | H |
| HE-P（E-V） | H | E | H | H |
| EE-P（E-KV） | E | E | H | H |

固定原型数量 224、各尺度原型顺序、原有 guide 权重、support、prototype_occupancy、温度、尺度偏置、读出。先做 R_FULL 四 checkpoint。若证据指向压缩率，再在 32 原型配对诊断中重复，不能同时更换 checkpoint 和 support。

解释：

- EH-P−HH-P 主要反映 K 池化变化及其引起的注意力分配变化；HE-P−HH-P 在相同 K 和 attention 下，主要反映 V 内容变化。
- EE-P 提供交互项，而非单项差异简单相加；报告 (EE-P−EH-P)−(HE-P−HH-P)。
- 若 V 改用欧氏后明显降低 FN 或提升 AP/F1，优先考虑混合几何（双曲 K 检索、欧氏 V 池化），而非强制 K/V 一起走 Lorentz。
- 若 K 与 V 都改欧氏并无劣化，仅能说明冻结模型对此干预不敏感或存在可替代性；尚需重新训练对照。
- 若 H 在同权重下优于 E，继续核实其收益来源（方向、幅度、注意力、回写），不是只因半径保留率变化。

输出：`pool_geometry_ablation.csv`、`per_image_metrics.csv`、`paired_ci.csv`、`readout_delta.csv`。分别报 K/V 原型差、注意力差和最终输出差；报告同预算的 runtime 对比，但 CPU 实验时间不能当 GPU 部署速度。

### 5.4 S9a-2：距离几何与 V 聚合独立 2×2 + 温度强对照（必做）

固定 K/V 原型及元数据、query 与模型参数，比较：

| 臂 | 距离评分 | V 聚合 |
|---|---|---|
| HH-A | 负平方测地 / 2τ_H² | Lorentz |
| EH-A | 负平方欧氏 / 2τ_H² | Lorentz |
| HE-A | 负平方测地 / 2τ_H² | 欧氏加权和 |
| EE-A | 负平方欧氏 / 2τ_H² | 欧氏加权和 |
| Ecal-H | 负平方欧氏 / 2τ_E² | Lorentz |
| Ecal-E | 负平方欧氏 / 2τ_E² | 欧氏加权和 |

温度标定使用 A3 的行中心化拟合，在 train/dev 上按 head、query_scale 分别拟合正标量，冻结后 val 评价。若单一全局温度也有意义，可附加全局拟合对照；主对照与真实模型相同的每尺度温度自由度。所有臂保留同一 support log 和 source_bias，不把它们乘以距离标定系数。拟合仅基于原模型 logits，不使用 val/test 标签；若采用 JS 拟合，在 train/dev 固定优化方案。不得为了获得更高 val F1 调温度或改阈值。

分别报告：

1. 距离 logits 的行中心化相对残差，rank agreement、逐查询 Spearman、top-1 翻转率；区分同尺度/跨尺度，不能将 top-1 差作为 F1 收益上限。
2. 完整 softmax 分布的 JS 距离、TV、entropy、变化/背景质量、尺度质量；每个 query 不是独立统计样本，按图汇总。
3. `aggregate`、`retrieved`、`update`、实际 residual 的绝对 RMS、相对 RMS 与 cosine，近零分母单列，不报无限大；最终首级 logit 变化、预测翻转、FP/FN、F1/AP/IoU。

如果 Ecal-H 能充分恢复 HH-A 的真实预测、回写和注意力分布，则“距离非欧几何本身具有独立价值”的证据变弱。若校准后仍有可重复的有利下游差异，再考虑不同半径/角度条件下的双曲特性。即使回归拟合残差小，真实任务收益仍需测量，不能用合成残差百分比代替。

### 5.5 实验规模控制

先 8–16 固定 val 图逐张运行所有臂，通过 no-op、finite、元数据顺序和输出检查。再用 120 val 图和四 checkpoint 扩展；正式判断优先看完整 val。距离/聚合与池化两组不做全部笛卡尔积，先独立归因，只有出现交互证据才补最少组合。所有分支保持同一预测阈值 0.5。

## 6. S8b：真实特征自适应原型压缩（重点研究方向）

### 6.1 要回答的问题

固定网格的一个区域可能同时包含多个方向、多个变化模态、边界混合和伪变化。研究目标是：在原型总数严格不变时，是否可以通过几何/内容驱动的区域划分降低有用变化信息的损失，并改善真实模型读出与预测。

不能把 S8 的合成优势当作真实收益。V3 `s8_compression.m` 实际使用 GT 分组、B 为区域数、不同几何候选分裂方向、局部均值失真再除样本数，且固定划分不等于真实固定网格。修正必须覆盖全部这些问题。新实验用已有 checkpoint 的 guide p 或其冻结替代，不输入 GT；oracle 仅作隔离的诊断上限。

### 6.2 严格预算与空间划分

原型数 B=2×区域数 R，所有尺度均包含 change/background 一对原型。初始保持每尺度预算与真实模型一致，不跨尺度抢预算，以避免改变 source_bias 及尺度竞争产生混淆。

| 总 KV 原型 B | 每尺度区域数 (s0,s1,s2,s3) | 每尺度 KV 数 | 用途 |
|---|---|---|---|
| 32 | (4,4,4,4) | (8,8,8,8) | 极轻量主研究档；固定对照各尺度 2×2 |
| 64 | (8,8,8,8) | (16,16,16,16) | 可选预算曲线；固定矩形 2×4 或 4×2，预定方向 |
| 128 | (16,16,16,16) | (32,32,32,32) | 可选预算曲线；4×4 |
| 224 | (64,16,16,16) | (128,32,32,32) | 原 R_FULL 对照 8/4/4/4 |

主实验只跑 32 与 224；64/128 在确认有意义后补。保留完整所选 Q 位置；第一阶段四尺度完整 Q，粗尺度 Q 仅在后续同协议比较。B 表示 attention 实际键值槽数，而不是成功聚类数。每个区域两槽都保留，不能按 GT/阈值丢弃类别；空质量处理须固定并记录。绝不通过减少有效槽数伪造等预算。

候选划分使用完全相同的空间二分树（每个矩形沿可用 x/y 方向等分，必要时提前固定 tie-break）；每尺度从整图一个区域开始，反复选择分裂收益最大的叶节点及候选方向，直到区域数达预定 R_s。两种几何使用相同初始区域、合法分裂集合、最小区域尺寸、预算、tie-break，不分别使用 PCA 或 SVD 选择方向。若分裂收益近零仍按确定性规则完成预算；异常负收益检查公式与舍入。固定基线必须复刻真实 adaptive grid/feature_regions 的像素分区和原型顺序。B=64 矩形是诊断扩展，不能假装是源码现成网格。

该设计是可解释的初始机制，不代表最终部署实现；若任意动态分区速度过慢，再研究有限候选树或预计算区域模板。禁止先用 GT 决定划分，再宣称可部署。

### 6.3 变化感知的类条件可加失真

对于尺度 s、类别 c，使用冻结 guide 成员权重 \(m_{i,1}=p_i,m_{i,0}=1-p_i\)（公式中 c=1 表示变化，实际代码输出按 change/background 顺序映射）。定义 $M_{s,c}=\sum_{i\in s}m_{i,c}$。对区域 R：

$$M_{R,c}=\sum_{i\in R}m_{i,c},\quad S_E=\sum_{i\in R}m_{i,c}z_i,$$

$$J_E(R,c)=\sum_{i\in R}m_{i,c}\|z_i\|^2-\frac{\|S_E\|^2}{M_{R,c}}.$$

这是欧氏加权平方误差的最小总和，不是均值。Lorentz 曲率 -1 的弦失真 $\ell_H=2(\cosh d_H-1)$：

$$S_H=\sum_{i\in R}m_{i,c}L(z_i),\quad a=\sqrt{S_{H,0}^2-\|S_{H,1:}\|^2},$$

$$J_H(R,c)=2(a-M_{R,c}).$$

推导：$\sum_i m_i 2(-\langle X_i,C\rangle_L-1)=2(-\langle S_H,C\rangle_L-M)$。当 $C=S_H/a$ 时取得最小值 $2(a-M)$，对应 Lorentz 加权重心。该结论只适用于弦失真，不等同于平方测地 Fréchet 均值。用 $a-M=(a^2-M^2)/(a+M)$ 可缓解接近零的消减；高精度 reference 用 float64，对实际 FP32 误差与 clamp 次数做检查。小于容差的负值可归零；显著负值必须报错。

同尺度按类平衡的可加代价：

$$J_s(R)=\frac12\sum_{c\in\{0,1\}}\frac{J(R,c)}{\max(M_{s,c},\epsilon)}.$$

分母使用**整尺度固定类别质量**，而非各区域内部质量。这样父节点代价和子节点代价能公平相加；否则分裂产生的代价下降没有正确物理意义。质量为零的类在失真项中置零并记数，原型槽保持。极稀少类可使用预注册的质量下限或质量加权对照，验证不会放大伪变化。主实验沿用一套规则，不根据 val 最优结果任意切换。

分裂收益：

$$\Delta(R\to R_1,R_2)=J_s(R)-J_s(R_1)-J_s(R_2).$$

每次选择最大 Δ 的区域与候选。可以用矩形积分图或预计算树累加 M、S_E、平方范数和 S_H，避免每次遍历全部像素。先用朴素 reference 校验，再测向量化实现。贪心不声称全局最优；必要时小尺寸枚举/动态规划作 sanity，但不作为主模型。

### 6.4 K 驱动、V 驱动、K/V 联合：严格归因

K 驱动使用实际 K 成员 z_K 计算上述代价；V 驱动使用真实未缩放 z_V。两者最终均共享同一分区和 p 权重，分别构造 K、V 原型。不能对 K、V 独立生成不配对的原型再用同一 attention 索引检索。

先做下列划分对照，**最终原型池化方式统一**（第一批统一 H，或使用 S9a 已预先确定的共同方案并单列结果）；注意力距离、聚合方式与 readout 也统一：

| 臂 | 划分 | 分裂代价 | 目的 |
|---|---|---|---|
| FIX | 真实固定网格 | 无 | 当前机制 |
| ADA-K-E | 自适应 | 欧氏 K SSE | K 驱动欧氏对照 |
| ADA-K-H | 自适应 | Lorentz K 弦代价 | K 驱动双曲独立作用 |
| ADA-V-E | 自适应 | 欧氏 V SSE | V 驱动欧氏对照 |
| ADA-V-H | 自适应 | Lorentz V 弦代价 | V 驱动双曲独立作用 |
| ADA-RAND | 随机合法树分裂，固定随机种子 | 无 | 排除仅改变分区形状的收益 |
| ADA-P（可选） | 自适应 | 仅 guide 的类混合/空间分布失真 | 排除纯 guide 分配即可解释的收益 |

原来称 FIX-E/FIX-H 的两臂，在相同固定区域、相同最终池化、相同 attention 下应完全一致；若需要保留命名，仅作 sanity，不重复全库运行。真正的池化几何差异已由 S9a-1 单独比较。

联合代价仅在 K/V 驱动有互补证据后实施：

$$J_{KV}(R)=\alpha\frac{J_K(R)}{C_K+\epsilon}+(1-\alpha)\frac{J_V(R)}{C_V+\epsilon}.$$

$C_K,C_V$ 使用该图同尺度根节点的相应总失真（或 train 上固定的标定常数），在所有候选节点间保持不变。这样 K/V 量纲不会直接支配选择；根失真近零的分量置零并重新规范权重。初始 α=0.5，端点 α=0/1 已由单独驱动验证；如确需其他 α，只能 train/dev 选择后锁定。不要使用每区域重新归一化破坏可加性。联合 E/H 各自保持统一候选集合；若 H 没有独立收益，允许最终退回欧氏联合压缩。

### 6.5 权重、原型元数据与先验公平处理

新分区下同步重建 `K_proto`、`V_proto`、同权重内容均值及 `prototype_occupancy`；元数据中保留 source_scale、region_id、class_id、区域像素数、类别质量、原像素位置。对当前 ManifoldContext 的 mass（learned share）先验，从原始 support_head 像素 sigmoid 对新区域进行平均，并按实际类别通道顺序拼接；confidence 同理按真实公式，不能用固定旧网格 support 直接套入不同区域。source count 由实际每尺度原型数提供。跨臂同一预算和每尺度配额，所以 `-log N_t` 一致。

比较两个明确分开的层次：

- **S8b-A 表示保真**：所有臂用同一最终池化规则和相同 p，评价不依赖新 support 的成员重构、模态覆盖、方向和类别质量。
- **S8b-B/S9b 下游反事实**：同一个 checkpoint 的原始先验机制在各自新分区重新计算，保持公式一致；另补 `support=1` 对照或同一质量规则，区分自适应分区带来的 support 联动影响。

若将权重归一化规则、support 定义或最终池化几何同时改变，必须另立组合实验，不能把全部收益归因于分裂代价。空/近空类别统一处理：若 M>ε 正常归一化；若 M≤ε，用预定的区域无条件均值作稳定占位并设置统一的最小 support，记录 fallback 数量。与原始 BASE 对齐时先原样保留现有源码的空类逻辑；只有明确标注扩展方案时才使用新的 fallback，避免把改动混入原模型复现。

### 6.6 评价及否定标准

同一图、同一尺度、同一类别下同时计算欧氏 SSE、测地平方距离、弦失真和方向误差；统一评估空间（实际 z），不允许 H 仅用 H 自己的目标作胜负标准。按真实质量与类别均衡两种权重汇总；对变化 connected components 的覆盖/原型分配集中度、边界/小目标的重构和背景伪变化分别报告。GT 只用于后验评价。

重构误差下降是必要的中间证据之一，而非最终目标。如果 ADA 主要降低背景噪声重构误差、牺牲前景 AP 或小目标召回，应否定该分配机制。如果 ADA-H 和 ADA-E 在同一预算、统一候选、同最终池化和真实预测下没有稳定差异，则不能将双曲自适应作为已证明的创新，考虑更简单的欧氏方法。如果 ADA 只在 224 有益而 32 无法保真，不能宣称极轻量有效。

输出：`partition_manifest.json`、`region_stats.csv`、`distortion_per_image.csv`、`coverage_per_component.csv`、`budget_check.csv`、`partition_visualizations/`、`S8B_REPORT.md`。可视化选取规则先定：每库按小目标/多模态/背景伪变化/边界各固定若干 val 图，展示所有臂，而不是只挑效果最好的图。记录叶区域数、槽数、每尺度 count、分区覆盖率、重叠/遗漏数（应为 0）、空槽数和确定性。

## 7. S9b：压缩预算、全量 KV 与实际下游预测（必须完成）

### 7.1 同 checkpoint 的预算反事实

在 S9a 确定基本算子、S8b 实现正确以后，使用同一个 R_FULL checkpoint 运行固定网格 224、32 两个档位，以及相应自适应候选。保持四尺度 Q 不变，source scale 及 prototype_occupancy/support 按新分区重算，记录每尺度 count；先固定 support 公式，再单列无 support 诊断。B=64/128 只在需要确定预算收益曲线时补做。原有 R_LEAN/R_COMPACT 的训练权重仅供验证反事实是否与已训练结果趋势一致，不能替代该配对实验。

第一批建议矩阵（每库两个已核实 seed，同一 checkpoint 上逐图配对）：

| 编号 | 总原型数 | 分配 | 说明 |
|---|---:|---|---|
| B0 | 224 | FIX | 原始基线；完全复现是硬要求 |
| B1 | 32 | FIX | 压缩率变化的冻结反事实 |
| B2/B3 | 32 | ADA-K-E / ADA-K-H | K 驱动几何比较 |
| B4/B5 | 32 | ADA-V-E / ADA-V-H | V 驱动几何比较 |
| B6 | 32 | ADA-RAND | 随机划分控制 |
| B7 | 32 | ADA-P | 仅 guide 划分（可选但支持论文归因） |
| B8/B9 | 224 | 证据支持的 E/H 配对候选 | 预算与划分是否存在交互 |
| B10/B11 | 32 | 联合 K/V 代价 E/H | 仅 K/V 单独驱动呈现互补时开展 |

B2–B5 若需节约运行时间，可先在 8–16 图上确认实现和失真统计，但不能只依据这些图挑选正向结果。扩至固定 120 图及完整 val 时按预注册的候选集合统一比较。不要根据测试指标挑选预算或种子。

### 7.2 全量注意力参考：严格区分质量匹配与普通全量

全量参考不是新训练模型，只用于测量压缩改变了什么。各尺度成员数 4096、1024、256、64，总像素成员 5440。保留当前 Q（R_FULL 5440 个查询），按 query 块流式计算。若构造两个类条件槽，则逻辑上最多 10880 个成员槽；不需要物理复制全部 K/V，可以分块共享距离，再加入类别权重。不要保存完整的 5440×10880 logits 到每张图的文件中。

**参考 F-MATCH（主参考）**：尽量只消除原型池化，不同时改变 class support 和 source_bias。对于固定分区中的原型 j，原始完整 logit 可写成：

$$\ell_j(q)=-d^2(q,k_j)/(2\tau^2)+\log s_j+b_{s,t}-\log N_t.$$

成员 i 在该原型 j 的归一化分配权重为 $\bar w_{ji}$。把原型替换为全部成员时，将该原型的先验质量分配给成员：

$$\ell_{ji}^{full}(q)=-d^2(q,k_i)/(2\tau^2)+\log s_j+b_{s,t}-\log N_t+\log\bar w_{ji}.$$

这里 $N_t$ 仍为对应压缩参考的槽数，而不是又改为全量成员数；$\sum_i\bar w_{ji}=1$，因此在去除距离差异（所有成员 K 与原型 K 完全相同）的 sanity 工况，成员组的总 softmax 质量等于原型的 softmax 质量。零权重成员用掩码排除，不人为给所有零权重补相同 ε 质量。这个构造仅匹配先验质量，不保证真实成员距离不同的情况下概率总量仍相同。

全量 V 使用成员 v_i。对比实际 Lorentz 聚合时先在 Lift(V) 上加权，最后一次归一化，不能对每块独立归一化后再求均值。为了区分 K 和 V 失真，另外做两个诊断参考：

- F-K：展开各原型内的 K 成员，V 保持该原型 V 的复制；测 K 表示/检索失真。
- F-V：固定同一原型 logits，将组内 V 按原分配权重展开；测 V 表示与两次 Lorentz 归一化造成的差异。注意 F-V 的组内权重不随 query 变化，不等同于真正像素级检索。

F-MATCH 的 retrieved_occupancy 可先使用原型 occupancy 的复制，保证额外读出门控不同时被改写；若采用原始成员 guide occupancy，另立 F-META 对照。K/V/member 权重顺序必须一致。

**参考 F-RAW（次参考）**：每个像素一个 K/V，使用独立的全量均匀/面积先验（不复制两类槽），用于判断完整像素检索的另一种可行结构。这改变了先验定义，不能与 F-MATCH 混为同一种“压缩误差”。全量注意力不保证精度上限；若全量效果更差，可能是过多无关成员或冻结权重分布失配，也需报告。

### 7.3 流式计算和正确性检查

对每 query 块（例如 64 或 128，CPU 内存实测后固定）累积 logsumexp 与加权向量。不同 key 块之间使用 running max 进行重标定：

```text
m = -inf; denom = 0; numerator = 0; group_mass = 0
for each key block:
    logits = actual_distance_term + actual_prior_term
    m_new = max(m, max(logits over keys))
    old_scale = exp(m - m_new)
    w = exp(logits - m_new)
    denom = old_scale * denom + sum(w)
    numerator = old_scale * numerator + sum(w * V_or_LiftV)
    group_mass = old_scale * group_mass + group_sum(w)
    m = m_new
output = numerator / denom
if Lorentz aggregation: normalize Lorentz output once, then take spatial part
```

先在小尺寸上与显式 softmax 对照，检查全部权重质量和为 1、group_mass 求和为 1、数值有限；检查 K/V/member 都相同的理想构造。对于 Lorentz 多阶段重心，压缩组内归一化会改变各组的有效时间/空间尺度，整体再归一化未必与全量加权一致；这是需要诊断的真实算子差异，不是可以通过代码“强行一致”的错误。先在欧氏聚合下验证可预期的等价性，再用 Lorentz 实测差异。

完整参考仅需先对每库 8–16 个固定 val 图执行，覆盖小目标、边界和伪变化；如果全量参考成本高，不要求覆盖完整 val。关键压缩臂的真实预测仍应在 120 图及必要的完整 val 上完成。所有性能和误差表要注明样本数量，不能拿不同子集做差。

### 7.4 指标与任务关联（同图配对）

压缩版与全量参考应在同一原型组层面比较注意力：将成员质量按区域/类别映射回对应原型组后计算 JS/TV。不同自适应分区之间不能直接对不同含义的槽做 JS；可比较映射回共享像素支持上的概率分布，或统一的类别/尺度质量，必须写清映射方法与近似。若压缩概率回投成员仅使用原分配权重，则该回投只是诊断构造，不是真实逐像素注意力。

每张图记录：

| 层面 | 必要指标 |
|---|---|
| 表示 | K/V 相对重构、类别质量、真实变化模态覆盖 |
| 注意力 | 组质量 JS/TV、变化/背景质量、尺度质量、有效键数 |
| 聚合 | V 聚合 RMS/相对误差、cosine、绝对范数变化 |
| 回写 | discrepancy、gate、update、gamma×update、level 贡献及变化 |
| 预测 | logit 最大/平均差、翻转数、TP/FP/FN/TN、Recall、Precision、OA、F1、IoU、Kappa、AP |
| 效率 | 实际 KV 槽数、Q 数、延迟、峰值显存（若获得 GPU 授权）、CPU 分配开销 |

对于全量参考或反事实，所有 F1 等仍是 val 诊断指标。整体 F1 从合计混淆矩阵计算，逐图 F1 可作补充且明确空前景图处理。阈值始终为 sigmoid>0.5。每库分别给出 95% 配对场景 bootstrap CI、两 seed 单列；不可用像素级 CI 或把多种子当成大量独立实验。只保留同图配对与机制相关的结果，不机械进行大量显著性检验。

关键判定：只有自适应压缩在同预算下改善真实 V/回写并减少预测错误（或在有意义的低预算下非劣）时，才进入正式训练候选。压缩误差与 F1 不一致时，应优先相信真实任务输出，并进一步核查残差门控或噪声分配。全量参考不必优于固定压缩，不设其为硬性精度上限。

## 8. S13a-0b/S13a-1：支持度梯度修复与真实任务价值

### 8.1 最小实例纠正：使用实际 log(support)

原 S13a-0 已证明 confidence 零初始化梯度阻断。其比较函数把 `prior` 直接加到 logits，但真实模型是 `support.log()` 后加到 logits；LogSigmoid 臂返回 log prior，本来就不应再取对数。修正只需重跑单元级梯度实验，不需要训练。

```python
cell = F.adaptive_avg_pool2d(head(x).sigmoid(), grid)
share = cell.flatten(2).transpose(1, 2).reshape(cell.shape[0], -1)
if mode == 'confidence':
    logprior = (2 * share - 1).abs().clamp_min(1e-6).log()
elif mode == 'share':
    logprior = share.clamp_min(1e-6).log()
elif mode == 'logsigmoid':
    # 不再二次 log；此路径池化的是 logits，不是概率，明确是不同机制
    z = F.adaptive_avg_pool2d(head(x), grid)
    logprior = F.logsigmoid(z.flatten(2).transpose(1, 2).reshape(z.shape[0], -1))
loss = nonconstant_target_loss(distance_logits + logprior[:, None, :])
```

对比 confidence zero、confidence 非零初始化、share zero、logsigmoid zero；可加单纯无 support（logprior=0）作参照。逐项记录真实 logprior 的 min/max/std、梯度 norm 与非零元素数、参数一步更新前后变化、实际 attention 变化、有限性。相同初始化中性常数在 softmax 中可被消除，但仍可有非零梯度（如果该路径对不同原型 logits 的导数不同）。非零初始化只解决严格零梯度，不保证稳定学习。

注意：clamp 在输入小于阈值处梯度为 0，本问题的输入是 0 < 1e-6；不要泛称 clamp 在所有边界都为 0。`abs` 在零点的 PyTorch 次梯度为 0。LogSigmoid 对应有方向的概率式 prior，与对称 confidence 并非同一种语义，不能说保留了原 confidence 的定义。若要求严格对称 confidence，光滑偶函数在零点也会有零导数；应考虑非零初始化或另行定义，不堆叠额外激活。优先保留简单 share/无先验基线。

### 8.2 冻结 checkpoint 的真实先验反事实

在已核实的 R_FULL mass（实际 learned share）和 R_COMPACT/R_LEAN confidence checkpoint 上独立运行。每个 checkpoint 内固定 K/V、Q、距离、温度、readout、预算，替换下列 log prior：

| 臂 | 先验定义 | 目的 |
|---|---|---|
| BASE | 当前冻结模型的实际 support.log + source_bias | 真实参照 |
| OFF | support=1；保持 learned scale bias 与 count | 判断当前 support 的净贡献 |
| GUIDE | 每区域 p 与 1−p 的均值，按真实原型类别顺序排列 | 无独立 support_head 的变化先验 |
| TRUE-MASS（诊断） | guide 的区域类别质量；单列是否面积归一化 | 与 learned share 区分，不把 ESS 混为质量 |
| COUNT-OFF | 只移除 -log N_t，保持 support 与 learned bias | 检查跨尺度计数修正 |
| SCALE-OFF | 只移除 learned scale bias，保持 support 与 -log N_t | 可选，分离 learned bias |
| ORACLE | 以 val GT 构造区域类别质量 | 仅诊断潜力，不进入模型、候选选择或正式结果 |

ORACLE 明确有标签信息，只可在隔离的诊断表出现，绝不能用作普通 val 提升或任何 test 方案。为避免先验引入面积混淆，GUIDE 采用区域内均值，TRUE-MASS 可同时报告除以尺度总质量的版本但必须单列；不要把已有 `mass` 名称当作真实质量或 ESS。固定 checkpoint 的先验可视为模型已学得偏置，替换可能发生分布失配。若 λ 需要调节，仅在 train/dev 上预先选定，主比较 λ=1 或原始模型公式；不要在 val 上扫 λ 然后报最优。

对于 confidence checkpoint，首先直接读取 `support_head` 参数分位数、head 输出、真实 support 的 full precision min/max/std，并确认 OFF 与 BASE 在数值容差内等价（softmax 的常数偏移不改权重，浮点误差需记录）。若 OFF 和 BASE 不同，先检查真实 support 是否恒定及数值稳定性，不凭旧报告的四舍五入判断。

如果 GUIDE 优于 OFF，且不同数据集/seed 有一致信号，可将其作为低成本后续候选；如果 learned share 与 OFF 相同，可能没有提供增量，而非证明所有先验无价值。若 ORACLE 有收益而 GUIDE 无收益，说明存在先验估计不足的可能，但不能直接得出该方向值得新增复杂网络。若所有候选均无实质收益，则不再额外开发支持度，优先简化为 OFF 的训练对照。

### 8.3 真实任务梯度与后续训练的边界

本轮允许对已有 checkpoint 的副本做单次 forward/backward，不更新参数或 optimizer；使用 train 样本和当前实际任务 loss（按冻结协议），观察 support_head、qk、v、readout、gamma 的梯度及 attention 依赖。`gamma_context=0` 会阻断内部主任务梯度；不能要求所有分支在初始第一个 step 非零。真实辅助 loss 也可能贡献梯度，须分别记录主任务与实际辅助项，不额外新增 loss 作为主要创新。

若后续明确获得训练授权，才做 S13b：同预算、同检索尺度下 BASE/OFF/GUIDE 或一个修复后的支持度候选，从同预训练权重重新初始化，统一训练协议及种子。禁止把旧 confidence 与新 mass 的跨预算训练结果直接用于先验归因。

## 9. 后续条件性仿真方向（本轮不默认展开）

### S10：双曲几何适用条件

触发：S9a 的温度标定欧氏对照仍不能解释 H 的有利下游差异，或 S8b 的 H 代价在公平配对下显示稳定增益。此时才开展：

- 独立控制半径、角度、类间分布和噪声（不要将类别标签和半径强制绑定）；覆盖同壳、跨壳、半径与变化正/负/无相关、伪变化半径更大、多模态。
- 使用 S7c 的真实 K/V 分布、实际每尺度温度和先验作校准；对照平方欧氏、余弦及经标定欧氏，分离径向尺度与角度的作用。
- 比较 held-out 检索/聚合和最终任务敏感性；每种条件使用共享场景及多个随机 seed，报告真正出现优势的条件及真实数据中这些条件的比例。

否定条件：H 的收益在强欧氏对照或真实分布下消失，则不继续研究半径扩大或曲率优化。

### S11：K/V 协同低失真压缩（当前最值得保留的新机制候选）

触发：S8b 证明 K 驱动与 V 驱动在不同真实错误类型中具有互补作用，且 S9b 表明改进能进入最终预测。优先实现第 6.4 节的固定尺度预算、共享分配、根节点归一化联合代价；只增加分配机制，不堆叠新的头、loss 或特殊激活。主张应是“变化感知、固定预算下的有用信息保留”，双曲贡献必须由同候选欧氏代价独立验证。

若 V-only 比联合更有效、成本更低，直接选 V-only；若 K-only 有效，则保留更简单 K-only；若 H 与 E 无可靠差异，可选欧氏压缩，不能为了论文命名强制保留 H。若动态分区延迟明显升高，则先优化候选树和向量化，无法满足效率目标时退回固定轻量分配。

### S12：流形局部卷积/邻域压缩

触发：S8b/S9b 表明主要信息损失来自局部边界、空间邻接结构或方向冲突，而不是简单的池化几何/预算不足。才比较同预算的普通深度卷积/局部加权与非负权重 Lorentz 局部均值。几何局部均值若权重归一化且非负，可保持流形；普通卷积后 Lift 不等于真正的流形卷积。匹配感受野、参数量、候选邻域、K/V 输出尺寸、训练策略和效率，不能将另加卷积与几何变换一起比较后归因于双曲。若已有自适应分区解决主要误差，不启动此实验。

## 10. 结果决策表与进入训练的条件

以下为本轮建议的预注册决策规则，不是已获得的统计结果，也不等于论文显著性标准。具体数值门槛如需调整，须在正式评价前明确，并使用 train/dev 或历史同协议噪声证据。

| 发现 | 下一步动作 | 不做什么 |
|---|---|---|
| S7c 的 guide+radius 无稳定增量，困难区也无一致收益 | 结束径向语义主线 | 不继续 OEM/重锚/学曲率 |
| S9a NOCTX 对真实预测几乎无影响，支路回写很弱 | 先查梯度与门控、局部残差、guide 监督关系 | 不立即开发自适应几何 |
| E-V 优于 BASE 或显著恢复信息，而 E-K 无收益 | 优先候选为欧氏 V 池化 + 当前 K 检索 | 不强制 K/V 同一几何 |
| Ecal-H 恢复 H 的注意力、回写和预测 | 双曲距离独立贡献证据弱；保留强 E 训练对照 | 不把未校准 E 的差距当几何创新 |
| H 校准后仍有一致有利差异 | 保留双曲评分，必要时启动 S10 | 不由几何差异直接推精度优势 |
| ADA-E/H 都比 FIX 更好，H 不优于 E | 自适应分配是候选，优先简单欧氏方案 | 不声称双曲分配贡献 |
| ADA-H 在同候选、同池化、同预算下优于 ADA-E，且真实下游有一致信号 | 优先双曲自适应压缩候选 | 不用 oracle 或合成误差代替证据 |
| K 与 V 驱动分别降低不同真实错误且互补 | 只补一组归一化联合代价与端点对照 | 不进行大量 α 搜索 |
| 自适应降低 SSE 但不改善预测，或增加 FP | 排查 guide 伪变化/噪声分配、readout 失配；必要时停止 | 不以重构误差作为最终任务结果 |
| 32 原型在相同 Q 下预测保真，且实际速度更好 | 极轻量候选成立，进入正式训练验证 | 不仅凭槽数宣称更快 |
| confidence 梯度修复后先验无任务价值 | 保留最简 OFF/share 对照，考虑删冗余头 | 不作为论文创新 |

### 10.1 本轮建议的停止规则

- 完成 S7c、S9a 的两组独立反事实、S8b/S9b 的真实同预算对照与 S13a-1 后，召开一次结构决策，不再无休止循环“修半径 → 重做合成”。
- 若 S9a 已表明检索基本不影响任务，允许暂缓 S8b 大规模扩展，但应先完成小规模真实保真与梯度诊断，明确止步证据；不得把未做标为已做。
- 对任何正面候选至少要求两库/两 seed 单列、同图配对指标、实际回写证据；无需每个场景都正向，但必须说明有效域与反例。CI 含 0 表示证据不足，非严格等价。
- 历史 Run10 使用 0.59 pp 作为 superiority 经验门槛、−0.36 pp 作为 noninferiority 经验门槛，来自特定协议噪声；可作后续正式实验的工程参考，不能把这两个数当作仿真 AUC/JS 的通用统计阈值。正式非劣应预先确定容忍区间并报告置信区间。

### 10.2 正式训练设计（仅方案，不在本轮擅自启动）

在机制选定并获得授权后，只保留最小充分对照：同一骨干、TAR/DCR、guide、训练协议、数据划分、Q 尺度和预算；从同一 MobileNetV2 预训练重新初始化。建议以同协议无检索 CTRL、固定压缩 E/H 基线、选定 ADA-E/H 为核心；若 S9a 选择混合几何，另设匹配的混合池化对照。不要将其他结构改动、先验修复和压缩机制合并成一个不可归因的大模型。

SYSU、LEVIR 先验证两个配对 seed 的方向，方案冻结后再扩 WHU、CDD 与必要种子。正式 test 只在方案确定且独立 val 选 best 后评价；最终指标只取同一 `train_log.txt` 最后一个完整 `=== TEST RESULTS ===` 至 `=== END TEST RESULTS ===`。不拿 checkpoint 名或 val 行代替。报告 Recall/Precision/OA/F1/IoU/Kappa，部署参数、计算口径（注意双曲逐元素运算的 FLOPs 统计遗漏）、实测延迟、FPS 与峰值显存；相同 RTX5090、输入 256²、batch、精度、warmup、同步及统计方法。部署折叠只针对 TAR/DCR 等可折叠结构，注意力/自适应分配保留真实推理开销。当前目标部署参数 ≤5M，但较少参数/槽数不自动意味着更快或创新。

## 11. 工程任务清单与产物组织

建议新增独立工具（以下文件名是计划，不是仓库中已存在的文件）：

```text
tools/simulation/
  s7c_capture.py             # 正确坐标、统计与探针
  s9a_counterfactual.py      # BASE、NOCTX、池化/评分/聚合独立反事实
  s8b_partition.py           # 共同候选树与可加代价 reference
  s9b_budget_fidelity.py     # 同预算真实下游、全量流式 reference
  s13a_prior_counterfactual.py
  s13a_grad_check.py         # 真实 logprior 路径单元检查

docs/simulation/hyperbolic_v5/  # 建议新目录，保留 v1-v4
  README.md                  # 最新真实状态，未完成明确列出
  CORRECTIONS_V5.md
  S7C_REPORT.md
  S9A_REPORT.md
  S8B_REPORT.md
  S9B_REPORT.md
  S13A_REPORT.md
  results/                   # 必要精简日志、汇总 CSV/JSON、对照图
```

服务器大体量张量、原始运行日志、逐图结果保存在该轮原有 `outputs/.../analysis/simulation/` 下独立子目录；不提交 checkpoint、数据、密钥、outputs 大文件。Git 仅包含诊断代码、文档、按项目规则允许的精简指标与规定快照。不得为了写报告虚构日志或填充未完成结果。新失败保留输出并定位原因，不擅自重启活动训练。

| 顺序 | 工作 | 执行验收 |
|---|---|---|
| 1 | A0 来源及冻结配置核查 | 每 checkpoint 来源可解释；实际 selection_split=val；严格加载成功 |
| 2 | A1/A2 与 S7c | 正确 ρ；四级和中间张量实际 parity；train/val 真分离；输出正确统计与配对 CI |
| 3 | S9a-0/1/2 | NOCTX；K/V 池化 2×2；距离/聚合 2×2 + Ecal；所有 BASE 对齐 |
| 4 | S8b | 无 GT 分配；每尺度预算严格一致；统一候选和池化；K/V 分离驱动 |
| 5 | S9b | 真实预测、同预算比较、有限图全量参考；组质量与数值 sanity |
| 6 | S13a-0b/1 | 真实 logprior 梯度；原 checkpoint 先验 OFF/GUIDE 等反事实 |
| 7 | A3/A4 最小收尾 | 真实半径、行中心化、正确归一化与先验；旧结论更正 |
| 8 | 综合报告与方向决策 | 结论分事实/推断/假设/未完成，提出一个最小可训练候选或明确不进入训练 |

可以将低成本 A3/A4 修复、S13a 单元测试与 S7c 数据诊断并行，但不因并行启动训练或抢占活动 GPU。真正的优先顺序是先保证真实证据正确，再完成关键反事实；不要因补充 MATLAB 图表延误 S8b/S9。

最终综合报告必须回答五个问题：

1. 真实 guide 之外的半径增量证据是否仍然不足？正确 K/V 半径与失真统计是什么？
2. 当前注意力检索是否确实影响最终变化检测？影响主要通过 K、V、距离还是聚合？
3. 温度标定是否解释了欧氏与双曲差异？是否有超出强欧氏对照的真实任务证据？
4. 在严格相同 KV 原型数下，自适应划分是否有益，K 驱动还是 V 驱动更有效，是否值得联合？
5. 最终应该选择哪一个最简单的候选结构？什么证据会否定它？真实效率是否支持极轻量目标？

## 12. 直接源码与结果依据

以下均固定到本轮审查的提交 `38c7342cb2789d80f5c375a9f52e858ff6b3b8ba`，避免后续 main 更新导致引用错位。仓库中的 V4 README/CORRECTIONS_V4 仍写 S7b 未完成，但 S7B_REPORT 与采集脚本已存在，应分别核对实际产物。报告中的服务器 CSV、原始 FP32 张量和冻结 runtime 尚未由本次网页对话直接读取，执行时需核验。本文不声称已重跑 MATLAB、SSH、修改仓库或启动训练。

- [V4 修正报告](https://github.com/YuqiWang-code/CASA-CD/blob/38c7342cb2789d80f5c375a9f52e858ff6b3b8ba/docs/simulation/hyperbolic_v4/CORRECTIONS_V4.md)
- [V4 C2c 日志](https://github.com/YuqiWang-code/CASA-CD/blob/38c7342cb2789d80f5c375a9f52e858ff6b3b8ba/docs/simulation/hyperbolic_v4/results/log_c2c.txt)；[C2c 源码](https://github.com/YuqiWang-code/CASA-CD/blob/38c7342cb2789d80f5c375a9f52e858ff6b3b8ba/docs/simulation/hyperbolic_v4/c2c_retrieval_v4.m)
- [S7b 报告](https://github.com/YuqiWang-code/CASA-CD/blob/38c7342cb2789d80f5c375a9f52e858ff6b3b8ba/docs/simulation/hyperbolic_v4/S7B_REPORT.md)；[S7b 采集脚本](https://github.com/YuqiWang-code/CASA-CD/blob/38c7342cb2789d80f5c375a9f52e858ff6b3b8ba/tools/simulation/s7b_capture.py)
- [S13a-0 日志](https://github.com/YuqiWang-code/CASA-CD/blob/38c7342cb2789d80f5c375a9f52e858ff6b3b8ba/docs/simulation/hyperbolic_v4/results/log_s13a.txt)；[S13a 脚本](https://github.com/YuqiWang-code/CASA-CD/blob/38c7342cb2789d80f5c375a9f52e858ff6b3b8ba/tools/simulation/s13_support.py)
- [V3 合成 S8](https://github.com/YuqiWang-code/CASA-CD/blob/38c7342cb2789d80f5c375a9f52e858ff6b3b8ba/docs/simulation/hyperbolic_v3/s8_compression.m)；[S8 日志](https://github.com/YuqiWang-code/CASA-CD/blob/38c7342cb2789d80f5c375a9f52e858ff6b3b8ba/docs/simulation/hyperbolic_v3/results/log_s8.txt)
- [C3b 日志](https://github.com/YuqiWang-code/CASA-CD/blob/38c7342cb2789d80f5c375a9f52e858ff6b3b8ba/docs/simulation/hyperbolic_v3/results/log_c3b.txt)；[R1b 日志](https://github.com/YuqiWang-code/CASA-CD/blob/38c7342cb2789d80f5c375a9f52e858ff6b3b8ba/docs/simulation/radius_semantics_v3/results/log_r1b.txt)；[R2b 日志](https://github.com/YuqiWang-code/CASA-CD/blob/38c7342cb2789d80f5c375a9f52e858ff6b3b8ba/docs/simulation/radius_semantics_v3/results/log_r2b.txt)
- [HyperbolicContext](https://github.com/YuqiWang-code/CASA-CD/blob/38c7342cb2789d80f5c375a9f52e858ff6b3b8ba/models/model/layers/hyperbolic_context.py)；[ManifoldContext](https://github.com/YuqiWang-code/CASA-CD/blob/38c7342cb2789d80f5c375a9f52e858ff6b3b8ba/models/model/layers/manifold_context.py)；[class_pooling](https://github.com/YuqiWang-code/CASA-CD/blob/38c7342cb2789d80f5c375a9f52e858ff6b3b8ba/models/model/layers/class_pooling.py)；[pyramid_context](https://github.com/YuqiWang-code/CASA-CD/blob/38c7342cb2789d80f5c375a9f52e858ff6b3b8ba/models/model/layers/pyramid_context.py)
- [Run10 配置](https://github.com/YuqiWang-code/CASA-CD/blob/38c7342cb2789d80f5c375a9f52e858ff6b3b8ba/train_scripts/CASA-MinorGoal/Run10/config.py)

**最终要求：本轮应从“不断修正抽象几何统计”转为“通过真实 checkpoint 的任务反事实决定结构”。优先得到可归因的结果，再讨论创新命名。只保留最小且有真实任务和效率证据的方案。**
