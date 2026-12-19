# CASA-CD：V3 仿真结论、问题复核与下一轮实验执行方案

> 日期：2026-11-26。审查基准：GitHub `YuqiWang-code/CASA-CD` commit `766cbe3fdc8defedc3a1583d24d43398d872579a`。本文承接《CASA-CD 仿真 V2 复核与 S7–S9 本轮执行方案》，根据本次已读取的 V3 源码、日志、S7 报告及 Run10 模型代码制定。本文是下一轮执行任务书，不是新实验结果。

## 0. 结论与执行目标

**本轮不再围绕双曲半径、曲率、OEM 大规模扫描。优先完成真实特征上的原型分配、压缩与检索反事实，确定双曲几何究竟在哪个环节有独立价值。**

V3 已经提供三条有价值的研究线索：①训练后 Q 半径比历史合成假设更大，不能依据小半径仿真否定几何；②32 原型配置的池内方向一致性与半径保留率低于 224 原型配置，提示紧凑压缩可能存在信息损失；③自适应划分在合成 oracle 工况下降低了重构误差。另有一个独立且明确的实现缺陷：`confidence` 支持度零初始化后被 `abs` 和 `clamp` 阻断梯度。

但现有实验尚不能证明径向语义无效、双曲注意力更优、自适应双曲压缩优于欧氏压缩，或压缩失真下降一定带来 F1 提升。下一轮必须把这些问题逐一闭环。

### 0.1 本轮必须完成的任务

| 优先级 | 任务 | 核心问题 | 是否需要重训主模型 |
|---|---|---|---|
| P0 | A：V3 关键证据修正 | 消除评分、探针、标签、预算与失真代价错误 | 否 |
| P0 | S7b：真实特征重新诊断与落盘 | 半径是否有额外信息？哪类 Token 被压缩损失？ | 否 |
| P0 | S8b：真实特征等预算压缩 | 自适应分配是否有效？双曲分配是否额外有效？ | 否 |
| P0 | S9a/S9b：真实注意力与下游反事实 | 压缩和几何改变是否真正传到 V、残差与预测？ | 否 |
| P0（可并行） | S13a：support 梯度复现与冻结模型先验对照 | confidence 为什么失活？先验是否有任务作用？ | 否；允许独立微型梯度/探针检查 |
| 条件性 | S10b：补充几何适用条件 | 真实证据支持时解释几何收益来自何处 | 否 |
| 条件性 | S11/S12、S13b：候选结构验证 | 通过前述门槛后才提出正式训练矩阵 | 需用户授权 |

S13 为本文件对支持度专项的新增编号，不代表仓库已存在该实验。A 中仅修复能够改变研究判断的旧仿真，不强制把所有历史图重新绘制。S7b、S8b、S9 是本轮主线，不能用合成替身代替真实结果。

```mermaid
flowchart TD
    A[修正 V3 关键错误] --> B[S7b 真实 checkpoint 诊断和特征采集]
    B --> C[S8b 等预算原型压缩]
    B --> D[S9a 固定原型几何与聚合反事实]
    C --> E[S9b 压缩与最终预测]
    D --> E
    B --> F[S13a 支持度梯度与先验诊断]
    E --> G{任务证据支持哪种机制}
    F --> G
    G -->|分配有效且双曲有额外贡献| H[S11 双曲低失真自适应压缩]
    G -->|分配有效但双曲无额外贡献| I[普通欧氏自适应压缩]
    G -->|边界结构是瓶颈| J[S12 局部结构压缩]
    G -->|检索度量有贡献而分配无收益| K[保留有效度量并精简压缩]
    G -->|主要问题在 support 或回写| L[单独修复对应机制]
    G -->|均无任务证据| M[暂停该创新路线]
```

## 1. 当前仿真结论：哪些能够使用，哪些必须撤回

### 1.1 完成状态与证据层级

| 实验 | 实际完成内容 | 状态与可使用范围 |
|---|---|---|
| V1 H1–H5、S1–S6 | 初始几何与半径仿真 | 保留历史；错误数值不得作为最新证据 |
| V2 C1 | 距离、映射、OEM、等半径等数学检查 | 多数恒等式成立；C6 坐标与半径口径须重做 |
| V3 C2b | 逐 Token 半径、检索、软注意力、先验扫描 | 已运行；软注意力与先验结果需修复 |
| V3 C3b | 互斥 fit/eval、内容与度量 2×2、独立噪声 | 较 V2 严谨；仍不能严格归因噪声和 K/V 内容 |
| V3 R1b | 随机权重谱上界、五类半径、方向一致性 | 数学机制成立；非真实 checkpoint 谱上界 |
| V3 R2b | 四库 val 替身特征、先缩放后 Lift | 仅说明手工特征的行为，不是训练特征 |
| S7 | Run10 6 臂×2 库，报告每组 120 val +32 train，CPU | 池化与半径统计有实际价值；增量探针分割错误；原始服务器数据本次未核验 |
| S8a | 6 种合成工况，B=32/224，四臂 | Oracle 类别、预算和划分规则问题；仅探索性 |
| S8b/S9 | 真实特征压缩、完整软注意力与最终预测 | 尚无实际执行产物 |

仓库 `CORRECTIONS_V3.md` 的前段、后段及 README 末尾存在状态不一致（部分仍称 V3 修正未实现）。按实际脚本与结果日志认定 C2b/C3b/R1b/R2b/S8a 已执行；不要把合成 S8a 写成真实 S8b 已完成。后续统一更新状态表。

### 1.2 五条目前最有价值的发现

#### （1）直接 Lift 的半径没有凭空增加信息

令 `a` 为投影输出，`z` 为真正进入 Lorentz Lift 的空间坐标。曲率 −1 下：

$$x=(\sqrt{1+\|z\|^2},z),\qquad \rho=\operatorname{asinh}\|z\|.$$

Q/K 的 `z=a/sqrt(d)`，V 的 `z=a`。直接 Lift 与标准 Exp 映射不同。半径是投影范数的严格单调函数；它是否有任务语义由学习到的特征决定。固定权重下的谱上界、等半径排序一致、等半径成员的 Lorentz 池化公式都是数学事实；不能外推成所有半径区间的软注意力等价。

等半径成员，权重和为 1，单位方向为 $u_i$ 时：

$$A=\left\|\sum_i w_i u_i\right\|,\qquad \rho_{pool}=\operatorname{atanh}(A\tanh\rho).$$

这说明方向抵消会导致收缩，OEM 在所有成员半径相同时不起作用。非等半径必须用实际加权 Lorentz 和；不能用 Q/K 平均半径比反解 K 池内一致性。

#### （2）真实半径量级已经推翻历史小半径假设

S7 报告的 R_FULL Q 半径均值：

| 模型/库 | s0 | s1 | s2 | s3 |
|---|---:|---:|---:|---:|
| R_FULL-2334 SYSU | 0.971 | 0.871 | 0.891 | 0.940 |
| R_FULL-2334 LEVIR | 0.933 | 1.131 | 1.167 | 1.222 |
| R_FULL-2335 SYSU | 0.778 | 0.746 | 0.770 | 0.878 |
| R_RES-2334 LEVIR | 未检索 | 未检索 | 1.214 | 1.341 |

不能继续把 0.47 当作当前模型统一 Q 半径，也不能把随机初始化上界 1.093 当作训练后权重的上界。LEVIR 在所列配置上呈一定尺度趋势，SYSU 并不严格单调；不能称为语义层级已经形成，更不能由此断言层级对任务无用。

S7 的 p+radius 结果并非真实 train→val 探针；因此“半径在真实模型中没有独立信息”必须撤回为待验证。报告表中还存在上升例子（如 R_FULL-2335 LEVIR s3：0.9895→0.9950），不能写“一律不升”。

#### （3）软注意力是合理研究对象，但 C2b 的 22% 不能作为几何效应

C2b 日志 κ=0.2：历史档 JS 距离 0.00938、V 相对差 0.012；新档 JS 距离 0.133、V 相对差 0.220；新档 Spearman 0.9973、top-1 一致率 0.882。它提示排序一致不代表聚合一致。由于 `geo` 用负距离、`euc_z` 用负平方距离，且没有实际温度，V 取单位键方向，数值不能作为真实 HRA 的独立几何贡献；JS 距离 0.133 也不能解释为注意力改变了 13.3%。

#### （4）差分内容与几何可能存在条件性协同

C3b 场景级 AUC 的原始记录（单位 pp 为百分点）：

| 噪声 sigma（对应 seed） | D−T2 @ E | D−T2 @ H | H−E @ D |
|---|---:|---:|---:|
| 0.70（11） | +0.86 | +0.30 | −0.67 |
| 0.35（12） | +0.08 | +1.31 | +0.97 |
| 0.20（13） | +2.84 | +4.18 | +2.52 |

低噪声档 D−T2 @ H 的场景 bootstrap CI 为 [+0.61,+8.82]，H−E @ D 为 [+1.10,+4.13]。其余档多未排除零。三档汇总 T-E/T-H/D-E/D-H 为 0.8720/0.8747/0.8846/0.8940；+1.26 pp 是欧氏组的内容差，不是双曲组（双曲组约 +1.93 pp，按表中四臂均值相减）。不同噪声对应不同生成 seed，不可称为已证明的噪声因果效应。差分可能消除共享外观也可能累积独立噪声，这是机制依据，不是实际 F1 结论。

旧 V1 +22.84 pp、V2 +7.56/+9.38 pp 均不得继续作为当前严格口径的收益。GT 原型诊断不保证是数学上的性能上界（高噪声 D-H 中 oracle 甚至略低于无监督）。

#### （5）压缩预算可能是瓶颈，support 存在具体实现缺陷

S7 报告中 R_FULL-2334 SYSU K 半径保留率为 0.923/0.859/0.860/0.871，方向一致性 A 为 0.957/0.912/0.911/0.922；R_LEAN-2334 SYSU K 保留率为 0.653/0.667/0.713/0.750，A 为 0.710/0.724/0.771/0.817。224 原型配置中池内成员 CV 通常较小，32 原型配置较大。V 收缩也值得看，但幅度变化不等于任务信息损失。跨训练臂比较混合了网格、support、检索尺度及训练权重，必须同 checkpoint 离线替换网格才能归因。

S8a 多模态工况 B=32 的欧氏重构误差：FIX=0.7125、ADA-E=0.3859、ADA-H=0.3417。说明该 oracle 合成条件下自适应划分有潜力，不是可部署证据。B=224 边界混合中 ADA-H=0.3146、ADA-E=0.2984；双曲划分不是所有场景都更好。当前预算实际按区域数，不是原型数；必须纠正。

`ManifoldContext.support_head` 零初始化，confidence 分支在零点 `abs` 导数为 0，`clamp_min(1e-6)` 继续截断梯度。只要无其他有效梯度路径，初始状态会一直保持。S7 报告观察到 confidence support 约为常数 1e-6；表中 min=1e-6、max=0.0 的不一致需核对原始精度和统计字段，不能据四舍五入值推导绝对恒定。独立复现见 S13a。

### 1.3 当前研究方向决策

| 方向 | 决策 | 理由 |
|---|---|---|
| OEM、径向重锚、单纯扩半径 | 暂停新设计及训练 | 半径增量证据不充分，不能解决方向冲突；优先级低而非被证明永远无效 |
| 可学习曲率 | 暂停 | 尚无针对性任务机制证据 |
| 删除温度参数 | 不允许据现有仿真删除 | 温度会改变真实多键 softmax、相对先验强度和 V |
| 差分 K/V 内容 | 保留，做固定 Q 的对照 | 现有合成收益条件性，不能直接归因于实际 K/V |
| 自适应原型分配 | 主攻方向 | 直接针对固定压缩的可能信息损失 |
| 双曲距离与 Lorentz V 聚合 | 保留到 S9 决策 | 两者作用应独立验证 |
| support | 修复与单独归因 | 已发现结构性梯度问题 |
| 流形卷积 | 暂缓 | 只有确认局部结构损失且自适应划分不能解决才触发 |

## 2. 执行环境、模型口径与操作边界

1. 执行前读 `AGENTS.md`、`README.md`、`.codex/STATE.md`、`.codex/SERVER.md`、对应轮次 manifest 和冻结源码。检查 GPU 与队列；不抢活动训练卡、不停止无关进程、不改活动 runtime。S7b/S8b/S9 可优先 CPU、分块计算或空闲 GPU。正式新轮训练、续训、修改训练协议需用户授权。
2. Run10 冻结 runtime 报告路径：`/home/yqwang/outputs/CASA-CD/CASA-MinorGoal/Run10/runtime`；checkpoint：`/share_datasets/yqwang/checkpoints/CASA-CD/CASA-MinorGoal/Run10/<arm>/<dataset>/best_model.pth`。数据根 `/share_datasets/CD`，环境 `casacd`；实际运行路径以 manifest 与脚本为准。不可把 main 源码直接用于解释不匹配的历史 checkpoint。
3. 同一 checkpoint 进行所有冻结反事实，固定输入与预处理，`eval()`、FP32、TF32 关闭。只对 train/val 做诊断、选方案、选温度；test 不参与本轮。标签遵守 gray>=128，最终预测阈值 prob>0.5。按真实训练 evaluator 的输出分辨率与上采样顺序计算指标。
4. 当前 Run10 源码口径：四级 T_s/D_s 为 64 通道、64/32/16/8 空间大小。Q 取 `qk(LN(T_s))/sqrt(d)`，K 取 `qk(LN_diff(D_s))/sqrt(d)`，V 取 `v(LN_diff(D_s))`；K/V 共享 guide p/1−p 分配。d=32、heads=1 为当前参考配置，运行时从模型读取。四尺度全部为 K/V 来源，只有 `retrieval_scales` 决定哪些尺度产生 Q。
5. 224 原型 = 四尺度区域数 [64,16,16,16] × 两类；32 原型 = [4,4,4,4] × 两类。完整 Q 数为 5440，粗两尺度 Q 数为 320；不得把粗尺度检索等同于只取粗尺度 K/V。
6. 当前 attention logits = `-d_H^2/(2*tau_s^2)+log(support)+scale_bias-log(N_s)`。`ManifoldContext` 还有独立 `support_head`、Lorentz V 聚合、occupancy、mean_gate、位置通道、level 支路、gamma_context 和局部残差。保留实际执行的这些计算，不根据注释臆造行为。V 返回 Lorentz 空间分量，不是严格 Log 映射。
7. 原始 V1/V2/V3、S7 日志不覆盖；新增版本目录与纠错表。大体积特征、原始逐图结果、checkpoint 留在服务器 analysis 目录。Git 仅允许源码、文档、轻量摘要与规定快照，不提交数据、权重、凭据。记录真实命令、checkpoint 路径和 epoch/step（可取时）、数据清单、运行时源码、种子及 dtype；不新增无关框架或哈希。

## 3. 阶段 A：必须修正的 V3 仿真问题

### A1. C2b：真正匹配距离评分与注意力

文件：`docs/simulation/hyperbolic_v3/c2b_retrieval_v3.m`、`hyperbolic_v2/hyper_setup2.m`。

当前 `Lg=-S.lorentz_dist(...)`、`Le=-S.euc_sqdist(...)`；实际代码使用负平方距离和温度。`geo_norm` 还将目标范数乘了 `sqrt(d)`，但输入已经是缩放后的 `z`，这会把目标半径推大，不能解释成等目标半径的归一化。

修正：

```matlab
% zQ/zK 已经是真正进入 Lift 的空间坐标，均为 N×d
DH2 = S.lorentz_dist(S.lift(zQ), S.lift(zK)).^2;
DE2 = S.euc_sqdist(zQ,zK);
DP2 = S.euc_sqdist(S.pball(zQ),S.pball(zK)); % 仅坐标诊断
LH = -DH2/(2*tau^2) + common_prior;
LE = -DE2/(2*tau^2) + common_prior;
PH = S.softmax(LH); PE = S.softmax(LE);
% 等半径控制：不再乘 sqrt(d)，零向量单列处理
zQn = zQ ./ max(vecnorm(zQ,2,2),1e-12) * sinh(rhoQ_target);
zKn = zK ./ max(vecnorm(zK,2,2),1e-12) * sinh(rhoK_target);
```

- 两种半径档共用同一场景、方向、类别、尺度和基础噪声。当前代码在半径档循环内重新随机生成 M 和方向；将生成移到外面。kappa 扫描用一个固定标准正态数组乘 kappa，而不是每档重抽；至少 5 个独立场景种子。
- 使用真实 S7b 的 `rho_Q`、`rho_Kproto` 分尺度统计（不是 Kmember CV 或 Q/K ratio）设定半径档；真实 CV 统一 `std(rho,1)/mean(rho)`，另报 z 范数 CV 并明确字段。`kappa` 只是 lognormal 扰动参数，不等于实测 CV。
- 同时做相同 tau 的度量替换和仅用 train/dev 拟合一个温度的对照；保留 softmax 中先验的相对权重。不要用拟合温度的结果替代固定温度结果。V 使用同一独立值向量或真实捕获 V，不用单位键方向冒充真实 V。
- 同时报告逐查询 Spearman、top1 agreement/flip、分类召回/精确率、JS 距离（平方根形式，非百分比）、注意力熵、V 绝对 RMS 差与相对 RMS 差、余弦。近零参考向量的相对误差单列。先验对照见 A2。
- C1-C6 补一组真正 z 坐标的仿射残差：给定真实 rho 时先用 `sinh(rho)` 构造空间坐标；欧氏对照 `S.euc_sqdist(zq,zk)`，不是 Poincaré 坐标；报告相对 logit 跨度的残差。等半径排序测试应同时验证 softmax 并不严格相等。
- 检查 `hyper_setup2` 通用算子：目前 `lift_direct` 高维拼接与 `l2_normalize` 对 2D 矩阵的维度处理不符合部分注释，限定 N×d 输入或修复并加维度断言；`frechet_mean` 是近似方向更新而非严格 Riemannian Fréchet 求解，未验证前不作为真均值基线。OEM 权重应非负、总质量正。若本轮不调用这些函数，不必扩展其实现。

验收：两种平方距离与模型 Python 参考在有限输入上匹配；等半径排名一致、完全相同 logits 的 JS 和输出差为零；零向量与极端值稳定；共用样本的身份可检查。旧 22% 若变化，记录真实变化幅度，不强求复现。该合成修正只是 sanity，真实结论由 S9a 决定。

### A2. C2b：先验扫描修复（不能再用随机标签重贴已有特征）

当前 p=1/3/5/10/20/50% 扫描重新随机生成 `clsK/clsQ`，但沿用最后一个半径档已生成的 `zQ/zK`，使类别标签和特征不对应。且先验用 oracle 类频率、实际仅执行欧氏距离，不是注释中的 geo/euc 双对照；未实现 dev 选 lambda。高背景比例下总体正确率还容易掩盖变化召回。

操作：每个 p 重新按相同类别条件分布生成成对特征与标签（可用同一 uniform 随机数阈值分配类别）；保持各尺度前景/背景原型数与实际 paired 结构一致，p 改变成员分布和 support，不随意改变原型类别标签。四组固定距离 only、+class support、+count bias、+both；geo 与 euc 都运行，真实 guide 噪声或训练拟合的预测先验与 GT oracle 分列。固定 lambda=1 为模型匹配臂；需要调 lambda 时独立 dev 决定后冻结。报告 AP、变化召回/精确率、balanced accuracy、尺度命中率、FP/FN。跨尺度检索不是必须选回同尺度，尺度命中率仅诊断，不是任务目标。

此项不需要再扩大合成数据量。真实先验效应最终由 S13a/S9 判断。

### A3. C3b：补充噪声×seed 正交与固定查询

文件：`c3b_content_v3.m`。目前每个 sigma 只对应一个 seed，且原型构造与查询同时改变内容。继续做最小的 3 seed×3 sigma 交叉设计（沿用 11/12/13 与 0.70/0.35/0.20），每个种子各噪声档共享场景、类别、变化位置和基础标准噪声。保留 15% 主档；另在 5% 或实际弱变化分布补一个稀疏 sanity，不进行无关的大扫描。

增加两个层次：

- 原 C3b 问题：内容 T2 或 D 同时用于查询和原型，几何 E/H，fit 与 eval Token 互斥、中心在两几何间共享。明确它是内容表示判别探针。
- 模型匹配问题：Q 固定为同一融合内容表示，只换 K/V 来源（融合内容 T 或 D）；两几何使用同一中心与分配。固定 guide 或共用预定义的预测 p，避免将变化概率改善混入内容效应。若冻结真实模型上的替换存在分布偏移，仅作 S9 附加反事实，不作为训练收益。

空类别的 oracle fit 不得求空均值后传播 NaN，预先定义训练侧 fallback 或将该工况标为不可评，并报告有效样本数；不能按 eval 标签补中心。使用平均秩 AUC、按相同 score 阈值分组的 AP，单类场景 AUC 记 NaN 但保留其 FP/FN。报告每个 sigma 的跨 seed 配对差、场景重采样 CI、交互项、AP、弱变化召回。GT 原型称 oracle 参考而非保证上界。主表与 bootstrap 复用同样样本；朴素同点版仅作协议敏感性诊断，不将其全部差归因于标签泄漏（fit 样本量也不同）。

### A4. R1b/R2b：核对残余统计口径，不重新做无关影像替身实验

R1b 已修正 Q/K/V 缩放路径和随机谱上界，保留等半径解析式的 1.72e-15 检查。报告中的“20 万样本”与 A 节 `n=20000` 不一致，核对实际循环规模；真实谱上界若需要，用同一 checkpoint 的 W、LN gamma/beta 计算，不能把初始化谱与训练后均值相除。

R2b 已先缩放后 Lift；再次核对 `pool_radius_vec` 返回的是空间坐标范数，调用方是否统一 `asinh`，保留率分子与分母必须同为 rho（或者同为范数并另命名）。四库手工特征的 AUC 0.4304/0.4933/0.4811/0.5200 仅作替身诊断；LEVIR CI 低于 0.5 表示在该评分方向存在反向关系，不是无信息的证明。硬/软/外部 p 若预算、权重及类数不同，不得当成公平算法对照。若不影响 S7b/S8b，无需重跑全部四库替身仿真。

### A5. 文档修复

创建 V4 或下一版纠错表（目录名称按项目约定），逐条标注“仍成立 / 受控条件成立 / 数值待复现 / 失效 / 未完成”。重点撤回：半径没有独立信息已经确定、22% 是真实几何收益、S8 B=32 等于 32 KV、双曲自适应普适优越、support 合成 lambda=0 是真实失活的因果证据。更新报告中的完成状态、合成和真实分栏、单位与数值来源。

## 4. S7b：真实特征重新诊断与张量采集

### 4.1 研究问题与最小实验范围

**S7b 要解决两个问题：真实半径是否提供 guide 之外的信息，以及哪些 K/V 信息在固定压缩后丢失。** 不需要重训主模型。

优先选 R_FULL-2334/2335 × SYSU、LEVIR（4 个 checkpoint），再选 R_LEAN 或 R_COMPACT 的可用对应种子做紧凑配置诊断。R_RES 可用于验证只在粗层查询是否损失任务信息。优先完成同一冻结权重下的 32/224 预算反事实，再比较不同训练臂，不将后者当作纯预算效应。若资源有限，先 R_FULL-2334 两库，但最终报告注明哪些种子缺失。WHU/CDD 待有对应 checkpoint 时扩展；不可用替身冒充四库真实证据。

### 4.2 首先修复采样、加载及探针错误

文件：`tools/simulation/s7_capture.py`、`s7_aggregate.py`。当前程序：

```python
run(val_loader, 'val', args.limit, collect_probe=False)
run(train_loader, 'train', args.train_limit, collect_probe=True)
```

随后对训练像素随机抽样并二等分。报告中的“train 拟合、val 评价”与实际代码不符。训练像素随机切半还会将相同影像中的高度相关像素分到两组，造成评估乐观。当前 `make_loader(..., 'train')` 在 main 中包含随机裁剪、翻转、旋转、交换和 shuffle；需核对冻结版本，不能把该路径写成固定 train 前 32 图、无增广。

修正规范：

- 先生成并落盘明确的 train/val 样本清单（样本 ID、原始场景组 ID 若可取）；按原始场景分组，避免相邻切片跨诊断拟合/评价分割。train 固定抽取 32–64 图作为初始探针拟合，val 每库固定 120 图作为快速诊断，条件允许扩到完整 val。优先覆盖无变化图、小变化占比图和高变化占比图；若额外分层过采样，分层结果单列，不冒充原分布指标。所有方法共用清单。
- train 与 val 使用相同的确定性评估预处理（仅标准 resize、normalize、ToTensor），数据路径仍来自各自 split。禁用 shuffle、增广和 drop_last；记录实际图片数及有效混合图数，不把 `args.limit` 当已读数量。
- 加载冻结源码及权重，`strict=True`；若确有版本差异，先列出 missing/unexpected 的完整键并解释，不接受未加载的随机初始化 HRA 参与诊断。核对 best 权重选自 val，而非 test；核对当前文件是否还在被训练进程更新，选择稳定的只读快照。
- 建立 `probe_data['train'][s]` 与 `probe_data['val'][s]`，二者都采集；禁止从合并像素数组中随机划分 train/val。标准化均值/方差、拟合参数、正负权重、阈值等仅由 train 或其内部 dev 确定。固定相同的像素抽样索引给各探针。val 不参与调参数。
- 现有 `support` 记录的 `query_scale` 是尺度索引 0–3，不是 H/W，不能再用 `size_to_scale.get(query_scale)`。`pool_rows.scale_index` 当前写入类编号，应明确分为 `source_scale`、`class_id`，查询尺度字段与来源尺度字段分开。
- 现有 `Recorder` 只保留统计所需 Q、support、池化成员/权重，并未真正落盘完整 logits/K/V 等。扩展为可开关的采集器，保留原始函数返回值，默认不改前向。`pool_stats` 中 `mass=wsum` 来自已经归一化的权重，通常接近 1，不能称为原始类质量；另采集 `membership` 与其和。`cv_within` 当前未按类权重计算，应同时报 unweighted 与 weighted CV；不要把两者混用。
- parity：每个 checkpoint 首批至少 4 张图，比较所有四级输出与需要的 aux 输出、首级二值差、原型 K/V、support 及注意力；统计无修改版本与采集版本的最大差，优先逐位相同，若出现非零先定位。不要只用一个 R_FULL 的首级 parity 推定全部臂一致。GPU 推理若需要，遵守该轮正式精度协议。

建议伪代码：

```python
# pseudo: loader 构造须与实际冻结数据集代码一致
for split in ('train', 'val'):
    loader = deterministic_eval_loader(split, frozen_sample_ids[split])
    for sample_id, image, target in loader:
        with torch.no_grad(), Recorder(context) as rec:
            outputs, aux = model(A, B, return_aux=True)
        save_statistics(split, sample_id, rec, outputs, target)
        save_probe_rows(split, sample_id, rec, target)
        if split == 'val' and sample_id in feature_ids:
            save_feature_chunk(rec, outputs, target, sample_id)

# 每个尺度、checkpoint 独立；所有方法共享抽样与评价像素
stats = fit_standardizer(train_x)
probe = fit_model(stats(train_x), train_y)
val_score = probe(stats(val_x))
```

### 4.3 必须采集的真实张量与元信息

| 类别 | 采集项 | 用途 |
|---|---|---|
| 输入/样本 | 样本 ID、split、A/B、GT 或可复用的加载索引 | 复现、错误类型与可视化 |
| 来源特征 | T_s、D_s、LN(T_s)、LN_diff(D_s) | 内容与几何来源定位 |
| 原始 Q/K/V | 投影 raw、实际 z、各尺度 Q/K/V 网格 | 固定权重重建、不同池化与几何对照 |
| 分配 | guide logits、p、p/1−p、原始类质量、归一化权重、网格索引 | S8b 同分配对照与 mass 参考 |
| 原型 | K/V、content pooled、prototype_occupancy、区域/类/尺度标识 | S8b/S9 重建 |
| 注意力 | tau_s、scale_bias、实际 support 与 support_head 输出、logits/attention（分块或重算） | S9a 与 S13 |
| 回写 | retrieved、own_value、discrepancy、gate、level、gamma_context、local residual、增强后特征 | 找出变化是否被回写消除 |
| 预测 | 四级 logits、最终首级预测、TP/FP/FN/TN、各尺寸统计 | 下游反事实 |

可按实际接口精简重复张量。每图按尺度落盘 `.pt` 或 `.npz`，保留 FP32 原始特征、明确维度顺序及真实缩放；半径和几何代价的参考计算可使用 FP64。只保留 S8/S9 所需张量（避免全量 Q×K 矩阵落盘），全量参考以流式重算为主。先用 8–16 图验证磁盘/内存用量，再扩到固定 120 图清单；可分块写入与读出。GPU 张量先 detach/cpu；不得把训练图或大批完整张量提交 Git。标签文件只供评价函数，S8b 部署候选构造函数不接收 GT。

### 4.4 S7b-A：半径是否有任务增量信息

对每个 checkpoint、检索尺度、同一批 val 像素，比较：

| 探针 | 输入 | 目的 |
|---|---|---|
| P0 | 原始 guide p（或 logit(p)）直接评分 | 无拟合基线 |
| P1 | guide logit | 相同训练/标准化口径的单变量线性校准 |
| P2 | Q 半径、Kmember 半径分别 | 区分查询内容与差分证据 |
| P3 | guide logit + 对应半径 | 检查增量信息 |
| P4 | guide logit + 对应原始投影范数 | 判断是否只是范数语义；与半径为单调变换 |
| P5（诊断） | guide + 方向特征（固定低维或线性 probe），再加半径 | 判断方向是否比半径有更多条件信息；匹配容量与正则 |

P1/P3/P4 使用相同拟合器、正则、训练样本。P0 直接 AUC/AP 无需拟合；训练一个简单单变量探针仅为公平比较，不给每臂额外调参。若非线性关系仍有疑问，只做预注册的小型非线性探针（同容量、train dev 选超参），不能靠不断增加模型容量找到表面增益。P3 与 P1 计算配对 ΔAUC、ΔAP、BCE/NLL 与校准，按图或原始场景组 bootstrap 95% CI；同时报 per-image macro（有效混合图）和 pooled 结果。绝不能以海量相关像素为独立 bootstrap 单元。

标签下采样：主探针使用固定的面积占比/多数标签，与特征尺度对齐；单列少数变化像素被多数规则过滤的比例。边界和小目标额外按输入分辨率与 GT 连通域分层，在固定规则下比较（如面积 1–64、65–256、>256 像素为预定义初始档，若 val 分布太稀则在 train 上重设并记录）。不把下采样后丢失的小目标计为模型没识别。

必须统计 TP/FP/FN/TN、弱变化、边界带（固定 1–3 px，定义及空集规则写清）、小目标上的分布；同时比较 p 接近 0.5 的不确定区与高置信区。TP/FP/FN/TN 按实际最终预测与 GT 定义，不能用 guide 自身阈值冒充最终输出。分类标签与半径所在尺度匹配，保留混合像素比例。

判定：若 P3 相对 P1 在两库和多个 checkpoint 上未见稳定正向 AP/AUC 或校准收益，尤其错误子集无收益，则继续暂停 OEM/径向重锚；只能称“当前特征与探针未发现增量证据”，不能宣称半径永远无效。如果增益集中在 FN/FP 或尺度间，才触发针对该信号的受控 S10b；不立即发明新径向 loss。

### 4.5 S7b-B：真实压缩信息损失与方向分布

对每个尺度、区域、类别同时记录以下指标：

- `rho_Q`、`rho_Kmember`、`rho_Kproto`、`rho_Vmember`、`rho_Vproto` 的中位、分位数、CV；K/V 分开，尺度内与跨尺度分开。
- 原始类质量 $M_c=\sum_i m_{ic}$（`m_i+=p_i, m_i-=1-p_i`）、平均占比、归一化权重 $w_i=m_i/M_c$、ESS=$1/\sum_iw_i^2$ 及 ESS/区域像素数。对 M≈0 的类单列，不能将其无效原型混入平均值。
- 加权方向一致性 $A=\|\sum_i w_i u_i\|$，半径加权 CV、原型/成员加权平均半径比；零向量的方向无定义，单列或采用固定有效掩码。ESS 小可能代表权重集中或区域本来很小，不直接证明小目标漏检。
- 类内 Euclidean SSE、平方测地失真、Lorentz 弦代价，比较变化和背景；额外统计原型间冗余、原型占比、任务错误子集覆盖。
- 对同一 checkpoint 的同一 Q/K/V，分别按真实网格 224 与 32 做重建，确认预算降低是否真的造成额外失真。各训练臂的统计仅作外部一致性检查，不能替代该反事实。

输出：按库/seed/尺度/类的表、预算曲线、原型失真热点与 FN/FP/边界叠加图、逐图配对结果。由 S8b/S9 验证这些失真是否有任务意义，不仅看收缩。

## 5. S8b：真实训练特征上的低失真自适应原型压缩

### 5.1 研究假设与实验设计

假设：固定网格将方向、变化内容不同的成员合并，压缩预算较小时可能损失变化模态。自适应分配可减少该损失；双曲几何的划分代价有可能优于普通欧氏代价。两条假设必须分别验证，不能把共同收益归为双曲创新。

现有 `s8_compression.m` 的问题：GT `lab` 参与 `region_cost` 与 `eval_regions` 中的原型形成；`B` 实际是区域数，预算上限翻倍且空类不生成实际原型；E/H 使用不同候选切分方向；E 的方向公式不是普通 PCA；`region_cost` 对类内权重归一化后再次除成员数，不具有可加性；FIX 不是当前均匀网格；`eval_regions` 只按真实类成员评价且对零原型未计方向误差。等半径反向工况对独立均匀随机方向翻号，并不能产生真正共享方向的相反模态；稀疏小目标圆半径 0.08 对应的理论面积约 2%，也不保证恰好 3%。这些合成结果只能作为探索性记录。

### 5.2 先做 S8b-0 合成 sanity（小规模修正）

生成 6 类工况：单模态、同类反向等半径、多模态、稀疏小目标、伪变化异常点、边界混合。为反向工况构造共享主轴 ±u 并加小角度噪声；用固定数量和空间位置构造 3% 目标，报告真实比例。每类至少 5 个生成 seed，所有方法复用样本、预测 p 与候选树。

模拟 guide p：构造有噪声的可控评分，包含 FN/FP（不以 GT 直接作为部署权重）；oracle p=GT 独立标注，不能进入主结果。合成 p 可由 GT 条件生成以控制质量，但说明这是模拟预测噪声，并独立测试质量变化。采用真实张量的 32 维与半径范围，或先低维单测；两档预算必须使用相同总原型数量。报告背景与变化失真，不只看总体 SSE；真实标签仅由独立 evaluator 读取。每个工况先通过预算、分区、数学代价与权重一致性检查。此 sanity 的作用是确保算法实现正确，不替代真实实验。

### 5.3 原型预算：严格保持 K/V 数量一致

| 总原型数 B | 每尺度区域数 L_s | 每尺度原型数 | 说明 |
|---:|---|---|---|
| 32 | [4,4,4,4] | [8,8,8,8] | 当前 compact 主档 |
| 224 | [64,16,16,16] | [128,32,32,32] | 当前 full 主档 |
| 64/128（可选） | 预先固定各尺度区域数 | 总和恰好 B | 预算曲线，FIX 与 ADA 完全一致 |

本轮不同时学习跨尺度预算分配，先固定每尺度额度，排除 scale count 混淆。建议主档 32 与 224；如 64/128 找不到等价规则网格，先定义确定性的固定矩形分区并说明与现有网格差异。区域必须互斥、完整覆盖，区域数恰好 L_s；每个区域始终输出 change/background 两个槽。若类质量为零或数值过小，使用一致的 fallback（例如预先定义的安全原型并屏蔽该类注意力），记录无效槽数；不得增减预算、读取 GT 填充或遗漏小目标。原型计数同时报告槽数与有效槽数，分配过程需能达到目标预算。

### 5.4 四臂主实验：隔离“如何分配”而非“如何求重心”

| arm | 区域划分 | 分裂代价 | 最终 K/V 池化 | 注意力度量（S9b 第一组） |
|---|---|---|---|---|
| FIX-E | 原始固定网格 | 不使用 | Lorentz | H |
| FIX-H | 同一固定网格 | 不使用 | Lorentz | H |
| ADA-E | 同候选树、自适应 | 欧氏加权 SSE | Lorentz | H |
| ADA-H | 同候选树、自适应 | Lorentz 弦代价 | Lorentz | H |

FIX-E/FIX-H 在此设计下应完全一致；这是 sanity，不是双曲与欧氏池化本身等价的证明。两自适应臂仅在划分评分时改变代价；最终 K/V 原型均按相同 Lorentz 重心计算，保持同 guide、support、occupancy 规则、tau、Q 与 readout。E 代价的最优中心为欧氏均值，H 代价的最优中心为 Lorentz 重心，属于各自评分定义；统一最终中心并在共同指标下评价。另可做 ADA-E+欧氏最终池化、ADA-H+欧氏最终池化，隔离重心选择，优先留给 S9a，避免主四臂混合变量。

### 5.5 候选划分：简单、可部署、严格同候选

首选**空间约束的 dyadic 矩形二叉树**。每尺度从整个 H×W 网格开始；为每个可分矩形生成沿水平/垂直中点的两个候选二分（最小边长和最小成员数提前定义，保证达到目标 L_s），不得为 H/E 使用不同方向候选。每步选全局失真下降最大的一次 split，重复至 L_s 个区域；平局使用确定性顺序。固定网格则直接按实际 `feature_regions` 分区。不使用逐像素全局 K-means 或无空间约束的候选作为首选部署方案；若需要评估它们，仅作为额外同预算诊断。

候选树的充分统计预计算，避免对同一区域反复扫描成员或做 SVD；可用张量化矩形和、递归累加或积分图。诊断阶段先清晰实现并校验，再测真实时间；不能因理论复杂度低就声称比固定池化更快。

### 5.6 关键数学：可加的类别加权总失真

对尺度 s、类别 c、区域 R，定义未归一化成员质量 `m_i=p_i` 或 `1-p_i`。记 $M_R=\sum_{i\in R}m_i$，$S_R=\sum_{i\in R}m_i z_i$，$U_R=\sum_{i\in R}m_i\|z_i\|^2$。欧氏代价：

$$J_E(R,c)=U_R-\frac{\|S_R\|^2}{M_R}.$$

双曲代价使用 Lorentz 弦代价 $2(\cosh d_H-1)$，不是平方测地距离；设 $X_R=\sum_{i\in R}m_i\operatorname{Lift}(z_i)$，$a_R=\sqrt{X_{R,0}^2-\|X_{R,sp}\|^2}$，则对应最优 Lorentz 重心的总失真：

$$J_H(R,c)=2(a_R-M_R).$$

推导：$\sum_i2m_i(-\langle x_i,c\rangle_L-1)=2(-\langle X_R,c\rangle_L-M_R)$；对未来单位双曲面上的 c，最小值在 $c=X_R/a_R$ 达到，因此无需逐候选反复计算测地距离。`J_H` 是弦代价精确最小值，不是 Fréchet 平方测地均值。数值参考采用 FP64，稳定表达 `a_R-M_R=(a_R²-M_R²)/(a_R+M_R)`；记录 clamp，近零/零质量安全处理，检验直接求和与公式一致。不能使用归一化后的子区域代价再除像素数来计算全局收益。

为了避免背景质量过大掩盖变化，类别代价可用**全尺度固定类质量**归一化：

$$J(R)=\sum_{c\in\{+,-\}}\frac{J_g(R,c)}{M_{s,c}+\epsilon},\qquad \Delta=J(R)-J(R_1)-J(R_2).$$

分母在整张图、该尺度、该类固定，随划分不变，保证子区域代价可加。若全尺度类质量近零，跳过该类或使用固定最小质量规则，并记录。建议主实验使用类别平衡总失真；另做未平衡总失真 sanity，区分收益是否只是前景权重增强。不要把原始尺度面积与支持度概率混用。

只用 K 的失真决定初始划分，K/V 使用同一划分与 p/1−p；若 S7b 显示 K 失真低而 V 高，后续单独试固定尺度归一化的 K+V 代价（权重在 train/dev 冻结），不要初始就堆多种 loss、评分与模块。

### 5.7 算法伪代码与单元检查

```python
# 每图每尺度，z_k 已含 /sqrt(d)，p 是训练模型实际 guide 预测
# 此函数不接收 GT；矩形候选、tie-break、预算对两臂相同
stats = precompute_region_sums(z_k, p, 1-p)
leaves = [whole_rectangle]
while len(leaves) < target_regions:
    choices = []
    for parent in leaves:
        for left, right in common_midpoint_splits(parent):
            if feasible(left, right, target_regions):
                gain = cost(parent, stats, metric) - cost(left, stats, metric) - cost(right, stats, metric)
                choices.append((gain, parent, left, right))
    best = stable_argmax(choices)
    replace_leaf_with_children(leaves, best)
assert disjoint_cover(leaves) and len(leaves) == target_regions
K, V, occupancy, support = pool_same_members(z_k, z_v, source, p, leaves)
assert K.shape[-2] == V.shape[-2] == 2 * target_regions
```

`feasible` 必须保证剩余分裂容量足以达到目标预算。真正实现可使用优先队列及预计算统计，部署候选再向 batched tensor 操作收敛；伪代码不代表生产效率。

验收：相同成员/权重/划分下 FIX 两臂 K/V 与失真一致；单成员失真为零，所有相同点失真为零，非负权重整体缩放时中心不变，总失真按比例变化；公式与逐项求和一致，父子统计可加，理论分裂收益非负（仅容忍数值误差）；K/V/occupancy/support 槽顺序一致（每区域 change 后 background）；不泄漏 GT；固定网格重建与真实模块一致；零质量/零方向稳定，所有输出有限。

### 5.8 评价指标与真实实验矩阵

对同 checkpoint、同 val 图、同 B 比较四臂，至少报告：

| 类型 | 指标 |
|---|---|
| 几何保真 | 欧氏 SSE、平方测地距离、弦代价（所有臂统一评价）、方向余弦、原型半径与方向多样性 |
| 内容保真 | K 与 V 分别的类加权失真；V 的 RMS/范数、前景与背景分别报告，近零向量比例 |
| 分配质量 | 真实变化覆盖、预测 p 加权原型纯度、稀疏类有效原型/ESS、冗余、被误导的噪声区域预算 |
| 局部结构 | 小目标和弱变化、GT 边界带、FP/FN/TN/TP 对应区域的重构误差 |
| 成本 | 原型数、分裂与池化耗时、峰值内存、实际操作形状；完整 GPU 部署成本待后续确认 |

真实标签只参与独立 evaluator：可计算 token 到 change/background 原型的归属纯度，但不得为其重建临时使用 GT 决定部署中的中心、权重或划分。按同一张图/同一 checkpoint 计算 ADA−FIX 和 ADA-H−ADA-E 配对差与场景级 bootstrap CI。推荐先固定 120 图，两库两个 R_FULL seed，B=32/224；用实际 p 与同一模型权重。补 `oracle` 仅诊断分配潜力，单独标记，绝不作为可部署收益。

判定：自适应若降低总体失真但前景/小目标无改善，或伪变化吸收大量预算，不推进结构；双曲代价若仅改善其自身指标而共同指标/任务相关指标不改善，不称为几何优势。若优势稳定出现在 32 原型，进入 S9b 的同预算下游验证。若 FIX 已足够，优先精简固定压缩，不引入自适应复杂度。

## 6. S9：真实软注意力与最终预测反事实（本轮决定性实验）

### 6.1 研究问题

S8b 只研究压缩保真，不能回答检测指标是否改善。S9 要把同一 checkpoint 的数据流完整贯通：

```text
相同真实 T_s / D_s / Q / Kmember / Vmember / guide p
    -> 固定或自适应原型压缩
    -> K/V + support + scale_bias + tau
    -> 完整 softmax 权重
    -> V 聚合、occupancy、mean_gate、gate、level、gamma_context
    -> 与未改动的局部分支/主干相加
    -> 冻结 DCR 与预测头
    -> val TP/FP/FN/TN、F1、IoU 与错误子集
```

分两步：S9a 在原型不变时验证距离、温度、V 聚合、先验和回写；S9b 在其余机制相同时替换压缩。均为冻结模型反事实，不等价于从头训练所得效果，不可拿离线 F1 差异直接写成新网络的正式指标。

### 6.2 S9a-0：真实前向复现与必要检查

从原模型的对应函数捕获实际输入与输出，优先复用冻结 `attention_logits`、`aggregate`、`readout` 和 decoder 函数，而不是重写一套近似网络。首先重建基准臂：原始 grid、同一原型、原始 tau/support/bias、原始 V 聚合、全部回写门控，逐级对齐 K/V、logits、softmax、retrieved、增强特征与四级预测。

验收：纯读取插桩应尽量达到精确相同；重新拼装的等价 forward 在 FP32 下逐项核对误差，首级 logits 误差参考项目实际 strict_fp32_fold_v1 容差 2e-4（这是参考数值而非忽略中间差异的许可），二值差记录并定位；若基准不能复现，停止反事实实验。训练态、随机增广、TF32、dropout/BN 更新均不得混入。实际运行的权重、源码、support 与聚合实现以冻结 runtime 为准。

### 6.3 S9a-1：固定 K/V，分离距离与 V 聚合

先固定原始分区、原始 K/V、guide、support、source_bias 与其他分支。

| arm | 注意力距离 | V 聚合 | 目的 |
|---|---|---|---|
| H-H | 平方测地 | Lorentz | 真实基线（若 checkpoint 为此配置） |
| E-H | 平方欧氏（同 z） | Lorentz | 单独替换距离 |
| H-E | 平方测地 | 普通坐标加权和 | 单独替换聚合 |
| E-E | 平方欧氏（同 z） | 普通坐标加权和 | 检查交互 |
| H-H-noctx | 不更改其余网络 | 原 context update 置零 | 冻结反事实中该回写路径是否被模型使用 |

最后一臂仅消除 context residual（如 `gamma_context * update`），保留局部分支、TAR、DCR、其他必要路径。不能把整块 context 或边缘分支同时删除后归因于几何。H-H 与 E-H 同温度的实验回答直接算子替换敏感性；另做一组用固定 train/dev 小样本拟合 E 的一个正温度（每尺度可选，预先固定规则），目标为匹配 H 的 logits/softmax 或 NLL，两个目标分列。选择后冻结温度，在独立 val 评估；不能用 val 逐图拟合。温度可吸收一部分尺度差，不保证吸收非线性几何差异和先验影响。若存在独立 V 的幅度问题，保持原始 checkpoint 读出权重，报告分布偏移；可选仅作诊断的标量幅度匹配不得混入主结果。

```python
# zq: [B,h,N,d], zk: [B,h,M,d]，真实已缩放坐标；keys_h 可直接使用原模块输出
DH2 = pairwise_squared_distance(lift(zq), lift(zk))
DE2 = ((zq*zq).sum(-1, keepdim=True) + (zk*zk).sum(-1).unsqueeze(-2)
       - 2 * (zq @ zk.transpose(-1,-2))).clamp_min(0)
# tau_s 必须使用该 checkpoint 的真实 scale_temperature
L = -D2 / (2 * tau_s.square()) + log_support + scale_bias - log_counts
P = L.softmax(-1)
O_E = P @ values
O_H = normalize_lorentz_sum(P @ lift(values))[..., 1:]
```

`normalize_lorentz_sum` 仅为伪代码，真实实验应调用对应冻结聚合实现（含 clamp）；不要对已 Lift 的点重复 Lift。欧氏距离用空间坐标而非 Poincaré 坐标。若 checkpoint 的 support 已含 count bias，不得重复加。对照真实 `source_bias` 及 `scale_temperature` 确认广播和尺度顺序。

进一步可比较 `Q/K` 等半径或半径扰动的直接替换，仅在 S7b 确认任务相关时触发。不要在本轮无证据地添加曲率、OEM 等候选。

### 6.4 S9a-2：全量 K/V 参考与压缩损失（质量守恒）

全量注意力只作为压缩近似的参考，不是高精度教师或任务上界。直接去掉池化、把每个像素当一个键，会改变类质量和尺度先验，导致结果混入 token 数量变化。必须定义参考概率测度。

**参考 A：与当前固定分区/先验严格匹配的展开。** 对某原型 j，原始类质量归一化权重为 `w_ij`，其先验为 `b_j=log(support_j)+scale_bias_s-log(N_s)`。将该原型展开为其所有成员（同一像素可分别属于 change/background，零权重成员屏蔽），对应完整分数：

$$\ell_{qi,j}=-d_g(q,k_i)^2/(2\tau_s^2)+b_j+\log w_{ij}.$$

权重满足 $\sum_iw_{ij}=1$。当同组所有 key 相等时，展开与压缩的分组注意力质量应一致；当 value 和 occupancy 也相等，聚合与回写应一致。正常工况不要求两者相等，它们的差就是当前压缩近似的一部分。对于 Lorentz V 聚合，先池化再聚合涉及中间 Lorentz 归一化，不能简单把压缩 V 等同于全量加权和；单列此项误差。

参考 A 可将展开注意力按原型分组求和，再与压缩注意力计算 JS 距离，避免对不同长度的概率向量直接算 JS。对不同划分的 A 参考会随区域先验改变，**不能直接用各自参考误差判断哪种划分更好**。

**参考 B：独立于分区的固定质量参考。** 用每尺度像素数 $N_s^{pix}$、成员 `m_ic=p_i` 或 `1−p_i`，定义每个像素-类别槽的先验质量 `m_ic / N_s_pix`，乘相同的尺度先验（固定或原训练尺度偏置）。压缩原型使用 `M_j / N_s_pix` 作为对应质量；先验 `log(M_j/N_s_pix)+scale_bias_s`，不再额外减 `log(N_s_proto)`，避免二次计数。此时全量参考独立于固定/自适应划分，可公平比较误差。该测度与现有 support 机制不完全一致，故单列“质量匹配诊断”而非原模型复现。原型 occupancy 参考可由原 guide 的成员概率定义，明确原型的 `sigmoid(guide(pooled content))` 与 `mean(p)` 并不严格等价；一致性测试分别控制 occupancy 不变和真实重算。

报告两种参考各自的适用范围：A 评估原模型给定分区近似；B 比较不同分区在共同质量测度下的保真。禁止将两种参考混在一张误差表里。对每种参考，若某类质量近零，按同一屏蔽规则处理。

全量 Q×K（5440×5440 或重复类槽后的更大矩阵）不要求一次性分配。按查询块及键块计算距离与 logit，使用稳定的在线 logsumexp 累加 softmax 分母与加权 V/时间分量；先小块和完整矩阵核对，再扩展。实际回写仍使用完整 Q，分块只为节省诊断内存。必要时选择固定的少量样本跑全量参考、其余图跑压缩反事实，明确样本数及限制。

### 6.5 S9b：真正验证自适应压缩能否改善检测

在同一个 R_FULL checkpoint 内，固定 Q、V 聚合、温度、scale_bias、回写权重与 decoder，依次替换 FIX/ADA 分区。主矩阵：

| arm | 预算 | 分区 | K/V 原型池化 | attention/aggregate |
|---|---:|---|---|---|
| BASE | 224 | 原始 FIX | 原始 Lorentz | 原始 H/H |
| FIX32 | 32 | 原始 2×2 | Lorentz | H/H |
| ADA-E32 | 32 | 欧氏失真驱动 | Lorentz | H/H |
| ADA-H32 | 32 | 双曲弦失真驱动 | Lorentz | H/H |
| ADA-E224 | 224 | 同候选树 | Lorentz | H/H |
| ADA-H224 | 224 | 同候选树 | Lorentz | H/H |

所有相同预算方法的每尺度原型数相同；变预算时更新真实 count bias；相同预测 p、support_head 输出与输入特征。原始 support 是区域相关的，因此采用两类对照：

- 主模型匹配：根据新区域重新计算与原模型一致的 support（例如独立 support_head 的 sigmoid 均值，confidence 按原规则）；所有臂同公式。重新构造 pooled content 与 prototype occupancy，不能复制旧网格的 occupancy 值。
- 分配归因：固定为常数 prior 或参考 B 的质量 prior，检验自适应改善是否依赖某种 support 偏置；独立记录，不与模型匹配主结果混报。优先对 32 原型做此控制。

除分区和必需的成员统计外不得改模型。确认真实网格下复现 BASE；对 R_LEAN/COMPACT 再做同预算 FIX→ADA 反事实，可区分“在 224 权重下缩到 32 导致分布偏移”与“32 权重下本来压缩机制有问题”。若 S9a 证实欧氏距离在同温度或校准后与 H 相近，可额外在 ADA-E/ADA-H 的最有价值预算做 E/H 度量交叉，避免把划分几何与检索几何混为一谈。

### 6.6 逐级追踪与输出指标

| 位置 | 必须输出 |
|---|---|
| 原型 | K/V 共同失真、类别覆盖、有效原型数、区域分布 |
| logits/attention | 分组概率质量、逐 Q JS 距离、熵、top-1、变化/背景注意力质量、尺度质量 |
| retrieved V | 输出 RMS 差、相对 RMS、余弦、空间方差、分布差异；全量参考误差 |
| readout | own_value、mean_gate、discrepancy、gate、level、gamma_context；回写绝对 RMS 与相对原始特征 RMS |
| 最终预测 | 主输出 logit MAE/max 差、预测翻转比例、纠正 FN/FP 数与新增 FN/FP 数、F1/IoU/Recall/Precision/OA/Kappa、AP |
| 错误子集 | 小目标对象召回、边界带、低变化占比图、伪变化、无变化图的 FP |
| 效率 | 采集/压缩/检索实际时间与峰值内存（明确设备/FP32/batch）；正式部署 FPS 后测 |

按同一图记录每条反事实的 confusion matrix，聚合整个 val 得到 micro F1/IoU；再按原始场景或图配对 bootstrap（重采样后累加 TP/FP/FN/TN 再算指标，不能把逐图 F1 均值当全库 F1）。边界指标、空变化图和小目标匹配规则提前固定。检验结果时不能只报告改善的图或选择最优 seed。

注意：注意力差异可能被 V 聚合、mean_gate、gate 或 gamma 消减，也可能通过 decoder 放大。若 logits/attention 改变明显而 context residual 极小，研究重点应转向回写是否被使用，而不是继续修改压缩。S9a-noctx 可作为路径依赖证据，但冻结删除一支不等价于训练一个无该支的控制模型；任务收益仍需同轮训练对照。

## 7. S13a：支持度先验失活的复现、修复及独立验证

### 7.1 先区分三个概念

- `class_assignments`：p/1−p 是用于形成原型的软成员权重，`mass` 历史实现返回 `sum(w*m)=sum(m²)/sum(m)`，不是原始类质量 M、也不是 ESS。
- `ManifoldContext.support_term`：当前实际忽略传入的旧 support，使用独立 `support_head` 的两通道 sigmoid，再做区域均值；confidence 才取 `abs(2share−1)`。源码中的注释关于 mass/ESS 并不等于运行逻辑。
- `guide p`：另一个有任务监督的变化概率头，用于原型分配和 occupancy；不能与 support_head 混为一谈。

当前 `ManifoldContext.support_term` 中除 confidence 外其他 mode 走 `share`，因此把构造参数 `support='none'` 改一下未必真的关闭先验。必须显式确认输出全 1 或在 attention logits 中去掉 log(support)。

### 7.2 S13a-0：梯度复现（不训练主网络）

使用冻结 Run10 源码另建独立小实例，随机有限特征、固定 Q/K/V，设有实际依赖 attention 权重的目标（例如对某些 prototype logits 或聚合输出的非恒定监督）。分别检查：

1. 零初始化的 `support_head` → sigmoid=0.5 → abs=0 → clamp=1e-6。
2. 仅对 support 相关路径 backward，确认 `support_head.weight/bias` 的梯度范数为 0。
3. 用非零 gamma_context 或直接以 attention 输出构造 loss，排除 gamma 初始为 0 的正常门控现象。
4. 查看实际 train loss 对 support_head 是否还有直接监督；不要把 guide loss 当作 support_head 的监督。检查 optimizer 是否包含该参数。
5. 从真实 R_COMPACT/R_LEAN checkpoint 读取权重范数、最大绝对值、输出分位数、各原型 support 的最大差；与日志核对。若权重/输出不是严格零，检查其他梯度路径或记录精度。

示意检查：

```python
head = nn.Conv2d(64, 2, 1)
nn.init.zeros_(head.weight); nn.init.zeros_(head.bias)
share = head(x).sigmoid().mean(dim=(-2,-1))
support = (2*share-1).abs().clamp_min(1e-6)
# 使用非恒定目标；两个类别/多个槽必须能产生不同误差信号
loss = -torch.log_softmax(support.log() + other_logits, dim=-1)[..., 0].mean()
loss.backward()
assert torch.count_nonzero(head.weight.grad) == 0
```

具体输入形状和 other_logits 需按实际实现设置，确保不是 softmax 不依赖 support 的假测试。此代码仅复现局部机制，不替代真实任务梯度检查。

### 7.3 S13a-1：冻结 checkpoint 的先验反事实

同一图、同一 checkpoint、同一 Q/K/V、同一分区及温度，分别比较：

| arm | logit 中的 support | 研究目的 |
|---|---|---|
| PRIOR-BASE | 原始实际 support | 复现 |
| PRIOR-OFF | support=1 | 真实关闭先验 |
| PRIOR-GUIDE | 区域 `mean(p)` / `mean(1-p)` | 直接复用 guide 的预测类占比 |
| PRIOR-MASS | `M_j/N_s_pix` 与相应 source 权重 | 质量匹配诊断（去掉 count bias 防止重复计数） |
| PRIOR-COUNT-OFF | 原始 support，不加 `-log(N_s)` | 分离尺度计数修正作用 |
| PRIOR-ORACLE（可选） | GT 成员占比 | 仅诊断先验潜力，不是部署候选 |

对 `confidence` 恒定的 checkpoint，BASE 与 OFF 理论上 softmax 一致（同一查询内统一加常数），应核对数值差和最终预测；若不一致定位其他使用 support 的路径，例如绝对 logits 或辅助输出。对 `mass` 臂检查 BASE−OFF 的真实任务差异。使用 S9 的完整逐级指标，尤其变化召回、伪变化 FP、小目标、类别和尺度注意力质量。

PRIOR-GUIDE 可能过度强化已有 p，造成 FN 更难被检索，应重点统计漏检目标；不能因为背景占比先验提高总体 accuracy 就认为有用。比较 count bias 不以“回到查询所在尺度”为成功标准，跨尺度检索本来可以提供有用上下文。若先验直接反事实无收益，优先考虑简化，而不是修复后强制训练（冻结结果不能彻底否定训练价值）。

### 7.4 S13b：仅在证据支持时提出训练候选

若 S13a 证实 support 有任务作用但 confidence 失活，建议最小修复方案：采用保持中性初始、非零导数的 `logsigmoid(support_head_logits)`（或者当前 learned share 机制），在相同分区与查询尺度下与 OFF 对照。若明确要保留 confidence 语义，可用小非零初始化并避免进入 clamp 平台，再通过梯度和短训确认；但 `abs(2sigmoid−1)` 无法区分强正与强负方向，本身不等价于变化概率。优先考虑直接复用 guide 先验，若无需独立学习头则更符合轻量目标。

后续正式训练候选（需要另行授权）：同一主干、固定 32 或 224 原型、固定检索尺度与初始化策略，OFF / learned share / guide prior / 修复 confidence（仅在有价值时保留）三至四组。不要把修复 support 与自适应压缩、温度、骨干或 loss 同时改动。先做局部梯度验证，真实短训检查 support 梯度、方差、gamma、任务损失和 finite；gamma=0 时不要求所有内部参数第一步非零。最终评价以同协议训练、多 seed 配对及独立 val 选模为准。

## 8. 结果判定：如何选择真正的研究方向

### 8.1 决策原则

合成 AUC、重构 SSE、注意力差、半径收缩均不是正式 F1。冻结 checkpoint 反事实是筛选机制的工具，不应据单一阈值宣布 SOTA 或普适等价。Run10 历史预注册门限 0.59 pp（新增模块）和 −0.36 pp（精简不损失）来自该轮训练协议和噪声估计；不能自动作为本轮冻结仿真的显著性界限。可将其作为后续正式训练的参考，是否沿用需在启动前确认；冻结实验使用同图配对差、置信区间、跨 seed/数据集一致性及具体错误修复效果。

| 真实实验组合 | 可支持的结论 | 下一步动作 |
|---|---|---|
| S7b 半径无可复现增量，S9 角度/径向改动也无明确收益 | 当前径向路线缺少任务证据 | 停止 OEM、重锚、扩半径和曲率扫描 |
| S8b ADA-E 与 ADA-H 都降低变化失真，S9b 都改善预测 | 自适应分配机制有价值 | 先选择实现简单、速度快的一方；双曲贡献另验证 |
| ADA-H 相对 ADA-E 具有可复现的共同失真与预测改善，且成本可控 | 双曲划分代价有独立潜力 | 进入 S11 原型结构设计与同预算训练矩阵 |
| ADA-E 与 ADA-H 相近，H 距离/聚合另有收益 | 自适应分配与检索几何贡献可分离 | 欧氏分配 + 经验证的双曲检索，不强求全流形 |
| 自适应只降低重构误差，预测无改善或恶化 | 当前失真与任务不充分一致 | 检查 FN/FP、support、V 和回写；不推进该算法 |
| S9a 显示 H/E 的 V 差可被温度校准吸收，任务差无稳定方向 | 尚无独立几何收益证据 | 优先简化检索；需要等效性结论时另预定义等效范围 |
| S9a-noctx 表明 context 几乎无实际作用 | 该 checkpoint 的回写依赖低 | 检查训练梯度、gamma/level、V 内容和同轮无 HRA 对照 |
| 先验关闭或 guide prior 更好 | 旧 support 可能冗余或不利 | 考虑简化并单独训练验证，不叠加新头 |
| confidence 梯度复现为零且有效先验存在收益 | 支持度实现值得修复 | 仅推进 S13b 单因素对照 |
| 32 原型下主要损失是局部边界与小目标，空间自适应仍无法改善 | 局部结构建模不足的证据 | 触发 S12 流形/欧氏局部结构对照 |

### 8.2 条件性 S10b：几何适用条件（不再全面扫半径）

仅在 S7b/S9 出现某类稳定几何收益时做针对性受控实验。独立控制角度分离、径向分离、传感噪声、模态数、预测 p 质量与类别不平衡；同一基础样本交叉 seed 与噪声，所有臂同 Q/K/V。优先针对真实收益区域（如粗尺度、弱变化、伪变化）拟合其真实统计范围，验证哪些因素使 H 优于 E。使用平方距离、实际/校准温度及软注意力，不用 top-1 代替聚合。可检验的反例：将半径打乱但保留方向，或在保持范数分布下扰动方向，观察收益是否消失；扰动同时报告分布偏移。若没有真实信号，不再做抽象同心壳、树嵌入或大曲率实验。

### 8.3 条件性 S11：变化感知低失真自适应原型压缩

仅当 S8b 与 S9b 支持时进入候选开发。保留完整 Q、共享 K/V 分配、固定每尺度预算与真实 readout；将现有固定网格池化替换为类别平衡可加失真驱动的空间二叉树。先实现最简单的 batched 候选树统计与贪心选择，不引入额外学习门控或 loss；硬划分选择是离散操作，训练时明确不对选择索引反传，梯度通过选定分区内的 guide 权重、K/V 池化及 readout；如需可微分配，另立研究假设，不混入首轮。

正式训练时区分：FIX vs ADA、欧氏 vs 双曲划分评分、池化/注意力度量（仅保留 S9a 证据支持的环节）。以同一主干、同一数据协议、同预算、同种子比较；不能把结构差异和更改训练协议同时引入。先 smoke、有限性、相同输入、时相交换、梯度、折叠一致性、推理延迟和显存，再决定是否进行多 seed 正式训练；注意自适应划分不能自动折叠为卷积，须实测额外延迟。部署参数目标 <=5M（现 Run10 状态摘要为约 2M 级），最终以对应训练快照及真实 benchmark 为准。

### 8.4 条件性 S12：局部结构保真压缩

仅在边界、小目标、空间位置损失被 S8/S9 明确定位，且自适应分配不够时触发。对同输出 Token 数、同 Q、同数据进行普通池化、Lorentz 池化、欧氏 stride conv、流形/几何引导局部池化的对照。优先无额外参数的局部几何加权池化；可学习卷积需独立训练集拟合并按 val 评价，匹配参数与计算，不能用随机权重得出卷积无效。若普通卷积已解决问题，不强行加入非欧几何。

## 9. 本轮执行清单与交付标准

### 9.1 执行顺序与最小完成标准

- [ ] 核对当前队列、冻结 runtime、checkpoint 版本、split 与有效样本清单；不改活动源码。
- [ ] 修正 A1–A5，至少跑平方距离/温度匹配、C3b 噪声×seed、S8a 无标签与严格预算 sanity；更新纠错表。R1b/R2b 仅核查影响后续的口径。
- [ ] S7b：同 checkpoint 前向复现；train 真正拟合、val 真正评价；采集完整 Q/K/V 与 readout 所需数据；输出真实池化和错误子集诊断。
- [ ] S8b：32/224 同预算、同候选、同 p、无 GT，四臂真实特征评价；按类报告失真与覆盖。
- [ ] S9a：原型不变的 H/E 距离、V 聚合、温度和回写控制；完成基线 parity。
- [ ] S9b：同预算自适应压缩完整下游反事实；全量参考 A/B 至少在固定代表样本上完成并报告样本数，尽可能扩展。
- [ ] S13a：复现 confidence 梯度、核查实际 checkpoint、冻结先验与 count bias 对照。
- [ ] 根据第8节形成唯一主要推荐方向及其否定条件；S10b/S11/S12/S13b 未触发则标“暂不做”，不是失败或已完成。
- [ ] 输出本轮综合报告、逐项结果表、复现命令、异常记录；更新仿真 README 和项目状态，按规则提交允许的源码与轻量结果。未经用户授权不启动新训练。

### 9.2 建议产物目录

```text
docs/simulation/
  hyperbolic_v4/              # C1/C2/C3、S8a 修正及 CORRECTIONS_V4.md（保留 V3）
  S7B_S9_S13_REPORT.md         # 真实证据综合报告；最终根据结果命名
  README.md                   # 各版本、执行状态、链接与复现命令
tools/simulation/
  s7_capture.py               # 修复已有采集器或新增 s7b 入口
  s7_aggregate.py             # 修复尺度/类别/探针聚合
  s8_compression.py           # 真实四臂 + 合成单测
  s9_retrieval.py             # 真实反事实及分块全量参考
  s13_support.py              # 梯度检查和冻结先验对照
outputs/.../analysis/simulation/
  S7b/ samples/ features/ logs/ tables/
  S8b/ partition/ logs/ tables/ figures/
  S9/ metrics/ per_image/ logs/ figures/
  S13a/ gradients/ metrics/ logs/
```

以上为建议路径和脚本名，不代表当前已存在或已经可执行。实际遵循仓库结构，不重复创建冗余框架。大体积张量不入 Git；报告只引用可核查的输出文件路径。MATLAB 旧版输出、失败日志和新结果均保留。所有实验表应明确数据来源、样本数、seed、配置、单位和诊断类型，分开合成、真实冻结反事实及正式训练。

### 9.3 最终报告必须直接回答的七个问题

1. V3 哪些旧结论经过修复后仍成立？哪些失效？给出修正后的具体数值与同口径对照。
2. 在真正 train→val 的探针下，半径是否提供 guide 以外的增量信息？是否集中在某尺度、某类错误？
3. 32 与 224 的真实差异主要来自 K/V 方向、内容、类分配、support 还是下游回写？
4. 同预算自适应是否优于固定网格？双曲失真评分是否优于欧氏，是否只是拟合噪声？
5. 几何或压缩差异能否改善实际 val 预测，而不是只改变 softmax 或降低重构 SSE？
6. Confidence 是否因梯度阻断失活？修复/简化支持度有没有独立价值？
7. 哪一个候选最值得进入下一轮正式训练，哪些方向应停止？需要何种同轮控制、训练成本和部署证据？

### 9.4 不允许的结论与操作

- 不得继续用 test 标签或 test 指标选设计、调温度、调阈值、挑 seed。
- 不得将合成 AUC、top-1、JS 距离、半径保留率或重构误差直接换算成正式 F1 收益。
- 不得将冻结反事实等同于训练后最终精度，或将低样本差异称为稳定 SOTA。
- 不得使用 GT 构造主实验中的可部署原型、分配、支持度；oracle 必须单列。
- 不得修改活动训练 runtime、覆盖 checkpoint、擅自重启或停止训练，不能用未授权的训练替代本轮诊断。
- 不得把未经核验的计划、伪代码、缺失的服务器结果写成已经完成。

## 10. 依据、复核范围与局限

本文所述已运行数值来自以下 GitHub 固定提交中的日志和报告，代码缺陷来自对应源码审查：

- [本轮仿真目录](https://github.com/YuqiWang-code/CASA-CD/tree/766cbe3fdc8defedc3a1583d24d43398d872579a/docs/simulation)
- [V3 README](https://github.com/YuqiWang-code/CASA-CD/blob/766cbe3fdc8defedc3a1583d24d43398d872579a/docs/simulation/hyperbolic_v3/README.md)；[CORRECTIONS_V3](https://github.com/YuqiWang-code/CASA-CD/blob/766cbe3fdc8defedc3a1583d24d43398d872579a/docs/simulation/hyperbolic_v3/CORRECTIONS_V3.md)
- [C2b 代码](https://github.com/YuqiWang-code/CASA-CD/blob/766cbe3fdc8defedc3a1583d24d43398d872579a/docs/simulation/hyperbolic_v3/c2b_retrieval_v3.m)；[C2b log](https://github.com/YuqiWang-code/CASA-CD/blob/766cbe3fdc8defedc3a1583d24d43398d872579a/docs/simulation/hyperbolic_v3/results/log_c2b.txt)
- [C3b 代码](https://github.com/YuqiWang-code/CASA-CD/blob/766cbe3fdc8defedc3a1583d24d43398d872579a/docs/simulation/hyperbolic_v3/c3b_content_v3.m)；[C3b log](https://github.com/YuqiWang-code/CASA-CD/blob/766cbe3fdc8defedc3a1583d24d43398d872579a/docs/simulation/hyperbolic_v3/results/log_c3b.txt)
- [R1b log](https://github.com/YuqiWang-code/CASA-CD/blob/766cbe3fdc8defedc3a1583d24d43398d872579a/docs/simulation/radius_semantics_v3/results/log_r1b.txt)；[R2b log](https://github.com/YuqiWang-code/CASA-CD/blob/766cbe3fdc8defedc3a1583d24d43398d872579a/docs/simulation/radius_semantics_v3/results/log_r2b.txt)
- [S7 报告](https://github.com/YuqiWang-code/CASA-CD/blob/766cbe3fdc8defedc3a1583d24d43398d872579a/docs/simulation/S7_S9_REPORT.md)；[S7 采集代码](https://github.com/YuqiWang-code/CASA-CD/blob/766cbe3fdc8defedc3a1583d24d43398d872579a/tools/simulation/s7_capture.py)；[S7 聚合代码](https://github.com/YuqiWang-code/CASA-CD/blob/766cbe3fdc8defedc3a1583d24d43398d872579a/tools/simulation/s7_aggregate.py)
- [S8a 代码](https://github.com/YuqiWang-code/CASA-CD/blob/766cbe3fdc8defedc3a1583d24d43398d872579a/docs/simulation/hyperbolic_v3/s8_compression.m)；[S8a log](https://github.com/YuqiWang-code/CASA-CD/blob/766cbe3fdc8defedc3a1583d24d43398d872579a/docs/simulation/hyperbolic_v3/results/log_s8.txt)
- [ManifoldContext](https://github.com/YuqiWang-code/CASA-CD/blob/766cbe3fdc8defedc3a1583d24d43398d872579a/models/model/layers/manifold_context.py)；[HyperbolicContext](https://github.com/YuqiWang-code/CASA-CD/blob/766cbe3fdc8defedc3a1583d24d43398d872579a/models/model/layers/hyperbolic_context.py)；[项目状态](https://github.com/YuqiWang-code/CASA-CD/blob/766cbe3fdc8defedc3a1583d24d43398d872579a/.codex/STATE.md)
- 上一轮执行方案《CASA-CD 仿真 V2 复核与 S7–S9 本轮执行方案.md》（本对话文件）。

本次没有直接读取服务器原始 CSV、checkpoint 或冻结 runtime 文件，没有重跑 MATLAB/Python 仿真，也未修改 GitHub 或启动训练。报告的真实统计来自仓库 S7 摘要，具体缺陷影响幅度需复现后确认。样本数量、候选树、误差参考测度、编号、目录及初始对照矩阵是本文提出的执行默认值，并非已有结果；正式实施时依据实际资源和冻结源码核对并记录偏差。

**本轮最终目标不是证明双曲一定优于欧氏，而是在真实任务中找到可归因、可复现、能降低信息损失且符合轻量部署要求的有效机制。先完成 S7b、S8b、S9 和 S13a，再决定下一轮结构与训练。**
