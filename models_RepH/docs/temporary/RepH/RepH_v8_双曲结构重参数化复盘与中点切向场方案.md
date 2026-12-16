# RepH v8｜双曲空间中的内容与差异解耦、结构重参数化

2026-12-16 · [RepH 实现目录](../../../Code/) · 适用于普通 RGB、全监督、双时相二值变化检测

**建议用双曲中点表示两期的内容基准，用中点切空间中互为相反数的两个向量表示差异。** 各位置先保留有方向的差异，再将邻域差异平行移动到中心，区分成片的一致变化与局部突变。重参数化发生在这一步。差异最后才转成与时相顺序无关的特征，分别用于调制内容和直接写入融合结果。

### 这次改哪一块

以原 [ChangeGateTARStage](../../../Code/model/str_tar.py)（`cg`）为基线，在第二尺度内部替换内容和差异提取，保留原有两路融合接口和 RepLocalBlock。新层在代码中称为 `MidpointTARStage`。第一轮保持另外三个尺度、DCR 和损失不变，先单独评价 TAR，再接 HRA。**选择第二尺度是为了控制变量，尚无数据证明它是最佳尺度。**

| 要解决的问题 | 结构选择 | 判据 |
|---|---|---|
| 内容和差异如何分开 | 在双曲面上把一对点分为中点与切向半差 | 交换时中点不变、半差反号，二者能重建归一化后的两期输入 |
| 如何避免把所有外观变化当成目标变化 | 差异路径保留局部对比归一化，内容路径额外保留原始外观均值 | 单期特征乘正常数时，差异应稳定。用真实亮度、阴影扰动另测误检 |
| 如何保留细小目标和边界 | 分开输出中心变化幅值与邻域不一致量，不把后者当作固定的抑制门 | 同召回率下的误检、边界 F1、小目标召回和内部漏检 |
| 双曲结构如何折叠 | 内容决定邻居可比性，三支共用同一份切向差分，部署每组只留 8 个核系数 | 分开检验几何、展开、部署一致性与时延 |
| 当前验证到了哪一步 | 已在 CPU 上运行参考代码和随机输入整网前向，未训练 v8 | 代码可接入，真实精度和最优性待同协议配对实验确认 |

**阅读顺序**　理解解耦看第 3–4 节，理解折叠看第 5 节，复现代码和数值结果看第 6 节，决定是否投入训练看第 7 节。第 1–2 节保留历轮证据与数学复盘。

## 1. 历史结果究竟说明了什么

### 1.1 从第一代到 MCS

表内成对数字统一按 **SYSU / LEVIR** 排列。F1 差值以百分点（pp）计。各轮只在本轮同协议内作差。合成任务、冻结特征 AP、整网验证 F1 和测试 F1 分开解释。

| 阶段 | 实际改变 | 最可靠的结果与解释 |
|---|---|---|
| [LRepVGG 与 LRepExpand](../../../README.md)、[LRepOpt Run1](../analysis_CASA-LRepOpt_Run1.md) | 共享锚点前合并多尺度核，或把展开的影响转入梯度缩放 | 共享非线性可以保留，前面的线性分支可以折叠。LRepOpt 两种子、val 选模的 test F1 差为 −0.385 / −0.193。此处有训练显存收益，不能把该数字记到 LRepExpand 名下 |
| [ILSR](../ILSR/ILSR_仿真结论.md)、[ILSR-BN](../ILSR/ILSR-BN_仿真结论.md)、[学习型 Q/K](../ILSR/ILSR-BN_S13-v2_学习型QK检索实验.md) | 把展开移入洛伦兹变换、归一化和检索 | 合成任务上，学习检索有用。H-Rep 相对 E-Base 的配对 AUPRC 中位差约 −0.004。BN 减少部分训练塌缩，未产生同等清楚的精度收益 |
| [ILSR-LC](../ILSR/ILSR-LC_仿真结论.md)、[局部参考系](../ILSR/ILSR-LC_v2_修复与局部参考系_仿真结论.md) | 从全局原点反射改到局部中点 | 单对响应恢复到测地距离的一半，真实变化和孤立噪声都能被增强。多邻域融合后单对保证不再充分。匹配初始化后，原先部分展开优势消失 |
| [LR6 与 CALE 复核](../ILSR/CALE_GroupRep_结论.md) | 冻结真实特征，比较学习投影、分组聚合及几何 | S4 探针中，G1 的 H-Learn 相对 E-Learn 有优势。G2 同约束聚合下，H 相对 E 的 val macro AP 为 −1.93 / +0.02 pp。空间聚合有价值，双曲归因仍需单独证明 |
| [v2 H-TAR / LGR](RepH_v2_结论.md) | 中点、逐点门和局部零和核，另做步长及 RMS 对照 | 8K 单种子，H-Rep − H-Plain 为 −0.36 / +0.11。步长和 RMS 未给出跨库一致的改善 |
| [v3 LA-LGR](../../../Simulation/LA_LGR/results/p1_results.csv) → [v4 Corrected](RepH_v4_LA-LGR_结论.md) | 李代数生成元与低秩展开 | v3 已检查的 SYSU H-Rep 权重中，低秩两因子始终为零。v4 改为一端非零，支路确实更新，8K 的 H-Rep − H-Plain 为 +0.128 / +0.209 |
| [v5 的 V4-F 长训](RepH_v5_结论.md) | 30 个 40K 任务复核 v4 的 LA-Corrected 五臂 | H-Rep − H-Plain 变为 **−0.192 / +0.108**。Strain 完成数学与工程验证，V5-S、V5-F 未执行。不能据此宣布 Strain 长训失败 |
| [v6 CTH-Rep](../../../Simulation/CTH_Rep/results/p1/p1_summary.csv) | 各时相先经同一局部映射，再计算跨时相距离 | 8K 单种子，H-Rep − H-Plain 为 **−0.996 / +0.090**。共同等距方向对距离的一阶影响受限，空间更新仍可能有效 |
| [v7 MCS P1](../../../Simulation/MCS_Rep/results/P1_cloud/p1_summary.csv) | 直接形变两时相的相对位移 | 8K 单种子，H-Plain − CTRL 为 +0.856 / +0.138，H-Rep − H-Plain 为 **−0.440 / −0.020**。SYSU 上可学习矩阵的短训优势没有延续为稳定收益 |
| [v7 MCS P2](../../../Simulation/MCS_Rep/results/P2_cloud/p2_summary.csv) | 40K、三种子，CTRL、MCS-E-Plain、MCS-H-Plain、CTH-H-Plain | MCS-H-Plain − CTRL 为 **+0.183 / +0.002**。P2 没有 Rep 臂，不能回答 MCS-H-Rep 在 40K 下的净收益 |

两条证据边界影响后续设计。[CALE 复核第 2 节](../ILSR/CALE_GroupRep_结论.md)指出早期 LR6-A 的距离计算与分组统计有问题。按标签重算后，变化位置的特征差中位数为未变化位置的 1.4–2.2 倍。不能再把“背景漂移普遍更大”当作设计前提。另一方面，[v7 结论](RepH_v7_MCS-Rep_结论.md)没有完成 D7 分桶和干预诊断，哪些错误受半径、证据头或训练动态影响，仍待实测。

### 1.2 两组长训给出的关键信息

[Run5 原始表](../../../../train_scripts/CASA-RepH/Run5_LorentzStrain/results/v4f_runs.csv)与 [Run7 原始表](../../../Simulation/MCS_Rep/results/P2_cloud/p2_summary.csv)按同库、同种子配对。下表为三对差值的均值 ± 样本标准差，均为 val 选模、val 报告，阈值 0.5。

| 对照 | SYSU ΔF1，pp | LEVIR ΔF1，pp | 直接回答的问题 |
|---|---:|---:|---|
| V4-F H-Rep − H-Plain | −0.192 ± 0.295 | +0.108 ± 0.118 | 固定 H，展开训练有没有帮助 |
| V4-F H-Rep − E-Rep | −0.040 ± 0.466 | +0.071 ± 0.183 | 固定 Rep，换几何有没有帮助 |
| V4-F H-Rep − CTRL | −0.290 ± 0.273 | +0.064 ± 0.118 | 完整模块是否值得加入 |
| MCS P2 H-Plain − E-Plain | +0.034 ± 0.052 | +0.041 ± 0.032 | 两种几何读出的净差 |
| MCS P2 H-Plain − CTRL | +0.183 ± 0.377 | +0.002 ± 0.023 | 中点形变整体贡献 |

**最容易误判的是 SYSU。** 拆开 MCS-H-Plain 相对 CTRL 的变化，能看到三次训练改善的指标不同。

| seed | Δ精确率，pp | Δ召回率，pp | ΔF1，pp | 最佳 epoch，CTRL → H |
|---|---:|---:|---:|---:|
| 2333 | −1.951 | +3.013 | +0.614 | 6 → 14 |
| 2334 | +3.379 | −2.840 | +0.023 | 17 → 63 |
| 2335 | −1.133 | +0.788 | −0.087 | 24 → 14 |

2333 与 2334 的精确率、召回率变化方向完全相反。只看 2334 和 2335，平均 ΔF1 为 −0.032 pp。这是对均值敏感性的描述，全部三对仍计入正式比较。LEVIR 上 H-Plain 三个种子都略高于 E-Plain，但相对 CTRL 只提高约 0.002 pp。**战胜某个对照和改善原网络是两个问题。**

固定阈值的结果还不能分辨排序改善与分数整体平移。Run7 P2 的 12 个 SYSU 最佳 epoch 落在 2–63，LEVIR 落在 131–178。应记录最佳点、末轮、固定步数曲线和 PR 曲线。当前证据不能直接断言 SYSU 过拟合、概率失准或某类目标主导了误差。24 个任务记录的部署检查最大概率差为 $3.22\times10^{-6}$、二值翻转为 0，检查只覆盖抽取样本。训练臂间的精度差不应归咎于部署折叠。

## 2. 数学上，为什么几何正确仍然可能没有增益

### 2.1 折叠约束决定了增益可能来自哪里

令训练参数为 $\theta$，部署参数为 $w=\phi(\theta)$。若冻结统计后对所有输入都有 $f_{\rm rep}(x;\theta)=f_{\rm deploy}(x;w)$，且 Plain 能直接学习所有这样的 $w$，则 Rep 没有扩大部署函数集合。它仍可能通过初始化、优化路径、分支统计和隐式正则化改变学到的解。

对普通 SGD，一步更新的一阶展开为

$$
\Delta w=-\eta J_\phi J_\phi^\top\nabla_w L+O(\eta^2).
$$

线性展开 $w=A\theta$ 时上式精确。若把同一自由核复制两遍相加，$AA^\top=2I$，在无动量、无衰减的 SGD 下只改变有效步长。项目使用 Adam，动量、逐坐标二阶矩与 $\epsilon$ 使这个等式不能直接用来宣称训练等价。应实测折叠核每步更新的大小和方向，再做步长对照。

这解释了多轮反复出现的现象。分支梯度非零说明参数参与了训练，折叠误差小说明部署保留了函数。两者都没有说明更新更集中于误检或漏检。

### 2.2 v6 的共同变换有一阶不可见方向

沿用代码的正时间约定，$J=\operatorname{diag}(1,-I)$，$[X,Y]=X^\top JY$，单位双曲面上 $\cosh d=[X_A,X_B]$。若两时相共同作用同一个洛伦兹等距变换 $L$，则 $L^\top JL=J$，距离严格保持。若 $A^\top J+JA=0$，则

$$
\left.\frac{d}{d\epsilon}[(I+\epsilon A)X_A,(I+\epsilon A)X_B]\right|_0
=X_A^\top(A^\top J+JA)X_B=0.
$$

[CTH 的局部更新](../../../Code/model/layers/cth_geometry.py)还包含邻域场与回缩。上述推导只约束从恒等点出发的共同生成元方向，空间项、有限步回缩及其交互仍能改变距离。由此得到的设计判断是，若最终读出只看两点间距离，优先改变两点的**相对关系**。

### 2.3 v7 解决了一阶可见性，仍有两个限制

以 [mcs_geometry.py](../../../Code/model/layers/mcs_geometry.py) 和 [mcs_rep.py](../../../Code/model/layers/mcs_rep.py) 的实际前向为准。每组 8 维，$z_i=\lambda F_i$，$X_i=(\sqrt{1+\|z_i\|^2},z_i)$。把两点之和洛伦兹归一化得到中点 $M=(m_t,m_z)$，变换到中点参考系得到

$$
v=\tfrac12\left(z_B-z_A-m_z\frac{t_B-t_A}{1+m_t}\right),\qquad
\|v\|=\sinh(d/2).
$$

这里 $v$ 是中点参考系的空间半差，长度一般不等于 $d/2$。代码计算

$$
W=I+S_0+\alpha aa^\top,\quad q=\|Wv\|^2,\quad
D_H=4\operatorname{asinh}^2\sqrt q,\quad c=\log(1+D_H/\lambda^2).
$$

**限制一，方向可以学习，但秩一展开没有增加可表达的方向。** 在 $W=I$ 附近，$\delta q=2v^\top\operatorname{sym}(\delta W)v$。对称扰动一阶可见，弥补了共同等距方向的问题。Plain 的 $S_0$ 已覆盖全部对称矩阵，$\alpha aa^\top$ 可以并入 $S_0$。任意半正定 $G$ 都有对称平方根，因而 $v^\top Gv$ 已可由 Plain 表示。新增 144 个参数改变训练路径，未增加部署二次型。一般的 $D_H$ 是成对证据，不能据此宣称满足三角不等式。

**限制二，早期压成标量后，邻域方向关系无法从这条支路还原。** 每组 $v$ 与 $-v$ 对任何 $W$ 都有相同的 $c$。只翻转某个邻居的位移，整张逐点证据图仍相同。再接任意空间卷积也无法从这张图恢复该次翻转。TAR 主路保有带符号差分，因此这是对 MCS 支路的严格结论，不能推成整网看不到方向。

还要区分优化延迟与永久失活。v7 的证据头 $B$ 零初始化，$\Delta T=Bc$，首步 $\partial L/\partial c=B^\top\partial L/\partial\Delta T=0$。随后 $B$ 更新，几何才开始获得任务梯度。$\alpha=0$ 时 $a$ 的梯度也为零，但非零的 $a$ 允许 $\alpha$ 在上游打开后先更新。这与 v3 双零双线性支路的死梯度不同。是否长期受阻，需要梯度轨迹和干预结果。

### 2.4 双曲距离在现有坐标下具体改变了什么

对 $X(z)=(\sqrt{1+\|z\|^2},z)$ 微分，可得正定切空间度量

$$
ds_H^2=\|dz\|^2-\frac{(z^\top dz)^2}{1+\|z\|^2}
=\|dz_\perp\|^2+\frac{\|dz_\parallel\|^2}{1+\|z\|^2}.
$$

在当前提升方式下，半径为 1 时，径向微小差异的平方权重为 $1/2$，半径为 3 时为 $1/10$，正交方向权重始终为 1。若径向差异主要反映光照或特征幅值扰动，压缩可能减少误检。若真实建筑出现、消失也主要改变响应幅值，压缩会损害召回。二值掩膜没有规定哪种情况占主导，也没有直接监督通道半径对应语义层级。

当 $\lambda$ 小、特征与 $W$ 有界时，$v_H=\lambda(F_B-F_A)/2+O(\lambda^3)$，且 $4\operatorname{asinh}^2\sqrt q=4q-\frac43q^2+O(q^3)$。除以 $\lambda^2$ 后，H 与同一 $W$ 下的 E 读出只差 $O(\lambda^2)$。反过来，半径较大时压缩更强，几何差异变大也可能压掉有用信号。

[校准脚本](../../../Code/tools/calibrate_mcs.py)先按组计算训练特征范数的 Q95 倒数，再取组均值作为每层一个固定 $\lambda$。它不保证每组训练后的 Q95 都为 1。v4 的半径统计也不能代替 v7 的实测值。先分组测半径、径向占比和错误类型，再考虑是否改变曲率。

## 3. 从变化检测本身选择下一步

二值变化检测要求找到有语义意义的变化区域。同一位置的双时相差异可以由目标变化、配准偏差、阴影、季节和纹理共同产生。提高距离对所有扰动的灵敏度，很可能同时增加 TP 和 FP。对两类预测，若一类更激进，新增 $t$ 个真阳性、$f$ 个假阳性，原指标为 $F_1$，则固定真值总量下

$$
F'_1>F_1 \iff (2-F_1)t>F_1 f.
$$

当 $F_1=0.81$ 时，新增 100 个 TP 最多容许约 147 个 FP 才能维持改善。若原来 $F_1=0.915$，这个上限降到约 119 个。这个关系直接来自全局混淆矩阵，只适用于新增预测的情形。真实网络还会撤销旧预测，必须同时统计四种翻转。

[TemporalRep1x1](../../../Code/model/str_tar.py) 已有拼接、和、带符号差分，后面还有局部卷积和多尺度解码。附加分支需要证明在这些信息已经存在时，仍能对基线犯错的位置提供有用的条件信息。把目标定义为“距离判别 AP 高”过于宽松。

| 可能的错误 | 可检验的假设 | 什么结果会否定它 |
|---|---|---|
| 真实变化内部弱响应，局部漏检 | 某些区域的位移幅值小，但相邻位置在同一参考系下方向一致 | 控制基线 logit 和中心强度后，邻域一致性在 FN 与 TN 中仍无差别 |
| 边缘附近出现成对误检 | 小错位有时使相邻方向互相抵消，中心距离仍偏大 | 真实 FP 与 TP 的方向分布相同，或人工错位产生的响应同样高度一致 |
| 细小变化被平滑掉 | 单点证据和邻域证据分开保留，可减少小目标损失 | 小连通域召回下降，新增 TP 只来自大区域内部 |
| 大片同向光照变化 | 空间一致性也可能加强伪变化 | 无变化图的 FP 面积增加，或亮度扰动下 H 比 E 更敏感 |

这些是待验证假设。位移方向指**编码特征变化的方向**，与图像平面中的位移矢量不同。双曲平行移动解决不同特征参考系之间的比较，不会自动完成图像配准。若几何收益只出现在人为平移后的输入上，不据此宣称真实数据受益。

### 3.1 原 TAR 真正保留了什么

[原 TAR 代码](../../../Code/model/str_tar.py)中的 `cg` 先计算 $C=\mathrm{SiLU}(\mathrm{BN}(W_c[P,Q]))$。差异路径分别做 $7\times7$ 局部幅值归一化，得到 $p,q$，再将 $(p-q)_+$ 与 $(q-p)_+$ 分开投影成 $D$。由 $D$ 和 $|p-q|$ 决定门值，最后输出

$$
T=\mathrm{RepLocal}\big(C\odot(1+\sigma(W_g[D,|p-q|]))+D\big).
$$

它保留了两条有效路径。差异可以改变内容通道的权重，也能直接向解码器提供变化证据。原始拼接允许内容支读到差异，正负支权重也未强制共享，所以这种解耦属于**功能分工**，没有保证数学上的时相交换对称。

[主线 CASA-MinorGoal Run7](../../../../README.md) 的 seed 2334、val 选模、test 阈值 0.5 中，TAR_ONLY 对 CTRL 的 F1 增量为 SYSU +0.603 pp、LEVIR +0.209 pp。它支持把 `cg` 留作强基线，不能把单种子结果当作多库稳定增益。[RepH Run7](../../../../train_scripts/CASA-RepH/Run7_MCSRep/run_one.sh) 使用 `--tar-variant reparam --module none`，MCS 在已经融合的 TAR 输出上加残差。这两套 Run7 的网络和评估口径不同，不能直接相减。

还要区分两条早期路线。[v2 HyperTAR](../../../Code/model/str_hyper_tar.py) 已有中点与半差，但先取逐通道绝对值，再合成单个双曲点，局部块无法恢复邻居独立反号的信息。[v7 MCS](../../../Code/model/layers/mcs_rep.py) 将每组压成一个强度。v8 的关键改动是让**差异向量在独立路径中参与邻域运算之后再消除时相顺序**，并保留可独立输出的 64 通道差异流。

### 3.2 2024–2026 年研究依据

按正式发表时间筛选。期刊采用检索时出版方页面展示的影响因子，[IEEE TGRS](https://www.grss-ieee.org/publications/transactions-on-geoscience-remote-sensing/) 为 **9.4**，[Pattern Recognition](https://www.sciencedirect.com/browse/calls-for-papers?subject=computer-science) 为 **9.1**，均高于 6。这里不把当前展示值追溯成各论文发表当年的指标。[Clarivate 的 JIF](https://clarivate.com/academia-government/scientific-and-academic-research/research-funding-analytics/journal-citation-reports/) 是期刊指标。会议单列 CVPR、ICLR 正式主会论文，不给会议套用期刊影响因子。期刊部分依据出版方公开摘要，会议部分依据正式论文。选取与本模块决策直接相关的工作。

| 工作 | 论文实际研究的问题 | 对 v8 的具体影响 |
|---|---|---|
| [FCdDNet](https://doi.org/10.1016/j.patcog.2026.113259)，Pattern Recognition 2026 | 分离双时相共有和各期特有特征，通过重建与原型对比约束表征 | 先检查分解是否保留两期信息。解析可逆处用重建单测，避免给恒等式加无效损失 |
| [UAFDcd](https://doi.org/10.1109/TGRS.2026.3701174)，TGRS 2026 | 用相关性提取共享信息，用差分分离独有信息，再评估解耦特征的不确定性 | 内容支和差异支分别输出，单独测差异支能否在难负样本中区分真实变化。暂不引入额外原型库 |
| [HyperCLIP-CD](https://doi.org/10.1109/TGRS.2026.3670127)，TGRS 2026 | 用层级文本提示和双曲多模态对齐处理遥感变化检测 | 该方法有语言层级先验。普通 RGB 二值任务没有同等先验，因而用双曲几何解决可明确推导的局部参照问题 |
| [Deep Change Monitoring](https://openaccess.thecvf.com/content/CVPR2025/papers/Li_Deep_Change_Monitoring_A_Hyperbolic_Representative_Learning_Framework_and_a_CVPR_2025_paper.pdf)，CVPR 2025 | 在长期树木细粒度变化上研究层级结构，并测量嵌入的相对双曲性 | 树木物候的层级不能直接外推到建筑二值掩膜。先测双曲路径是否改变真实错例的排序 |
| [Feature Spectrum Learning for Remote Sensing Change Detection](https://openaccess.thecvf.com/content/CVPR2025/papers/Zang_Feature_Spectrum_Learning_for_Remote_Sensing_Change_Detection_CVPR_2025_paper.pdf)，CVPR 2025 | 通过潜在特征频谱变换缓解成像环境导致的伪变化 | 将成像扰动与真实变化分开测试。沿用现有局部归一化，暂不叠加另一种频域模块 |
| [Towards Generalizable Scene Change Detection](https://openaccess.thecvf.com/content/CVPR2025/papers/Kim_Towards_Generalizable_Scene_Change_Detection_CVPR_2025_paper.pdf)，CVPR 2025 | 研究场景变化检测中的顺序不一致和泛化 | 用交换检查约束新层，整网交换差单列。其场景数据与遥感训练协议不同 |
| [Fully Hyperbolic Convolutional Neural Networks for Computer Vision](https://openreview.net/notes/edits/attachment?id=Cyjk8lOBlk&name=pdf)，ICLR 2024 | 在 Lorentz 模型中构造卷积、归一化等视觉算子 | 明确哪些变量是流形点、哪些是切向量、何时转回普通通道。用论文中的平行移动公式核对符号 |
| [UniRepLKNet](https://openaccess.thecvf.com/content/CVPR2024/papers/Ding_UniRepLKNet_A_Universal_Perception_Large-Kernel_ConvNet_for_Audio_Video_Point_CVPR_2024_paper.pdf)，CVPR 2024 | 将不同支撑范围的卷积分支等价嵌入一个部署核 | 先确定所有支路共用的偏移与几何输入，再把结构化系数嵌入自由核 |
| [RepAn](https://openaccess.thecvf.com/content/CVPR2024/papers/Fei_RepAn_Enhanced_Annealing_through_Re-parameterization_CVPR_2024_paper.pdf)，CVPR 2024 | 将折叠、再展开和参数恢复用于训练优化 | 把部署等价与训练路径的贡献分开，单独测试同初始函数的 Plain 与 Rep。首轮不改变学习率日程 |

**文献与本方案的界线**　上表支持任务分工、表示选择和实验方式。下文的中点邻域权重、带符号局部对比读出、三支核以及在本项目中的组合是待验证设计。没有一篇所列论文直接验证了这套组合在 SYSU 或 LEVIR 上最优。

## 4. 双曲空间如何解耦内容与变化

### 4.1 从几何上把“共同位置”和“相对偏移”分开

对每个位置、每组 8 通道独立计算。令 $P,Q$ 为两期原始编码特征，$p=P/\max(\operatorname{AvgPool}_7|P|,10^{-3})$，$q$ 同理。两时相共享正尺度 $\lambda$，令

$$
X_A=L(\lambda p),\quad X_B=L(\lambda q),\qquad L(z)=(\sqrt{1+\|z\|^2},z).
$$

在 $\mathbb H^8\times\mathbb H^8$ 上，“无时相差异”对应对角集合 $\{(X,X)\}$。把一对点投影到这个集合，就是找使 $d^2(X_A,X)+d^2(X_B,X)$ 最小的 $X$。由三角不等式和 $a^2+b^2\ge(a+b)^2/2$，下界为 $d^2(X_A,X_B)/2$，唯一测地中点取得等号。因此取中点有明确的最优化含义。

$$
M=\frac{X_A+X_B}{\sqrt{[X_A+X_B,X_A+X_B]}},\qquad
V=\frac{X_B-X_A}{2},\qquad s=-[V,V].
$$

- **内容基准 $M$** 是两期到同一位置所需总平方测地距离最小的点。交换时相，它保持不变。
- **有向差异 $V$** 满足 $[M,V]=0$，位于 $T_M\mathbb H^8$。交换时相，它变号。$s=\sinh^2(d/2)$。严格的对数向量为 $\xi=\operatorname{asinh}(\sqrt{s})V/\sqrt{s}$，在 $s=0$ 处取连续极限，$\log_M X_A=-\xi,\ \log_M X_B=\xi$。
- **可重建性** 来自 $X_A=\sqrt{1+s}\,M-V$，$X_B=\sqrt{1+s}\,M+V$。它只保证在局部归一化之后、下游有损读出之前能够重建。
- **正交性** 落在乘积流形的切空间。对任意共同运动 $(u,u)$，差异运动 $(-\xi,\xi)$ 与它的内积为 $-g(u,\xi)+g(u,\xi)=0$，其中 $g=-[\,\cdot,\cdot\,]$。这比直接声称“内容点和差异向量正交，所以语义独立”更准确。

**几何解耦不保证语义独立。** 中点在真实变化发生时也会移动。例如 $M_z/\lambda=(p+q)/(2\sqrt{1+s})$，显式含有变化强度。光照、错位和真实变化也都能进入 $V$。因此内容支表示上下文基准，差异支表示需要判别的相对变化，不给 $M$ 强加“绝对不含变化”的约束。

**如何独立改变内容或差异**　可用两个干预验证上述分解。在归一化后的几何层固定 $M$，把 $V$ 换成 $tV$，令 $X_{\pm}(t)=\sqrt{1+t^2s}\,M\pm tV$。取 $t=0,0.5,1$ 时，中点严格不变，两点距离为 $2\operatorname{asinh}(|t|\sqrt s)$。再把 $M$ 换到另一个内容点 $M'$，通过平行移动把 $V$ 送到 $T_{M'}$，重建两期。此时共同位置改变，测地距离应保持。前者检验是否能独立改变差异，后者检验内容变化是否无故改变差异幅值。干预时固定外观旁路，不把几何层性质外推给分类头。

### 4.2 两条路径各自保留什么

| 路径 | 输入到输出 | 设计依据 |
|---|---|---|
| 内容 $C$ | $[(P+Q)/2,\ M_z/\lambda]\to1\times1\to\mathrm{BN}\to\mathrm{SiLU}$ | 原始均值保留外观幅度，中点保留局部归一化后的共同位置。两项都不依赖时相顺序 |
| 差异 $D$ | $V\to R\to$ 中点切向场重参数化 $\to[A,B]\to1\times1$ | $A$ 保留变化发生在中心的证据，$B$ 表示其相对邻域的差别。差异头无偏置、无 BN，保证零输入映射到零 |
| 门控融合 | $G=2\sigma(W_g[D,A])$，$T=\mathrm{RepLocal}(C\odot G+D)$ | $W_g$ 无偏置。没有中心差异时 $G=1,D=0$。门可以抑制或增强内容，直接差异项系数仍为 1 |

这里有三项会影响结果的设计选择。原 `cg` 用有序拼接、差异 BN 和 $1+\sigma$ 门，v8 换成对称输入、过原点的差异头和以 1 为中心的门。为分清来源，先用完全同构的 E 版本对照，再分开替换内容分支与差异分支。**不能把 v8 与原 `cg` 的总差全部解释成曲率收益。**

### 4.3 结构图与张量流

```text
两期原始特征 P、Q ──────── 对称均值 ─────────────────────┐
        │                                               │
        └─ 共享规则的局部归一化 → Lorentz 提升 → 中点 M ──┴→ 内容 C ────× G ──┐
                                             │                            │
                                  切向半差 V → R → 中心幅值 A ──┐          │
                                             │                 ├→ 差异 D ─+→ RepLocal → T₂
                                             └→ 运输与折叠核 → B ┘      │
                                                          [D,A] → 门 G  └→ 差异流 D₂
```

首版用 `features_a[2]`、`features_b[2]`，即 `MultiScaleTAR` 收到的 `pre_feats[1]`、`post_feats[1]`。256² 输入下每期为 32 通道、32²。分成 4 组后，$M,V$ 为 `[N,4,9,32,32]`。$A,B$ 各 32 通道，$C,D,G,T_2$ 各 64 通道。门的输入是 96 通道。四级输出顺序和解码器输入不变。

## 5. 双曲差异如何展开训练、折叠部署

### 5.1 内容决定邻域可比性

在每个位置 $i$ 定义 $R_i=V_i/\sqrt{\lambda^2+s_i}$，切向范数小于 1，趋近零的差异不会被放大成单位方向。记 $\mathcal B_{M_i}$ 为将 $M_i$ 送到原点的标准 Lorentz boost，$r_i=(\mathcal B_{M_i}R_i)_{\rm space}$ 为 8 维坐标。不同中点的 $R$ 不能直接逐分量相减。对邻居 $j=i+\delta$，沿测地线平行移动

$$
\mathcal P_{j\to i}R_j=R_j-\frac{[M_i,R_j]}{1+[M_j,M_i]}(M_j+M_i).
$$

由 $[M_j,R_j]=0$ 可验证结果与 $M_i$ 洛伦兹正交，切向长度保持。所有邻居都在当前中心的切空间后，计算

$$
w_{ij}=\frac{2}{1+[M_i,M_j]}=\operatorname{sech}^2\!\left(\frac{d(M_i,M_j)}2\right),
\qquad Z_{i\delta}=w_{ij}(\mathcal P_{j\to i}R_j-R_i).
$$

$w_{ij}$ 在 0 与 1 之间，内容越相似越接近 1。它来自运输公式中已有的分母，无需新建注意力头。选择这一单调函数是设计假设，不能从平行移动定理推出它对变化检测最优。若相同屋顶内部的差异方向一致，$Z$ 很小。跨到背景时，内容不相似会降低该邻居的影响。若目标自身使中点剧变，权重也可能压掉有用边界，所以单独保留中心幅值，并用 $w=1$ 检验此项。

### 5.2 三条真实训练分支

邻域按 `左上、上、右上、左、右下、下、左下、右` 排列，索引 $j$ 与 $j+4$ 是相对位置。边界用 replicate。每组只有一份 $Z$，所有分支都在 $T_{M_i}$ 上运算。

| 分支 | 向量输出，每组独立学习 | 希望利用的信息 |
|---|---|---|
| 自由支 | $U_f=\sum_{\delta=0}^7 k_\delta Z_\delta$ | 保留任意方向的不对称响应，包括偏移边缘 |
| 对向邻居支 | $U_a=\sum_{j=0}^3\eta_j(Z_j+Z_{j+4})/\sqrt2$ | 加强水平、垂直、两条对角线的双侧对比。一阶线性变化在等权相对位置上抵消 |
| 环形对比支 | $U_r=\alpha\sum_\delta Z_\delta/\sqrt8$ | 加强中心相对整圈邻居的共同偏离，保留孤立变化与细小结构的线索 |

训练时相加 $U=U_f+U_a+U_r$。部署前离线写成

$$
k^\star_\delta=k_\delta+\eta_{\delta\bmod4}/\sqrt2+\alpha/\sqrt8,\qquad
U_i=\sum_{\delta=0}^7 k^\star_\delta Z_{i\delta}.
$$

这里合并的是作用在**同一个双曲切向场上**的三个空间算子。$Z$ 可以依赖图像，因为每条支路使用完全相同的 $Z$。部署只执行一次 8 邻域加权，仍需中点、内积、平行移动和内容权重。若分支使用各自的门、不同路径或先取绝对值，单核等式一般不再成立。合并成单路仅针对重参数模块，内容与差异两路保留。

### 5.3 把方向变成与时相顺序无关的判别证据

先将 $U_i$ 表达到中心参考系，$u_i=(\mathcal B_{M_i}U_i)_{\rm space}$，再构造

$$
A_i=|r_i|,\qquad B_i=-r_i\odot u_i,\qquad
D_i=W_d[A_i,B_i].
$$

$B$ 是每通道的有符号局部对比，不把它直接当作变化概率。其求和有清楚的几何含义

$$
\sum_c B_{ic}=\sum_{\delta}k^\star_\delta w_{ij}
\left(g(R_i,R_i)-g(R_i,\mathcal P_{j\to i}R_j)\right).
$$

整体交换两期时，$R,U$ 一起翻转，$A,B,C,D,G$ 均不变。若只翻转某个邻居，$A$ 不变，$B$ 能区分方向改变。逐通道读出使用固定中点标架，只有求和的内积具备共同等距不变性，不能声称整个卷积网络对任意 Lorentz 变换不变。

**三个可验证的例子**　初始化 $k_\delta=1/16$，$\eta=\alpha=0$。先令邻域中点相同，故 $w=1$，中心为 $r$。

| 邻域情况 | $A$ | $B$ | 含义 |
|---|---|---|---|
| 邻居与中心完全一致 | $\lvert r\rvert$ | $0$ | 一致变化仍从中心路径进入模型 |
| 邻居均无变化 | $\lvert r\rvert$ | $r\odot r/2$ | 保留孤立中心相对周围的偏离 |
| 邻居均与中心反向 | $\lvert r\rvert$ | $r\odot r$ | 逐点强度可以完全相同，方向关系仍可区分 |

当中心 $P_i=Q_i$ 但邻域不同，局部归一化的分母可能不同。严格的零差异条件是 **$p_i=q_i$**。此时即使邻居变化，$r_i=0$ 也保证 $A_i=B_i=D_i=0,G_i=1$，减少邻居直接向中心注入变化。后续 RepLocal 和解码器仍会跨像素传播信息。代价是完全没有中心响应的漏检无法仅靠此支补回。

### 5.4 展开为什么可能有用

Plain 直接训练 8 个系数。Rep 训练 $8+4+1=13$ 个，初始折叠核与 Plain 完全相同。以 $P$ 表示四个单位对向基组成的 $8\times4$ 矩阵，$h=\mathbf1/\sqrt8$。无衰减普通 SGD 在折叠核上的有效更新矩阵恰为

$$
I+PP^\top+hh^\top.
$$

全环同向更新的倍率为 3，另外三个对向对称、与全环正交的方向为 2，其余四个反对称方向为 1。展开优先学习对向一致和环形对比，仍允许自由核表达不对称情况。环形支位于对向支张成的子空间内，这种冗余是有意的。它不增加部署能力。Adam 下上述倍率只提供设计依据，需跟踪实际更新，比较匹配步长和随机基，并分别去掉对向支、环形支重训。

## 6. 接入 Code 与数值验证

### 6.1 修改位置

| 位置，相对于 [Code](../../../Code/) | 实施方式 |
|---|---|
| 新增 `model/layers/midpoint_tar.py` | 放入下节代码。使用 [mcs_geometry](../../../Code/model/layers/mcs_geometry.py) 的稳定半差、[lgr_geometry](../../../Code/model/layers/lgr_geometry.py) 的内积与 boost、[str_dcr](../../../Code/model/str_dcr.py) 的 RepLocalBlock |
| [model/str_tar.py](../../../Code/model/str_tar.py) | 将 `cg_mid_e_plain / cg_mid_e_rep / cg_mid_h_plain / cg_mid_h_rep / cg_mid_o_rep` 加入 `CHANGE_GATE_VARIANTS`，在 `MultiScaleTAR.__init__` 增加 `mid_scale`。沿用原 cg 的四级构造，仅将 `stage2` 换成新层。为保持其他层初始权重一致，先按 cg 构造，在 `torch.random.fork_rng()` 内替换第二层。内容、差异、门与局部块的初始化也须在同构臂间一致 |
| [model/casa_net.py](../../../Code/model/casa_net.py) | 将 `mid_scale` 传入 `MultiScaleTAR`，复用现有 `(fused, difference)` 接口。不在 `_decode` 额外相加。主试验用 `module=none`，后续兼容 `module=manifold`。旧 LA、CTH、Strain、MCS 关闭，`reph_arm=legacy` |
| [train_CASA.py](../../../Code/train_CASA.py) | `--tar-variant` 已读取 `CHANGE_GATE_VARIANTS`。新增 `--mid-scale-file`，记录校准值、实际 arm、层号、seed 与 `rep_h_v8_midtar_v1`。检查 resume、输出及汇表均包含同一配置。`make_optimizer` 将 `tar.stage2.pt.` 下核及增益置入无衰减组，Plain 与 Rep 同组。其余参数沿用 cg 优化设置 |
| 新增 `tools/calibrate_midtar.py` | 复用 [calibrate_mcs.py](../../../Code/tools/calibrate_mcs.py) 的 train 加载逻辑。先做与新层一致的局部归一化，再计算第二尺度所有组、两时相合并的八维范数 Q95，令 $\lambda=1/(\mathrm{Q95}+10^{-8})$。同一数据集固定同一值，记录初始与训练后半径。原 v7 在未归一化特征上拟合的尺度不可直接套用 |
| 新增 `tests/test_midpoint_tar.py`、`tools/diagnose_midtar.py` | 覆盖解析重建、交换、局部增益、运输、非零梯度、折叠重载及后文的错误分桶。参考 [test_mcs.py](../../../Code/tests/test_mcs.py) |
| 新增 [train_scripts/CASA-RepH](../../../../train_scripts/CASA-RepH/) 下的 `Run8_MidpointTAR/` | 复用 [Run7 的加载与训练参数](../../../../train_scripts/CASA-RepH/Run7_MCSRep/run_one.sh)，以 `--tar-variant cg` 为主基线，变体填写对应全名。保持历史 runtime 和主线 `models/` 不变 |

**两个容易影响结论的接口细节**

1. `MultiScaleTAR.forward` 先算出各级 $T_s$，再执行 $D_4\to D_3\to D_2\to D_1$ 的传播。`module=none` 且不启用边缘头时，传播后的差异列表没有供 DCR 使用。TAR_ONLY 的收益只能来自层内融合。接 [ManifoldContext](../../../Code/model/layers/manifold_context.py) 后，差异流实际参与原型池化，保持完整 Q、压缩 KV 的结构。
2. [训练入口](../../../Code/train_CASA.py) 当前协议名仍为 `rep_h_v6_cth_v1`，val-only 的 `probe_arm` 没有区分新 TAR 类型。Run8 必须显式记录 `tar_variant`，不要让所有实验被汇成 `legacy`。现有 [部署遍历](../../../Code/model/str_reparam.py) 会递归调用子层折叠，所以下面方法重复调用时保持同一结果。

### 6.2 可运行的主模块参考实现

从 `models_RepH/Code` 运行。`family="h"` 是沿测地线直接运输，`"via_o"` 是先把各位置切向量移到原点，在共同标架中运算，`"e"` 是欧氏对照。相似度权重在 H 和 via_o 之间完全共享。E 使用相同形式的欧氏弦长权重。参考实现展开邻域便于逐项核对，正式部署可按偏移累加以降低显存。

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from model.layers.lgr_geometry import boost_spatial, mink_inner
from model.layers.mcs_geometry import midpoint_half_displacement
from model.str_dcr import RepLocalBlock

def fields(p, q, scale, family):
    n, c, h, w = p.shape
    a, b = [x.reshape(n, c // 8, 8, h, w) * scale for x in (p, q)]
    if family == "e":
        m, v = (a + b) / 2, (b - a) / 2
        r = v / (scale.square() + v.square().sum(2, True)).sqrt()
        return m, m / scale, r, r
    v, aux = midpoint_half_displacement(a, b, return_diag=True)
    m = torch.cat((aux["mt"], aux["mz"]), 2)
    den = (scale.square() + v.square().sum(2, True)).sqrt()
    r = v / den
    R = torch.cat((aux["dt"], b - a), 2) / (2 * den)
    return m, aux["mz"] / scale, r, R

def offsets(x):
    n, g, d, h, w = x.shape
    z = F.pad(x.flatten(1, 2), (1, 1, 1, 1), mode="replicate")
    for i, j in ((0,0), (0,1), (0,2), (1,0), (2,2), (2,1), (2,0), (1,2)):
        yield z[:, :, i:i+h, j:j+w].reshape(n, g, d, h, w)

def increments(m, r, R, family):
    x = R if family == "h" else r
    for y, v in zip(offsets(m), offsets(x)):
        if family == "e":
            weight = 1 / (1 + (y - m).square().sum(2, True) / 4)
        else:
            den = 1 + mink_inner(y, m)
            weight = 2 / den
            if family == "h":
                v = v - mink_inner(m, v) / den * (y + m)
        yield weight * (v - x)

class TangentRep(nn.Module):
    def __init__(self, groups, rep=True):
        super().__init__()
        self.k = nn.Parameter(torch.full((groups, 8), 1 / 16))
        if rep:
            self.eta = nn.Parameter(torch.zeros(groups, 4))
            self.alpha = nn.Parameter(torch.zeros(groups, 1))

    def forward(self, edges):
        z = list(edges)
        def mix(seq, w):
            return sum(x * w[None, :, i, None, None, None]
                       for i, x in enumerate(seq))
        out = mix(z, self.k)
        if hasattr(self, "eta"):
            pairs = [(z[i] + z[i+4]) / math.sqrt(2) for i in range(4)]
            out = out + mix(pairs, self.eta)
            out = out + self.alpha[None, :, :, None, None] * (sum(z) / math.sqrt(8))
        return out

    @torch.no_grad()
    def switch_to_deploy(self):
        if hasattr(self, "eta"):
            k = self.k.double() + self.eta.double().repeat(1, 2) / math.sqrt(2)
            self.k.copy_(k + self.alpha.double() / math.sqrt(8))
            del self.eta, self.alpha
        return self

class MidpointTARStage(nn.Module):
    def __init__(self, scale, family="h", rep=True):
        super().__init__()
        assert family in ("e", "h", "via_o") and scale > 0
        self.family = family
        self.register_buffer("scale", torch.tensor(float(scale)))
        self.content = nn.Sequential(nn.Conv2d(64, 64, 1, bias=False),
                                     nn.BatchNorm2d(64), nn.SiLU())
        self.difference = nn.Conv2d(64, 64, 1, bias=False)
        self.gate = nn.Conv2d(96, 64, 1, bias=False)
        self.pt = TangentRep(4, rep)
        self.block = RepLocalBlock(64)

    def forward(self, P, Q):
        def norm(x):
            return x / F.avg_pool2d(x.abs(), 7, 1, 3).clamp_min(1e-3)
        m, mid, r, R = fields(norm(P), norm(Q), self.scale, self.family)
        C = self.content(torch.cat(((P + Q) / 2, mid.flatten(1, 2)), 1))
        z = self.pt(increments(m, r, R, self.family))
        z = boost_spatial(m, z) if self.family == "h" else z
        A, B = r.abs().flatten(1, 2), (-r * z).flatten(1, 2)
        D = self.difference(torch.cat((A, B), 1))
        G = 2 * self.gate(torch.cat((D, A), 1)).sigmoid()
        return self.block(C * G + D), D

    def switch_to_deploy(self):
        self.pt.switch_to_deploy()
        self.block.switch_to_deploy()
        return self
```

### 6.3 现场可复现的 CPU 验证

使用 PyTorch 2.9.0 CPU、两线程、随机特征和随机初始化的现有 CASANet。以下是参考代码的实际读数。$\lambda=0.25$ 仅用于数值测试。折叠前给两路附加增益赋非零值，避免只测初始化恒等。整网测试仅在内存替换 `net.tar.stage2`。

| 检查 | 结果 | 可以证明的范围 |
|---|---:|---|
| H、E、via_o 的 Plain 与 Rep 同初值差 | 0 | 分支没有改变初始函数 |
| FP64 从中点和归一化切向量反解第一期提升坐标 | 最大绝对差 $1.89\times10^{-15}$ 以内 | 几何分解保留该输入，附录 A 的重建例直接从提升前的特征开始 |
| 三种新层交换差、整幅相同输入的 $D$ 最大绝对值 | 0 | 新层交换对称和零差异成立 |
| 三种切向核 FP64 最大折叠差 | $4.45\times10^{-16}$ 以内 | 三支系数可精确合并 |
| H 层 FP32 最大折叠差，含局部块 | $7.16\times10^{-7}$ 以内 | 新层与现有 RepLocal 协同折叠 |
| H 层主核、对向增益、环形增益梯度范数 | 0.01661、0.01659、0.01655 | 以输出平方均值反传，三支均可训练 |
| `cg` 更换第二层，`module=none`，四级最大 logit / 概率差 | $2.39\times10^{-6}$ / $2.69\times10^{-7}$ 以内，主图翻转 0 | 随机输入整网折叠通过 |
| `module=manifold`，Lorentz 原型池化 | 四级输出形状均为 `[1,1,256,256]`，最大 logit 差 $1.91\times10^{-6}$ 以内 | 差异流接口可用 |
| 只替换第二层，整网交换最大 logit 差 | 3.687 | 另三层原 cg 仍依赖时相顺序。若要声明整网交换对称，必须另测四层对称版本 |

**有用的负对照**　随机两对 `32×32×32` 特征、同权重初始 H 层，令相对差为 $\|D_{\rm alt}-D_H\|_2/\|D_H\|_2$。关闭邻域核改变 21.36%，换欧氏路径改变 5.18%，换经原点路径只改变 **0.306%**。第二期特征整体乘 2，$D$ 相对差为 0，而融合输出相对变化约 59.92%。这说明该例中差异不随正增益变化，内容仍能响应外观变化。该性质要求归一化下限未介入，不能从特征乘常数直接推出真实图像曝光不变。直接运输很可能是贡献最小的步骤，故必须保留 via_o 对照。

**参数账本**　按现有代码中模型参数元素计数，未把固定尺度及 BN 统计量混入可学习参数。部署后内容 BN 与原 cg 保持相同处理方式。

| 方案，`module=none` | 第二层训练 | 第二层部署 | 整网训练 | 整网部署 |
|---|---:|---:|---:|---:|
| 原 cg | 22,466 | 19,456 | 2,093,461 | 2,043,842 |
| 新 Plain | 22,306 | 19,296 | 2,093,301 | 2,043,682 |
| 新 Rep | 22,326 | 19,296 | 2,093,321 | 2,043,682 |

新层每组 13→8，四组 52→32，几何核训练/部署比 1.625。相对原 cg，少了差异 BN 的 128 个可学习量和门偏置的 64 个量，部署加回 32 个空间核系数，净少 160 个权重。Plain 整网和原 cg 第二层部署数按共同子模块差额推得。参数量无法反映运输代价。每图 $32^2\times4\times8=32,768$ 次非中心运输。实测时另报训练峰值显存、batch 1 延迟和 batch 32 吞吐，比较三路几何和折叠前后。

## 7. 如何判断解耦和重参数化是否真的有效

### 7.1 D0：先查清真实数据需要什么

用同一组已训练权重提取两期编码器特征，首选 TAR_ONLY 的 `cg` 权重。若只有 RepH Run7 的 `none` 权重，允许用它做冻结特征筛查，并明确编码器来源。不能把旧残差网络的权重直接当作新层已训练的权重。所有尺度、标准化和探针只用 train 拟合，val 报告，test 封存。

1. **强度与方向分开测。** 保存中心 $A$、邻域 $B$ 和基线主 logit。用固定初始核和同容量逻辑回归，比较 `logit+A`、`logit+A+B`，以及把 $B$ 换成标量幅值对比的版本。幅值对照每通道使用 $|r_i|\odot\sum_\delta k^\star_\delta w_{ij}(|r_i|-|t_{j\to i}|)$，其中 $t$ 为运输后的中心标架坐标。它去掉相对符号，同时保留各通道幅度。再随机翻转邻居方向，检验增益是否随方向破坏而消失。
2. **直接检验解耦。** 在已训练的新层分别抽取 $C,D$，用等容量探针比较 `C`、`D`、`C+D`。同一图像对做两期整体交换、单期正增益、局部阴影、1–2 像素人工平移。分别记录未变化区的相对漂移、FP 和真实变化区的召回。线性探针能从 $C$ 预测变化并不自动否定内容支，应看加入 $D$ 能否减少额外错误，以及它对无关扰动是否更稳定。
3. **定位错误。** 用 `forward_logits` 的主输出、阈值 0，记录逐图 TP/FP/FN。单列 GT 两像素边界带、内部、面积低于训练集连通域下四分位的小目标、完全无变化图。将同一位置从原模型到候选的四种转变分别汇总，即 FP→TN、TN→FP、FN→TP、TP→FN。按基线 logit 和中心幅度分桶，分桶边界只从 train 生成。
4. **检查几何是否改变排序。** 同一批站点上比较 H、H-O、E，记录 $B$ 的相对差、全局 AP、固定阈值 F1 和相同召回率下的 FP。召回率固定为同一 CTRL 在阈值 0.5 下的召回率。对原始大图或完整图像对进行配对重采样，不将像素视作独立训练重复。
5. **验证跨场景代价。** 若邻域方向只在大块内部有效而小目标 FP 或 FN 明显增加，先查 $w$ 是否过低、中心 $A$ 是否已丢失。若主错误来自对应错位，第 8 节的局部匹配比进一步扩大核更值得验证。

建议先要求 SYSU 上加入 $B$ 后相对中心探针的 AP 提高至少 0.2 pp，同召回率 FP 下降，并报告对照库的代价。若 E、H-O 和 H 全部持平，优先定位是哪一级缺少方向信号。若只有一份可用的冻结权重，读数只用于筛查，不作多种子结论。

### 7.2 S0：工程验收

- FP64 用显式双曲点和测地中点核对闭式，包含零差、强变化、高半径、角点、对向和单点反号。验证 $[M,V]=0$、归一化输入重建、运输等距和往返一致性。中心严格零差与整幅无变化分别测。
- 新层以实际分割损失检查 `content/difference/gate/k/eta/alpha` 及编码器梯度，去掉邻域、关门、去直接差异项时均记录输出变化。若只靠 $A$，则 $B$ 路径应判为没有实际贡献。检查同初始化 Plain 与 Rep 的 $C,D,T$，以及折叠前后和重载后的四级 logits、概率、翻转。
- 使用 [strict_fold_precision](../../../Code/train_CASA.py)，FP64 局部目标 $10^{-12}$，整网 FP32 最大概率差 $\le2\times10^{-4}$。除随机输入外覆盖真实批次与完整 val，记录翻转位置。附录中的随机数值不替代这些工作。
- 缩放、增强序列、共享层初值、训练步数、实际 epoch、最佳点与末轮都入表。重新构造部署层时使用 `rep=False`、相同 family 和尺度，再折叠 RepLocal 并严格载入权重。记录训练参数、部署参数、buffer、耗时与显存。

### 7.3 P1 与 P2：六臂主对照

| 实验臂 | `--tar-variant` | 回答的问题 |
|---|---|---|
| CG | `cg` | 新设计能否超过原来已有的解耦 TAR |
| E-Plain | `cg_mid_e_plain` | 对称内容、局部差分、读出和门改造本身有什么效果 |
| E-Rep | `cg_mid_e_rep` | 相同空间展开在欧氏对照中能带来多少增益 |
| H-Plain | `cg_mid_h_plain` | 使用双曲中点与直接运输，只训练自由核 |
| H-Rep | `cg_mid_h_rep` | 完整候选 |
| H-O-Rep | `cg_mid_o_rep` | 中点与 $w$ 保持不变，只改为经原点比较，分离路径贡献 |

**P1**　6 臂 × SYSU、LEVIR × 种子 2333、2334，共 24 个 8K 任务。主线均为 `--module none --decoder-variant reparam --selection-split val --val-only`，关闭 detail、edge 和其它几何支路。若需与旧 RepH 数值衔接，额外重跑 `reparam`，不与历史 test 数字相减。若 H-Rep 对 CG、H-Plain、E-Rep 在 SYSU 两种子平均均为正，目标错误桶同向改善，且 LEVIR 对 CG 不低于 −0.3 pp，进入长训。若 H-O 与 H 持平，保留两者到确认阶段，避免在短训中选择偶然的赢家。

**P2**　相同 6 臂 × 两库 × 种子 2333、2334、2335，共 36 个 40K 任务，从相同初始条件重新训练。保留全部 Rep 臂。按库和种子先相减，报告每一对、均值、样本标准差。记录固定阈值 PR/F1、全局 AP、末轮及预先固定步数的结果，分清排序改善与阈值漂移。下表为预先建议的实用标准，不代表显著性检验。

| 结论 | 支持它所需的对照 |
|---|---|
| 完整 TAR 值得替换 | H-Rep − CG 在 SYSU 平均 ≥ +0.5 pp 且至少 2/3 为正，LEVIR ≥ −0.3 pp。只达到保留门槛时不能称两库都提高 |
| 双曲几何有独立贡献 | H-Rep − E-Rep 在主库均值 ≥ +0.3 pp，至少 2/3 为正，另一库均值不为负。该差值包括中点、切向表示、内容权重与运输 |
| 直接平行移动值得保留 | H-Rep − H-O-Rep 在主库至少 2/3 为正、均值为正，且目标错误桶和耗时支持使用直接路径。否则优先复核更便宜的经原点版本 |
| 展开训练有独立贡献 | H-Rep − H-Plain 在主库均值 ≥ +0.3 pp，至少 2/3 为正，另一库均值不为负。核初值和部署图完全相同 |
| 几何与展开有协同 | 逐种子计算 $(H_R-H_P)-(E_R-E_P)$。交互为正且 H 实际收益也为正，才讨论协同 |

### 7.4 机制复核与后续决策

**若完整模型提高，先确定是哪一部分有效。** 固定其余设置，额外比较欧氏内容与双曲差异、双曲内容与欧氏差异两种交叉组合。这里的“内容”指 $C$ 的第二个输入；差异分支自己的中点、权重与运输按该支的几何保持一致。然后分别对比 $w=1$、$B=0$、$G=1$、去掉直接 $D$ 项。前两者检验内容可比性与方向，后两者检验原 TAR 两条融合路径。先在同一 checkpoint 做干预定位，再对有影响的项重新训练。

**若 H-Plain 有效、Rep 不稳定，** 依据前 1K 步折叠核更新范数设置步长匹配的 H-Plain，另比较同维随机正交基和去单支版本。只有针对性展开超过这些对照，才把作用归于对向结构或环形结构。若差异流只有在联合训练时被主路忽略，可单测训练期 $1\times1$ 差异头，用 GT 面积占比监督 $D_2$，权重先固定为 0.05。该头连偏置增加 65 个训练参数，部署删除。必须同时给 E、H、Plain 和 Rep 同样的监督，不与核心六臂混报。

**若第二层通过，** 再把 64² 的第一层纳入验证，检查小目标与边界代价。四层替换时将通道常量改为 $c\in\{24,32,96,320\}$，分组数 $c/8$，内容和差异头输入 $2c$，门输入 $64+c$，每层分别校准。此时才检查整网交换对称性。最后将 CG 与入选新 TAR 同时接 `--module manifold --prototype-pooling lorentz`，比较 HRA 的增量，保持完整 Q 与压缩 KV。

**独立测试**　锁定配置后按 val 选出的最佳 checkpoint 一次性评价 test，保存每幅图 TP/FP/FN 和完整 `TEST RESULTS`。若 test 参与选模须明确标注，不称独立盲测。复用 `train_CASA.make_loader`、`verify_deployment` 和 `evaluate(..., per_image=rows)`，按 manifest 重建模型，直接加载裸 `best_model.pth`。旧 [Run5 评价脚本](../../../../train_scripts/CASA-RepH/Run5_LorentzStrain/eval_locked.py) 的数据类与权重包装不适用于当前入口。

## 8. 备选方向与停止条件

### 方向二：双曲局部对应关系

**触发条件**　真实 FP 集中在轮廓附近，邻域方向一致性无法区分它们，但在小范围内寻找对应点能显著减少未变化区域的距离，且没有同步抹掉小目标。

冻结特征后，在步长 4 上计算半径 1 的双向 $3\times3$ 候选。用 v7 相同的中点半差 $v_{p,j}$，对每个候选共享 $W=I+S+\alpha aa^\top$，先形变、再读出 $4\operatorname{asinh}^2\|Wv_{p,j}\|$。中心距离与加位置代价的邻域 softmin 同时保留，A→B、B→A 对称平均。以未变化训练区域的匹配距离确定位置代价与温度，锁定后比较 E/H、Plain/Rep、仅中心与邻域版本。

它针对“同一坐标可能对应不同地物”。相似屋顶、重复纹理可能错误匹配，因此必须单列真实变化被邻居解释掉的比例。部署只合并共享形变矩阵，九个候选、距离与 softmin 仍需计算。若开销过高或中心证据已足够，停止该分支。它保留双曲结构折叠，优化方面仍受 v7 秩一冗余限制。

### 方向三：按径向与横向变化分别学习

**触发条件**　D0 中相同中心强度、相近半径下，二类方向对 TP/FP 或 FN/TN 的区分在多个种子上稳定，且原点选择有可解释的依据。

在 $T_M$ 中取指向原点的切向轴 $a=O-[M,O]M$，设 $P_r V=a\,g(a,V)/(g(a,a)+\epsilon)$。使用两个随位置变化、各支共享的基 $P_r$ 与 $I-P_r$。训练时用公共增益、径向增益和横向增益三支，部署折为

$$
U=(c_0+c_r)P_r V+(c_0+c_t)(I-P_r)V.
$$

当 $M=O$ 时 $P_r=0$，两个方向无法区分。带 $\epsilon$ 的形式是软分解。它显式依赖原点，需用同容量欧氏径向分解和改变参考原点的压力测试排除幅值效应。若只复现统一缩放，停止这个方向。

**执行优先级**　先判断差异流在真实错例上能否补充内容流，再决定直接运输和展开训练是否各自值得保留。局部匹配与径向分解仅在相应错误证据成立时单独试验。

---

## 附录 A　复现第 6 节的模块与整网检查

在 `models_RepH/Code` 目录执行第 6.2 节代码后，依次运行下面两段。第一段检验三个几何版本、梯度和无 HRA 整网。第二段测量去邻域、改变几何和正增益的相对差异，并检查 HRA 接口。两段均使用合成特征，未加载训练权重。

```python
import copy
from model.casa_net import CASANet
torch.set_num_threads(2)
torch.manual_seed(2333)
P, Q = torch.randn(2, 32, 32, 32), torch.randn(2, 32, 32, 32)
def count(x):
    return sum(p.numel() for p in x.parameters())
def err(a,b):
    return max((u-v).abs().max().item() for u,v in zip(a,b))
for family in ("e", "via_o", "h"):
    s = MidpointTARStage(.25, family).eval()
    plain = MidpointTARStage(.25, family, False).eval()
    plain.load_state_dict({k:v for k,v in s.state_dict().items()
                           if k in plain.state_dict()})
    with torch.no_grad():
        print(family, "init", err(s(P,Q),plain(P,Q)))
        s.pt.alpha.normal_(0,.1)
        s.pt.eta.normal_(0,.1)
        y = s(P,Q)
        d = copy.deepcopy(s).switch_to_deploy().eval()
        print("swap zero fold",err(y,s(Q,P)), s(P,P)[1].abs().max().item(),
              err(y,d(P,Q)), "counts",count(s),count(plain),count(d))
    s.train()
    out,D = s(P,Q)
    out.square().mean().backward()
    print("grad",*[round(x.grad.norm().item(),9) for x in
                    (s.pt.k,s.pt.eta,s.pt.alpha,s.content[0].weight,s.difference.weight,s.gate.weight)])
    s.eval()
    with torch.no_grad():
        a = copy.deepcopy(s.pt).double()
        b = copy.deepcopy(a).switch_to_deploy()
        m, _, r, R = fields(P.double(), Q.double(), s.scale.double(), family)
        z = list(increments(m, r, R, family))
        print('fp64', (a(z)-b(z)).abs().max().item())
net = CASANet(module="none",tar_variant="cg").eval()
print("cg",count(net),count(net.tar.stage2),count(copy.deepcopy(net).switch_to_deploy()))
net.tar.stage2 = s
with torch.no_grad():
    torch.manual_seed(2333)
    A0,B0 = torch.randn(1,3,256,256), torch.randn(1,3,256,256)
    raw=net.forward_logits(A0,B0)
    dep=copy.deepcopy(net).switch_to_deploy().eval()
    raw2=dep.forward_logits(A0,B0)
    print("full",count(net),count(dep),err(raw,raw2),err(net(A0,B0),dep(A0,B0)),int(((raw[0]>0)!=(raw2[0]>0)).sum()))
    print("swapfull",err(raw,net.forward_logits(B0,A0)))
```

```python
import copy
from model.casa_net import CASANet
torch.manual_seed(2333)
torch.set_num_threads(2)
P, Q = torch.randn(2,32,32,32),torch.randn(2,32,32,32)
@torch.no_grad()
def test(p,q):
    s = MidpointTARStage(.25).eval()
    o = copy.deepcopy(s)
    o.family = "via_o"
    e = copy.deepcopy(s)
    e.family = "e"
    y,D=s(p,q)
    def rel(x,ref=D):
        return ((x-ref).norm()/ref.norm()).item()
    print('o,e,scaled',rel(o(p,q)[1]),rel(e(p,q)[1]),rel(s(p,2*q)[1]),rel(s(p,2*q)[0],y))
    print('gain only',s(p,2*p)[1].abs().max().item())
    s.pt.k.zero_()
    print('no spatial', rel(s(p,q)[1]))
    m,mid,r,R=fields(p.double(),q.double(),s.scale.double(),"h")
    v=(R*(.25/(1+mink_inner(R,R)).sqrt()))
    midpt=m*(1-mink_inner(v,v)).sqrt()
    z=p.double().reshape(2,4,8,32,32)*.25
    print('recon',float((midpt[:,:,1:]-v[:,:,1:]-z).abs().max()))
test(P,Q)
net=CASANet(module="manifold",tar_variant="cg",prototype_pooling="lorentz").eval()
net.tar.stage2=MidpointTARStage(.25).eval()
with torch.no_grad():
    a,b=torch.randn(1,3,256,256),torch.randn(1,3,256,256)
    out=net.forward_logits(a,b)
    dep=copy.deepcopy(net).switch_to_deploy().eval()
    raw2=dep.forward_logits(a,b)
    print([tuple(x.shape) for x in out],max(float((x-y).abs().max()) for x,y in zip(out,raw2)))
```

## 附录 B　平行移动的独立量级实验

本实验只考察运输路径对向量合成能量的影响。它使用固定初始核、无内容权重，读出为合成向量的平方范数，和第 5 节逐通道的局部对比读出分开理解。设中心权重为 1/2、其余各为 1/16；展开时用单位常数核 $h=\mathbf1/3$ 和单位中心对比核 $b=(9e_4-\mathbf1)/\sqrt{72}$，$e_4$ 是从 0 起算的中心基向量，顺序按九宫格逐行排列。

用 CPU、PyTorch 2.9、seed 2333 构造 4,096 个独立 $3\times3$ 邻域，每点两时相、每组 8 维。令同一时相邻域内的特征为 $F_j=(\sqrt\rho\,B+\sqrt{1-\rho}\,\epsilon_j)/\sqrt8$，两时相分别采样，$B,\epsilon_j$ 为独立标准高斯。比较相同 $k_{\rm init}$ 下的能量读出。为检验非零分支的折叠，令 $\alpha=0.2,\beta=-0.1,k=k_{\rm init}-0.2h+0.1b$。

数值为 $\|S_H-S_{\rm control}\|_2/\|S_H\|_2$，以百分比表示。H-O 表示运输经原点，E 表示直接用欧氏半差并做相同归一化。表中 $\lambda$ 是提升坐标的倍率，不能直接当成真实特征的双曲半径。

| $\lambda$ | H 与 H-O，独立邻域 | H 与 H-O，$\rho=0.8$ | H 与 E，独立邻域 | H 与 E，$\rho=0.8$ |
|---:|---:|---:|---:|---:|
| 0.25 | 0.155% | 0.030% | 0.427% | 0.366% |
| 0.50 | 0.522% | 0.103% | 1.446% | 1.231% |
| 1.00 | 1.316% | 0.285% | 3.688% | 3.120% |
| 2.00 | 2.207% | 0.564% | 6.303% | 5.350% |

全部配置中，能量 $S$ 的展开与折叠最大绝对差为 FP64 $3.33\times10^{-16}$、FP32 $1.79\times10^{-7}$。FP32 运输后切向正交残差最大 $3.58\times10^{-7}$，平方范数保持误差最大 $3.28\times10^{-7}$。代码附后。

**对下一步的影响**　在 $\rho=0.8,\lambda=1$ 时，H 与 E 相差约 3.12%，直接运输与经原点运输只差 0.285%。即使 H 赢了 E，也可能主要来自单点提升或幅值压缩。光滑区域中各中点靠近，运输路径差趋小。应优先检查真实错误区域中两条路径带来的排序差，避免先投入整网长训。这些结果没有使用遥感标签，不能换算成 F1 改善。

脚本仅依赖 PyTorch。输出依次为浮点类型、邻域相关系数、提升倍率、H 与 H-O 的相对差百分比、H 与 E 的相对差百分比、能量折叠最大误差、切向正交最大残差、运输前后平方范数最大误差。

```python
import torch as t
t.set_num_threads(2)
def j(x,y):
    return x[...,:1]*y[...,:1]-(x[...,1:]*y[...,1:]).sum(-1,keepdim=True)
def pt(x,y,v):
    return v-j(y,v)/(1+j(x,y))*(x+y)
def energy(u):
    return -j(u,u)
def run(dtype, rho):
    t.manual_seed(2333)
    base=t.randn(4096,1,2,8,dtype=t.float64)
    noise=t.randn(4096,9,2,8,dtype=t.float64)
    f=((rho**.5*base+(1-rho)**.5*noise)/8**.5).to(dtype)
    w=t.full((9,1),1/16,dtype=dtype)
    w[4]=.5
    h=t.ones_like(w)/3
    d=-t.ones_like(w)
    d[4]=8
    d/=72**.5
    k=w-.2*h+.1*d
    def pool(tensor,weight):
        return (tensor*weight).sum(1)
    delta=f[:,:,1]-f[:,:,0]
    e=pool(delta/(4+delta.square().sum(-1,True)).sqrt(),w).square().sum(-1,True)
    for s in [.25,.5,1.,2.]:
        z=s*f
        a,b=t.cat(((1+z.square().sum(-1,True)).sqrt(),z),-1).unbind(2)
        m=(a+b)/j(a+b,a+b).sqrt()
        v=(b-a)/2
        r=v/(s*s+energy(v)).sqrt()
        p=m[:,4:5]
        o=t.zeros_like(p)
        o[...,0]=1
        x=pt(m,p,r)
        y=energy(pool(x,k)+.2*pool(x,h)-.1*pool(x,d))
        u=energy(pool(x,k+.2*h-.1*d))
        via=energy(pool(pt(o,p,pt(m,o,r)),w))
        rel=lambda val:float((u-val).norm()/u.norm()*100)
        print(dtype,rho,s,rel(via),rel(e),float((u-y).abs().max()),float(j(p,x).abs().max()),float((energy(x)-energy(r)).abs().max()))
for dtype in [t.float64,t.float32]:
    for rho in [0.,.8]:
        run(dtype,rho)
```
