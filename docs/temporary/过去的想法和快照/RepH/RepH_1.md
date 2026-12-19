# CASA-CD / RepH 下一轮研究：局部 Lorentz 几何回缩重参数化与双曲 TAR

> 基准：GitHub `YuqiWang-code/CASA-CD`，main 提交 `5cacf5337a14e3c1ae6bb3d2f76700248b7c9def`。
> 日期：2026-12-12。适用范围：`models_RepH/Code/` 独立探索线；仅 LEVIR-CD-256、SYSU-CD-256。
> 本文是最新实验审查、数学设计、仿真与工程实施任务书。用户已同意进入服务器真实训练，并允许将 TAR、必要时将解码器改为双曲版本；本文不表示已修改仓库、已启动训练或已获得新指标。新结构及其创新性仍待验证。

## 0. 决策摘要（先读）

**不要放弃双曲重参数化，但应该停止反复改造正权重 Lorentz 重心平均这一条路线。** 最新 CALE 并非全盘失败：学习型双时相双曲距离在 SYSU 和 LEVIR 上分别获得 +0.77、+3.87 个百分点的验证 macro AP 优势；尤其 LEVIR 的 micro AP 也改善约5.29个百分点。G2 的共同信息聚合没有延续这种优势。G3 只进行了静态核叠加测试，根本没有开展双曲多分支训练，所以本轮仍未回答真正的研究问题：相同双曲部署算子下，多分支训练能否带来精度或优化优势。

本轮建议更换核心算子，而不是换个名字继续正锥平均。提出候选 **LGR-Rep（Local Lorentz Geometric Retraction Re-parameterization，局部 Lorentz 几何回缩重参数化）**。其核心是：利用当前位置的完整 Lorentz 点定义局部切平面，在完整环境坐标中构造有符号邻域位移，然后通过解析几何回缩输出合法双曲点。不同分支可以学习共同信息、方向差异和边缘响应，所有静态权重严格合并；不要求所有权重非负，不需要把特征转回全局欧氏切空间做普通卷积。分支独立几何 RMS 作为第二步、仅训练期起作用的候选优化机制，冻结后仍折叠。

同时建立 **H-TAR（双曲时相融合）**：共享 MobileNetV2 输出后，每尺度共享通道投影并直接 Lift；在双曲中点处构造真实几何时相差，保留方向及距离信息，再由共同内容调制，输出双曲变化特征；随后接 LGR。首轮保留现有欧氏 DCR 解码器，在进入解码器前明确读出一次，以便归因。若真实训练证明值得继续，再单独验证全双曲隐空间解码器。不要一开始同时改 TAR、HRA、DCR、loss 和骨干。

主要路线：

```
R0：修复 CALE 遗留问题、复核原始证据
  ↓
S1–S5：新 LGR 数学与数值仿真 + 真实冻结特征小实验
  ↓
S6：H-TAR + LGR 整网接入 / 梯度与部署验收
  ↓
P1：LEVIR + SYSU 真实短训（双曲与欧氏匹配 factorial）
  ↓
P2：40K 独立种子正式训练（预先冻结候选与对照）
  ↓
P3（有条件）：全双曲隐空间 DCR；P4（有条件）：HRA 独立恢复
```

**核心验收不是“可以折叠”，而是**：合法性、真实多分支、相同部署函数族、训练收益、任务竞争力和实际轻量部署同时成立。不能承诺新机制一定成功，但这次解决的是之前结构的数学限制，并且直接进入真实任务的端到端学习，而非再进行无限轮固定特征平均。

---

## 1. 最新 CALE 实验审查与结论

### 1.1 已检查材料

- [本轮结论](https://github.com/YuqiWang-code/CASA-CD/blob/5cacf5337a14e3c1ae6bb3d2f76700248b7c9def/models_RepH/docs/temporary/ILSR/CALE_GroupRep_结论.md)
- [CALE_GroupRep 仿真目录](https://github.com/YuqiWang-code/CASA-CD/tree/5cacf5337a14e3c1ae6bb3d2f76700248b7c9def/models_RepH/Simulation/CALE_GroupRep)，重点读取 G1/G2/G3、geometry、metrics、check_core、R1/R2/G4 摘要与原始 G1/G2 CSV。
- [当前网络代码](https://github.com/YuqiWang-code/CASA-CD/tree/5cacf5337a14e3c1ae6bb3d2f76700248b7c9def/models_RepH/Code)，读取 `casa_net.py`、`mobilenet_v2.py`、`str_tar.py` 中的 cg 与 MultiScaleTAR、`str_dcr.py`、`manifold_context.py`、训练入口的关键参数及 README。
- 上一轮 CALE 设计文档、项目长期约束与用户提供的 RSML-3 环境说明作为执行背景。服务器实时进程、真实缓存内容、实际运行源码快照和全部远程脚本未直接取得，不能声称已验证服务器当前状态；后续须由本地执行代理核实。

### 1.2 R1：之前对双曲空间的否定有误

R1 重新计算发现旧 LR6-A 距离路径把双曲点按欧氏向量归一化，随后错误截断 acosh 输入，导致新复现的旧路径距离全并列。正确路径下，欧氏与双曲距离远没有此前报告中那样大的差距。背景漂移压倒变化信号的旧推断也不成立：以标签分组，S2/S4 真实变化差分幅值的逐图统计整体比未变化更高。

`r1_summary.txt` 以逐图中位数为口径：

| 数据集/尺度/划分 | 欧氏 AP | Lorentz AP | 欧氏 AUROC | Lorentz AUROC |
|---|---:|---:|---:|---:|
| SYSU S4 train | .856 | .892 | .977 | .983 |
| SYSU S4 val | .912 | .964 | .987 | .992 |
| SYSU S2 val | .433 | .393 | .883 | .878 |
| LEVIR S4 train | .631 | .572 | .965 | .955 |
| LEVIR S4 val | .500 | .500 | .968 | .960 |
| LEVIR S2 val | .063 | .062 | .773 | .757 |

R1 只有每库 train40/val16 图，不能据此建立统计等效性或整体优势。SYSU S4 中位数优势不等于逐图多数取胜；原汇总 S4 val 的最大 AP 方法计数 E6/C5/G2，其余并列或不适用。LEVIR S4 train/val 的报告正文与原汇总还不一致（正文有 .631/.573、.631/.5 等），应以统一复算后的原始表为准，区分中位数、宏平均以及空图处理。R1 修复不能自动否定历史 S13 所有结果，除非对应运行源码证实复用了同一个错误距离函数。全并列时非空图 AP 应等于正样本比例，不能把 AP=0 写成一般数学性质；原旧路径重现与历史 CSV 的异常 AP/AUROC 也未完全一一对应。

真实特征直接 Lift 的半径为 `asinh(||z||)`。S4 逐图半径中位约1.1–1.8，S2 约2.0–2.15。它不是空间坐标模长；旧 LR1/2 仿真中的 R 常表示 ||z||，不得将两者直接当作相同量。真实背景对局部对比的抑制是否存在仍需要在实际算子输入上验证，不应因纠正了旧统计就声称一切原点抑制机制均不存在。

### 1.3 G1：本轮真正值得保留的正结果

从 `g1_runs.csv` 重新按5种子求均值（验证集，%）：

| 组 | SYSU macro AP | SYSU micro AP | LEVIR macro AP | LEVIR micro AP |
|---|---:|---:|---:|---:|
| E-Fixed | 65.67 | 61.87 | 58.91 | 41.04 |
| H-Fixed | 65.76 | 63.43 | 53.94 | 32.10 |
| E-Learn | 73.39 | 79.48 | 88.72 | 89.06 |
| H-Learn | **74.16** | **80.10** | **92.59** | **94.35** |
| E-Learn-Scale | 73.86 | 79.80 | 83.38 | 82.24 |
| H-Learn-Scale | 74.12 | 80.31 | 92.84 | 94.61 |

H-Learn 对 E-Learn 的宏 AP 提升约0.77/3.87pp，报告记录均4/5种子为正。两组参数均20,641。学习型双曲相对 H-Fixed 的提升为8.41/38.66pp，学习型欧氏相对 E-Fixed 提升7.72/29.80pp。这些固定组与学习组还改变了投影参数、距离通道数和 head 输入，不是单一投影因素的干净消融。

真正应该重视的是：当两组都允许任务学习 W 时，H-Learn 在两个库上出现正向趋势。它支持开展真实任务下的双曲表示学习，而不支持“双曲必然更好”。本轮未做完整配对权重初始化，且 S4 8×8 的局部监督很粗，所以暂不宣称统计显著或整网精度优势。

### 1.4 G2：正权重共同信息聚合没有延续几何优势

从 `g2_runs.csv` 重新统计（%）：

| 组 | SYSU macro AP | SYSU micro AP | LEVIR macro AP | LEVIR micro AP |
|---|---:|---:|---:|---:|
| E-Pixel | 65.68 | 61.89 | 59.00 | 41.08 |
| H-Pixel | 65.76 | 63.44 | 53.88 | 32.08 |
| E-Group-Positive-Plain | 75.27 | 80.63 | 91.94 | 92.45 |
| E-Group-Free-Plain | 74.37 | 79.58 | 93.03 | 93.50 |
| H-Group-Plain | 73.34 | 78.93 | 91.96 | 93.85 |
| E-DW | 75.88 | 78.92 | 53.52 | 28.24 |

H-Group 对 E-Positive 的 macro 差值 SYSU −1.93pp（5/5种子欧氏更好）、LEVIR +0.02pp（接近持平）。LEVIR micro AP 双曲反而高1.40pp；SYSU micro AP 双曲低1.70pp。E-Free 在 LEVIR macro 高1.07pp，但 micro 低0.35pp。E-DW LEVIR 跨种子标准差约20.54pp，明显不稳定，不应用作“弱对照证明双曲好”。

**更关键的审查**：G2 的 Pixel 组没有学习 W，也只提供1个距离通道；Grouped 组有20,480个投影权重、8个距离通道和72个空间核权重。所以 G2 中所谓“空间聚合提升7–38pp”不是可归因的空间聚合收益。它主要混合了学习投影、分组距离和聚合。与 G1 的同容量学习型组作描述性对照：H-Group 相对 H-Learn macro 约 −0.82/−0.63pp，micro 约−1.17/−0.50pp；E-Positive 相对 E-Learn macro 约+1.88/+3.22pp。两套脚本的随机初始化规则不同，不能把这些描述性差值当作正式配对消融，但至少提示共同信息平均可能损害双曲变化线索。

### 1.5 G3/G4：本轮未真正完成双曲结构重参数化学习

`cale_g3_fold.py` 的实际实验是4张固定均匀支持模板 J1/J3/Jh/Jv，每组只采样4个正混合权重，未学习16个独立位置系数，也没有进行梯度训练。折叠误差2.22e−16（FP64）、1.19e−7（FP32）来自空间张量的普通卷积求和。时间坐标另外用于检查 q>0。未直接比较完整 Lorentz 分支点输出、融合归一化及训练后部署模型。输入每个位置空间范数被归一为1，使时间坐标基本恒定，不能代表真实半径变化。

因此：G3 支持核叠加恒等式，但不能称实际16→9重参数化模型已经训练成功，也不能由此否定它。G4 只是解析计数：对64维、8组（每组8空间+1时间），完整环境坐标每时相空间卷积应是9×72=648 MAC/位置（不是仅空间的576）；16个有效分支位置按专门实现是16×72=1,152，实际脚本把每个模板铺成3×3并调用卷积，真实训练算量并不等于理论稀疏计数。320→64 投影每时相20,480 MAC；双时相要乘2，另有 Lift、归一化、距离与预测头。不能把 W 前后的不同维度 DW 或 HRA 的 MAC 直接当作严格同口径比较。实际延迟/显存未测。

### 1.6 本轮总体判定

| 问题 | 证据状态 | 决策 |
|---|---|---|
| 双曲几何计算 | R1 修复后前向更可信 | 保留，补反向与边界检查 |
| 学习型双曲距离 | 有正向趋势 | 保留时相度量研究 |
| 正权重共同信息聚合 | 双曲没有一致优势 | 不作为新主线核心 |
| 原始 ILSR/BN/LC/LR | 多轮缺少任务收益 | 暂停堆叠变体 |
| 真正双曲多分支优化收益 | G3 未训练 | 尚未检验，不得宣称失败 |
| 真实端到端任务 | 本轮只有冻结特征 | 用户已授权真实训练，新轮执行 |

---

## 2. R0：本轮必须修正的源码问题

### 2.1 G1/G2 没有真正配对初始权重

`cale_g1_learn.py` 使用 `torch.manual_seed(seed*100+ARMS.index(name))`；`cale_g2_agg.py` 使用 `seed*131+ARMS.index(arm)`。同种子编号的数据顺序相同，但同容量组 W、head 初始权重不同。后续对共同层显式复制初始化 state_dict，分离 backbone、adapter、head、算子参数和数据 RNG；数据顺序、增强、batch 采样一致。不得仅依据相同 seed 字段宣称初始张量一致。完整张量逐项比较，记录初始输出差；跨几何输出不同属于机制差异，不要求强制完全相同，但共享层必须一致。

### 2.2 Scale 不是输入几何尺度

G1 `self.scale` 实际执行 `d *= softplus(s)`，是在距离计算后乘权重，不是 `Lift(sWf)` 的输入尺度。它可被后续线性 head 部分吸收，且初值 softplus(0)=0.693。不能将 H-Learn-Scale 的结果解释为曲率或半径学习。另设实验时先固定输入尺度及曲率−1；可学习前置尺度须以 H/E 匹配方式实施，区分尺度/曲率/温度，不同尺度不得仅对 H 单独调优。

### 2.3 距离反向在相同输入时存在 NaN 风险（已做独立小复现）

`core/geometry.py` 用 `torch.where(small, Taylor, 4*asinh(sqrt(h/2))^2)` 避免前向小距离奇异。但 regular 分支仍计算 sqrt(0)，自动微分可能出现 0×Inf。R2 只检查前向自距离，未检查反向。本次在当前会话 CPU PyTorch 2.10.0 上用该表达式的简化等价版本对同点反向，得到 `[nan,nan]`；将未选择的 regular 分支的 h 限制在正阈值后得到零梯度。这个小检查不是服务器全代码复现，但足以说明必须验收相同输入反向。

建议统一几何实现：

```python
# coordinates: last dim, unit curvature, spatial coordinates only
# actual production: geometry arithmetic FP32 or FP64; avoid autocast here
# h = (||za-zb||^2 - (ta-tb)^2)/2
# compute ta-tb = dot(za+zb, za-zb)/(ta+tb) to reduce cancellation
# assert substantial negative h, only small roundoff may be repaired
h = h.clamp_min(0.)
small = h < 1e-6
h_regular = h.clamp_min(1e-6)   # protect the inactive branch as well
regular = 4 * torch.asinh(torch.sqrt(h_regular / 2)).square()
taylor = 2*h - h.square()/3
result = torch.where(small, taylor, regular)
```

严谨性要求：绝对/相对容差按输入尺度定，不能把明显负 h 隐藏；测试随机、近邻、同点、全零、同方向大半径、FP32/FP64、梯度及二阶需要时另测。`distance()` 的 sqrt 对零距离不可微是数学事实，任务损失优先使用 d² 或稳定的 `cosh(d)-1`。对同点使用 d² 才能要求梯度0。`normalize()` 也要检查 t>0 和全部坐标有限；q>0 只说明在类时锥的两叶之一。G2 的 qa/qb clamp 不能掩盖非法点。对非负归一化核与单位未来点，理论 q≥1，故小到1e−10的 q 是异常而非正常输入。

### 2.4 G2 需要同容量无空间操作基线

新增 E-Learn-Identity、H-Learn-Identity：共享 W、8组、相同 head、仅中心权重为1（无邻域）。使用同一个脚本、同一初值与采样。空间聚合收益必须相对于这个对照。原 E-DW 创建了 W 却未使用，记录的23,409参数中20,480为无效 W；真正执行的 DW 是320通道，非576系数。要么改成 W 后的64通道DW并保持 head 输入匹配，要么明确作为不同容量外部对照并删去无效参数。所有训练参数需获得任务梯度；保留无梯度的只有明确冻结参数。若模型使用初始化零门控，不能要求第1步内部全部非零，但后续短训需验证。

### 2.5 缓存、标签和报告口径

G1 `build_cache()` 跳过存在的缓存而不检查来源；代码中 encoder `strict=False` 的返回值未断言。缓存必须携带 checkpoint 路径、对应运行源码、数据集/划分、实际样本数/样本名、特征位置、normalize/resize、dtype、标签口径；不要为了修复而删除原历史缓存。确认 S4 是320×8×8，S2 是32×32×32，确认 A/B/label 同名且来源互斥。对真实图先二值化 gray>=128，再池化 coverage；站点 coverage>0.5 的探针不应与全分辨率像素检测混同。检查少数变化图被 S4 下采样消失的比例。缓存 `names` 逐个与 list 文件核对，并记录实际数量（R1 小样本不是 G1/G2 全缓存样本数）。原 R1 远程脚本与缓存文件不在本次可读提交内，必须补相应实际执行源码和 manifest 后才可称复现完成。

`metrics.ap()` 把全正图也判 NaN；全正图 AP 按 sklearn 为1，AUROC 不适用。无正图 AP 单独标 NA，macro 明确只含有正样本图，micro AP 应包含所有背景和空图。`val_pos_images` 实际来自 micro 的 `n_images`，不是正图数。保留旧 CSV，不覆盖，输出新统计。独立 sklearn 交叉检查不能使用“没有安装 sklearn 就比较自己”的 PASS；旧 `AP ties self` 是常量0，没有证明并列处理正确。本地 R2 记录与服务器版本分开，不混称通过。所有验收脚本失败均非零退出，捕获 stderr，不能仅打印 FAIL 后继续训练。

### 2.6 初步核实与复算边界

本次已从最新 G1/G2 CSV 复算宏/微均值；未取得完整服务器运行快照、未访问 GPU、未重跑原始实验。下面新方案的数学关系、CPU 独立小验证和真实训练方案明确分开。R0 修复不是要求重新跑全部历史实验，优先运行关键控制与当前实际代码所用测试。

---

## 3. 为什么这次应改变重参数化的数学机制

过去 ILSR 的正权重 Lorentz 变换和重心归一化主要受到未来锥约束；LC 用空间反射引入差分但时间坐标的正和带来额外压缩；LR 消除单对原点依赖，却仍保留融合压缩且动态几何增加开销；CALE Group 的非负平均同时降低了真实差异和干扰，无法直接实现有符号局部高通或外推。

正权重重心非常适合共同信息提取，但变化检测还要求保留细边界、小目标和相邻区域之间的判别差异。仅仅增加正权重分支不能扩展部署函数族；同一正核叠加的参数化或许提高优化效率，但不保证几何本身更适合变化任务。真正的突破点是**在保证输出双曲点合法的前提下，允许有符号几何位移和外推**，从而不再依赖正权重类时锥求和。然后再用真正有重叠自由度的训练多分支优化这一算子。

相关数学思想来自 Riemannian 局部切空间、回缩和双曲卷积，并非凭空宣称首创。建议论文定位为“针对变化检测的局部 Lorentz 几何更新及可折叠多分支参数化”，不是声称发明切空间、回缩、反射或 Lorentz 投影。

## 4. 新核心模块 LGR：局部 Lorentz 几何回缩

### 4.1 记号与几何约束

统一采用 $J=\operatorname{diag}(1,-I)$，$\langle X,Y\rangle_J=X^T JY$，单位负曲率 Lorentz 空间 $\mathbb H^d=\{X:\langle X,X\rangle_J=1,t_X>0\}$，原点 $O=(1,0,\ldots,0)$。切空间 $T_X\mathbb H^d=\{V:\langle X,V\rangle_J=0\}$，其正定内积为 $-\langle V,W\rangle_J$，范数 $\|V\|_X=\sqrt{-\langle V,V\rangle_J}$。所有输入与分支输出必须是完整时间+空间坐标。采用乘积空间 $(\mathbb H^8)^8$（64空间维，8个时间维）；每组独立几何约束，不是单一64维 Lorentz 空间。

### 4.2 局部切投影与解析回缩（关键）

对于任意环境向量 S，定义：

$$P_X(S)=S-\langle X,S\rangle_J X.$$

有 $\langle X,P_X(S)\rangle_J=0$。S 可以是有符号线性组合，不要求 S 在未来锥；它只是用于构造几何切向量的环境向量，不应当被称为双曲点。

定义几何回缩：

$$\boxed{\mathcal R_X(V)=\sqrt{1+\|V\|_X^2}\,X+V},\qquad V\in T_X\mathbb H^d.$$

合法性：$\langle \mathcal R_X(V),\mathcal R_X(V)\rangle_J=(1+\|V\|_X^2)-\|V\|_X^2=1$，且在将 X 送到 O 的 Lorentz 等距参考系中时间坐标为正平方根，因此在未来叶。$\mathcal R_X(0)=X$，零处导数为恒等；是一个合法回缩，**不是通常以原范数为长度的指数映射**。若 $V=r u$，$d_L(X,\mathcal R_X(V))=\operatorname{asinh}(r)$，即沿同一测地线、以不同径向参数前进。

它的逆坐标为 $P_X(Y)$：对任意 $Y\in\mathbb H^d$，记 $c=\langle X,Y\rangle_J=\cosh d$，则 $P_X(Y)=Y-cX$，范数为 $\sinh d$，有 $\mathcal R_X(P_X(Y))=Y$。同时 $P_X(\mathcal R_X(V))=V$。这样不用每次 Log、Exp 或反复全局 Lift。

### 4.3 有符号几何更新的数学性质

对于单邻点 Y、系数 k，

$$Y'=\mathcal R_X(kP_X(Y)),\qquad d_L(X,Y')=\operatorname{asinh}(|k|\sinh d_L(X,Y)).$$

- k=0：保持中心点 X。
- k=1：精确到达 Y。
- k=−1：关于 X 的测地对称点 $2\langle X,Y\rangle_JX-Y$，仍在双曲空间。
- |k|>1：对非相同点产生严格大于原距离的局部位移（外推），不受旧正权重重心的同类收缩限制。
- 共同施加任意保时向 Lorentz 等距 L 时，$P_{LX}(LS)=LP_X(S)$，$\mathcal R_{LX}(LV)=L\mathcal R_X(V)$；标量核不变时，局部算子等变。这是单算子几何性质，不意味着包含固定坐标读出和 gate 的整网具有完整 Lorentz 等变性。

不意味着任意噪声不会被放大、不意味着任意输出点之间距离都被扩大，也不意味着双曲几何必然提高 F1。重要区别是现在可以学习有符号局部更新，不再被迫只做凸平均。

当 $X=\operatorname{Lift}(\epsilon x)$、$Y_\delta=\operatorname{Lift}(\epsilon y_\delta)$，$\epsilon\to0$ 时，空间输出的一阶近似为 $\epsilon[x+\sum k_\delta(y_\delta-x)]$。这给出几何对应的欧氏极限，也是必须实现的公平对照。

### 4.4 完整局部算子

对位置 p 和邻域偏移集合 $\Omega_8=\{-1,0,1\}^2\setminus\{(0,0)\}$，每组学习实数核 $k_\delta\in\mathbb R$：

$$V_p=\sum_{\delta\in\Omega_8}k_\delta P_{X_p}(X_{p+\delta}),\qquad Y_p=\mathcal R_{X_p}(V_p).$$

由于投影对 S 是线性的：

$$V_p=P_{X_p}\big(\sum_\delta k_\delta X_{p+\delta}\big).$$

为了数值稳定，也可先使用零和差分核 $\tilde k$：$\tilde k_\delta=k_\delta$（非中心），$\tilde k_0=-\sum_{\delta\ne0}k_\delta$。此时 $S_p=\sum_\delta \tilde k_\delta X_{p+\delta}$，$P_{X_p}(S_p)$ 与上述表达式相同，因 $P_X(X)=0$。零和核能消除恒定区域的环境坐标和，减轻部分大值相减。使用 replicate padding，常量区域任何权重都恒等输出。

注意：不能把中心1×1核当成新的学习分支，因为 $P_{X_p}(X_p)=0$，它没有功能梯度。中心点由回缩中的 X_p 作为固定恒等路径保留。此前一些设计的恒等分支或零系数分支看似增加参数，实则不增加有效自由度；这次主动排除。

### 4.5 训练多分支结构（真正重叠，而非不同位置分工）

每组四条独立学习分支：

| 分支 | 支持 | 参数 | 待验证机制 |
|---|---|---:|---|
| Main | 3×3去中心的8邻域 | 8 | 完整局部上下文、一般有符号更新 |
| H | 左右两个邻点 | 2 | 水平方向的平滑/差异响应 |
| V | 上下两个邻点 | 2 | 垂直方向的平滑/差异响应 |
| Diag | 四个对角邻点 | 4 | 斜向结构、小区域的对角关联 |
| Center | X_p（回缩基点） | 0 | 恒定/无变化位置的保留 |

Main 与其余三分支在有效核位置上完全重叠，每个偏移由两条独立支路共同学习。不存在“只有中心重复”的问题。不要强制某分支权重为负来制造对比；其初始化与学习结果、方向响应分别诊断，真正能提取何种信息由训练数据决定。每组16个训练参数折叠为8个自由系数；8组128→64。若保存完整3×3核，部署存储72个系数（中心由其余8个确定），自由度仍64。展开与部署参数比：自由度口径2×，实际核存储口径约1.78×。整网比例另算，不把模块倍数当成整网倍数。

图示：

```mermaid
flowchart TD
 X[完整 Lorentz 特征 X] --> M[八邻域主分支]
 X --> H[水平分支]
 X --> V[垂直分支]
 X --> D[对角分支]
 M --> G[以 X 为基点的局部切投影]
 H --> G
 V --> G
 D --> G
 G --> U[各分支局部几何位移]
 U --> F[同一切空间的位移融合]
 F --> R[解析回缩 R_X]
 R --> Y[合法双曲点 Y]
 X --> R
```

若要求训练图每一分支显式输出双曲点，则对 $V_b=P_X(S_b)$ 构造 $Y_b=\mathcal R_X(V_b)$，融合 $Y=\mathcal R_X(\sum_b P_X(Y_b))$。因为 $P_X(Y_b)=V_b$，与直接融合切位移完全等价。第一阶段数值仿真必须显式验证这条点值分支路径；实际训练默认计算局部切位移（避免无意义的回缩再投影）。**诚实命名：这是基于输入相关切空间和解析回缩的内在几何运算，不是始终只在流形点集合上做加法的坐标无关群运算。** 它不使用全局原点 Log→普通卷积→Exp 的旧 LRepExpand 方案。若论文要求“每个分支都输出流形点”，须说明显式点值定义与等价高效实现；绝不能将未计算的回缩当作额外训练非线性或新增信息。

### 4.6 严格折叠推导

设 $V_b=P_X(S_b)$，$S_b=\sum_\delta k_{b,\delta}X_{p+\delta}$，分支之外的偏移系数为0。则

$$\begin{aligned}Y&=\mathcal R_X(\sum_b V_b)\\&=\mathcal R_X(P_X(\sum_bS_b))\\&=\mathcal R_X\Big(P_X(\sum_\delta(\sum_bk_{b,\delta})X_{p+\delta})\Big).\end{aligned}$$

所以 $\boxed{k^{\rm deploy}_\delta=\sum_b k_{b,\delta}}$。中心系数按零和约束构造，训练与部署共享同一投影和回缩。训练时可以显式四支卷积；部署时每组只需一个3×3共享空间核、一次局部投影、一次回缩。静态折叠不会删除几何运算，部署不是普通 Conv2d。

相比以前 $N_L(\sum L_iX)$ 的正锥折叠，新结构允许 S 是任意有符号环境向量，输出合法性来自切投影与回缩，而非权重非负。它是本轮核心数学差异。部署函数族与 H-Plain 完全相同（直接学习8个实数）。不能以相同参数的显式前向与在线核叠加比较来证明训练收益；梯度数学上也一致。独立学习单分支才能检验参数化效益。

### 4.7 可能的真正训练增益：分支独立几何 RMS（LGR-RMSRep）

仅增加重叠参数的增益可能仍很小：若 $k=k_1+k_2$，相同 lr 的 SGD 对同位置有效步长近似加倍，Adam 及实际数据则更复杂。不应将这种学习率效应当成新几何信息。先比较纯 LGR-Rep 与 LGR-Plain，再按预先安排验证训练期分支独立几何 RMS。它与 ILSR-BN 不同，不对各分支输出重复执行可能抵消的等距中心化，而对**同一局部基点下的有符号几何位移幅值**进行统计调节。

对每组每支计算 $e_{b,g}=\operatorname{mean}_{n,p}\|V_{b,g,p}\|_{X_{g,p}}^2$，使用 batch 与空间位置统计，禁止混入另一个组的时间坐标。训练：

$$\widehat V_{b,g}=\alpha_{b,g}\,V_{b,g},\quad \alpha_{b,g}=\gamma_{b,g}(1+e_{b,g}/\tau^2)^{-1/2}.$$

其中 $\tau=1$ 为首轮共同固定尺度（若预诊断幅值不合适，在验证前确定并记录），$\gamma$ 初值1，可用 softplus 参数化正标量；训练统计可微，EMA 缓冲区 detach，momentum 0.1。采用带1的稳定形式，避免零位移时被普通 RMS 除以极小数放大。每个分支在当前 batch 根据自身局部几何响应自动调节幅值，预期减少强响应分支垄断、保护其他分支梯度；该机制是否有效需要验证。

Eval 时冻结 $\bar e$，$\bar\alpha=\gamma(1+\bar e/\tau^2)^{-1/2}$，于是

$$k^{\rm deploy}_{g,\delta}=\sum_b\bar\alpha_{b,g}k_{b,g,\delta}.$$

所有统计、gamma、分支系数可删除；仍使用原有相同部署函数族。每组20个训练系数（16+4 gain），部署8个自由系数/9个存储系数。单分支 RMS 组同样拥有统计和 gain，欧氏 Rep-RMS 使用同样公式、对应欧氏局部位移范数。训练动态统计与 eval 固定统计不会普遍相等；折叠比较只能以冻结统计后的 eval 对 deploy，不能要求 train 与 deploy 逐位一致。配对纯 Rep 的初始核必须精确一致；RMS 组先在固定训练样本上校准 running 统计，设置 gain 使 eval 初始有效尺度为1，并分别报告首次 train 与 eval 输出差。不能通过测试集校准。BN/RMS 的优势必须分别对同族 Plain-RMS、Rep-NoRMS、Rep-Frozen（冻结同一初始统计）比较，不能把正向结果全部归因于重参数化。

### 4.8 高效、稳定的生产实现

显式计算 $P_X(S)$ 后用 $-\langle V,V\rangle_J$ 可能在大半径时发生消减。推荐用 X 相关的 canonical Boost，仅取局部空间位移（O(d)，不是稠密矩阵，也不是固定全局切空间卷积）。设 $X=(t,z)$，S=(s,w)，$c=z^T w$，则

$$u=[B_X S]_z=w+z(c/(1+t)-s).$$

$B_X$ 将 X 送至 O；$B_XP_X(S)=(0,u)$。令 $Y_0=(\sqrt{1+\|u\|^2},u)$，$Y=B_X^{-1}Y_0$，即与 $\mathcal R_X(P_X(S))$ 完全等价。逆 Boost 空间：$z_Y=u+z[(z^Tu)/(1+t)+\sqrt{1+\|u\|^2}]$；时间：$t_Y=t\sqrt{1+\|u\|^2}+z^Tu$。分支 RMS 可直接用 u² 求和，避免负的范数平方。前向 `FP32` 内部几何优先，参考 `FP64`，在用户允许混精前不启用 AMP；如果半径失控，优先定位初始化/投影尺度和系数，再考虑所有组共享的可解释限制。若增加共享位移限幅，必须在融合之后、回缩之前进行且所有相关对照共享，不允许 per-branch 动态截断破坏折叠。记录触发率、未裁剪值及任务影响，不默认使用。

### 4.9 本会话独立小型数学验证（不是正式仿真）

当前环境 CPU Torch 2.10.0、FP64，随机64个中心、每个8个8维邻点、4组随机有符号核（简化原理验证，不是实际空间卷积实现）：显式切位移融合 vs 静态核合并输出最大差1.07e−14；各支回缩为点后重新投影再融合差3.20e−14；输出双曲约束残差5.68e−14；单邻点 k=1 恢复邻点误差1.33e−14。说明候选公式的简单数值实例成立，不证明高半径 FP32、训练梯度或真实精度，更不能替代后续 S1–S6。

---

## 5. 双曲 TAR：在变化形成之前进入双曲空间

### 5.1 现有网络与改动边界

当前 `CASANet._decode`：共享 MobileNetV2 -> features[1:] -> `MultiScaleTAR` -> context -> DCR -> 共享64→1 head。256输入下实际骨干四级：24×64×64、32×32×32、96×16×16、320×8×8。当前 cg TAR 的 content 为 concat 1×1+BN+SiLU；差分由局部对比归一化后正负差两路形成；gate 调制 content 并加 delta，再经局部块。cg 的粗到细差分传播只影响返回的 difference stream/辅助边缘/context，不直接改写已生成的 fused list。`ManifoldContext` 仍接受普通64通道 tar 与 difference，在内部重新投影/Lift 和聚合；它不是通用 Lorentz 点输入模块。DCR 三级上采样+concat/sum/diff 融合+局部块，最后 refine，四级预测。

本轮新增 H-TAR，而非把现有欧氏 TAR 的 Conv/BN/SiLU 直接套在完整 Lorentz 坐标上；保留旧实现和历史 `reparam_mode` 行为。主要研究不依赖 HRA，第一轮新旧组统一 `module=none`；保留真实历史 HRA 作为外部参考，最后另行恢复。

### 5.2 双时相共享投影与 Lift

每尺度 i：$A_i=W_iF_{Ai}$、$B_i=W_iF_{Bi}$，共享1×1无 bias 或统一有 bias（首选无 bias，和 CALE 一致），输出64空间维。四个 W 参数总计 (24+32+96+320)×64=30,208。分成8组，每组8空间维，所有 E/H 对照共享 W 初值、group shape 和投影预算。采用 $s_0=1/\sqrt8$ 的固定前置尺度作为首轮候选，须在训练集 feature/gradient 范围检查后冻结；若原生输出本已较小，可使用预先定义的统一尺度方案，不能只给 H 调参。两时相共享同一尺度。Lift 为 $L(z)=(\sqrt{1+\|z\|^2},z)$。

```
A/B [B,C_i,H_i,W_i]
  -> shared W_i [B,64,H_i,W_i]
  -> [B,8,8,H_i,W_i]
  -> lift each group [B,8,9,H_i,W_i]
```

完整 Lorentz 隐空间从此开始。骨干和初次适配是欧氏；不把整网称为从输入 RGB 到 logits 全双曲。几何中间层不重复 Lift/Log 来冒充双曲计算。

### 5.3 使用真实局部时相几何差，而非先做普通绝对差再 Lift

对任意一组双曲点 X_A、X_B：

$$M=N_L(X_A+X_B),\qquad C=\tfrac12(X_B-X_A).$$

M 是两点等权 Lorentz 归一化中点（也是双曲测地中点）。$\langle M,C\rangle_J=0$，所以 C 正好属于中点切空间，且 $\|C\|_M=\sinh(d_L(X_A,X_B)/2)$。用 canonical Boost 将 M 送到 O，$B_MC=(0,v)$。它等价于沿 M→O 测地路径的这组切向量等距搬运；即使不把该性质作为论证，也可直接验证 $\|v\|=\|C\|_M$。

交换 A/B 时 M 不变，v 变号。二值变化检测首轮使用 $a=|v|$（逐通道绝对值，在选定学习特征坐标系中定义），使输出交换对称。由此构造双曲差分点：

$$D=\mathcal R_O((0,a))=L(a),\qquad d_L(O,D)=d_L(X_A,X_B)/2.$$

这里绝对值是任务所需的坐标依赖偶函数，不是完整 Lorentz 等变运算；明确披露。相比原始 LC 的全局原点反射，半径不受共同全局参考位置额外抑制。与此前 LR 的区别：这里直接利用两个时相的真实几何差，不是先形成欧氏 D 再对其邻域局部参考；之后 LGR 对已形成的双曲变化点处理有符号空间关系。D 保留方向分量的幅度和距离，并非仅一个距离标量。相同输入时 D=O，距离为0。绝对值的零点子梯度使用 PyTorch 默认0，不强求所有参数在相同输入上非零梯度。

### 5.4 H-TAR 的内容调制（第一版）

原 TAR 的重要职责是内容与变化融合。第一版保留共同内容 M 和变化 D 两条几何路径，但不把背景直接加回变化流。每组用小型共享时相 gate（每尺度每组一组权重）读取 `[spatial(M), a, ||a||²]`，共17维，计算 $g=1+\sigma(w^T[\cdot]+b)$，初始 w=b=0 得 g=1.5。gate 仅为实值控制量，不能被当作可折叠静态核。输出：

$$T=\mathcal R_O((0,g a))=L(g a).$$

中点内容通过 gate 影响变化幅度；T 仍在双曲空间且 A=B 时回到 O。恒等 gate（g=1.5）用于归因。四级 gate 参数8×(17+1)×4=576；如实际改用更简单的 group scalar gate，须对所有对应组一致更改并记录。主流 T 接 LGR，原始 D 可作为诊断；不额外拼接 D 或引入新 loss。这样不会重复之前 G2 的“先平均两个时相/或先欧氏差分，然后度量”的问题。当前设计并非 cg TAR 的逐算子同构实现：内容只通过 gate 进入，可能丢失外观语义；必须和同拓扑 E-TAR 及原 cg TAR 公平比较，不能把替换的全部收益归因于双曲。

若第一版失败且真实诊断表明内容丢失，唯一预定备选为 `T_content=N_L((1-λ)M+λD)`（λ由相同 gate 得到并约束在0~1），E 对照做相同算术融合；这一备选会使 A=B 时 T 通常非 O，因此只要求 D=O，并验证是否重新产生背景误检。不与第一版同时堆叠，不在测试集选择。首轮不引入额外曝光归一化；真实干扰若表明需要，可在 E/H 共享的投影输入做一致的局部归一化对照。

### 5.5 与现有 TAR 的公平对应

E-TAR 使用相同 W、相同分组、$M_E=(A+B)/2$，$a_E=|(B-A)/2|$，相同 gate 维度和初始权重，$T_E=g a_E$。这样几何差异在时相差构建、局部算子上，而不是容量。E-LGR 对应 $Y=X+\sum k_\delta(X_{p+\delta}-X)$，纯 Rep 与 RMS 亦同。新 H-TAR 的变化半径与 d 的关系是数学性质，不是数据证明；真实 A/B 幅值关系是否适合仍由训练验证。

### 5.6 接 LGR 与 decoder

```
RGB A/B -> shared MobileNetV2
              | 4 scales 24/32/96/320
              v
       shared 1x1 projection / 8 groups / Lift
              | A_i,B_i are Lorentz points
              v
       H-TAR: geodesic midpoint M + temporal displacement D
              | content-conditioned T_i (Lorentz)
              v
       LGR-Plain or LGR-Rep (4 branches during training)
              | U1,U2,U3,U4 each [B,8,9,H_i,W_i]
              v
       spatial readout -> [B,64,H_i,W_i]  [only at decoder boundary]
              v
       identical existing DCR + shared 1x1 prediction head
              v
       4 logits -> full-resolution sigmoid / BCE+Dice
```

首轮 spatial readout 保留回缩空间坐标，避免再次把真实几何差转换成单一距离通道；H/E 读出维度一致。Log_O 读出作为预注册诊断，不与 spatial 同时拼接，不能在看测试后挑选。E-DCR 使用原 `reparam` 结构，所有新组相同。如果想研究整体 H 潜空间，按第6节单独验证。初始 HRA 不参与，不能直接向既有 context 传72通道或5D张量。

---

## 6. 可选：进一步把 DCR 隐空间改为双曲版本

用户允许解码器也双曲化，但研究归因优先于一次性全改。只有 H-TAR/LGR 在真实训练至少具有竞争力或明确验证收益时，进入本阶段；如果混合结构表现不佳，先用定位实验确认读出边界是否损伤信息，再决定是否值得做一个小型 H-DCR 定位对照，不能默认全双曲会更强。

设计 `HyperbolicDCRDecoder`：输入四级同一乘积空间表示。粗尺度 d4=t4；将 d4 上采样到 t3 尺度。对完整坐标执行双线性插值（各权重非负、和为1）再逐组 Lorentz 归一化，合法性来自正锥；注意这是归一化环境重心插值，不是精确 Riemannian Fréchet 均值。禁止直接插值后把未归一化坐标当作单位点。尺度融合首选 $N_L(\lambda t_i+(1-\lambda)u_{i+1})$，λ 为每组可学习 sigmoid 标量（初值0.5），保留细尺度与粗尺度；之后接同一 LGR-Plain/Rep，最后 refine。若融合出现过度平均问题，再验证锚定细尺度的有符号几何更新 $\mathcal R_{t_i}(\alpha P_{t_i}(u_{i+1}))$，这是已有 LGR 原理的延伸，不增加第二套几何核心。两种 fusion 分开比较。对纯 E 匹配解码器，使用对应双线性、欧氏加权融合和有符号局部算子，参数预算一致。

预测头仍需生成欧氏 logits，最后一次 spatial 或预定义 Log_O 读出接相同64→1 head；四级深监督保留。这是“从骨干适配后至预测头前的双曲隐空间”，不是所有张量都必须是流形点。若要使用 Lorentz 超平面分类头，属于独立输出度量研究，本轮不引入。旧 HRA 的 Q/K/V、位置与级别通路依赖普通特征，H-DCR 阶段不要混入；以后可以在 Lorentz 空间中重做 HRA，保留完整 Q、仅压缩 KV 的原目标，并独立对照。

---

## 7. 仿真实验设计：先证明新机制，不再重复之前的大规模合成循环

建议 `models_RepH/Simulation/LGR_HyperTAR/`，所有 MATLAB 数值与 PyTorch 学习代码分开。先完成 S1/S2 数学验收与真实任务风险定位，随后可以直接服务器短训，不要求用合成任务取得压倒性精度才进入真实数据。新方案解决的问题是端到端几何学习与有符号局部更新；过度依赖 S4 固定探针可能再次误判。以下仿真用于发现数学错误和机制失活，不能替代真实任务。

### S1. 数学合法性、局部外推与等变性（MATLAB + PyTorch）

- 随机 Lorentz 点：d=2/8/16/32，空间半径分别按测地半径 r=0/0.1/0.5/1/2/3 生成 $z=\sinh(r)u$；另设 r=4/6 高半径压力组，明确不同于 ||z||。
- 逐对验证 $P_X$ 切性、$R_X$ 输出 q=1 且未来、$P_X(R_X(V))=V$、$R_X(P_X(Y))=Y$，验证同点、k=0/±1、k=±2、r=0/小距离；记录距离等式误差。
- 共同 Boost/Rotation 前后输出等变与局部位移范数不变；高半径时分开报告数值误差；验证 E 对照的局部极限。
- 错误负控制：不投影直接将有符号 S 归一化、直接把 S 当双曲点、不同支使用不同局部基点却共用折叠核、每支非线性裁剪后直接合并，预期非法或不等价。
- 检查 temporal 中点切性、差分半径 d/2、A/B 交换不变、A=B 时 D/T=O；同时验证 Boost 闭式与显式矩阵等价。

### S2. 真正多分支与实际部署折叠（MATLAB / PyTorch 双实现）

随机空间特征图使用维度 d=2/8/16，G=1/8，8/16/32/64尺寸，随机半径、signed 核、正负互相抵消、恒定区域、非恒定区域、纯恒等、边界、连续两层。三条独立路径：显式分支点回缩→投影→融合；显式分支局部切向量融合；静态卷积+共享几何。对完整 (t,z) 输出，而不是只比较卷积的空间部分。随机/训练后的 RMS 运行统计与 gain 均改变，再 eval 后真正创建单核 deploy 实例。FP64 目标常规1e−10以内；FP32 与既有 strict_fp32_fold_v1 对齐，整网首级输出最大差≤2e−4，另报告四级 logits/prob 差和二值差；高半径压力组不掩盖失败。FP64、FP32、CUDA CPU 分别记录。

检查初始核与输出匹配：每个有效位置 Main 与对应的 H/V/Diag 将预定目标核各分一半，例如全部非中心 k=0.025（中心近恒等），E/H 同时采用这一初始有效系数。随机符号目标核也做独立匹配测试。非零初始分支权重使任务梯度可检查；中心恒等只保留基点而无冗余参数。不要通过零 gamma 把整个新块初始完全屏蔽后声称所有支路已训练。检查梯度 FD、torch.gradcheck，RMS 的训练梯度与 eval 梯度分别验证；真实 batch BCE+Dice 对所有有效参数和 encoder 的梯度检查。跨独立分支输入的梯度与已折叠同参数路径一致（RMS 动态统计时必须保留其依赖，不能静态冻结来比较 train）。

### S3. 合成机制：方向、低通、高通、噪声与小目标

构造常量背景、水平/垂直/斜向阶跃、细线、2×2/4×4小目标和孤立噪声；分别在空间幅值固定、真实测地距离固定、共同 Boost 条件下构造。比较旧 H-Group-Positive、E signed 更新、H-LGR signed 更新，先使用明确的手工核：全正平滑、小负外推、水平/垂直方向核、对角核。记录中心位移范数、边界两侧距离、区域内一致性、弱变化与孤立干扰响应。纯局部外推也会增强噪声，不能以半径增大直接判成功。分支信息作用只在响应及任务消融一致时成立。所有结果需报告而非挑图。

### S4. 学习型对照：只验证可学习与优化收益

两任务：已知同函数族教师核恢复（H/E 各自教师，不跨族比较绝对损失）；独立构造的空间变化检测（数据中真实弱变化在可学习区间，训练/val/test 独立，伪变化真实注入，正控制可学，固定0.5阈值及连续AP分别报告）。不要再使用超出共享核表达能力的任意跨通道回归目标。8维/8组先小规模，5配对种子，600步初始预算，在 val 相同预算选 lr；比较 H-Plain/Rep、E-Plain/Rep、需要时四个 RMS 对照。初始 W/head 完全相同；对纯 Rep 的直接学习额外做匹配的学习率/有效更新幅度对照，判断收益是否只是重复参数导致有效步长变化。记录核变化量、梯度/有效更新、训练与 val 曲线、逐种子差。若仿真没有正向收益但数学与梯度均通过，允许进入小规模真实端到端训练验证一次，不据此否定真实任务。

### S5. 真实冻结特征定位（不是最终闸门）

使用现有 Run7 CTRL 的已核实冻结 encoder 或相同预训练 encoder，分别提取 S1/S2/S3/S4；每库用独立 train/val，样本名单固定且覆盖空图、弱/小变化和典型真实变化。验证在 H-TAR 学习前后真实半径、径向/正交差异、真实距离 d² 与 v 幅值、背景分布、LGR signed 权重与响应、弱变化召回、伪变化/边界指标。若不存在原始背景抑制则不再将“消除背景半径”当创新动机。与 G1/G2 区别：共享 W 和 head，保留双时相输入，空间模块与时相融合顺序完全与真实网络一致；H/E 两者都可学习。对齐样本、尺度、标签、空图与指标。小规模 600–1500步，2种子，优先 S2/S3，并可同时诊断 S4。真实训练可以在 S5 未形成明显优势但数学、数值、梯度均通过时进行；它只用于排查输入及机制错误，不做新一轮无休止探针。

### S6. 整网工程验收

- 在本地 CPU 用小分辨率做完整 forward/backward，GPU 用256×256真实 batch 做300–500步短训，所有核心实验组均跑；记录 loss、预测前景比例、几何半径与每组分支任务梯度；真实输入同图交换、重复图、空图、边缘与插值。
- 确保四级输出顺序64/32/16/8对应原 DCR；返回 logits/probs API、guide/aux 缺省处理正确；所有参数参与路径；几何运算不出现非有限和大幅漂移。
- 真正部署转换前 `deepcopy(model).eval()`；先独立校验模块再整网。部署实例不保留训练分支、RMS 统计、gamma 或在线组装；序列化并从部署构造器重新加载，比较 logits/prob 与 binary。不能仅使用原模型的 folded() 在同一个前向路径重复调用。
- 禁止人为扩大折叠容差、测试集阈值调优或把零响应当作折叠成功。比较随机及真实输入、训练后 checkpoint，不只初始化；随机核非恒等时输出必须实质变化。验证 profiler 计入几何操作的遗漏，并报告边界。

### 7.1 可直接启动的 MATLAB 原理检查草案

以下脚本仅为 S1/S2 小型原理草案，完整空间邻域、RMS、dtype、负控制、反向与任务实验须按上文实现。不要把本脚本草案等同于全部 S1–S6 已完成。

```matlab
% lgr_smoke.m (MATLAB R2022a; column vector convention)
clear; rng(2333); d=8; N=64;
J=diag([1,-ones(1,d)]);
max_fold=0; max_point=0; max_q=0; max_inv=0; max_dist=0;
for n=1:N
    x=lift(randn(d,1)*0.5);
    ys=zeros(d+1,8);
    for j=1:8, ys(:,j)=lift(randn(d,1)*0.5); end
    ks=randn(4,8)*0.1; % replace with real support masks in LC tests
    S=zeros(d+1,1); Sv=zeros(d+1,1);
    for b=1:4
        vb=proj(x,ys*ks(b,:)',J);
        S=S+vb;
        yb=ret(x,vb,J);
        Sv=Sv+proj(x,yb,J);
    end
    y=ret(x,S,J);
    yf=ret(x,proj(x,ys*sum(ks,1)',J),J);
    yp=ret(x,Sv,J);
    max_fold=max(max_fold,max(abs(y-yf)));
    max_point=max(max_point,max(abs(y-yp)));
    max_q=max(max_q,abs(y'*J*y-1)); assert(y(1)>0);
    v=proj(x,ys(:,1),J);
    max_inv=max(max_inv,max(abs(ret(x,v,J)-ys(:,1))));
    dd=acosh(max(1,x'*J*ys(:,1)));
    for k=[-2 -1 0 1 2]
        yy=ret(x,k*v,J);
        d1=acosh(max(1,x'*J*yy));
        max_dist=max(max_dist,abs(d1-asinh(abs(k)*sinh(dd))));
    end
end
fprintf('fold %.3e point %.3e q %.3e inverse %.3e distance %.3e\n', ...
 max_fold,max_point,max_q,max_inv,max_dist);
assert(max_fold<1e-10 && max_point<1e-10 && max_q<1e-10);
assert(max_inv<1e-10 && max_dist<1e-7);
function X=lift(z), X=[sqrt(1+sum(z.^2));z]; end
function v=proj(x,s,J), v=s-(x'*J*s)*x; end
function y=ret(x,v,J)
    n2=-v'*J*v;
    assert(n2>=-1e-10 && abs(x'*J*v)<1e-10);
    y=sqrt(1+max(n2,0))*x+v;
end
```

其中 k=0 时 acosh 受浮点精度影响的距离误差可能为1e−8量级，正式实验用稳定公式及单独自距离验收；上述草案只提供实现起点。所有进一步代码优先实际 PyTorch 自动微分，不再手写整网梯度。

---

## 8. `models_RepH/Code/` 的工程改造任务书

本节是给本地执行代理的具体实现要求。**不要重写整个项目，不要直接修改正在运行的 `models/`，不覆盖 LRepOpt、LRepExpand、ILSR、CALE 的历史代码与指标。** 按本次实验独立分支开发，复用现有 data pipeline、共享骨干、解码器、训练入口与 collector。新结构使用明确名称，不将旧 `lrepopt` 或 `lrep_expand` 静默改成 LGR。若本地最新源码比基准提交更新，先进行差异核对；实际训练以新轮 source_code.tar.gz 和 manifest 为准。

### 8.1 文件级改动

| 文件 | 动作 | 职责 |
|---|---|---|
| `Code/model/layers/lgr_geometry.py`（新增） | 统一新几何基础 | Lift、J 内积、q、unit 检查、Lorentz 中点、局部切投影、回缩、canonical Boost 与逆、稳定 d²、读出、几何上采样 |
| `Code/model/str_lgr.py`（新增） | 实现核心新算子 | E/H 对应 Plain、Rep、可选 RMS；支持掩码与组内共享；导出真实部署实例 |
| `Code/model/str_hyper_tar.py`（新增） | 新 TAR | 4级共享投影、8组几何构造、时相差、共同内容 gate、LGR local；E 对应同拓扑版本 |
| `Code/model/casa_net.py`（修改） | 新旧路径装配 | 保持旧 mode 默认及旧 API；新模式单独进入 TAR -> 一次读出 -> DCR，或选 H-DCR；明确 context 限制 |
| `Code/model/str_hyper_dcr.py`（有条件新增） | 几何解码器 | 第6节算法，只在实验需要时添加；首轮不要求实现 |
| `Code/train_CASA.py`（小范围修改） | 训练协议与配置 | 新结构参数透传、val-only、正式 train/test 隔离、fold、参数统计、日志 |
| `Code/profile_CASA.py`（修改） | 实测性能 | 新模块 MAC 分项、真实 GPU 延迟/吞吐/显存；避免遗漏几何耗时 |
| `Code/test_lgr_geometry.py`（新增） | 数值验收 | S1/S2 数学、反向与负控制 |
| `Code/test_lgr_deploy.py`（新增） | 部署验收 | 独立训练路径、转换、重新加载、四级输出比较 |
| `Code/test_hyper_tar.py`（新增） | TAR 数据流 | 双时相交换、重复输入、真实梯度、4级形状、接口、参数参与 |
| `Code/README.md`、`models_RepH/README.md`（修改） | 记录 | 真实新结构、运行命令、实验矩阵、所有历史结果保留 |

新 geometry 文件允许借鉴 `Simulation/CALE_GroupRep/core/geometry.py` 的已核实部分，但**不直接复制其同点反向有 NaN 风险的实现**。不要与原 `layers/lorentz_ops.py` 符号约定混用；先明确新文件 `J=diag(1,-I)`，其他旧模块继续使用其原来约定。不同模块如果后续相互调用，明确转换并做独立测试。

### 8.2 统一张量约定和几何基础接口

内部图像 Lorentz 张量固定 `[B,G,D+1,H,W]`，其中 `G=8,D=8`，时间维 index 0。所有 J 点积在 dim=2，切向量的范数同维；不要沿 batch 或 group 归约。共享 W 后 reshape `[B,G,D,H,W]`，不是将 64+1 看成8组。

建议 API：

```python
lift_grouped(z)                    # B,G,D,H,W -> B,G,D+1,H,W
mink_inner(x, y, keepdim=True)     # B,G,1,H,W
check_unit_future(x, stage)        # strict/debug only, returns diagnostic
normalize_future(s)                # s must already be future timelike
midpoint(a, b)                     # normalize_future(a+b)
project_tangent(base, v)           # P_X(V)
retract(base, v)                   # R_X(V) reference
boost_spatial(base, v)             # [B_base V]_space, fast path
inverse_boost(base, y0)            # local unit point -> global unit point
squared_distance(a, b)             # explicit signature: full unit point inputs
spatial_readout(x)                 # B,64,H,W
log_origin_readout(x)              # stable, optional diagnostic
```

避免 `squared_distance` 在一处接空间坐标、另一处接完整坐标却沿用同名且不检查。函数签名写明，形状不符合直接报错；必要时将空间版本命名 `sqdist_from_spatial()`。在 debug 路径验证 q=1、t>0、finite 和切性。生产计算不能在每个小算子中 `.item()` 触发 CUDA 同步，诊断在训练/验证固定频率聚合；非有限检测可在必要的损失、关键算子及 step 处集中执行。不要通过移除检查来隐藏非法数据。

### 8.3 新核心的实际卷积实现建议

参考实现先建立两条彼此独立的路径，不能从同一段核组装代码调用两次充当两个路径。主分支8邻域：存8个自由系数，散射到3×3并将中心填为负和。水平/垂直分支分别使用1×3、3×1，中心同样负和；对角分支稀疏3×3，中心负和。组内全部环境坐标使用同一个核（包括时间坐标）。PyTorch 可使用 depthwise `groups=G*(D+1)`，核从 `[G,1,kH,kW]` repeat 到每个坐标；注意 repeat/expand 的实际访存与运行成本。

下面为核心伪代码（用于明确实现，不是可直接替代完整仓库的已运行源码）：

```python
# X: [B,G,D+1,H,W]
# Kb: [G,1,kh,kw], center = minus(sum of non-center coefficients)
# All branches share exactly the same X as local base.

def apply_env_kernel(X, K):
    B, G, Q, H, W = X.shape
    w = K.repeat_interleave(Q, dim=0)  # [G*Q,1,kh,kw]
    x = X.reshape(B, G*Q, H, W)
    ph, pw = K.shape[-2]//2, K.shape[-1]//2
    x = F.pad(x, (pw,pw,ph,ph), mode='replicate')
    s = F.conv2d(x, w, groups=G*Q)
    return s.reshape(B,G,Q,H,W)


def expanded_forward(X):
    vs = []
    for branch in branches:
        S_b = apply_env_kernel(X, branch.zero_sum_kernel())
        u_b = boost_spatial(X, S_b)  # local tangent vector spatial coords
        if branch.use_rms:
            u_b = branch.invariant_rms(u_b)
        vs.append(u_b)
    u = sum(vs)
    return inverse_boost(X, lift_grouped(u))


def deployed_forward(X):
    S = apply_env_kernel(X, deploy_kernel)
    u = boost_spatial(X, S)
    return inverse_boost(X, lift_grouped(u))
```

关键点：这里 `u_b` 的局部参考点随每个像素变化，源输入是完整 Lorentz 点，`boost_spatial` 计算的是局部切投影等价表达。不是把所有数据 Log 到统一欧氏切空间再应用普通特征卷积。`apply_env_kernel` 在环境坐标上的线性组合允许出现任意符号，不能在其后执行未来类时锥归一化，否则违背设计。只有回缩后才把输出当作双曲点。E 分支不使用时间坐标，直接使用同一零和核和固定中心残差。

需要显式实现 `point_reference_forward()`：对各支用 `$R_X(V_b)$` 形成流形点，再用 `$P_X(Y_b)$` 恢复切位移并融合，仅用于数值及等价验证。实际训练默认 `expanded_forward`，部署才使用静态 kernel；允许在确认梯度一致后增加在线 kernel 组装作工程优化，但不把在线/显式的相同性当作训练收益，RMS 动态统计不能被在线静态核替代。

### 8.4 `switch_to_deploy()` 契约

1. 要求 `eval()`，RMS running 统计已有效且 finite；否则报错。
2. 逐支将非中心支持嵌入最大3×3，FP64 计算融合系数；RMS 对应冻结 scale 乘入。
3. 生成唯一部署核，再转换为规定 dtype/device；中心用最终非中心和构造。若浮点约束误差需要评估，记录而非偷偷把输出修复为相同。
4. 创建 `LGRDeploy`（仅一个核与共享几何）；删除分支 ParameterList、RMS 缓冲区、gamma、原始 raw 权重。可保存每组8个自由系数并在构建时生成部署核，或者直接保存72个完整系数；不要在运行期反复从训练分支组装。优先后者，算子更简洁，明确 Params 及实际存储。
5. 验证 `state_dict`、`named_parameters`、buffer、序列化大小；部署 forward 不访问训练分支。
6. 同一转换第二次调用应当幂等；能够直接用 `deploy=True` 构建并加载部署 checkpoint，不能要求加载训练态权重后再转才能推理。
7. 端到端 `CASANet.switch_to_deploy()` 同时调用新 TAR/LGR 与旧 DCR 的折叠，避免漏掉某级或重复转换。

若模块直接采用 8 自由系数、每组零和中心为固定函数，其部署态无需训练参数；标准参数量统计应包含实际存储的部署权重（无论 Parameter/buffer），另列 `trainable_params`，防止把冻结后 buffer 从 Params 中消失视为轻量化。

### 8.5 H-TAR 接入的代码骨架

```python
class GeometryTARStage(nn.Module):
    def __init__(self, in_channels, dim=64, groups=8,
                 geometry='lorentz', local_mode='rep', deploy=False):
        ...  # shared 1x1 W, group gate, local operator

    def forward(self, fa, fb):
        za, zb = shared_project(fa), shared_project(fb)
        za, zb = grouped(za), grouped(zb)
        if geometry == 'lorentz':
            A, B = lift_grouped(za), lift_grouped(zb)
            M = midpoint(A, B)
            u = boost_spatial(M, 0.5*(B-A))
            a = u.abs()
            D = lift_grouped(a)
            g = 1 + gate(M[:,:,1:], a, a.square().sum(2, keepdim=True)).sigmoid()
            T = lift_grouped(g*a)
        else:
            M = 0.5*(za+zb)
            a = (0.5*(zb-za)).abs()
            D = a
            g = 1 + gate(M, a, a.square().sum(2, keepdim=True)).sigmoid()
            T = g*a
        U = local(T)  # identity / plain / rep / optional RMS
        return U, D
```

`GeometryMultiScaleTAR` 四级独立 W/gate/local，各级 A/B 共享；保留 tuple/list 形状一致，内部可同时返回 fused 与 difference，但首轮差分流只用于诊断，不隐式调用旧 HRA。E/H 的 stage、读出和 DCR 接口可通过小适配函数统一，不要把原 `MultiScaleTAR` 修改到影响旧实验。上下尺度的时间坐标不能直接相加。对 H-DCR 分支，保持完整点直到 head；对 E-DCR 分支，统一在 TAR 之后做一次 readout。

### 8.6 CLI 与训练入口

以下为**拟新增接口**（当前仓库尚不具备，需实现后 `--help` 核验），不是可以直接对旧版本运行的命令。为减少无用开关，建议只增加一个受控 `--reph-arm` 枚举，再加 `--val-only`；由预注册字典映射几何、TAR、local、RMS、decoder 配置，日志展开完整配置。旧 CLI 保留。示例：

```
--reph-arm legacy-cg          # existing cg + existing DCR, module none
--reph-arm e-tar-id
--reph-arm h-tar-id
--reph-arm e-lgr-plain
--reph-arm e-lgr-rep
--reph-arm h-lgr-plain
--reph-arm h-lgr-rep
--reph-arm e-lgr-plain-rms     # conditional mechanism block
--reph-arm e-lgr-rep-rms
--reph-arm h-lgr-plain-rms
--reph-arm h-lgr-rep-rms
--reph-arm h-lgr-rep-frozen    # conditional, train uses frozen stats
--reph-arm h-lgr-hdcr          # conditional decoder experiment
--val-only                    # no test loader/test evaluation, no test tuning
```

必要的 `--module none` 显式传入，`--selection-split val` 必须传入（当前 `train_CASA.py` 的默认仍为 test，若漏传将泄露 test 用于选模）。新实验配置遇到旧 `--reparam-mode`/`--tar-variant` 冲突须明确拒绝，不能静默覆盖；旧 arm 使用原参数组合。训练入口应支持 `--val-only` 真实不加载 test 数据，不打印 TEST RESULTS。正式阶段可以采用同一冻结配置重新训练后才运行一次 test，也可增加独立 evaluator 从固定 val-best checkpoint 读取 test。若某轮已提前看过 test，则该轮只能视作探索结果，不能再作为未见过 test 的确认实验。

### 8.7 优化器和初始化的具体约束

当前 `models_RepH/Code/train_CASA.py` 使用 `GradMultAdam`，README/源码当前为 Adam betas (0.9,0.99)、eps=1e−8、基础 lr=5e−4，encoder/body coupled L2 1e−4，context projection decoupled 1e−4，其他 context 不衰减；旧 LRepOpt 有特殊梯度乘子。新 LGR 不应被意外套用旧 GradMult 专用逻辑。所有本轮组使用同一优化器类与相同有效超参数，逐个核对参数分组及 `GradMultAdam` 查找的模块类型/参数名称。

新几何 stencil 和 RMS gamma 首轮建议 `weight_decay=0`，对 E 与 H 对应 stencil 同样如此：若对分解后的原始权重独立施加 L2，等价有效核受到不同正则约束，可能人为改变优化差异。共享 W/gate/encoder/DCR 保持既有统一衰减；legacy cg 不必冒充与新 stencil 同一个机制对照，报告其真实参数组。若决定完全沿用已有衰减规则，应明确其作用并另做匹配有效核正则的机制诊断；不能在不同组混用。所有参数组打印 count、lr、weight_decay、是否特殊乘子。若旧优化器不适合新模块，则该轮所有主对照共同使用普通 Adam，而不是只对 H 换优化器；协议变更写明原因。

初始化：共享 encoder 从同一 MobileNetV2 预训练权重加载；各 seed 使用相同随机初值映射到共同模块，显式复制 W、gate、decoder 和预测头。新 local 以固定有效核初始化并在展开支路间按重叠位置逆分配；H/E local 参数不要求数值输出相同，但有效标量核相同。不要直接复用旧 CALE 探针或先前训练好的 H-TAR/LGR 权重进入正式组。RMS running 校准只使用预定训练样本，记录来源与前后参数。固定数据采样、同步增强、时相交换随机序列；必要时将数据 RNG 与模型随机流分离。分支归一化依赖当前 batch，因此不允许用不同实际 batch size/梯度累积方式作为同一协议。

### 8.8 参数账本（解析目标，最终以代码计数为准）

64空间维、8组，4个 TAR 尺度：

| 项 | 训练参数 | 部署参数/存储 | 说明 |
|---|---:|---:|---|
| 四级共享 W | 30,208 | 30,208 | 仅 W，无 bias，A/B 共用 |
| 四级 group gate | 576 | 576 | 每组17→1 |
| 四级 LGR Plain | 4×8×8=256 | 4×72=288 | 自由度256；完整存储核含中心 |
| 四级 LGR Rep | 4×8×16=512 | 288 | 4支重叠；相同部署核 |
| 四级 LGR RMSRep | 4×8×20=640 | 288 | 含每支 gain；running buffers 另记 |

这是替代 TAR 的候选组件账本，不是与旧 cg TAR 整网差值。新模块自由度很少，整个网络训练/部署比例不可能仅靠这些 stencil 达到2倍；旧目标1–5倍应明确采用模块还是整网口径。模块可以满足展开重叠，整网仍接近1倍；不要为了提高比值无效增加分支。若以后需要更多通道自由度，可研究每组小矩阵作用于同一切空间，但必须以投影保证切性、匹配直接矩阵部署函数族，计算预算受控。本轮不同时引入密集通道混合或新的超平面层。

---

## 9. 真实服务器训练：仅 SYSU / LEVIR

用户已明确接受服务器训练。因此新路线数学与工程验收通过后，**直接进入真实端到端实验**，不再要求固定特征探针必须先大幅超欧氏。仍然需要严格分阶段和因果对照。以下是建议预注册矩阵；执行代理在正式启动前核对运行配置、剩余 GPU、可用显存，并冻结实验计划。

### 9.1 P1 短训矩阵：定位机制（1个共同种子）

首轮只替换 TAR，DCR 统一原有 `reparam`，`module=none`（不包含 HRA、边缘/细节/guide 辅助损失），MobileNetV2 共同。目标8K步，向上取整至完整 epoch（记录实际步数），batch32 如显存允许；seed2333。两库都跑，**只看 val**。

| Arm | 时相融合 | 局部处理 | 作用 |
|---|---|---|---|
| LEGACY-CG | 原 cg TAR | 原 RepLocalBlock | 真实现有工程基线，判断是否损伤整体表现 |
| E-TAR-ID | E-TAR | 恒等 | 同拓扑时相输入基线 |
| H-TAR-ID | H-TAR | 恒等 | 只改变几何时相表示 |
| E-LGR-P | E-TAR | 欧氏 signed Plain | 局部算子基线 |
| E-LGR-R | E-TAR | 欧氏 signed Rep | 欧氏重参数化 |
| H-LGR-P | H-TAR | Lorentz signed Plain | 双曲算子基线 |
| H-LGR-R | H-TAR | Lorentz signed Rep | 双曲重参数化主候选 |

共 7×2=14 个8K试验（前提是 smoke 已通过）。若 GPU 资源紧张，可先做 4 个核心 E/H×P/R + legacy，每库5项，再补 ID，不能只跑表现较好的 H 组。不要省略 H-Plain 或 E-Rep。所有组保存完整 val 曲线和优化诊断；P1 单 seed、短训只能定位，不足以宣布正式胜负。

主对照：

- `H-TAR-ID − E-TAR-ID`：时相几何表示的独立贡献。
- `H-LGR-P − H-TAR-ID` 与 `E-LGR-P − E-TAR-ID`：局部更新是否有必要。
- `H-LGR-R − H-LGR-P`：双曲重参数化独立训练收益。
- `E-LGR-R − E-LGR-P`：欧氏重参数化收益。
- `H-LGR-R − E-LGR-R`：同拓扑候选的几何竞争力（同时改变了时相和局部几何，不能单独归因给局部算子）。
- `H-LGR-R − LEGACY-CG`：实际工程价值，不是纯几何机制对照。

### 9.2 若要拆分“时相几何”与“空间几何”，加入一个最小交叉对照

P1 中 H/E 同时改变了时相与空间算子。如果 H-TAR-ID 有收益但 H-LGR-P 无收益，优先增加 `H-TAR + E-LGR-Plain`（先在 TAR 后 readout，不再进入双曲）和必要时 `E-TAR + Lift + H-LGR-Plain`。两组对应边界明确定义：E 空间算子对 spatial readout 处理；H 空间算子接 Lift(E-TAR) 后输出 readout。这样可辨别到底是 H-TAR 有价值而 H-LGR 无价值，还是空间算子存在独立作用。它们是位置诊断，不与主 2×2 无端混在一起。若未运行，只能将主几何对比描述为整体差异。

### 9.3 P1b：动态几何 RMS（预定备选，真实训练）

若 P1 纯 H-LGR-R 对 H-LGR-P 无明显改善（绝对 val F1 差小于约0.2pp或不同库方向不一），但 H-LGR-P 本身至少有一定竞争力，不要立即宣布整个 LGR 失败。执行以下最小机制对照，每库同一 P1 seed、相同8K预算：

| Arm | 训练期 |
|---|---|
| H-Plain-RMS | 一个局部更新 + 一个几何 RMS |
| H-Rep-RMS | 4个局部更新 + 各自几何 RMS |
| H-Rep-Frozen | 4支，统计固定在预定初始训练校准值 |
| E-Plain-RMS | 欧氏单分支 RMS |
| E-Rep-RMS | 欧氏四分支 RMS |

原 H-Plain/H-Rep、E-Plain/E-Rep 继续作为对照。重点区分动态统计、分解冗余和几何的作用。若某个分支的 effective update 或 RMS gate 基本不参与，检查 task gradient、gain、运行统计与训练/验证差异；不单独依据幅值小判死。若纯 Rep 已形成稳定竞争力，可不引入 RMS，以更简单结构为优先。

若 H-LGR-P 相对 E-LGR-P 和旧 TAR 明显落后，先根据诊断定位 H-TAR、signed 局部更新、读出/尺度哪个环节损伤信息；不要用 RMS 机械修复严重表征问题。可完成一次 P1 的交叉定位与 H-TAR 内容融合备选，仍无价值则停止这一具体实现，不把失败等同于所有双曲重参数化失败。

### 9.4 P2 正式确认（40K，多个独立种子）

P1 完成后在 val 上冻结待验证候选，不使用 test 选择。正式任务优先采用4个核心 matched arms（E-Plain、E-Rep、H-Plain、H-Rep；若选择 RMS 则四组均使用相应 RMS，必要时保留 no-RMS 消融）+ LEGACY-CG。两个库，3个新独立 seed（2334/2335/2336）。核心5组×2库×3 seed =30任务，40K目标；可以先配对运行两个种子（20任务）再补第3种子，不能看 test 决定补谁。若已有同协议历史旧 TAR 结果，也不能完全代替同轮基线，尤其是 module/损失/optimizer 不同的情况。

训练使用与现有 RepH 主线一致的256×256 输入，batch32，预训练 `mobilenet_v2-b0353104.pth`，Adam/既有共同策略（见第8.7节），poly lr 指数0.9，当前 warmup 实现按真实源码核查（不要写成跨epoch固定200步而未确认）。目标40K向上取整至完整 epoch；按服务器 list 实际数量与 DataLoader 的 drop_last/ceil 重新计算实际训练步数，不照搬其他轮次数字。四级 BCE+Dice 等权和，第一级 val F1@0.5 选 best，tie 处理与旧入口一致。显式 `--selection-split val`。本轮不增加额外损失、阈值优化、边缘或 HRA辅助项。任何 `--guide-weight`/`--retrieval-weight` 等默认项先核对对 module=none 的实际作用，保证禁用无关监督。

正式结果建议在训练阶段也保留 `--val-only`，从冻结好的全部对照 checkpoint 通过独立 evaluator 批量一次性运行 test；如果沿用已有入口训练后立即执行 test，则必须在此之前冻结所有正式 arm 与所有种子，后续不得根据先完成的 test 改结构、协议或种子。只报告固定 threshold 0.5 的主指标；val 校准阈值结果仅作为补充诊断并清楚标注。

### 9.5 P3：H-DCR（条件性执行）

只有选定 H-TAR/LGR 在 P1/P2 或独立定位中有可信价值后，才比较 H-DCR。先用两库 val-only 短训：

| 组 | TAR | Decoder |
|---|---|---|
| H-LGR-R + E-DCR | 相同选定 H-TAR/LGR | 原有 E-DCR |
| H-LGR-R + H-DCR | 相同选定 H-TAR/LGR | 第6节几何 decoder |
| E-LGR-R + E-matched-DCR | 对应 E-TAR/LGR | 同拓扑/预算的算术融合 decoder |

H-DCR 不仅改变几何也改变跨尺度融合方式，必须记录容量和计算差异。必要时增加 `H-TAR + H-DCR-Plain` 对照，避免把 decoder 的新增重参数化混到 TAR 效应。H-DCR 采用与主线同样的3次上采样、3次融合和最终 refine；不默认额外 coarse block。若 H-DCR 提升精度但超过延迟/显存预算，应保留混合版本为实际模型。不要求为了形式上的“全双曲”牺牲轻量化目标。

### 9.6 P4：HRA 恢复（最后，独立因素）

主线研究目标包括压缩 QKV，但本轮重参数化应先独立。后续若要恢复已有 HRA：先在混合版本 readout 后把 `T` 与 `D` 的64通道空间读出传给原 `ManifoldContext`，保持 Q 全位置、KV 压缩、现有 context 口径不变；注意原 HRA 的 D 跨尺度传播和新 H-TAR 差分语义不同，必须对齐定义，不直接将5D Lorentz 点喂给旧层。对照 `H-LGR+none` vs `H-LGR+manifold`；原 cg+none vs 原 cg+manifold 可进一步区分叠加。只有 H-DCR 独立有效后再考虑真正全流形 HRA 的新实现。不得把 HRA 的收益当作 LGR 重参数化收益。

### 9.7 评价、统计与决策门槛

每轮记录（验证及正式 test 分开）：Recall、Precision、OA、F1、IoU、Kappa、AP、AUROC（有需要的诊断），部署参数、FLOPs/MAC（统计范围明确）、batch1/32 实测延迟或吞吐、训练及推理峰值显存。另报告边界/小目标/弱变化召回、困难背景误检，阈值/样本分类规则只在 train/val 上预先确定；不利用 test 定义“困难样本”再选模块。

主结论以两库逐种子配对固定阈值 F1、平均差、标准差和置信区间为准；如保存逐图 TP/FP/FN 可做图像级/原始场景级 bootstrap（同一图像配对抽样；切片来自同一大图时优先按场景聚类，避免伪独立）。3 seeds 的置信区间会很宽，不能仅因小 p 值/高单次指标宣称稳定普适。保存全部种子、完整日志，不挑选 seed。

定义（全部使用同协议同数据同种子）：

$$\Delta_H=F1(H\text{-Rep})-F1(H\text{-Plain}),\quad \Delta_E=F1(E\text{-Rep})-F1(E\text{-Plain}).$$

$$\Delta_{\rm interaction}=\Delta_H-\Delta_E,\quad \Delta_{\rm geo}=F1(H\text{-Rep})-F1(E\text{-Rep}).$$

建议预先采用以下工程门槛（是本任务提出的候选值，应在运行前由用户/执行者冻结，不是已有证据）：

- 主要目标：$\Delta_H$ 在两库平均为正，尽量至少约0.3pp，并在多数配对种子不为负；若只有一个库改善，应明确适用场景，不称跨库稳定。
- 绝对精度：H-Rep 对同拓扑 E-Rep 和 legacy 工程基线至少具有竞争力；若精度略低，需要可核实的参数/延迟/训练成本优势弥补，不能单独以几何新颖性忽视实际表现。可预定非劣参考带 ±0.3–0.5pp，但统计非劣结论须有适当置信区间，不以“差小”替代。
- 若 $\Delta_H>0$ 而 $\Delta_{interaction}<0$，仍可能是有效的双曲重参数化（不必强制双曲收益幅度超过欧氏）；但不能主张“双曲放大了重参数化收益”。
- 若 H-Rep 和 H-Plain 精度几乎一样、前者收敛更快：可报告优化效率收益，不称最终精度增益。
- 若只有 H-TAR 价值而 LGR 失败，保留学习型时相几何作为单独研究结果，继续修改重参数化本体，不混为成功。
- 若 H-LGR 在两个库有正增益但部署时间增加明显，不能仅凭参数小声称轻量，必须明确 trade-off。整体目标部署≤5M，首轮尽量保持现有约2–3M量级，实际延迟与内存优先。

### 9.8 服务器环境、运行与资源管理

依据项目环境说明：RSML-3 Ubuntu22.04、2×RTX5090 32GB、环境 `casacd`，项目 `/home/yqwang/projects/CASA-CD`，数据 `/share_datasets/CD`。实际环境与依赖版本以服务器 `.codex/SERVER.md` 和实时检查为准；用户提供环境说明中某些预训练描述属于其他历史模型，当前选择 MobileNetV2 权重并核实文件存在。不要展示任何 `.vscode/sftp.json` 凭据。SSH 使用现有 `.codex/ssh.py`/`.codex/status.py` 或项目已有上传运行工具（查看其实际接口再调用），不要创造重复部署脚本。

建议本轮独立运行名 `CASA-LGR/Run1`（如仓库已有同名，选择未占用的新轮次，不能覆盖历史）。目录：

```
train_scripts/CASA-LGR/Run1/
  PROTOCOL.md
  config.py
  run_one.sh
  pipeline.py          # 本轮唯一调度器
  validate.py
  collect_results.py   # 或复用本项目 collector
outputs/CASA-LGR/Run1/  # 本地与服务器约定位置的结果
```

服务器日志 `/home/yqwang/outputs/CASA-CD/CASA-LGR/Run1/`，checkpoint `/share_datasets/yqwang/checkpoints/CASA-CD/CASA-LGR/Run1/`；具体路径遵循实际现有 run_one/pipeline 约定，不能同时存在两套互相冲突的目录。保持 `source_code.tar.gz`、manifest、pipeline_status、placement、每 arm/seed/data 的训练日志。新轮独立 staging source，不能覆盖活动源码。输出和权重不要提交 Git。

先查 GPU 与队列（`nvidia-smi`、已有 pipeline/status、进程命令与实际显存），确认两卡空闲和资源留量；不停止无关训练，不重复启动，不预设可并行数量。先单任务真实256/batch32 smoke 实测峰值显存和吞吐，再决定是否在同物理GPU开第二槽；默认一GPU一任务，按实测余量并行补位。两卡优先 LEVIR/SYSU 各一或按项目统一的 LEVIR→SYSU 顺序补位，配对对照尽量在相同硬件环境下运行。若显存无法容纳 batch32，先尝试降低无关内存开销或共享统计/高效 kernel；若需统一 batch size，必须对所有同轮 arm 一致调整并重新计算训练步数与协议，不得只给 H 减 batch。RMS batch 统计尤其依赖真实 batch。

参考训练命令模板（只有新接口实现、验收、环境核实后才使用；按实际 parser 和路径调整）：

```bash
# 从已冻结的本轮 Code 副本执行，而非覆盖主线 models/
# CUDA_VISIBLE_DEVICES 绑定物理GPU后，--device cuda:0 对应该可见卡
CUDA_VISIBLE_DEVICES=<physical_gpu> python -u train_CASA.py \
  --dataset-root /share_datasets/CD/LEVIR-CD-256 \
  --output-dir <unique_log_dir> --checkpoint-dir <unique_ckpt_dir> \
  --pretrained /home/yqwang/projects/CASA-CD/pretrained_weight/mobilenet_v2-b0353104.pth \
  --device cuda:0 --module none --selection-split val \
  --seed 2333 --max-steps 8000 --batch-size 32 \
  --reph-arm h-lgr-rep --val-only
```

不要把这个模板当成已经运行的命令。实际服务器训练由本地执行代理在用户授权的本轮范围内完成。先验证各组最小 smoke 和 deploy；若出现几何非法、OOM、梯度 NaN、数据问题，保留日志/权重、记录失败原因，不擅自重启或改参数继续。同轮任何协议修订须先明确受影响对照并安排共同重跑。实时状态由唯一调度器写入；复训检查 optimizer/步数/RNG 等，缺失则说明不是精确续训。

---

## 10. 实测效率：不能重复 G4 的参数/MAC 混淆

LGR 单个64空间维输入（不是双时相各做一遍；此处 LGR 位于 TAR 融合之后）每组9完整坐标、8组，共72环境通道。部署卷积的稠密实现是9×72=648 MAC/位置（包含时间坐标）。E 对应卷积为9×64=576 MAC/位置；E 残差可吸收进中心，H 仍保留局部投影与回缩。四尺度位置总数64²+32²+16²+8²=5,440；仅 LGR 空间卷积主体648×5,440=3,525,120 MAC/样本，E 为3,133,440 MAC；不含 W、gate、时相几何、归一化、回缩、DCR 或两时相骨干。训练四支若使用对应支持核而不是全铺3×3，实际主/水平/垂直/对角 kernel 各有9/3/3/9个 dense taps（含中心与对角的零位置）；一般 Conv2d 不自动跳过零权重，不能将16个独立训练系数直接写成16个实际 MAC。若实施专门稀疏 gather 版本，另行实测、验证等价，不预设更快。

H-TAR 双时相投影计数按每尺度 `2*C_i*64*H_i*W_i`；Midpoint、Boost、Lift、门控等逐元素/归约必须计入或明确 profiler 未支持。H-DCR 还需统计归一化上采样与跨尺度融合。总 Params 不重复统计共享权重；报告 `trainable parameters` 与 `deploy stored coefficients`，并明确是否含冻结 backbone。THOP/fvcore 可能不统计 sqrt/div/asinh、广播、einsum 或自定义几何函数：记录未支持 ops，不伪造总 FLOPs 或将 MAC×2 与已有 FLOPs 混用。

真实 GPU 测量：固定 RTX5090、CUDA/Torch 版本、256×256 双时相输入、FP32（strict fold 关闭 TF32；性能测试 TF32 口径另列）、batch1 和 batch32；eval/inference_mode，至少50 warm-up、200次测量（必要时增加，采用相同规则），CUDA events+同步，报告 median/p95 latency、throughput、peak allocated/reserved memory；整网和单独 TAR/LGR 两级测量。数据加载不计入模型延迟；若报告端到端吞吐则另列。避免同卡其他作业影响基准测试，记录环境。分别测训练展开、eval 未折叠、实际 deploy 单核三种状态（训练需包含 backward 和 optimizer 统计，不能与 inference 混同）。CPU 或服务器墙钟结果必须写硬件。没有真实测量不能宣称更快。

---

## 11. 如果这次仍然没有收益，下一步怎么定位（不要反复机械造新模块）

本轮已经改变了前几轮的两个关键限制：1）时相融合从双曲空间开始，允许真实端到端学习，而非只对冻结欧氏差分做变换；2）局部重参数化允许有符号位移和外推，合法性不再受正权重类时锥平均约束。因此即使失败，也会得到更有信息量的结论。

| 观察结果 | 优先判断 | 后续动作 |
|---|---|---|
| 同点/重复图出现 NaN | 几何数值或反向缺陷 | 先修数值，绝不解释成几何无效 |
| H-TAR-ID优于E，但H-LGR-P拉低 | 局部空间更新抑制已有时相判别 | 对比核、不同尺度与任务梯度；做 H-TAR+E-LGR 交叉定位，考虑只在S2/S3启用 LGR 的受控对照 |
| H-TAR-ID明显落后 | 时相几何差或内容不足 | 检查共享投影尺度、半径、径向差、gate；只做预定的内容融合变体与匹配 E 对照；必要时 spatial vs Log readout 独立定位 |
| H-LGR-P有竞争力，H-Rep≈Plain | 参数化没有实际独立收益 | 执行 P1b 几何 RMS、有效更新幅度/匹配学习率控制；若仍无收益，研究训练几何参数化而非堆更多固定支持 |
| H-Rep优于H-Plain，但E更好 | 重参数化成功、绝对任务竞争力不足 | 保留机制，评估容量与真实成本，查特征表示；不能说双曲比欧氏更强 |
| H-LGR在弱边界有收益但整体F1降 | 真实差异增强与噪声增强并存 | 诊断核符号、对背景/前景的局部位移分布，谨慎研究训练期统计或尺度放置，不增加新的正则 loss 充当核心 |
| Mixed H-TAR + E-DCR效果不佳但读出信息明显损伤 | decoder 边界可能是瓶颈 | 用 H-DCR 单次独立定位试验；不是无条件全双曲化 |
| 精度/折叠有效但延迟过高 | 算子实现与访存 | 组内共享、闭式 Boost、合并 kernel、减少不必要的几何重复；保持精度与等价性 |
| 两库所有可信 H 路径长期无收益 | 具体归纳偏置不适合任务 | 停止该实现，保留数学成果；若继续研究，转向真实数据支持的其他几何建模位置/参数化，不通过弱化对照取得“成功” |

若下一轮还需要另立研究路线，最值得优先研究的是“**局部切空间中的通道变换是否可以在部署时严格折叠**”，而不是再增加低通或反射分支。可以在同一基点的局部正交参考系中为每组构造可学习的8×8线性变换、沿邻域对齐后聚合、共享回缩，将多支矩阵折叠为单组矩阵或空间核；但要确保每个分支的基点/参考系一致，并以相同完整矩阵部署族作为直接训练对照。这样能缓解本轮标量共享核的通道表达限制，同时可能增加计算；不是本轮默认组件，只在数据明确证明通道容量是瓶颈且实际预算允许时立项。不能预先把它宣布为必然下一步。

---

## 12. 参考文献与研究新颖性边界

以下公开文献用于建立数学和实验依据，不表示已经逐篇穷尽相关工作、完成查重或证明本方案首创。本轮检索重点是双曲 CNN、局部切空间方法和重参数化。实际投稿前需要在2024–2026相关会议/期刊以及基础文献中继续针对 `signed tangent projection retraction convolution`、`Lorentz geometric reparameterization`、`manifold-valued convolution with negative weights`、`hyperbolic change detection` 等关键词检索，核对论文公式、代码与本模块实质区别。重点避免把公认的回缩/投影/对称性质包装成新理论。

| 文献（链接） | 发表口径 | 对本轮的依据 |
|---|---|---|
| [Hyperbolic Kernel Convolution: A Generic Framework](https://proceedings.mlr.press/v269/qu25a.html) | PMLR 269，2025论文集（LoG 相关；正式会议年份以 proceedings 书目信息为准） | 局部邻域及双曲卷积建模；不能假设仅靠全局表示就足够 |
| [Fully Hyperbolic Convolutional Neural Networks for Computer Vision](https://proceedings.iclr.cc/paper_files/paper/2024/hash/d0e83f2f6efb967577a7ec4239edefd5-Abstract-Conference.html) | ICLR 2024 | Lorentz CNN、流形几何特征学习及归一化；支持研究更深的几何隐空间，不证明本任务有效 |
| [Fully Hyperbolic Neural Networks](https://aclanthology.org/2022.acl-long.389/) | ACL 2022 | 区分固定全局原点切空间线性层与直接 Lorentz 几何建模；本方案使用位置相关基点，不宣称与此工作完全同类 |
| [Hyperbolic Graph Convolutional Neural Networks](https://snap.stanford.edu/hgcn/) | NeurIPS 2019 | 局部/双曲切空间、Log/Exp、平行搬运和任务学习的先验；局部切空间本身不是新发明 |
| [ManifoldNet: A Deep Neural Network for Manifold-Valued Data With Applications](https://ieeexplore.ieee.org/document/9122448/) | IEEE期刊论文（具体卷期以出版页为准） | 流形值卷积与等变；与非负加权均值思路的区别 |
| [Hyperbolic Deep Learning in Computer Vision: A Survey](https://link.springer.com/article/10.1007/s11263-024-02043-5) | IJCV，2024在线发表 | 表示、度量、数值问题和实际视觉应用边界 |
| [Fast and Geometrically Grounded Lorentz Neural Networks](https://arxiv.org/abs/2601.21529) | 2026 arXiv，正式发表状态未在本次确认 | Lorentz 模型效率和几何表达研究；暂不以会议级别引用 |
| [RepVGG: Making VGG-style ConvNets Great Again](https://openaccess.thecvf.com/content/CVPR2021/html/Ding_RepVGG_Making_VGG-Style_ConvNets_Great_Again_CVPR_2021_paper.html) | CVPR 2021 | 多分支→单核、同部署结构比较与真实加速验证 |
| [Diverse Branch Block: Building a Convolution as an Inception-Like Unit](https://github.com/DingXiaoH/DiverseBranchBlock) | CVPR 2021 官方代码 | 分支多样性、独立统计及卷积核合并；启发分支几何 RMS，不直接复制普通 BN |
| [Online Convolutional Re-parameterization](https://github.com/JUGGHM/OREPA_CVPR2022) | CVPR 2022 官方代码 | 区分训练参数化与在线核组装；训练效率/等价和实际收益分别考察 |

参考实现可优先查看 [HGCN 项目](https://snap.stanford.edu/hgcn/)、[HyperbolicCV](https://github.com/kschwethelm/HyperbolicCV)（此前项目引用，实际使用前核实官方代码与版本）、RepVGG/DBB/OREPA。新增相关文献和引用时更新项目文献索引及 `SOURCES.md`，记录本方案借鉴了何种操作而不是泛称“基于双曲空间”。不在未核实的论文上建立关键结论。

---

## 13. 本轮交付与执行清单

执行代理按以下顺序开展工作，不跳过数学/数值验收，不因为合成精度暂弱而无限重复小型仿真；也不在代码尚未正确时启动大规模训练。

1. 核实当前仓库、最新运行记录与 `.codex/STATE.md`、实际服务器 GPU/队列；明确本轮唯一 Run，保留旧文件。
2. R0：修复已确定的距离反向、初始化匹配、缓存/指标、同容量 identity 控制、参数/部署统计问题；只重跑影响下一步的关键检查。
3. 新建 Simulation/LGR_HyperTAR，完成 S1/S2；保存实际 MATLAB/PyTorch 脚本、原始表、负控制与数值误差，独立验证完整点值分支、快速局部投影和折叠。
4. S3/S4/S5：完成针对方向响应、可学习性及真实特征的最小诊断，记录失败与限制；不把仿真正向当作真实检测效果。
5. 按第8节实现 `models_RepH/Code/`，不动主线 `models/`。测试 S6，真实短训与严格部署验证通过后，生成该轮冻结源码与协议。
6. 运行 P1 两库的7组短训，优先完成配对；监控损失、分支梯度、半径、有效核、运行统计、显存/延迟。根据预注册条件决定交叉定位/RMS，而非根据 test。
7. 冻结候选后运行 P2 40K 正式多种子对照；独立 test 评价仅在设计确定后执行，记录完整 TEST RESULTS 区块、部署验证和真实效率。
8. 如条件成立再做 P3 H-DCR、P4 HRA；每一步只引入一个研究因素，保留相同协议的匹配对照。
9. 结果汇总写入 `models_RepH/docs/` 独立分析、README 以及项目要求的指标表，逐单元格保留历史；实际 run 的源码冻结 TXT 从实际运行快照生成，current TXT 从当前工作源码生成，不能互换。Git 只提交源码、文档、指标表和规定的快照，不提交数据、权重、活动 outputs 或凭据。按用户任务更新 README、提交推送。
10. 最终报告必须区分直接事实、推断、假设与未完成事项；正式指标只从对应 run 最后一个完整 `=== TEST RESULTS ===` 至 `=== END TEST RESULTS ===` 区块提取，验证集探针不得混入正式结果。说明所有失败/中断及其原因，不能隐去负向种子。所有候选新机制的实际新颖性与跨库竞争力仍待证据。

### 13.1 最终必须回答的研究问题

- 任务学习后，H-TAR 能否形成比对应 E-TAR 更有价值的变化表示？哪种尺度、哪类真实变化受益？
- 不受非负重心平均约束的 LGR 是否解决了之前共同信息聚合损伤差异的问题？数学合法性、实际可学习性和任务响应是否一致？
- 在**完全相同的双曲部署函数族、匹配初始有效核、相同真实训练协议**下，独立多分支训练是否有可重复的收益？收益来自普通冗余优化、动态几何统计还是与双曲表示的交互？
- 折叠后是否仍保持轻量部署？与旧 TAR 和同拓扑欧氏模型相比，真实精度/延迟/显存组合如何？
- 是否有必要进一步双曲化 decoder 或恢复 HRA？每一步是否具有独立证据？

### 13.2 本次审查与设计的边界

已经完成：读取最新 GitHub 提交的关键实验源码和结果、复算 G1/G2 均值、核对当前 Code 的网络数据流、检索相关公开研究、独立 CPU 小型公式验证与同点反向风险复现。

尚未完成：完整读取所有历史文件/实际服务器源码快照、检查 GPU 实时状态、实现新网络、完整 MATLAB/PyTorch 仿真、真正训练新模型、测得真实部署延迟、完成新颖性专项查重。文档中的 LGR、H-TAR、几何 RMS、具体实验矩阵、候选门槛、运行命名和资源分配均为本次设计建议，须由执行者在启动前核实。用户授权在本轮两库进行服务器训练，但本次对话实际只交付方案，未发出任何服务器训练或 Git 修改指令。

**最终建议：继续研究双曲重参数化。这次不再以非负重心平均为核心，而以局部 Lorentz 几何回缩、有符号可折叠邻域更新和真实双时相双曲表示作为新的明确研究路线。先完成最小仿真和代码验收，再直接进入 LEVIR / SYSU 真实端到端训练，最终用严格匹配的单、多分支对照证明是否真正产生训练收益。**
