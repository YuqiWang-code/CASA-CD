# ILSR-BN：批自适应内在洛伦兹结构重参数化

**MATLAB 研究设计与仿真实验执行方案**  
日期：2026-12-11｜项目：CASA-CD / models_RepH｜阶段：候选方法设计，尚未验证

## 1. 研究任务与范围

本轮只研究 ILSR-BN（Batch-Adaptive Intrinsic Lorentz Structural Re-parameterization，批自适应内在洛伦兹结构重参数化）。目标是解决 ILSR v1 已实现严格等价折叠、但尚未证明多分支训练收益的问题。借鉴 RepVGG、DBB 的分支独立批统计和训练—部署分离思想，设计在完整 Lorentz 坐标上执行的训练期批自适应几何变换；部署时冻结统计量，把所有分支合并成一个固定矩阵与一次 Lorentz 归一化。

本轮只修改或新建 MATLAB 仿真和研究文档；不修改 `models_RepH/Code/`、主线 `models/`、训练脚本或已运行源码，不启动服务器训练。对称 Boost 方向选择分支（上一轮建议的 S12）暂不做，也不与 ILSR-BN 混合。首先证明数学正确性、识别退化、验证真实训练收益，再决定是否接入 HRA。

### 1.1 成功的必要条件

- 每个分支输入、输出和最终输出均为合法 Lorentz 双曲点；不使用普通欧氏分支相加后统一 Lift/Exp 作为本方法的核心。
- 训练阶段具有与数据相关的几何统计机制，部署阶段统计量固定，不保留动态分支、批统计或逐样本路由。
- 冻结统计量后的多分支 eval 前向与折叠后前向严格等价（精确算术）；报告有限精度误差及安全范围。
- 相同部署算子、相同任务、匹配初始输出和训练预算下，验证多分支是否带来可重复的训练或泛化收益，并区分几何归一化本身的收益与多分支独立统计的收益。
- 相对原 ILSR，不增加部署时的矩阵尺寸和归一化次数；同时诚实比较相对现有 CASA-CD/HRA 的新增计算，而非只比较未折叠图。

## 2. ILSR v1 的证据与本轮必须修正的问题

以仓库提交 `dc4c4ac33e07c4d018dca39acdf9c9274f15e63a` 的仿真记录作为历史依据（执行前确认当前提交及是否已修复）。保留历史结果，不覆盖原 S1—S8。

| 原实验 | 已有发现 | 本轮如何处理 |
|---|---|---|
| S1/S3 | 合法性和严格折叠成立，FP64 最大差约 1.5e-14 | 复用几何原语，仅检查新算子风险 |
| S2 | 原协议 FP32 在半径约 2 内较安全，半径 3 开始出现超门槛 | 对新批中心化与真实特征范围重新扫描，不能沿用为普适定理 |
| S4/S4b | 共享正锥映射非扩张；不同半径收缩程度不同 | 作为理论限制，不再宣称扩大点对距离 |
| S5 | H-Rep 与 H-Rep-Folded 相同；直接矩阵与 ILSR-4 随维度互有胜负 | 现有两个组实际使用同一参数类型、同一前向，不能否定独立多分支参数化的优化收益 |
| S6 | 低噪声弱变化时随机 ILSR AUC 0.7932，H-id 0.8736 | 原指标主要衡量同场景检索，且伪变化生成有逻辑错误；这些数字不能当作变化状态判别证据 |
| S7/S8 | 折叠相对展开可加速；CPU MATLAB，非 GPU 部署证据 | 本轮只验证点级 ILSR-BN；暂不扩展稠密邻域卷积 |

S6 源码的具体错误需要在 S9 中逐项回归测试：

1. `y = mod(q-1,2)` 与 `y==0 && mod(q,2)==0` 不可能同时成立，额外伪变化从未注入。应改成独立且明确的伪变化标记，记录发生数量、实际扰动范数和标签。
2. `pos = (grpK == grpQ)` 只判断是否来自同一场景，没有约束变化状态。变化检索必须区分同场景正确状态、同场景错误状态和其他场景。
3. 原 `weak_rec` 实际是变化查询是否命中同场景，而非是否命中正确变化类别。新实验必须定义真实变化分类召回与原型检索召回，分别报告。
4. Bootstrap 容器在每个生成种子循环中被覆盖，应保存所有种子及场景的配对结果。置信区间应使用按种子/场景的分层或簇级重采样，而非把相关像素当独立样本。
5. 原报告低噪声弱变化 pseudo-FA 写为 0.4817，原始汇总为 0.1050；新报告一律从结构化结果生成，标清口径，旧数据不混入新指标。
6. S6 `H-ilsr` 是随机矩阵、没有针对任务训练，不能否定经过任务学习的 ILSR。后续必须比较随机、已训练及恒等对照。
7. S5 中欧氏 E-Rep 的固定字典参数化与 E-Plain 的稠密矩阵自由度不同，不能直接作为纯展开收益证据；拟合由 ILSR 产生的目标也天然偏向其函数族。本轮增加非凸任务与中立数据生成。

## 3. 数学基础与核心算子

### 3.1 Lorentz 模型

第一阶段固定曲率为 -1，采用时间坐标在前的列向量：

$$J=\operatorname{diag}(-1,1,\ldots,1),\quad X=(t,z)^\top.$$

$$\mathbb H^d=\{X:X^\top JX=-1,\ t>0\}.$$

Lorentz 内积、距离与未来指向类时锥归一化：

$$\langle X,Y\rangle_L=X^\top JY,\qquad d_L(X,Y)=\operatorname{acosh}(-X^\top JY).$$

$$q(S)=-S^\top JS,\qquad \mathcal N_L(S)=\frac{S}{\sqrt{q(S)}}.$$

归一化只允许作用于 `S(1)>0` 且 `q(S)>0` 的点。非法点必须报错或统计 reject，不能用任意 clamp 掩盖几何错误。计算 q 时优先 FP64 累加；FP32 原始坐标已经丢失的精度无法通过事后转 double 完全恢复。

外部欧氏特征可通过 `Lift(z)=[sqrt(1+||z||²);z]` 进入 Lorentz 空间，但 ILSR-BN 内部始终保持完整 d+1 坐标，不把 Lift 当作指数映射，也不使用切空间中的卷积替代本方法。

### 3.2 基础几何分支

复用原 ILSR 的 Identity、Rotation、Boost 和 Boost-Rotation：

$$L_0=I,\quad L_1=R,\quad L_2=B,\quad L_3=BR.$$

每个 `L_i` 满足 `L_i' * J * L_i = J`，且保持未来时间方向。Rotation 采用 `R=diag(1,U)`，`U∈SO(d)`；Boost 用现有 `lorentz_boost.m`，核对其参数语义，不能将任意矩阵直接称为 Lorentz Boost。

融合权重 `w=softmax(logits)`，非负且和为 1；为便于消融可固定相等权重。训练期与部署期均不允许逐查询动态融合权重，否则一般不能折叠为固定矩阵。

### 3.3 分支统计量

令一个训练 batch 中的完整双曲点为 `X=[x_1,...,x_N]`。每个分支使用训练期统计权重 `a_ij≥0`，并在该分支支持集内归一化：

$$r_i(\mathcal B)=\frac{\sum_j a_{ij}x_j}{\sum_j a_{ij}},\quad \nu_i=\mathcal N_L(r_i),\quad \mu_i=L_i\nu_i.$$

`ν_i` 是输入空间的归一化 Lorentz 重心，`μ_i` 是该分支变换后的重心。因为 `L_i` 是等距线性变换，等价于先计算各分支的输出，再求其重心。这是归一化环境空间加权重心，并非一般的测地 Fréchet 均值。

统计支持必须与分支变换区分：同一 batch、同一统计权重下，所有分支中心存在严格的等距对应关系，简单复制中心化并不能保证多样性。第一轮设置以下统计方案：

- **Shared-support**：各分支相同全批支持，作为退化对照。
- **Distinct-support**：恒等分支不中心化；其余分支分别使用全批支持、高变化证据支持、低变化证据支持。高/低证据由训练时可获取的输入差分强度或固定、已训练的 guide 生成，权重分别取 `p+ε`、`1-p+ε`，例如 ε=1e-3；不可用测试标签或真实类别替代 guide。对于不含双时相的通用任务，使用预先确定的互补特征支持或数据增强支持，确保与任务语义无关的对照。
- 不采用每张影像动态统计作为部署算法。统计支持仅用于训练期计算和训练数据校准，eval 时不重新计算。
- 首轮统计权重由固定规则生成，不反向传播到 guide；记录分支支持有效样本数 `ESS=(sum a)^2/sum(a^2)`，低 ESS 时采用预先定义的全批回退，并统计触发次数。

### 3.4 几何中心化矩阵（关键设计）

设 `μ_i=(t_i,z_i)` 为合法双曲点。完全中心化矩阵为：

$$C(\mu_i)=\begin{pmatrix}t_i&-z_i^\top\\-z_i&I+\frac{z_iz_i^\top}{1+t_i}\end{pmatrix}.$$

它满足 `C(μ_i) μ_i = o=(1,0,...,0)`、`C'JC=J`，且保持未来时间方向。该操作移动几何中心，同时保持分支内部点对测地距离，不是通过普通向量减法完成。

**部分中心化（本轮优先候选）**：完整中心化容易消除各分支的 Boost 差异。令

$$\rho_i=\operatorname{asinh}(\|z_i\|),\qquad u_i=z_i/\|z_i\|,$$

$$\mu_i^{(\eta)}=(\cosh(\eta_i\rho_i),\sinh(\eta_i\rho_i)u_i),\qquad C_i=C(\mu_i^{(\eta)}).$$

当 `||z_i||=0` 时定义 `μ_i^(η)=o`。`η_i∈[0,1]`，0 为不中心化，1 为完全中心化。先比较固定 `η=0,0.5,1`，之后若确有收益再尝试可学习 `η_i`，避免无关超参堆叠。恒等分支始终 `η_0=0`。部分中心化后的重心到原点距离理论上为 `(1-η_i)ρ_i`。

这里的 BN 仅指训练期批自适应几何中心化（batch normalization-inspired）；没有执行标准 BN 的方差归一化，不应把它描述成已实现完整 GyroBN/GyroLBN。完整径向缩放通常不是环境空间线性等距变换，不能直接纳入本折叠公式。

### 3.5 训练前向、冻结统计与部署折叠

训练：

$$Y_i=C_i(\mathcal B)L_iX,\qquad Y=\mathcal N_L\left(\sum_i w_iY_i\right).$$

每个 `Y_i` 本身是合法双曲点，融合是 Lorentz 重心；训练期间不同 batch 的中心统计不同，因此计算不再只是静态矩阵的分支求和。

运行统计：推荐在原输入 Lorentz 环境坐标中累计各分支**未归一化的支持均值**，而不是把每批归一化重心再次当成普通欧氏均值。对每支维护 `rbar_i`，更新

$$\bar r_i\leftarrow (1-\beta)\bar r_i+\beta r_i(\mathcal B).$$

首次有效 batch 初始化；β 先固定为 0.1，再按验证集比较必要的设置。EMA 是明确的统计估计规则，不声称等于精确全训练集重心。对不同支持大小，另保留样本/权重总和用于最终全量校准。`rbar_i` 只随训练数据更新，验证与测试不更新。输入空间统计可以避免变动的 `L_i` 使历史中心处在不一致的变换坐标系。

完成训练与 val 选模后（若选择最终重校准，必须提前确定并在选模流程中一致使用），固定所有学习参数，仅在训练数据上重新累计 `sum(a*x)` 和 `sum(a)`，得到各分支校准 `rbar_i`；然后计算

$$\bar\mu_i=L_i\mathcal N_L(\bar r_i),\quad \bar C_i=C(\bar\mu_i^{(\eta)}).$$

最后折叠：

$$M_{\rm deploy}=\sum_iw_i\bar C_iL_i,$$

$$Y_{\rm deploy}=\mathcal N_L(M_{\rm deploy}X).$$

**折叠证明：** `eval` 时 `w_i, Cbar_i, L_i` 都与当前输入无关，线性分配律给出 `sum_i w_i Cbar_i L_i X = M_deploy X`，两路使用相同归一化，故精确算术下输出完全相同。由于每个变换 `Cbar_i L_i` 是保未来方向的 Lorentz 等距，所有分支输出均位于未来类时锥；正权重和仍在锥内，归一化后为合法双曲点。当权重和为 1 时，由反向 Cauchy–Schwarz 不等式，`q(S)≥1`（精确算术）。因此对所有合法输入成立，不只是采样点。

注意：这里只证明**冻结统计量的 eval 图与 deploy 图等价**，不证明不同 batch 的 train 图与 deploy 图等价。训练期可以在一次 batch 内先计算 M(B) 再一次矩阵乘法，若统计与参数计算图完全一致，其梯度也相同；这属于实现优化，而不是独立的单分支训练对照。

### 3.6 必须先研究的退化条件

对相同支持的两条等距分支，设 `ν` 是共同输入重心，完全中心化后 `C(L_iν)L_iν=o`。令

$$A_i=C(L_i\nu)L_i C(\nu)^{-1}.$$

`A_i` 是固定原点的 Lorentz 等距，因而必有 `A_i=diag(1,U_i)`。所以

$$C(L_i\nu)L_i=\operatorname{diag}(1,U_i)C(\nu).$$

这说明共享支持且完全中心化时，各分支实质上变成共同中心化后的空间旋转；原 Boost 的平移作用可能被消除（不保证所有旋转都相同）。当输入中心与 Boost 方向共线等条件成立时，可能精确抵消。必须用矩阵和任务指标检验退化，而非仅观察分支名称。部分中心化与独立统计支持只是候选解法，尚不保证提升。

另一个限制：eval 的共享正锥映射 `N_L(MX)` 对两点双曲距离非扩张。批统计机制不改变这一部署定理；训练时同一个 batch 的共同映射仍满足相应性质，但跨 batch 不一定是同一个映射。目标应是改善相对检索排序、选择性抑制干扰或训练优化，而不是强行扩大所有距离。

## 4. 方法结构示意

```mermaid
flowchart TD
 X[完整 Lorentz 输入 X] --> I[Identity]
 X --> R[Rotation]
 X --> B[Boost]
 X --> BR[Boost-Rotation]
 R --> C1[分支统计支持1 + 部分中心化]
 B --> C2[分支统计支持2 + 部分中心化]
 BR --> C3[分支统计支持3 + 部分中心化]
 I --> S[正权重 Lorentz 重心融合]
 C1 --> S
 C2 --> S
 C3 --> S
 S --> Y[合法 Lorentz 输出]
```

```mermaid
flowchart LR
 A[训练完成] --> F[冻结训练统计及参数]
 F --> M[离线合并 M = sum w Cbar L]
 X[完整 Lorentz 输入] --> M2[固定矩阵 M 乘输入]
 M --> M2
 M2 --> N[一次 Lorentz 归一化]
 N --> Y[合法 Lorentz 输出]
```

部署端不保存独立分支 BN/中心化、动态统计或融合权重计算；只保存固定 M 与必要几何常量。研究代码中可以保留训练 checkpoint 用于复现，但不计入部署参数。

## 5. MATLAB 实验目录与执行规范

建议单独建立 `models_RepH/Simulation/ILSR_BN/`，通过 MATLAB R2022a 基础函数实现，优先复用 `Simulation/ILSR/core/` 中已验证的几何与梯度函数。不要直接改写历史结果。

```text
models_RepH/Simulation/ILSR_BN/
  README.md
  run_all.m
  core/
    center_boost.m
    partial_center.m
    weighted_mean_lorentz.m
    bn_running_update.m
    ilsrbn_forward.m
    ilsrbn_fold.m
    ilsrbn_backward.m
    cone_certify.m
    metrics_retrieval.m
    ...
  experiments/
    s9_audit_and_regression.m
    s10_geometry_fold.m
    s10b_degeneracy.m
    s11_gradcheck.m
    s11_train_ablation.m
    s13_trained_retrieval.m
    s14_deployment_cost.m
  results/
    s9_summary.txt
    s10_fold.csv
    s10b_degeneracy.csv
    s11_runs.csv
    s11_curves.csv
    s13_retrieval.csv
    s13_pair_delta.csv
    s14_cost.csv
    ...
  figures/
```

`run_all('audit'|'math'|'train'|'task'|'deploy'|'all')` 为建议入口。先运行 audit 与 math，门槛不过不继续训练。S12 留空，表示对称 Boost 独立方向本轮不执行；S14 为新增部署检查，不是原 v1 实验。

统一规范：

- 核心浮点检查用 FP64，部署数值检查再用 FP32；维度先 d=4/8，随后 d=16/32；半径覆盖 0、0.1、0.5、1、2、3、4、6（更大半径仅压力测试）。
- 几何随机种子固定并记录；训练建议 2334—2338，合成数据生成种子另设 8001—8005。场景/样本固定在所有对照组之间共享。
- 每次运行记录配置、数据划分、随机种子、实际训练步数、最优验证轮次、运行环境和结果路径；从 CSV 自动汇总，禁止手填混合口径数字。
- 训练、验证、测试按场景或独立样本组划分；验证用于学习率、模型和温度选择；测试只在配置冻结后一次性评价。冻结特征探针优先使用原训练/验证集，不接触正式遥感 test。
- 不将分支输出范数、梯度非零或折叠加速单独作为精度提升证据。

## 6. S9：历史实验修复与回归检查

**目的：** 排除已有实现和指标错误，建立可靠的对照协议。

1. 读取原 `s5_group_init.m`、`s5_group_pre.m`、`s5_train.m`、`s6_retrieval.m`。将同参数的展开/预合并计算仅保留为数值与梯度一致性检查，另设独立可训练的单矩阵组。
2. 生成一小批已知答案的检索样本：同场景同状态、同场景异状态、异场景三种 key，故意设计 top-1 错状态但同场景的样本；断言场景命中正确而状态命中错误。
3. 显式生成 `is_pseudo = (y==0) & (random_draw < p_pseudo)`，例如 p_pseudo=0.5，保存伪变化向量及范数。断言存在非零伪变化且标签仍为 0；另设无伪变化负对照。
4. 汇总数据按 `gen_seed,scene_id,arm,noise,strength` 保存；同一场景和种子内配对比较。每个 seed 的场景结果单独保存，不能覆盖。
5. 复跑 H-id/H-iso/E-orth/随机 H-ilsr 的修正版合成检索。H-id 与 H-iso 在相同温度和距离下应一致；E-orth 与欧氏恒等应一致。欧氏/双曲差异必须用正确任务指标重新评价。

**验收：** 所有手工构造的指标断言通过；伪变化占比、状态计数与生成设置一致；汇总可由 CSV 复算；标记旧 S6 数据不可用于新状态判别结论。

## 7. S10：新几何算子正确性与严格折叠

### S10a：中心化与折叠

生成 2—4 个不同重心、方差和半径的 batch，比较 `η=0,0.5,1`、共享/独立支持、固定/学习融合权重，以及不同 d 和 batch size（16/32/64）。

逐项计算：

| 检查 | 指标 |
|---|---|
| 分支矩阵合法 | `max(abs(C'*J*C-J))` 与 `max(abs(L'*J*L-J))` |
| 完全/部分中心化 | `d_L(C*mu,o)` 与理论 `(1-η)*rho` 的误差；完全中心化 `max(abs(C*mu-o))` |
| 分支输出合法 | `max(abs(q(Y_i)-1))`、最小时间坐标、非有限点数 |
| 重心融合合法 | `min(q(S))`、最小时间坐标、出锥数 |
| 折叠等价 | `max(abs(Y_eval-Y_deploy))`、相对误差、测地距离矩阵误差 |
| 实际批依赖 | 同一个 probe 点在不同 companion batch 下的输出差；eval 时应不依赖 companion batch |
| 统计冻结 | 同一输入在不同 eval batch 组成/顺序下输出一致；统计缓存不变化 |

必须分别测试训练态、多分支 eval 态、部署态。训练态与部署态不同是允许的；训练态不同本身并不表示有训练收益。

FP64 正常半径（≤2）初始验收目标为坐标最大绝对差 ≤1e-12、相对差 ≤1e-12、无出锥或非有限点；高半径压力测试记录误差增长，不以绝对阈值掩盖条件数问题。FP32 在目标数据范围报告坐标、距离、注意力误差，参考当前项目整网 fold 门槛 2e-4，但本阶段必须独立给出模块可接受范围。对于近零距离，避免直接以 acosh 数值误差判定折叠失败，比较稳定 squared distance 和内积误差。

### S10b：分支是否退化

针对同支持完全中心化，验证 `A_i=C(L_iν)L_i / C(ν)`（MATLAB 矩阵右除）第一行/列是否为 `[1,0,...,0]`，空间块是否正交。设置沿重心方向的 Boost 和非共线 Boost 作为解析正/负控制。

比较 4 种设计：原始 ILSR、共享支持完全中心化、共享支持部分中心化、独立支持部分中心化（每种都保留恒等分支；另做全分支完全中心化的数学退化检查）。

记录分支变换矩阵差异（对尺度等价作归一化）、分支点之间的平均测地距离、对相同输入点对的距离收缩比例、输出有效秩、分支梯度方向余弦，以及不同支持的重心差异、ESS。检查完全中心化是否消除 Boost 贡献，独立统计是否带来有效的而非纯噪声的差异。

可视化：二维 Poincaré/Klein 点分布、各分支中心化前后、收缩比例随半径变化、分支相似度矩阵。注明图示为合成数据。距离非扩张定理不需重复百万点对验证，仅用小规模控制确认实现。

**继续条件：** 几何与折叠通过；新训练算子具有可测的批依赖；至少一种候选设计未退化为重复分支或近恒等。若独立支持全部退化，不进入正式训练。

## 8. S11：核心训练收益消融（RepVGG/DBB 范式）

### 8.1 公平对照原则

本阶段回答“训练期展开是否有效”，不是“能否折叠”。必须区分同参数化计算等价、不同参数化优化收益、不同函数族的表达差异。H-Rep 与同一组参数生成 M(B) 的 H-Rep-Precompute 梯度相等是预期正控制，不得作为否定多分支学习收益的实验。

所有双曲重参数化候选部署端均为同尺寸固定矩阵 M 与一次 `N_L`。同样的部署图不等于相同可达矩阵集合；需另报告参数化约束、训练自由度和可达函数族，不能夸大公平性。

| 实验组 | 训练方法 | 研究目的 |
|---|---|---|
| H-Plain | 独立训练合法锥矩阵 M | 直接单分支对照 |
| H-Plain-C | 单个合法 M + 全批自适应中心化 | 区分单分支中心化收益 |
| H-Rep | 原 ILSR 四分支，不中心化 | 历史结构对照 |
| H-Rep-C-Shared | 四分支，共享统计支持 | 判断独立变换+共同统计作用 |
| H-Rep-C-Distinct | 四分支，独立统计支持、部分中心化 | 主候选 ILSR-BN |
| H-Rep-C-Frozen | 同主候选但中心化统计固定于训练初始校准 | 验证动态批统计贡献 |
| H-Rep-C-Init | 从主候选校准后的等价 M0 开始独立训练 | 排除初始化差异 |
| H-Rep-C-Dup | 相同类型分支、匹配训练自由度或报告实际差距 | 检查单纯增加参数的收益 |
| E-Plain / E-Rep | 欧氏单分支 / 多分支，无批中心化 | 欧氏重参数化基准 |
| E-Plain-C / E-Rep-C | 对应欧氏单/多分支中心化 | 检查是否只是普通批中心化收益 |

先做最小六组（H-Plain、H-Plain-C、H-Rep、H-Rep-C-Shared、H-Rep-C-Distinct、H-Rep-C-Frozen），通过再加 Init/Dup 与欧氏完整对照。η 首先固定 0.5，共享/独立支持一致；η=0/1 为验证阶段消融，不能测试集选取。欧氏中心化采用减去独立支持均值（训练），冻结均值可吸收为 bias（部署）；另可用 Conv/Linear+BN 标准 DBB 作为扩展对照，但不把标准 BN 与只中心化视为完全匹配。

### 8.2 独立单矩阵的合法性（重要）

不能把任意稠密 M 乘 Lorentz 点后直接归一化，也不能仅在训练 batch 上检查 q>0。建议采用以下可执行的全局锥合法性证书与受约束更新。

令 `G=-J=diag(1,-I)`，M 的首行为 `(a,b^T)`。若 `a>||b||`，则对任何非零未来类时向量时间分量保持正。若存在 `λ≥0` 满足

$$M^\top GM-\lambda G\succeq 0,$$

则对 `x^T G x>0`，有 `q(Mx)≥λ q(x)`；取 `λ>0` 可保证严格合法。此为充分证书（相关全局条件可由 S-lemma 研究），不要把数值可行性搜索失败当作不可能性证明。MATLAB 小维度下可对 λ 做一维搜索（最大化最小特征值），并检查第一行条件。更新用回溯线搜索或投影到可行域，记录接受率和步长缩减；FP64 下检查带容差的 PSD 证书，优先使用正裕量。

初始化从一个有严格裕量的正锥矩阵开始；若选择共同的 M0，应保证 H-Rep-C 的初始冻结统计生成的 M0 也满足证书。必要时用与恒等旋转/Boost 的正权重混合构造内点，不能悄悄改动单组初值。直接矩阵若频繁被约束卡住，报告该优化障碍；不能将其失败直接归因于多分支优越性。

可补充一个严格同函数族的对照：固定同一组合法等距矩阵字典，直接优化 simplex 混合权重，与分组分解权重比较；两者可达凸包一致。此对照适合隔离参数化本身，但若加入独立数据依赖中心化，冻结后的矩阵可能超出原字典凸包，因此不能声称与完整 ILSR-BN 的函数族完全一致。最终主报告同时说明“部署图匹配”与“函数族匹配”的证据范围。

H-Plain-C 中对合法 M 的归一化输出求重心，再施加中心化 C；因 `C N_L(MX)=N_L(CMX)`（C 为等距），eval 可将其折入 M，且部署图一致。这提供了只中心化、不多分支的关键对照。

### 8.3 训练任务与数据划分

不再仅拟合 ILSR 自己生成的单个矩阵。设置两个层次：

**任务 A：受控函数拟合（诊断优化，不作为任务性能结论）。** 延续原 S5 的 768/384/384 train/val/test，d=4/8，batch=64，1200 步 Adam。增加中立目标：固定共同可达的字典混合目标与带噪目标；另设 ILSR 目标仅作为正控制。使用同一目标坐标或同一测地损失，在对照间保持一致；欧氏比较需统一目标表示或明确任务不同。记录 clean target 误差与 noisy target 误差，不只报告训练拟合。

**任务 B：非凸分类/检索学习（主要收益判定）。** 构建小型固定架构：输入特征 → ILSR-BN/对照 → 共享读出（例如空间坐标线性分类头；在各 H 组保持相同）→ 二值交叉熵。生成不同场景背景、变化方向、干扰方向以及强/弱变化信号，训练类别判别；可加入一个相同的小型非线性读出作为验证，禁止只给主候选额外容量。另以 S13 的变化原型检索为实际目标。分类任务必须按独立场景划分，避免同场景样本泄漏。先 d=8，若通过再 d=16/32。

训练参数建议：Adam β1=0.9、β2=0.99，统一 epsilon；lr 在 `{1e-3, 3e-3, 1e-2, 3e-2}` 中按相同验证预算选择（若稳定性要求更小，记录扩大网格的理由并对所有组一致实施）。使用共同 mini-batch 顺序、相同头部初值、可控初始输出。至少5个配对训练种子。先进行1200步诊断；若仍未收敛，按提前指定的共同规则增加到3000步。所有组保持相同步数，并单独记录墙钟，避免因某组更慢而少训练。

匹配初始化：优先从同一个已校准 M0 与读出头开始；如果几何分支结构无法严格匹配 M0，至少记录冻结 eval 输出差、初始 loss、半径分布与参数量，并将该对照标记为非完全匹配。不要把所有组“使用相同随机种子”误称为相同初始函数。

### 8.4 梯度与训练统计

实现训练期重心、中心化矩阵、Lorentz 归一化的解析反向传播，复用既有函数；也可以先用中心差分做小维度原型，再实现向量化解析梯度。中心化统计量是训练前向的函数，主候选原则上对输入和学习参数保留梯度；若将统计量 stop-gradient，需要作为明确的对照，而非无声更改。EMA 更新不进入反向计算图。

用中心差分检查 rotation、boost、融合 logits、输入 X（通过合法空间坐标或切向扰动）、中心化相关参数梯度；分别测试 near-origin 和一般位置，避开零范数的不可微表达式或使用连续延拓。FP64 相对误差目标 ≤1e-5（同时用绝对容差处理接近零的梯度）。检查展开与同 batch 预合并在相同参数、相同统计计算路径下的前向和梯度一致。检查真任务损失下各分支梯度，而不是只用 `sum(Y)`。记录梯度范数、分支间余弦、参数变化量与 eval 折叠后的有效矩阵变化。

### 8.5 指标与判定

主指标：任务 B 的验证/测试 AUC、F1、Precision、Recall；任务 A 的坐标 MSE/测地损失。补充：收敛曲线、达到共同阈值的步数、训练时间、训练参数、部署参数、几何合法性、约束回溯率、各分支贡献。阈值规则预先固定（分类概率 >0.5 或明确在 val 上一次校准后锁定，不能测试选阈值）。

主要对比：

- `H-Rep-C-Distinct − H-Rep`：动态几何中心化是否改善原 ILSR。
- `H-Rep-C-Distinct − H-Plain-C`：在已有中心化的前提下，独立多分支是否带来增益。
- `H-Rep-C-Distinct − H-Rep-C-Shared`：不同统计支持是否有额外价值。
- `H-Rep-C-Distinct − H-Rep-C-Frozen`：是否需要训练期批适应。
- `H-Rep-C-Distinct − H-Rep-C-Init`：是否仅为初始化收益。
- `ΔH = H-Rep-C-Distinct − H-Plain-C` 与 `ΔE = E-Rep-C − E-Plain-C`：在可比任务和控制条件下估计几何与多分支的交互差异；不能仅因 ΔH 为正就宣称双曲优越。

报告5种子均值±标准差、逐种子配对差值及置信区间；优先验证集预注册的主对比。建议先以至少4/5配对正向、平均 AUC/F1 改善 ≥0.5个百分点作为继续研究的工程门槛，并要求置信区间及噪声水平支持该趋势；这不是普适统计显著性标准。若只有任务 A 的 MSE 降低、任务 B 无收益，不进入 HRA。

## 9. S13：已训练 ILSR-BN 的变化原型检索（关键任务）

### 9.1 任务生成与压缩

沿用 S6 的合成场景思想，但修复全部问题，模拟 HRA 的 T 查询与 D 原型来源。建议生成每场景 64—256 个对齐双时相特征，变化占比 0.10—0.30。设共同场景向量 h、位置内容 c、真实变化方向 u、独立或相关的观测干扰 a_A/a_B、噪声 ε：

$$F_A=h+c+a_A+\epsilon_A,$$
$$F_B=h+c+y\delta u+a_B+\epsilon_B.$$

使用同一数据生成实现构造 `T=(F_A+F_B)/2` 或固定的拼接投影，`D=F_B-F_A`（可保留符号与绝对差的独立对照，但所有组相同）。注意：纯平均 T 可能天然弱化变化信号，因此需将 T/D 的可分性作为诊断，避免人为设计只利于某一几何。对 `y=0` 的部分位置加入幅值与真实变化相当的伪变化干扰，并明确保存 `is_pseudo`。噪声水平 `{0.20,0.35,0.70}`，真实变化强度 `{0.25,0.90}`；同时构造干扰方向与变化方向部分重合的困难设置，而非只在完全正交的有利条件下测试。

先做低噪声与中噪声、弱/强变化最小组合，确认有效再扩展全网格。每个生成种子独立 train/val/test 场景（例如 120/40/60）。所有模型共享同一生成场景。支持权重由固定 guide 或训练集拟合的同一轻量 guide 提供，不使用真实类别作为模型输入。可额外做 oracle 分配上界，只用于诊断，绝不计为候选结果。

按局部网格或预先固定的区域生成每格两个原型：权重 p 与 1-p。使用同一原型池化方式（第一轮 Euclidean chart 加权后 Lift 或当前 HRA 的 Lorentz 池化，必须全组一致），保持完整 Q、固定 KV 数量。主比较可设 64 个 query 和 16 个原型的小规模版本；随后检查接近 HRA 的压缩预算。记录原型的软分配权重和由训练/评价标签计算的纯度（标签只用于监督和评价，不参与推理生成）。

### 9.2 数据流及学习目标

```text
F_A,F_B → 固定 T/D 特征构造
         → 共享投影 + Lorentz Lift
         → 完整 Q 与压缩 K（固定压缩策略）
         → 待比较几何算子（恒等/ILSR/ILSR-BN 等）
         → 双曲距离注意力 → 原型状态证据 → 二值预测
```

首先仅在压缩之后变换 K，并对完整 Q 使用相同的几何参数和统计规则（不是仅给 K 额外分支）。对训练时 Q/K 分布差异，首轮采用明确的**共同统计来源**：每次统计采样对 Q、K 数量进行平衡，从当前训练 batch 合并构造共同支持；之后将同一个 M(B) 应用于 Q 和 K。由于 Q 数量远大于 K，不应直接无权拼接导致 Q 支配统计。使用等量采样或分别归一化后 1:1 加权，固定规则。若以后考虑 Q/K 独立统计，必须承认部署矩阵变为两个，距离非扩张比较也不再适用于共同映射，并另作独立消融，本轮不做。

注意力公式：

$$A_{ij}=\operatorname{softmax}_j\left(-\frac{d_L^2(Q'_i,K'_j)}{2\tau^2}\right).$$

可使用原型的 guide 占据率 `p_K`（推理可得）作为值，计算 `s_i = Σ_j A_ij p_Kj`，用真实变化标签训练 BCE。若加入与 HRA 更相近的 V 读出，所有组必须共享相同 V 与读出方式。不能用真实 key 状态直接作为推理值；真实状态仅用于监督/评价。训练梯度必须确实传递到 ILSR-BN 几何参数。τ 在各组采用同一学习/校准规则，仅用 train/val，不在 test 按噪声重新调参。

### 9.3 对照组及指标

最小对照：H-id、H-iso（理论负控制，共享等距）、随机 H-Rep、已训练 H-Rep、H-Plain-C、已训练 H-Rep-C-Distinct、E-Rep-C；必要时补 H-Plain、H-Rep-C-Shared/Frozen。固定 Q/K 原型预算、数据、温度规则和读出头。H-id/H-iso 的纯距离排序必须相同。所有可训练组同等优化预算。

区分三类指标：

1. **变化分类：** `s_i` 对真实 y 的 AUROC、AUPRC、F1、Precision、Recall；弱变化召回为弱变化真阳性中预测为变化的比例；伪变化误检率为 `is_pseudo & y==0` 中预测变化的比例（另报普通背景误检率）。
2. **原型检索：** 仅对能够根据评价标签定义状态的原型计算状态检索。可用固定纯度门槛如 ≥0.75 或 ≤0.25 判定明确变化/背景，模糊原型单独统计覆盖率，避免丢弃样本后虚增性能。若采用软纯度，使用软相关性或明确的同状态规则。分别报告同场景命中率、同状态 top-1、同场景且同状态 top-1、正确状态注意力质量；不能把场景命中率当变化召回。
3. **几何诊断：** 正确/错误原型距离、相对间隔 `d_wrong-d_correct`、注意力熵、半径与收缩比分布、guide 纯度、扰动强度、训练后 M 的变化。对相同映射验证非扩张，关注正确状态与错误状态的相对距离是否改善，而非所有距离是否增大。

每个生成 seed 的所有测试场景保存逐场景结果；按 seed 与场景配对 bootstrap，至少1000次，报告差值95%区间及种子间一致性。类别分布和场景大小不均衡时同时报告 pooled 与 scene-macro 指标，并说明聚合口径。

**继续条件：** 相对已训练 H-Rep 与 H-Plain-C，主候选在修正后的变化状态任务中有一致正向证据，弱变化 Recall 不因总体 AUC 上升而明显下降，伪变化误检没有系统性恶化。若仅在一种刻意有利的合成分布有效，则仅支持该条件下的机制，不支持一般变化检测结论。

## 10. S14：冻结统计、部署成本及泛化检查

固定训练完成后的候选与单分支对照，分开测：多分支 eval、折叠 deploy、直接单矩阵训练部署。对每组以完全相同的输入、dtype、设备和计时协议进行测试。

- 维度 d=8/16/32，token N=256/1024/4096，以及当前 HRA 参考 Q+K=5664（Q=5440、K=224；执行前核实最新配置）。
- 单矩阵部署参数为 `(d+1)^2`，d=32 时为1089个系数；N=5664 的额外矩阵乘 MAC 为6,168,096，另计 Lorentz 归一化与距离计算。若替换原投影而非附加层需重新核算，不能直接沿用额外开销数字。
- CPU MATLAB 使用 `timeit`、固定线程/负载条件并多次测量，报告中位数及离散程度；预计算 M 的时间单列，不能计入每个样本的推理。
- 统计训练参数（含几何分支、η 等可学习参数）、训练统计缓存（非参数，单列）、训练算子 MAC、推理 MAC、矩阵融合时间、内存/临时张量。训练与部署参数比以算子和整网范围分别说明；本轮不人为增加分支以追求倍数。
- 冻结后换 batch size、batch 组成与样本顺序，检查输出一致；模拟训练/验证分布漂移，比较冻结统计与训练数据重校准（只使用 train）对性能的影响。不能在 test 重新估计中心。

CPU 加速仅说明 MATLAB 实现相对展开的成本，不代表 RTX5090 加速。部署图相同结构应当接近相同成本；相对原 HRA 的额外延迟需未来 PyTorch GPU 实测。

## 11. MATLAB 核心代码参考（待执行验证）

以下为建议实现草案，不是已经运行过的代码。使用原 ILSR 函数前核实其接口、曲率和列向量约定。

### 11.1 Lorentz 归一化与几何中心化

```matlab
function Y = normalize_lorentz_checked(S)
    Sd = double(S);
    q = Sd(1,:).^2 - sum(Sd(2:end,:).^2,1);
    if any(~isfinite(Sd(:))) || any(Sd(1,:) <= 0) || any(q <= 0)
        error('ILSRBN:InvalidCone','Invalid future timelike vector');
    end
    Y = cast(Sd ./ sqrt(q), 'like', S);
end
```

```matlab
function [C, mu_eta] = center_boost(mu, eta)
    % mu: legal Lorentz point, column vector; eta in [0,1]
    assert(eta >= 0 && eta <= 1);
    z = mu(2:end); d = numel(z);
    r = norm(z);
    rho = asinh(r);
    if r == 0
        ze = zeros(d,1,'like',mu);
    else
        ze = (sinh(eta*rho)/r) * z;
    end
    te = cosh(eta*rho);
    mu_eta = [te; ze];
    C = [te, -ze'; -ze, eye(d,'like',mu) + ze*ze'/(1+te)];
end
```

### 11.2 分支统计与多分支前向

```matlab
function r = weighted_input_mean(X, a)
    a = reshape(a,[],1);
    assert(numel(a)==size(X,2) && all(isfinite(a)) && all(a>=0));
    s = sum(a);
    assert(s>0,'Empty support');
    r = X * (a/s);
end
```

```matlab
function [Y, M, S] = forward_ilsrbn(X, L, w, eta, rlist)
    % rlist{i}: training-batch mean or frozen training-data mean.
    % The caller owns training/eval state and running-statistic updates.
    % eta(1)=0 for the uncentered identity branch.
    assert(all(w>=0) && abs(sum(w)-1)<1e-6);
    m = size(X,1);
    M = zeros(m,m,'like',X);
    S = zeros(size(X),'like',X);
    for i=1:numel(L)
        if eta(i)==0
            C = eye(m,'like',X);
        else
            nu = normalize_lorentz_checked(rlist{i});
            mu = L{i}*nu;
            C = center_boost(mu,eta(i));
        end
        Li = C*L{i};
        M = M + w(i)*Li;
        S = S + w(i)*(Li*X);
    end
    Y = normalize_lorentz_checked(S);
end
```

### 11.3 折叠检查（固定统计）

```matlab
[Y_eval, M, ~] = forward_ilsrbn(X, L, w, eta, rbar);
Y_deploy = normalize_lorentz_checked(M*X);
err_abs = max(abs(Y_eval(:)-Y_deploy(:)));
err_rel = err_abs / max(max(abs(Y_eval(:))),1e-12);
q = double(Y_deploy(1,:)).^2 - sum(double(Y_deploy(2:end,:)).^2,1);
assert(all(Y_deploy(1,:)>0));
assert(max(abs(q-1))<=1e-10); % double, normal radii only
assert(err_abs<=1e-12 && err_rel<=1e-12); % FP64 normal range
```

上述示例同时构造 M 便于验证，正式部署函数只接收固定 M 和 X。实际训练中，若选择预合并矩阵计算必须保持统计量梯度；不得把统计更新、缓存或几何检查误写成切断任务梯度的操作。对 FP32 要另设合理误差标准，不能照搬 double 断言。

## 12. 阶段验收与止损

| 阶段 | 必须完成 | 不通过时 |
|---|---|---|
| A：S9 | 修正生成与指标，手工回归检查通过 | 停止后续，先修代码 |
| B：S10 | 各分支合法、eval/deploy 等价、统计冻结、明确 FP32 边界 | 修复几何/数值，不靠 clamp 掩盖 |
| C：S10b | 找到不完全抵消、可测批依赖的候选 | 停止该参数化或更换统计支持，避免堆分支 |
| D：S11 | 非凸学习任务中有超越原 ILSR 与中心化单分支的配对证据 | 检查约束优化公平性；若仍无收益，停止 ILSR-BN 主线 |
| E：S13 | 正确变化检索改善，弱变化/伪变化无系统性恶化 | 不接入 HRA；区分通用训练收益与任务不适配 |
| F：S14 | 部署图等价、成本可解释，冻结统计泛化可接受 | 不宣称轻量收益；必要时停止部署方向 |

不强求所有合成任务都提升；若成功仅在部分条件，应据实缩小方法主张。若统计中心化只改善单分支，且多分支无额外收益，则可研究几何中心化本身，但不能把结果包装成结构重参数化创新。若只获得折叠精度与相对未折叠加速，仍属于正确的部署变换，而不是精度创新。

## 13. 后续接入 CASA-CD 的条件与最小路线（本轮不执行）

S11/S13 通过后，优先从训练集提取冻结 HRA 的真实 T/D 特征进行探针，保持独立验证数据。先核实该轮实际 HRA 的原型压缩顺序、Q/K 投影、head_dim、token 数与冻结统计分布。仅改 Q/K 投影后的 Lorentz 变换，V、guide、压缩、注意力、回写与 TAR/DCR 保持不变。建议先比较原 HRA、HRA+单矩阵中心化对照、HRA+ILSR、HRA+ILSR-BN，使用相同部署预算与协议；至少 SYSU、LEVIR 配对多种子验证，后续方案确定后再正式四库测试。

如果需要证明双曲几何贡献，应再加入匹配的欧氏重参数化/中心化对照。若收益来自额外矩阵、普通统计或训练预算差异，应明确归因。部署阶段需验证完整四级输出、首级预测一致性、RTX5090 batch1/实际 batch 下的延迟、吞吐、峰值显存及包含几何逐元素操作的计算成本。

## 14. 文献与仓库依据

以下文献用于设计借鉴，不表示它们已经证明本文候选 ILSR-BN 的有效性，也不支持未经查新的首创声明。

- RepVGG，CVPR 2021：[论文 PDF](https://arxiv.org/pdf/2101.03697)；[GitHub](https://github.com/DingXiaoH/RepVGG)。重点为同部署结构、分支 BN 与折叠消融。
- DBB，CVPR 2021：[论文 PDF](https://arxiv.org/pdf/2103.13425)；[GitHub](https://github.com/DingXiaoH/DiverseBranchBlock)。重点为线性分支与独立 BN 对照、Init/Dup 消融。
- Fully Hyperbolic Neural Networks，ACL 2022：[论文 PDF](https://aclanthology.org/2022.acl-long.389.pdf)；[正式页面](https://aclanthology.org/2022.acl-long.389/)；[GitHub](https://github.com/chenweize1998/fully-hyperbolic-nn)。重点为 Lorentz 变换。
- Fully Hyperbolic Convolutional Neural Networks for Computer Vision，ICLR 2024：[论文 PDF](https://arxiv.org/pdf/2303.15919)；[GitHub](https://github.com/kschwethelm/HyperbolicCV)。重点为 Lorentz 重心与几何归一化。
- GyroBN，ICLR 2025：[会议论文页面](https://proceedings.iclr.cc/paper_files/paper/2025/hash/fb19caf91f4966e426026685028cb73a-Abstract-Conference.html)。重点为流形批统计；具体方差缩放并未照搬。
- Lorentzian Residual Neural Networks，KDD 2025：[论文 PDF](https://arxiv.org/pdf/2412.14695)；[GitHub](https://github.com/Graph-and-Geometric-Learning/LResNet)。重点为 Lorentz 重心融合。
- Intrinsic Lorentz Neural Network，ICLR 2026：[论文 PDF](https://arxiv.org/pdf/2602.23981)；[GitHub](https://github.com/Longchentong/ILNN)。重点为内在几何变换及 GyroLBN。
- CASA-CD 固定历史证据：[ILSR 仿真结论](https://github.com/YuqiWang-code/CASA-CD/blob/dc4c4ac33e07c4d018dca39acdf9c9274f15e63a/models_RepH/docs/temporary/ILSR/ILSR_仿真结论.md)、[S5 仿真源码](https://github.com/YuqiWang-code/CASA-CD/blob/dc4c4ac33e07c4d018dca39acdf9c9274f15e63a/models_RepH/Simulation/ILSR/experiments/s5_train.m)、[S6 仿真源码](https://github.com/YuqiWang-code/CASA-CD/blob/dc4c4ac33e07c4d018dca39acdf9c9274f15e63a/models_RepH/Simulation/ILSR/experiments/s6_retrieval.m)、[S6 原始汇总](https://github.com/YuqiWang-code/CASA-CD/blob/dc4c4ac33e07c4d018dca39acdf9c9274f15e63a/models_RepH/Simulation/ILSR/results/s6_summary.txt)。

## 15. 本地模型执行任务及最终交付

请在开始前阅读项目 AGENTS.md、`models_RepH/README.md`、历史 ILSR 研究设计、仿真结论及 S5/S6 源码，复核本文中的数学公式、约束与反例。优先执行 S9、S10、S10b，再按验收结果推进 S11/S13/S14；不要未经验证直接接入主线，也不要同时开展对称 Boost 或其他新模块。

交付：完整 MATLAB 源码、一键运行入口、每项实验的原始 CSV/TXT、必要机制与曲线图、实际环境与运行记录，以及一份结论报告。结论应分别回答：折叠是否成立、批自适应是否有效、多分支是否有独立收益、双曲是否优于公平欧氏对照、是否适合 HRA、哪些结果否定了假设。若失败应保留全部结果并说明停止原因，不自动扩展无关模块或反复调整测试口径。

**当前状态：本文是研究方案，不是 MATLAB 实验完成报告。所有新增结果、性能收益与安全范围均待实际验证。**
