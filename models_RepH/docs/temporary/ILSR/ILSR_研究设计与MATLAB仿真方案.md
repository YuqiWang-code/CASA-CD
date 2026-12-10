# ILSR：内在洛伦兹结构重参数化——数学设计、MATLAB 仿真与 CASA-CD 验证方案

**Intrinsic Lorentz Structural Re-parameterization（暂定名称）**  
日期：2026-12-10  
定位：科研设计与执行说明；尚未形成已验证方法或正式实验结论。

## 0. 总体结论与研究目标

本研究拟在 Lorentz 双曲模型中构建一种真正具有几何意义的结构重参数化：训练阶段采用多个合法的双曲几何变换分支，使用洛伦兹重心完成融合；部署阶段将多个分支的参数合并为一个保持未来类时锥的矩阵，并保留一次洛伦兹归一化。训练与部署在实数运算中严格等价。

优先研究 **等距变换分支 + 正权重洛伦兹重心 + 环境空间矩阵折叠**，不以超平面法向量叠加为主路线。前者每个分支的输出都位于双曲流形，且具有简洁的等价折叠证明。后者一般只能折叠超平面内积，不能直接折叠完整非线性距离，合并后的法向量还可能不合法。

研究必须同时回答以下问题：

1. **几何正确性：** 输入、各几何分支输出、融合结果和部署输出是否均满足 Lorentz 上半支约束？
2. **等价性：** 能否在不拟合、不蒸馏、不重新训练的情况下，把展开态转换为单路部署算子？
3. **学习有效性：** 在相同部署函数族下，多分支参数化是否真正改善训练、泛化或变化证据检索？
4. **几何贡献：** 收益是否来自双曲几何，而非单纯增加训练参数、调整学习率或改变特征尺度？
5. **部署价值：** 折叠后是否消除分支开销，且在实际任务上仍具有合理的参数量、延迟和显存？

**实施顺序：数学证明与反例 → MATLAB 数值和学习仿真 → PyTorch 单算子 → HRA 单位置接入 → 有证据后扩展到 TAR/DCR。** 不建议直接替换整网训练。

---

## 1. 研究背景与现有工作边界

### 1.1 CASA-CD 当前探索线

依据仓库 `main` 在 2026-12-10 查阅时的目录与源码（目录树 SHA `93ce41ef27c5bd4e890bfc4659c82d0f0c946a5d`）：

- [models_RepH/README.md](https://github.com/YuqiWang-code/CASA-CD/blob/main/models_RepH/README.md)
- [str_lrepopt.py](https://github.com/YuqiWang-code/CASA-CD/blob/main/models_RepH/Code/model/str_lrepopt.py)
- [Simulation/](https://github.com/YuqiWang-code/CASA-CD/tree/main/models_RepH/Simulation)
- [Run2 协议与配置](https://github.com/YuqiWang-code/CASA-CD/tree/main/train_scripts/CASA-LRepExpand/Run2)

LRepExpand 当前是“卷积/BN/低秩/方向投影等加性分支 → 共享 Lorentz Anchor”。分支折叠依赖常规线性代数；Anchor 使用带模长截断的 sinhc 径向变换，只输出空间坐标。它不是本方案要求的完整 Lorentz 坐标上的多分支几何变换。源码中的 Fan、Boost 命名也不自动意味着真正的双曲超平面距离或 Lorentz 等距变换。

LRepExpand Run2 的三组为 REPARAM、LREPEXPAND、LREPEXPAND_HRA。配置中的主干为 `cg` TAR + `manifold` HRA，Lorentz 原型池化与 Lorentz 聚合，SYSU/LEVIR 两库、seed 2334/2335。现有 LRepExpand 的正式训练结果未在本次设计中重新核验，不以其效果已经成立为前提。历史 `Simulation/` 中的 log→切空间→exp 仿真及其中的中点负控制只对该函数族成立，不能直接否定 ILSR 采用的环境空间归一化矩阵族。

### 1.2 本研究中“内在”的具体定义

本文采用操作性定义：输入和分支输出是完整的 Lorentz 点；分支是由 Lorentz 度量约束的几何映射；融合使用 Lorentz 归一化重心；折叠不经过 log/exp 切空间变换。部署算子可以用环境空间矩阵乘法实现，这并不意味着它是普通欧氏切空间算子。

应注意：环境空间中的加权和本身不位于单位双曲面，而位于未来类时锥内；折叠也发生在矩阵参数空间中。不能写成“所有中间张量都在双曲面上”，也不能把该方案表述为微分几何严格术语下的坐标无关内在构造。它是在 Lorentz 模型中直接进行流形保持变换和几何融合的方法。

### 1.3 主要参考文献

| 工作 | 发表信息 | PDF / 页面 / 代码 | 借鉴内容 |
|---|---|---|---|
| Fully Hyperbolic Neural Networks（FHNN） | ACL 2022 | [PDF](https://aclanthology.org/2022.acl-long.389.pdf) · [正式页面](https://aclanthology.org/2022.acl-long.389/) · [GitHub](https://github.com/chenweize1998/fully-hyperbolic-nn) | Lorentz rotation、boost；合法几何变换 |
| Lorentzian Residual Neural Networks（LResNet） | KDD 2025 | [PDF](https://arxiv.org/pdf/2412.14695) · [项目主页](https://graph-and-geometric-learning.github.io/projects/lresnet) · [GitHub](https://github.com/Graph-and-Geometric-Learning/LResNet) | 加权 Lorentz 重心融合 |
| RepVGG | CVPR 2021 | [PDF](https://openaccess.thecvf.com/content/CVPR2021/papers/Ding_RepVGG_Making_VGG-Style_ConvNets_Great_Again_CVPR_2021_paper.pdf) · [正式页面](https://openaccess.thecvf.com/content/CVPR2021/html/Ding_RepVGG_Making_VGG-Style_ConvNets_Great_Again_CVPR_2021_paper.html) · [GitHub](https://github.com/DingXiaoH/RepVGG) | 训练多分支与同部署结构的单分支训练对照，Table 6/7 |
| Diverse Branch Block（DBB） | CVPR 2021 | [PDF](https://openaccess.thecvf.com/content/CVPR2021/papers/Ding_Diverse_Branch_Block_Building_a_Convolution_as_an_Inception-Like_Unit_CVPR_2021_paper.pdf) · [正式页面](https://openaccess.thecvf.com/content/CVPR2021/html/Ding_Diverse_Branch_Block_Building_a_Convolution_as_an_Inception-Like_Unit_CVPR_2021_paper.html) · [GitHub](https://github.com/DingXiaoH/DiverseBranchBlock) | 分支多样性、初始化后折叠、重复分支对照 |
| Intrinsic Lorentz Neural Network（ILNN） | ICLR 2026 | [PDF](https://arxiv.org/pdf/2602.23981) · [正式页面](https://proceedings.iclr.cc/paper_files/paper/2026/hash/aefb164890f80762128efc135205a308-Abstract-Conference.html) · [GitHub](https://github.com/Longchentong/ILNN) | 超平面投影与非线性折叠的边界 |
| Fast and Geometrically Grounded Lorentz Neural Networks | 2026，前期核实为预印本 | [PDF](https://arxiv.org/pdf/2601.21529) · [预印本页面](https://arxiv.org/abs/2601.21529) | 几何参数预计算；与真正多分支折叠的区别 |
| Birkhoff’s version of Hilbert’s metric and its applications in analysis | Lemmens & Nussbaum，基础理论 | [公开版本](https://arxiv.org/abs/1304.7921) · [出版社](https://ems.press/books/irma/200/3823) | 正线性映射对射影距离的非扩张性 |
| Hilbert’s projective metric on Lorenz cones and Birkhoff formula for Lorentzian compressions | 2007，Linear Algebra and its Applications | [正式页面](https://www.sciencedirect.com/science/article/pii/S0024379507000183) | Lorentz 锥射影距离及压缩性质 |

本方案是在这些已知算子上提出的候选组合与验证设计。不能把单纯的矩阵加法恒等式、Lorentz 重心或等距变换本身作为首创。尚需检索 Lorentz cone positive maps、projective hyperbolic layers、mixture of Lorentz isometries、hyperbolic structural reparameterization 等相邻方向。

---

## 2. 数学基础与统一符号

第一阶段固定曲率为 −1，不同时学习曲率。设内在维数为 d，环境坐标维数为 m=d+1，列向量约定：

$$J=\mathrm{diag}(-1,1,\ldots,1),\qquad \langle X,Y\rangle_L=X^\top JY.$$

$$\mathbb H^d=\{X=(t,z): X^\top JX=-1,\ t>0\}.$$

其中 $z\in\mathbb R^d$，$t=\sqrt{1+\|z\|^2}$，时间坐标与遥感 T1/T2 时相无关。

从普通特征进入 Lorentz 空间时优先沿用 HRA 的直接提升：

$$\operatorname{Lift}(z)=(\sqrt{1+\|z\|^2},z).$$

它与原点指数映射不同。仅在构造指定测地半径的测试样本时使用：

$$X=(\cosh\rho,\sinh\rho\,u),\quad \|u\|=1.$$

距离定义：

$$d_L(X,Y)=\operatorname{arcosh}(-X^\top JY).$$

未来类时锥（开锥）：

$$\mathcal C^+=\{S=(s_0,s):s_0>\|s\|\}.$$

对于 $S\in\mathcal C^+$，定义归一化：

$$\mathcal N_L(S)=\frac{S}{\sqrt{-S^\top JS}}.$$

这会把同一条未来类时射线上的点映射到双曲面的唯一交点，而不是欧氏 L2 归一化，也不是简单丢弃时间坐标后重新 Lift。

---

## 3. ILSR 核心算子设计

### 3.1 第一版：Identity、Rotation、Boost 三分支（理论最小原型）

```mermaid
flowchart TB
    X[完整 Lorentz 输入 X] --> I[恒等分支 I X]
    X --> R[旋转分支 R X]
    X --> B[Boost 分支 B X]
    I --> S[正权重 Lorentz 环境坐标求和]
    R --> S
    B --> S
    S --> N[一次 Lorentz 归一化]
    N --> Y[合法 Lorentz 输出 Y]
```

**Identity 分支：** $L_0=I_m$，提供保留输入的归纳偏置（不是独立的强制恒等残差）。

**Rotation 分支：** 令 $U\in SO(d)$，定义

$$R=\begin{bmatrix}1&0\\0&U\end{bmatrix}.$$

该分支改变空间方向，不改变相对原点的测地半径，也不改变任意两点之间的双曲距离。

训练时可使用可学习 Givens 平面旋转，或由反对称矩阵 $A=-A^\top$ 构造 Cayley 变换：

$$U=(I-A)^{-1}(I+A).$$

Cayley 参数化在有限参数下正交且行列式为 +1，但不覆盖含特征值 −1 的全部旋转；这是表达边界，不影响合法性。MATLAB 使用线性方程求解，不显式计算逆矩阵。

**Boost 分支：** 令方向 $u$ 为单位向量，rapidity（快度）为 $\eta$，则

$$B(\eta,u)=\begin{bmatrix}
\cosh\eta & \sinh\eta\,u^\top\\
\sinh\eta\,u & I_d+(\cosh\eta-1)uu^\top
\end{bmatrix}.$$

它联合变换时间和空间坐标，可以改变相对固定原点的测地半径，但本身仍是等距变换。为避免 $u=0$ 的除法，可用无约束向量 $b=\eta u$ 的连续形式：

$$B(b)=\begin{bmatrix}
\cosh r & \mathrm{sinhc}(r)b^\top\\
\mathrm{sinhc}(r)b & I_d+\mathrm{coshc}(r)bb^\top
\end{bmatrix},\quad r=\|b\|.$$

其中 $\mathrm{sinhc}(r)=\sinh(r)/r$，$\mathrm{coshc}(r)=(\cosh(r)-1)/r^2$，在零点分别取 1 和 1/2。若需要限制快度，必须约束完整的 $b$，不可只截断 sinh/cosh 的自变量而继续使用原向量。

### 3.2 可训练的展开版本：ILSR-4（候选）

三分支最小原型用于验证定理，并不保证训练参数量大于部署参数。实际学习实验采用四个可学习几何分支加一个恒等分支：

- $L_0=I_m$；
- $L_1=B(b_1)R(A_1)$；
- $L_2=B(b_2)R(A_2)$；
- $L_3=R(A_3)B(b_3)$；
- $L_4=R(A_4)B(b_4)$。

每个 $L_i$ 保持 Lorentz 度量和上半支。两个排列的完整函数族其实相同（可以重新参数化），不能以次序不同为由宣称独立几何知识。它们主要构成多个独立参数化路径。后续需通过旋转-only、boost-only 以及重复分支对照证明是否具有不同学习作用。不要加入无依据的附加损失。

融合权重由训练参数 $\alpha_i$ 生成：

$$w_i=\frac{e^{\alpha_i}}{\sum_j e^{\alpha_j}},\quad w_i>0,\quad \sum_iw_i=1.$$

权重对所有输入样本和像素相同，不是动态门控；否则一般无法预计算固定部署矩阵。

建议初始化：各几何分支接近单位变换，小幅非零扰动；恒等分支权重可较大，但不要把其他分支初始化成严格零权重。对称初始化可能导致分支梯度相同，不能误把分支差异为零当成数值问题。对照使用匹配的初始融合矩阵。

在 d=32 时，单个完整旋转+boost 的自由参数数为 $d(d-1)/2+d=528$；四个分支共 2112，再加五个融合 logits，共 2117。部署使用一个 33×33 矩阵，共 1089 个存储系数，训练/部署比约 1.94×（不计固定缓冲量；有一个 softmax 公共偏置冗余自由度）。这是仅针对新算子的账本，不能据此宣称整网参数减少或速度提升。

| d | 训练自由参数存储（ILSR-4） | 部署矩阵系数 | 训练/部署比 |
|---:|---:|---:|---:|
| 8 | 149 | 81 | 1.84× |
| 16 | 549 | 289 | 1.90× |
| 32 | 2117 | 1089 | 1.94× |
| 64 | 8325 | 4225 | 1.97× |

注意：完整 Cayley 旋转求解属于训练期额外开销，应每次权重更新后每分支计算一次，不应为每个像素重复构造矩阵。部署只保存折叠矩阵。

### 3.3 训练前向与部署前向

训练时：

$$X_i=L_iX,\quad S=\sum_{i=0}^{k}w_i X_i,\quad Y_{\mathrm{train}}=\mathcal N_L(S).$$

部署时：

$$M=\sum_{i=0}^k w_i L_i,\qquad Y_{\mathrm{deploy}}=\mathcal N_L(MX).$$

```mermaid
flowchart LR
    subgraph T[训练展开态]
        X1[Lorentz X] --> L1[多个合法 Lorentz 变换]
        L1 --> W[固定可学习正权重求和]
        W --> N1[同一 Lorentz 归一化]
        N1 --> Y1[Lorentz Y]
    end
    subgraph D[部署合并态]
        X2[Lorentz X] --> M[单矩阵 M]
        M --> N2[同一 Lorentz 归一化]
        N2 --> Y2[Lorentz Y]
    end
    L1 -.离线合并参数.-> M
```

部署只有一次环境空间矩阵乘法与一次几何归一化。它不是单个 Lorentz 等距矩阵，也不保证比原来的欧氏线性层更快。保留归一化是严格几何要求，不是可随意删除的激活函数。

---

## 4. 必须完成的数学证明与反例

### 4.1 定理 1：合法几何分支

若 $L_i^\top J L_i=J$ 且 $L_i$ 保持时间方向，则对 $X\in\mathbb H^d$：

$$ (L_iX)^\top J(L_iX)=X^\top JX=-1.$$

同时 $(L_iX)_0>0$，因此每个分支输出都在上半支。Rotation 与 Boost 的闭式矩阵满足上述条件，矩阵乘积也满足。数学推导应分别展开验证并给出代码误差。

### 4.2 定理 2：正权重融合合法性

令 $X_i=(t_i,z_i)\in\mathbb H^d$，$w_i\ge0$ 且至少一个大于零，则

$$S_0=\sum_iw_it_i>\sum_iw_i\|z_i\|\ge\left\|\sum_iw_iz_i\right\|.$$

所以 $S\in\mathcal C^+$，归一化分母严格大于零。并且由于双曲距离满足 $-\langle X_i,X_j\rangle_L=\cosh d_L(X_i,X_j)\ge1$：

$$-\langle S,S\rangle_L=\sum_{ij}w_iw_j\cosh d_L(X_i,X_j)\ge(\sum_iw_i)^2=1.$$

因此在精确实数运算中，归一化分母不小于 1；若浮点计算出现接近零或负数，应诊断抵消误差或非法输入，不可简单 clamp 成合法值并声称证明成立。

### 4.3 定理 3：严格折叠等价性

$$\sum_i w_iL_iX=\left(\sum_iw_iL_i\right)X=MX.$$

由于两条路径使用完全相同的归一化，所以 $Y_{\rm train}=Y_{\rm deploy}$。此处训练态指已经固定权重的多分支前向，而不是优化器正在更新权重时对整个训练过程的等价替换。

合并矩阵 M 仍将未来类时锥映射到自身，但一般不满足 $M^\top JM=J$。因此需要使用 $\mathcal N_L(MX)$ 而非直接输出 MX。映射对 M 的任意正比例缩放不变，应在训练参数化和统计中处理这一尺度自由度。

### 4.4 定理 4：共享算子的非扩张限制（本研究最重要的约束）

未来 Lorentz 锥上的 Hilbert 射影距离定义为 $d_H(x,y)=\log(\beta/\alpha)$，其中 $\alpha y\preceq x\preceq\beta y$ 为锥序下的最紧界。对归一化双曲点，在此定义约定下有 $d_H=2d_L$。例如通过等距变换把 y 移到原点，极值是 $e^{-d_L}$ 与 $e^{d_L}$。

若 M 是正线性锥映射（保持锥序），对上述不等式施加 M 后仍成立，故

$$d_H(Mx,My)\le d_H(x,y).$$

归一化不改变射线，因此

$$d_L(\mathcal N_L(MX),\mathcal N_L(MY))\le d_L(X,Y).$$

这适用于 ILSR 的正权重等距矩阵组合，且同一个 M 必须作用于两个点。它不意味着所有距离同倍率缩小；可能产生方向相关的距离收缩和检索排序变化。也不意味着语义分类一定变差。ILSR 的合理假设应是 **选择性抑制无关方向、保留有效相对距离和改善排序**，而不是凭空扩大双曲距离。若任务需要距离扩张，本算子族存在根本限制。

### 4.5 必做负控制

| 编号 | 错误/受限情况 | 应观察到的结果 |
|---|---|---|
| N1 | 仅应用一个共同 Lorentz 等距变换 | 任意 Q/K 距离与注意力不变（数值误差除外） |
| N2 | 加权平均等距矩阵后直接输出 MX，不归一化 | 一般不满足双曲面约束 |
| N3 | 使用负权重进行重心融合 | 可构造离开未来类时锥的反例 |
| N4 | 融合权重依赖输入 | 一般不存在统一的固定折叠矩阵；不能用单例验证代替普遍证明 |
| N5 | 每个复杂分支内部先独立归一化，再直接合并原矩阵 | 一般不等价；除非分母常数或保留相应质量因子 |
| N6 | 多个完整 PLFC 非线性输出直接相加后折叠 | 一般不成立 |
| N7 | 两个合法超平面法向量相加 | 例如 (1,2)+(1,−2)=(2,0)，两个类空法向量之和成为类时向量 |

对于 N3，可以取 $X_1=(1,0)$、$X_2=(\cosh 2,\sinh 2)$，权重 (1,−1)，结果并非未来类时向量。对于 N4，选两个互异变换，让输入 x 取不同区域时选择不同矩阵；不要宣称所有动态权重都不可能有特例。

---

## 5. MATLAB 仿真实验总体规划

建议新建独立目录，不覆盖 `models_RepH/Simulation/` 已有历史结果：

```text
models_RepH/Simulation/ILSR/
├── README.md
├── run_all.m
├── core/
│   ├── lorentz_lift.m
│   ├── lorentz_normalize.m
│   ├── lorentz_dist.m
│   ├── rotation_givens.m
│   ├── rotation_cayley.m
│   ├── lorentz_boost.m
│   ├── ilsr_forward.m
│   ├── ilsr_fold.m
│   ├── sample_lorentz.m
│   └── check_geometry.m
├── experiments/
│   ├── s1_geometry_fold.m
│   ├── s2_stability.m
│   ├── s3_negative_controls.m
│   ├── s4_distance_selectivity.m
│   ├── s5_same_family_training.m
│   ├── s6_retrieval_synthetic.m
│   ├── s7_neighborhood_fold.m
│   └── s8_cost.m
├── training/
│   ├── make_scenes.m
│   ├── train_fixed_dictionary.m
│   ├── train_learned_isometries.m
│   └── evaluate_retrieval.m
└── results/
    ├── manifest.json
    ├── metrics.csv
    ├── fold_errors.csv
    ├── distance_diagnostics.csv
    ├── training_curves.csv
    └── figures/
```

第一轮只实现基础 MATLAB 脚本，不依赖 ImageNet、GPU 或深度学习工具箱。数学正确性测试可以使用 CPU double；训练仿真先使用小维度手动梯度或有限差分抽查，再按本地 MATLAB 版本决定是否使用 Deep Learning Toolbox。固定随机种子，生成数据与初始化使用独立随机流。保留失败样本和运行环境，不只保存成功结果。

| 实验 | 重点 | 进入下一步条件 |
|---|---|---|
| S1 几何与折叠 | 各分支、聚合、部署合法性；矩阵折叠 | 所有正常范围样本通过 |
| S2 稳定性 | 半径、维度、快度、FP32/FP64 的影响 | 确定可用数值范围，无非有限值 |
| S3 负控制 | 验证定理边界 | 正反例方向与理论一致 |
| S4 距离选择性 | 非扩张、各向异性、排序变化 | 非等距且有选择性，不严重塌缩 |
| S5 训练对照 | 同函数族的多分支学习收益 | 不把初始化或容量差误当成收益 |
| S6 检索任务 | 变化/背景、弱变化、伪变化 | 至少有可归因的任务收益候选 |
| S7 邻域扩展 | 卷积式空间分支的折叠 | 正确性和成本均可接受，后置执行 |
| S8 效率 | 参数、MAC 与实际计时 | 折叠快于展开；绝对部署成本可接受 |

## 6. S1–S4：数学与数值仿真详细设计

### S1：几何合法性与等价折叠

- 维度 d∈{2,8,16,32,64}，每组 N=256 个 Lorentz 点，5 个随机种子（建议 2334–2338）。
- 测地半径从 [0,2] 均匀采样，方向由高斯向量归一化得到。另加入原点、重复点及相反方向样本。
- 测试最小三分支及 ILSR-4；融合权重分别取均匀、随机 softmax、单支主导；快度在正常范围 [0,0.5]。
- 逐分支记录 $\|L_i^\top JL_i-J\|_\infty$（此处使用元素最大绝对值）、时间坐标、流形约束误差。
- 展开计算 `S = Σw_i*(L_i*X)`，独立计算折叠矩阵 `M = Σw_i*L_i`，再计算 `S_fold = M*X`。两条路径分别归一化。
- 记录环境坐标最大差、相对差、Lorentz 约束残差、归一化前锥余量与两两测地距离误差。保存最坏输入与矩阵。

**正常范围 FP64 初始门槛：** 群约束、归一化后流形误差、最大坐标绝对差均 ≤1e-12；若数值尺度较大，同时报告相对误差并解释绝对误差。不对所有输入尺度承诺固定绝对机器精度。FP32 先用 `max_abs≤2e-4`、`relative≤1e-5` 作为待复核门槛；与实际数据范围联合检查，不直接用 FP64 门槛要求 FP32。距离接近零时，优先检查平方距离及相对误差，避免 arcosh 在 1 附近放大舍入噪声。

### S2：数值稳定性与浮点边界

S1 通过后，扫描：

| 变量 | 取值 |
|---|---|
| 半径 ρ | 0、0.01、0.1、0.5、1、2、3、4、6、8、10（极端范围仅作压力测试） |
| 快度 η | 0、0.1、0.5、1、2、3、4 |
| d | 2、8、32、64 |
| 精度 | double、single |
| 分支数量 | 1、3、5、9 |
| 权重分布 | 均匀、单支主导、近零分支 |

Lorentz 归一化可采用 `q = (t-norm(z))*(t+norm(z))` 减少部分平方抵消；这仍不能解决极大半径时 t 与 norm(z) 无法区分的问题。对正常范围使用严格校验；极端范围若计算出 q≤0，记录失败并分析精度限制，不将无条件 clamp 当作合法性证明。可尝试以最大分量缩放后归一化（射线不变）、FP64 计算归一化、限制输入半径和快度，并比较额外开销。限制应作用于完整的几何参数或点，而非只截断某个双曲函数。

输出图：半径×快度误差热图、FP32/FP64 最大误差曲线、最小锥余量、非有限值比例。最终确定 PyTorch 运行的安全范围，依据训练/验证真实特征半径分布，不以极端人工输入决定全部设计。

### S3：负控制与超平面备选

执行 §4.5 的 N1–N7。至少保存一个数值反例和对应误差。对动态门控或逐分支归一化，使用不同输入拟合单一候选矩阵只可作为补充；拟合失败不能证明所有矩阵都不可能，反例要针对声称的折叠公式。对超平面检查 $\langle n,n\rangle_L$，再比较“各分支距离之和”与“合并法向量后的距离”。本项仅用来说明为什么不优先选超平面路径。

### S4：几何表达能力与选择性

本实验不训练，首先判断算子族是否存在值得学习的几何行为。

1. 生成各向同性点集及带两类簇、层级树、干扰方向的点集。分别测试 Identity、单 Rotation、单 Boost、Rotation 重心、Boost 重心、完整 ILSR。
2. 对每对非重合点计算收缩率 $r_{ij}=d_L(F(X_i),F(X_j))/d_L(X_i,X_j)$，统计分位数、按方向/类别分组。理论上 r≤1；若明显超过 1，优先检查非法点或距离计算误差。
3. 计算归一化距离矩阵差、Spearman 排序相关、Top-k 邻居保留率、类内与类间距离比、固定检索温度下的注意力变化。
4. 明确比较 `ILSR` 与 `原始距离×可学习全局温度`。仅有统一收缩并不构成新的几何表达，因为温度可能吸收全部收益。
5. d=2 时将点映射到 Poincaré 圆盘 `p=z/(t+1)`，画训练前后同一点集、相同坐标范围的散点，标注真实类别（仅作评估），不要使用可视化选模型。

**示例性正控制：** d=2 时使用 I 与绕原点旋转 π 的等权组合，M=diag(1,0,0)，所有点映射到原点。这说明合法折叠并不保证有效表达。另取 d=3、旋转轴为第一空间维、角度 π，组合 I 与该旋转得到 M=diag(1,1,0,0)；它保留轴上几何而压缩另外两个方向，可证明选择性收缩存在，但同时可能造成信息损失。这些不是训练结果。

---

## 7. S5：如何公平验证“多分支训练更有效”（重点）

RepVGG 的核心是同一部署结构下比较两种训练参数化，而不是比较两种不同的输出函数。ILSR 也必须遵循这一原则。这里有一个比普通卷积更难的问题：任意稠密矩阵不一定保持未来类时锥，不能随便用 `randn(m,m)` 作为普通双曲单分支。

### 7.1 第一组严格同函数族实验：固定几何字典

这是优先执行的受控优化实验，目的是验证展开参数化是否提供训练收益，不是最终可学习 ILSR-4 的替代品。

预先固定 K 个合法的 Lorentz 矩阵 $D_j$（含 I、不同方向的旋转和 boost，建议 d=4/8，K=16/32；字典从预定义随机流生成，不使用验证或测试标签）。对照双方部署矩阵均属于完全相同的凸包：

$$\mathcal M=\left\{\sum_{j=1}^K p_jD_j:p\in\Delta^{K-1}\right\}.$$

- **H-Direct-dict：** 直接学习 simplex 系数 p，每次前向先构造单矩阵 M，再计算 $\mathcal N_L(MX)$。
- **H-Rep-dict：** K 个相同几何变换按组组织，学习组权重和组内权重，$p_j=g_{h(j)}q_{j|h(j)}$，前向显式展开，然后统一重心归一化。组权重与组内权重均在 simplex 上。两者能实现相同的 p 集合，包括边界（若用 softmax，则均为相同开 simplex 的相应像；初始化取内部）。
- **H-Rep-dict-FoldedForward：** 使用 H-Rep-dict 完全相同的参数化，但前向先计算 M 后乘 X。数学上它与显式分支的函数和梯度都相同；该组用来验证“展开图本身”不是额外学习能力来源。真正的差异来自训练参数化/约束，不是计算顺序。

使用相同 p 初值，令组权重为 p 的组和、组内权重为 p 的条件分布；双方均使用相同数据、batch、步数和选择规则。记录参数化的优化轨迹、学习率敏感性与泛化差异。训练学习率可采用共同配置并补充等预算独立搜索（仅验证集选取），防止人为对某组不利。

### 7.2 第二组：可学习几何分支的实际模型

- **H-Rep：** ILSR-4，学习全部旋转、boost、全局融合权重。
- **H-Rep-FoldedForward：** 相同参数化训练期先合并 M，再执行单矩阵前向；这是严格等价的实现负控制，不是独立单参数矩阵训练的对照。
- **H-Plain-cone：** 直接训练一个 m×m 锥保持矩阵 M，并在每次更新后执行约束检查/可行步回退。部署采用与 H-Rep 一样的 `normalize(MX)`。注意：其可行矩阵族未必与固定数量等距矩阵凸包完全相同，应标为同部署算子类型、可行族可能不同的对照，不能宣称严格同函数族。
- **H-Rep-Init：** 从 H-Rep 的初始矩阵直接开始 H-Plain-cone 训练，检查初始映射的影响。初始时 M 可能在边界，必要时使用共同的严格可行初值；若无法构造匹配的初值，停止该项并报告原因。
- **H-Single-Isometry：** 单个旋转+boost，作为等距退化负控制；它不是完整 H-Plain 的替代品。

#### 直接训练 M 的合法性检查建议

令 M 的第一行为 `(a,bᵀ)`，其余行为 `(c,D)`，下列是一个简单的充分条件：

$$a-\|b\|>\|c\|+\|D\|_2.$$

因为对于 $X=t(1,u)$、$\|u\|<1$，输出时间分量至少 $t(a-\|b\|)$，空间模长至多 $t(\|c\|+\|D\|_2)$。这一条件严格保证锥内部映射，但限制较强（甚至排除恒等映射），只能作为首轮小维度的安全参数化。可用 `M0=diag(1,κI)`、0<κ<1 作为严格可行初值，再对直接矩阵更新做回退线搜索。需要匹配 H-Rep 初值时，可先用旋转字典构造相同 M0（例如 d 为偶数且允许旋转 −I 时，I 与 diag(1,−I) 的正权重组合）；否则明确两者初值不一致。

另可采用更宽松的充分证书：存在 λ>0，使 $M^\top JM-\lambda J\preceq0$，并且 $a\ge\|b\|$ 且 $a>0$。这保证类时输入的 Lorentz 二次型严格为负且时间为正；用特征值检查和一维 λ 搜索作为可行性证书。未找到证书不等于 M 非法，有限采样也不能证明全域合法。初期不要把求解复杂约束本身变成第二个研究贡献。

### 7.3 欧氏对照与机制消融

| 实验组 | 设计 | 目的 |
|---|---|---|
| E-Plain | 普通单矩阵变换 + 共同判别头 | 欧氏单分支基线 |
| E-Rep | 相同输出维度的欧氏加性多分支矩阵；部署折为单矩阵 | 普通重参数化收益 |
| H-Plain | 优先使用 7.1 的严格同族对照，7.2 为补充 | 双曲单路训练 |
| H-Rep | ILSR 同对应实验族 | 双曲展开收益 |
| H-Rep-R | 仅旋转族的重心组合 | 是否依赖时间-空间联合变换 |
| H-Rep-B | 仅 Boost 族的重心组合 | 是否需要旋转方向建模 |
| H-Rep-Dup | 同类重复参数分支，匹配训练参数预算（尽可能） | 多样性是否优于重复参数化 |
| H-Rep-Init | 初始化后转换并训练 | 初始化影响 |
| H-Rep-FoldedForward | 保持参数化，训练期直接合并前向 | 实现/梯度等价 |

E-Plain/E-Rep 应保证相同的部署矩阵形状、判别头、输入样本、参数口径、优化预算；H 和 E 的坐标维度天然差一维，明确是否使用空间坐标 d 或带附加特征 m 的匹配欧氏对照，并报告实际系数和 MAC，不将它们描述为完全同构。定义差分：

$$\Delta_H=Score(H\text{-}Rep)-Score(H\text{-}Plain),\quad \Delta_E=Score(E\text{-}Rep)-Score(E\text{-}Plain).$$

$\Delta_H-\Delta_E$ 为几何和重参数化的交互证据，只有各自匹配、任务和评价一致时才有解释力。避免用 H-Rep 对 E-Plain 一项比较就归因于几何。

### 7.4 训练仿真任务与实现细节

**任务 A（优化正控制）：** 随机生成一个合法目标矩阵 $M_*$，以 $Y_*=\mathcal N_L(M_*X)$ 为目标。最小化输出的平方测地距离或空间坐标 MSE。目标矩阵选自匹配函数族，检查可学习性；如果最终两者收敛到同一损失，只能说明目标可拟合，不代表重参数化无效或有效。考察收敛步数、相同墙钟损失和噪声下泛化。

**任务 B（有实际意义的几何判别）：** 生成有用方向与干扰方向共存的点对，使用共享映射后距离进行二分类或原型检索；详细数据生成见 §8。目标不是拟合 ILSR 自己生成的标签，而是恢复独立的语义变化因素。额外比较仅训练温度/距离缩放的对照。

建议 d=4/8/16，训练 1024–4096 个样本或样本对，验证、测试各独立 512–1024；batch 32/64，初始 1000–3000 更新步，随机种子 2334–2338。对每种参数化使用相同优化器、初始映射及任务头，预先设定 lr 网格 {1e-3,3e-3,1e-2}（作为起点，根据训练/验证诊断一次性修订），不得以测试集选 lr、温度或 seed。

**手动梯度：** 设 $S=MX$，$r=\sqrt{-S^\top JS}$，$Y=S/r$，则

$$\frac{\partial Y}{\partial S}=\frac{I}{r}+\frac{SS^\top J}{r^3}.$$

若损失对 Y 的梯度为 g，则

$$g_S=g/r+JS\,(S^\top g)/r^3,\qquad \nabla_M\ell=g_SX^\top.$$

对于固定字典：$\partial\ell/\partial p_j=g_S^\top D_jX$。批内求平均，再经过 softmax 或 simplex 更新。可学习旋转/boost 使用 Givens 平面旋转导数、解析 boost 导数或经确认可微的 `dlarray`/`dlgradient` 实现。先在 d=2/4 做中心有限差分（步长 1e-5/1e-6，比较不同步长与解析值），再扩到高维；不要把全参数有限差分作为实际高维训练方法。默认使用坐标 MSE 进行梯度检查，距离损失需单独处理 arcosh 的近零数值问题。

日志应包含每步/每固定间隔的 train/val loss、学习率、梯度范数、分支权重、快度、矩阵奇异值、输出半径分布、距离收缩率、锥余量、耗时。测试集只在配置确定后评价。

---

## 8. S6：面向 HRA 的 MATLAB 合成检索任务

### 8.1 数据生成（不要把已知变化标签输入几何算子）

建议以“独立场景”为单位生成，而不是把同场景像素随机拆到训练和测试。可先使用 d=16，四尺度，每场景每尺度 24/32 个候选 token，变化比例约 15%（预设而非模型预测）。生成过程如下：

1. 固定两组正交方向基 $U_s,U_n$，分别表示语义与外观干扰子空间。训练集定义方向基；验证/测试使用同一基但不同场景背景和噪声。另做旋转后的基作为 OOD 检验，不与正常结果混合。
2. 对每个场景生成共享背景向量 h、局部结构向量 c，以及可选的父子共享分量。层级条件使用真实嵌套结构；平坦条件只用多尺度标签，不能将后者声称为树层级。
3. 生成双时相特征 $P=h+c+U_n a_1+\epsilon_1$，$Q=h+c+yU_s\delta+U_n a_2+\epsilon_2$。其中 y∈{0,1} 独立决定真实变化，δ 有强变化与弱变化两档；a1/a2 表示光照/外观干扰。给部分 y=0 的位置添加强干扰，构造伪变化；可选空间错位使用邻域对应扰动。
4. 构造内容查询 T=(P+Q)/2 或固定共享投影的拼接特征，差分来源 D=Q−P；两个来源若没有有效共享语义，检索本身可能失败。优先做同源查询/键的机制实验，再做 T 查询、D 键的 HRA 异源实验，避免把数据流差异归因于几何。
5. 以独立的固定/训练集学习的变化引导分数分配高低变化原型，不使用验证、测试 GT 参与原型构造。另设 oracle 标签原型仅作性能上界，单独标记。固定每网格两个原型与原型预算，比较几何前后一致的原型内容。为隔离检索变换，先在原型压缩后施加 ILSR。
6. Lift 后对完整查询及压缩 K 施加同一个 ILSR，V 与原型支持项保持不变。构造与 HRA 一致的负平方测地距离打分。必要时训练一个轻量共同判别头，但每组的头必须一致。

噪声建议 0.20/0.35/0.70 三档，使用同一基础场景、同一标签与标准化噪声 realization 乘不同系数，配对控制噪声变量。强弱变化和伪变化比例在实验前固定。训练/验证/测试分别建议 120/40/60 个独立场景，5 个随机生成种子，模型种子独立记录。先小规模检查脚本，再固定协议。

### 8.2 注意力与评价

$$A_{ij}=\operatorname{softmax}_j\left(-\frac{d_L^2(F(Q_i),F(K_j))}{2\tau^2}+b_j\right).$$

原始 HRA 对照使用 F=I。先冻结 τ、b_j 以观察几何本身，再允许所有组同等学习温度；不要只给 ILSR 可学习温度。可用注意力加权的原型变化占用率作为检索变化分数；不把高低变化原型直接视为 GT 类别。

必报指标：场景级与全局 AUC、固定验证选定阈值的 F1/Precision/Recall、弱变化召回、伪变化误检率、正负原型排序准确率、检索熵和原型/查询距离分布。场景 AUC 只在含正负样本的场景上计算并报告有效场景数量；bootstrap 按场景成对重采样，不能将所有像素当独立样本。至少报告多 seed 均值、标准差及配对差值，95% CI 仅作有限样本证据，不以一次极小提升宣布成功。

**需要验证的两点潜在收益：** (a) 含外观干扰时是否降低背景误检；(b) 是否保持弱变化的排序或召回。只有通过对应的干扰/弱变化独立控制、分支消融与多种子结果才可称为两点有效贡献；结构名称、非零梯度和注意力熵变化不能替代任务证据。

**停止条件：** 若 ILSR 只是统一缩短距离且被温度对照完全解释；或所有类别出现严重距离塌缩；或任务收益无法超过单路/欧氏对照，则暂缓真实训练。若仅改善排序但没有实际 F1/Recall 收益，则将几何诊断作为探索结果而非主模块成功。

---

## 9. S7：可折叠的 Lorentz 邻域卷积（第二阶段）

不直接将普通 DW3 替换为全维矩阵卷积。先在 d=2/4、8×8 特征图上验证数学原型。

每个位置 p 的输入 $X_p\in\mathbb H^d$。令分支 b 的邻域为 $\Omega_b$（如 3×3、1×3、3×1、中心），对每个偏移 q 使用合法几何变换 $L_{b,q}$ 与非负、输入无关的权重 $a_{b,q}$。

$$S_b(p)=\sum_{q\in\Omega_b}a_{b,q}L_{b,q}X_{p+q},\quad Y(p)=\mathcal N_L\left(\sum_b w_bS_b(p)\right).$$

所有原子消息 $L_{b,q}X_{p+q}$ 是合法双曲点。每个分支的聚合 S_b 是未来类时锥中的未归一化消息，而不必在单位双曲面上；如需显式分支双曲点，计算 $Y_b=\mathcal N_L(S_b)$、质量 $m_b=\sqrt{-S_b^\top JS_b}$，并用 $w_bm_bY_b$ 融合。由于 $m_bY_b=S_b$，其等价折叠仍成立。不能丢弃质量 m_b 后再声称与直接环境求和等价。

$$K_q=\sum_{b:q\in\Omega_b}w_ba_{b,q}L_{b,q},\qquad Y(p)=\mathcal N_L\left(\sum_qK_qX_{p+q}\right).$$

```text
训练：3×3 / 1×3 / 3×1 / 中心几何消息
        → 同一坐标下未归一化正权重和
        → 一次 Lorentz 归一化
部署：逐偏移合并的 3×3 环境空间矩阵核
        → 一次 Lorentz 归一化
```

注意：边界填充采用复制边界或双曲原点 O=(1,0,…,0)，训练与部署必须一致。全零向量不属于双曲面；若用零填充，它只能作为“不存在的邻域消息”（锥闭包中的零），且每个位置须保留至少一个有效正权重消息。任何输入相关的边界归一化或权重变化都需重新推导，不能直接借用普通卷积核。

测试 3×3、1×3、3×1、恒等、空洞 3×3；比较边界/内部误差，测试分支独立归一化但不保留质量的反例。对合法性和折叠检查通过后，测局部结构恢复、细节分类及成本。完整 d=64 的 3×3 环境空间矩阵核需 9×65²=38025 个系数，而普通 64 通道 DW3（不计偏置）仅576个；即使能折叠也可能不适合极轻量网络。

可进一步考虑：各分支在固定小空间坐标子集上进行 Givens/boost，且共享同一个时间坐标；设计所有分支矩阵的非零支撑并集，使部署 M 保持稀疏或分块箭头结构。若把多个分组分别归一化后拼接，则它们属于多个双曲流形的乘积，不能直接声称是一个完整 Lorentz 点。第一阶段不实现此扩展，只有 ILSR 点变换有效且成本可控后再开展。

---

## 10. S8：参数量、计算量与实测效率

对于 N 个 m 维点，k 个稠密分支，显式前向约需要 kNm² MAC（矩阵构造、融合、归一化另计）；折叠后约 Nm² MAC，仍有 O(Nm) 的几何归一化。折叠矩阵构造是一次性离线操作；训练期构造矩阵的开销必须计入。

MATLAB 先用 `timeit` 比较展开前向和折叠前向（预先构造矩阵、固定输入），同时单独测训练期矩阵构造，固定线程/硬件与 dtype，报告中位数及分位数。不能用 MATLAB CPU 时间推断 RTX5090 的真实网络延迟。

HRA 32维下，33×33 部署矩阵新增1089个系数。若完整 Q=5440、K=224，共5664个点，额外矩阵计算约6.168M MAC（另有归一化）；必须与当前共享 64→32 投影及其余注意力成本叠加统计。部署结构“一个矩阵”不是“零新增开销”。比较：

- 原 HRA；
- HRA + 单路 ILSR 算子；
- HRA + 展开 ILSR（eval 未折叠）；
- 同一 HRA + 已折叠 ILSR。

PyTorch 在相同 RTX5090、256×256 双时相、batch=1 及 batch=32、FP32（明确 TF32 设置）下测 warmup 后 CUDA Events 延迟和峰值显存；若测试 AMP 则单独报告。说明 MAC/FLOPs 计数关系及 sinh/cosh、sqrt、acosh 等是否遗漏。折叠收益是展开与折叠同权重比较，任务优势是 H-Rep 与直接训练基线比较，两种结论不可混用。

---

## 11. MATLAB 最小可运行脚本草案（S1 + S3/S4 部分）

以下可保存为 `ilsr_smoke.m`，用于本地 MATLAB 直接运行并形成 S1 的起点；仅依赖基础 MATLAB，脚本局部函数需要支持该语法的 MATLAB 版本。它不是完整 S1–S8 自动化实现，也未在本次环境中运行 MATLAB。正式实验需按上述目录拆分、补全扫描与训练任务。

```matlab
%% ilsr_smoke.m — 仅用于几何和折叠初步检查
clear; clc;
rng(2334,'twister');
d = 8; m = d+1; N = 256;
J = diag([-1,ones(1,d)]);
X = sample_points(d,N,2.0);
X(:,1) = [1;zeros(d,1)];
X(:,2) = X(:,3);       % 重复点负控制

% Identity + Rotation + Boost（最小原型）
R = rotation_matrix(0.10*randn(d));
B = boost_matrix(0.2*randn(d,1)/sqrt(d));
L = {eye(m),R,B};
w = [0.4,0.3,0.3];
assert(all(w>=0) && abs(sum(w)-1)<1e-14);

S = zeros(m,N); M = zeros(m,m);
for i = 1:numel(L)
    Li = L{i}; Xi = Li*X;
    group_err = max(abs(Li'*J*Li-J),[],'all');
    geom_err = max(abs(sum(Xi.*(J*Xi),1)+1));
    fprintf('branch %d: group=%.3e geometry=%.3e min t=%.6f\n', ...
        i,group_err,geom_err,min(Xi(1,:)));
    assert(group_err<=1e-12 && geom_err<=1e-12 && all(Xi(1,:)>0));
    S = S + w(i)*Xi;
    M = M + w(i)*Li;
end
[Ytrain,q1] = normalize_lorentz(S);
[Ydeploy,q2] = normalize_lorentz(M*X);
fold_err = max(abs(Ytrain-Ydeploy),[],'all');
rel_err = fold_err/max(1,max(abs(Ytrain),[],'all'));
g_err = max(abs(sum(Ydeploy.*(J*Ydeploy),1)+1));
fprintf('fold_abs=%.3e fold_rel=%.3e geom=%.3e min_q=%.6f\n', ...
    fold_err,rel_err,g_err,min([q1 q2]));
assert(fold_err<=1e-12 && g_err<=1e-12);

% 单一等距变换负控制；用稳定的近零平方距离表达
D0 = dist2_lorentz(X,X);
DR = dist2_lorentz(R*X,R*X);
assert(max(abs(DR-D0),[],'all')<=1e-10);
D1 = dist2_lorentz(Ydeploy,Ydeploy);
max_expand_sq = max(D1-D0,[],'all');
fprintf('max positive distance-squared change=%.3e\n',max_expand_sq);
assert(max_expand_sq<=1e-10);  % 共享锥正映射非扩张
mask = D0>1e-8;
ratio = sqrt(D1(mask)./D0(mask));
fprintf('distance ratio min/mean/max=%.4f/%.4f/%.4f\n', ...
    min(ratio),mean(ratio),max(ratio));

% 负控制：直接 MX 通常离开单位双曲面
raw_err = max(abs(sum(S.*(J*S),1)+1));
fprintf('without normalization: manifold error=%.3e\n',raw_err);
assert(raw_err>1e-8);

% 负权重反例（d=1）
v = [1;0]-[cosh(2);sinh(2)];
assert(v(1)<=norm(v(2:end)));

% 超平面法向量之和不一定类空
J2 = diag([-1,1]); n1 = [1;2]; n2 = [1;-2];
assert(n1'*J2*n1>0 && n2'*J2*n2>0);
assert((n1+n2)'*J2*(n1+n2)<0);

% 选择性收缩正控制（d=3）
Xd = sample_points(3,N,2.0);
Lrot = diag([1,1,-1,-1]);
Md = (eye(4)+Lrot)/2;
[Yd,~] = normalize_lorentz(Md*Xd);
assert(max(abs(Yd(3:4,:)),[],'all')<=1e-12);

fprintf('ILSR smoke checks passed for this configuration.\n');

function X = sample_points(d,N,rmax)
    U = randn(d,N);
    U = U ./ sqrt(sum(U.^2,1));
    rho = rmax*rand(1,N);
    X = [cosh(rho);U.*sinh(rho)];
end

function L = rotation_matrix(raw)
    d = size(raw,1);
    A = triu(raw,1)-triu(raw,1)';
    U = (eye(d)-A)\(eye(d)+A);
    L = blkdiag(1,U);
end

function B = boost_matrix(b)
    d = numel(b); r = norm(b);
    if r < 1e-6
        sc = 1+r^2/6+r^4/120;
        cc = 0.5+r^2/24+r^4/720;
    else
        sc = sinh(r)/r;
        cc = 2*(sinh(r/2)/r)^2;
    end
    B = [cosh(r), sc*b'; sc*b, eye(d)+cc*(b*b')];
end

function [Y,q] = normalize_lorentz(S)
    t = S(1,:); z = S(2:end,:);
    nz = sqrt(sum(z.^2,1));
    q = (t-nz).*(t+nz);
    assert(all(isfinite(q)) && all(q>0) && all(t>0), ...
        'Invalid cone point or cancellation; inspect input scale.');
    Y = S./sqrt(q);
end

function D2 = dist2_lorentz(X,Y)
    % For valid unit Lorentz points: cosh(d)-1 = 0.5*(X-Y)'J(X-Y)
    N = size(X,2); M = size(Y,2);
    D2 = zeros(N,M,'like',X);
    for i=1:N
        delta = X(:,i)-Y;
        q = 0.5*(sum(delta(2:end,:).^2,1)-delta(1,:).^2);
        % Tiny negatives arise through finite precision; fail for substantial ones.
        assert(min(q)>=-1e-11,'Unexpected negative distance argument');
        q = max(q,0);
        D2(i,:) = log1p(q+sqrt(q.*(q+2))).^2;
    end
end
```

上述脚本使用正常半径范围，不能直接把断言阈值用于 FP32 或极端半径。S2 应按 dtype 和误差量级分别设门槛，并记录失败，不要修改脚本掩盖错误。

### 推荐的训练主循环（伪代码，不是可直接运行的 MATLAB 文件）

```text
固定 split、seed、字典/目标、initialization
for 每个实验组、每个配对 seed:
    初始化匹配的有效矩阵 M0 和共同预测头
    for step = 1 ... max_steps:
        获取同一顺序的 minibatch
        构造合法 L_i 与全局正权重（或合法直接矩阵 M）
        按本组定义执行展开/单路前向
        计算共同任务损失与梯度
        更新参数；直接矩阵组检查合法性并回退不可行更新
        记录锥余量、半径、收缩、梯度、loss、实际耗时
        定期用验证集评价并选择 checkpoint
    对选中 checkpoint 执行 fold 与等价性校验
    在固定独立测试集评估一次，保存每场景结果
汇总 seed 配对差、均值与标准差、场景 bootstrap CI
```

---

## 12. 通过仿真后接入 PyTorch 与 CASA-CD

### 12.1 新算子接口

建议新建 `models_RepH/Code/model/layers/ilsr.py`，不覆盖 LRepExpand 或历史 LRepOpt 源码。核心接口：

```python
class ILSR(nn.Module):
    # 输入、输出均为 (..., d+1) Lorentz 坐标
    def forward(self, x): ...
    def build_branch_matrices(self): ...
    def get_equivalent_matrix(self): ...
    def switch_to_deploy(self): ...
```

训练模式输出各分支正权重聚合结果；部署模式保存固定 M 为可序列化参数/缓冲，移除训练专属参数。注意模型加载、深拷贝、dtype/device 转换与部署状态恢复；无需保留无用的历史兼容开关。各分支矩阵每次 forward 构造一次并用于所有查询/K，而不是每个像素构造一次。实际实现可优先使用展开训练作为研究对照；若 FoldedForward 梯度验证成立，再比较更高效的训练计算图。两者不能视为不同表达能力的模块。

### 12.2 接入 HRA 的最小改动

当前 Run2 的 `context_kwargs` 固定 `module=manifold`、`tar_variant=cg`、`aggregate_mode=lorentz`、`prototype_pooling=lorentz`。在选定同一运行源码之后，以此作为共同结构；不要从旧项目记忆推断实际运行配置。第一次只在现有 Q/K 已经形成合法 Lorentz 点后、距离注意力之前加入 ILSR，共享变换参数。

```mermaid
flowchart TB
    T[TAR 融合特征 T] --> Q[完整 Q：现有投影与 Lift]
    D[TAR 差分特征 D] --> K[现有原型压缩与 K 投影]
    Q --> F[同一个 ILSR]
    K --> F
    F --> A[负平方 Lorentz 距离注意力]
    D --> V[原有 V 路径不变]
    A --> G[原有 V 聚合、门控回写]
    V --> G
    G --> O[DCR 与预测头]
```

实际 `prototype_pooling=lorentz` 时，K 经过投影和重心池化后为合法 Lorentz 点，ILSR 置于该过程之后；Q 全部位置保留，K/V 数量不变。不要把 ILSR 前移到原型池化前并假定等价：非线性归一化与重心池化一般不交换。不要同时添加 `hra_opt`、修改曲率或替换 TAR/DCR，否则无法归因。

### 12.3 必要检查

- 单算子：合法输入、合法分支、融合、部署合法性；FP64/FP32 折叠；反向梯度、初始近恒等、退化与重复点；固定矩阵共享 Q/K 的等距负控制。
- 模型：四级预测最大绝对差、首级阈值 0.5 二值差异；延续 `strict_fp32_fold_v1`（关闭 TF32，首级误差≤2e-4 为项目既有门槛）；同时记录几何约束误差及注意力差。只用初始近饱和输出做检查不足，需在训练后真实特征验证。
- 真实训练/验证集短训：诊断 ILSR 有效梯度、γ 门控、半径变化、分支贡献、注意力排序及弱变化/伪变化；γ 为零时内部梯度首步为零可能正常。不要把非零梯度单独当作有效。
- 训练/部署开销、所有分支均能被删除、checkpoint 能正确恢复、模型在时相交换和相同输入下的行为与基线对照；不假设当前网络严格时相交换不变。

### 12.4 正式训练的建议矩阵

| 组 | HRA 变化 | 目的 |
|---|---|---|
| BASE | 原有 HRA | 整体基线 |
| H-ISO | 共同单个 Lorentz 等距变换 | 距离不变负控制（无需完整训练，先做前向检查） |
| E-Plain/E-Rep | 欧氏对应投影的单路/展开对照 | 非几何重参数化收益 |
| H-Plain | 同部署型单路、合法矩阵约束 | 双曲单路对照 |
| H-Rep | ILSR | 双曲多分支学习收益 |

优先 SYSU-CD-256 与 LEVIR-CD-256、至少 seed 2334/2335 配对；先用训练/验证诊断筛选，方案确定后再作独立测试。若有正向证据，再增加种子与 WHU/CDD。训练以同一轮冻结源码/manifest 和协议为准，沿用当前 batch、优化器、预训练初始化、40K 训练预算、独立 val 最高 F1 选模，具体 warmup、loss、步数等须读取真实运行代码核实，不擅自改变。正式指标只使用最后完整 TEST RESULTS 区块。配对差异应报告，而非仅写均值提升。若考虑 ±0.39 pp 的历史噪声带，需说明其来源且不能把落在带内等同于统计非劣性成立。

---

## 13. 阶段验收与止损条件

| 阶段 | 通过证据 | 失败后处理 |
|---|---|---|
| A 数学 | 合法性和折叠定理、负控制、非扩张推导 | 修正算子，不启动训练 |
| B 数值 | S1–S3 正常范围通过，明确 FP32 安全范围 | 优先解决稳定性，不盲目加 clamp |
| C 几何 | S4 非退化、选择性收缩，区别于全局温度 | 若仅全局缩放，停止该 Q/K 设计 |
| D 学习 | S5 公平同函数族对照与 S6 配对收益 | 若没有收益，保留理论/负结果，不堆叠算子 |
| E 部署 | 实际折叠一致、开销可接受 | 优化结构，必要时放弃稠密形式 |
| F 应用 | HRA 训练验证支持独立贡献，最终测试一致 | 不擅自修改测试阈值、种子或数据集 |

最小完成标准不是每一个实验都有正增益，而是每一项主张都有可复查的证据和明确的否定条件。S7 邻域扩展为后置项，不作为第一阶段接入 HRA 的必要条件。

## 14. 交给本地大模型的执行任务说明

请完整阅读本文件以及 `models_RepH/README.md`、`Code/model/str_lrepopt.py`、`Simulation/README.md` 和已有仿真日志，特别区分历史切空间折叠与本次完整 Lorentz 坐标的候选 ILSR。独立复核全部数学公式、正权重约束及非扩张结论，主动寻找反例；不将本文假设当作已证实的创新。

按 S1→S2→S3→S4→S5→S6 的顺序实现 MATLAB 仿真。首先运行并校验最小脚本，再拆分正式目录，补全随机扫描、统计、训练对照和可视化。每个阶段保留原始结果，不覆盖历史。阶段失败时先分析失败原因；不要为了通过门槛而只选择有利样本。完成后提交 `README.md`、仿真源码、结果 CSV/TXT、图表及一份结论报告，区分定理证明、数值结果、任务证据和待验证假设。S7/S8 按前期证据推进；在用户明确授权之前不启动服务器正式训练或修改活动中的主线源码。

**最终研究问题：** 能否用一组保持 Lorentz 流形的几何变换构造可严格折叠的多分支参数化，在相同部署算子下获得真实训练收益，并通过选择性几何收缩改善轻量变化检测？如果答案是否定的，也应形成明确的数学限制与实验结论，而不是继续包装为已成功的模块。

