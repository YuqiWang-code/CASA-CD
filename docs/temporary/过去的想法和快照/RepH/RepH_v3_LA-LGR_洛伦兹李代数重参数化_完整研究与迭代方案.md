# RepH v3：LA-LGR 洛伦兹李代数结构重参数化——完整研究、代码改造与迭代训练方案

> 任务性质：供本地 DSH / Codex / 研发代理直接执行的科研任务书。  
> 项目：CASA-CD，`models_RepH/` 独立探索线。  
> 基准提交：`91c7344f3b048481d6d587d905fe3c781beb0c04`。  
> 数据集：仅 LEVIR-CD-256、SYSU-CD-256。  
> 本轮名称建议：`CASA-RepH/Run3_LALGR`；名称可根据本地现有编号调整，但不得覆盖旧轮次。  
> 状态：研究设计与执行协议，LA-LGR 尚未经过完整仿真或真实训练，不是已验证的精度贡献。

---

## 0. 本轮总决策：先改、验收、训练，再根据证据迭代

本轮不再从头寻找一种全新的双曲几何，也不再围绕 RMS 连续设计变体。上一轮的核心负结果已经足够明确：在目前的受限标量空间核和 H-TAR v2 条件下，多分支重参数化、有效步长调整、动态 RMS 均未形成一致精度收益。

**保留 LGR 的局部切空间投影及 Lorentz 回缩，将研究重点转向同时拥有空间关系与可学习通道几何关系的矩阵型重参数化。**

本轮唯一主候选：LA-LGR（Lie Algebra-based Local Geometric Re-parameterization）。它在完整 Lorentz 点上施加邻域几何更新和李代数生成元，再用同一个局部切投影、回缩输出合法双曲点。训练时显式多分支，部署时合并为一个结构化矩阵核。暂不要求整个网络双曲化。

执行顺序不可倒置：

```text
R0：核对上一轮运行证据，修复通用训练、统计、调度问题
    ↓
M1：实现独立 LA-LGR 算子和公平 E-LA 对照
    ↓
LA1–LA5：必要数学、数值、梯度、折叠和小型学习验收
    ↓
M2：接入原始 TAR 输出后，保持其他网络不变
    ↓
S0：整网真实数据短冒烟、初始一致性和成本检查
    ↓
P1：LEVIR / SYSU 两库 8K 验证集短训（8臂）
    ↓
D1：真实特征与分支干预诊断，冻结下一步决策
    ↓
I1：如有明确瓶颈，只改一个主要因素，做配对验证
    ↓
P2：40K 多种子 train/val 确认（不是测试集选方案）
    ↓
P3：方案锁定后独立 test + 部署效率验收
    ↓
条件性：替换 TAR 局部块、双曲 TAR/DCR 或 HRA，不与本轮核心机制混在一起
```

先修复与实现是必须的；迭代不是在同一批测试结果上反复调参。每一次改动必须能回答：具体哪个机制存在问题、改变了什么、对照是什么、何种结果会否定假设。

不要求合成精度必须胜出才允许真实训练。数学合法性、数据正确性、数值稳定性和真部署转换是硬门；合成任务只是诊断。8K 单种子也不是最终精度裁决。只要真实任务没有明显退化且存在可解释的学习证据，应给关键候选一次 40K 的公平验证机会。

---

## 1. 上一轮结果与证据边界

### 1.1 已完成的实验

GitHub 报告 `models_RepH/docs/temporary/RepH/RepH_v2_结论.md` 第6–7节记录 P1-A/P1-B 共24个两库短训任务，seed=2333，目标8K步，val probe。报告前部关于“服务器未启动”的表述属于较早阶段，不能覆盖后面的实际执行记录。未完成 P2 40K、多种子正式测试和实际 GPU 效率评价。

下表单位为 F1 (%)，来自该报告的四舍五入读数，不是直接复算原始日志，也不是正式 test。

| 实验臂 | SYSU | LEVIR |
|---|---:|---:|
| Legacy | 81.09 | 90.70 |
| E-TAR-v2-ID | 80.87 | 90.94 |
| H-TAR-v2-ID | 80.55 | 90.97 |
| E-LGR-Plain | 81.13 | 90.89 |
| H-LGR-Plain | 80.85 | 90.81 |
| E-LGR-Rep | 80.59 | 90.84 |
| H-LGR-Rep | 80.49 | 90.92 |
| E-MatchedStep | 81.34 | 90.99 |
| H-MatchedStep | 80.37 | 90.92 |
| E-Rep-RMS | 81.37 | 90.84 |
| H-Rep-RMS | 80.20 | 90.94 |
| H-FrozenRMS | 80.37 | 90.76 |

| 关键差值（pp） | SYSU | LEVIR |
|---|---:|---:|
| H-TAR-ID − E-TAR-ID | −0.32 | +0.03 |
| H-Plain − H-ID | +0.30 | −0.16 |
| H-Rep − H-Plain | −0.36 | +0.11 |
| H-MatchedStep − H-Rep | −0.12 | 0.00 |
| H-Rep-RMS − H-Rep | −0.29 | +0.02 |
| H-Rep-RMS − H-FrozenRMS | −0.17 | +0.18 |
| H-Rep-RMS − E-Rep-RMS | −1.17 | +0.10 |

事实：双曲多分支没有形成一致收益；SYSU 的 H-RMS 相对 H-Plain 更差；LEVIR 大多相近。不能从单种子判断统计稳定性，也不能把上轮结果解释为双曲空间在所有变化检测网络中无效。

早先 CALE G1 的五种子冻结特征探针表明学习后的 H-Learn macro AP 在 SYSU 为74.16%、LEVIR 为92.59%，对应 E-Learn 为73.39%、88.72%。这只支持在当时探针条件下学习型几何度量有价值，不证明 LA-LGR 或全双曲网络一定有效。旧 S5 的 AP≈0.51–0.52 高于报告的随机基准0.125，也不能称随机；LEVIR 标签问题尚未获得可信复核。本轮不因这些历史结果强制重复全部旧仿真。

### 1.2 已修复与仍待修复的事项

上一轮工作源码已经实现真正的 ID、Plain 和 Rep 区分；方向核中心对齐；train/val 分离；逐位置 gate；H-TAR 交换对称。保留这些修复和历史代码，不回退旧错误。

本轮 R0 必须处理以下遗留问题：

| 项目 | 上轮具体问题 | 本轮处理 |
|---|---|---|
| MatchedStep | 同时改变核 lr 与 weight decay | 同核类型统一 WD，仅控制有效核步长；测量真实更新 |
| FrozenRMS | 零初始化第一次统计 e=0，实际为静态缩放 | 历史组标注 StaticScale；不再把它称真实校准 RMS；本轮不训练 RMS |
| 部署参数 | VAL PROBE 打印训练参数；折叠核存 buffer 未被 parameters() 统计 | 训练/部署/有效系数/实际序列化与运行时存储分列 |
| Legacy | 实际启动 `--tar-variant reparam`，不是 CG-TAR | 本轮 CTRL 明确复用 ordinary reparam TAR，CG/HRA 不混入 |
| 折叠检查 | 一张 val 图的四级概率，只以首级差判断；报告误称 logits | 增加 logits、几何中间量、多样真实输入和实际部署模型测试 |
| 数值 | FP32 几何消减误差；训练 cuDNN TF32 与严格部署检查不同 | 几何路径禁 TF32/AMP，所有对照统一训练精度；报告运行设置 |
| 数据/调度 | 冒烟污染、重复调度、rm -rf 后补跑；collector 可能读不完整区块 | 独立目录、唯一调度器、退出码和完整记录，不覆盖历史 |
| 来源 | 仓库有汇总报告但缺完整服务器日志与运行源码归档 | 先向本地/服务器收集运行材料；当前工作源码不代替历史运行源码 |

具体检查 `train_CASA.py::source_files()`：旧实现通过父目录的 `models` 枚举 Python 文件，RepH 实际运行目录可能是 `runtime/Code`，须改为当前运行 `Code` 根目录并核实 manifest/source archive 指向实际上传运行版本。不要新增不必要的哈希机制。核对 LEVIR/SYSU 各臂实际步数，不能把 SYSU 8250步/22epoch 概括成两库相同实际步数。

---

## 2. 研究假设与本轮贡献定位

### 2.1 已有算子的表达瓶颈

LGR v2 将64个空间通道划分为8组，每组8个空间坐标和1个时间坐标。组内9个环境坐标共享一个标量3×3核，部署仅8个独立非中心系数。四尺度共256个有效空间系数。相比旧 TAR 的普通 DW3×3(576核系数) + PW1×1(4096核系数)，其独立通道混合能力非常有限。

现有回缩与 boost 本身有几何非线性耦合，但不等价于一个自由可学习通道矩阵。不能仅因具备几何性质就认为已经补足通道表达能力。H-TAR v2 还改变了时相融合拓扑、门控与参数规模，造成任务瓶颈与算子瓶颈混在一起。

此外，原 LGR 的主支与水平/垂直/对角辅支在每个非中心 tap 上恰好重叠两次。静态线性相加使相同 tap 获得相同梯度，改变的主要是优化有效步长，不自动引入新的部署函数。动态 RMS 改变了训练期函数，但已有单种子结果不支持继续扩展它。

### 2.2 可证伪的三个假设

- H1（通道表达）：在保持 TAR/DCR 和局部空间更新不变时，新增可学习 Lorentz 生成元能改善变化相关通道表示。对照 H-LA-Plain vs H-LGR。
- H2（几何）：在相同输入、分组、核自由度、通道参数量和训练预算下，Lorentz 局部更新比欧氏旋转/平移对应算子形成更好的变化判别或可接受的精度-成本组合。对照 H-LA-Plain vs E-LA-Plain。
- H3（结构重参数化）：保持部署函数族、初始有效核与初始输出一致，完整生成元 + 低秩生成元的展开训练比直接训练完整生成元获得更好的优化或泛化。对照 H-LA-Rep vs H-LA-Plain，并与 E-LA-Rep vs E-LA-Plain 比较。

H1 成立不代表 H2 或 H3 成立；H2 成立不代表多分支有用；H3 若只是步长改变，不能宣称学习了独立的新知识。最终贡献需要有数学等价、部署经济性和真实任务证据，不把增加参数、普通非线性、辅助 loss 或欧氏壳层直接当作双曲创新。

本轮候选算子属于完整 Lorentz 坐标上的局部几何更新。固定坐标生成元依赖所选 Lorentz 参考系，不是对任意等距变换自动等变的完全坐标无关算子。主干和首轮 DCR 仍是欧氏网络；禁止声称整网完全双曲。

---

## 3. LA-LGR 的几何定义与数学推导

### 3.1 统一几何约定

单位负曲率 Lorentz 模型，采用项目当前符号：

$$J=\operatorname{diag}(1,-I_d),\qquad \langle X,Y\rangle_J=X^TJY.$$

$$\mathbb H^d=\{X=(t,z):X^TJX=1,\ t>0\}.$$

空间特征 lift：

$$L(z)=(\sqrt{1+\|z\|_2^2},z).$$

分组张量 `[B,G,d+1,H,W]`，G=8,d=8；64空间通道对应8个独立双曲子空间的乘积，而非一个64维双曲空间。每组一套核与生成元，不跨组耦合；跨组信息先由原 TAR / 后续 DCR 学习。本文不增加曲率学习、Exp/Log 往返或特殊激活。

### 3.2 原始 LGR：空间几何更新

设 p 为当前位置，X=X_p。每个组拥有8个自由非中心核系数 k_δ，中心系数为负和：

$$k_0=-\sum_{\delta\ne0}k_\delta,\qquad S_{sp}(p)=\sum_{\delta\in3\times3}k_\delta X_{p+\delta}.$$

统一 replicate padding，输入边界使用合法点复制，不填环境零向量后当作双曲点。

切投影：

$$P_X(S)=S-\langle X,S\rangle_JX.$$

因为 q(X)=1，故 $\langle X,P_X(S)\rangle_J=0$。切向量的 Riemannian 范数平方是 $-\langle V,V\rangle_J\ge0$。

回缩：

$$\mathcal R_X(V)=\sqrt{1+\|V\|_L^2}X+V.$$

直接验证 q(Y)=1 且位于未来支（可由正向 boost 将 X 送至原点后检查）。$\mathcal R_X(0)=X$。它沿 V 所确定的测地线移动，位移距离为 $\operatorname{asinh}\|V\|_L$，不是 $\operatorname{Exp}_X(V)$ 的等步长指数映射。不要混称。

对于常量空间特征，零和空间核 S_sp=0，故原 LGR 恒等。这是保形性质，但也限制了均匀区域中的特征调节。

### 3.3 Lorentz 李代数：合法的通道位移

每组定义生成元：

$$A(b,\Omega)=\begin{pmatrix}0&b^T\\b&\Omega\end{pmatrix},\quad b\in\mathbb R^d,\quad \Omega^T=-\Omega.$$

逐块计算有 $A^TJ+JA=0$。因此：

$$2X^TJAX=X^T(JA+A^TJ)X=0.$$

也就是说，AX 对任何合法 X 都是以 X 为基点的切向量。训练参数只存 b 的 d 个自由系数与 Ω 的严格上三角 d(d−1)/2 个系数，禁止存整个矩阵后把冗余项也算作独立参数。

- Boost 生成元：$A_B X=(b^Tz,tb)$，可直接耦合时间和空间坐标，包含沿径向及其他方向的位移。它不保证所有输入半径都增加，增减由 b 与 z 的关系决定。
- Rotation 生成元：$A_R X=(0,\Omega z)$，学习空间坐标之间的反对称方向关系；在原点 X=O 时其响应为零。

注意 $AX$ 是无穷小生成元作用，不是一个合法双曲点，也不是 $\exp(A)X$。最终回缩后的映射一般不是全局等距变换。不要把不同分支的矩阵指数相加或假定 $\exp(A+B)=\exp(A)\exp(B)$。本轮能精确合并的是生成元及环境线性聚合，而不是独立非线性等距变换输出。

### 3.4 LA-LGR 联合局部更新

$$S=S_{sp}+AX,\quad V=P_X(S)=P_X(S_{sp})+AX,\quad Y=\mathcal R_X(V).$$

这就是唯一主公式。对于恒定空间特征，空间核响应为0，但 AX 通常非零；因此能够改变通道表示。对于 X=O，b 非零时也可以移动；必须检查未变化背景是否出现不必要位移，不把该性质直接视为收益。

若对所有点施加共同 Lorentz 等距变换 L，标量空间分支本身保持等变；生成元固定不变时一般不保持等变。若同时令 A' = L A L^{-1}，则完整更新满足相应协变关系。这里不要求网络对任意共同 boost 自动不变；应据实描述。

### 3.5 更稳定的局部坐标实现（避免直接相减求切范数）

继承 `lgr_geometry.py` 的 `boost_spatial` 与 `inverse_boost`，对环境向量 S=(s,w)，X=(t,z)，令 c=z·w：

$$u=[B_X S]_{space}=w+z\left(\frac{c}{1+t}-s\right).$$

这等价于把 $P_X(S)$ 表示在 X 的局部正交切标架中，不需要显式构造完整 boost 矩阵，也不需要使用 $-q(V)$ 相减计算范数。然后 $Y=B_X^{-1}L(u)$：

$$r=\sqrt{1+\|u\|^2},\quad c'=z^Tu,$$
$$Y_t=tr+c',\qquad Y_z=u+z\left(r+\frac{c'}{1+t}\right).$$

对中心李代数项也可直接求其局部坐标：

$$u_A=tb+\Omega z-\frac{z(b^Tz)}{1+t}.$$

推导：s=b·z，w=tb+Ωz，且 z·Ωz=0，代入 boost 公式即可。

$$u=u_{sp}+u_A.$$

这个闭式公式可作为结构化部署优化的候选；与通用环境矩阵核实现逐项对照。切投影和回缩是共享非线性，不能提前折叠至任何分支内。仅在全部分支融合之后执行一次回缩。

---

## 4. 训练展开与严格折叠

### 4.1 单分支 H-LA-Plain

直接学习一套标量空间核自由系数 k（8维），以及一套完整生成元自由参数 (b,Ω)（36维）。对每个位置构造同一个结构化矩阵核，环境聚合后使用第3节的统一回缩。这里的 Plain 意味着直接学习最终部署函数族，而不是删除通道变换。

### 4.2 多分支 H-LA-Rep

显式空间分支：主3×3（8个非中心系数）、水平1×3（2）、垂直3×1（2）、对角3×3（4）。所有分支中心为各自非中心系数负和，嵌入同一个中心对齐的3×3格点。各非中心 tap 在主支与一种辅支中各出现一次。

显式通道分支：

1. Main Algebra：完整生成元 A_main = A(b_main,Ω_main)。
2. Auxiliary Algebra：由两个环境向量 u_f,v_f∈R^(d+1) 构造秩至多2的生成元：

$$A_{aux}=u_fv_f^TJ-v_fu_f^TJ.$$

为避免符号冲突，本节的 u_f,v_f 是可学习参数，不是上一节每个像素的局部切向坐标。$A_{aux}^TJ+JA_{aux}=0$，证明：$JA_{aux}=Ju_fv_f^TJ-Jv_fu_f^TJ$ 是普通反对称矩阵。

设 u_f=(u_0,u_s), v_f=(v_0,v_s)，其独立参数表示为：

$$b_{aux}=v_0u_s-u_0v_s,\quad \Omega_{aux}=v_su_s^T-u_sv_s^T.$$

A_aux 属于和 A_main 相同的李代数，不扩大部署函数族，但通过乘积参数化改变训练优化。可学习向量共有18个实际训练标量；存在因子尺度与表示冗余，不等于18个独立生成元方向。

全部分支的环境向量和：

$$S=\sum_j S_{sp,j}+A_{main}X+A_{aux}X.$$

保持每一分支有独立参数、实际前向，最终统一切投影和回缩。不要对每支单独回缩、归一化后无条件求和，否则一般不能严格折叠。不要把简单把 A 拆成 Boost/Rotation 两个无重叠线性参数块当作额外重参数化收益，二者只是同一个生成元自由度的划分。

### 4.3 部署等价证明

$$k^*=\sum_j k_j,\quad A^*=A_{main}+A_{aux}.$$

令每个空间偏移的环境矩阵权重为：

$$W_\delta=\begin{cases}k_\delta^*I_{d+1}, &\delta\ne0,\\k_0^*I_{d+1}+A^*,&\delta=0.\end{cases}$$

则展开与折叠环境聚合逐点相等：

$$\sum_j\sum_\delta k_{j,\delta}X_{p+\delta}+A_{main}X_p+A_{aux}X_p=\sum_\delta W_\delta X_{p+\delta}.$$

相同基点、padding、切投影、回缩和数值精度 ⇒ 实数算术中输出相同。浮点累加顺序引入的误差须实测。

Plain 可以表示任意 k*, A*；Rep 可以通过主支取相同参数、辅支设零表示任意 Plain。因此两者**部署函数族完全相同**。训练优势只能来自参数化、优化或泛化，而不是展开后部署表达空间变大。

### 4.4 参数量与严格单路部署的现实约束

每组 d=8，李代数36个自由系数，空间8个自由系数。以下均不包含公共 TAR/DCR 或输入 lift。

| 算子 | 单组训练标量 | 八组训练标量 | 八组紧凑部署系数 |
|---|---:|---:|---:|
| H/E-LGR Plain | 8 | 64 | 64 |
| H/E-LA Channel-only | 36 | 288 | 288 |
| H/E-LA Plain | 44 | 352 | 352 |
| H/E-LA Rep | 16+36+18=70 | 560 | 352 |
| H/E-LA Rep（两尺度合计） | — | 1120 | 704 |

紧凑表示：8个非中心 tap + b 的8维 + Ω 的28个上三角系数。中心核由负和恢复。块级训练/紧凑部署系数比=70/44≈1.59，符合 [1,5] 的目标。若保存完整标量核，则每组额外1个冗余中心系数；若保存完整 A 矩阵而非上三角，也必须计入实际存储。

**关键工程风险：完整稠密分组3×3卷积核每组9×9×9=729个系数，八组5832个，远大于训练560个。** 两尺度为11664个实际稠密核系数。如果长期缓存稠密核或序列化该核，训练/实际部署存储比不再满足局部展开目标。不能把352个数学自由度当作5832个稠密存储系数。

本轮并行维护三种部署路径，但不同时训练三套模型：

- DenseRef：用单次 grouped Conv2d 实现完整矩阵核，作为严格单核数值参考，不默认作为最终轻量部署。
- CompactRef：只保存折叠 k,b,Ω，运行时用共享标量卷积 + 中心结构化矩阵乘法/闭式公式，最终一次回缩。数学上是一条折叠几何算子路径，没有训练分支；PyTorch 可能包含多个实际 kernel launch，不能称为单次卷积执行。
- FusedCompact（条件执行）：若精度与效益值得继续，使用结构化融合 kernel（例如已有环境支持的 Triton/CUDA）在一次局部聚合算子中实现邻域共享标量和中心矩阵作用，紧凑系数作为实际部署资产。回缩可保持独立共享算子或按数值要求融合。先证明正确、再测延迟；不为尚无收益的候选投入大规模自定义 kernel 工程。不得因为需要一个字面意义的 Conv2d 就忽略轻量化要求。

最终交付需明确三种口径：数学独立系数、实际部署序列化/常驻系数、运行时临时展开权重与峰值显存。用户要求训练多分支部署单分支；如果只能实现 CompactRef，必须明确是一个逻辑折叠块而非一个原生 Conv2d，若最终要求物理单核且无法高效实现，作为未达成项报告。

---

## 5. 公平的欧氏对照与初始化

### 5.1 E-LA 对应公式

对于欧氏分组 z∈R^d，使用相同 k,b,Ω 和相同低秩因子参数化（从上一节 A_aux 提取 b_aux,Ω_aux）。定义：

$$z'=z+\sum_\delta k_\delta z_{p+\delta}+b+\Omega z.$$

对应欧氏刚体变换的无穷小旋转和平移生成元，但该加法更新一般也不是有限欧氏等距变换。与 H 版本共享36个中心自由度、8个空间自由度、辅助因子形状、初始化、分组和训练预算。H 中 b 通过 t 与 z 耦合、E 中 b 为普通平移；这正是比较对象的几何区别。

E 的单核可表示为非中心 k_δ I_d，中心 $(1+k_0)I_d+\Omega$，偏置 b；同样可折叠各分支。E-Plain 与 E-Rep 的部署函数族完全相同。若使用 affine homogeneous (1,z)，可用相同结构化表达，但不必做无用 lift。不要让 E 分支承担 H 的额外算术开销来制造速度优势。

可选 E-Free：普通组内自由中心矩阵+偏置（d²+d=72个中心自由度），空间核仍8；参数量不是严格匹配，作为容量上界参考，不作为唯一几何对照。如 H/E-LA 均不佳且有通道受限证据，再添加该组。

### 5.2 完整网络初始一致性

统一从 MobileNetV2 官方预训练权重初始化；不使用上一轮最佳权重或 CALE 探针权重。所有组基线网络（encoder、原始 TAR、DCR、context none、head）逐张量相同初始化。不能仅依赖同一个 seed；新增模块初始化消耗 RNG 可能改变后续 DCR/head。建议先构建同种子 CTRL，并严格复制公共初始 state_dict，或在独立 `torch.random.fork_rng()` 内构造新增模块。确认新增模块前后四尺度原始特征和四级 logits 的初始一致性。

初始化空间核、b、Ω 全部为0。Rep 辅助生成元令 u_f 为每组独立、固定 seed 的非零单位向量（含时间及空间分量），v_f=0；此时 A_aux=0，v_f 可获得梯度，而 u_f 的初始梯度为0是预期，不是分支死亡。不要同时将两个因子置零。对比组共用相同的因子初始化规则；普通 Plain 不创建无用参数。

所有 H/E 新模块初始输出为输入，CTRL+模块与 CTRL 初始功能一致（在数值容差内）。注意这只保证初始函数，不保证优化轨迹相同。

### 5.3 尺度控制与训练数值

先使用固定输入尺度 s=1，检测从真实 TAR 输出 lift 后的半径 $\rho=\operatorname{asinh}\|z\|$、q 残差和梯度。如真实特征半径明显进入 FP32 失准区，优先使用训练集固定尺度（每级或每组，预注册方法），定义输入 $z'=s z$，输出 `Y_s/s`，E/H 共用相同 s；零更新时仍恒等。不能用测试集确定 s，也不允许仅为 H 改变有效输入尺度而不做欧氏匹配。若固定尺度不足，再单独研究光滑共同径向限制，明确会改变部署函数；本轮不默认启用裁剪、额外 gate 或 learnable curvature。

几何操作禁 AMP 和 TF32，建议本轮全部对照统一 FP32 且关闭 cuDNN TF32、matmul TF32，manifest 记录；不与旧 TF32 运行的数值直接当同协议。关闭 cuDNN benchmark 或明示 determinism 设置；若为性能开启，配对组一致。对 q 检查既看绝对残差也看尺度相对误差，避免对巨大坐标的浮点消减给出虚假合法性结论。对非法/非有限数据立即保存最小诊断并失败退出，禁止用 clamp 或 real() 隐藏错误。只允许对已证为非负量的舍入误差做有明确容差与计数的数值修复。

---

## 6. 真正的优化对照：避免再次只得到重复步长

### 6.1 核心组统一协议

新增 LA/LGR 参数全部统一 `weight_decay=0`，其他公共网络参数沿用 RepH 对照的同一 Adam 配置。主实验使用相同 base lr；主空间核和李代数参数默认 lr multiplier=1。低秩参数也从共同 lr 开始，不在 test 上调优。允许后续在 val 证据支持下预注册统一候选学习率，但 Plain/Rep 各自获得相同搜索预算。

对于空间重复参数：$k=k_m+k_a$。无正则、梯度历史一致且满足理想 Adam 条件时，Rep 的每个有效 tap 更新约为 Plain 的两倍。以每个重复空间参数 lr×0.5 构造 `MatchedSpatialStep` 诊断组，保持 WD 相同。它只能匹配线性空间核的理想步长，不保证整个 LA-Rep（含非线性低秩生成元）的有效更新相同。

### 6.2 低秩生成元为什么不是简单复制

对于损失 L(A*)，A*=A_main+A_aux(u_f,v_f)，局部雅可比 $D_{u,v} A_{aux}$ 随参数变化。普通 SGD 下，有效 A 的一阶更新包含 $J_{aux}J_{aux}^T\nabla_A L$ 这样的方向依赖项（需在实际自由坐标中计算）；Adam 的自适应历史又会改变更新。它有可能形成方向相关的预条件，也可能导致不稳定、冗余和过拟合。这是待验证的优化假设，不是已经证明的精度提升。

### 6.3 最小诊断与后续消融

每隔固定训练步（例如100或200步，所有臂同频率）采样记录：

- 折叠后的 k、b、Ω 的更新前后 L2/Frobenius 变化量与相对变化量，分开统计，不仅报告 raw 参数梯度。
- 各分支局部切向能量、生成元范数、辅助因子范数、主/辅贡献、更新方向余弦（有足够非零量时）。
- 优化器各参数组实际 lr、WD、梯度有限性与梯度范数；低秩零初始化的预期梯度行为。
- 对固定小 batch 做一步优化比对：相同有效初值、公共网络冻结或一致、WD=0，检查 Plain/Rep 空间核在匹配步长下的更新关系。

只有当 P1 暴露重参数化收益缺失或步长失衡时，再执行 I1 中的分解实验：`SpatialRepOnly`（空间展开，通道直接）、`AlgebraRepOnly`（空间直接，通道低秩展开）、`MatchedSpatialStep`。每组只改变一个核心变量。必要时为主/辅助生成元设置经 val 诊断支持的固定倍率，并提供 Plain 等预算 LR 对照。禁止简单把所有分支 lr 减半后声称优化完全等价。

---

## 7. `models_RepH/Code/` 的代码改造任务

### 7.1 本轮架构与插入位置

保留当前 MobileNetV2 原始输出 `[16@128,24@64,32@32,96@16,320@8]`（256输入）；`features[1:]` 为四级进入普通 TAR 的特征。`TARStage = TemporalRep1x1 → SiLU → RepLocalBlock`，输出四级64ch特征。首轮将 LA-LGR **追加在完整 TAR 输出之后、context 和 DCR 之前**，而不是替换已有 DW+PW 或重做 H-TAR。

```text
A/B RGB 256×256
 └─ shared MobileNetV2（预训练，端到端更新）
    ├─ [A1,B1] 24ch,64×64 ─ 普通 TAR → T1 64ch ────────────────┐
    ├─ [A2,B2] 32ch,32×32 ─ 普通 TAR → T2 64ch → LA-LGR ────┤
    ├─ [A3,B3] 96ch,16×16 ─ 普通 TAR → T3 64ch → LA-LGR ────┤
    └─ [A4,B4] 320ch,8×8  ─ 普通 TAR → T4 64ch ─────────────┤
                                                            ↓
               AuxiliaryContext(module=none) → 原 DCR → shared head
                     四级 BCE+Dice 深监督，主级预测用于评价
```

H 版单尺度：`[B,64,H,W] → [B,8,8,H,W] → Lift → [B,8,9,H,W] → LA-LGR → spatial_readout → [B,64,H,W]`。

E 版：相同 reshape 与分组，直接 E-LA 更新再 reshape。LA-LGR 模块只处理已融合特征，旧 TAR 的 A/B 交换不变性不由本模块保证；记录整网交换差异作为诊断，不强制改变原始 TAR，以免混入新变量。H-TAR v2 仍保留原代码，暂不接入本轮主臂。

默认只在 level2 和 level3（32²/16²）插入；索引为 Python zero-based 1、2。任何尺度变更须记录为独立对照。初始选择是控制成本及兼顾中层细节/语义的候选工程决策，不是经实验确定的最佳尺度。

### 7.2 新增与修改文件（建议）

| 文件 | 工作内容 |
|---|---|
| `model/layers/la_lgr.py`（新增） | 生成元构造、空间核、H/E Plain/Rep/Channel、deploy、参数与诊断接口 |
| `model/layers/lgr_geometry.py` | 复用已修正的 lift、boost、inverse_boost、kernel helpers；仅必要稳定性修复，不破坏旧臂 |
| `model/layers/la_pyramid.py`（新增） | 四尺度适配器，选定两层插入，ID 恒等、接口检查 |
| `model/casa_net.py` | 装配 LA 适配器，保留原 `reph_arm` 历史分支；`_decode` 中 TAR 后、context 前应用；`switch_to_deploy` 与 diagnostics 增加 LA |
| `train_CASA.py` | 明确 `--la-arm`、统一优化器组、val-only、完整部署验证、manifest、实际部署账本 |
| `profile_CASA.py` | 参数与 buffers、MAC、延迟、吞吐及峰值显存；支持 LA 部署路径 |
| `tests/test_la_geometry.py` | 李代数、局部闭式、合法性、梯度和协变性 |
| `tests/test_la_deploy.py` | 展开/CompactRef/DenseRef 折叠、序列化、重新加载、设备/精度 |
| `tests/test_la_network.py` | 公共初值、两尺度插入、四级输出、真实梯度与协议 |
| `tools/diagnose_la.py` | 训练/val 特征、分支干预及指标 |
| `tools/smoke_la.py` | 每臂独立快速运行，失败返回非零码 |
| `README.md`、`SOURCES.md` | 说明公式、训练/部署、原始参考来源、运行记录与限制 |

建议使用一个清晰 arm 表，不通过字符串包含关系猜测参数。`--la-arm none` 为旧默认，若 `--la-arm != none` 强制 `--reph-arm legacy --module none --tar-variant reparam --decoder-variant reparam`，防止同时启用不匹配的历史 H-TAR、HRA 或 LRep 模式。默认两级固定，只有明确阶段实验需要时才暴露尺度配置。不为每个小变体增加永久命令行开关。

### 7.3 关键代码骨架（实现指南，不是已测试完整文件）

```python
# [G,d], [G,d*(d-1)//2] -> [G,d+1,d+1]
def make_algebra(b, upper):
    G, d = b.shape
    idx = torch.triu_indices(d, d, 1, device=b.device)
    omega = b.new_zeros(G, d, d)
    omega[:, idx[0], idx[1]] = upper
    omega = omega - omega.transpose(-1, -2)
    zero = b.new_zeros(G, 1, 1)
    top = torch.cat((zero, b[:, None, :]), dim=-1)
    bottom = torch.cat((b[:, :, None], omega), dim=-1)
    return torch.cat((top, bottom), dim=-2)


def aux_components(u, v):
    u0, us = u[:, :1], u[:, 1:]
    v0, vs = v[:, :1], v[:, 1:]
    b = v0 * us - u0 * vs
    omega = vs.unsqueeze(-1) * us.unsqueeze(-2) - us.unsqueeze(-1) * vs.unsqueeze(-2)
    return b, omega


def env_center(A, X):
    # A [G,C,C], X [B,G,C,H,W]; no batch dimension in parameters
    return torch.einsum('gij,bgjhw->bgihw', A, X)


def local_update_h(X, S):
    u = boost_spatial(X, S)
    return inverse_boost(X, lift_grouped(u))
```

Rep 训练 forward 逐支构建环境向量（或在局部切坐标中求和，数学等价），保留必要诊断，避免无意义的 CPU `.item()` 同步和每步完整矩阵导出。Plain 与 Rep 都实现 `effective_components()` 返回最终 k,b,Ω（可保留梯度用于诊断），`to_deploy()` 返回真正无训练分支的新模块。只在 eval 状态转换，独立构建与重新加载。避免 `switch_to_deploy()` 递归二次折叠或修改活动训练模型；通过 deepcopy/frozen checkpoint 构建。

DenseRef：

```python
# 逻辑：W[g, out, in, dy, dx] = k[g,dy,dx] * I[out,in]
# 中心 += A[g,out,in]
# reshape [G*C,C,3,3], groups=G, padding=replicate
# H: out 为 S，随后 local_update_h；E: S + identity + bias
```

CompactRef：

```python
# 只持久化自由 k,b,omega_upper（或等价紧凑只读 buffer）
# S_sp = shared_group_conv(X, main_kernel(k))
# u_sp = boost_spatial(X, S_sp)
# u_A = t*b + omega @ z - z*(b·z)/(1+t)
# Y = inverse_boost(X, lift_grouped(u_sp + u_A))
```

所有张量跟随 input 的 device/dtype，矩阵索引正确，组内核广播不把 batch 折叠进 groups。保存/加载部署模型时持久化最小结构元数据（G,d,尺度、family、format）。ID 不存无用核；Channel-only 不计算零空间卷积；普通训练无需计算 RMS 能量。单元测试不能仅调用旧分支核组装作为所谓部署前向。

---

## 8. LA1–LA5：只做能影响下一步决策的仿真

建议目录：`models_RepH/Simulation/LA_LGR/`，MATLAB 可用于小维度公式验证，PyTorch FP64 自动微分用于实际实现测试。无需重复以往数千个已通过的旧几何组合。所有检查返回非零退出码并保存真实失败行，不能打印 PASS 就认为测试正确。

### LA1：李代数约束与切空间合法性

- d=2,4,8,16，随机 b/Ω 与辅助 u_f/v_f，验证 $A^TJ+JA=0$、$\langle X,AX\rangle_J=0$。
- 检查 $P_X(S_{sp}+AX)=P_X(S_{sp})+AX$，闭式 u_A 与通用 boost_spatial 一致。
- 检查 Y 时间坐标正、q(Y)=1、移动距离为 asinh(切范数)、零更新恒等；Boost 与 Rotation 的单独作用符合解析式。
- 公共 Lorentz 变换下：仅空间分支等变；固定 A 的完整分支通常不等变（负控制）；共轭 A' = L A L^-1 后恢复协变。不要错把固定 A 不等变判为几何非法。
- FP64 常规坐标尺度目标 max abs 1e-10 内，李代数反对称残差约1e-12内；压力档分开给尺度相对误差。不同尺度/范数应在报告中标注，不用绝对阈值掩盖溢出。

### LA2：通道机制与真实弱点对应

在恒定区域、阶跃边缘、细线、小块、孤立噪声以及不同通道组合下，比较 H-LGR、H-LA-Channel、H-LA-Plain、E 对应组。仅检查可以验证的机制：恒定区域通道响应、旋转/boost 对方向与半径的不同作用、局部噪声是否被过度放大。记录输入/输出范数、角度、切向量、前后差异与合法性。

构造相同邻域空间核而不同中心生成元的反例，证明独立通道自由度不是由改变标量空间核就可完全代替。不要声称固定生成元可以自动区分真实变化与伪变化。

### LA3：严格折叠与部署工件

对 Plain、Rep、Channel、E/H 进行：

1. 展开分支前向（显式 S_j）。
2. 直接用折叠 k*,b*,Ω* 构造紧凑模块前向。
3. DenseRef 真正的单次矩阵 grouped Conv2d 环境前向（E 为 affine 核）。
4. 保存紧凑部署模型，重新构建、加载、推理。

比较环境聚合 S（等价路径存在时）、局部 u、完整 Y、readout。覆盖非零随机核、非零低秩因子、零核、极端但有限核、不同 batch、边界、非方形特征、多层连续。负控制：翻转一个生成元符号、改变 padding 或漏掉时间坐标，必须检出非等价。FP64 常规 max abs≤1e-10，FP32 预期≤2e-5（局部常规幅值）；高半径压力档必须单独报告并分析，不能以随机小半径 PASS 替代真实特征验收。

### LA4：梯度、一步更新与数值压力

- `torch.autograd.gradcheck` 使用 FP64 小张量、实际训练 forward。必要时有限差分校验 b/Ω/低秩因子、k 和输入 z。
- 低秩 u_f 非零、v_f=0 时，u_f 第一步梯度为0符合理论，验证 v_f 存在任务梯度；扰动后两因子均可训练。不能用全参数第一步非零作硬门。
- 实际训练初始化时 H/E 模块输出与 CTRL 相同，反向梯度正常传给上游；H-Plain 与 H-Rep 初始 fold 完全匹配。
- 在 0、0.25、0.5、1、2、4、8 等合理输入空间模长档（明确是向量模长而非测地半径）以及不同更新幅值下检查 FP32/FP64；重点覆盖随后真实数据读到的区间。检查 q、相对误差、NaN/Inf、更新范数、数值误差对 logits 的影响。
- 检查训练/部署设备迁移、单样本/多样本一致性（eval）、fold 后梯度无须保留训练参数。

### LA5：小型学习实验（诊断，不作为真实训练的精度门）

A. 教师恢复：独立生成固定 k*,A*，H/E 各自以所属部署公式生成目标；单/多分支共享有效初始值，至少3配对 seed、600步或达到已知低误差。比较同几何内部的收敛、有效核和目标误差。不同几何教师生成不同目标，绝对 MSE 不可跨几何直接比较。先确认正控能学习。

B. 公共目标局部结构任务：从相同输入生成干净目标或有真实空间标签的变化小场景，任务不能由指定固定生成元天然解决。H/E 用相同输入、读出头与数据划分；如分类包含方向随机变化，使用相同容量的非线性分类头或对称变化编码，避免线性头无法识别方向随机的幅度信号。控制类别比例、伪变化和真实变化幅值重叠。可省略此 B 若 LA1–4 已通过且真实训练资源允许，但需记录原因，不声称已经完成。

C. 有效步长诊断：同一小 batch、WD=0 对比空间 Rep/Plain 与 MatchedSpatialStep，实测折叠核一步变化；观察低秩辅助的方向性梯度与优化差异。

学习实验建议使用独立训练/验证/测试随机数据生成器，禁止用相同数据种子生成重复 val/test。指标由经过独立小例子校验的标准实现计算；固定概率阈值0.5、logit阈值0。合成任务结果仅辅助定位，不以低于欧氏为理由自动禁止 P1。

### S0：整网真实数据冒烟

每个 P1 臂执行 1 个 forward/backward + 20–100 步真实 train batch（单独 smoke 目录、独立权重、禁止复用到正式训练）。真实 val 小批 eval、严格 fold、显存和速度预估；验证实际每个分支任务梯度、输入/输出尺寸、上游梯度、有限性。关闭旧 H-TAR、RMS、DC，确认只有预定模块参与训练。若不通过，修复并记录，不启动 P1。

## 9. 真实端到端训练协议与实验矩阵

### 9.1 共同设置

仅 LEVIR-CD-256、SYSU-CD-256。使用实际服务器 `list/train.txt`、`list/val.txt`、`list/test.txt`，以含扩展名的 sample name 匹配 A/B/label；标签 gray≥128 为1。正式实验前核对 split 文件互斥、样本存在、标签读取与同步增广。无需重新下载数据，不访问其他项目 cache。

| 项目 | 本轮设置 |
|---|---|
| 输入 | 普通 RGB A/B，256×256，ImageNet 归一化 |
| 骨干 | 原始共享 MobileNetV2，官方预训练，端到端训练 |
| TAR / DCR | 原始 `reparam` / `reparam`；`module=none`，沿用相同辅助 guide 配置，不加 HRA、detail、edge loss |
| batch | 32；如实际显存不能满足，先记录，统一调整所有比较臂而不是只改双曲组 |
| 优化器 | Adam，lr=5e-4，betas=(0.9,0.99)，eps=1e-8；新增 LGR/LA 参数 WD=0；公共参数保持一致 |
| 学习率 | poly 0.9，继承实际代码 warmup 行为；仅首 epoch 且 step<200 时 warmup，不声称跨 epoch 固定200步 |
| 损失 | 原训练入口四级 BCE+Dice 等权；共同 AuxiliaryContext 的训练辅助权重沿用原协议并写明；不为新模块增加专属损失 |
| 增广 | 当前 RepH 数据增强实现：resize、同步 crop-resize、flip、rotate90、交换时相等；实读 runtime 代码确认 |
| 选择 | 独立 val F1@0.5，best epoch，相同 F1 更新；记录 best 和 last |
| 主评价 | 概率 >0.5，像素全局混淆矩阵；Recall/Precision/OA/F1/IoU/Kappa |
| 随机性 | 配对 seed、公共参数初值、数据生成器与顺序、worker 设定一致；不挑 seed |
| 精度 | 全臂 FP32，训练关闭 TF32 与 AMP；数值/速度设置记录在 manifest |

确认 `--val-only` 仅构建 train、val，不构建 test loader；P1/P2-F 不允许输出正式 TEST 区块。任何旧 warmup、guide 权重、优化器正则及训练路径与本表冲突时，先以实际源码检查并明确共同协议，不隐式修改。所有任务必须从相同 MobileNetV2 预训练重新开始；P1 的 8K 权重不用于 P2 的正式40K组。

当前服务器说明：LEVIR train=7120，SYSU train=12000。若 `drop_last=True` 且 batch32，LEVIR 每 epoch 222步，SYSU 每 epoch 375步。目标步数向上取整到完整 epoch：

| 数据集 | 8K目标 | 40K目标 |
|---|---:|---:|
| LEVIR | 37 epoch / 8214步 | 181 epoch / 40182步 |
| SYSU | 22 epoch / 8250步 | 107 epoch / 40125步 |

以服务器实际列表、loader 长度为准，若有差异须记录原因。同库对照实际步数完全一致；不要拿不同库的步数做直接效率比较。

### 9.2 P1：8臂 × 2库，单配对种子，共16个任务

seed 2333。所有新增模块都在相同 TAR 输出的32²、16²尺度上，输入、输出均64通道。CTRL 不添加算子；H/E-LGR 为原标量空间更新；LA 为新增中心李代数变换。第一轮不启用 RMS、DC、额外门控和 H-TAR v2。

| ID / `--la-arm` 建议值 | 空间核 | 中心通道更新 | 展开训练 | 用途 |
|---|---|---|---|---|
| C0 / `none` | 无 | 无 | 无新增 | 原 TAR+DCR 控制 |
| C1 / `e-lgr-plain` | E 标量 | 无 | 单 | 欧氏标量局部更新 |
| C2 / `h-lgr-plain` | H 标量 | 无 | 单 | 原 LGR 在新落点的表现 |
| C3 / `e-la-plain` | E 标量 | E 旋转/平移 | 单 | 匹配 E 的通道与空间容量 |
| C4 / `h-la-plain` | H 标量 | H 完整生成元 | 单 | 检验几何及通道收益 |
| C5 / `e-la-rep` | E 标量 | E 完整+低秩 | 多 | 欧氏结构重参数化 |
| C6 / `h-la-rep` | H 标量 | H 完整+低秩 | 多 | 本轮主候选 |
| C7 / `h-la-channel` | 无 | H 完整生成元 | 单 | 仅通道几何更新 |

建议先启动 C0、C2、C4、C6 的 SYSU/LEVIR 任务，按可用 GPU 空位补其他臂；完整比较必须包括 C1/C3/C5/C7，不能只完成主臂就宣称贡献。若发现某臂数值错误，只冻结并修复该轮受影响实现；若修复改变公共协议或共同代码，则所有受影响的比较臂同轮重新运行，保留原始记录。

核心比较表（各库分别计算，单位 pp）：

- Δ_local,H = F1(C2)−F1(C0)，原 LGR 的独立收益。
- Δ_channel,H = F1(C4)−F1(C2)，新增通道生成元收益。
- Δ_spatial,H = F1(C4)−F1(C7)，有通道更新时空间分支的附加收益。
- Δ_geometry = F1(C4)−F1(C3)，同容量双曲与欧氏差异。
- Δ_rep,H = F1(C6)−F1(C4)，双曲展开训练独立收益。
- Δ_rep,E = F1(C5)−F1(C3)，欧氏展开收益。
- Δ_interaction = Δ_rep,H−Δ_rep,E，几何与重参数化交互。
- Δ_total = F1(C6)−F1(C0)，相对于原基线的整网收益（含新增参数与算力）。

8K 结果只用于诊断与候选筛选，不宣称稳定提升。建议预先将约0.3 pp 作为短训值得重视的实际差异量级，将约0.5 pp 的一致下降作为需重点诊断的信号；不是显著性检验，也不因历史单种子结果调整门槛。只要未出现明显或不可修复退化、有真实机制证据且成本可接受，就应安排核心组40K。不要重复前几轮“短训小于0.5pp所以永远不训练40K”的做法。

### 9.3 D1：短训结束后的实质性机制诊断

从各臂 best/last checkpoint 提取相同 val 图像、相同输入尺度和指标。诊断使用 train/val，避免 test。优先完成 SYSU（目前几何负收益最明显），同时在 LEVIR 检验是否存在数据集差异。

只看参数范数、gamma 或梯度非零不够，必须结合任务结果。记录：

| 类别 | 具体观测 |
|---|---|
| 输入 | 各级 TAR 特征范数、各组 lift 半径、原始变化与背景分布 |
| 几何 | 输入/输出 q 残差、未来支比例、半径 p50/p90/p99/max、局部位移范数和 asinh 范数 |
| 核 | 各组有效 k 的范数、符号、中心系数、训练前后变化、实际有效步长 |
| 通道 | b / Ω 的范数、rank 或奇异值诊断、主/辅 A 范数和相对贡献 |
| 分支 | 空间 u_sp、Boost u_B、Rotation u_R、辅助生成元的局部能量及方向冲突 |
| 判别 | 变化/未变化站点的响应、分支响应与预测错误相关性；AP、AUC 或可分性使用一致标签和分数 |
| 任务 | 整图全局 F1、Recall、Precision、IoU；固定定义的小目标、边缘和内部表现 |
| 优化 | 收敛曲线、梯度有限性、有效 lr/WD、best 与 last、RNG 与重跑来源 |
| 成本 | 训练与推理峰值显存、推理延迟、实际 fold 参数与算子成本 |

小目标以训练/验证上预先定义的连通区域面积分桶；边缘使用固定像素宽度的 GT 边界带（例如2px，记录腐蚀膨胀与空集规则），避免分母为0。不要把普通背景误检全部命名为伪变化；若要称困难背景，使用固定样本定义或经过人工确认的典型场景。不要用错误阈值将 logits 直接与0.5比较。

最重要的干预：在已训练 H-LA checkpoint 上，仅 eval 验证，分别令 k=0、b=0、Ω=0、A_aux=0、全部 LA 更新为0；保留所有其他参数。对比完整模型的验证结果与四尺度特征。空间和通道分支的作用可能相互依赖，干预只是已训练网络的依赖证据，不能代替独立重新训练的消融。记录 Rep 的 A_aux 可移除性和其与 A_main 的抵消/强化情况，不从单个分支参数大小直接推断重要性。

新增训练前后几何响应例图必须对应真实验证样本和固定样本选择规则，包含正例、负例、失败例，不能仅展示最好案例。

---

## 10. I1：如何迭代（明确优先级，不重新无目标造模块）

### 10.1 决策顺序

首先修复实验可信性与数值错误；其次判断通道表达；再判断多分支参数化；最后才考虑扩大模型或更改应用位置。

| P1 / D1 结果 | 解释边界 | 唯一优先下一步 |
|---|---|---|
| H-LA-Plain 明显优于 H-LGR，且 H-Rep 也提升 | 通道与展开均有初步证据 | 进入40K确认，不加模块 |
| H-LA-Plain 提升但 H-Rep 下降 | 通道机制有价值，展开优化仍有问题 | 先做 AlgebraRepOnly / SpatialRepOnly / MatchedSpatialStep 小对照，保持部署族 |
| H-LA-Channel 与 H-LA-Plain 持平、去 k 无影响 | 空间支路可能冗余 | 只比较同族、通道展开和完整空间+通道，评估轻量化取舍 |
| E/H-LA 都无提升，E-Free 明显有效 | 受限生成元可能不够表达任务 | 研究更具表达力的几何生成元/局部矩阵族；先明确具体缺失能力，不直接扩大所有核 |
| E-LA 有提升但 H-LA 无提升，H 位移/半径异常 | 可能是几何尺度或数值条件 | 共用固定尺度 s 对照，或小范围控制局部更新强度，重新检查 H/E；不加 loss |
| E-LA 有提升但 H-LA 无提升，数值正常 | 当前双曲形式/任务落点可能不匹配 | 诊断 rotation/boost、弱变化与背景；条件性比较不同尺度或在 TAR 局部块前后插入，不先双曲化全网 |
| H-Rep 明显高于 H-Plain 但不高于 CTRL | 重参数化可能有效，实际精度尚不够 | 给核心组40K机会，并检查是否能替换旧块降低成本，不能称整网 SOTA |
| H/E 组全部持平，真实干预无差异 | 新模块可能贡献较弱或被基线覆盖 | 先测足够训练预算和真实输出敏感性；若依旧无效，停止该具体 LA 结构的扩展，保留双曲重参数化总体目标 |
| H 性能有效但部署成本不可接受 | 精度与工程目标尚未同时达成 | 先验证 CompactRef 与 FusedCompact；若仍不经济，再缩小应用尺度/组维度并做独立对照 |

“明显”“提升”等表述均须结合配对结果、验证曲线与实际效应量。单种子不称稳定，不在 test 上决定分支。I1 每次只开启一个主要变量；记录方案版本、动机、改变内容和预先冻结的对照。所有失败保留结果，不在表中覆盖。

### 10.2 本轮允许的有限迭代优先级

**优先级A：通道表示正常但展开收益不足。** 先运行以下三种最小消融：

- H-LA-SpatialRepOnly：空间16参数，中心36参数，合计52/组。
- H-LA-AlgebraRepOnly：空间8参数，中心36+18参数，合计62/组。
- H-LA-Rep-MatchedSpatialStep：仍70参数，只将空间重复参数 lr×0.5，所有 LA 核 WD一致。

与同轮 C4、C6 比较，必要时 E 侧做对应消融。若结果表明仅中心低秩展开有效，最终可以删掉重复空间辅支，而不必坚持所有原有分支。若只是步长收益，用单支匹配 lr 控制后再归因。

**优先级B：高半径或回缩过强。** 使用训练集统计确定公共尺度 s，或统一的固定更新倍率 λ（作用于完整 u，H/E 对照匹配），保持零初始恒等。不随意加入多种 learnable gate、截断、归一化或分支 loss。若使用 λ 可折入 k,b,Ω 且固定，明确参数账本。动态输入依赖 λ 如不变地保留在部署中，则另列成本与函数族，不称可静态折叠。

**优先级C：当前受限中心生成元不足。** 只有 E-Free 或训练后干预显示旋转/平移族不足，才研究更一般的中心环境矩阵 B：$V=P_X(BX)$，其中不再要求 B 为李代数。切投影仍保证合法性，折叠仍可加；但它不再是“纯李代数生成元”，且标量 I 的作用在切投影中消失，独立参数须重新推导。以去除迹/相应冗余后的完整矩阵与 E 自由矩阵做容量公平对照。不能未经验证就把此备选混入主 LA-LGR，也不把新增普通自由矩阵误当李代数贡献。

**优先级D：应用位置。** 若新增模块被旧 TAR 局部块的表达覆盖，但确有几何有效性，可比较 `TAR temporal fusion → Lift → LA-LGR → readout` 替换旧 `RepLocalBlock`，或只在64²/8²中的一个额外尺度启用。此时需要重新训练，并用同拓扑/同容量欧氏替换对照；不能把追加与替换结果混为一项贡献。

I1 先在 SYSU 针对最明确失败原因做最小 paired short run（建议最多3个新候选/一轮），在 LEVIR 验证同一修改。若有足够资源，应优先推进40K关键对照而不是扩张几十个短训臂。候选有明确负向证据时停止它，不要求通过不断试错强行产生正结果。

---

## 11. P2：40K多种子确认与独立测试

### 11.1 P2-F：冻结核心候选后，正式预算 train/val

建议至少三个新的配对种子 2334、2335、2336（也可预先固定含2333的三种子，但不能事后替换不利种子）。统一40K预算、同一数据划分和初始化规则，从预训练重训，使用 val 选模。

最小确认矩阵：CTRL、E-LA-Plain、E-LA-Rep、H-LA-Plain、H-LA-Rep（或根据 I1 锁定的同族展开版本），共5臂×2库×3seed=30任务；若要正式归因通道收益，必须加 H-LGR-Plain，共36任务。资源有限时，先在两库完成成对核心对照，避免只做单库或只训练改进臂。若改为新部署函数族，须同时重建 Plain/Rep E/H 对应组，不能复用旧异族结果。

P2-F 阶段仍使用 `--val-only`，只进行 train/val。锁定网络、超参、尺度、部署形式、随机种子后才进入 test。不得用 test F1 选取最优臂、seed、epoch、阈值或后续改进。

### 11.2 P3：锁定后的 test 评价

建议实现只读评估入口（如 `tools/eval_locked.py`），加载 P2-F 运行 manifest 与 `best_model.pth`，恢复对应冻结网络结构，执行 eval 与真实 fold，才创建 test loader。正式 test 只评估已经冻结的模型及对照。可复用训练入口的 `evaluate`、metric_tool、ThresholdCounts 等共同逻辑，避免重复训练或不同指标口径。

主指标统一 prob>0.5。若保留 val 阈值校准作为诊断，只能列为次要结果，禁止主表用校准阈值。正式结果取每个 `train_log.txt`（或明确的独立 test 日志，collector 必须同步适配）最后一个完整 `=== TEST RESULTS ===` 至 `=== END TEST RESULTS ===` 区块。VAL PROBE 不能进入正式指标表。每次正式评估记录对应训练任务、checkpoint、best epoch、实际运行源码、split、阈值与部署版本。

统计：逐 seed 列表、均值、样本标准差、配对差值和置信区间（3 seed 区间通常较宽，明确不确定性；必要时预先扩展到5个配对 seed）。可用图像级 paired bootstrap 做验证/测试图像不确定性诊断，但不能代替跨训练 seed 方差；若同一场景裁片存在相关性，优先按场景聚类，缺少场景元数据则说明限制。

评价目标：几何与重参数化的效果分别报告，关注是否在两个库上正向或至少无明显退化，同时保持部署参数≤5M和有竞争力的实测延迟/显存。候选实际意义门槛可预先设为均值 F1 提升≥0.3pp 且跨库/种子有合理一致性，但不是显著性阈值；若差异更小且部署明显更优，也可报告精度-成本折中，不能宣称稳定精度优势。不要把短训或历史不同协议指标作为正式结果。

---

## 12. 服务器执行与历史管理

### 12.1 工作环境与资源

本地仓库：`F:\Code_Repositories_2\CursorCode\CASA-CD`。服务器 RSML-3，项目 `/home/yqwang/projects/CASA-CD`，2× RTX5090（32GB/卡，实际以 nvidia-smi 为准）。连接依照 `.codex/ssh.py` 或 `.codex/status.py`，只从 `.vscode/sftp.json` 获取连接配置，不展示任何凭据。

项目默认环境 `casacd`，上轮报告实际使用 `lsrep`（Torch 2.14+cu132）。本轮优先沿用已验收的 RepH 可用环境，明确记录 python 绝对路径、Torch/CUDA/cuDNN、GPU、依赖。不要混用旧环境造成不可归因的差异；以 `.codex/SERVER.md`、当前真实环境和 run_one.sh 为准。预训练路径：`/home/yqwang/projects/CASA-CD/pretrained_weight/mobilenet_v2-b0353104.pth`。

数据根 `/share_datasets/CD`。建议新目录：

```text
train_scripts/CASA-RepH/Run3_LALGR/
  pipeline.py          # 唯一调度器
  run_one.sh           # 单任务入口
  jobs.json            # 冻结的阶段任务表
  collect.py           # VAL/TEST 分开收集
  README.md
服务器日志：/home/yqwang/outputs/CASA-CD/CASA-RepH/Run3_LALGR/
  runtime/Code/        # 本轮冻结的运行源码，不覆盖活动任务
  <stage>/<dataset>/<arm>/seed_<seed>/
  smoke/               # 永不混入正式结果
  analysis/
  pipeline_status.json
服务器权重：/share_datasets/yqwang/checkpoints/CASA-CD/CASA-RepH/Run3_LALGR/
本地汇总：outputs/CASA-RepH/Run3_LALGR/analysis/
```

具体路径以当前项目约定为准，若调整新路径不得移动或删除旧任务权重。先查询实时 pipeline_status、进程和 GPU 资源；不得重复启动、杀掉其他任务或覆盖活动运行源码。冒烟和正式任务使用不同 output/checkpoint 目录。错误重跑创建独立 attempt 目录，保留原日志/权重、退出码和原因。

### 12.2 启动命令模板

在本轮代码已正确实现并通过 S0、且用户已授权真实训练的前提下执行；当前文档不是已经运行的命令记录。

```bash
# PY、ROOT、DATA、OUT、CKPT、GPU 由当前 run_one.sh/pipeline.py 设置
cd "$ROOT/runtime/Code"
CUDA_VISIBLE_DEVICES="$GPU" "$PY" -u train_CASA.py \
  --dataset-root "$DATA" --output-dir "$OUT" --checkpoint-dir "$CKPT" \
  --pretrained /home/yqwang/projects/CASA-CD/pretrained_weight/mobilenet_v2-b0353104.pth \
  --module none --reph-arm legacy --tar-variant reparam --decoder-variant reparam \
  --la-arm h-la-rep --max-steps 8000 --batch-size 32 --seed 2333 \
  --selection-split val --val-only --device cuda:0 --num-workers 2
```

`--la-arm` 为拟新增接口，先实现再使用。每个任务记录物理 GPU placement，不把 CUDA_VISIBLE_DEVICES 后的 cuda:0 当成物理 GPU0。并行槽数根据实测峰值及留量设置，不默认一张卡跑两个任务；允许按已授权资源跨库补位，优先 LEVIR→SYSU。若服务器被其他任务占用，保留待运行状态与实际原因，不冒称已训练或擅自停止外部进程。

### 12.3 调度与结果验收

pipeline 每个任务唯一标识 stage/dataset/arm/seed/attempt，记录 queued/running/completed/failed、PID、物理卡、真实步数、退出码、运行路径。以成功退出且完整对应结果块/JSON 同时存在作为完成条件，不用单个 DONE 文件证明全批成功。启动前检查目标是否已存在活跃进程或完整结果。失败不自动覆盖/删除，不擅自重启，先定位失败原因。

保存实际运行源码 `source_code.tar.gz` 和 manifest；新候选代码若有改变，使用新 runtime 版本及任务组。续训检查 optimizer、scheduler、epoch/step、随机状态以及 loader 顺序；缺失则明确非精确续训。新40K组从预训练开始，不续训 P1。

collector 分离 VAL PROBE 和 TEST RESULTS，解析最后一个完整区块，校验 dataset、arm、seed、actual_steps、selection_split、test_evaluated、对应 source archive。每个单元格保留历史，不用旧 smoke 或 checkpoint 名推导正式指标。README 更新真实完成情况，Git 只提交源码、文档、指标表和规定快照，不提交权重、数据、outputs 或凭据。未经授权不额外修改主线 `models/`。

---

## 13. 部署与轻量化的验收

### 13.1 理论成本预估（两级新增模块，不是实测）

G=8,d=8，两尺度 32²+16²=1280位置。稠密 H 单矩阵3×3 kernel 每像素 8×9×9×9=5832 MAC，两级约7.46M MAC（单样本，仅环境卷积）。CompactRef 标量空间聚合每像素 8×9×9=648 MAC；完整中心环境矩阵作用每像素 8×9×9=648 MAC，合计约1.66M MAC，两级不含 lift、boost、回缩及元素运算。采用闭式 u_A 的实际乘加数可更少，须按实现重新统计。上述为理论近似，不代表 RTX5090 延迟。

E 侧不需要额外时间维和双曲运算，其理论成本不同，应诚实报告。不能强行增加 E 的无用时间维计算，使 H 显得更快。

### 13.2 参数与模型资产口径

分别输出：训练 Parameter 总数/可训练数；部署 Parameter 数；部署有效核独立系数（包括可折叠学习值保存在 buffer 的部分）；模型常驻与序列化的实际存储标量及字节（与 BN 固定常量等 buffer 分类列出）；运行时临时展开核、峰值显存。

当前 CTRL 工作源码的旧报告训练参数约2.047M，但实际部署值不能从报告的 `[TOTAL-PARAMS]` 直接取得；本轮重新测。预计 LA-Rep 两尺度仅新增1120个训练标量、704个紧凑部署学习系数，但实际整个网络的参数与存储要用真正部署实例统计。整网训练/部署比可能很接近1，不能把块级1.59倍声称为整网1.59倍。追加版若增加延迟/参数，即使仍低于5M，也不能宣称减少了相对于 CTRL 的推理开销；需要替换版独立验证。

### 13.3 严格部署检查

从实际训练完成的每个候选 best checkpoint 创建 `eval()` 模型，deepcopy 后转换，确保训练分支、辅助因子、无用 BN/参数被真正移除。对多个固定 val batch（覆盖不同半径、变化比例、边界和弱变化、batch=1/多样本），关闭 TF32、AMP：

- 检查两级 LA 环境/局部坐标、完整双曲输出和 readout 的误差及 q；记录 FP64 小例和 FP32 真实输出。
- 比较整网四级原始 logits 和 sigmoid 概率，报告各级 max abs、相对误差和有限性。
- 主级概率 max abs≤2e-4 为沿用项目 strict_fp32_fold_v1 的硬门，目标更严；其余级和 logits 也设预先固定的合理误差阈值（建议同样2e-4，并按输出尺度补相对误差），不可只看首级。
- 记录 prob>0.5 的二值翻转数和比例；目标0，若非零检查 near-threshold 样本，不能用概率平均差掩盖。
- 保存独立部署资产，重建、重新加载、再比较。CompactRef 与 DenseRef 单独核验；实际最终部署路径按同一规则验收。

训练多分支与 eval 折叠在实数算术等价；不声称含 encoder BN 的整个网络 train/eval 输出逐位相同。FP32 偶发差异须区分计算顺序与结构错误。

### 13.4 真实 GPU benchmark

仅在可独占或负载稳定的 RTX5090 上测；同时记录其他进程占用，避免并发训练影响测量。输入固定 A/B RGB 256×256，batch=1 与32分别测，部署 `predict()` 主级输出，模型 eval/no_grad 或 inference_mode；FP32 关闭 TF32 为主口径，若额外测 AMP/TF32 必须所有臂同设置且单独报告数值差异。每种至少50次 warmup、200次 CUDA event 计时，重复至少3轮，显式同步，报告均值、中位数、p95、吞吐量和峰值已分配/保留显存。包含 lift、环境聚合、回缩和 readout；网络数据搬运与预处理是否计入明确注明。

对比 CTRL、E/H-LA-Plain/Rep 的紧凑部署（同族 Plain/Rep 折叠后结构相同，计算图应一致）、DenseRef；若有 FusedCompact 加入真实比较。另测训练展开与部署速度，仅作阶段比较，不以 training→deploy 加速替代与 CTRL 的公平推理比较。

THOP/fvcore FLOPs 若遗漏 boost、sqrt、点积、逐元素、动态权重构建，必须列出遗漏项；MAC 与 FLOP 不混用。轻量化最终以实际延迟、吞吐、显存和参数账本为主，不仅以理论自由系数判断。

---

## 14. 后续扩大双曲范围的条件与最终交付

本轮不将整个 TAR/DCR 一次性双曲化；这不是否定全面双曲网络，而是先分离 LA-LGR 本身的价值。

若通过 P2/P3 验证，后续顺序建议：

1. **TAR 局部块替换**：保留旧 temporal fusion，只用 LA-LGR 替换 RepLocalBlock，检查减参/减算及同容量 E 替换对照。
2. **双曲 TAR 接入**：采用已经验证的 H-TAR v2 中点、时相对称变化等机制，或基于实际弱点改进，保持 LA 固定，验证是否恢复真实时相几何表示收益。不能直接用旧 H-TAR ID 的负结果替代新的组合消融。
3. **双曲 DCR 条件验证**：若连续多尺度保留完整 Lorentz 表示有证据价值，设计合法插值（非负环境插值后归一化或明确几何插值）、多尺度融合与局部回缩，不直接对完整双曲点做普通欧氏相加后声称合法。单独控制解码器拓扑、参数和 readout；本轮不实现。
4. HRA/压缩 QKV 作为既有独立模块后续恢复，必须用相同 context 对照，不能把 HRA 提升归因于 LA。

### 14.1 研究新颖性与表述边界

本轮公式来自标准 Lorentz 模型、李代数定义、切空间投影和回缩；这些数学基础本身不是新发明。可能的新颖性来自面向轻量变化检测的特定结构化生成元/局部空间更新、非线性低秩展开与严格折叠的组合及真实证据。本文未完成独立全面新颖性检索，不宣称首创。正式论文前需要核对2024–2026年双曲卷积、Lorentz 神经网络、流形优化及结构重参数化工作的原始论文和官方实现，区分已发表与预印本；本轮不引用未经验证的具体文献题名。检索不能替代实验。

严格区分：几何合法性、部署等价、优化收益、几何任务收益和实际轻量化收益。只有证据分别支持才能分别声称。多分支辅助因子参数化不自动“学习额外知识”；若用户目标要求至少两类信息收益，需以空间结构/通道关系的独立消融及小目标/边界或其他真实指标建立证据，不能仅靠结构示意图。

### 14.2 交付清单

- 本轮实现源码、单测与可复现运行入口。
- LA1–LA5/S0 验收报告、原始数值、失败档、实际训练前后 fold 检查。
- 两库 P1 全部逐任务 val probe、实际训练曲线、manifest、运行源码快照、调度记录。
- D1 真实特征/有效核/生成元/分支干预报告与完整例图。
- 如需 I1，每项改动的预注册对照、数据和决策；如未执行说明理由。
- P2/P3 配对种子正式结果、完整 TEST 区块、训练/部署参数、FLOPs、实际 GPU benchmark；未完成项明确状态。
- 完整结论文档：直接事实、证据支持的推断、未验证假设、限制、下一步分别表述。
- 更新 `models_RepH/README.md`、`Code/README.md`、本轮指标表、源码快照，按授权提交推送。

### 14.3 本轮基准证据（固定提交）

- [RepH v2 结论与 P1-A/P1-B](https://github.com/YuqiWang-code/CASA-CD/blob/91c7344f3b048481d6d587d905fe3c781beb0c04/models_RepH/docs/temporary/RepH/RepH_v2_结论.md)
- [LGR v2 几何算子](https://github.com/YuqiWang-code/CASA-CD/blob/91c7344f3b048481d6d587d905fe3c781beb0c04/models_RepH/Code/model/layers/lgr_geometry.py)
- [H-TAR v2](https://github.com/YuqiWang-code/CASA-CD/blob/91c7344f3b048481d6d587d905fe3c781beb0c04/models_RepH/Code/model/str_hyper_tar.py)
- [原 TAR](https://github.com/YuqiWang-code/CASA-CD/blob/91c7344f3b048481d6d587d905fe3c781beb0c04/models_RepH/Code/model/str_tar.py)
- [CASANet 装配](https://github.com/YuqiWang-code/CASA-CD/blob/91c7344f3b048481d6d587d905fe3c781beb0c04/models_RepH/Code/model/casa_net.py)
- [训练入口](https://github.com/YuqiWang-code/CASA-CD/blob/91c7344f3b048481d6d587d905fe3c781beb0c04/models_RepH/Code/train_CASA.py)
- [上轮 run_one.sh](https://github.com/YuqiWang-code/CASA-CD/blob/91c7344f3b048481d6d587d905fe3c781beb0c04/train_scripts/CASA-RepH/Run2_HTARv2_LGRRMS/run_one.sh)
- [上轮 P1-B 调度](https://github.com/YuqiWang-code/CASA-CD/blob/91c7344f3b048481d6d587d905fe3c781beb0c04/train_scripts/CASA-RepH/Run2_HTARv2_LGRRMS/p1b_dispatch.sh)
- [上轮 collector](https://github.com/YuqiWang-code/CASA-CD/blob/91c7344f3b048481d6d587d905fe3c781beb0c04/train_scripts/CASA-RepH/Run2_HTARv2_LGRRMS/collect_p1a.py)

服务器环境与数据规则另见项目提供的《RSML-3 服务器环境与变化检测数据统一说明》及实际 `.codex/SERVER.md`；本轮并未直接核查服务器实时 GPU、原始日志或权重，所列路径和历史运行状态不是实时连接结果。

---

## 15. 给执行代理的最后要求

先读取仓库 AGENTS.md、README、`.codex/STATE.md`、`.codex/SERVER.md` 和本轮基准提交的相关实现，明确当前工作源码与服务器冻结源码。检查现有队列和资源。随后按本文件 R0→M1→LA1–LA5→M2→S0 的顺序实现与验收，不随意扩展研究范围。若某个公式、实现或数据存在问题，先修复并给出可验证证据；完成真实两库 P1 后，按 D1 和 I1 决定是否做一轮针对性修正，再推进配对40K。

**本轮主要目标不是增加更多双曲公式，而是在相同部署函数族下，建立真正有通道几何表达能力、具有可解释展开优化机制、能严格折叠且在真实变化检测上有竞争力的算子。** 即使结果仍负向，也应定位具体失效环节，而不是否定所有双曲空间研究或通过测试集反复寻找正结果。

本文已完成研究设计，未改仓库或启动训练。所有候选公式、代码骨架、参数量预估、实验门槛与迭代分支都是待验证方案；最终结论只能来自实际执行后的证据。
