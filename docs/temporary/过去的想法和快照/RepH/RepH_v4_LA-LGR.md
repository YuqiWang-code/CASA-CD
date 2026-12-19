# RepH v4：LA-LGR-Corrected 双曲李代数结构重参数化——修复、验证与下一轮迭代完整任务书

> 项目：CASA-CD，`models_RepH/` 独立探索线；供本地 DSH / Codex 等研发代理直接执行。  
> 审查基准：GitHub `YuqiWang-code/CASA-CD`，提交 `5c9ec177f3dfb8fff7a83b06283ae922ef8f7489`。  
> 新轮次建议：`CASA-RepH/Run4_LALGR_Corrected`，按真实目录编号调整，不覆盖旧轮次。  
> 研究范围：普通 RGB 双时相全监督二值变化检测；仅 LEVIR-CD-256、SYSU-CD-256。  
> 本文是研究设计与执行协议，不是已完成训练报告。新增机制的精度贡献、实际效率和文献新颖性均尚未建立。

---

## 0. 总决策：先把上一轮真正做正确，再进行受控迭代

本轮不放弃双曲空间结构重参数化，也不再直接发明一种完全不同的结构。上一轮 LA-LGR 最重要的低秩李代数分支在当前工作源码中使用双零初始化，理论上不能获得任务梯度；实际实现也偏离了原定的统一局部回缩公式。因此，Run3 不能作为原定 LA-LGR 机制的完整否定证据。

**唯一首轮主候选：LA-LGR-Corrected。** 保留原始 TAR/DCR，在 TAR 输出的 32×32、16×16 两尺度接入双曲局部算子；将空间分支、完整李代数中心分支、低秩李代数辅助分支统一在原输入点的局部切空间中融合，一次共享回缩。先恢复正确公式，再验证低秩展开独立收益。暂不启用 H-TAR v2、RMS、DC、HRA 和双曲 DCR。

后续 Lorentz Strain（方向选择性非等距形变）是条件性第二阶段，不允许提前混入修复版。研究应回答真实任务中的三个不同问题：

1. 可学习的双曲通道几何变换能否优于同落点的标量局部更新？
2. 在同容量、同初始函数、同部署函数族下，双曲展开训练是否优于直接训练？与欧氏展开相比如何？
3. 最终算子是否能以真实的紧凑单路部署获得具有竞争力的精度、参数量、延迟和显存？

执行顺序：

```text
R0：追回 Run3 实际运行源码、日志、权重；确认负结果及失活情况
    ↓
R1–R7：修复实现、对照、参数账本、训练及结果管理
    ↓
M1：独立实现 LA-LGR-Corrected（H/E；Plain/Rep/Channel/Spatial）
    ↓
LA1–LA5：最小必要数学、数值、梯度、折叠、学习验收
    ↓
M2 / S0：接入 models_RepH/Code，真实数据冒烟、公共初始函数对齐
    ↓
P1：两库 8K 单种子筛查（train/val，不访问 test）
    ↓
D1：读出真实训练诊断、干预分支，锁定最明确的瓶颈
    ↓
I1：必要时一次小范围配对修正（不能反复扩充短训臂）
    ↓
P2-F：核心组 40K、多种子、train/val 完整确认
    ↓
若有证据支持：P3 独立 test 与部署验证；再尝试替换 TAR 局部块
若仍无收益：按证据选择 Strain 或调整接入位置（S-Stage），另立新轮次
```

不要把“8K单种子没有超过0.5pp”作为自动终止条件。数学合法、训练稳定、部署成本可接受且没有严重退化的核心组，必须获得完整40K配对验证机会。若出现不可修复的数值错误、数据错误或明确超出资源预算，可以暂停并提交证据，而不是隐瞒或跳过实验。任何新结构不得承诺一定提高精度。

## 1. Run3 事实、结果与审查边界

### 1.1 可核查来源

以下链接均对应基准提交，而非随 main 漂移的工作源码：

- [Run3 完整结论](https://github.com/YuqiWang-code/CASA-CD/blob/5c9ec177f3dfb8fff7a83b06283ae922ef8f7489/docs/temporary/RepH/RepH_v3_LA-LGR_结论.md)
- [P1 原始汇总 CSV](https://github.com/YuqiWang-code/CASA-CD/blob/5c9ec177f3dfb8fff7a83b06283ae922ef8f7489/models_RepH/Simulation/LA_LGR/results/p1_results.csv)
- [当前 LA 算子](https://github.com/YuqiWang-code/CASA-CD/blob/5c9ec177f3dfb8fff7a83b06283ae922ef8f7489/models_RepH/Code/model/layers/la_lgr.py)
- [数学验收脚本](https://github.com/YuqiWang-code/CASA-CD/blob/5c9ec177f3dfb8fff7a83b06283ae922ef8f7489/models_RepH/Simulation/LA_LGR/la_verify.py)
- [单元测试](https://github.com/YuqiWang-code/CASA-CD/blob/5c9ec177f3dfb8fff7a83b06283ae922ef8f7489/models_RepH/Code/tests/test_la_lgr.py)
- [训练入口](https://github.com/YuqiWang-code/CASA-CD/blob/5c9ec177f3dfb8fff7a83b06283ae922ef8f7489/models_RepH/Code/train_CASA.py)
- [Run3 调度与收集脚本](https://github.com/YuqiWang-code/CASA-CD/tree/5c9ec177f3dfb8fff7a83b06283ae922ef8f7489/train_scripts/CASA-RepH/Run3_LA-LGR)
- [上一轮原始研究方案](https://github.com/YuqiWang-code/CASA-CD/blob/5c9ec177f3dfb8fff7a83b06283ae922ef8f7489/docs/temporary/RepH/RepH_v3_LA-LGR_洛伦兹李代数重参数化_完整研究与迭代方案.md)

注意仓库存在两份 `RepH_v3_LA-LGR_结论.md`：`docs/temporary/RepH/` 下的文件已包含 P1，`models_RepH/docs/temporary/RepH/` 下的文件仍保留“待填”。以下数字取原始 CSV 与已填报告，不取未完成版本。

### 1.2 已完成 P1 结果

16 个任务，seed 2333，目标约8K步，val-only，固定概率阈值0.5。以下 F1 为百分数，参数为 CSV 中的训练参数量（不是可靠的部署参数）。

| Run3 臂 | SYSU F1 (%) | LEVIR F1 (%) | 训练参数 (M) | SYSU/LEVIR best epoch（日志编号） |
|---|---:|---:|---:|---:|
| Legacy | 81.0281 | 90.9010 | 2.047125 | 6 / 33 |
| E-LGR-v2-Plain | 80.2424 | 90.9526 | 1.924333 | 4 / 32 |
| H-LGR-v2-Plain | 80.1593 | 90.8655 | 1.924333 | 1 / 31 |
| E-LA-Plain | 80.7819 | 90.6917 | 2.047829 | 8 / 28 |
| H-LA-Plain | 80.4275 | 90.7346 | 2.047829 | 6 / 26 |
| H-LA-Rep | 81.0897 | 90.7394 | 2.048245 | 6 / 36 |
| H-LA-Channel | 80.9671 | 90.8644 | 2.047701 | 6 / 36 |
| H-LA-Diag | 80.8699 | 90.6822 | 2.047829 | 7 / 32 |

| 配对比较（pp） | SYSU | LEVIR |
|---|---:|---:|
| H-LA-Plain − E-LA-Plain | −0.3544 | +0.0429 |
| H-LA-Rep − H-LA-Plain | +0.6622 | +0.0048 |
| H-LA-Rep − Legacy | +0.0616 | −0.1616 |
| H-LA-Channel − H-LA-Plain | +0.5396 | +0.1298 |
| H-LA-Channel − Legacy | −0.0610 | −0.0366 |
| H-LA-Diag − H-LA-Plain | +0.4424 | −0.0524 |

报告记录16次折叠检查最大概率差不超过2.3e-6，首级二值差异为0；这仅是有限输入、同进程转换的证据，不证明部署序列化、跨设备或实际效率正确。P2 40K多种子未完成，test 未评价。

正向现象：SYSU H-LA-Rep 相对 H-LA-Plain +0.6622pp；Channel-only 在两库均优于 H-LA-Plain 且接近 Legacy。不能把它们直接称为稳定贡献，尤其当前低秩分支在工作源码中失活。SYSU 的 Recall 从 H-LA-Plain 76.5898% 到 H-LA-Rep 78.7794%，Precision 从84.6701%到83.5396%；这提示精度差异伴随召回与误检权衡，下一轮需要看 AP/PR 与错误分桶，而非仅看 F1。

### 1.3 当前能与不能得出的结论

- 直接事实：本轮 CSV 记录的短训结果没有显示相对 Legacy 的一致优势；缺少 E-LA-Rep；工作源码 `u=v=0`；工作源码 Plain 与 Diag 同拓扑。
- 有证据支持的推断：若服务器确实运行该初始化和优化器，则低秩分支一直失活；H-LA-Rep 的主要展开区别来自重复空间系数。当前的等距通道变换不改变固定输入点之间的内在双曲距离，但可以改变后续欧氏读出及整个端到端网络的优化。
- 待验证假设：额外空间更新可能扰动边界或细小变化，正确的统一局部回缩与低秩展开可能有效，非等距伸缩可能补足方向选择性。当前没有训练权重/中间特征证据证明这些机制。
- 缺失信息：实际服务器冻结源码、原始每步/epoch 日志、初始与训练后权重、逐臂实际步数、真实半径/位移统计及 GPU profile。本轮开始先追回，不能用现在工作源码替代历史运行实现。

禁止把 +0.4424pp 的同拓扑差异直接当作统计方差或统一噪声带。它只能提示复现及训练随机性需要核查。

## 2. R0–R7：上一轮问题的逐项解决

### R0. 运行证据与结果完整性

本地先读 `AGENTS.md`、README、`.codex/STATE.md`、`.codex/SERVER.md`，再查 Run3 runtime/Code、manifest、训练日志、last/best 权重、source archive。若历史归档不存在，记录缺失，保留已有 CSV；不要用新代码重写历史结论。

从每个实际训练 checkpoint 检查 `u/v`、主生成元、空间核的数值及 optimizer state；对 Run3 Rep 报告 u/v 的最大绝对值、范数、更新次数、是否全零。若实际快照非双零初始化，重新判断失活范围；若两者全零，记录为“未实际验证低秩展开”，不是“低秩机制失败”。

核对 16 臂实际 `max_steps`、`actual_steps`、每 epoch 批数、实际参数组、数据划分和 best/last 指标。Run3 报告把约8250步与约33epoch混写；调度脚本默认 STEPS=8000，LEVIR 最优 epoch=36，实际应由 manifest 确认。若存在同库预算不一致，明确受影响对照，不能默默纠正历史数据。

### R1. 修复低秩初始化和符号约定

当前源码 `LAModule.__init__` 同时将 `self.u/self.v` 初始化为0，外积差是双线性的，因此两因子梯度均为0；Adam 与普通 weight decay 不会自动使其离开0。修复为每组非零单位向量 u、全零 v；初始有效生成元仍为0。

当前实现从普通反对称外积差中用“空间在前、时间在后”的索引提取 b/Ω，又组装为“时间在前”的 Lorentz 矩阵。最终 `algebra_from_parts` 的生成元仍可合法，但未按任务书明确的 time-first 带 J 公式实现。不要把此项笼统称作非法矩阵；应统一使用 time-first 公式，明确 block 形式和直接矩阵形式的等价测试。

### R2. 恢复原数学结构

当前 `Xe=exp(A)X` 后在 Xe 处投影原 X 的空间聚合，与原定 `V=P_X(S_sp+AX)` 后一次回缩不同。保留 Run3 代码用于复现，新增独立 corrected 实现；不在同名 arm 下静默替换。主线不调用 `matrix_exp`，不额外改变基点；详见第3节。

如果需要单独定位修复效果，可以将 Run3 指数型旧算子与修复版同轮重训作为条件性对照，但不把两者当相同部署族。旧版如需单独部署，预计算 exp(A)，修复核注册和序列化；不占用首轮主候选资源。

### R3. 对照组真实性

删除新实验矩阵中的 `h-la-diag` 重复臂；历史数据保留。补齐 E-LA-Rep。Plain 与 Rep 必须拥有同一有效函数族、相同初始 k/A、不同真实训练参数。Channel-only 必须采用 corrected 的同一回缩公式，不再使用 exp(A) 作为单独通道组。补齐 Legacy+H-LGR 同落点空间对照；旧 `h-lgr-v2-plain` 直接替换四级 TAR，不是同落点对照。必要时添加 Legacy+E-LGR 作为几何标量对照。

### R4. 完整梯度与数学验收

旧验收 `any(p.grad.abs().sum()>0)` 无法检出辅助因子失活；折叠测试人为随机化两个因子也没有覆盖真实初始化。新增实际初始化任务梯度、第一步有效 A_aux 更新、后续两因子梯度、负控制（双零初始化必然失败）及非零训练后权重的 fold test。不要强制 u 第一步非零梯度。

旧 `la_verify.py` 的 expm 对照与实现都调用 `torch.matrix_exp`，只能验证一致调用；有限差分实际检查空间核而非报告宣称的 b/Ω；CSV 仅5个折叠臂（单元测试另有6臂）。新检查按实际测试对象命名并输出明确 PASS/FAIL 与非零退出码，不能把重复计算当独立数学验证。补齐原方案遗漏的 LA5 小型学习诊断，不做几千组重复仿真。

### R5. 部署与参数账本

旧 `LADeploy.kernel` 是普通 Tensor 属性，未注册 buffer/Parameter，导致 state_dict 遗漏及 `.to()` 不迁移。所有部署权重必须可持久化、跨设备迁移；建立可直接构建的部署类与配置。旧 `VAL PROBE` 打印的 `params` 是训练参数，不能充当部署参数。详见第6节。

### R6. 优化公平性与训练协议

公共网络、数据顺序、初始化、优化器、损失、增广、预算、数值精度一致。低秩使用独立局部 RNG，不消耗公共网络初始化的随机流；强制复制公共初值并验证初始四级 logits。LA/LGR 新增核及因子统一 WD=0，公共网络沿用同一实际训练协议；若变更 WD/TF32 等，所有比较臂同步重训并记录，不将历史 Run3 数字直接混为同协议。

普通重复空间 tap 可能改变有效步长；MatchedSpatialStep 只能作为诊断，不应代替主要 E/H-Plain/Rep 对照。需要时对重复空间参数 lr×0.5、保持 WD 相同，并记录实际有效核更新。低秩因子的非线性参数化不是简单步长倍增，不应强行套用相同解释。

### R7. 调度、日志、验收与文档

旧 collector `BLOCK.search` 取第一个完整 VAL PROBE，且日志 append，重跑可能读取旧结果；调度 `wait` 与 PID 退出状态也没有逐任务硬校验。新轮采用唯一 `pipeline.py`，每个任务（dataset/arm/seed/attempt）独立目录及 manifest，逐任务记录退出码、有效结果区块、actual_steps、运行源码归档、设备、显存和重跑原因。只解析最后一个与本次任务匹配的完整区块，不能将不同 attempt 的 log 与 JSON 混合。失败保留，授权后才重跑，不自动删除失败证据，不干扰其他训练进程。

修复两份结果报告冲突：历史文件标明阶段和来源；本轮建立一个权威结果入口，逐项链接运行证据。只在 README/状态文件中写可核实的事实。

## 3. LA-LGR-Corrected：统一局部回缩的数学设计

### 3.1 几何定义

每组 d=8 空间坐标 +1 时间坐标，G=8，64维特征分为8组。整体为8个双曲空间的乘积表示，不是一个64维常负曲率空间。固定曲率 −1，采用 time-first 约定：

$$J=\operatorname{diag}(1,-I_d),\quad \langle X,Y\rangle_J=X^TJY,\quad q(X)=\langle X,X\rangle_J.$$

$$\mathbb H^d=\{X=(t,z):q(X)=1,t>0\},\qquad X=L(z)=(\sqrt{1+\|z\|^2},z).$$

此 L 是直接坐标提升，不是原点指数映射。定义原点 O=(1,0)，测地半径 ρ=asinh(‖z‖)，不要把空间模长和测地半径混写。切空间：

$$T_X\mathbb H^d=\{V:\langle X,V\rangle_J=0\},\qquad P_X(S)=S-\langle X,S\rangle_JX.$$

切向量范数平方为 $-\langle V,V\rangle_J$。回缩：

$$\mathcal R_X(V)=\sqrt{1+\|V\|_L^2}X+V.$$

证明：q(X)=1、〈X,V〉=0、q(V)=−‖V‖²，因此 q(R)=1；在 X 的局部正交标架中，输出为 (√(1+‖u‖²),u)，时间坐标为正，故位于未来支。回缩沿 V 指定的测地线移动距离 asinh(‖V‖_L)，并非直接等步长 Exp_X(V)。

### 3.2 空间邻域分支（保留 LGR v2）

每组共享标量零和3×3核，8个非中心系数，自由中心系数由负和确定。用相同 replicate padding 处理环境坐标所有 d+1 维，边缘位置不填非法双曲点。

$$S_{sp,p}=\sum_{\delta\in\{-1,0,1\}^2}k_\delta X_{p+\delta},\qquad k_0=-\sum_{\delta\ne0}k_\delta.$$

训练 Rep 分支为 Main（8）、Horizontal（2）、Vertical（2）、Diagonal（4），方向核中心对齐。Plain 仅 Main。各非中心位置在 Main 和恰好一个辅助分支重叠，故训练16、部署8个独立空间系数。常量场的空间环境聚合为0；即使中心系数改变，沿 X 的项也会被切投影消除。零和约束仍用于 H/E 对齐和可解释性。

### 3.3 完整中心李代数分支

$$A=\begin{pmatrix}0&b^T\\ b&\Omega\end{pmatrix},\qquad \Omega^T=-\Omega.$$

b∈R^d，Ω 由严格上三角 d(d−1)/2 个自由系数构造。满足 $A^TJ+JA=0$，所以 $\langle X,AX\rangle_J=0$。AX 天然是以 X 为基点的切向量。每组 d=8 时中心生成元自由度36，其中 Boost 8、Rotation 28。

$$AX=(b^Tz,\;tb+\Omega z).$$

Boost 可移动原点及改变径向/其他方向的位置，但不保证所有点半径增加；Rotation 作用为方向变化。这里只使用生成元的局部切向作用，不是 exp(A) 的全局等距变换。回缩后的整体映射一般非等距，也不声称固定 A 下对任意共同 Lorentz boost 自动等变（若 A 同时按共轭变换，才有相应协变关系）。

### 3.4 首轮唯一主公式

$$S=S_{sp}+AX,\quad V=P_X(S)=P_X(S_{sp})+AX,\quad Y=\mathcal R_X(V).$$

空间和中心通道分支使用相同基点 X，先线性叠加环境向量，再共享一次局部切投影和一次回缩。禁止各支单独回缩后求和，禁止改成 exp(A)X 再换参考点。Channel-only 令 S_sp=0；H-LGR 令 A=0；ID 不创建任何可学习核。

### 3.5 稳定实现：局部正交标架，不直接相减计算切范数

对环境向量 S=(s,w)，局部 boost 的空间分量：

$$\operatorname{bs}(X,S)=w+z\left(\frac{z^Tw}{1+t}-s\right).$$

它等价于将 P_X(S) 转到 X 的局部正交切标架。中心分支闭式：

$$u_A=\Omega z+tb-\frac{z(z^Tb)}{1+t}.$$

因为 z^TΩz=0，代入 S=AX 即得。空间局部向量 u_sp=bs(X,S_sp)，总更新 u=u_sp+u_A。

$$r=\sqrt{1+\|u\|^2},\ c=z^Tu,$$
$$Y_t=tr+c,\qquad Y_z=u+z\left(r+\frac{c}{1+t}\right).$$

这等价于 $Y=B_X^{-1}L(u)=\mathcal R_X(P_X(S))$。生产实现使用这一闭式，环境投影+回缩作为 FP64 独立参考。仍需检测大半径和高位移时的消减误差；不要用宽松 clamp 掩盖非法值。

## 4. 多分支几何参数化与低秩激活

### 4.1 低秩李代数生成元

为避免与每个像素的局部坐标 u 混淆，将可学习因子记为 f,g∈R^(d+1)，每组独立。定义：

$$A_{aux}=fg^TJ-gf^TJ.$$

$JA_{aux}=Jfg^TJ-Jgf^TJ$ 为普通反对称矩阵，故 $A_{aux}^TJ+JA_{aux}=0$。rank(A_aux)≤2，但完整主生成元仍存在，不限制最终部署生成元秩。

按 time-first 分块 f=(f_0,f_s)、g=(g_0,g_s)：

$$b_{aux}=g_0f_s-f_0g_s,$$
$$\Omega_{aux}=g_sf_s^T-f_sg_s^T.$$

完整中心生成元 A=A_main+A_aux。不要用普通外积差后随意切片；须以直接带 J 公式独立核对上述分块。

### 4.2 正确初始化与训练动态

主空间核、辅助空间核、b_main、Ω_main 均为0；每组 f 使用独立局部 RNG 初始化非零单位向量（具有非零时间及空间分量），g=0。f、g 均为可训练 Parameter，不能把 f 注册为常量而仍称两因子训练。初始 A_aux=0，总有效核为0，模块初始恒等。

此时 dA_aux/df=0，而 dA_aux/dg 一般非零；真实任务梯度还取决于损失方向，不能保证任何样本必然非零。验收需要一个具有非退化目标的受控样例和真实 batch：第一步 g 获得有限、非零的任务梯度，f 的零梯度是预期；更新后 A_aux 非零；若后续合理损失仍不能激活 f，检查因子方向、梯度门控和参数组，不盲目加正则。禁止双零初始化。

不要求所有网络参数第一步均非零，尤其纯 Rotation 在原点或特定损失方向可没有梯度。检查梯度来源必须是任务损失，不是人为加 `sum(p)` 的假损失。

### 4.3 训练拓扑

```text
X [B,G,9,H,W]
  ├─ Main 3×3 ──────────┐
  ├─ Horizontal 1×3 ────┤
  ├─ Vertical 3×1 ───────┤
  ├─ Diagonal ──────────┤
  ├─ Main Algebra AX ───┤
  └─ Low-rank Aaux X ───┘
          环境向量求和（同一基点 X）
          ↓
      boost_spatial / 切投影
          ↓
      一次共享回缩 → 合法 Y
```

Plain 为一个直接学习的结构化核（Main 空间 + 完整中心 A），不是删除通道变换；Rep 采用多个参数分支，显式参考前向应能分别输出各分支。训练时允许经数值验证的等价代数优化（提前把线性系数合并再执行），但保留 expanded 参考和梯度检查，明确没有多个物理算子时只是参数化展开；不要把预先求和的核误报为四次独立卷积训练。若要求严格显式训练多支，默认使用 expanded 路径，完成对照后再优化训练速度。

低秩因子化改变优化参数化，但不扩大部署函数族：Plain 可表示 Rep 的任意 k/A，Rep 可关闭辅助分支表示任意 Plain。因此任何提升应来自优化或泛化，而不是部署表达能力增加。

## 5. 欧氏公平对照及机制分解

### 5.1 欧氏等容量族

输入同样的64维特征，按 G=8、d=8 分组，不做无用 Lorentz Lift。欧氏对应式：

$$Y_E=z+\sum_\delta k_\delta z_{p+\delta}+b+\Omega z.$$

其中心平移和无穷小旋转参数数目与 H 相同；使用相同的 f/g 参数化生成 b_aux/Ω_aux，初始化、分组、空间核重叠、接入位置和训练预算一致。注意 I+Ω 通常不是正交矩阵，但 corrected H 也不是有限等距变换，两者都是局部加性更新的相应版本。此对照匹配参数及主要拓扑，不声称两类函数完全等价。

欧氏可折叠为中心 (1+k0)I+Ω、非中心 kδ I，偏置 b。H/E-Plain 与 H/E-Rep 分别同族。欧氏不执行 lift/boost/retract，测量真实而非故意降低的速度。

### 5.2 辅助分解对照（条件执行）

若 H-Rep 对 H-Plain 有正向或负向差异但机制不清晰，优先在 SYSU 做以下同族展开分解，随后用 LEVIR 确认同一修改；不盲目扩展全矩阵：

| 臂 | 空间参数化 | 中心参数化 | 单组训练标量 |
|---|---|---|---:|
| H-Plain | 8 | 36 | 44 |
| H-SpatialRep | 16 | 36 | 52 |
| H-AlgebraRep | 8 | 36+18 | 62 |
| H-FullRep | 16 | 36+18 | 70 |

四者紧凑部署均44。用 H-AlgebraRep − H-Plain 分离低秩展开的价值，用 H-SpatialRep − H-Plain 分离重复空间展开；H-FullRep 的组合差异不自动等于两者简单相加。必要时添加相同 E 版本和 MatchedSpatialStep。若通道分支有效但空间更新不佳，可在另一独立实验采用 Channel-Plain/Channel-Rep（36→36，54→36）作为同族主候选；此时 E-Channel-Plain/Rep 同步建立，不复用空间版对照。

若 H/E 受限中心族均不理想且诊断支持容量不足，可添加 E-Free（组内完整 d×d 矩阵+偏置，72个中心自由度+8空间）作为容量上界，不是同参数几何对照。不能将新增自由矩阵收益归因于双曲几何。

## 6. 严格重参数化、部署资产和实际单路执行

### 6.1 等价折叠

$$k^*=\sum_j k_j,\quad A^*=A_{main}+A_{aux}.$$

$$W_\delta=\begin{cases}k_\delta^*I_{d+1},&\delta\ne0,\\k_0^*I_{d+1}+A^*,&\delta=0.\end{cases}$$

于是 $
\sum_j\sum_\delta k_{j,\delta}X_{p+\delta}+A_{main}X_p+A_{aux}X_p
=\sum_\delta W_\delta X_{p+\delta}$。

相同 padding、基点、切投影和回缩 ⇒ 实数算术中完全等价。共享非线性仍保留在推理图中，不能折叠进静态普通卷积。浮点累加顺序差异需要实测。

### 6.2 参数与部署系数口径

下表仅统计局部新算子，不含 TAR/DCR/encoder/head。d=8、G=8、接入两尺度。

| 类型 | 每组训练标量 | 每组紧凑部署标量 | 两尺度训练标量 | 两尺度紧凑部署标量 |
|---|---:|---:|---:|---:|
| ID | 0 | 0 | 0 | 0 |
| LGR-Plain | 8 | 8 | 128 | 128 |
| LA-Channel-Plain | 36 | 36 | 576 | 576 |
| LA-Channel-Rep | 54 | 36 | 864 | 576 |
| LA-Plain | 44 | 44 | 704 | 704 |
| LA-SpatialRep | 52 | 44 | 832 | 704 |
| LA-AlgebraRep | 62 | 44 | 992 | 704 |
| LA-FullRep | 70 | 44 | 1120 | 704 |

LA-FullRep 局部训练/紧凑部署比70/44≈1.591，符合目标1–5。保存完整9 tap（包含派生中心）时每组45个；保存稠密9×9×3×3每组729个、八组5832个、两尺度11664个，远大于紧凑系数；不能把数学自由度当成实际存储。

部署账本必须分列：训练总/可训练参数、折叠独立自由度、实际持久化的 learned tensors（Parameter 和 learned buffer 均计）、其他非学习 buffer、state_dict 文件大小、常驻权重存储、临时权重展开、峰值显存。公共旧 TAR/DCR 的 BN 和多分支折叠也纳入整网部署统计，不能沿用 Run3 的训练参数作为部署参数。不要把整个模型的训练/部署比与局部70/44混用。

### 6.3 三种部署实现

- **DenseRef**：构建 grouped Conv2d 完整矩阵核，H groups=G，输入/输出 G×9，权重[G×9,9,3,3]；一次卷积产生环境 S，再共享 boost/retraction。这是物理单卷积参考。完整稠密核开销必须如实计入，不能默认它是最轻量方案。
- **CompactRef（首选工程候选）**：只保存折叠 k 的8个自由系数及 b/Ω 的36个系数（全为持久化 buffer 或明确冻结参数），按共享标量空间卷积 + 中心矩阵作用/闭式 u_A 执行，然后一次回缩。训练分支被删除；数学上为一个结构化矩阵核/一个逻辑几何块，实际 PyTorch 可能有多个 kernel launch，不能宣传为单次原生 Conv2d。
- **FusedCompact（条件性）**：若精度验证有价值且 CompactRef 延迟瓶颈明确，可用已支持的 Triton/CUDA 实现结构化单聚合算子，紧凑存储、不持久化稠密核，回缩保留或按数值要求融合。先数值验证再优化，不为了字面“单卷积”牺牲轻量目标。若无法实现高效物理融合，则明确最终达成的是逻辑折叠而非物理单核。

### 6.4 真部署验收

`switch_to_deploy()` 必须生成独立结构、删除训练分支、具有可重建配置、重复调用安全；不使用原训练模型的 `generator()` 或分支组装作为部署前向。部署 `state_dict` 包含完整必要权重，`torch.save/load` + 新建 deploy skeleton 严格加载（strict=True）在同 CPU、同 GPU、CPU→GPU 下复现。检查 `.float()/.double()/.to(device)` 对所有部署权重生效，检查无遗留 `u/v` 或训练分支参数。

新版本不计算矩阵指数，不需要 expm buffer。历史指数版若保留，预计算其最终 exp(A)，单独标注非 corrected 函数族。

## 7. 代码改造任务（仅 models_RepH/Code 与本轮脚本）

建议保留现有 `la_lgr.py` 用于历史复现，新建 `model/layers/la_lgr_corrected.py`，具体命名可按项目规范调整。不要修改 `models/` 主线，不引入无用兼容框架或大量开关。

| 文件 | 具体工作 |
|---|---|
| `model/layers/lgr_geometry.py` | 复用已有稳定 lift、boost_spatial、inverse_boost、中心对齐零和核、replicate padding；修复真实使用路径的数值检查。不要重写无关历史模块。 |
| `model/layers/la_lgr_corrected.py` | 统一 time-first A；low_rank_parts；H/E Plain、Rep、Channel、Spatial；expanded 参考；紧凑/稠密部署类；诊断 hooks。 |
| `model/casa_net.py` | 新 arm 显式表；Legacy TAR 输出后在 level index 1、2 接入；同落点 H/E-LGR 对照；部署转换与可重建配置；公共模型初始权重对齐。 |
| `train_CASA.py` | 新 arm 记录；统一 LA/LGR 参数 WD；val-only 不访问 test；实际步数、种子及运行源码；正确部署账本；四级 logits 和多输入折叠检查。 |
| `profile_CASA.py`（或已有同职责脚本） | 实际部署图，统计 buffer 中的学习系数；完整几何运算成本、RTX5090 实测延迟/吞吐/显存。 |
| `tests/test_la_lgr_corrected.py` | LA1–LA4、初始梯度与负控制、序列化、设备/精度迁移、同部署族对照。 |
| `tests/test_reph_protocol.py` | split、结果区块、初始化共享、参数组、训练预算与保存加载测试。 |
| `tools/smoke_la_corrected.py` | 真数据前向/反向、连续短步、初始一致性、训练后部署检查、内存。 |
| `Simulation/LA_LGR_Corrected/` | 必要仿真脚本、原始 CSV、配置、summary、失败样本；保留旧目录。 |
| `train_scripts/CASA-RepH/Run4_LALGR_Corrected/` | `pipeline.py`（唯一调度）、`run_one.sh`、jobs 配置、collector、README。 |

### 7.1 模块参考接口与实现要点

以下为可直接转为 PyTorch 的核心伪代码，不是已提交实现：

```python
# f, g: [G, d+1], time-first, f != 0 and g == 0 at initialization
def low_rank_parts(f, g):
    fs, gs = f[:, 1:], g[:, 1:]
    b = g[:, :1] * fs - f[:, :1] * gs
    om = gs.unsqueeze(-1) * fs.unsqueeze(-2) - fs.unsqueeze(-1) * gs.unsqueeze(-2)
    return b, om

# X: [B,G,d+1,H,W], S_sp: same layout; b: [G,d], Om: [G,d,d]
def corrected_h(X, S_sp, b, Om):
    t, z = X[:, :, :1], X[:, :, 1:]
    bmap = b[None, :, :, None, None]
    dot = (z * bmap).sum(dim=2, keepdim=True)
    ua = torch.einsum('gij,bgjhw->bgihw', Om, z) + t*bmap - z*dot/(1+t)
    u = boost_spatial(X, S_sp) + ua
    return inverse_boost(X, lift_grouped(u))

# expanded training reference:
# S_sp = sum(shared_group_conv(X, K_i) for K_i in branch_kernels)
# b, Om = b_main + b_aux, Om_main + Om_aux
# Y = corrected_h(X, S_sp, b, Om)
# alternatively sum all ambient contributions, project and retract once (FP64 reference)
# E: Y = z + S_sp_e + bmap + einsum(Om,z)
```

纯空间或纯通道臂不要创建无用 Parameter；H/E 的输入/输出 layout 保持一致的逻辑分组。H 的内部输出保留完整 Y 供诊断与后续候选串联，接回现有 DCR 前只取 Y_z 并 reshape [B,64,H,W]。不要宣称 SpatialReadout 是 Log 映射。E 不进行 Lift。

### 7.2 接入整体网络

```text
A/B RGB (256×256)
  → 共享 MobileNetV2（四级：24/32/96/320通道）
  → 原始 MultiScaleTAR(reparam)（四级64通道，64/32/16/8）
      level 1 (64²): 不改
      level 2 (32²): Grouped Lift → LA-LGR-Corrected → SpatialReadout
      level 3 (16²): 同上，独立参数
      level 4 (8²): 不改
  → 原 context module=none（共同辅助监督保持）
  → 原 DCR(reparam) + 共享预测头 → 四级预测
```

首轮是 additive adapter 验证，不以它比 baseline 多704个紧凑系数就声称轻量化优势。若取得有效精度增益，后续才考虑替换原 TAR 中间两级 `RepLocalBlock` 的 DW/PW（见第12节）。保留旧模型基线和完整部署转换能力。Legacy 明确使用普通 reparam TAR，不称 CG-TAR。

### 7.3 初始函数与随机性

所有公共网络从同一 MobileNetV2 预训练、同 seed 公共初值构建；建议先生成 CTRL 公共 state_dict，再对每个新臂严格加载公共键，检查逐张量一致。辅助因子使用独立 Generator 或 `fork_rng`，不改变 DCR/head 初始随机状态。数据加载 Generator、worker、增强 RNG 与公共训练控制一致。新增模块初始 k=b=Ω=A_aux=0，因此 H/E corrected 输出为输入（浮点容差）；整网四级 logits 应与 CTRL 一致。用相同的 BN eval 状态对照；不要声称 train/eval 逐位相同。

## 8. LA1–LA5 与 S0：最小必要仿真和验收

本轮重点是实现正确和任务梯度，不再重复历史几千组仿真。以 Python/PyTorch 为主，MATLAB 仅在需要独立数学参考时使用。保存原始读数、配置、失败档、退出码；每条硬门失败应非零退出。

### LA1：数学与公式独立核验

- time-first 直接 A_aux 与分块 b_aux/Ω_aux；A^T J+JA=0、rank(A_aux)≤2（数值秩容差注明）。
- q(X)=1、t>0；AX 的切正交性；P_X(S_sp+AX)=P_X(S_sp)+AX。
- 环境参考回缩 vs 局部闭式；测试 O、恒定场、随机点；共同变换协变只在 A 同时共轭时验证，不将固定 A 宣称全局等变。
- 纯空间恒定场恒等；纯通道可改变恒定特征；中心标量 I 在切投影中消失。Boost 的半径增减不设成必为正的门。

建议常规 FP64 max abs ≤1e-10，按量级记录相对误差；压力档不伪装通过。记录 q 绝对及尺度相对残差，t>0、NaN/Inf。本文编写时额外用 NumPy 对100个随机 d=8 点进行了独立 FP64 公式核对（输入空间坐标标准差0.4、更新系数约0.1）：李代数约束、分块矩阵差均为0；闭式与环境投影回缩最大差4.45e-16以内，流形残差3.11e-15以内；对角 Strain 闭式差5.56e-17以内。该检查仅支持公式，不是仓库实现验收，也未验证训练与精度。

### LA2：严格折叠及部署资产

H/E Plain、FullRep、Channel、Spatial 及后续实际训练的候选均检查；随机非零参数、真实初始化、训练后 checkpoint 三类。Expanded vs CompactRef vs DenseRef，FP64 常规档 ≤1e-10，FP32 常规档建议局部≤2e-5；压力档报告半径和相对误差，并确认真实特征工作范围。验证完整训练→eval→deploy，保存/加载、跨设备、dtype 转换、重复转换，检查真实删除训练分支。负控制：错误 padding、错误核槽位、故意缺失 kernel buffer，应被检查发现。

### LA3：独立梯度与低秩激活

有限差分/gradcheck 分别覆盖空间核、b、Ω、f/g（非退化点），不能用一个空间核梯度冒充所有分支。建议 FP64 相对误差≤1e-4，近零梯度使用绝对容差并报告。对照正确初始 f≠0/g=0 与错误 f=g=0，使用同一非退化目标、记录两个因子梯度。连续若干 Adam 步观察 A_aux 从0变非零、主分支/辅助分支有效更新；真实 loss 梯度另在 S0 检查。不要误把初始化时 f 的零梯度当失败。

### LA4：数值稳定、批独立性、实际工作半径

先在空间模长0、0.25、0.5、1、2、4、8等档进行 FP64/FP32 对照，记录更新模长与输出半径，随后以真实 TAR 特征分布追加必要压力档。检查 t>0、finite、q、梯度、局部位移范数及实际误差。单样本 vs 多样本、复制 batch、非方形图、边界、多个尺度。H/E 不要求网络任意时相交换逐位相同（Legacy TAR 本身不是严格交换对称），只需检验新增模块不会制造未声明的批依赖，并报告整网交换诊断。

默认整个新轮关闭 TF32/AMP，所有臂同精度。避免每个训练像素同步 CPU 检查造成性能失真；诊断按固定周期/固定小样本收集，异常 finite 检查保留。若真实半径失准，优先采用仅由 train 确定的固定尺度 s（全臂 E/H 共用 z'=sz，读出除 s，初始恒等）；尺度值及选择规则冻结后重训受影响对照。必要的数值稳定修复不是新创新点。

### LA5：小型学习诊断（不作为精度门）

两个任务即可：

1. 同族教师恢复：用 corrected deploy 的非零 k/A 生成目标，H/E 各自教师，Plain、SpatialRep、AlgebraRep、FullRep 同初始有效函数，固定独立 train/val/test 数据种子，比较同族收敛曲线、有效核误差及输出 NMSE。跨 H/E 不直接比较不同教师绝对 MSE。可加入纯 Channel 教师检验中心学习，避免只有空间梯度。
2. 真实冻结特征小探针或结构合成任务：使用相同预测头、数据、loss，比较 H/E-Plain/Rep；真实特征优先从训练集获取并用独立 val 诊断，不访问正式 test。如果使用合成测试，明确与真实遥感 test 不同；避免固定方向线性头与随机变化方向不兼容，避免重复 val/test RNG。报告机制而非强制胜出。

建议 d=8/G=8、16×16 或32×32、3配对 seed、300–600步，共同学习率，必要时双方同等预算小规模 val sweep。主要目标是证实分支可以学习而非重新进行大规模搜索。合成负结果不自动停止真实训练。

### S0：真实整网验收

LEVIR、SYSU 各取固定 train batch，所有核心臂先做小批 forward/backward，再按实际 batch32 做20–100步短冒烟；smoke 使用独立目录，不能污染正式 ckpt。确认公共初始四级 logits 对齐、四尺度数据流、loss finite、参数组、数据和标签、实际任务梯度、低秩更新、半径与位移分布、显存峰值。用多张真实 val 图像及随机/相同输入做 FP32 fold；四级 raw logits 与 prob 均记录，首级概率差≤2e-4（继承项目硬门），其他尺度需报告并检查异常，二值差目标0。若仅一张图通过，不得写“所有像素/全部验证集通过”。对最终模型至少评估固定的多样真实 val 样本集合，正式部署验证再覆盖完整选定评估集。

硬门：数据划分合法、初始化及函数族正确、低秩非退化梯度验收、真实训练有限、部署可重建且折叠符合阈值、显存资源允许。精度提升不是 S0 门槛。

## 9. P1：真实数据短训与统一训练协议

### 9.1 共同协议（以实际冻结源码为准）

| 项目 | 设置 |
|---|---|
| 数据 | LEVIR-CD-256、SYSU-CD-256，官方项目 A/B/label/list 划分 |
| 输入 | RGB 双时相256×256；使用原有归一化；label gray≥128 |
| 骨干 | 共享 MobileNetV2，加载规定预训练，端到端训练 |
| 公共结构 | 原始 TAR `reparam`、DCR `reparam`、`module=none`，共同 guide 设置不变 |
| batch | 32；显存不足时先减少并行槽；若必须调整 batch，受影响对照统一调整并记录 |
| 优化器 | Adam（沿用项目实际 GradMultAdam 路径核查），base lr=5e-4，betas=(0.9,0.99)，eps=1e-8；LA/LGR 参数 WD=0，其余公共参数按共同协议 |
| LR 调度 | poly 指数0.9；继承当前实际 warmup，仅首 epoch 且 step<200，不声称跨 epoch 固定200步 |
| 训练损失 | 原四级 BCE+Dice 等权求和及相同公共 AuxiliaryContext 监督；禁止为新模块额外加 loss |
| 增广 | 原有同步 resize/crop-resize/flip/rotate90/时相交换，以本轮实际源码确认 |
| 精度 | FP32，TF32/AMP 关闭，全臂一致；CUDA 确定性设置记录 |
| 选模 | 独立 val 最高 F1，ties update，记录 best/last，P1/P2-F 不构建 test loader |
| 阈值 | 概率严格 >0.5，等价 logits >0；固定阈值的像素全局混淆矩阵 |
| 指标 | Recall、Precision、OA、F1、IoU、Kappa；AP/AUROC 作为机制诊断，记录正样本率 |
| 初始化 | 每任务从规定预训练重启；公共初始参数逐张量相同；不加载 Run3 权重 |

P1 使用 seed2333，目标8000步，按完整 epoch 向上取整。P2-F 使用预先固定的2334、2335、2336，目标40000步。若服务器实际 train list 与项目说明一致（LEVIR 7120、SYSU 12000，drop_last=True），则：

| 数据集 | 每 epoch 步数 | 8K目标实际 | 40K目标实际 |
|---|---:|---:|---:|
| LEVIR | 222 | 37 epoch / 8214 | 181 epoch / 40182 |
| SYSU | 375 | 22 epoch / 8250 | 107 epoch / 40125 |

这里是由已知列表长度计算的预期值，不是新服务器实测；正式报告记录 actual_steps 和真实 loader 长度。同库全臂预算一致，不把 8250 直接写为两库共同实际步数。P1 的学习率按8K计划调度，因此不能无缝把其权重接续成正式40K组；P2-F 全部重新从预训练初始化。

### 9.2 P1 核心矩阵

全部在同一 Legacy TAR 输出接入32²、16²，保持两尺度、公共结构、公共参数和数据顺序一致。下面命名为建议新 arm，禁止与旧 `h-la-*` 混淆。

| ID | `--la-arm` 建议值 | 空间 | 中心 | 展开 | 目的 |
|---|---|---|---|---|---|
| C0 | `none` | 无 | 无 | 无 | Legacy 基线 |
| C1 | `h-lgr-c-plain` | H 零和标量 | 无 | 单 | 同落点空间对照 |
| C2 | `e-la-c-plain` | E 零和标量 | E 平移+反对称 | 单 | 同容量欧氏直接训练 |
| C3 | `e-la-c-rep` | E 零和标量 | E 主+低秩 | 多 | 欧氏展开 |
| C4 | `h-la-c-plain` | H 零和标量 | H 完整李代数 | 单 | 双曲直接训练 |
| C5 | `h-la-c-rep` | H 零和标量 | H 主+低秩 | 多 | 本轮核心候选 |
| C6 | `h-la-c-channel` | 无 | H 完整李代数 | 单 | 通道-only 诊断 |

7臂×2库×1seed=14个短训任务。建议优先补齐 C0/C4/C5 两库，再安排 C1/C2/C3/C6；根据真实 GPU 空位及项目调度顺序决定，不单独挑有利数据集。若需要匹配标量几何比较，增加 C7 `e-lgr-c-plain`（同落点 E 标量，单）两任务；它属于可明确回答问题的补充组，不是必然扩展。若训练与代码硬门通过，核心七组不得因为中途不理想就只保留最优组。

### 9.3 预先定义比较关系

以下均用同库、同 seed 的 F1 差，单位 pp（将0–1的差乘100）。

- 通道能力：Δ_channel = F1(C4)−F1(C1)。两者同落点同空间族，只增加中心生成元（有容量差）。
- 空间贡献：Δ_spatial = F1(C4)−F1(C6)。有中心生成元时添加空间更新的影响。
- 双曲表示：Δ_geo = F1(C4)−F1(C2)。同容量 H/E 对应族。
- 双曲展开：Δ_rep,H = F1(C5)−F1(C4)。同一部署函数族内的展开训练效应。
- 欧氏展开：Δ_rep,E = F1(C3)−F1(C2)。
- 几何与展开交互：Δ_int = Δ_rep,H−Δ_rep,E。若它未正向，不代表 H-Rep 一定无用，但不能主张双曲独有的展开优势。
- 整网效果：Δ_total = F1(C5)−F1(C0)。同时存在少量额外部署系数与算力，需配合实际成本评价。

0.3pp 可作为事前定义的实用差异参考，不是统计显著性界限；约0.5pp 的跨库一致下降需要重点诊断。单种子不估计稳定噪声带、不宣称 SOTA。若 C5 相对 C4 提升但未明显超过 C0，仍应给核心组40K确认，判断多分支是否真的有价值。

## 10. D1：训练后的机制诊断——必须在继续改进前完成

不再只检查折叠、梯度是否存在和最终 F1。按以下项目从 P1 保存的数据、权重和验证集得出实际证据。

### 10.1 分支是否真正学习

每个尺度/组记录固定训练步骤（例如初始化、1、10、100、500、每 epoch、末步）的以下量，不需要保存每一步大张量：

| 记录 | 定义/意义 |
|---|---|
| f/g 范数及任务梯度 | 检验初始化后两因子真实更新；区分 None、全零、非有限、数值很小 |
| A_aux、A_main 范数 | 检查辅助矩阵实际贡献及主/辅的相对规模；因子范数大不等于 A_aux 大 |
| b、Ω 范数 | 分离 Boost 与 Rotation；记录分组和尺度 |
| k_eff、A_eff 更新量 | 每次取样记录前后有效折叠参数 Δk、Δb、ΔΩ；对照 Plain/Rep，避免误认为相同 lr 就同优化速度 |
| 分支局部位移 u_sp、u_B、u_R、u_aux | L2/分位数，局部正交标架中可比较；区分原始分支与折叠后总分支 |
| 分支相互方向 | cosine(u_sp,u_A)、主/辅夹角、相消程度；分母为0时标记 N/A |
| 输出变化 | ‖Y_z−z‖、d_H(X,Y)=asinh‖u‖；同时记录输入特征范数，避免绝对量误读 |
| 半径与数值 | ρ 输入/输出分位数，q 残差，t>0，NaN/Inf，压力区间占比 |

注意回缩是非线性的，分支 u 的向量和等价，但各分支单独回缩后的输出贡献不能直接相加。需要同时看局部向量和实际完整输出干预。

### 10.2 验证集干预（不重新训练，不访问 test）

对训练好的 C5，按固定验证列表在 eval 中构造临时分支屏蔽，原始 checkpoint 不修改。分别置零 A_aux、A_main、b、Ω、全部 A、空间 K；另外替换新增模块为 ID。记录固定阈值 F1/Recall/Precision/IoU、AP、预测概率差、逐图像混淆矩阵差。

比较“训练时有无某参数化”的重训对照与“训练后删除某分支”的即时干预，不能互相替代。特别是低秩分支可以在训练中帮助主生成元优化，但最后被主生成元吸收；删除 A_aux 的性能不变不单独证明训练期无效。应结合 H-AlgebraRep/Plain 对照判断。

若空间移除使两库性能改善，结合错误分桶、局部位移与 kernel 判断是否有重复平滑/噪声放大；如果证据不支持，不直接删除空间分支。若固定训练后基线特征几乎没有改变，应先看实际更新、梯度和读出贡献，不强行将“失活”归结为几何不适合。

### 10.3 真实变化/背景可分性与误差画像

从同轮 C0 与新臂获取固定 train/val 样本的对应 TAR 特征。按分辨率进行标签聚合并说明尺度：可用 area occupancy，预注册站点规则（例如 occupancy≥0.5 为变化站点，0 为背景，其余单列混合边界；不要把混合边界错误当纯背景）。正式整图指标仍用原256标签。

记录变化站点与背景站点的输入/输出范数、几何位移、预测概率分布。比较相同特征表示下的共同轻量预测头或独立训练/验证探针 AP；类别探针与分支移除结果互证。当前模块作用于已融合的 TAR 特征，不可把 d_H(X,Y) 冒充原始 A/B 双时相距离；如需要时相距离，另在编码器双时相投影处计算并标记。

错误分桶至少包括：真实变化连通域面积分桶、小目标召回、GT 边界带（固定2px等事先定义的像素宽度）、区域内部、无变化图像背景 FPR。分桶基于训练/验证先验确定；空类别标 N/A。伪变化须有明确样本定义或人工确认，不能把所有背景误检称作伪变化。报告正样本率，AP/AUROC 使用经过独立校验的标准指标，同分数同标签同排序方向；无正样本 AP 不与普通图像均值混算。

### 10.4 收敛与模型选择

保存每 epoch train loss、val 全部指标及 best/last。Run3 SYSU 的 best epoch 较早而 LEVIR 多在后期，可能存在训练/泛化差异，但缺少曲线不能确定。检查是否 SYSU 各臂普遍早期峰值、后期过拟合，是否学习率或数据随机性造成；保持共同调度先完成40K，不为双曲组单独调 loss/阈值。若需要共同训练协议改动，所有核心臂一起验证。

## 11. I1：只针对证据进行一次迭代

修复后首先看真实分支是否活跃，以及同族对照是否公平。以下为预先制定的决策表，不能事后凭单一 F1 任意换设计。

| P1/D1 现象 | 下一步最小行动 |
|---|---|
| 梯度/几何/部署仍有错误 | 停止受影响任务，修复并重新验收；保留失败日志；不据此评价方法 |
| C5 优于 C4，且低秩有真实更新 | 继续核心40K；若归因不清，补 H-AlgebraRep 与 H-SpatialRep（最多两类新变体） |
| C5 与 C4 接近，f/g 与 A_aux 活跃 | 不再重复调零初始化；看是否仅优化速度不同、是否需要完整训练；可补单独 AlgebraRep |
| C5 退化且空间重复更新明显偏大 | 同 WD 的 MatchedSpatialStep，记录有效核更新；不同时改变低秩学习率、损失、尺度 |
| C6 优于 C4/C5 且干预支持空间有害 | 研究同族 Channel-Plain/Rep，E/H 四组一起建；先验证通道-only 展开再决定是否恢复局部核 |
| H/E 同族都落后，E-Free 或诊断显示中心受限 | 完成核心40K后转向第12节 Strain；不是继续堆 RMS |
| H 明显比 E 差且出现高半径/大位移 | 核查数值与固定尺度；如修复需改变表示，E/H 匹配后同轮重训 |
| 两库验证接近 CTRL，成本低，机制可解释 | 进入40K，不以小幅短训波动裁决 |
| 训练稳定但明显持续无收益、成本也无优势 | 完成已锁定核心验证后记录负结果，再按第12节选择下一条路线 |

I1 在 SYSU 优先定位问题，用 LEVIR 验证同一改动。一次只改变一个主要因素，最多增加少量明确对照，不进行十几种微调。若经 I1 锁定的主候选与原函数族不同，P2-F 必须建立对应 Plain/Rep 和欧氏组，不能引用旧异族数据。若只是同族优化修正，记录共同或独立参数组区别，保证因果对照。

## 12. 条件性后续结构：Lorentz Strain 与接入位置

**首轮 corrected 不启用 Strain。** 优先完成第9–11节和第13节的核心40K确认。若修复后的李代数家族仍然没有任务优势，并有方向/通道表达不足的证据，启动单独命名的 Strain 阶段。若主要问题是原 TAR 已有空间卷积导致重复局部更新，则应先选 Channel-only 或替换局部块路线，而不是机械地增加形变分支。

### 12.1 机制假设

Lorentz 李代数矩阵的反对称空间块限制了可学习的中心方向关系；原 Run3 的 exp(A) 更是固定输入上的等距变换。Corrected 回缩本身已允许非等距映射，因此不能说 corrected 仍然“完全等距”。新增 Strain 的明确目的，是在不要求环境矩阵属于李代数的情况下，提供显式的方向选择性通道伸缩能力。这个假设要靠实际数据证明，不是仅凭数学名称建立创新。

### 12.2 对角 Strain（最小候选）

令 s∈R^d，D=diag(0,s_1,...,s_d)，或写 D 的空间块 S=diag(s)。D 一般不满足李代数约束，但在合法基点处投影后必为切向量：

$$V=P_X(S_{sp}+AX+DX).$$

在局部坐标中，DX=(0,s⊙z)：

$$u_D=s\odot z+z\frac{z^T(s\odot z)}{1+t}.$$

总更新 $u=u_{sp}+u_A+u_D$，一次共享回缩，与原 corrected 使用同一输出路径。D=0 时精确退化为 corrected。对角 Strain 在原点响应为0，不能等同于任意径向平移。其实际非等距与伸缩方向应在局部坐标中测量，不能仅从 s 正负推断整个非线性映射对所有点距离的增减。

折叠：中心矩阵 $W_0=k_0I+A+D$，其他位置仍 kδI。Plain 直接学习 k/A/D；Rep 使用相同的空间和低秩生成元展开，D 首轮直接学习，不为 Strain 单独增加无证据的重复分支。两者部署函数族相同。若将来研究 Strain 自身的因子化，应独立对照且保持相同最终 D 族，不能把扩展的非对角矩阵当作展开收益。

E 对照：$z'=z+S_{sp,E}+b+\Omega z+s\odot z$，同参数、同初始化、同接入位置，全部 s=0 初始化。每组 d=8 时：

| 结构 | 训练标量/组 | 紧凑部署/组 | 两尺度训练/部署 |
|---|---:|---:|---:|
| Strain-Plain | 8+36+8=52 | 52 | 832 / 832 |
| Strain-Rep | 16+36+18+8=78 | 52 | 1248 / 832 |

局部展开比78/52=1.5。若继续采用完整对称 S，额外36自由度/组且表达族变化；只能在对角版本有机制证据、仍存在明确交叉方向瓶颈时再考虑，不能作为默认任务。固定参考坐标下 Strain 不宣称全局 Lorentz 等变。

### 12.3 Strain 必要验收与实验

- 数学：D=0 精确退化、切正交性、q=1/t>0、闭式 u_D 与通用投影一致、折叠/gradcheck、初始化和序列化；沿不同方向的局部距离变化及常量区域位移，FP32/FP64 按真实半径测试。
- 任务：相同 corrected 基础上只增加 D，先 E/H Strain-Plain vs E/H LA-Plain，在 SYSU/LEVIR 进行配对短训；若跨库有实际改善，再验证 E/H Strain-Rep vs 对应 Plain。若转向正式确认，按第13节重建完整同族核心矩阵，不复用不匹配的旧 seed/协议。
- 机制：按变化/背景特征分布查看 s 的学习、方向选择性、输出差异、误检/弱变化召回，做 D=0 验证干预；单看 D 参数范数不能证明选择性判别。
- 否定条件：若同容量 E 同样改善且 H 无额外精度/效率价值，不能将收益归因于双曲；若 Strain-Rep 不优于 Strain-Plain，不能称重参数化有效；若高半径或实际延迟不可接受，停止扩展。

### 12.4 从加法适配器走向真正的局部块替换（仅有证据后）

若 LA-LGR 或 Channel/Strain 同族在完整验证中具有价值，再研究替换原始 `TARStage.block` 中对应32²、16²的 RepLocalBlock（DW3→SiLU→PW1→SiLU），而不是永远在已有局部块后堆模块。新数据流：保留原 temporal projection/activation → 分组 Lorentz Lift → 已选几何局部块 → spatial readout → DCR。替换时不能宣称与原旧局部块初始函数完全一致；是新的架构对照，需要重新从同一预训练训练。若需匹配激活和通道输出，可采用共同的最小读出，E/H 都有相同配置，明确新增参数。

至少比较同轮 Legacy、Additive-Plain/Rep、Replacement-Plain/Rep，必要时 E/H 同族；测真实部署参数、MAC/FLOPs、延迟、显存及精度。只有替换后实际更轻量或精度-成本更优，才主张轻量化贡献。若 Channel-only 不含局部空间更新，不能直接声称完整替代 DW+PW 仍等价保留空间建模，应设计同容量空间骨干对照。

双曲 TAR/H-TAR、双曲 DCR、HRA 恢复均为更后续的独立研究，不与此轮修复和 Strain 同时开展。若最终几何表示值得串联，逐阶段保留完整双曲点再在预测前读出，单独验证多尺度插值、融合与训练梯度；不通过简单 lift/readout 堆叠就称全双曲网络。

## 13. P2-F / P3：40K多种子完整确认与独立测试

### 13.1 P2-F 核心训练矩阵（必须安排）

在 S0 正确性通过、完成 P1/D1/I1 后，核心最小矩阵 C0、C2、C3、C4、C5（Legacy、E/H-Plain、E/H-Rep），两库×5臂×3种子=30个40K训练任务。使用预先固定的新 seed2334、2335、2336。此阶段只 train/val，不访问 test，所有组从预训练重新开始。

若要完整归因“通道几何收益”，还需 C1 同落点 H-LGR，增加6任务；若要正式评价 Channel-only，则再增加 C6，累计42任务。资源不足时按同库同 seed 成对补齐核心五组，不能只跑 H-Rep 或只跑结果较好的数据集；如核心候选变为 Channel-only 或 Strain，重新建同族 E/H Plain/Rep 五组，不机械复用 C2–C5 的旧函数族。

预注册评价参考：以配对 F1 均值、标准差、逐 seed 差值、跨库方向一致性、约0.3pp 的实际意义参考及真实部署成本共同判断。三种子不能保证具有足够统计功效；如差异微小且方差较大，应报告不确定性，不宣称统计显著。可以报告配对差的区间（明确样本量与方法），不将单张图像 bootstrap 当成训练随机性。不要删除负向 seed 或挑选最优 seed 作为主结果。

对于稳定且无严重性能退化的候选，不再以8K不足0.5pp为自动停训理由。如果发现严重资源瓶颈、训练数值故障、数据错误或其他不可继续问题，记录实际阻塞原因并暂停，修复后按授权重新安排。若只有部分核心任务完成，只能称阶段性结果。

### 13.2 锁定方案后 P3 独立评价

P2-F 的 val-only 结果只用于判断候选及锁定结构、阈值、训练协议、seed 和待评价 checkpoint。锁定后，使用各任务按 val F1 选择的 best checkpoint，直接以对应冻结源码执行独立 test 评价（不为测试再训练或调整阈值）。建议单独的 `evaluate_test.py`/现有等价入口，验证 `--selection-split val`、`test_evaluated=True`，加载实际 deploy skeleton 并 strict load，记录四级概率和正式首级混淆矩阵。

- 正式阈值：prob>0.5。val 校准阈值仅作为诊断，可独立列次要结果，禁止替换主表阈值。
- 同一任务的正式指标只取最后一个完整 `=== TEST RESULTS ===` 至 `=== END TEST RESULTS ===` 区块；`VAL PROBE` 不进入正式测试表。
- 记录 checkpoint、实际步骤、best epoch、源代码/manifest、数据划分、指标口径和部署版本。报告 Recall/Precision/OA/F1/IoU/Kappa，逐 seed 全部结果和均值±标准差。
- 若测试结果不理想，不再依据 test 反馈修改本轮结构或选择 seed；新研究只能依据 train/val 诊断设计，清楚区分探索性与最终独立评价。

### 13.3 贡献认定

| 证据 | 可以作出的结论 | 不能直接作出的结论 |
|---|---|---|
| LA1–LA4 + 真部署通过 | 合法双曲输出、可折叠与可序列化 | 精度提升 |
| H-Rep 稳定优于 H-Plain | 该双曲部署函数族的展开训练有收益 | 双曲几何一定优于欧氏 |
| H/E 匹配族比较有优势 | 该几何设计在指定任务协议有价值 | 所有双曲网络优于欧氏 |
| Δ_int 正向且有合理一致性 | 可能存在几何与展开的交互收益 | 不经验证的普适理论 |
| H-Rep 优于 Legacy 或精度-成本更优 | 实际网络任务价值 | 仅凭参数少就称更快或 SOTA |

即使展开有收益但 H-Rep 未超过 E-Rep，也可以如实报告双曲同族重参数化的独立贡献；若没有实际精度或效率价值，则不足以作为本文主要方法优势。相关学术新颖性还需独立文献核实（包括 Lorentz 神经网络、李代数参数化、流形局部回缩和结构重参数化工作），本任务书不声称首次提出相似形式，不虚构引用。

## 14. 真实部署效率验证

与 Legacy 和 E-LA 等容量组比较，至少测 CompactRef；DenseRef 作为单卷积数值及成本参考。若性能证据支持再做 FusedCompact，不为未经验证的候选大规模优化内核。

记录：GPU 型号 RTX5090、Torch/CUDA/cuDNN 版本、输入256×256双时相、batch1与训练/吞吐实际 batch（建议8或32，资源允许），FP32 且共同 TF32设置、eval/inference_mode、是否包含数据传输和后处理。纯模型延迟与端到端延迟分开。固定 warmup、CUDA Events/同步方法、重复次数（例如 warmup50、测量200，重复至少3轮），报告中位数、均值、P95和吞吐；服务器有其他进程干扰时说明，避免直接比较不同竞争负载下的数据。训练峰值显存和推理峰值 allocated/reserved 分列。

计算量必须注明 MAC 与 FLOPs 的换算口径。卷积/线性 MAC 与几何逐元素算术（平方、sqrt、dot、除法、lift/boost/retraction）分别统计，若 THOP 遗漏非卷积运算，明确声明，不能把其当完整 FLOPs。以32²、16²两级共1280个位置为例，H 紧凑环境空间卷积每位置8组×9坐标×9 taps=648 MAC，组内 Ωz 密集实现约8×8×8=512 MAC；另有 lift、b/t 耦合、点积、boost、回缩开销。DenseRef 每位置8×9×9×9=5832 MAC（不含回缩）。这些只是局部实现的理论估算，需按实际代码/算子验证。CompactRef 共享核的运行时 expand、einsum、padding 和 kernel launch 可能影响速度，不能用独立系数推断 FLOPs 或延迟。

检查折叠前后同一批真实输入：四级 logits/prob 最大绝对差、相对误差及首级 binary disagreement，验证保存/重新加载后的真实推理结果。验证四级输出均有限，首级最大概率差≤2e-4；若其他尺度异常大也应排查，不能只展示通过首级。报告实际部署参数≤5M 的目标是否满足、局部训练/实际部署系数比例、整体模型文件和实际速度。若新增算子本身折叠但延迟恶化，明确它不满足轻量部署目标，并考虑第12.4节替换式方案。

## 15. 服务器执行、任务管理与交付

### 15.1 环境与资源

项目本地：`F:\Code_Repositories_2\CursorCode\CASA-CD`。服务器 RSML-3，项目 `/home/yqwang/projects/CASA-CD`，双 RTX5090。数据根 `/share_datasets/CD`，预训练 `pretrained_weight/mobilenet_v2-b0353104.pth`。项目默认环境 `casacd`，Run3 脚本使用 `/home/yqwang/miniforge3/envs/lsrep/bin/python3`；本轮由本地代理读取 `.codex/SERVER.md` 和当前运行环境，优先沿用已验收的 RepH 环境，明确记录实际 Python/Torch/CUDA，避免混用。不要公开 `.vscode/sftp.json` 或任何凭据。

通过项目 `.codex/ssh.py` / `.codex/status.py` 等既有方式读取实时 GPU、已有队列和进程，再执行用户授权范围内的任务。先用 S0 测 batch32 峰值显存和实际剩余显存，确定槽位。不可因历史报告中有空闲就假定当前空闲；不可停止无关进程、重复启动或覆盖正在运行的 runtime。若资源只够单槽则顺序运行，若能并行则按物理 GPU placement 记录后补位。新失败保留，按用户授权处理。

### 15.2 目录建议

```text
train_scripts/CASA-RepH/Run4_LALGR_Corrected/
  pipeline.py                 # 唯一调度器
  run_one.sh
  jobs_p1.json / jobs_p2.json
  collect.py
  README.md
models_RepH/Simulation/LA_LGR_Corrected/
  verify_geometry.py / verify_deploy.py / verify_grad.py
  learning_probe.py
  results/                    # LA1–LA5 原始数值、配置、summary
outputs/CASA-RepH/Run4_LALGR_Corrected/
  analysis/                   # 本地汇总及机制诊断
服务器 /home/yqwang/outputs/CASA-CD/CASA-RepH/<Run>/
  runtime/Code/               # 冻结运行版本
  source_code.tar.gz
  pipeline_status.json
  placement.json
  outputs/<DS>/<arm>/seed_<seed>/attempt_<n>/
    train_log.txt
    manifest.json
    val_probe_result.json 或 result.json
    deploy_check.json
    diagnostics/             # 固定采样统计
  analysis/
服务器 checkpoint 根 /share_datasets/yqwang/checkpoints/CASA-CD/CASA-RepH/<Run>/
  <DS>/<arm>/seed_<seed>/attempt_<n>/last.pth, best_model.pth
```

路径遵循项目当前约定；若 RepH 已规定其他根目录，以项目配置为准并统一记录，不在代码内散落硬编码。冒烟用单独 smoke 目录。P1/P2-F/P3 区分阶段，保留所有 attempt。Git 仅提交代码、文档、规定指标表和必要小型仿真结果，不提交 datasets、权重、outputs、凭据。按项目规定处理冻结源码归档，不新增无关哈希/校验框架。

### 15.3 运行命令模板（需在本地实现与核实 CLI 后使用）

```bash
# 只在确认真实 runtime 已冻结、资源与任务获得授权后执行
CUDA_VISIBLE_DEVICES="$PHYSICAL_GPU" "$PY" -u train_CASA.py \
  --dataset-root "/share_datasets/CD/$DS" \
  --output-dir "$OUT" --checkpoint-dir "$CKPT" \
  --pretrained /home/yqwang/projects/CASA-CD/pretrained_weight/mobilenet_v2-b0353104.pth \
  --module none --reph-arm legacy --la-arm "$ARM" \
  --tar-variant reparam --decoder-variant reparam --reparam-mode reparam \
  --max-steps "$STEPS" --batch-size 32 --seed "$SEED" \
  --selection-split val --val-only --device cuda:0 --num-workers 2
```

P1 `STEPS=8000, SEED=2333`；P2-F `STEPS=40000, SEED=2334/2335/2336`，均使用 val-only。P3 采用独立评价入口而非重新启动训练。新增 arm 与 CLI 以代码实现为准，命令是模板，不代表已经在服务器验证。

每任务应记录完整命令、物理 GPU、PID、起止时间、退出码、actual_steps、run source、参数组、训练/部署账本及日志路径。Collector 解析最后一个完整且匹配该 attempt 的结果区块，交叉检查 JSON/manifest 中 arm、seed、split、actual_steps；只在有效退出且区块完整时标记完成。P1/P2-F 结果表与正式 test 指标表严格分开。

如需恢复训练，检查 optimizer、学习率调度、epoch/step、RNG/loader状态；无法精确恢复时明确差异，不把非精确恢复与正常独立任务混为一个 seed。P2-F 不使用 P1 权重。运行中保持冻结源码不变；新改动用独立 runtime，不覆写活动版本。

### 15.4 本轮交付清单

| 交付物 | 验收 |
|---|---|
| Run3 审查补充 | 实际源码/日志/权重证据及低秩状态；缺失项明确 |
| R0–R7 修复 | 对照原问题逐项说明改动、单测与可复现证据 |
| corrected 源码 | H/E Plain/Rep/Channel/Spatial，统一回缩，真实低秩展开 |
| LA1–LA5/S0 | 原始 CSV、数值范围、负控制、真实任务梯度、真部署资产 |
| P1 | 两库14任务完整表（条件性组另列），val-only、实际步数、best/last |
| D1 | 分支学习、几何半径、有效核更新、验证干预、错误分桶、曲线 |
| I1 决策记录 | 依据、唯一主要改动、对照及是否进入 P2-F |
| P2-F | 至少核心30任务的完整配对40K train/val 结果；若阻塞明确说明 |
| P3 | 锁定方案后的独立 test、完整 TEST 区块、各 seed 结果 |
| 效率 | 训练/部署系数、MAC/FLOPs口径、实际延迟/吞吐/显存、折叠验证 |
| 文档 | README、STATE、权威结论及实际指标表；历史数据不删除不覆盖 |

## 16. 给执行代理的最终要求

1. 先阅读本任务书及项目 `AGENTS.md`、README、状态和服务器规范；核实 Run3 工作源码与服务器实际运行快照。不要重复询问已明确的任务和数据集。
2. 本轮只解决 LA-LGR-Corrected 的真实实现与独立贡献。核心是原基点局部投影+一次回缩、非零/零低秩初始化、同容量同部署族的欧氏对照、真部署保存加载。
3. 不要擅自将公式改为 `exp(A)X`，不要双零初始化因子，不要设置名义上不同但代码相同的实验臂，不要遗漏 E-LA-Rep；凡偏离任务书需事先说明原因和对应对照。
4. 本轮从正确实现到服务器真实训练，不停留在合成数学仿真。只要硬门通过且资源允许，完成核心40K多种子验证；不要用单种子8K小差异自动停止。
5. 新结果可能正向也可能负向，全部保留。用诊断来决定下一步，而不是为了得到正结果而扩大随机搜索。Strain 或替换 TAR 局部块仅按第12节条件另立方案。
6. 不修改主线 `models/`，不碰无关运行任务，不用正式 test 调参，不将 val probe 写成 test，不夸大部署、统计显著性或新颖性。当前文档并不证明 proposed 方法有效。

**本轮研究目标不变：在真实遥感变化检测任务中验证严格双曲结构重参数化的价值。先保证实现的是我们真正设计的算子，再用完整、公平的训练判断它是否值得作为科研贡献。**
