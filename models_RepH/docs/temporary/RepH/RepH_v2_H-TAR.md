# RepH v2：H-TAR v2 与 LGR-Rep-RMS 双曲结构重参数化完整研究及训练方案

**日期：2026-12-12｜任务书（待执行）｜基准源码：`0fbf9c3c097b2ebb0f6e9b04dd6553c07da9ff52`**

项目：CASA-CD 极轻量遥感二值变化检测，RepH 独立探索线。

仓库：<https://github.com/YuqiWang-code/CASA-CD>。

本轮是上一轮 LGR-Rep / H-TAR 的修复与机制增强，不是重新发明一套无关结构。只在 `models_RepH/Code/` 及独立实验目录推进；保留主线 `models/` 和历史运行源码。仅使用 LEVIR-CD-256、SYSU-CD-256。

---

## 0. 总体决策与执行顺序

### 0.1 本轮目标

1. 修复上一轮 Plain、Rep、Identity 实际结构相同、方向核错位和 `--val-only` 数据泄漏等问题，建立可信真实数据训练框架。
2. H-TAR v2：在双曲空间内进行双时相融合，以 Lorentz 中点为基点，将对称变化编码写回场景内容；逐位置逐组门控，不再跨样本平均。
3. LGR-Rep v2：保留有符号的局部几何回缩；修正多分支参数化；以有效核更新幅度匹配实验解释上一轮多分支负收益。
4. LGR-Rep-RMS：训练期真正使用当前 batch 的各分支 Lorentz 切向量能量进行归一化，部署期冻结统计量，将分支静态折叠为单核。验证动态统计是否具有独立训练收益。
5. 几何 DC 分支作为条件性独立实验：验证不必依赖局部空间差异也能进行径向特征调节的价值。不得直接加入全部模型。
6. 完成少量必要仿真与整网验收后，直接进入 LEVIR、SYSU 真实端到端训练。最终在相同部署函数族下验证双曲多分支训练是否优于双曲单分支，并报告相对普通欧氏重参数化的精度与实际效率。

### 0.2 固定研究边界

- 共享 MobileNetV2 仍为欧氏骨干，使用现有预训练；输出四级特征后才进入分组 Lorentz 空间。
- 本轮首选 H-TAR v2 + LGR-Rep-RMS + 原有欧氏 DCR + 共享预测头；`--module none`。暂不加 HRA、双曲 DCR、额外 loss 或新注意力。
- 所有双曲模型的局部几何计算使用完整 Lorentz 坐标；不能在固定原点 Log 后用普通卷积再 Exp 来冒充本轮几何重参数化。
- 多分支训练可有独立 batch 统计；严格等价要求是 **冻结统计的 eval 前向与 deploy 前向**，不是动态 batch 训练与 eval 逐位相同。
- 部署目标 ≤5M，尽量保持现有约 2M 级规模。块级训练/部署比例 1–5 且确实展开；同时公布整网比例、存储与延迟，不能只给块级比值。
- 不承诺一定提高精度。几何正确、可折叠、训练收益、真实任务收益是四个不同命题。

### 0.3 执行流程

```text
R0 取证与旧代码冻结
 └─ R1–R6 修复与数值验收
     ├─ T1 H-TAR v2 单元检查、真实输入 smoke
     ├─ T2 LGR 有效核更新匹配（小型学习对照）
     └─ T3 动态 RMS、冻结统计与折叠（小型学习对照）
         ↓
P1-A 两库 8K：验证时相融合、单分支局部更新
         ↓
P1-B 两库 8K：验证多分支、MatchedStep、RMS
         ↓
P1-C 可选：DC 独立实验、必要的交叉几何对照
         ↓
P2 两库 40K：固定结构、配对多种子，独立 test
         ↓
P3 真实部署效率；若主机制成立，再另立 H-DCR/HRA 研究
```

仿真主要是正确性闸门与机制诊断，不再将小规模合成任务上的 AP 作为阻断一切真实训练的唯一条件。数学非法、梯度错误、训练/验证泄漏、对照不成立则必须阻断。

## 1. 上一轮审查结论与证据

以下均对应基准提交，不代表服务器当前实时状态。

### 1.1 S4 合成学习实验

五种子（2333–2337）平均；16×16，固定变化方向签名、弱 blob、噪声与伪变化；400 步 Adam。这里是合成数据测试，不是 LEVIR/SYSU 正式 TEST。

| 方法 | AP | F1@0.5 | 弱变化 Recall | 伪变化 FPR | 背景 FPR |
|---|---:|---:|---:|---:|---:|
| H-Plain | 73.16 | 67.12 | 69.94 | 3.21 | 1.82 |
| H-Rep | 71.21 | 65.55 | 64.93 | 2.66 | 1.61 |
| E-Plain | 73.80 | 67.83 | 68.80 | 3.09 | 1.67 |
| E-Rep | 71.96 | 66.36 | 65.74 | 2.97 | 1.56 |
| Control-Lin | 89.54 | 76.70 | 84.75 | 4.04 | 1.01 |

单位：%。H-Rep − H-Plain = −1.95pp，E-Rep − E-Plain = −1.84pp，均五种子同向。双曲与欧氏的多分支下降幅度相似，差中差约 −0.11pp；不支持把下降全部归因于双曲几何。多分支的弱变化召回下降，同时部分误检率下降，可能存在过强抑制或优化选择差异，尚不能确认根因。

S4 Part A 教师核回收：H-Plain、H-Rep 最终 NMSE 均达极小量级（约 7.77e−27 / 1.75e−25），达到 1e−6 的平均步数约 100 / 140。不同几何族使用各自教师，不能直接比较其绝对损失。这里只说明同一函数族能恢复教师，不证明实际任务收益。

Control-Lin 的自由 DC 核和预测读出能力可能更适合固定方向签名任务；它的参数也不完全匹配（报告 145 vs Plain 129）。不能仅凭这一对照认定自由 DC 就是全部收益来源。S4 的完整生成与训练源码在基准树中未找到，故不能确认实际 Plain/Rep 的全部初始化、前向函数族及标签阈值；保留原结果作为诊断，不把它当作严格最终否定证据。报告还说 Part B 的两条路径在分布外不共享部署函数，应查明原因，不能宣称它已经隔离了参数化因素。

### 1.2 S1/S2/S3/S5 与真实训练状态

| 项目 | 基准报告 | 本轮判断 |
|---|---|---|
| S1/S2 | 几何/折叠检查通过，FP64 约 1e−15，常规 FP32 约 1e−6 | 保留理论；高半径压力失准仍需边界检查 |
| S3 | 外推可提高边缘距离，但同时放大噪声 | 不把锐化或感受野本身当作精度证据 |
| S5 | SYSU AP 约 0.51–0.52，正样本率约 0.125；LEVIR 标签 NaN | 明显高于随机水平，不可称几乎无判别信息；修复标签与来源 |
| P1 / P2 | 因当时服务器资源占用未执行 | 没有该代模型真实端到端训练的正式结果 |
| 实测 GPU 延迟、显存 | 未执行 | 不能称部署效率已证明 |

上一轮 CALE 可学习双曲距离曾在冻结 S4 探针中获得 SYSU 74.16% vs 欧氏 73.39%、LEVIR 92.59% vs 88.72%（val macro AP，五种子）；不同缓存、标签、样本和 head 不能直接横向比较。它支持继续验证任务适配的双曲表示，但不是证明双曲卷积必然优越。

### 1.3 必须修复的源码问题清单

| ID | 文件/符号 | 已确认问题 | 影响 |
|---|---|---|---|
| B1 | `lgr_geometry.py` / `LGRPlain`、`ELGRPlain` | `pass` 继承四分支 Base；Rep 关闭 RMS 时也是同结构 | 整网单、多分支对照不成立 |
| B2 | `LGRBase._kernel` | h 核置于第0行，v 核置于第0列 | 非中心对齐，方向分支语义错误 |
| B3 | `train_CASA.py` / `--val-only` | train_loader 读取 val；test_loader 指向 val；仍生成 TEST 区块 | 训练/验证泄漏、正式指标污染 |
| B4 | `casa_net.py` / `reph_arm` | `*-tar-id` 映射到可学习 Plain；`legacy-cg` 不是实际 CLI 值 | 恒等消融无效；旧组命令易错 |
| B5 | `str_hyper_tar.py` / `_Gate` | 跨 batch、位置、组内维度平均，返回每组单标量 | 推理依赖同批其他图像，内容弱化 |
| B6 | `HyperTARScale.forward` | 仅输出 Lift(g·v)，中点未直接写回；交换 A/B 时 v 变号 | 丢失共同内容，无交换对称性 |
| B7 | `LGRBase.alphas/forward` | 当前前向使用旧 EMA，随后才更新当前能量；E-RMS 实际无 RMS | 未实现预定的当前 batch 统计机制 |
| B8 | `LGRDeploy`、`ELGRDeploy` | 核为 buffer，`parameters()` 不包含；转换后重复调用不保证安全 | 部署存储低估，加载/转换需检查 |
| B9 | `apply_env_kernel` | 将 batch 折入 groups，复制 B×G×C 卷积核 | 可能增加内存与 kernel 启动开销，未测量 |
| B10 | 单元测试 | 主要 FP64 随机输入与折叠相等；没有证明 Plain 参数拓扑、ID 真恒等、时相交换、batch 独立和 RMS 冻结路径 | 通过旧测试不能说明关键机制正确 |

额外校正：`retract` 是解析几何回缩，而不是直接指数映射；旧模块头注释不能作为数学定义。报告的某些参数账本、仅最细尺度等描述与代码四尺度都启用 LGR 的实际实现不一致。本轮以真实模块和 state_dict 计数为准。

---

## 2. 本轮数学约定与稳定几何接口

### 2.1 表示及形状

曲率固定 −1，暂不引入学习曲率。采用 J=diag(1,−I)，`<X,Y>_J = t_x t_y − z_x·z_y`，`q(X)=<X,X>_J`。Lorentz 点满足 q=1、t>0。

每个尺度的空间维度 C=64，组数 G=8，组内 d=8，形成乘积流形 `(H^8)^8`。组间不使用同一个时间坐标，不将其称为单个 H^64。

- 欧氏组特征 `[B,G,d,H,W]`。
- 双曲点 `[B,G,d+1,H,W]`，第2轴第0位置是时间坐标。
- 每组卷积核 `[G,1,3,3]`，同组 d+1 个环境坐标共享核；不同组独立学习。
- 向欧氏 DCR 交接时仅一次 `spatial_readout`，输出 `[B,64,H,W]`。这是空间坐标读出，不称为 Log 映射。

基本提升：`L(z)=(sqrt(1+||z||²),z)`。半径 `rho=asinh(||z||)`；区分空间坐标模长与测地半径。

### 2.2 投影、Boost 与回缩

对于基点 X 和任意环境向量 S：

$$ P_X(S)=S-\langle X,S\rangle_J X. $$

`P_X(S)` 位于 T_X H^d。将其转换到 X 的标准局部参考系，若 X=(t,z), S=(s,w)：

$$ u=[B_X S]_{space}=w+z\left(\frac{z^\top w}{1+t}-s\right). $$

由于 `B_X X=O`，投影去掉的是原点系时间分量，不需要先显式构造 `P_X(S)` 才得到 u。其几何能量为 `||u||² = -<P_X(S),P_X(S)>_J`。

回缩：

$$ R_X(V)=\sqrt{1-\langle V,V\rangle_J}\,X+V,\qquad V=P_X(S). $$

等价实现：

$$ Y=B_X^{-1}L(u). $$

逆变换对 L(u) 的空间与时间分量分别为：

$$ z_Y=u+z\left(\frac{z^\top u}{1+t}+\sqrt{1+\|u\|^2}\right),\quad t_Y=t\sqrt{1+\|u\|^2}+z^\top u. $$

证明：`<X,V>=0`，`q(Y)=(1-q(V))+q(V)=1`，且通过保时向的逆 Boost 得 t_Y>0。`R_X(0)=X`，`d_H(X,Y)=asinh(||u||)`。与指数映射关系为 `Exp_X(asinh(||V||_H)·V/||V||_H)`，零点连续定义；不能写成直接 `Exp_X(V)`。

本轮不显式构建每个像素的 (d+1)×(d+1) 矩阵，使用上述 O(d) 向量公式。

### 2.3 数值安全

- geometry 段强制 FP32（关闭该段 autocast 和 TF32），FP64 独立参考；先不启用 AMP。卷积主体若使用 TF32，需实测其对几何合法性与折叠误差的影响，不能将其混入严格 FP32 验收。
- 如需限制投影输入半径，对 z 整体缩放（例如固定 rho_max 的径向裁剪），不能只裁 `sinhc` 的参数而保留超范围向量。默认先用可控初始化与日志，若需裁剪应先在 train/val 确认必要性；H/E 对照使用相应同尺度约束并记录裁剪比例。不得在测试后修改。
- 诊断 q、t、相对锥裕量、rho 分位数、`||u||` 分位数、非法点数量；绝对 q 误差受半径影响，不能只看平均。
- 在合法点上 `A+B` 为未来类时向量；q 明显非法不能靠 clamp 掩盖。只对浮点舍入级的误差进行可追踪处理。出现溢出或大量裁剪先停止该任务、保存证据。
- 距离若参与诊断/训练，优先稳定 `h=(||z_a-z_b||²-(t_a-t_b)²)/2`，时间差可用 `(z_a+z_b)·(z_a-z_b)/(t_a+t_b)`。`d²=4 asinh²(sqrt(h/2))`；小 h 用 `2h−h²/3`，未选中的 sqrt 分支也须在反向安全域计算。严重负 h 报错，舍入级负值才允许置0。相同点梯度必须有限。
- `torch.linalg.vector_norm` 在零点的实际反向需通过测试；若不稳定改用显式安全分支或以能量为 gate 输入做对照，不使用 `sqrt(x²+eps)` 后再假称零差分严格为零。

---

## 3. H-TAR v2：保留内容的对称双曲时相融合

### 3.1 结构设计

输入 256×256 RGB 影像 A/B；共享原始 MobileNetV2。使用 `features[1:]`，四尺度为：

| 层 | 输入通道 | 分辨率 | 共享投影输出 |
|---|---:|---:|---:|
| S1 | 24 | 64×64 | 64 |
| S2 | 32 | 32×32 | 64 |
| S3 | 96 | 16×16 | 64 |
| S4 | 320 | 8×8 | 64 |

各尺度独立的共享无偏置 1×1 `W_s`，总系数 `(24+32+96+320)×64=30,208`。同一尺度 A/B 共用 W，不单独增加一份投影。组内形状按第2节。

令 `z_A=W_s F_A, z_B=W_s F_B`，`A=L(z_A), B=L(z_B)`。

1. 共同内容：双曲测地中点

$$ M=\mathcal N_L(A+B)=\frac{A+B}{\sqrt{q(A+B)}}. $$

这是两个等权点的测地中点，不是一般多点 Fréchet 均值的替代定义。证明 `q(A+B)=2+2cosh d(A,B)`；A+B 未来类时。

2. 时相半差：

$$ C=\tfrac12(B-A),\quad \langle M,C\rangle_J=0. $$

$$ v=[B_M C]_{space},\quad a=\|v\|=\sinh(d_H(A,B)/2). $$

`v` 同时具有幅值和方向，且交换时相时反号。它不是双曲 Log 向量；其幅值是半距离的 sinh。

3. 对称变化编码：`D=abs(v)`（逐坐标）。交换 A/B 后 D 不变。同一坐标参考系下成立；它会丢失分量符号和部分方向关系，不宣称保持全部几何信息，也不宣称对任意 Lorentz 变换等变。保留这个简单机制是本轮选择；若效果不足，后续再比较 `v²` 或其他对称编码，不在本轮堆叠。

4. 逐位置逐组内容门控：

$$ g_{b,j,p}=1+\sigma(w_j^\top[M_s(b,j,p),a(b,j,p),a^2(b,j,p)]+b_j). $$

每组 10 个输入，输出一个标量；参数 `G×(d+2+1)=88` / 尺度，四尺度 352。初始 w=0、bias=0 得 g=1.5。两种几何族共用这一初始化；初值是设计选择，不是训练结果。禁止沿 B、H、W 平均。`g` 范围 (1,2)，每个位置独立。

5. 内容基点写回：

$$ Y=B_M^{-1} L(gD)=R_M(B_M^{-1}(0,gD)). $$

输出完整双曲点，送入 LGR；不在 TAR 中间再次读取为普通欧氏特征。该式让中点作为实际基点，而非仅用于 gate。

### 3.2 机制性质与不能宣称的内容

- `Y(A,B)=Y(B,A)`（固定共享投影及逐点 gate，在实数精确算术成立）；独立样本推理不受同批其他样本影响（骨干 eval）。
- `A=B` 时 v=0、Y=M=A，不会将全部未变化场景映射到原点；最终变化预测不一定严格为0，这是监督学习问题，不要求特征本身为0。
- `d_H(M,Y)=asinh(g||v||)`，因 g>0 且 `||abs(v)||=||v||`，变化幅值具有清晰含义。
- M 被用作基点不等于可以从单个输出 Y 唯一恢复 M、D；不能声称无损保留全部内容与变化。通过内容可分性、困难背景和真实任务指标验证。
- 逐坐标绝对值与读 M 空间坐标的 gate 均依赖固定坐标系；完整 H-TAR 不保证公共 Boost 等变。LGR 不含 DC 时的独立等变性质不能推广到整网。

### 3.3 公平欧氏版本 E-TAR v2

使用相同 W、组数、逐点 gate 以及时相交换对称编码：

`M_E=(z_A+z_B)/2; v_E=(z_B-z_A)/2; a_E=||v_E||; Y_E=M_E+g_E*abs(v_E)`。

欧氏版直接在 `[B,G,d,H,W]` 计算，不额外 Lift 后丢时间坐标。相同张量容量、head、DCR、初始化和训练数据。H/E 距离不同导致响应幅值不同是研究因素之一；记录分布与梯度，不用事后缩放 test 使某组更好。

### 3.4 代码骨架（供实现，不是已运行代码）

```python
# m: [B,G,d,H,W], a: [B,G,H,W]
class PixelGroupGate(nn.Module):
    def __init__(self, groups=8, d=8):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(groups, d + 2))
        self.bias = nn.Parameter(torch.zeros(groups))
    def forward(self, m, a):
        f = torch.cat([m, a.unsqueeze(2), a.square().unsqueeze(2)], dim=2)
        logits = (f * self.weight[None, :, :, None, None]).sum(2)
        logits = logits + self.bias[None, :, None, None]
        return (1 + logits.sigmoid()).unsqueeze(2)

def hyper_tar_v2(za, zb, gate):
    A, B = lift_grouped(za), lift_grouped(zb)
    M = normalize_future(A + B)  # strict legality + stable normalization
    v = boost_spatial(M, 0.5 * (B - A))
    a = torch.linalg.vector_norm(v, dim=2)
    g = gate(M[:, :, 1:], a)
    return inverse_boost(M, lift_grouped(g * v.abs()))

def euclid_tar_v2(za, zb, gate):
    m, v = (za + zb) * 0.5, (zb - za) * 0.5
    a = torch.linalg.vector_norm(v, dim=2)
    return m + gate(m, a) * v.abs()
```

`normalize_future()` 需新实现或严格复用正确接口；不允许从旧版本直接复制无检查 clamp。生产代码不保留未使用的中间张量到下一 iteration；诊断用 detach 后采样统计。

### 3.5 必要诊断

每尺度记录：M 与 Y 的半径、`a` 和 `g` 在真实变化/未变化、边缘/内部区域的分布；gate 空间标准差、图像间标准差、权重梯度；Y 与 M 的测地位移。旧 H-TAR 只有差分路径的代码作为历史诊断；若 P1-A 失败，做一个同容量 v2 的 `M-only` 与 `D-only` 验证集探针，区别共同信息不足与融合过强。不要把更多分支作为默认补救。

---

## 4. LGR-Rep v2：真正单分支与重叠多分支

### 4.1 局部有符号几何更新

给定每组 X(p) 与3×3邻域，环境聚合：

$$ S_b(p)=\sum_{\delta\in\Omega_b}k_{b,\delta}X(p+\delta). $$

每分支中心系数取其非中心系数的负和，即 `Σδ k_bδ=0`。分支切向量 `V_b=P_X(S_b)` 或等价局部坐标 `u_b=boost_spatial(X,S_b)`。未经归一化的 S_b 可为任意环境向量，不要求它本身是双曲点或未来类时向量。合法性要求作用在输入点、切向量、最终回缩输出上。

基础版本 `u=Σ_b u_b; Y=B_X^{-1}L(u)`。由于投影/Boost 在固定 X 时对 S 线性，合并有效核后只需一次投影与回缩。

注意：`P_X(k_0 X)=0`，因此 H 核中心系数不是独立自由度。零和约束主要统一 H/E 函数族和环境表示，恒定场恒等在 H 中还由局部投影本身保证。不能把 DC 零和约束当作双曲特有的全部数学贡献。

### 4.2 正确核位置与自由度

```text
主支 M: 所有八个邻居；中心 = −八邻居之和（8 个自由系数）
水平 H: (0,−1),(0,+1)；中心 = −二者之和（2）
垂直 V: (−1,0),(+1,0)；中心 = −二者之和（2）
对角 D: 四角；中心 = −四角之和（4）
```

```text
3×3 主支     水平支       垂直支       对角支
* * *        . . .        . * .        * . *
* c *        * c *        . c .        . c .
* * *        . . .        . * .        * . *
```

全部采用中心对齐、replicate padding（图像边界保留合法点）；H/E 对照相同。禁止在方向支的第0行或第0列错误嵌入。实际训练可用原生 1×3 / 3×1，也可先验证中心嵌入 3×3 的数学等价性；真部署只保留一个3×3核。

### 4.3 Plain / Rep / ID 定义

| 模式 | 每组训练系数 | 八组训练系数 | 每尺度部署独立系数 | 完整核存储 |
|---|---:|---:|---:|---:|
| ID | 0 | 0 | 0 | 0 |
| Plain | 8 | 64 | 64 | 72 |
| Rep | 16 | 128 | 64 | 72 |

四尺度总核参数分别 0、256、512；折叠存储 288。Plain 只构造主支参数，不继承自动创建四支的基类。ID 使用 `nn.Identity()` 或真正跳过 local；没有任何 LGR 参数，也不执行几何回缩。

默认有效核起点 k*=0，Plain 所有非中心为0；Rep 主支及辅助支全部为0。它们同初始输入输出且存在非零任务梯度的可能。必须实测梯度，不能因残差恒等就推断分支训练有效。另做非零匹配初始化的测试：Plain 取 k*；Rep 每个非中心位置按预先确定比例分给主支/对应辅助支，保证有效核严格匹配。不要随机为各组初始化不同有效函数。

### 4.4 折叠公式及计算优化

$$ K=\sum_b\operatorname{Embed}_{3\times3}(K_b),\qquad u=\operatorname{boostSpatial}(X,\operatorname{Conv}(X,K)). $$

$$ Y=B_X^{-1}L(u). $$

同输入 X、padding、dtype 与参考点下完全等价。生产实现不需要先展开 B×G×(d+1) 个独立核。将 X reshape 为 `[B,G*(d+1),H,W]`，每组核仅广播到 d+1 个通道，`groups=G*(d+1)`，批维保留为 B；不要像旧版那样把 batch 合进 groups。可测量 channels-last 等实现，但必须保持结果等价。

```python
# shared_group_conv: [B,G,C,H,W] × [G,1,kh,kw]
x = X.reshape(B, G*C, H, W)
w = kernel[:, None].expand(G, C, 1, kh, kw).reshape(G*C, 1, kh, kw)
y = F.conv2d(F.pad(x, (kw//2, kw//2, kh//2, kh//2), mode='replicate'),
             w, groups=G*C)
S = y.reshape(B, G, C, H, W)
```

部署实现可存紧凑 `[G,1,3,3]` 核，或者预展开权重以测效率；分别报告真实 checkpoint 存储与运行时权重。不要把运行时广播元素当作独立训练自由度，也不要忽略其带宽。

欧氏 LGR 对照：`Y_E=X_E+Σ_b Conv(X_E,K_b)`。不执行任何 Lift；核、初始化、支持范围及 padding 与 H 对应。

### 4.5 有效核更新幅度：MatchedStep

修复位置后，每个非中心 tap 同时出现在主支和一个辅助支。设有效自由系数 k=Pθ，其中 P 为 8×16 的固定合并矩阵，`PPᵀ=2I`。中心系数不是优化变量，由零和约束生成。

SGD 无正则时：`Δk=−η PPᵀ ∇_k L=−2η∇_k L`。Adam 在各重复坐标收到完全相同梯度、相同初始动量、无分支独立 decay、clip 或动态 RMS 的条件下，重复更新也会叠加。该推导解释潜在步长差异，并不证明上一轮下降唯一由此造成。

正式诊断两种设置：

- Static-Rep：分支按普通 LR 更新。
- Static-Rep-MatchedStep：仅 LGR 非中心核参数 LR 乘 1/2，其他参数与 Plain 完全相同；Plain/Rep 比较的 LGR 核参数均不做逐分支 weight decay。对齐 Adam betas、eps、初始动量、调度和随机数据。对 Plain 也采用相同核 decay 规则，不能只改变 Rep。

小型验证中若无其他分支非线性、正则或数值差，MatchedStep 应与 Plain 的有效核轨迹几乎相同；这是数学控制，不预期它本身产生额外泛化优势。不能把重复参数带来的纯学习率变化包装成双曲机制。

记录每隔固定步数：`||k_t||`、`||k_{t+1}−k_t||`、各分支梯度、共享 W 梯度、任务 loss 与更新方向余弦。不要仅比较参数范数。整网 Adam 中 LR 分组要兼容旧 `lr_scale` 与 poly/warmup，不得被 scheduler 覆盖。动态 RMS 情况下梯度不再相同，不宣称半 LR 严格等价；如有需要再独立验证该组的 LR。

---

## 5. LGR-Rep-RMS：训练期分支几何能量归一化

### 5.1 为什么本轮需要这一机制

静态分支加和在相同部署函数族中不会增加推理表达能力。它改变的是训练参数化及优化轨迹。上一轮 H/E 多分支均负向，且 ILSR-BN 已表明单纯增加中心化机制不够。现在将统计对象改为每个局部几何分支实际产生的切向位移，而非原始点的全局中心和欧氏坐标幅值。

目标是假设不同空间方向的分支具有不同位移能量，当前 batch 的能量调节能够控制过度外推与方向间响应失衡，同时保留弱变化与边界信息。这个假设必须由实际任务梯度、能量统计与配对结果检验。

### 5.2 训练前向

对每个 b 和 j 计算局部位移 `u_bj=[B_X Conv(X,K_b)]_space`，以及当前 batch 的均方几何能量：

$$ e_{b,j}(\mathcal B)=\frac{1}{BHW}\sum_{n,p}\|u_{b,j}(n,p)\|^2. $$

这里的 `||u||²` 等于切空间 Riemannian 范数平方；不是最终测地距离平方，最终回缩位移半径是 `asinh(||u||)`。

$$ \gamma_{b,j}=\operatorname{softplus}(r_{b,j}),\quad
\alpha_{b,j}(\mathcal B)=\frac{\gamma_{b,j}}{\sqrt{1+e_{b,j}(\mathcal B)/\tau^2}}. $$

$$ u=\sum_b\alpha_b(\mathcal B)u_b,\qquad Y=B_X^{-1}L(u). $$

默认 τ=1 固定，不学习、不做网格扫描。`r=softplus_inv(1)`，初始 γ=1。所有分支核为0时 e=0、α=1。此处用带1的能量调节而非直接除以 RMS，目的是避免零初始化时除零及无限梯度。严格术语为分支几何能量归一化/软 RMS 调节，不是去均值单位方差的 BN。

**训练当前输出必须使用当前 e，且 e 默认参与反向传播。** 运行均值仅用于 eval 与 deploy，不得使用旧 EMA 替代当前 e 计算训练输出。EMA 的更新本身在 no_grad 中执行。若后续研究 stop-grad 能量，仅作明确额外对照；不在本轮默认添加。

### 5.3 EMA、冻结与部署

训练更新每组各分支统计量：

`running_e = (1-m)*running_e + m*e.detach()`，m=0.1 初值；从0开始并记录更新次数。若 DDP，需定义全局分支能量及其反向、同步运行统计；本轮优先独立单卡任务，不混入 DDP 实现差异。

在 eval：

$$ \bar\alpha_{b,j}=\frac{\gamma_{b,j}}{\sqrt{1+\bar e_{b,j}/\tau^2}}. $$

使用固定 running_e 后，输出不依赖推理 batch 中其他样本。部署：

$$ K_{deploy,j}=\sum_b\bar\alpha_{b,j}K_{b,j},\qquad
Y=B_X^{-1}L([B_X\operatorname{Conv}(X,K_{deploy})]_{space}). $$

证明：每个位置的局部参考点 X 对各分支共享，Boost 的空间读出关于环境向量线性；冻结的 α 为组内静态标量，可移入卷积核并求和。最终回缩在两条路径完全相同。部署删除各分支、γ、EMA 与训练专用中间能量计算。

在数值验收中，分别测量：

1. eval 未折叠 vs deploy（严格等价目标）。
2. train 当前统计 vs eval 冻结统计（允许不同，记录实际差值）。
3. eval 单样本 vs 与其他样本拼 batch（应一致）。
4. 实际训练结束后再折叠（不可只测零核初始态）。

EMA 校准仅允许使用 train，不使用 val/test 估计运行统计。第一轮默认不额外校准；若训练结束统计明显漂移，先报告原结果，在 train-only 校准分支中固定权重、固定采样及数量，所有对照按同一规则执行。统计校准是单独实验，不视为提高测试指标的调参手段。可用代表性训练图像校准；对于多层 RMS，注意前级统计变化会改变后级输入，逐层或固定迭代校准并明确方法，禁止把 train 模式下的 BN、Dropout 意外全部打开。

### 5.4 参数账本

每尺度 Rep-RMS：基础 128 个核参数 + 32 个 γ 参数 = 160 个可学习参数；另 32 个 running_e 缓冲量（更新次数另计）。部署仍保存72个完整核系数，其中64个独立核自由度。四尺度总640个训练参数，部署288个完整存储系数；块级训练/完整部署存储比 2.22，按独立自由度 2.5。Plain-RMS 每尺度64+8=72，部署同一72。E 族对应参数量一致。

不要用 `sum(p.numel() for p in model.parameters())` 把部署 buffer 漏掉。分别列可学习参数、总 Parameter、折叠核 buffer、非权重运行统计、state_dict 字节及部署总模型存储。

### 5.5 E-RMS 和 FrozenRMS 的公平对应

- E-Rep-RMS：`u_b=Conv(X_E,K_b)`，同样计算 `||u_b||²` 以及当前 batch α，最终 `Y_E=X_E+Σα_bu_b`。不引入 Lorentz Lift。
- H-Plain-RMS：只有主支，但具有完全相同的能量调节方式。必要对照，用于判定收益是单个更新的能量控制还是分支独立统计。
- H-Rep-FrozenRMS：从预定固定 `e_ref` 计算 α，训练时不再依赖输入能量，γ 仍可学习。主方案零核起点时 e_ref=0，α=γ，动态组初值也为1；这组验证额外静态增益参数化的作用。若非零初始核，则所有组匹配有效初始输出，e_ref 可由相同 train 校准批估计并记录。不得使用已训练的动态组最佳权重初始化冻结组而仍称从头公平比较。
- Static-Rep：无 γ、无统计，标准分支和；用来区别额外静态 γ 与动态能量调节。

在相同冻结部署函数族下，动态组、冻结组及 Plain 都可表示任意有符号零和核。γ 和 α 正值不会限制原始有符号核的符号；若 gamma 实际饱和、趋零，需报告而非假设具有表达优势。

### 5.6 参考代码骨架

```python
# per-branch u: [B,G,d,H,W], raw_gamma: [G], running_e: [G]
def branch_alpha(u, raw_gamma, running_e, training, dynamic, tau=1.0, m=0.1):
    gamma = F.softplus(raw_gamma)
    if training and dynamic:
        e = u.square().sum(dim=2).mean(dim=(0, 2, 3))
        alpha = gamma / (1 + e / tau**2).sqrt()  # e participates in autograd
        with torch.no_grad():
            running_e.lerp_(e.detach(), m)
    else:
        alpha = gamma / (1 + running_e / tau**2).sqrt()
    return alpha.view(1, -1, 1, 1, 1)

# training: each branch has its own effective geometry energy
u = sum(alpha_b * u_b for alpha_b, u_b in branches)
Y = inverse_boost(X, lift_grouped(u))
# eval/deploy: fold alpha_bar into each embedded kernel, sum, then one local update
```

代码中要明确 dynamic=False 的 running_e 是固定参考统计，不被更新；eval 不修改任何 running buffer。不要在每步 forward 中使用 `.item()` 或 `float(tensor)` 强制 GPU 同步，仅以定频 detach 诊断记录。

### 5.7 观察指标与可证伪假设

按尺度/分支记录：e_current 与 running_e、α、γ、u 范数的 p50/p90/p99、有效核更新、分支梯度、任务梯度、跨分支位移余弦相似度、最终 u 与各分支 u 的相对幅值；同时记录弱变化召回、边界 F1、困难背景误检率。

- 若动态 RMS 优于静态 Rep 但与 FrozenRMS 相同，不能归因于动态统计。
- 若动态 Rep 与 Plain-RMS 相同，不能归因于多分支独立能量。
- 若 H/E RMS 均改善，则可能主要是通用优化机制；双曲贡献另通过匹配 H/E 对照建立。
- 若 α 长期接近1、各分支能量几乎相同或 γ 补偿全部能量调节，则不能宣称其在实际训练中发挥了预期机制。
- 若 RMS 压低弱变化召回而仅降低误检，应从 Precision/Recall 权衡判断，不能只报告某一个改善指标。

---

## 6. 几何 DC 分支：条件性独立研究

### 6.1 数学定义

普通欧氏有符号卷积增加自由中心项可以调节常量场；但在 LGR 中 `P_X(k0 X)=0`，直接添加中心卷积权重不能产生局部位移。

使用固定参考点 O=(1,0,...,0) 的环境向量作为独立径向分支：

$$ V=P_X\left(\operatorname{Conv}(X,K)+bO\right),\qquad Y=R_X(V). $$

`P_X(O)=O−t_X X`；原点局部参考系中 `boostSpatial(X,O)=−z_X`，故可以高效实现 `u=boostSpatial(X,Conv(X,K))−b z_X`。b 是每组独立、有符号标量，初值0。正 b 的小更新沿指向原点的径向，负 b 沿离开原点的径向；大正 b 可能越过原点，不称为全局单调收缩。即使 X 常量场，只要 z_X≠0 且 b≠0，就能产生位移。

始终通过合法回缩输出。固定 O 打破仅对输入施加公共 Boost 时的完整等变性；保留对固定原点的空间旋转等变性（标量 b），不要同时主张任意参考系无关和固定原点径向调节。

### 6.2 折叠与对照

若只新增一条静态 DC 参数 b，部署保存 b 及 K，不需要新的动态卷积路径。若未来将 DC 分散到多个分支并使用相同冻结 α，则 `b_deploy=Σα_b b_b`；本轮不默认将 DC 放入 RMS 能量统计，避免同时改变两个机制。

欧氏对应以原点为参考：`Y_E=X_E+Conv(X_E,K)−b X_E`，匹配径向调节与自由度。另可比较普通自由 DC 卷积作为外部效率基线，而不是将它当作严格相同几何函数族。

实验先比较 H-Plain 与 H-Plain-DC，E-Plain 与 E-Plain-DC。若在两库验证集有价值，再在选定 Rep 或 RMS 上增加同样的 DC，并重新比较具有同一 DC 的 H-Plain；不允许用 H-Rep-DC 对 H-Plain-noDC 直接归因于多分支。

报告恒定场、径向位移、噪声与半径漂移。若 DC 增大半径但不提高真实任务结果，舍弃；若改变有效表达但对静态单分支同样有用，归因于 DC，不归因于重参数化。

---

## 7. 最小必要仿真与数值验收（R1–R6 / T1–T3）

建议目录：`models_RepH/Simulation/LGR_HyperTAR_v2/`。核心训练实现直接导入 `models_RepH/Code/` 的真实生产模块，避免独立仿真代码正确、整网另写一套错误实现。允许一个 FP64 独立 NumPy/MATLAB 参考，不需重做大规模 MATLAB 网格。

### 7.1 强制验收矩阵

| ID | 检查 | 必须通过的条件 |
|---|---|---|
| R1 | 拓扑/参数 | ID=0核参数；Plain=64/尺度；Rep=128/尺度；RMS账本准确；E 无多余 Lift |
| R2 | 核索引 | impulse test 验证所有八个 offset；方向分支正确居中；各支零和；非零随机核折叠 |
| R3 | 数据划分 | train/val 互斥；P1 不读取 test 列表和影像、不输出 TEST 区块；val-only 与实际语义一致 |
| R4 | H-TAR/E-TAR v2 | A/B 交换、相同输入、逐组逐位置 gate、eval batch 独立、真实前向/反向 |
| R5 | RMS | 当前 batch 能量参与训练与梯度；eval 统计固定；动态/冻结区别；非零训练参数折叠 |
| R6 | DC/几何数值 | 回缩合法、恒定场、有/无 DC 行为、径向方向、压力档 FP32；DC 若不启用可独立验收不阻断主线 |

每个检查失败抛异常或返回非零 exit code。总测试脚本不得只检查打印字符串。保留实际错误和失败运行，不通过调宽门槛实现虚假 ALL PASS。

### 7.2 T1：数学与前向/反向检查

使用随机种子0、11、2333；B=1/2/4，G=1/2/8，d=8，H/W=1、8、16及非方形 7×11。普通半径与压力半径分别构造（例如 rho=0、0.1、0.5、1、2；3、4 为压力档），分别测试近重合输入、同输入、不同方向、强变化、边界 replicate、非连续 tensor。半径与空间模长分别记录。

- 中点等距离、切向正交、`||v||=sinh(d/2)`、回缩位移半径、q=1/t>0。H-TAR v2 在同输入和交换时均严格满足设计性质。
- 局部参考 LGR 在无 DC 情况下对公共 Lorentz Boost 等变；使用合法 Boost，不用一般正交矩阵冒充。DC 是预期打破公共 Boost 等变的负控制。
- 恒定特征场：无 DC 的 LGR 为恒等；DC 且 X≠O 时有径向更新。错误核位或 padding 的负控制由 impulse test 捕获。
- 使用 `torch.autograd.gradcheck`（FP64、非退化小输入）及有限差分验证 lift、gate、LGR、RMS、DC 真实调用路径。abs 在0不可微，gradcheck 使用非零分量；单独验证 v=0 的实际反向有限，不要求不可微点数值导数匹配。
- 训练 RMS 梯度检查时冻结 EMA 更新或用纯函数实现，防止状态改变导致有限差分不一致；检查 e 未被错误 detach。构造非零不同分支核与高低能量 batch，验证实际 α 发生改变。
- FP64 普通半径逐算子相对/绝对误差目标 1e−10 以内（简单代数期望接近1e−12）；FP32 严格折叠目标 ≤2e−4。对高幅值输入同时报告相对误差，不将压力档失败隐藏；实际训练若进入失败区域，应限制并验证安全输入范围或修复实现。
- 梯度、损失、输出有限；零核初始化时 γ 梯度可能为0，因为它乘0位移，这不是必然死支。检查若干非零核更新后 γ 是否获得梯度。

### 7.3 T2：有效核优化匹配（小规模学习实验）

只需一个小型可控的教师核恢复任务，固定 teacher k* 和共享初始有效核；H/E 分别生成自己教师，只比较族内轨迹。推荐5配对种子2333–2337、100–300步、FP64 小尺寸 batch，Adam 与 SGD 各做一个代表性检查。优化器不使用 decay、clip、动态统计。

比较 Plain、Rep、Rep-MatchedStep。验证相同输入上的初始输出、第一次更新、前若干步 k 轨迹、损失及最终 k 误差。若 MatchedStep 与 Plain 不符，先检查位置重叠、梯度、优化器与初始动量，不继续把差异解释为几何收益。

补充一个真实 train 小批量的任务梯度/更新比较（骨干、head 同权重），观察不同参数化是否导致有效步长偏大。用任务梯度而非只用几何回归损失。

### 7.4 T3：动态 RMS 行为与快速学习对照

小型 16×16 真实或合成结构恢复/变化实验，使用共享头与同一训练/验证数据，非负变化强度、不同方向（若变化方向随机，预测头必须能够识别对称/二次统计量；不使用方向固定的线性头作为唯一检验）。约200–400步，3配对种子即可作为 smoke；不再做几十种合成参数扫描。

最小组：H-Plain、H-Rep、H-Rep-MatchedStep、H-Rep-RMS、H-Rep-FrozenRMS、H-Plain-RMS，另 E-Rep-RMS 对照。记录任务损失、实际 α、核更新及梯度；train/val 独立；不需要另占测试集做决策。通过标准以学习可行、有限梯度、正确实现、部署等价为主，不以合成 AP 某个绝对值阻断真实数据训练。

### 7.5 S5 遗留问题的快速复核

如果原缓存和脚本可取回，核实 Run7 CTRL checkpoint 的实际 encoder 权重是否完整加载（missing/unexpected key 清单），样本名及 A/B/label 一致，RGB/ImageNet 预处理，标签 `gray>=128` 后按面积生成站点 coverage。修复 LEVIR 标签异常。按尺度统计类别数量，空图/全正图分别处理；AP 与 AUROC 用 sklearn 独立核对，正负样本数、并列分数、micro/macro 分开。对照当前 CALE 结果时确认采样、尺度、head 及 AP 口径一致。

缓存只用于诊断，不将探针权重用于正式训练。若旧 S5 的 test 数据已被访问，只保留其历史诊断，不据此修改阈值或挑选结构；本轮设计与选模使用 train/val。没有可复现脚本时标记缺失，不重造旧结果。P1 不因 S5 旧缓存尚未完整修复而无限等待，但整网训练的数据加载必须独立通过 R3。

---

## 8. `models_RepH/Code/` 文件级改造任务书

### 8.1 变更范围

| 文件 | 修改内容 |
|---|---|
| `model/layers/lgr_geometry.py` | 修复中心核索引；拆分 Plain/Rep/Deploy；H/E 独立前向；真实动态 RMS、固定统计、DC；稳定几何和批量卷积 |
| `model/str_hyper_tar.py` | PixelGroupGate、H-TAR v2、E-TAR v2、ID/Plain/Rep 显式分派；四尺度中保持完整双曲点直到 DCR 交接 |
| `model/casa_net.py` | 显式 arm→(几何,TAR,local,RMS,DC) 配置；legacy 保持旧实现；保护 `module=none` 等非法组合；部署和诊断接口 |
| `train_CASA.py` | 修复 val-only 语义、选择集、指标区块、manifest；优化器 MatchedStep 分组与调度；部署统计与 strict FP32 检查 |
| `profile_CASA.py` 等实际效率入口 | 统计 folded 模型及真实 kernel/几何算子耗时；核 buffer 计数 |
| `tests/test_lgr_geometry.py` | 原有测试保留并新增真实参数拓扑、索引、梯度、合法性、RMS、DC |
| `tests/test_lgr_deploy.py` | eval→deploy、训练后非零参数、FP32、state_dict 重载、四尺度输出、重复转换安全 |
| `tests/test_hyper_tar.py` | 对称性、同输入、batch 独立、逐点 gate、真实任务梯度 |
| 新增 `tests/test_reph_protocol.py` | split 不泄漏、P1 不访问 test/不产生 TEST 块、arm 真正分派、日志/manifest 口径 |
| 新增 `Simulation/LGR_HyperTAR_v2/` | T1–T3、原始 CSV、必要图表、运行说明 |

历史实现不覆盖；可在同文件保留旧符号/独立历史提交，但避免通过无用开关维护大量旧路径。若旧 checkpoint 与 v2 模型结构不兼容，不做 silent partial load；本轮从预训练重新训练。

### 8.2 清晰的 arm 设计

以下为建议新增 CLI 名称，实际实现后更新 choices 和 README；旧 CLI 不可静默改成语义不同的新组。建议通过一个小型显式配置表分派，而不是用 `startswith`/`endswith` 连续猜测语义。

| 实验 arm | TAR | local | 统计 |
|---|---|---|---|
| `legacy` + `--tar-variant cg` | 原 CG-TAR | 原 Rep | 原有 BN |
| `e-tar-v2-id` | E-TAR v2 | 真 ID | 无 |
| `h-tar-v2-id` | H-TAR v2 | 真 ID | 无 |
| `e-lgr-v2-plain` | E-TAR v2 | 单核 | 无 |
| `h-lgr-v2-plain` | H-TAR v2 | 单核 | 无 |
| `e-lgr-v2-rep` | E-TAR v2 | 四支 | 无 |
| `h-lgr-v2-rep` | H-TAR v2 | 四支 | 无 |
| `h-lgr-v2-matchedstep` | H-TAR v2 | 四支 | 无；核 LR×0.5 |
| `e-lgr-v2-matchedstep` | E-TAR v2 | 四支 | 同上（诊断/条件性训练） |
| `h-lgr-v2-plain-rms` | H-TAR v2 | 单核 | 当前几何能量 |
| `h-lgr-v2-rep-rms` | H-TAR v2 | 四支 | 当前几何能量 |
| `h-lgr-v2-frozen-rms` | H-TAR v2 | 四支 | 固定 e_ref |
| `e-lgr-v2-rep-rms` | E-TAR v2 | 四支 | 当前欧氏能量 |
| `h-lgr-v2-plain-dc` / `e-lgr-v2-plain-dc` | 对应 v2 | 单核+DC | 无（条件性） |

新组全部使用 `--module none --decoder-variant reparam --reparam-mode reparam`；最后一项只控制原 DCR 等旧模块，不让 lrep_expand 意外混入。对新 TAR 不允许 `--edge-weight`、`--detail-head` 或 HRA 作为本轮默认变量。若 `module=none` 下原 AuxiliaryContext 仍包含训练期 guide 路径，应核实其实际输入、损失权重与部署行为，在所有组统一保持相同或同时移除，并在 manifest 记录。不能只依据 module 名称假定无辅助监督。

原 CTRL 使用实际 CLI `--reph-arm legacy --tar-variant cg`，不是不存在的 `legacy-cg`。保留原 CG-TAR 的拓扑及 DCR 作为外部基线；与新 TAR 存在参数容量差异，必须注明，它不是严格同函数族对照。

### 8.3 真正的 deploy 转换

- 只允许 `model.eval()` 后转换；深拷贝原 model 用于对比。转换前后使用相同输入、设备、dtype、关闭 TF32。
- LGR Plain 和 Rep 均生成实际折叠核；RMS 使用冻结统计。以 FP64 计算折叠核，再转换至目标设备/dtype。
- 创建独立 LGRDeploy/ELGRDeploy，不再引用旧 `noncenter`、`log_gamma`、`running_e`，删除训练分支；ID 不折叠，仍为 ID。
- 真实模型部署 flag 必须可重建；保存 deploy-only state_dict 与结构配置，重新实例化 deploy 形态并 strict load；不能只证明同一对象上的两条公式一致。
- 转换重复调用应无副作用或明确拒绝。保持旧 DCR 的部署折叠行为。校验设备 dtype，尤其不要创建 CPU kernel 后忘记移到 GPU。
- `predict()`、四级 `forward()` 及 return_aux 契约不破坏；去除仅训练期辅助 head 后不影响部署输出。`diagnostics()` 合并 TAR/LGR 的实际记录，不能只返回旧 context 的空字典。

### 8.4 修复训练集泄漏的具体流程

不要仅修改 `train_loader`，而保留 `test_loader = val_loader` 和 TEST 日志。

```python
train_loader = make_loader(root, 'train', batch_size, workers)
val_loader = make_loader(root, 'val', batch_size, workers)
select_loader = val_loader
if args.val_only:
    test_loader = None
else:
    # 本轮强制 --selection-split val
    test_loader = make_loader(root, 'test', batch_size, workers)
```

P1 只运行 train/val。所有最终评估、per-image 记录、operating-point、generator 及 manifest 逻辑必须显式区分 `test_loader is None`，不能继续访问 test list。推荐将 loader 和最终评价拆成清晰函数，避免在多个分支维护重复代码。

P1 输出独立 `=== VAL PROBE RESULTS === ... === END VAL PROBE RESULTS ===`、`val_probe_result.json`、`deploy_check.json`、best checkpoint。`independent_test=false/not_run`、`test_evaluated=false`，`selection_split=val`，不输出正式 `TEST RESULTS`。train/val 互斥并不代表 test 已评价。

P2 使用独立 test，仅在固定结构与协议、训练结束并恢复 val best 后进行正式评价。`--selection-split val` 强制显式传入，拒绝 test 选模的旧默认值。P1 阈值固定0.5；若保留 val 阈值校准，仅作为诊断，不用于正式主指标。

### 8.5 初始化与优化器

- 所有 arm 以同一份 `mobilenet_v2-b0353104.pth` 初始化骨干，严格核实加载状态；每个 run 重新初始化，不加载 P1 或旧 Run 权重。
- E/H 新 TAR 共享投影、gate、DCR 和预测头的初始参数按种子精确匹配。不要仅设相同全局 seed 后因分支构造顺序不同而误称匹配；用 `fork_rng` 或显式复制公共初始权重，保证随机增强和 batch 顺序独立于模型构造 RNG。
- Plain/Rep 同有效初始核。初始 γ=1，DC=0。保留真实任务梯度，不叠加全部零初始化的门控残差。
- 使用本分支 `train_CASA.py` 的实际 GradMultAdam/Adam 路径与默认 betas(0.9,0.99)、eps=1e−8、base lr=5e−4；现有 decay、poly 与 warmup 以实际代码为准。不要把主线 `stage_modules` 无 decay 规则直接套到此分支。新 LGR 核参数在 Plain/StaticRep/MatchedStep/RMS 中统一设 decay=0（为隔离重复参数及能量调节，属于本轮明确协议选择）；其余 γ、gate、DC 的 decay 规则预先固定，建议新几何标量不 decay，其余公共投影/网络按原协议。
- MatchedStep 仅 LGR 核参数 `lr_scale=0.5`；其他参数 base LR 相同。调度器对组的 `lr_scale` 乘法与 warmup 均需通过测试，禁止只设 optimizer 初始 lr 而后被调度器覆盖。
- 严格 FP32 端到端 smoke 通过后再考虑 AMP；首轮正式对照共同精度设置。若需降 batch 或改变 LR，应重跑同轮对照，不能单独为 H 组改协议后直接比较。

---

## 9. 真实服务器训练方案（仅 LEVIR / SYSU）

### 9.1 共同协议与数据

| 项目 | 本轮规定 |
|---|---|
| 数据 | LEVIR-CD-256、SYSU-CD-256；默认 `list/train.txt`、`list/val.txt`、`list/test.txt` |
| 输入 | 256×256，RGB 双时相；ImageNet 归一化（核实实际数据入口） |
| 标签 | gray≥128 转为0/1；A/B/label 同步几何变换 |
| 数据增强 | 沿用对应 RepH 训练代码中的 resize、crop、翻转、时相交换等共同协议 |
| batch | 32；若实测显存不够，统一降 batch 并重新建立匹配训练预算 |
| optimizer | 对应 RepH 的 Adam/GradMultAdam 路径，基础 lr=5e−4、betas=(0.9,0.99)、eps=1e−8；新核 decay 规则见8.5 |
| scheduler | 沿用代码中的 poly 与首 epoch warmup，记录实际实现，不把首 epoch 截断的 warmup 描述为跨 epoch 固定200步 |
| loss | 四级 BCE+Dice 等权求和；共同的辅助监督若实际存在，固定其口径，不新增 loss |
| 选模 | 每 epoch 在独立 val 上固定 prob>0.5 的 F1 选 best，平分处理一致 |
| P1 | seed2333，目标8K步，train/val，test 完全不访问 |
| P2 | seed2333、2334、2335（至少3个配对种子），目标40K，独立 val 选模、test 最终评价 |
| precision | 首选 FP32，实际训练 TF32/AMP 开关写入 manifest；严格折叠检查关闭 TF32 |
| backbone | 同一份 MobileNetV2 预训练重新初始化，端到端联合训练 |

当前服务器环境说明中 LEVIR train=7120、SYSU train=12000，最终以实际列表和 loader 为准。若 batch32 且 `drop_last=True`，每 epoch 分别222/375步，向上取整到完整 epoch：8K 对应 8214/8250步（37/22 epoch），40K 对应 40182/40125步（181/107 epoch）。如果实际 loader 长度不同，按 `ceil(target/len(train_loader))*len(train_loader)` 重新计算并记录，不能手工填入预计步数。P1/P2 不是连续训练阶段；正式 P2 从预训练重新开始，保证相同完整40K轨迹。

### 9.2 P1-A：先确定 TAR 质量与单分支几何更新

共5臂×2数据集×1种子=10个真实训练任务。完成 R1–R6、T1–T3 的正确性检查和真实 batch smoke 后启动。建议 LEVIR 优先，SYSU 随后；两卡可跨库并行。

| Arm | 时相融合 | 局部空间算子 | 主要目的 |
|---|---|---|---|
| CTRL | 原 CG-TAR | 原欧氏 Rep | 真实工程基准 |
| E-TAR-v2-ID | 对称内容+差异欧氏融合 | 真 ID | v2 欧氏基础 |
| H-TAR-v2-ID | 对称内容+几何差异双曲融合 | 真 ID | 验证时相几何 |
| E-LGR-P | E-TAR v2 | 欧氏单核 | 验证局部有符号更新 |
| H-LGR-P | H-TAR v2 | 双曲单核 | 验证局部几何更新 |

配对比较（每个数据集分别计算 F1 pp、IoU pp、AP pp）：

- H-TAR-ID − E-TAR-ID：在同样的拓扑容量和 readout 预算下比较时相融合几何。
- H-LGR-P − H-TAR-ID：验证 H-TAR 上的单核局部更新是否有价值。
- E-LGR-P − E-TAR-ID：欧氏局部更新控制。
- H-LGR-P − E-LGR-P：时相融合和局部算子的整体几何差异；两者同时不同，不能把差值单独归因于 LGR。
- 新组 − CTRL：工程竞争力对照，不是同函数族消融。

预定研究门槛（是决策参考，不是统计显著性）：在 val 上 H-LGR-P 若至少一库达到相应 E-LGR-P 的 −0.3pp 非劣带、另一库无明显持续退化（建议不超过 −0.5pp），或者相对 H-TAR-ID 有明确局部更新改善，则继续完整 P1-B。若明显落后但数值、任务梯度和训练曲线正常，仍保留一个 H-Rep-RMS 的短训救援对照，以直接验证本轮目标；不因为单分支弱就完全否定训练期动态机制。若模型无法正常学习、出现几何非法或数据问题，则修复后再统一重跑相关臂。

P1-A 若 H-TAR-ID 显著低于 E-TAR-ID，优先进行 §3.5 的 M-only/D-only 诊断、检查输入半径和有符号方向丢失。不能直接把 H-LGR 训练不佳归咎于多分支。

### 9.3 P1-B：重参数化与动态几何 RMS 的核心实验

复用 P1-A 已完成且完全匹配协议的 H-LGR-P、E-LGR-P；其他组从预训练重新训练。主要新增7臂×2库=14任务（包括静态 E-Rep 与单支 H-RMS 两个必要控制）。如资源受限分批按下面优先级执行，不可把未运行组记成已验证。

| 顺序 | Arm | 比较对象 | 作用 |
|---|---|---|---|
| 1 | H-LGR-Rep | H-LGR-P | 静态多分支训练收益 |
| 1 | H-LGR-Rep-MatchedStep | H-LGR-P / H-LGR-Rep | 有效步长匹配 |
| 1 | H-LGR-Rep-RMS | H-LGR-Rep / H-LGR-P | 动态能量调节候选 |
| 2 | H-LGR-Rep-FrozenRMS | H-LGR-Rep-RMS | 排除固定增益/静态参数化 |
| 2 | H-LGR-Plain-RMS | H-LGR-Rep-RMS / H-LGR-P | 排除单支能量调节的贡献 |
| 2 | E-LGR-Rep | E-LGR-P | 普通重叠多分支对照 |
| 2 | E-LGR-Rep-RMS | E-LGR-Rep / H-LGR-Rep-RMS | 同类统计的欧氏对照 |

E-LGR-Rep-MatchedStep 在 T2 必做；P1 只有当 H/E 静态优化对比需要进一步解释时才加入真实训练（额外2任务）。

固定主对照量：

```text
ΔH_rep     = F1(H-Rep) − F1(H-Plain)
ΔE_rep     = F1(E-Rep) − F1(E-Plain)
Δinteraction = ΔH_rep − ΔE_rep
ΔH_step    = F1(H-Rep-MatchedStep) − F1(H-Rep)
ΔH_rms     = F1(H-Rep-RMS) − F1(H-Rep)
ΔH_dynamic = F1(H-Rep-RMS) − F1(H-Rep-FrozenRMS)
ΔH_multi   = F1(H-Rep-RMS) − F1(H-Plain-RMS)
ΔH_final   = F1(H-Rep-RMS) − F1(H-Plain)
ΔE_rms     = F1(E-Rep-RMS) − F1(E-Rep)
```

`H-Rep-RMS > H-Plain` 仅证明整个 RMS 多分支训练方案可能有收益；要证明分支独立统计的贡献还需要 ΔH_dynamic、ΔH_multi。要区分通用 RMS 与双曲特有价值，还需要 E 对照以及独立时相/局部几何诊断。

预定 P1 候选门槛：以 val F1 为主，AP、IoU、Precision/Recall 与弱变化/边缘诊断为辅。期望 ΔH_final 至少在一库达到 +0.3pp，并且另一库不劣于 −0.3pp；动态 RMS 与冻结/单支 RMS 也应呈现合理正向机制证据。单种子短训只能作筛选，不能称稳定提升。若两库均在±0.3pp 内，先查曲线与梯度，必要时用第二共同种子验证候选和 H-Plain，而非无止境加组件。

### 9.4 P1-C：条件性补充，不与主实验混在一起

1. DC：只有当 LGR 原有核在常量内容、弱区域或整体响应调节上出现可归因瓶颈时，执行 H-Plain-DC、E-Plain-DC（共4任务），与无 DC 的单支比较。若成立，再在选定 H-Rep(-RMS) 上加入 DC，并用同 DC 的 Plain 比较。
2. 交叉几何：H/E 比较混合了 TAR 与 LGR 时，可在某个 val 诊断最明显的库上做 `E-TAR-v2 → Lift → H-LGR → spatial_readout` 和 `H-TAR-v2 → spatial_readout → E-LGR`。使用相同 W/读出和 head，明确桥接会改变坐标表示。它们用于定位哪一段几何有用，不是主方法必加组件。
3. 尺度：四级全部启用为主方案，先记录各层梯度/能量/成本；若 S1 造成过高显存或噪声放大，仅在 train/val 上预先确定一套精简放置（例如只在 S2–S4），然后重跑对应 Plain/Rep/ID。不得在 test 上挑选最有利的插入尺度。

### 9.5 P2：40K 正式确认（至少三个配对种子）

P1 筛选结束，先冻结结构和主比较，不根据 P2 test 调参。建议最低正式矩阵：

- CTRL（原 CG-TAR，外部工程基准）。
- H-TAR-v2-ID（确认无局部更新时的基础）。
- H-LGR-Plain（同部署函数族直接训练）。
- H-LGR-最终候选（Rep、MatchedStep 或 RMS；从 P1 的预定决策选择，不把多个组的 test 最优值当成一个方法）。
- E-LGR-对应候选（例如 E-Rep-RMS 或 E-Rep，对应 H 候选的机制）。

5臂×2库×3种子=30个40K任务。若候选为动态 RMS，要主张动态机制本身的正式收益，应追加 H-Rep、H-Plain-RMS、H-FrozenRMS 的关键对照（按需要分阶段追加，而不是省略后仍下结论）；若用完整几何×参数化交互结论，则 E-Plain 也须正式训练。优先先做匹配的 H-Plain / H-候选两库三种子，确认核心目标，再完善外部对照。种子不足或附加组未跑时明确结论边界。

正式指标只取每个 `train_log.txt` 最后一个完整 `=== TEST RESULTS ===` 到 `=== END TEST RESULTS ===` 区块，并核对 manifest、最终 `result.json`、独立 test 标记、选模依据与 `deploy_check.json`。失败或中断的任务不从 checkpoint 名字补指标，不将 P1 VAL 区块汇入正式表。

### 9.6 评价与统计

- 主指标：F1、IoU；同时完整记录 Recall、Precision、OA、Kappa，单位%或0–1明确统一。预测阈值 `prob>0.5`。
- 诊断指标：全像素 micro AP、AUROC、边界 F1（统一边界宽度）、小变化对象召回（面积分箱固定）、困难背景误检、按图像成对差值。若使用空图，单独记录 FP 指标；不把无正样本 AP=0 混入 positive-image macro AP。全正图 AP 可定义1，AUROC 无负样本则不适用。
- 同种子差值优先；报告逐种子、均值、标准差及适当区间。三个种子只能提供初步稳定性证据，不夸大统计显著性。可用图像级 bootstrap 作条件于该模型的补充，不替代多种子方差；不把像素视为独立重复样本。
- P1 门槛是候选筛选参考；P2 预先固定最终有效提升判断：H-候选相对同部署 H-Plain 的配对均值正向，期望至少 +0.3pp 且跨种子方向一致，另一库至少非劣（−0.3pp 参考带），同时报告是否达到所设门槛。若不足，不修改阈值、挑种子或更换指标来宣称成功。
- 双曲与欧氏的最终绝对差值、重参数化差值及部署效率分开报告。双曲多分支可具有独立价值，即使其增幅不大于欧氏增幅；但要宣称“双曲几何本身更有效”需匹配的几何对照支持。

---

## 10. 服务器执行、资源管理与产物规范

### 10.1 环境及路径

本地项目：`F:\Code_Repositories_2\CursorCode\CASA-CD`。

RSML-3：`/home/yqwang/projects/CASA-CD`，环境 `casacd`，2×RTX5090（每卡32GB）；实时 GPU、驱动和依赖以服务器实际状态、`.codex/SERVER.md` 与本轮 `run_one.sh` 为准。数据 `/share_datasets/CD/{LEVIR-CD-256,SYSU-CD-256}`。

预训练：`pretrained_weight/mobilenet_v2-b0353104.pth`（需确认存在且可严格加载）。

本轮建议命名 `CASA-RepH/Run2_HTARv2_LGRRMS`，这是新任务书提出的目录名，并非仓库已存在的 run；执行前与现有命名规范核对，选定后统一，不覆盖旧 Run。

- 脚本：`train_scripts/CASA-RepH/Run2_HTARv2_LGRRMS/`。
- 本地结果：`outputs/CASA-RepH/Run2_HTARv2_LGRRMS/`。
- 服务器日志：`/home/yqwang/outputs/CASA-CD/CASA-RepH/Run2_HTARv2_LGRRMS/`。
- checkpoint：`/share_datasets/yqwang/checkpoints/CASA-CD/CASA-RepH/Run2_HTARv2_LGRRMS/`。
- `P1A/P1B/P1C/P2` 分阶段目录，下按 arm/dataset/seed 划分；分析放相应 analysis 子目录。

### 10.2 开始前的检查

1. 读取 `AGENTS.md`、`.codex/STATE.md`、`.codex/SERVER.md` 与当前服务器实际运行状态；通过 `.codex/status.py` 或 `.codex/ssh.py`，连接信息仅从 `.vscode/sftp.json` 读取，不展示凭据。
2. 查运行中的训练进程、pipeline_status.json、GPU物理号、显存和外部任务；上轮记录的 GPU 占用不是当前状态。不得停止无关任务，不覆盖活动源码。
3. 将本轮代码冻结为独立实际运行副本，记录 `source_code.tar.gz`、manifest、配置与源码对应关系。实际训练实现以这份冻结代码为准，而非后续工作目录。
4. 在目标服务器执行单元测试和真实 batch smoke。用 batch32 的前向、反向、optimizer.step，短训若干步观察显存峰值、半径和分支梯度、loss；同一输入训练后折叠。验证通过才进入队列。
5. 当前用户已在上一轮讨论中表示接受服务器训练；本任务书不代表已经启动。执行者仍须在实际运行前确认明确的本轮训练授权和实时资源；若任务不可排入，记录阻塞，不擅自占用外部任务。

### 10.3 运行脚本模板

以下仅为修复后 CLI 的示例，不能直接在旧 `0fbf9c3` 源码执行。实际 `run_one.sh` 应由 pipeline 传入 dataset/arm/seed/stage/物理GPU等，不硬编码重复的运行路径。

```bash
# 示例：P1A H-TAR-v2-ID，实际环境激活以 .codex/SERVER.md 为准
# CUDA_VISIBLE_DEVICES=<physical_gpu> 由调度器绑定
python -u train_CASA.py \
  --dataset-root /share_datasets/CD/LEVIR-CD-256 \
  --pretrained /home/yqwang/projects/CASA-CD/pretrained_weight/mobilenet_v2-b0353104.pth \
  --output-dir "$RUN_OUT/P1A/H-TAR-v2-ID/LEVIR-CD-256/seed2333" \
  --checkpoint-dir "$RUN_CKPT/P1A/H-TAR-v2-ID/LEVIR-CD-256/seed2333" \
  --module none --reph-arm h-tar-v2-id \
  --decoder-variant reparam --reparam-mode reparam \
  --selection-split val --val-only \
  --max-steps 8000 --batch-size 32 --seed 2333 --device cuda:0
```

CTRL 对应 `--reph-arm legacy --tar-variant cg`。P2 移除 `--val-only` 并使用 `--max-steps 40000`，明确 `--selection-split val`，其他共同协议按实际冻结脚本。不要把模板命令中的变量当作已经定义的服务器路径。

### 10.4 调度规则

- 该轮唯一调度器 `pipeline.py`，统一任务标识、placement 物理 GPU、状态和完成判断，避免多个 launcher 争抢任务。
- 默认 LEVIR→SYSU 优先；按实际显存峰值与安全余量决定是否同卡并行。先测，不能仅从参数量估算显存并塞满显卡。允许跨库补空位。
- P1A、P1B、P2 闸门依赖实际结果；不要将整个候选网格无条件启动。保留 CTRL 与关键配对组完整结果。
- 新失败保留日志、权重与现场状态，不擅自重启。精确续训须核对 optimizer、step、scheduler、RNG、数据顺序；缺失则注明不是严格同轨迹续训。
- 不用测试集结果自动选择下一组结构；P2 只有固定方案后的评价。

### 10.5 输出与版本管理

每 run 至少保存：`train_log.txt`、manifest、实际源码快照、best/last 权重、`deploy_check.json`、P1 `val_probe_result.json` 或 P2 正式 `result.json`、训练与验证曲线、分支与几何诊断、效率结果。阶段总表逐行记录每个 arm、dataset、seed，不覆盖历史单元格。

在项目已有 collector 的基础上更新只识别完整 TEST 区块的正式汇表；P1 单独表。冻结模型/指标 TXT 使用对应实际运行源码，current TXT 使用当前源码，不能混用。更新 `models_RepH/README.md`、对应 `Code/README.md`、研究结论及 `.codex/STATE.md`；Git 按项目规则只提交源码、文档、指标表、规定快照，不提交数据、权重、outputs 或凭据。是否提交/推送按执行者实际授权。

---

## 11. 整网效率和部署验收

### 11.1 复杂度账本

8组×9环境坐标的单次3×3聚合为 `8×9×9=648 MAC/空间站点`，E 为 `8×8×9=576`（不含 TAR 投影、Lift、Boost、回缩、DCR、head 及 padding/广播）。四级站点合计 `64²+32²+16²+8²=5440`，单张融合特征的 LGR 主卷积约3.525M MAC（H）或3.133M MAC（E）。这里聚合发生在时相融合之后，不能再按双时相乘2；TAR 的共享投影计算则分别作用于 A/B。

若训练使用真实尺寸 3×3、1×3、3×1 和对角支3×3，稠密卷积成本按实际执行核面积（9+3+3+9=24）计，不是16个非中心自由系数。若全部分支都以3×3实现，则按36计；即使某些 tap 恒为0，未使用专用稀疏实现时也不能从 MAC 中减掉。动态 RMS 还需要每支局部位移及归约统计，单纯系数比不等于训练成本比。

报告整个模型的 train/deploy 参数、独立核自由度、实际折叠核存储量、MAC 与 FLOPs 约定（若将1 MAC视为2 FLOPs须明确）。如果 THOP/fvcore 未覆盖双曲逐元素和几何归约，必须单独注明并补充解析估算或 profiler 统计，不报一个虚假完整 GFLOPs 数。

### 11.2 折叠正确性

在真实训练完成的 val-best 模型上执行（每个重要 arm/seed）：

- eval 展开 vs eval 折叠，严格 FP32，关闭 TF32，输入真实 val 图像，多于1个样本及不同 batch size。
- 四级预测概率与 logits（如契约允许）分别记录最大绝对差、相对误差、首级 prob>0.5 二值差异。沿用现有首级 `max_diff<=2e−4` 通过规则；同时报告四级差异并要求无异常。二值差异目标0；若仅阈值极近像素有翻转，明确数量、对应概率与原因，不隐藏。
- 比较单独 LGR、H-TAR 和整网，防止输出饱和掩盖局部错误。
- 在 deploy-only 重建模型上 strict load 并重复评价，确保部署路径不依赖原训练分支、统计量或 Python 闭包。
- 同一输入 batch A/B 对换与单样本/多样本 eval 测试。由于原 DCR 和 head 均仅接收对称 TAR 输出，整网 v2 组预期也应满足交换对称性（数值容差内）。CTRL 不强制结构对称；它作为诊断比较。

### 11.3 GPU 实测

在同一张 RTX5090、同一软件环境、相同 256×256 双时相输入和设备 dtype 下，对部署模型比较：

- batch=1 延迟，p50/p95、均值、标准差；batch=32 或适合共同显存上限的批量吞吐（image pairs/s）。
- 建议100次 warm-up、至少300次 timed iterations，CUDA events 与同步，排除数据加载；必要时另测端到端数据管线时间并标清。
- 统一模型 eval、inference_mode，独立重置峰值显存；记录 allocated/reserved、输入是否已在 GPU、TF32/AMP、cuDNN benchmark 等。
- 模块级 profiler：投影、H-TAR 几何、LGR 卷积/Boost/回缩、DCR。验证移除旧 batch-fold kernel 复制的实际价值。不要把 CPU 仿真速度当作 GPU 实测。
- 训练成本：每步时间、达到指定 val F1 的步数/墙钟、训练峰值显存与实际总时长（resume 分开注明）。

主要目标是精度、严格折叠与轻量推理的联合改善；部署参数更少不自动意味着更快。若 H 候选最终推理明显慢于同质量欧氏模型，分析成本位置后再决定是否值得进行内核融合或缩减尺度。

---

## 12. 决策矩阵：结果不好时如何定位，而非再次机械造新模块

| 实验观察 | 允许的结论 | 下一步 |
|---|---|---|
| H-TAR-ID 相对 E-TAR-ID 下滑，H/E local 差异小 | 瓶颈可能在时相表示 | 查中点内容、abs 丢失、gate 与输入半径；不先加 LGR 分支 |
| H-TAR-ID 与 E 接近，但 H-LGR-P 低于 ID | 当前几何空间更新可能过度平滑/外推 | 查逐尺度 u、弱变化/边缘与 DC；不要否定所有双曲表示 |
| StaticRep 下降、MatchedStep≈Plain | 证据支持重复参数有效步长解释 | 静态 Rep 不作为精度创新；研究动态 RMS |
| MatchedStep 仍显著不同 | 理论前提未满足或存在额外正则/数值差 | 查梯度历史、decay、LR 调度、随机初始化、实际核拓扑 |
| Rep-RMS 优于 Rep，但与 FrozenRMS 同 | 增益可能是静态增益参数化 | 不宣称动态几何统计有效，简化为可解释的控制 |
| Rep-RMS 优于 Plain，但与 Plain-RMS 同 | RMS 能量控制有益，多支统计未建立独立贡献 | 不能宣称多分支优势，优先最简单结构 |
| H/E RMS 都改善，幅度相近 | RMS 可能为通用优化机制 | 用真实最终精度与部署成本说明双曲表示的额外价值，避免过度归因 |
| DC 提升而 Rep 无收益 | 径向调节增加了函数族能力 | 将 DC 归因于表达，继续保持同 DC 的 Plain/Rep 对照 |
| 双曲全部阶段仍落后 | 当前具体几何表示/算子不适合当前配置 | 保留严格折叠理论；改动必须对应真实诊断，另立明确问题，不同时加 BN、注意力和解码器 |
| H-Rep-RMS 跨种子正向、动态/多支对照成立、部署等价 | 核心目标有初步证据 | 扩展正式对照，开展更充分部署测量 |
| 指标正向但延迟/显存高 | 精度机制可能成立，轻量目标未达 | 只在已成立结构上优化核实现或尺度放置，重新验证精度 |

本轮允许一个额外结构诊断（DC），不同时引入多种独立新方法。若未形成收益，首先检查失败是否为数值或表达问题；再讨论是否切换几何操作对象、位置或读取方式。目标可以坚持，但每种具体结构必须接受可证伪的实验判断。

### 12.1 H-DCR、HRA 的后续位置（本轮不执行）

若 H-TAR v2/LGR 核心成立，可另开一轮将输出完整双曲点直接交给双曲 DCR：非负环境插值后 Lorentz 归一化、多尺度几何融合、局部 LGR，再在预测头之前一次读出。插值/归一化与局部非线性之间不能任意折叠；先与保留欧氏 DCR 的相同前端配对比较。若恢复 HRA，应单独固定 TAR/LGR/DCR 并验证变化证据输入接口与检索聚合的几何含义。当前 v2 不实现这两项，避免把三个机制的收益混在一起。

---

## 13. 本轮最终交付清单及复核资料

### 13.1 交付物

- 修复后的 `models_RepH/Code/` 实际实现、清晰 arm 配置、全部相关测试及通过/失败日志。
- 数学与训练仿真原始 CSV、T1–T3 复现入口、有效核轨迹和 RMS 统计、S5 修复说明（若旧数据可取回）。
- 服务器 P1/P2 实验矩阵、实际运行源码、逐任务 manifest、val 探针与正式 test 分离、配对种子结果。
- 部署后的实际可重载模型形态、严格折叠数值验证、完整参数与复杂度账本及 GPU 实测延迟/显存。
- 本轮独立结论 Markdown，逐项回答：H-TAR 是否有用？LGR 单核是否有用？多分支是否独立有用？MatchedStep 是否解释原下降？动态 RMS 是否超过固定/单支？DC 若执行有无作用？双曲相对欧氏是否形成精度—成本优势？哪些尚未执行？

### 13.2 基准证据链接（固定提交，可直接核对）

本轮方案依据先前已经检查的 GitHub 提交 `0fbf9c3c097b2ebb0f6e9b04dd6553c07da9ff52`。以下链接固定到对应源码，而非随 main 更新而变化。

- [RepH 本轮原始结论](https://github.com/YuqiWang-code/CASA-CD/blob/0fbf9c3c097b2ebb0f6e9b04dd6553c07da9ff52/docs/temporary/RepH/RepH_结论.md)
- [上一轮完整研究设计 RepH_1.md](https://github.com/YuqiWang-code/CASA-CD/blob/0fbf9c3c097b2ebb0f6e9b04dd6553c07da9ff52/docs/temporary/RepH/RepH_1.md)
- [S4 汇总](https://github.com/YuqiWang-code/CASA-CD/blob/0fbf9c3c097b2ebb0f6e9b04dd6553c07da9ff52/models_RepH/Simulation/LGR_HyperTAR/results/s4_summary.txt)；[S4 原始 CSV](https://github.com/YuqiWang-code/CASA-CD/blob/0fbf9c3c097b2ebb0f6e9b04dd6553c07da9ff52/models_RepH/Simulation/LGR_HyperTAR/results/s4_rows.csv)
- [lgr_geometry.py](https://github.com/YuqiWang-code/CASA-CD/blob/0fbf9c3c097b2ebb0f6e9b04dd6553c07da9ff52/models_RepH/Code/model/layers/lgr_geometry.py)
- [str_hyper_tar.py](https://github.com/YuqiWang-code/CASA-CD/blob/0fbf9c3c097b2ebb0f6e9b04dd6553c07da9ff52/models_RepH/Code/model/str_hyper_tar.py)
- [casa_net.py](https://github.com/YuqiWang-code/CASA-CD/blob/0fbf9c3c097b2ebb0f6e9b04dd6553c07da9ff52/models_RepH/Code/model/casa_net.py)
- [train_CASA.py](https://github.com/YuqiWang-code/CASA-CD/blob/0fbf9c3c097b2ebb0f6e9b04dd6553c07da9ff52/models_RepH/Code/train_CASA.py)
- [几何测试](https://github.com/YuqiWang-code/CASA-CD/blob/0fbf9c3c097b2ebb0f6e9b04dd6553c07da9ff52/models_RepH/Code/tests/test_lgr_geometry.py)、[部署测试](https://github.com/YuqiWang-code/CASA-CD/blob/0fbf9c3c097b2ebb0f6e9b04dd6553c07da9ff52/models_RepH/Code/tests/test_lgr_deploy.py)、[TAR 测试](https://github.com/YuqiWang-code/CASA-CD/blob/0fbf9c3c097b2ebb0f6e9b04dd6553c07da9ff52/models_RepH/Code/tests/test_hyper_tar.py)
- 本项目已上传的服务器环境说明 `RSML-3_服务器环境与变化检测数据统一说明.md`（环境与数据布局参考；实时状态仍需核实）。

### 13.3 研究新颖性与当前边界

本轮主要研究组合是：保留内容的交换对称双曲时相融合、局部有符号 Lorentz 回缩、训练期分支几何能量调节及冻结统计下严格折叠。它与传统静态卷积线性求和不同之处需要通过上述数学及实验对照说明，但没有经过本轮专项新颖性查重，不称首创或 SOTA。此前文献调研与旧理论推导可从项目文献索引和 RepH_1.md 延续；本任务书未另外执行新的文献检索。

本文件属于研究设计与执行任务书：尚未修改仓库、执行新代码、验证新增 RMS/DC 实现或启动服务器训练。旧 S4 生成脚本及部分 S5 原始产物未包含在基准 GitHub 提交中，不能确认其所有细节。τ、EMA 动量、初始门控、短训筛选门槛、三配对种子与新 run 命名等是为使本轮可执行而明确提出的候选协议选择，均须在执行前冻结并记录。任何后续调整应根据 train/val 诊断和实际资源进行，不能依据 test 结果调整。

**本轮核心：不再重复证明“能折叠”；先把 H-TAR 的信息通路和实验可信性修复，再用真实数据检验 LGR 的多分支训练收益及动态几何 RMS 的独立贡献。**
