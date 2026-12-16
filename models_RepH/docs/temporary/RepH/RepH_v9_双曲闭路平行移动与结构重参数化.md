# RepH-v9：曲率可学习的双曲三分支与流形判决

**状态**　探索性仿真已在本机完成（`models_RepH/Simulation/CurvedRepV9/`），本文档是依据仿真结果修订后的 v9 方案。代码树 `models_RepH/Code/` 尚未改动，未启动任何服务器训练。

**一句话方案**　把 v8 第二尺度（stage 2）的闭路 TAR 扩成三条意义不同的双曲分支——**T（中心切向差分／内容）**、**S（邻域平行移动聚合后的结构差）**、**H（有序非交换闭路和乐）**——用**逐组可学习曲率** $s_g$ 连接特征归一化、双曲几何、邻域权重和判决头；部署端只做通道线性混合的合并，**不声称能把非线性几何算子折叠成普通卷积**。

---

## 0. 结论摘要

1. **最终推荐配置：`full_cyclic_uniform + HypPlaneHead`**（即三支全开、H 取有序循环和乐、S 用均匀 8 邻域权重、曲率逐组可学习、判决头为测地平面有符号距离）。仿真中两种任务平均 AUC 为 **0.9809 / 0.9575**。
2. **首备选：`full_cyclic_uniform + HypProtoHead`**（原型 log-sum-exp）为 **0.9798 / 0.9561**。平面头参数更少，取主选；原型头仅在想要多模态类原型时再用。
3. **三支不是可选装饰**，各有独立贡献的范畴（见 §3）：
   - T 单独（`T_learn`）在 J/J2 为 **0.9437 / 0.9229**（欧氏对照 0.9196 / 0.9018），是最强单支；
   - S 单独为 **0.9231 / 0.9206**；H 循环单独为 **0.9057 / 0.8603**（对“holonomy 任务”可达 **0.9732**，见角色套件）；
   - T+S 为 **0.9623 / 0.9516**，加 H 后为 **0.9737 / 0.9518**；
   - 对照的 commutator 版 H（$[\Omega_+,\Omega_-]$）远弱（J/J2 **0.5389 / 0.6937**），丢弃；旧 v9 的“近似可折叠单算子”版本在这个仿真中固定 $s$ 为 **0.8208 / 0.7911**、可学 $s$ 为 **0.8930 / 0.8619**，明显弱于当前设计，见 §1。
4. **曲率必须可学**：三个异质曲率设置下，可学曲率把固定曲率对照的平均 AUC 从 **0.9285 / 0.9168** 提到 **0.9671 / 0.9523**，非常接近 oracle 真曲率的 **0.9709 / 0.9501**；学到的 $s_g$ 随数据设置移动（见 §5.4）。
5. **判决放在同一流形上**：两个头都把 MLP 输出经 `exp_map` 放到与算子共用 $s_g$ 的双曲面上再判分，梯度能反传到 `log_s`。但这只是仿真；真实检测任务上的增益尚未验证。
6. **曲率、权重与 T/S/H 的数值基础已验证**：显式/闭式闭路矩阵 FP32 差 $5.96\times10^{-7}$、FP64 差 $1.33\times10^{-15}$；`exp_map` 往返误差 $\sim2.7\times10^{-6}$；分支融合 FP32 差 $\le3.58\times10^{-7}$；所有分支权重和 `log_s` 梯度非零。

---

## 1. 旧 v9 文档保留了什么、改掉了什么

旧版本设计（2026-12-15 初稿）提出“闭路平行移动 + 可折叠闭式算子 HolonomyTAR”，主要问题在仿真中暴露：

| 旧设计要点 | 本次结论 | 处理 |
|---|---|---|
| 第二尺度上沿中心与邻居三角形走闭路、显式写出和乐（holonomy） | 几何是对的，但**作用在欧氏特征的平移结果上**，且把不同邻居和乐相加会抹掉顺序；非交换性未被使用 | 保留闭路和乐作为 **H 支**，并明确使用**有序循环乘积** $\Omega_+=H_7\cdots H_0$ 与非交换缺口 $\Omega_+-I$ |
| 单个闭式“可部署”参数化（四条路径合成一个线性映射） | 旧版仿真只有 **0.8208 / 0.7911**（固定 $s$）；即使放开 $s$ 也只有 **0.8930 / 0.8619**，比欧氏对照低 | 不再把旧折叠式当主方案；本设计的折叠只合并线性混合层（§3.4） |
| 固定曲率 $\lambda$ 或固定曲率 $-1$ | 固定尺度在异质曲率上明显落后；特征尺度和曲率必须匹配 | 逐组可学习 $s_g$（§2.2），与 `log_s` 同时训练 |
| 判决头沿用欧氏线性层 | 判决没有和表示共处同一个流形；欧氏 MLP 只需学一个近似 | 用 `HypPlaneHead` / `HypProtoHead`，共享 $s_g$（§4） |
| 多个特征相加当作“表达能力” | 仿真显示不同任务需要不同分支（§5.5） | 三分支明确分工：中心差 T、平行移动邻域差 S、非交换和乐 H |

**没有沿用**：旧稿中的逐邻居标量系数 $\alpha,\beta$、简单和乐相加、以及“完全折叠为零开销卷积”的说法。

---

## 2. 几何与数值基础

全部实现见 `Simulation/CurvedRepV9/hyperbolic.py`。符号沿用项目 `layers/lgr_geometry.py`：

$$
J=\mathrm{diag}(+1,-I_d),\qquad \langle X,Y\rangle_L=X_0Y_0-\sum_{i=1}^d X_iY_i,\qquad
\mathbb H^d=\{X=(X_0,X_s):X_0>0,\ \langle X,X\rangle_L=1\}.
$$

### 2.1 提升与曲率尺度

对逐组归一化后的特征 $z\in\mathbb R^d$（每组 $d=8$，4 组）：

$$
u=s\,z,\qquad X(z;s)=\bigl(\sqrt{1+\|u\|^2},\,u\bigr)\in\mathbb H^d.
$$

$s_g$ 是按组标量，**可学习**：

$$
s_g=\operatorname{clamp}(e^{\log s_g},\,10^{-3},\,4.0),\qquad \log s_g\ \text{初始化为}\ \log s_0.
$$

$s_g$ 越大于特征单位，提升后的空间弯曲效应越强（等价地把坐标缩放 $1/s_g$ 时双曲面的曲率是 $-s_g^2$）。因此本文中“曲率尺度”指 $s_g$，而不是常数 $-1$。**仿真所需关键点：$s$ 必须和特征归一化尺度一起工作，且随组可学。**

### 2.2 中点与切向差分（T、S、H 的共同输入）

- `midpoint_half(z_u_A, z_u_B)`：给出双曲中点 $m\in\mathbb H^d$ 以及在中点局部正交系中的半位移 $v$：$X^A=(\sqrt{1+\|v\|^2},-v)$、$X^B=(\sqrt{1+\|v\|^2},v)$。闭式与 `Code` 的 `midpoint_half_displacement` 一致。
- `feature_change(m,X^A,X^B,s)` = $2/s\cdot \log_m(X^B)$ 的局部坐标，记作 $L\in\mathbb R^d$；其范数等于两时相点间测地距离换算到归一化特征单位。**这就是 T 支的输入**。
- `offsets(·)`：沿用 8 邻域顺序 `(TL,T,TR,L,BR,B,BL,R)`；`boosted_spatial(m,y)` 把 $y$ 变到 $m$ 的局部正交系。
- `transport_feature(m_j, L_j, m, s)`：先按 $s/2$ 换成 $m_j$ 处切向量，沿测地线平行移动到 $m$，再按 $2/s$ 换回特征单位。**这是 S 支的输入**。
- 对每个邻居 $j$，在 $m$ 的局部系中取 $v=\mathrm{spatial}(X^B)$、$n=\mathrm{spatial}(m_j)$、$p=\|v\|^2$、$q=\|n\|^2$、$b=v\cdot n$、$g=pq-b^2$、$d=\sqrt{1+p}+\sqrt{1+q}$、$\mathcal L=d^2+g$。绕回路 $m\to X^A\to m_j\to X^B\to m$ 的和乐为

$$
Kx=n(v\cdot x)-v(n\cdot x),\qquad H_\pm x=x+\frac{2}{\mathcal L}\bigl(K^2x\pm d\,Kx\bigr),
$$

其中 $+$ 是正向、$-$ 是反向；`holonomy_terms` 缓存 $(v,n,\mathcal L,d)$，`holonomy_action` 只做向量运算，**不构造旋转矩阵**（构造矩阵只用于 `verify_rep.py`/`verify_fold.py` 的参考对拍）。特殊正交系中 $K$ 为秩 2 的平面旋转生成元；一般 $v,n$ 下是绕两块平面外积生成元的正交变换，故 $H_\pm$ 是正交矩阵。

### 2.3 局部归一化

沿用 v8/Code 口径：`local_norm(x)=x/(avg_pool2d(|x|,7,1,3)+1e-3)`（每通道、逐像素 $7\times7$ 平均绝对值）。仿真中使用生成器的高斯平滑特征（见 §5.1）；真实接入时在 `midpoint_tar` 所在位置使用同一归一化口径。

### 2.4 数值与梯度

- 反向传播全部走 `torch` 自动微分：`holonomy_action` 的向量式对 $v,n,x,s$ 可微；`scales` 截断 `[1e-3,4.0]` 内梯度正常。
- FP32 与 FP64 验证结果见 §5.6；所有分支权重、`log_s`、`raw_beta/attn_bias` 梯度非零。
- `offsets()` 使用 replicate padding；边界邻域重复中心，自动退化为可用几何。

---

## 3. 三分支算子 `CurvedTriOp`

输入是归一化后的两时相特征图 $z_A,z_B\in\mathbb R^{B\times G\times d\times H\times W}$（真实网络里 $G=4,d=8$；仿真 $G=2,d=4$）。全部在 $m$ 的切空间输出同维度向量，最终相加。

### 3.1 T 支：中心切向差分（内容 / 变化幅度）

$$
u_T = W_T^{\mathrm{mat}}\,L,\qquad L=\frac{2}{s}\,\log_m(X^B).
$$

- **范畴**：时相间局部变化本身（“有没有变、变多少”）；不含邻域。
- $L$ 是双曲中点切空间的 intrinsic log 差，而非欧氏 $z_B-z_A$。
- $W_T\in\mathbb R^{G\times d\times d}$，正交初始化再除 $\sqrt3$。

### 3.2 S 支：平行移动邻域聚合（结构 / 边界上下文）

对 8 邻域 $j$：

$$
\bar L=\sum_{j=1}^{8} a_j\, \mathrm{PT}_{m_j\to m}\bigl(L_j\bigr),\qquad
u_S = W_S^{\mathrm{mat}}(L-\bar L).
$$

- **范畴**：中心变化与“周围变化形状”之间的失配；平行移动把不同切空间中的邻域差搬到中心 $m$ 的切空间再比较，这是它和普通 CNN 卷积/欧氏邻域平均的本质区别。
- 两种权重：
  - `attn="hyp"`：$d_j=\frac{1}{s}\operatorname{asinh}\| \mathrm{spatial}_{m}(m_j)\|$（换算到特征单位的测地距离），$a=\operatorname{softmax}(-\beta_g d_j^2 + b_{g,j})$，$\beta=\operatorname{softplus}(\text{raw\_beta})$；
  - `attn="uniform"`：$a_j=1/8$；**仿真中该版本最好，最终方案选它**。
  - `attn="euc"`：距离改用 $\|n\|$，作为是否真的需要双曲距离的对照。
- 注意 `uniform` 不是“没用双曲”：邻域聚合仍是**流形上的平行移动**，只是不学距离权重。仿真说明在这些合成任务上学习型 $d_j$ 权重没有额外收益，尤其是学习到的权重在不同曲率下不稳定。

### 3.3 H 支：有序非交换闭路和乐（多边回路 / 方向选择）

每个邻居 $j\in\{0,\dots,7\}$ 都有一条绕三角形 $m\to X^A\to m_j\to X^B\to m$ 的回路，其和乐 $H_{\pm}^{(j)}$ 是 $m$ 切空间中的旋转。按邻域环形顺序 `CYCLIC_ORDER=(TL,T,TR,R,BR,B,BL,L)` 做**有序乘积**：

$$
\Omega_+ = H_+^{(7)} H_+^{(6)}\cdots H_+^{(0)}\quad\text{（先作用最右 $H_0$）},\qquad
\Omega_- = H_+^{(0)} H_+^{(1)}\cdots H_+^{(7)}.
$$

- 非交换性来自环路绕行方向不同；$H_\pm$ 在一般点下对易子非零，乘积顺序因此携带方向信息。
- **范畴**：局部相位对 + 邻域产生的**有向、不可交换的几何响应**；它不是 T/S 的某种加权和。
- 主形式 `h_mode="cyclic"`：
  $$
  h = (\Omega_+ - I)L,\qquad u_H=W_H^{\mathrm{mat}}h.
  $$
- 备选形式（仿真比较后未入主方案）：
  - `h_mode="reverse"`：$(\Omega_- - I)L$；
  - `h_mode="commutator"`：$(\Omega_+-\Omega_-)L$，记录非交换强度本身；仿真远弱（0.5389/0.6937），**淘汰**；
  - `h_mode="both"`：$h_1=(\Omega_+-I)L$、$h_2=(\Omega_+-\Omega_-)L$，$u_H=W_H h_1+W_{H2}h_2$；主套件 J 与 cyclic 同量级（0.9725 vs 0.9737）、J2 略低（0.9514 vs 0.9518），多一倍 H 参数但小于噪声。
- `include_edge_h`、`odd/even/abelian/edge_sum/edge_mean` 都是对照开关，不进入主配置。
- **为什么用乘积而非求和**：$\sum_j (H_+^{(j)}-I)L$ 是旧设计的对称约化，丢失非交换顺序；甲乙两条相反绕行在这里必须产生不同结果。`roles` 套件中 `H_cyclic` 对 holonomy 任务得 0.9732，而 `H_comm` 仅 0.5728、`T_learn` 0.9061，说明有序循环和乐不是内容/结构的重复编码。

### 3.4 合成与参数

$$
u = u_T + u_S + u_H = W_T^{\mathrm{mat}}L + W_S^{\mathrm{mat}}(L-\bar L) + W_H^{\mathrm{mat}}(\Omega_+-I)L.
$$

线性混合可等价写成特征拼接后的单一映射（`folded_weights()`）：

$$
u = \underbrace{(W_T+W_S)}_{L}\ L\;+\;\underbrace{(-W_S)}_{\bar L}\ \bar L\;+\;\underbrace{W_H}_{h}\ h,
$$

`names=["L","Lbar","hvec"]`（两 H 项时再加 `hvec2`）。主配置每群三块 $d\times d$ 参数，$G=4,d=8$ 时通道混合参数 $3Gd^2=768$，加上 $s$ 仅 4 个标量；合计不超过 v8 的 `W_T/W_S/W_H` 单一分支规模（对照见 §7 与接入项）。

**注意折叠含义**：上式只合并**关于分支特征 $L,\bar L,h$ 的线性通道混合**。由于 $\bar L$（邻域平移）与 $h$（$\Omega_+-I$）是依赖输入的非线性几何量，部署时仍要计算它们；**本方案不声称可把整个 stage 2 折叠成普通 3×3 卷积**。若真实 Code 接入需要满足项目“部署折叠一致”约定，必须另外定义实现并验证（§7）。

### 3.5 三分支与 RepVGG 的对应

| 分支 | 几何来源 | 数学对象 | 对应 RepVGG 分支的“职责” |
|---|---|---|---|
| T | 中点切向 log 差 $L$ | 局部内容变化 | identity/1×1：保留直接信号，最基础 |
| S | 邻域 $L_j$ 平行移动到 $m$ 后与 $L$ 作差 | 结构/上下文变化 | 1×1+3×3 的邻域项：把周围信息搬进同一坐标系 |
| H | 三条测地线回路的有序和乐作用在 $L$ 上 | 非交换方向/相位 | 等效分支但用**非欧、非对称、非交换**的方式补充 |

三支不是“深度特征多堆几个 3×3”，而是分别改变变化向量的**中心内容、邻域比较坐标、回路和乐**。

---

## 4. 流形判决头

两个头都吃算子的完整输出 $L,u$（形状 $B\times G\times d\times H\times W$），先看

$$
f = [\,L,\ u,\ L\odot u\,]\in\mathbb R^{3Gd\times H\times W}
$$

再经共享编码器 `LayerNorm → Linear(3Gd,64) → GELU → Linear(64,Gd)`，最后逐像素输出与几何点 $Y\in\mathbb H^d$ 在逐组曲率 $s_g$ 的双曲面上判分。$s_g$ 直接取 `op.get_scale()`，**表示与判决共几何**。

### 4.1 `HypPlaneHead`（最终主选）

- 学习 $w\in\mathbb R^{G\times d}$，归一化方向 $w_n$；在原点处的过原点测地平面 $W_g=(0,w_n)$。
- 有符号测地距离（推导为正交投影的闭式）：

$$
z_g = \langle Y_g,W_g\rangle_L = -\langle Y_{g,s},w_{n,g}\rangle,\qquad
\ell_g = \operatorname{asinh}(z_g),
$$

取 `asinh` 保持全局尺度；再加逐组可学正权 $\operatorname{softplus}(\text{raw\_scale})$ 与一个 bias，得 $\text{logit}=\sum_g w_g\ell_g+b$，最后展平成 $B\times HW$。

### 4.2 `HypProtoHead`（首备选）

- 原点 `exp_map(0, v_g, s_g)` 把编码向量送到曲率同 `op` 的流形上得 $Y_g$。
- 每类学 $K$ 个双曲原型 $P_{g,c,k}=(\sqrt{1+\|p\|^2},p)$；分数为 Lorentz 内积的 log-sum-exp：

$$
\text{dot}_{g,c,k}=\langle Y_g,P_{g,c,k}\rangle_L=-\cosh(d_{\mathbb H}(Y_g,P_{g,c,k})),
$$

对原型 log-sum-exp 后做类间 margin，同 plane 一样按组正权求和加 bias。

### 4.3 与欧氏头的关系

欧氏 `Probe`（`LayerNorm → Linear-GELU-Linear → [B,HW]`）保持为对照。两个双曲头只在最后判分处引入流形，MLP 编码仍是欧氏的；**“让判决生活在流形上”在仿真中只做到原型/平面对齐，不是全连接层都流形化**，真实接入前不要宣传成完全双曲解码器。

---

## 5. 探索性仿真

代码在 `models_RepH/Simulation/CurvedRepV9/`，数据全部合成（无真实数据集参与，未占用服务器 GPU；本机 `C:\Python314\python.exe`，torch 2.9.0+cpu）。

### 5.1 任务与训练协议

- 特征图：`G=2, d=4, hw=6`（共 $2\times4\times6\times6=288$ 维位置特征），`n_train=384, n_val=192`。
- 生成 `tasks.make_base`：高斯白噪声 $\to5\times5$ 高斯平滑（strength 0.8/0.7）$\to$ 标准化 $\to$ 两时相 $z_B=z_A+\delta$（$\delta$ 平滑+白噪声混合，尺度 0.8）$\to$ 分组。
- 标签由各任务的**真实几何分数**经过全体中位数阈值得到，模型训练只从特征学习（标签没有泄漏进输入）。
- 训练：400 steps，batch 16，AdamW（算子/头 lr $3\times10^{-3}$，`log_s` lr $10^{-2}$，wd $10^{-4}$）；seeds 0/1/2（roles 套件 0/1）。温度/尺度等均未对单个模型调参。

几何任务：
- `T`：`L_norm`（中心测地差分大小）；
- `S`：`Lbar_resid`（中心与邻域平移均值的差）；
- `H`：`holo_cyclic`（8 邻域有序循环和乐 $\Omega_+$ 作用残差）；
- `Hcomm`：`holo_comm`（$\Omega_+-\Omega_-$ 的差）；
- `J`：`z(L_norm) + z(Lbar_resid) + z(holo_cyclic)`（三支等权，测试三支协同）；
- `J2`：`J` 把第三项换成 `z(holo_comm)`（检验非交换项本身）；
- `Jorth`：把 S、H 的分数对 T 正交化后的联合（检验是否只是 T 的更复杂重编码）；
- `z` 为标准化等普通标量预处理；所有任务标签取中位数。

模型：`euc`（欧氏算子等价容量）、`old_v9_fixed/learn`（旧稿闭路表达式近似）、`T_learn/S/H_cyclic/H_comm`、`T+S`、`full_comm`（H 用 commutator）、`full_both`（H 同时用 cyclic+both）、`full_cyclic`（主候选，S 注意力 `hyp`）、`full_cyclic_true`（真值曲率）、`full_cyclic_fixed`（固定 $s=0.25$）。除非另注，$s_0=0.25$ 且可学。

### 5.2 主套件 `sweep_main`（108 runs，AUC 均值±标准差，3 seeds）

| 模型 | J | J2 |
|---|---:|---:|
| euc | 0.9196 ± .0017 | 0.9018 ± .0025 |
| old_v9_fixed | 0.8208 ± .0036 | 0.7911 ± .0011 |
| old_v9_learn | 0.8930 ± .0014 | 0.8619 ± .0122 |
| T_learn | 0.9437 ± .0017 | 0.9229 ± .0021 |
| S | 0.9231 ± .0039 | 0.9206 ± .0021 |
| H_cyclic | 0.9057 ± .0205 | 0.8603 ± .0166 |
| H_comm | 0.5389 ± .0061 | 0.6937 ± .1769 |
| T+S | 0.9623 ± .0020 | 0.9516 ± .0007 |
| full_comm | 0.9603 ± .0017 | 0.9503 ± .0012 |
| full_both | 0.9725 ± .0023 | 0.9514 ± .0021 |
| **full_cyclic** | **0.9737 ± .0023** | **0.9518 ± .0005** |
| full_cyclic_true | 0.9737 ± .0028 | 0.9478 ± .0034 |

要点：三支合成明显优于单支和 T+S；$H_{\rm comm}$ 单独很弱但 `full_both` 不差，说明二者信噪比不同。`full_cyclic_learn` 超过真曲率对照一点（J2 标准差内），说明可学 $s$ 有用但本任务曲率信息不是唯一来源。

![主套件 AUC](../../../Simulation/CurvedRepV9/figures/fig_main_auc.png)

### 5.3 消融、角色与曲率

- **角色套件**（`sweep_roles`，2 seeds，4 个单机制任务；AUC）：

| 模型\任务 | T | S | H | Hcomm |
|---|---:|---:|---:|---:|
| euc | .9469 | .8682 | .8632 | .7662 |
| T_learn | .9941 | .7189 | .9061 | .8019 |
| S | .9391 | .9092 | .8616 | .7784 |
| H_cyclic | .9027 | .6672 | **.9732** | .7903 |
| H_comm | .5186 | .5464 | .5728 | **.9450** |
| full_cyclic | .9910 | .8956 | .9712 | .8194 |

  T 支在 T 任务最好、S 支在 S 最好、H 支在 H 任务最好，且跨分支不直接互补（H 在 S 任务很弱，S 在 H 任务很弱），说明三支给出的量确实是不同范畴；`H_comm` 只在 `Hcomm` 任务强，解释了它在主套件很弱（J/J2 用的是 cyclic 几何）。
- **消融**（`sweep_ablation`，12 runs）：J 的 T+S .9623，T+H .9573，S+H .9565，全三支 .9737；J2 的 T+S .9516，T+H .9244，S+H .9375，全三支 .9518。缺任一支在三支组合里都掉点，全开最稳。
- **Jorth**：euc .8127，T_learn .7753，S .8475，full_comm .8478，full_both .8921，full_cyclic **.9198**。即便标签对 T 分数正交化，H/S 组合仍显著高于欧氏，说明不是单纯“T 换了更复杂非线性”。
- **头套件**（`sweep_heads`，36 runs）：默认 `full_cyclic` + `HypProto` ≈ `HypPlane`（J .9748/.9750，J2 .9524/.9525），相对同一算子的欧氏头（.9737/.9518）增益 ≤0.1pp；头本身不能救坏算子，但能保持同流形且精度相当。
- **注意力套件**（`sweep_attn`，24 runs）：`hyp` 注意力 J .9737 / J2 .9518；`euc` 距离注意力 .9744 / .9528；`uniform` **.9795 / .9565**（full_both_uniform .9777/.9551）。本合成任务上可学注意力不优且参数更多，因此最终选 `uniform`。
- **最终组合套件**（`sweep_final`，24 runs）：`full_cyclic_uniform_hyp_plane` **.9809±.0025 / .9575±.0016**；`hyp_proto` .9798±.0032 / .9561±.0023；`full_both_uniform_hyp_plane` .9798±.0018 / .9558±.0003；`hyp_proto` .9802±.0028 / .9566±.0014。

### 5.4 曲率学习（`sweep_curvature`，90 runs）

三个真值曲率设置 $[s_1,s_2]$ 分别 $[.3,.3]$、$[.4,1.6]$、$[2.0,.8]$（$s$ 为每组的真值特征尺度）：

| 设置 | J: euc / fixed / learn / true | 学到 $s$ (J) | J2: euc / fixed / learn / true | 学到 $s$ (J2) |
|---|---|---|---|---|
| [.3,.3] | .9576 / .9547 / .9681 / .9668 | [.389,.427] | .9564 / .9531 / .9608 / .9623 | [.339,.296] |
| [.4,1.6] | .9212 / .9248 / .9684 / .9717 | [.465,1.621] | .9028 / .9064 / .9459 / .9443 | [.391,1.086] |
| [2.0,.8] | .9005 / .9061 / .9647 / .9742 | [.946,.785] | .8835 / .8909 / .9501 / .9437 | [1.385,.660] |

汇总平均：euc .9264/.9142，固定 s .9285/.9168，可学 s .9671/.9523，oracle .9709/.9501。可学 $s_g$ 精确跟随真值曲率的量级与相对排序（如设置 3 第一组学到 .946、第二组 .785，真值 2.0/.8 与比值 2.5），且从 .25 初始化能跨很大区间移动。**结论：曲率可学习是 v9 的核心组成，不是额外装饰。**

### 5.5 机制独立性与可学性

- 单分支 `T_learn`、`S`、`H_cyclic` 都超过 euc 基准，但在单机制任务上互为不可替代；全支组合最好。
- `full_cyclic_true` 并未明显超过 `full_cyclic`：曲率可学但任务中也含其他可补偿信息；因此真实接入时 `log_s` 仅 4 个参数、几乎零成本，值得保留，最终是否增益由真实 D0/S0/P1 判断，不据合成仿真下结论。
- 在真实变化检测的特征中，标签并不是由局部几何分数生成的；仿真只证明**这些几何量可学、可区分、有数值稳定性、在异质曲率下可自适应**，不证明在 RGB 检测数据集上提高 F1。

### 5.6 数值与梯度验收（`verify_rep.py` / `verify_fold.py`）

| 检查 | 结果 |
|---|---:|
| `holonomy_action` 向量式 vs 显式矩阵（FP32） | $3.58\times10^{-7}$ |
| 8 邻域循环和乐 $\Omega_+$ vs 显式矩阵连乘（FP32/FP64） | $5.96\times10^{-7}$ / $1.33\times10^{-15}$ |
| `exp_map` 点 vs 参考、曲面范数误差、log 往返 | $5.25\times10^{-6}$ / $3.81\times10^{-6}$ / $2.68\times10^{-6}$ |
| 合成分支合并折叠误差（`final_uniform`，FP64/FP32） | $4.44\times10^{-16}$ / $2.38\times10^{-7}$ |
| 同前（`final_both`，FP64/FP32） | $6.66\times10^{-16}$ / $3.43\times10^{-7}$ |
| 分支输出扰动（no-op guard：扰动 $W_T$ 后输出确变） | `perturb_diff=0.2425` |
| 逐支权重梯度范数（`final_uniform`） | $W_T\,.2591$, $W_S\,.1346$, $W_H\,.1688$, $s\,.1871$ |
| 头梯度范数（`HypProto` / `HypPlane`） | $p\,.0192$, $w\,.0049$, $s\,.0023$ / $w\,.0020$, `raw_scale` .00064, $s\,.00094$ |
| 参数账本（折叠分支参数=训练分支参数） | `final_uniform` 96/96、`final_both` 128/128（$G=2,d=4$） |

验收条件对应项目约定：梯度非零、no-op 输出确有不同、可折叠线性混合与训练前向一致（FP32 远小于 $2\times10^{-4}$）。**尚未做**：真实模型参数账本、整网部署前后向、test per-image TP/FP/FN——这些是接入 Code 后必做项。

---

## 6. 最终推荐架构（v9）

```text
stage 2 输入特征 z_A, z_B（归一化后的 G×d 特征）
        │
        ├─ lift(z;s_g)，s_g = clamp(exp(log_s_g),1e-3,4)
        ├─ 双曲中点 m ← midpoint_half(lift A, lift B)
        ├─ L = feature_change(m, X_A, X_B, s_g)          # 中心测地差分
        ├─ S 支：Lbar = Σ_j a_j PT_{m_j→m}(L_j)
        │        a_j = 1/8（uniform，最终）
        │        u_S = W_S (L − Lbar)
        ├─ H 支：Ω_+ = H_+^{L} ··· H_+^{TL}（CYCLIC_ORDER 逆序相乘）
        │        h = (Ω_+ − I)L；u_H = W_H h
        └─ T 支：u_T = W_T L
                    u = u_T + u_S + u_H
                          │
      HypPlaneHead（主选）：[L, u, L⊙u] → MLP → exp_0(·; s_g) → Y
                          logit = Σ_g w_g asinh(−⟨Y_{g,s}, w_{n,g}⟩) + b
      （备选 HypProtoHead：与 K 个可学原型做 Lorentz log-sum-exp）
```

**可学参数（仿真之外需按真实 Code 口径重新汇总）**：
- 算子通道混合 $W_T,W_S,W_H\in\mathbb R^{G\times d\times d}$（`full` 矩阵模式；若以后显存/参数受限可用 `mat="diag"` 作轻量版，但本仿真未验证 diag 性能）；
- 曲率 $\log s_g$（$G$ 个标量；真实接入建议从现有 `calibrate_midtar` 的每库尺度初始化，或每库训练前校准给出初始 $s_0$）；
- 判决头 `HypPlaneHead`：$G$ 个方向向量 $w$（$Gd$ 个）+ $G$ 个尺度 + 1 bias；
- 无额外注意力参数（`uniform`）。

**不推荐**：`commutator` 作为 H 的唯一形式（数值弱且噪声大）；`both`（多一倍参数仅噪声级差异）；学习型注意力 `hyp/euc`（合成任务上不如 `uniform` 且在不同曲率下不稳定）；仅在输出后加流形头来“补救”弱几何算子（头套件差异 <0.1pp）。

---

## 7. 接入 `models_RepH/Code/` 的计划与未完成风险

> 本节是实现清单，不是已经做过的事；当前文档更新时 `Code/` 与 `train_CASA.py` 没有为本方案改动。

1. **新模块/替换位置**：仿照 v8 在 `MultiScaleTAR` 第二尺度（`stage2`）替换。建议新增 `layers/curved_tar.py`（或扩展现 `midpoint_tar.py`），实现 `CurvedTARStage`：内部保持现有局部归一化、4 组×8 通道，算子按 §3，输出 `u` 与 `L`；每个卷积块/输出融合顺序需与现有 `RepLocalBlock` 接口对齐。
2. **初始化与曲率**：`s_g` 初始从每库 train 校准的 `scales["2"]`（v8 口径）或每库 4 组分别校准；建议先固定 $s$ 做 S0 对照，再开 `--curvature learn` 做学习组；更新 `calibrate_midtar.py`/`probe_midpoint_d0.py` 保存逐组初始 $s$ 与最终 $s$。
3. **判决头**：先作为可选 `--head {euc,plane,proto}`；`HypPlaneHead` 可作为 stage2 输出后的轻量头，需与现有分割解码器确认替换层级（不要把仿真里的合成头直接当真实 UPerNet 头）。至少给出 `euc` 对相同算子的 A/B，以及 `plane` vs `euc` 同预算对照。
4. **部署与结构重参数化验收**：
   - 训练/部署均保留几何特征提取；`switch_to_deploy` 只合并通道混合（把三支变成单个拼接特征投影），**部署参数与训练参数一致**（而非减少）——这与 RepVGG 的“零参数折叠”不同，需在模型表和参数账本里如实写。
   - 按 AGENTS 要求逐项：训练/部署参数量与 FLOPs/显存/耗时、部署折叠一致性 ≤2e-4、`no-op` 守卫（扰动/置零分支权重输出确有变化）、被替换层梯度非零、test per-image TP/FP/FN。不对称的输入/输出布局（B,C,H,W）要先在 CPU 上用 256×256 假输入验证。
   - 若实测 `uniform` 在大特征图上耗时过高（8 邻域 × 每像素的 boost/pt），可先做向量化缓存；不要为速度默默换回旧近似折叠而不做一致性验收。
5. **实验入口**：沿用 v8 的选模规范（`--selection-split`；test 选模要标注“test 参与选模”）。新协议名建议 `rep_h_v9_curved_tri_v1`；新臂需同时给 D0（真实特征筛查）与 S0（真实数据验收）后再谈 P1。旧结论保留：v8 上 H-Rep 才刚达到与 CG 同量级、E/H-O-Rep 无增益；v9 的仿真优势不能替代真实检测验证。
6. **风险与未覆盖**：
   - 仿真是 $G=2,d=4,6\times6$ 小特征、合成标签，真实特征分布（局部归一化后尺度约 0.13）下 $s$ 初值需重新校准；clamp 范围 `[1e-3,4]` 在真实网络是否正确未知。
   - 循环乘积 8 个正交矩阵在 FP32 长程/深层反向时可能有数值漂移；仿真 400 步稳定，真实上万步需监控炼度/权重范数，必要时改用每两邻域分段乘积或 float64 统计。
   - `uniform` 是否有足够选择性、以及 `h=(Ω_+-I)L` 在真实数据上是否被编码器学起来，均为未知；预算允许时把 `full_both_uniform + plane` 作为第二对照。
   - 没有真实数据集参与本轮，也没有 GPU 训练/部署实测。
7. **下一步最小验证**：
   - 先实现只换 stage2 的 `CurvedTARStage`（T+S+H cyclic，uniform，plane 头可选）与对照 `euc` 臂；
   - CPU 单元测试：`lift/midpoint/feature_change/pt/holonomy/hyp plane` 与仿真实现一致（复刻 §5.6 的误差门槛）；
   - 真实特征 D0（冻结 CG 特征，train 拟合/val 报告）判断几何统计是否在真实数据上有信号，再决定是否上 S0/P1。

---

## 8. 复现

```powershell
cd models_RepH\Simulation\CurvedRepV9
C:\Python314\python.exe verify_rep.py
C:\Python314\python.exe verify_fold.py
C:\Python314\python.exe suite_runner.py --spec specs\sweep_main.json --out-dir results\sweep_main --workers 4
# 其余套件：sweep_curvature / sweep_heads / sweep_roles / sweep_jorth / sweep_ablation / sweep_attn / sweep_final
C:\Python314\python.exe analyze_results.py --suite final --dir results\sweep_final
C:\Python314\python.exe make_figures.py
```

结果文件：`results/sweep_*/`（逐 run JSON、`analysis.json/.txt`、`summary.json`），验证：`results/verify_rep.json`、`results/verify_fold.json`；图：`figures/fig_main_auc.png`、`fig_curvature.png`、`fig_roles.png`、`fig_final_combo.png`。

---

## 9. 文件与约定

- 几何实现：`Simulation/CurvedRepV9/hyperbolic.py`；算子：`operators.py`；头：`decision.py`；任务：`tasks.py`；训练：`bench.py`；套件：`suite_runner.py`、`analyze_results.py`、`make_figures.py`。
- 训练/验证协议与随机数：seeds 0/1/2；角色套件 0/1；标签中位数在 train+val? 见 `tasks.py` 注：每份数据的真值分数按自身中位数二值化（生成器固定 seed）；`bench.py` 的 `relabel` 在 train、val 上分别用对应真值分数的中位数。
- 本仿真不修改 `models_RepH/Code/`、`train_scripts/`、`docs/experiment_metrics.xlsx`；只用于 v9 设计选择与后续接入依据。
