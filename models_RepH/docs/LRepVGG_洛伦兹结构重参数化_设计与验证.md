# LRepVGG：洛伦兹（双曲）空间中的结构重参数化

> 结构设计、数学推导与 MATLAB 仿真验证
> 配套代码与结果：`models_RepH/Simulation/`（2026-12-09 起重组，目录树与 v2 改进见《LRepVGG_v2_三任务改进与对比分析.md》）
> 2026-12-09 · CASA-CD 项目 · models_RepH 预研线

---

## 0. TL;DR

- **问题**：RepVGG / DBB 式的"训练多分支、部署单分支"重参数化依赖欧氏卷积的**齐次性与可加性**。在双曲空间中，环境空间的加权和直接离开流形，等距变换的凸组合不再是等距，因此"核相加"无法直接搬运。
- **方案（LRepVGG 块）**：把可折叠结构整体放进 **Lorentz 模型在锚点 o 处的切空间**：`z = log_o(x)` → 多分支切空间仿射层 `v = Σ_i α_i · BN_i(W_i z + b_i)`（切空间内求和）→ `y = exp_o(v)`。
- **主定理（精确折叠）**：上述多分支前向与单仿射层 `y = exp_o(W̄z + b̄)` **逐点精确等价**（数值误差 ≈ 4.2e-16），其中 `W̄ = Σ_i α_i diag(γ_i/σ_i) W_i`，`b̄ = Σ_i α_i [(γ_i/σ_i)∘(b_i−μ_i) + β_i]`。仿真：参数量 928 → 272（省 70.7%），前向 MAC 约 7.8×。
- **可折叠性边界（三个负结果，均经数值验证）**：① Einstein 中点 / 洛伦兹质心聚合不可折叠；② SO(1,n) 等距分支不可折叠（其切空间表示非仿射，凸组合甚至离开流形）；③ PT / Fréchet 迭代聚合、FHNN 输入依赖线性层、gyro 加法偏置不可折叠。
- **诚实声明**：本预研证明了"折叠等价"与"结构可行性"；多分支相对单分支的**训练收益**（RepVGG 的核心卖点）需要带切空间 BN 的真实任务实验，留作后续工作。

---

## 1. 背景与动机

### 1.1 欧氏结构重参数化回顾

- **RepVGG**（CVPR 2021）：训练期 3×3 卷积分支 + 1×1 卷积分支 + identity 分支，每支带 BN；推理期把 BN 逐通道吸收进卷积核：`W'_{i,:,:,:} = (γ_i/σ_i) W_{i,:,:,:}`、`b'_i = (b_i−μ_i)γ_i/σ_i + β_i`，再把 1×1 核 zero-pad 到 3×3、identity 写成中心为 1 的单位核 1×1 卷积，三核三偏置**相加**。
- **DBB**（CVPR 2021）：六变换系统化——(I) conv-BN 合并、(II) 同配置分支相加、(III) 1×1–K×K 顺序卷积复合 `F' ← F⁽²⁾ ⊛ TRANS(F⁽¹⁾)` 与偏置传播、(IV) 深度拼接、(V) 平均池化 → 1/K² 深度核、(VI) 零填充。
- 前提是卷积的双线性：`Conv(A,x) + Conv(B,x) = Conv(A+B,x)`、`Conv(λA,x) = λConv(A,x)`。
- RepVGG 消融（Table 6/7）的关键事实：**训练收益来自 BN 带来的非线性数据流与梯度多样性**，而不是最终参数形态；且分支内加 ReLU 不可折叠。

### 1.2 双曲深度学习：什么是"线性层"？

双曲空间中"线性层"没有共识，主流候选有三类：

| 路线 | 代表 | 折叠友好？ |
|---|---|---|
| 切空间仿射 `exp_o(W log_o(x) + b)` | Poincaré 系、HNN | ✅ 天然仿射（本文采用） |
| 洛伦兹等距（boost + 旋转，SO(1,n)） | Chen 2022 | ❌ 见 §5.3 |
| 流形内聚合（Einstein 中点 / gyro 加法 / Fréchet 均值） | Hypformer、LResNet、ILNN | ❌ 见 §5.2 |
| 环境空间 Wx + 时维重建 `√(‖Wx‖²−1/K)` | FHNN、HCNN | ❌ 修正项依赖输入，见 §5.4 |

### 1.3 新颖性查重

2026-12-09 检索（web 检索 arXiv / OpenReview / Google Scholar 关键词组合："hyperbolic structural re-parameterization"、"Lorentz RepVGG"、"hyperbolic reparameterization DBB" 等）：**未发现任何在双曲空间做结构重参数化（训练多分支→部署单算子）的已有工作**。最接近的是 LorentzNN（arXiv 2026）的 Prop 4.9 `(W,b)↔V` 互逆与"训练后缓存 V"——那是**同一层两种写法之间的互逆**，不是多分支折叠。本文的结构属首次提出（以检索为准，正式论文需更全面查新）。

---

## 2. 几何预备：Lorentz 模型

### 2.1 流形、度量、切空间

Lorentz 模型（双曲面模型）`H^n(c)`（曲率 −c, c>0）：

```
H^n(c) = { x ∈ R^{n+1} : ⟨x, x⟩_L = −1/c,  x_0 > 0 }
⟨x, y⟩_L = −x_0 y_0 + Σ_{i=1}^n x_i y_i
```

锚点取 `o = (1/√c, 0, …, 0)`。切空间

```
T_o H^n(c) = { v ∈ R^{n+1} : ⟨o, v⟩_L = 0 } = { v : v_0 = 0 } ≅ R^n
```

即切向量恒有零时间分量，可把 `v ∈ R^n` 与 `(0, v) ∈ T_o` 视为同一对象。

### 2.2 指数映射 exp_o 的推导

洛伦兹测地线方程：`γ''(t) = c ⟨γ', γ'⟩_L γ(t)`（由度量的 Levi-Civita 联络给出；⟨γ',γ'⟩_L 沿测地线为常数）。

**推导**：设 `γ(0) = o`，`γ'(0) = v = (0, v₁,…,v_n)`，`r = ‖v‖`（欧氏范数）。代入试解

```
γ(t) = cosh(√c·r·t) · o + ( sinh(√c·r·t) / (√c·r) ) · (0, v)
```

验证：
- `γ(0) = o` ✓；
- `γ'(t) = √c·r·sinh(√crt)·o + cosh(√crt)·(0,v)`，`γ'(0) = v` ✓；
- `⟨γ,γ⟩_L = −cosh²/c + sinh²/(c r²)·r² = −1/c`（恒在流形上）✓；
- `⟨γ',γ'⟩_L = −r² sinh² + r² cosh² = r²` 常数；`γ'' = c r² γ = c⟨γ',γ'⟩_L γ` ✓。

取 `t = 1` 即得（`a := √c·‖v‖`）：

```
exp_o(v) = y,   y_0 = cosh(a)/√c,   y_{1:n} = ( sinh(a)/a ) · v          (E1)
```

### 2.3 对数映射 log_o 的推导

给 `y ∈ H^n(c)`，由 (E1) 反解 `v = log_o(y)`：

```
a = arccosh(√c · y_0)                     （由 y_0 = cosh(a)/√c）
v = ( a / sinh(a) ) · y_{1:n}
```

再利用流形约束 `‖y_{1:n}‖² = y_0² − 1/c = sinh²(a)/c`，即 `‖y_{1:n}‖ = sinh(a)/√c`，得数值上更稳的等价式：

```
v = ( a / √c ) · y_{1:n} / ‖y_{1:n}‖                                        (E2)
```

（当 `y = o` 时 `y_{1:n} = 0`，取 `v = 0`。）

### 2.4 测地距离

双曲余弦律：`⟨x, y⟩_L = −(1/c)·cosh(√c·d(x,y))`，反解得

```
d(x, y) = (1/√c) · arccosh( −c ⟨x, y⟩_L )                                    (E3)
```

### 2.5 切空间仿射层

本文的可折叠原子是**切空间仿射变换**：

```
z ↦ W z + b,   W ∈ R^{n×n}, b ∈ R^n,  z ∈ T_o H^n(c) ≅ R^n
```

它是双曲空间中最接近欧氏线性层的对象（Poincaré 球的切线方案、LorentzNN 式 (21)/(29) 的 sinh/arcsinh 相消后都退化到这一形态），且**关于 z 仿射**——这是折叠的关键。该层与曲率无关，因此**折叠结果对任意 c 成立**（仿真 Exp 6 验证 c ∈ {0.1, 1, 10}）。

---

## 3. LRepVGG 结构

### 3.1 训练期多分支块

```
        x ∈ H^n(c)（洛伦兹流形点，n+1 维，⟨x,x⟩_L = −1/c）
        │  z = log_o(x)                ← 锚点 o 处的切空间坐标（n 维）
        ▼
   z ∈ R^n ─┬──▶ [full]     BN₁( W₁ z + b₁ )     ──×α₁──┐
            ├──▶ [diag]           w ⊙ z + b₂      ──×α₂──┤
            ├──▶ [identity] BN₃( z )              ──×α₃──┼──▶ v = Σᵢ αᵢ vᵢ
            ├──▶ [seq]      BN₄( W₄₂ W₄₁ z + b₄ ) ──×α₄──┤        （切空间求和）
            └──▶ [pool]     BN₅( P z + b₅ )       ──×α₅──┘
        │
        ▼  y = exp_o(v)                ← 回到流形
```

分支定义（与 RepVGG / DBB 的对应）：

| 分支 | 定义 | 欧氏对应物 | 折叠后贡献 |
|---|---|---|---|
| full | `W₁ z + b₁`，全矩阵 + 切空间 BN | 3×3 卷积 + BN（RepVGG 主支） | `α₁·diag(γ₁/σ₁)W₁`、`α₁[(γ₁/σ₁)∘(b₁−μ₁)+β₁]` |
| diag | `w ⊙ z + b₂`（对角，无 BN） | 1×1 卷积（zero-pad 到 3×3 中心） | `α₂·diag(w)`、`α₂ b₂` |
| identity | `z` + 切空间 BN | identity 分支（单位核 1×1 卷积） | `α₃·diag(γ₃/σ₃)`、`α₃[β₃−γ₃∘μ₃/σ₃]` |
| seq | `W₄₂ W₄₁ z + b₄` + BN | DBB 变换 III：1×1–K×K 顺序复合 | `α₄·diag(γ₄/σ₄) W₄₂ W₄₁`、偏置同上式 |
| pool | `P z + b₅`（P 固定平均池化矩阵）+ BN | DBB 变换 V：avgpool → 1/K² 深度核 | `α₅·diag(γ₅/σ₅) P`、偏置同上式 |

要点：
1. **BN 放在切空间**（`BN(u) = γ⊙(u−μ)/σ + β`，逐坐标）：它既是 RepVGG 训练收益的载体，又因为是逐坐标仿射而可折叠。
2. **聚合是切空间加权和** `v = Σ αᵢ vᵢ`：唯一保证"聚合关于 z 仿射"的选择（§5.1）。
3. 全块仅一个 `exp_o` / `log_o`：与 RepVGG 每块一次 3×3 卷积的计算结构对应。

### 3.2 部署期折叠块

```
        x ── log_o ──▶ z ──▶ [W̄ z + b̄] ──▶ exp_o ──▶ y
```

### 3.3 块间连接（推荐的网络级结构）

块内折叠解决"算子内"问题；块与块之间建议用**流形上的残差**（Hypformer 式空间加法 + 时维重建，或 LResNet 的加权洛伦兹质心），它与块内折叠正交：

```
  y^l ───────────────────────────────┐
   │                                 │  (1−λ) 与 λ 加权
   ▼                                 ▼
  [LRepVGG 块] ──▶ f(y^l) ──▶ m = einstein_midpoint(y^l, f(y^l); 1−λ, λ) ──▶ y^{l+1}
```

其中 `einstein_midpoint` 有闭式（§5.2 式 (M1)），无需 PT 迭代。残差连接部署期本来就要保留，故其"不可折叠"无代价；这正是欧氏重参数化的同款经验：**把非线性留给 BN 与残差，把线性部分折叠干净**。

网络级结构示意（变化检测编码器视角）：

```
 图像A ─▶ [欧氏 stem] ─▶ log_o ─▶ LRepVGG×k（训练多分支） ─▶ exp_o ─▶ 双曲/欧氏头 ─┐
 图像B ─▶ [欧氏 stem] ─▶ log_o ─▶ LRepVGG×k（训练多分支） ─▶ exp_o ─▶ 双曲/欧氏头 ─┴─▶ 变化头
                                         部署时每个 LRepVGG 折叠为单仿射层
```

（接入 CASA-CD 的初步设想见 §8.3，不在本次仿真范围。）

---

## 4. 折叠定理与推导

### 4.1 引理（BN 折叠）

切空间 BN 可吸收进其仿射层：对任意 `(W, b)` 与统计量 `(μ, σ, γ, β)`（逐坐标），

```
γ ⊙ ( (Wz+b − μ) / σ ) + β = diag(γ/σ) · W · z + [ (γ/σ) ⊙ (b − μ) + β ]           (L1)
```

逐坐标验证：对第 i 维，`γ_i·(Σ_j W_ij z_j + b_i − μ_i)/σ_i + β_i = Σ_j (γ_i/σ_i) W_ij z_j + γ_i(b_i−μ_i)/σ_i + β_i` ∎

这正是 RepVGG 式 (3) 在切空间的逐字对应。

### 4.2 主定理（多分支 ≡ 单仿射层）

设训练期前向为

```
y_train(x) = exp_o( Σᵢ αᵢ · BNᵢ( Wᵢ z + bᵢ ) ),   z = log_o(x)                    (T1)
```

其中 `BNᵢ` 有统计量 `(μᵢ, σᵢ, γᵢ, βᵢ)`（无 BN 的分支取 `γ=1, σ=1, μ=0, β=0`；identity 分支取 `W=I, b=0`；seq 分支取 `W=W₂W₁`；diag 分支取 `W=diag(w)`；pool 分支取 `W=P`）。则**存在唯一** `(W̄, b̄)` 使

```
y_deploy(x) = exp_o( W̄ z + b̄ )  满足  y_deploy ≡ y_train                         (T2)
```

具体地：

```
W̄ = Σᵢ αᵢ · diag(γᵢ/σᵢ) · Wᵢ                                                        (F1)
b̄ = Σᵢ αᵢ · [ (γᵢ/σᵢ) ⊙ (bᵢ − μᵢ) + βᵢ ]                                            (F2)
```

**证明**：由引理 (L1)，第 i 支的切空间输出为 `uᵢ(z) = diag(γᵢ/σᵢ)Wᵢ z + [(γᵢ/σᵢ)⊙(bᵢ−μᵢ)+βᵢ]`，是 z 的仿射函数；仿射函数的加权和仍是仿射函数：

```
Σᵢ αᵢ uᵢ(z) = ( Σᵢ αᵢ diag(γᵢ/σᵢ) Wᵢ ) z + Σᵢ αᵢ [ (γᵢ/σᵢ)⊙(bᵢ−μᵢ) + βᵢ ] = W̄ z + b̄
```

两边同作用 `exp_o`（同一确定性映射）即得逐点相等 ∎

**推论（数值稳定性）**：`exp_o` 的中间量 `a = √c‖v‖` 满足 `cosh(a)`、`sinh(a)` 在双精度下需 `a ≲ 709.8`，即 `‖v‖ ≲ 709.8/√c`。仿真 Exp 6：三种曲率下输入尺度 s ∈ [0.03, 20] 全范围等价误差 < 1e-8（实测最差 7.0e-12 @ c=1），与分析一致。

### 4.3 与欧氏 RepVGG / DBB 的公式对照

| 欧氏（RepVGG/DBB） | 双曲（本文） |
|---|---|
| 输入：欧氏特征图 `x` | 输入：流形点 `x ∈ H^n(c)`，先 `z = log_o(x)` |
| 3×3 卷积 `W⊛x+b` | 切空间仿射 `Wz+b` |
| 通道 BN | 逐坐标 BN（切空间） |
| 分支相加 `Σᵢ yᵢ` | 切空间和 `Σᵢ αᵢ uᵢ` |
| 1×1 卷积 zero-pad 进 3×3 中心 | diag 分支（对角线直接相加） |
| identity = 中心 1 的单位核 | identity = `W=I, b=0` + BN |
| DBB III：`F⁽²⁾ ⊛ TRANS(F⁽¹⁾)` | seq 分支 `W₂W₁` |
| DBB V：avgpool → 1/K² 深度核 | pool 分支 `P`（固定线性算子） |
| 部署：单 3×3 卷积 | 部署：单切空间仿射 + 一次 exp |

---

## 5. 可折叠性边界：为什么必须用切空间

### 5.1 判据

**折叠判据**：对分支输出做聚合后，`z ↦ log_o(聚合(各分支输出))` 必须是 z 的仿射函数。因为部署期唯一允许的单算子形态是 `exp_o(W̄z+b̄)`，取 `log_o` 后即仿射。切空间加权和满足；以下候选不满足。

### 5.2 负结果 1：Einstein 中点 / 洛伦兹质心聚合不可折叠

Einstein 中点（等权 w）有闭式（Hypformer 式 (4)、HNN++ 一致；也可经 Beltrami-Klein 坐标加权平均再提升得到）：

```
m(x₁,…,x_k) = ( Σᵢ wᵢ xᵢ ) / | ‖Σᵢ wᵢ xᵢ‖_L | ,   ‖v‖_L := √( −⟨v,v⟩_L )      (M1)
```

即"环境空间加权和 ÷ Lorentz 范数"。取两支 `x_A = exp_o(W_A z + b_A)`、`x_B = exp_o(W_B z + b_B)`、`m(z) = (x_A + x_B)/(2·|‖·‖_L|)`（c=1 的归一化写法）。

**为什么不可折叠**：设存在仿射 `(W̄,b̄)` 使 `exp_o(W̄z+b̄) = m(z)` ∀z，则 `log_o(m(z))` 应为 z 的仿射函数。但 `m(z)` 是 `exp_o`（含 cosh/sinh）与"除以范数"的复合，对 z 严格非线性；渐近地，`‖z‖→∞` 时 `x_A`、`x_B` 沿各自方向指数发散，范数归一化后的主导方向随 z 的方向非线性切换，`log_o∘m` 不可能处处仿射。

**数值证据（仿真 Exp 4）**：在 n=4、M=500 随机点做局部仿射最小二乘拟合 `log_o(m(z)) ≈ Az+b`：
- 切空间和聚合：拟合残差 RMS = 1.72e-16（仿射，可折叠）；
- Einstein 中点：拟合残差 RMS = 1.45e-3（非仿射，不可折叠）；
- 两种聚合的输出在流形上平均距离 0.242、最大 0.505（**不是数值噪声，是真正的不同算子**）；
- 交叉验证：本文 einstein_midpoint 实现 ≡ (M1) 闭式，最大差 2.2e-16。

**推论**：Hypformer 的线性注意力聚合、LResNet 的加权质心残差 `(w_x x + w_y f(x))/√(−K‖·‖_L)` 都属于这一族——它们是好聚合，但**不能**作为"训练多分支→部署单算子"的聚合；块内聚合必须用切空间和。

### 5.3 负结果 2：SO(1,n) 等距分支不可折叠

设分支为洛伦兹等距（boost×旋转，满足 `B'gB = g`，`g = diag(−1,1,…,1)`）。对两条等距分支：

1. **加权和不闭合**：`S = αB₁ + βB₂` 一般不满足 `S'gS = g`。仿真 Exp 5：单 boost 群误差 2.2e-16（是等距）、乘积 `B₂B₁` 8.9e-16（群闭合于复合）、而 `0.5B₁+0.5B₂` 群误差 0.24——**加权和不是等距**；更糟的是 `S·x` 的流形误差 0.67，即**环境仿射组合直接离开双曲面**（`‖Sx‖_L ≠ 1`）。RepVGG 的"核相加"在洛伦兹模型里连流形都不保持。
2. **单条等距分支的切空间表示非仿射**：`z ↦ f(z) = log_o(B₁ exp_o(z))` 若仿射，则 `B₁ = exp_o∘(仿射)∘log_o`，即 boost 被表示为切空间仿射——但直接检验（Exp 5）得局部仿射拟合残差 3.2e-2 ≠ 0，非仿射。原因：`exp_o` 含 `cosh/sinh`，`B₁` 混合时间/空间分量后 `log_o` 无法抵消非线性。

**推论**：SO(1,n) 层（Chen 2022 路线）适合做等距特征变换，但**不在可折叠家族内**。可折叠家族 = 切空间仿射，别无他选。

### 5.4 文献中其他"线性层"的折叠性质

| 候选 | 为什么不可折叠 | 出处 |
|---|---|---|
| FHNN：`f_x(M)=[√(‖Wx‖²−1/K)/(v'x)·v'; W]` | 时维修正项显式依赖输入 x，两支合并后须重新做时维重构，参数无法预相加 | FHNN 式 (1) |
| ILNN：`y_s=(1/√(−K))sinh(√(−K)v_k(x))` | 输出经 sinh 压缩，且 bias 是 gyro 加法 `y⊕b`（非欧氏 +） | ILNN 式 (8a–8c) |
| PT / Fréchet 迭代聚合 | 无闭式、需迭代求不动点；LResNet 报告其比闭式慢约 2000×，且 HCNN 消融中 PT/Möbius 聚合出现 NaN | LResNet、HCNN |
| HCNN 伪双曲 `√(‖x_s‖²−1/K)` 重建 | 重建是逐点非线性投影，多分支和 + 投影 ≠ 单分支投影 | HCNN |

---

## 6. 仿真验证（MATLAB）

位置：`models_RepH/Simulation/`。运行 `repvgg/run_repvgg.m`（原 `run_sim_main.m`，8 个实验）。输出 `results/results_summary.txt`、`results/toy_training_summary.txt`、`results/stability.png`、`results/training.png`。目录自 2026-12-09 起重组为 `core/`、`repvgg/`、`conv/`、`training/`、`results/` 子目录，完整目录树见 v2 文档《LRepVGG_v2_三任务改进与对比分析.md》§6。

代码清单（重组后的位置）：

| 文件 | 作用 |
|---|---|
| `core/exp_lorentz.m` / `core/log_lorentz.m` | (E1) / (E2) |
| `core/lorentz_dist2.m` | (E3) 平方距离 |
| `core/einstein_midpoint.m` | (M1) 闭式 Einstein 中点（BK 提升实现） |
| `core/lorentz_boost.m` / `core/lorentz_group_err.m` | SO(1,n) boost 与群误差检验 |
| `repvgg/fold_bn.m` | 引理 (L1) |
| `repvgg/repblock_init.m` | 训练期 4 分支初始化 |
| `repvgg/repblock_forward.m` | (T1) 训练前向 |
| `repvgg/repblock_fold.m` | (F1)(F2) 折叠 |
| `repvgg/repblock_deploy.m` | (T2) 部署前向 |
| `repvgg/run_repvgg.m` | Exp 0–7（原 `run_sim_main.m`） |

> 注：原 `run_toy_training.m` 已被 v2 的 `training/train_layers.m` + `training/run_training_ablation.m` 取代（玩具训练的原始输出仍保留在 `results/toy_training_summary.txt`、`results/training.png`）。v2 新增：`conv/`（任务 2 切空间卷积）、`training/run_repopt.m`（任务 3 Grad Mult）、`training/run_speed.m` / `run_speed2.m`（任务 1 速度与 mini-batch）。

### 结果（MATLAB R202x，双精度，`results_summary.txt` 原文）

```
--- Exp 0: exp_o / log_o round-trip and manifold constraint ---
  round-trip max err |log(exp(z))-z| : 2.220e-16
  manifold err |<y,y>_L + 1/c|     : 1.421e-14

--- Exp 1: multi-branch training == folded deploy (main result) ---
  n=16 c=1.0 N=200, 4 branches (full/diag/identity/seq), 3 with tangent BN
  max |y_train - y_deploy| abs : 1.776e-15
  max relative error          : 4.215e-16
  manifold err (train/deploy) : 7.105e-15 / 5.329e-15

--- Exp 2: parameter and MAC count ---
  trainable params : 928  (branches + BN gamma/beta)
  deploy params    : 272  (single W (n x n) + bias)
  param ratio      : 3.41x  -> deploy saves 70.7% of params
  train-forward MACs (N=200 samples): ~425600 ; deploy: 54400  (ratio 7.82x)

--- Exp 3: branches contribute (no-op guard) ---
  max |multi-branch - single(full)-branch| : 2.354e+00  (must be >> 0)

--- Exp 4: Einstein-midpoint aggregation cannot be re-parameterized ---
  Lorentz dist(tangent-sum, Einstein-midpoint): mean 0.2421  max 0.5051
  cross-check: midpoint == weighted-ambient-sum / Lorentz-norm, max diff 2.220e-16
  affine-fit resid (tangent-sum)  RMS : 1.718e-16   (affine -> ~0)
  affine-fit resid (midpoint)     RMS : 1.446e-03   (NOT affine -> no single-branch deploy)

--- Exp 5: Lorentz-isometry branches fail folding ---
  group err B1 (boost)      : 2.220e-16  (~0, isometry)
  group err B2*B1 (product) : 8.882e-16  (~0, group closed under composition)
  group err 0.5*B1+0.5*B2   : 2.412e-01  (>>0: weighted SUM of isometries is not an isometry)
  manifold err of S*x (ambient affine combo): 6.684e-01  (>>0: leaves the hyperboloid)
  affine-fit resid of z -> log_o(B1 exp_o(z)): 3.195e-02  (NOT affine: isometry branch is outside the foldable family)

--- Exp 6: equivalence error vs input scale and curvature ---
  c=0.1: rel err < 1e-8 over whole range (max 1.94e-14)
  c=1.0: rel err < 1e-8 over whole range (max 7.02e-12)
  c=10.0: rel err < 1e-8 over whole range (max 5.31e-13)
  (analytic overflow limit: ||v|| = 709.8/sqrt(c))

--- Exp 7: finite-difference gradient check (each branch gets gradient) ---
  |dL/d full.W(1,1) | = 3.996e-01
  |dL/d diag.w(1)   | = 2.468e-01
  |dL/d seq.W1(1,1) | = 3.018e-02
  |dL/d seq.W2(1,1) | = 1.342e-01
```

解读（按 AGENTS 规范逐项）：
- **Exp 1（主结果）**：训练/部署逐点等价误差 4.2e-16（机器精度量级），折叠前后均在流形上。**多分支训练与单仿射部署是同一个函数**。
- **Exp 2**：参数 −70.7%、前向 MAC −87%（7.82×），与 RepVGG 同量级的收益形态。
- **Exp 3（no-op 守卫）**：去掉其他分支后输出差异 2.35 ≫ 0——每条分支都真实参与。
- **Exp 4/5（负结果）**：见 §5.2、§5.3。
- **Exp 6（稳定性）**：三种曲率、输入尺度 30 倍动态范围内等价性稳定 < 1e-8；解析溢出界 `‖v‖=709.8/√c` 与实验一致。图见 `stability.png`。
- **Exp 7**：四条分支的参数均收到非零梯度（中心差分），被替换层梯度非零检查通过。

### 玩具训练（`toy_training_summary.txt`）

合成洛伦兹回归 `y*(z)=exp_o(W*z+b*)`，n=8、M=128、4000 步动量 SGD、5 种子、每模型预扫学习率（选得 lrA=0.02、lrB=0.05）：

```
  step     1: single 1.999e+00 (+-5.4e-01)   multi 4.645e+00 (+-7.6e-01)   ratio 0.43x
  step    87: single 1.087e-04 (+-3.2e-05)   multi 2.665e-04 (+-7.3e-05)   ratio 0.41x
  step  4000: single 1.998e-14 (+-0.0e+00)   multi 1.998e-14 (+-0.0e+00)   ratio 1.00x
```

结论（如实）：两模型都收敛到机器精度（2e-14），**多分支折叠不损害最优解**；但在本玩具里多分支收敛略慢（无 BN、无困难优化的线性目标下多分支只增加初始噪声）。这与 RepVGG 的机制一致——其训练收益来自 **BN 的非线性数据流 + 分支间梯度多样性**，需要带切空间 BN 的非凸真实任务才能体现。图见 `training.png`。

---

## 7. 与已有工作的关系（小结）

| 工作 | 关系 |
|---|---|
| RepVGG / DBB（CVPR 2021） | 本文折叠公式的欧氏原型（BN 吸收、分支相加、1×1/identity/seq/pool 五种分支的逐条对应） |
| RePaViT（ICML 2025） | "线性支路 + identity 合成"的现代变体，同样是切空间折叠的特例形态 |
| RepOptimizers（ICLR 2023） | CSLA + 常规优化器 ≡ 单算子 + Grad Mult；提示未来可把 LRepVGG 训练期替换为"单切空间仿射 + 梯度重定标" |
| FHNN / ILNN / LorentzNN | 双曲"线性层"三大路线；本文论证它们均不可折叠，唯一可折叠族是切空间仿射；LorentzNN 的 (W,b)↔V 互逆（训练后缓存）精神上与本文一致 |
| HCNN / Hypformer / LResNet | 伪双曲范式的空间运算+时维重建；Einstein 中点闭式 (M1)；加权质心残差——本文直接采用其中点公式做块间残差（§3.3），但证明其不可用于块内折叠聚合 |

---

## 8. 局限与后续工作

### 8.1 已知局限
1. **训练收益未在真实任务验证**：折叠等价性已证明；"多分支比单分支训得更好"在双曲空间是否成立（BN 在切空间是否仍提供 RepVGG 式的正则化）需真实数据实验——这是本方案成败的关键，也是明确标注的未决问题。
2. 仿真为 n≈16 的小型向量层，未做卷积核等价物（图像 patch 展开 + 切空间卷积）的实证；公式层面无差异（卷积仍是线性算子），但工程实现留待 PyTorch 版。
3. 曲率学习、跨曲率折叠、诱导聚合（tangent sum 与 gyro 平均的折中）未探索。

### 8.2 后续路线
- 实现 PyTorch 版 `LRepVGGBlock`（训练多分支 / 一键折叠），按本项目规范做部署折叠一致性（≤2e-4）、no-op 守卫、梯度非零检查；
- 在 CD 任务（LEVIR/SYSU/WHU/CDD）编码器上做受控消融：单分支 vs LRepVGG 多分支（同参数量级、test 选模口径统一）；
- 可选的 RepOptimizer 风格变体：训练期只保留单仿射层 + Grad Mult 张量，避免多分支显存。

### 8.3 接入 CASA-CD 的初步设想（不在本次范围）
编码器最后若干层替换为 LRepVGG 块（双图共享权重），特征经 `exp_o` 后在流形上做变化判别（Lorentz 距离 / 双曲分类器）；训练多分支、部署折叠后即为"单仿射 + 一次 exp/log"的轻量推理路径。

---

## 9. 参考文献

全部 PDF 位于 `models_RepH/docs/参考文献/`（索引见该目录 `README.md`），命名 `方法名（期刊/会议_年份）.pdf`：

1. RepVGG（CVPR_2021）— Ding et al., RepVGG: Making VGG-style ConvNets Great Again
2. Diverse Branch Block（CVPR_2021）— Ding et al., Diverse Branch Block: Building a Convolution as an Inception-like Unit
3. RepViT（CVPR_2024）— Wang et al., RepViT: Revisiting Mobile CNN From ViT Perspective
4. UniRepLKNet（CVPR_2024）— Ding et al., UniRepLKNet: A Universal Perception Large-Kernel ConvNet
5. RePaViT（ICML_2025）— Reparameterizable and Powerful Vision Transformer
6. RepOptimizers（ICLR_2023）— Ding et al., Re-parameterizing Your Optimizers rather than Architectures
7. FHNN（ACL_2022）— Chen et al., Fully Hyperbolic Neural Networks
8. HCNN（ICLR_2024）— van Spengler et al., Poincaré ResNet
9. Hypformer（KDD_2024）— Yang et al., Hypformer: Exploring Efficient Transformer Fully in Hyperbolic Space
10. LResNet（KDD_2025）— Hyperbolic Residual Networks
11. ILNN（ICLR_2026）— Hyperbolic Neural Networks via Linear Maps in Poincaré Ball
12. Lorentz-NN（arXiv_2026）— Lorentzian Neural Networks for Hyperbolic Representation Learning
13. UniRepLKNet-TPAMI（TPAMI_2025）— 附

> 各篇公式要点与"双曲移植断点"摘要见 `.tmp/papers_txt/summary_euclid.md`、`summary_lorentz.md`、`summary_hypagg.md`。
