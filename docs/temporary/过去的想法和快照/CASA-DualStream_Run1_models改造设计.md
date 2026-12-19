# CASA-DualStream / Run1：`models/` 双流解耦与双曲原型检索改造设计

- **日期**：2026-12-17
- **状态**：已实现、通过本地预检并完成服务器 Run1 实验（2026-12-18，8/8）；实现结果与下文早期草案的差异以 §13 和实际代码为准
- **代码基线**：实施前 HEAD `9387821`（`Rollback models to CASA-MinorGoal Run7 and archive CurvedTriOp Run1`）；随后按本设计将 `models/` 清理重写为干净简洁的 DualStream 版本（协议 `casa_dualstream_run1_v1`），旧 Run7/STRAC 代码保留在 git 历史
- **版本名称**：**CASA-DualStream / Run1**
- **代码/协议短名**：`DualStream-v1` / `casa_dualstream_run1_v1`
- **结论一句话**：丢弃旧 TAR 中 `concat(P,Q)` + `[ReLU(P−Q); ReLU(Q−P)]` 的非对称混融与局部块，改成**严格对称内容流 `M` + 反对称差分流 `Δ`，只对 `Δ` 做由粗到细传播**；用**两套独立的跨尺度双曲原型库**（guide 由 `Δ` 监督、同一组类别权重池化、每库 224 个原型）分别检索 `M` 和 `Δ`；几何分离只作为小权重正则（切空间正交 + 固定半径双曲间隔），最后用每尺度 `1×1 Conv([M′; Δ′])` 送入未改动的 DCR。

> 命名说明：`CASA-MinorGoal` 已有 Run1–Run13 / Run12R 历史归档，`CASA-Pyramid` 已有 Run14；为避免与历史 `CASA-MinorGoal / Run14` 混淆，本次新线命名为 **CASA-DualStream / Run1**。目录约定为：
>
> - 模型代码：`models/`
> - 训练脚本：`train_scripts/CASA-DualStream/Run1/`
> - 训练、验证、调度与结果收纳脚本统一在 `train_scripts/CASA-DualStream/Run1/`（不再单设 tools 目录）
> - 运行产物：`outputs/CASA-DualStream/Run1/`
> - 指标与设计快照：`docs/temporary/CASA-DualStream/Run1/models_and_metrics_CASA-DualStream_Run1.txt`

> 工作区提醒：当前仓库工作树已有大量与本设计无关的未提交修改/未跟踪文件（历史文档移动、`others/` 删除、`README_MoE.md`、仿真 `.mat` 等）。实现与提交时**只纳入本设计涉及的文件**，不要清理或带入无关改动。

---

## 1. 背景与问题

当前 Run7 主线（代码在 `models/`）是 `--tar-variant cg --module manifold`：

- TAR 每个尺度输出 `fused` 与 `difference`；`ChangeGateTARStage` 内部用 `concat(P,Q)` 生成内容，再对 `P,Q` 的局部对比特征做 `ReLU(P−Q)` / `ReLU(Q−P)` 后拼接得到 `difference`，用 gate 调制内容并局部混融，最后接 `RepLocalBlock`。
- HRA 的 `ManifoldContext` 只把 `difference` 池化成 KV 原型，query 来自 TAR 输出 `T`；`M` 没有独立的表示、编码器和检索库。
- 因此三个问题纠缠在一起：
  1. `M` 与 `Δ` 的构造不对称：内容分支 concat `P,Q`，差分分支正负 ReLU 拼接再 concat；共享/独立权重关系难归因。
  2. `Δ` 的跨尺度传播和“M 的跨尺度传播”没有分开；TAR 内部还有局部块和 gate 混融，局部纹理无法归因到 decoder。
  3. 只有一套 KV，且 KV 不含 M；无法做“M 检索 M 原型、Δ 检索 Δ 原型”的双曲跨尺度检索，也无法直接度量 M/Δ 在两套原型空间中的几何关系。

Run7 已有证据（同口径，`docs/temporary/models_and_metrics_CASA-MinorGoal_Run7/`）：`TAR_HRA` 的 SYSU F1 为 83.016 vs `CTRL` 81.392（+1.625 pp），但 LEVIR 90.713 vs 90.885（−0.172 pp）；`TAR_ONLY` / `HRA_ONLY` 均未在 LEVIR/SYSU 同时稳定超过对照；`prototype_pooling=lorentz` 单因子也低于切空间均值。结论是：下一步必须做**结构可拆、单因子可验证**的重构，而不是继续在旧 `TAR` 中叠加门控或更强的混合。

---

## 2. 目标与非目标

### 2.1 目标（CASA-DualStream / Run1）

1. **严格对称/反对称分解**：`M(P,Q)=M(Q,P)`、`Δ(P,Q)=−Δ(Q,P)`（分解模块级别，误差 ≤1e-6）。
2. **信息流彻底分开**：M 不经过 TAR 内部传播和局部混融；只有 Δ 做由粗到细传播；局部纹理只交给 DCR。
3. **双流双曲跨尺度检索**：224 个 M 原型 + 224 个 Δ 原型；独立 Q/K/V；guide 仍由 Δ 监督并有 guide loss；同一组类别权重池化两库。
4. **几何分离是正则，不是硬约束**：在原型切空间方向加 `L_orth`（正交/去相关）和 `L_sep`（固定半径双曲间隔）；权重从 0.01–0.05 小量开始调，不把全部 M/Δ 强制推到对跖点。
5. **DCR 输入融合**：每尺度 `T_s = Conv1x1([M′_s; Δ′_s])`（128→64），之后完全复用现有 `DCRDecoder.forward_pyramid`；主头、深监督、辅助头、detail head 不变。
6. **可复现与可验收**：保留旧 Run7 分支不回归；新模块具备换相对称测试、guide/投影梯度非零测试、γ=0 时 no-op 测试、部署折叠一致性（≤2e-4）与显存/吞吐测量。

### 2.2 非目标（Run1 明确不做）

- 不实现机制 A（固定半径球面化的基础几何约束）作为主方案；不实现机制 D（径向分层的独立曲率）或机制 E（平行移动/和乐）。
- 不在 v1 上像素级 token 间的全图 self-attention；只留原型 token 级轻量 self-attention 作为 Run2 可选。
- 不引入新的 backbone；仍用共享 MobileNetV2 的四尺度特征 `(24/32/96/320)`。
- 不改 `DCRDecoder` 主体结构；不改训练数据管线、评价指标和选择口径。
- 不改旧 `str_tar.py` / `hyperbolic_context.py` / `manifold_context.py` 的既有行为（新代码放在新文件，通过 `casa_net.py` 分派），保证 Run7 可一键复跑。
- 不做端到端相序交换不变性的强承诺（见 §8 与 §11 风险）；Run1 只强制分解阶段对称/反对称，以及上下文奇偶性设计不主动破坏该性质。

---

## 3. 总体结构

```
P_s, Q_s  ──► ψ_M^s(共享) ──► M_s = RMSNorm(0.5*(ψ_M^s(P_s)+ψ_M^s(Q_s)))       (偶)
   │            
   └─────────► ψ_Δ^s(共享) ──► Δ_s^0 = RMSNorm(ψ_Δ^s(P_s) − ψ_Δ^s(Q_s))        (奇)
                                    │
                                    ▼  仅 Δ 传播：Δ_s = Δ_s^0 + Up(Δ_{s+1})
                                   
M_s ────────────────┐      Δ_s ─────┴────────────┐
                     │                           │
              guide(|RMSNorm(Δ_s)|)  (1×1, 共享) ──►  p_s = σ(g_s),  w_s^+ = p_s, w_s^− = 1−p_s
                     │                           │
                     ▼                           ▼
        P^M_{s,k} = pool_grid(M_s, w_s^k)   P^Δ_{s,k} = pool_grid(Δ_s, w_s^k)
        (224 M 原型)                        (224 Δ 原型)
                     │                           │
      Q^M, K^M, V^M (独立)               Q^Δ, K^Δ, V^Δ (独立)
        M_s──►Q^M=W_Q^M \hat M_s           Δ_s──►Q^Δ=W_Q^Δ \hat Δ_s
        距离：−d_L²/(2τ²)+log support+b  (每流、每尺度可学习温度)
        读出：U^X_r = W_O^X( gate(|X|,|h|,pos) ⊙ (h_r^X − mean_hw h_r^X) )
        M′_s = M_s + γ^M_s ⊙ U^M_s         Δ′_s = Δ_s + γ^Δ_s ⊙ U^Δ_s
                     │                           │
                     └─────────────┬─────────────┘
                                   ▼
                     T_s = Conv1x1([M′_s ; Δ′_s])   (128→64，每尺度独立，无 bias)
                                   │
                         DCRDecoder.forward_pyramid([T_1..T_4])
                                   │
                    主 1×1 head（+ 既有深监督 / detail head）
```

- 尺度索引 `s=1..4` 对应 encoder stage 1–4：通道 `c_s=[24,32,96,320]`，空间为 `64²/32²/16²/8²`（256 输入、stride 4 起步时的对应尺度；实现沿用 `MultiScaleTAR` 的枚举顺序，`s=4` 最粗）。
- 空间 grid 沿用现有 `FLAT_GRIDS=(8,4,4,4)`，每尺度每类 token 数 `[64,16,16,16]`；每库 `2×(64+16+16+16)=224` 个原型；全图 query token 总数 `5440`。
- `1` 个共享 `heads=1, head_dim=32` 头（与 Run7 默认一致）；支持 `--dual-heads` 扩展到 `heads>1` 时 `head_dim=32//heads`。

---

## 4. 详细设计

### 4.1 统一的对称/反对称分解（新文件：`models/model/dual_tar.py`）

设两时相输入特征为 `P_s,Q_s ∈ R^{B×c_s×H_s×W_s}`，`d=64`。

**共享权重规则**：M 与 Δ 各自拥有一套双时相共享的 `1×1` 线性投影（`P` 与 `Q` 走同一个 module），但 M 与 Δ 之间**不共享**投影权重（`ψ_M^s ≠ ψ_Δ^s`），以便内容/变化分别编码。

```
ψ_M^s : Conv2d(c_s, d, kernel=1, bias=False)   # shared across P,Q
ψ_Δ^s : Conv2d(c_s, d, kernel=1, bias=False)   # shared across P,Q

M_s   = RMSNorm_d( 0.5 * (ψ_M^s(P_s) + ψ_M^s(Q_s)) )
Δ_s^0 = RMSNorm_d( ψ_Δ^s(P_s) − ψ_Δ^s(Q_s) )
```

- **归一化**：v1 用无偏置 RMSNorm（`y = x * γ / sqrt(mean(x²)+eps)`，每个输出通道一个可学习尺度，无 bias）。
  - 不用 `BatchNorm2d`：running mean/bias 在 train/eval 下会破坏严格反对称；若复用 BN 必须去掉 affine bias 且不保留非零 running mean，不推荐。
  - 不在分解中使用 `ReLU` / `SiLU` / `concat` / 局部块；`RMSNorm` 对 Δ 是奇函数（实现后需用两时相交换测试验证）。
- **可选对称乘积项**（默认关闭，留开关以后再试）：
  `M_s += Conv1x1_d( ψ_M^s(P_s) ⊙ ψ_M^s(Q_s) )`，该 1×1 无 bias，保持换相不变。
- **可选输入局部对比**：若 Δ 对光照/曝光敏感，可在 `ψ_Δ^s` 前加共享的 `LocalContrast(7)` 作为单因子消融；v1 默认关闭（局部纹理交给 DCR）。
- **Δ 由粗到细传播**（只对 Δ，M 不传播）：
  ```
  Δ_4 = Δ_4^0
  Δ_3 = Δ_3^0 + Up(Δ_4)
  Δ_2 = Δ_2^0 + Up(Δ_3)
  Δ_1 = Δ_1^0 + Up(Δ_2)
  ```
  - `Up` 默认用双线性 2× 上采样（`F.interpolate(..., scale_factor=2, mode="bilinear", align_corners=False)`），**无参数**；如后续发现尺度错位，可换不带 bias 的 1×1 + up，仍保持奇性。
  - 不再用旧 `cg` 中 `d3=d3+up(d4); d2=d2+up(d3); d1=d1+up(d2)` 以外的新内容混融；传播只在 Δ 上发生，且 TAR 不输出 gate/局部块/混合 `fused`。
- **模块接口**：
  - `DualDecompositionStage(in_channels, dim=64)`：返回 `(M_s, Δ_s^0)`；
  - `MultiScaleDualTAR(in_channels=(24,32,96,320), dim=64)`：`forward(pre_feats, post_feats)` 返回 `(M_list, Δ_list)`，`M_list=[M_1..M_4]`、`Δ_list=[Δ_1..Δ_4]`（均已传播完毕）；向后兼容的 `switch_to_deploy()` 无需做折叠（全部是 1×1/逐元素/RMSNorm/插值）。
  - 不产生 `edge_logits`（Run7 的 cg edge 支线 v1 不启用；如需要，Run2 再作为独立辅助头挂到 Δ 或 DCR，避免混入分解）。
  - 输入 `P_s,Q_s` 顺序严格按“前时相 / 后时相”；交换测试 `forward(Q,P)` 对 M 相同、Δ 取负。

**参数预算（实现后以 preflight 实测为准）**

| 组件 | 参数量（train=deploy） | 说明 |
|---|---:|---|
| `ψ_M^s` 四级 1×1 | 30,208 | `64×Σc_s = 64×472` |
| `ψ_Δ^s` 四级 1×1 | 30,208 | 同上 |
| RMSNorm ×2×4 | 512 | 每尺度每流 64 维 γ，无 bias |
| 可选对称乘积项 | 0（默认关）/4,096 | 开时每尺度 64×64 |
| 可选 `LocalContrast` | 0 | 无参数 |

> 旧 `cg` TAR 的 `content/difference/gate/block/edge` 参数在新 dual 分支中完全不构造；新分支只构造上表模块。

### 4.2 上下文：双流双曲原型检索（新文件：`models/model/layers/dual_stream_context.py`）

#### 4.2.1 输入归一化与 guide

- 对 TAR 输出逐尺度做无偏置 RMSNorm：
  `\hat M_s = RMSNorm(M_s)`，`\hat Δ_s = RMSNorm(Δ_s)`。
- **guide 输入**：默认取 `|\hat Δ_s|`（逐元素绝对值）送入跨尺度共享的 `Conv2d(64,1,1)`，输出 1 通道前景 logit `g_s`：
  ```
  g_s = guide( |\hat Δ_s| )       # B×1×H_s×W_s
  p_s = σ(g_s)                    # 前景概率
  w_s^{fore} = p_s ; w_s^{back} = 1 − p_s
  ```
  - **为何取 `abs`**：换相时 `Δ_s→−Δ_s`，只有偶函数能保持 `p_s` 不变；否则换相后 guide 概率会不对称，类别权重和原型都会漂移。仍满足“guide 由 Δ 预测 + guide loss 监督”。保留 `--dual-guide-input {abs,raw}` 开关，`raw` 仅作对照。
  - guide 监督沿用现有 `guide_loss(aux["guide_logits"], target)`（1 通道逐尺度 BCE 求和），总损失权重沿用 `--guide-weight` 默认 0.1；`aux["guide_logits"]` 仍为 4 个尺度的 tuple，保持训练器接口兼容。
- **class support / log 先验**：
  - 复用 `HyperbolicContext.class_support` 的 mass 口径（`support_mode="mass"`），从 `p_s` 计算每尺度每类每 grid cell 的参与质量，取 `log(support + eps)` 加到 attention logits；
  - 可选 `--dual-support {mass,learned}`：`learned` 时每流增加一个 `Conv2d(64,2,1)` support 先验头（与 Manifold 的 support head 同构），默认 `mass` 不加参数；
  - 支持 `support_mode="cell"/"pixel"/"none"` 作为单因子消融（实现时直接复用现有 `support_term` 逻辑）。

#### 4.2.2 双库原型池化

对每个尺度 `s`、类别 `k∈{fore,back}`、grid 尺寸 `(g_s,g_s)`（`g_s=8,4,4,4`）：

```
P^M_{s,k} = class_weighted_cell_pool( \hat M_s, w_s^k, g_s )      # (B, 64, g_s, g_s)
P^Δ_{s,k} = class_weighted_cell_pool( \hat Δ_s, w_s^k, g_s )      # (B, 64, g_s, g_s)
```

- 两库使用**同一组** `w_s^k`（来自 Δ 的 guide），每库 token 数 `N_key = 2×(64+16+16+16)=224`。合并空间维度后，M 库与 Δ 库各有形状 `(B, 224, 64)` 的原型。
- 池化方式与现有 `class_pooling.py`/`pyramid_context.py` 的 `pool_features` 同构：按网格做权重归一化空间池化（分母加 eps），保留类条件网格统计；`cell`/`mass` 的细节与 Run7 一致。
- **原型几何**：默认在切空间取原型均值（`prototype_pooling="euclidean"`），不把池化本身改成 Lorentz 重心；`--dual-prototype-pooling {euclidean,lorentz}` 保留单因子开关（Run7 已显示 `lorentz` 池化有负收益，v1 默认 euclidean）。
- `--dual-kv-hierarchy` v1 固定 `flat`（224）；nested 留作 Run2 消融，不在 Run1 引入。

#### 4.2.3 独立 Q/K/V 与双曲注意力

两流使用**完全独立**的四组投影（`Q/K/V/O`）：
- 每流 `proj_Q^X: Conv1x1(64→32, bias=False)`；query 只来自当前尺度的本流像素特征：
  `q_r^{X} = proj_Q^X(\hat X_r)`，其中 `X∈{M,Δ}`、`r=1..4`；
- 每流 `proj_K^X: Conv1x1(64→32, bias=False)`、`proj_V^X: Conv1x1(64→32, bias=False)`，作用于该流全部 224 个跨尺度原型 token：
  `k^X = geometric_point(proj_K^X(P^X))`（先按 head_dim=32 做 `lift(x/√32)`，复用 `lorentz_ops.lift`/`acosh1p_squared` 的几何约定；详见下）；
  `v^X = proj_V^X(P^X)`（留在切空间/欧氏用于加权聚合）。
- 每流输出 `proj_O^X: Conv1x1(32→64, bias=False)`。

**logits**（每流每 query 尺度对全部 224 个源尺度原型）：

```
ℓ^X_{r→(s,k)}(i) = − d_L(q_r^X(i), k_{s,k}^X)^2 / (2 τ_{r,X}²)
                   + log(support_{s,k}) + scale_bias^X_{s,r}
α = softmax_{s,k}(ℓ)                       # 每个 query token 对 224 个原型
h_r^X(i) = Σ_{s,k} α_{s,k}(i) v_{s,k}^X
```

- `d_L` 为曲率 −1 Lorentz 测地平方距离（复用 `models/model/layers/lorentz_ops.py` 的 `lift`、`pairwise_squared_distance`/`acosh1p_squared`）。`q/k` 用 `geometric_point` 的 `lift(x/√head_dim)` 约定，与现有 HRA 保持同尺度。
- **温度**：每流一组可学习 `raw_temperature`（初值使 `τ_base=0.5`）+ 每流每 query 尺度 4 个 `scale_log_temperature`（零初始化）；`τ_{r,X}=softplus(raw_temperature_X)·exp(scale_log_temperature_{r,X})`。等价于 Run7 的“基础 τ + 尺度可学习偏移”，但两流独立。
- **尺度偏置**：每流 `scale_bias^X` 形状 `(4_source, 4_query)`（`heads=1`；若多头则每头一组），零初始化，仅用于源/查询尺度路由，不参与几何距离。
- **值聚合**：默认 `aggregate_mode="euclidean"`（对 `v` 做加权均值），保留 `--dual-aggregate {euclidean,lorentz}` 单因子开关；`lorentz` 时对 V 作固定半径/提升后按 Klein/Lorentz 重心聚合，复用 `lorentz_ops.minkowski_barycenter`（实现需保证零参数/低参数，不改变 `heads` 语义）。Run7 已提醒双曲聚合并非默认更优，v1 以欧氏聚合为基线，把双曲聚合列为单因子消融，不预先假设它有效。
- **空间读取**（沿用旧 HRA 的门控残差思路，但每流独立）：
  ```
  \bar h_r^X = mean_{h,w} h_r^X
  d_r^X = h_r^X − \bar h_r^X
  G_r^X = σ( Conv1x1_no_bias( [ |\hat X_r| , |h_r^X| , pos_r ] ) )   # 每流 1 通道门
  U_r^X = proj_O^X( G_r^X ⊙ d_r^X )                                  # 64 通道
  \hat X'_r = \hat X_r + γ_r^X ⊙ U_r^X
  X'_r = unnorm? → 直接以 \hat X'_r 作为输出（或按原尺度 norm 逆变换；见下）
  ```
  - 为保持奇偶性：Δ 流的 `gate` 输入只用绝对值/模长等偶量（上面 `|Δ|`、`|h|`、位置坐标）；`proj_O` 无 bias；因此 `U^M` 为偶、`U^Δ` 为奇；`γ` 每流每尺度独立 64 维向量，**零初始化** → 初始时 `M'_s=M_s, Δ'_s=Δ_s`，模块对下游完全 no-op。
  - 简化实现：直接对归一化域的 `\hat X` 做残差并输出 `X'_r = \hat X_r + γ_r^X⊙U_r^X`（DCR 输入前的 `1×1` 融合会吸收尺度缩放）；若要保持与旧 HRA 一致的物理尺度，可在残差后乘回原 RMSNorm 的尺度（实现时用单元测试检查数值尺度，默认推荐直接输出归一化域结果，更稳定）。
  - v1 **不包含**旧 `ManifoldContext` 的 `level`/`local_dw` 额外通路，也不在 TAR 内做 local block；局部纹理交给 DCR。若后续需要局部细节，在 DCR 输入端加独立 `DetailStem` 做 Run2 消融，不与 M/Δ 检索耦合。
  - 位置通道：沿用 `ManifoldContext.position_channels` 的 `x,y` 坐标编码（每 query 尺度 2 通道）；v1 不引入 `scale` 或 `occupancy` 高维通道。`|h|` 即聚合结果绝对值，维持 gate 的奇偶性。

- **返回 / aux**：
  - `DualStreamContext.forward(M_list, Δ_list, return_aux=False)` 返回 `(M'_list, Δ'_list, aux)`；
  - `aux` 至少包含 `guide_logits` (4 个尺度，保持与 trainer 的兼容)、`dual_geom` 字典（`cos2`, `sep_dist`, `sep_violation`, `support`, `tau`）；
  - `diagnostics()` 返回每流每尺度的原型范数、cos²分布、margin violation、注意力熵、门控均值、γ 范数、support 熵；训练/部署不改变前向数值（全部 eval 确定性模块，无 dropout、无 BN）。

#### 4.2.4 几何分离正则（机制 B）

在每尺度、每类的原型 token 上定义配对（默认同尺度同类别同空间 grid cell；每库共 224 对；若 cell 对应不稳定，可加 `--dual-geo-pair {cell,global}` 先退化为每尺度每类全局池化原型，此时 8 对）：

```
u^M_{s,k} = P^M_{s,k} / max(||P^M_{s,k}||_2, ε)
u^Δ_{s,k} = P^Δ_{s,k} / max(||P^Δ_{s,k}||_2, ε)
cos = clamp( <u^M, u^Δ>, −1, 1 )
L_orth = mean( cos² )                         # 配对切空间正交/去相关
```

固定半径双曲点映射（曲率 −1 Lorentz 模型，`r>0`，默认 `r=1.0`）：

```
L_r(u) = ( cosh r , sinh r · u )              # u 为单位切向量，||u||=1
d_L(x,y) = arcosh( −<x,y>_L ),  <x,y>_L = −x0·y0 + x·y
d_pair = d_L( L_r(u^M), L_r(u^Δ) )
     = arcosh( cosh²r − sinh²r · cos )        # 数值实现 clamp 到 ≥1+eps
L_sep = mean( ReLU( m − d_pair )² )           # 或 hinge 一次方，v1 用平方
```

- 默认 `r=1.0`, `m=0.5`, `λ_orth=0.02`, `λ_sep=0.02`（建议范围 0.01–0.05，按 val 调；不直接把 `m` 设到 `2r` 强迫对跖点）。
- 正则只对池化原型方向计算；建议**对 class weights `w_s^k` 做 `detach()`**，使几何正则只塑形特征/原型方向，不反向操纵 guide 的类别分割；guide 仍由 guide BCE 和主损失驱动。
- 总损失（训练器侧）：
  ```
  L = L_main (BCE+Dice, 4 尺度深监督)
      + λ_guide · L_guide (默认 0.1)
      + λ_orth · L_orth
      + λ_sep · L_sep
      + 既有可选 detail / edge / retrieval 项（v1 默认 edge 关）
  ```
- `L_orth` 对换相对称不敏感（`cos²`）；**`L_sep` 使用有符号方向，对换相（Δ→−Δ）会选一个方向偏好**。这是设计上有意保留的注意点（见 §11 Risks）：Run1 固定数据的前/后时相顺序、不做画幅相序交换增广，故训练目标一致；若后续引入相序交换增广或要求端到端正反向等价，需改用符号不变版本（例如对 `|cos|` 定义投影类距离，或先用 `L_orth` 作为主几何项）。
- 数值稳定性：`cos` clamp `[-1+ε,1-ε]`，`arcosh` 输入 clamp `≥1+ε`；原型范数不参与分母时可设 eps=1e-6（fp32）；权重 `λ` 使用 float，记录到 manifest。

#### 4.2.5 DCR 输入融合

每尺度独立一个 `1×1` 卷积（无 bias、无归一化、无激活）：

```
T_s = Conv1x1( concat([M'_s, Δ'_s], dim=1) )      # 128 → 64
```

- 参数量：`4 × 128 × 64 = 32,768`（train=deploy；1×1 原生结构，无训练专用分支，不需要折叠；如希望进一步合并到 DCR 的首个 `1×1`，可在实现中作为可折叠等价变换验证，不在 v1 强制）。
- 之后直接调用现有 `DCRDecoder.forward_pyramid([T_1,T_2,T_3,T_4])`；沿用 `build_decoder(dim=64, use_aux=True, use_residual=True, variant=decoder_variant)`。保持现有 `--decoder-variant {reparam,plain,none}` 和深监督、detail head 不变。
- 可选消融（非默认）：`--dual-fuse-abs` 将 Δ 分支先取 `|Δ'|` 再 concat。这会让 DCR 输入在换相时严格不变（端到端对称），但改变“有符号差分进入 DCR”的原方案；只在需要验证端到端对称性或 Run2 对照时使用，默认保持 `[M'; Δ']`。

### 4.3 `CASANet` 接入（修改：`models/model/casa_net.py`）

新增构造参数（建议名）：

```python
CASANet(
    ...,
    module="dualstream",              # 新增枚举值
    dual_context="bank",              # none | bank
    dual_guide_input="abs",           # abs | raw
    dual_prototype_pooling="euclidean",
    dual_aggregate="euclidean",
    dual_support="mass",
    dual_orth_weight=0.02,
    dual_sep_weight=0.02,
    dual_sep_margin=0.5,
    dual_sep_radius=1.0,
    dual_temp_init=0.5,
    dual_fuse_abs=False,
    ...
)
```

- `__init__` 分派：
  - `module == "dualstream"`：不构造旧 `MultiScaleTAR`，构造 `self.dual_tar = MultiScaleDualTAR((24,32,96,320), dim=64)`；`self.context` 按 `dual_context` 构造 `DualStreamContext(...)` 或 `NoneIdentity`（`none` 用于 `DUAL_BASE` 对照）；构造 `self.fuse = nn.ModuleList([Conv2d(128,64,1,bias=False) for _ in range(4)])`；`self.decoder = build_decoder(...)`；`self.head = nn.Conv2d(64,1,1)`；`detail_head` 复用现有逻辑。
  - 其他 `module` 保持原路径（不修改旧 `MultiScaleTAR`/`HyperbolicContext`/`ManifoldContext`）。
- `_decode(a, b, return_aux=False)`：
  1. encoder 输出 `features_a, features_b`；
  2. `M_list, delta_list = self.dual_tar(features_a[1:], features_b[1:])`；
  3. 若 `dual_context=="bank"`：`Mp_list, dp_list, aux = self.context(M_list, delta_list, return_aux=return_aux and self.training)`；`aux["guide_logits"]`、`aux["dual_geom"]` 合并；若 `none`：`Mp,dp = M,delta`，不产生 guide logits（训练时无 guide loss；对照臂需在 manifest/协议里注明）；
  4. 若 `dual_fuse_abs`：`delta_in = [d.abs() for d in dp_list]`；否则 `delta_in = dp_list`；
  5. `enhanced = [self.fuse[i](torch.cat([Mp_list[i], delta_in[i]], dim=1)) for i in range(4)]`；
  6. `pyramid = self.decoder.forward_pyramid(enhanced)`；主 logits / 多尺度深监督 / detail head 输出与原 `forward` 约定一致（`forward` 返回 4 级上采样概率；`return_aux=True` 返回 logits + aux）。
- `switch_to_deploy()`：对旧 `self.tar`/`self.decoder` 做 fold；dualstream 下 `dual_tar` 全是 1×1/逐元素/RMSNorm/插值，`fuse` 是原生态 1×1，无需 operation 替换，但必须执行 `verify_deployment` 检查（max|Δlogit|≤2e-4，二值输出零像素差）并写 `deploy_check.json`。
- `diagnostics()`：返回 context 的 `last_diag`（每流每尺度 `cos2_mean`, `sep_dist_mean`, `sep_violation_frac`, `tau`, `gate_mean`, `gamma_norm`, `support_entropy` 以及原型范数、attention entropy 等）。
- 其他集成点：`__init__` 中 `context_seed` 的 `fork_rng`、`context_heads`、`support_mode`、`kv_hierarchy`、`edge_supervision` 等旧参数在 dualstream 下不再传递（入口校验禁止旧 `tar_variant`/`edge_weight` 与 dualstream 混用，直接报清晰错误）；`profile_CASA.py`/`evaluate_auxiliary` 按 `module` 分派兼容。

### 4.4 训练器接入（修改：`models/train_CASA.py`）

1. **协议与 manifest**：
   - 新增 `PROTOCOL_DUAL = "casa_dualstream_run1_v1"`；当 `--module dualstream` 时写出并校验该协议；旧 Run7 协议保持 `casa_minor_run7_manifold_pooling_v1` 不变，避免破坏已有归档复现。
   - manifest 必须增加记录：`module="dualstream"`，`dual_context`、`dual_guide_input`、`dual_prototype_pooling`、`dual_aggregate`、`dual_support`、`dual_orth_weight`、`dual_sep_weight`、`dual_sep_margin`、`dual_sep_radius`、`dual_fuse_abs`、`dual_heads`、`dual_temp_init`；以及原有 `selection_split`、`independent_test`。
2. **CLI 新参数**（与现有 argparse 风格一致）：
   - `--module` choices 增加 `dualstream`（并保留现有 choices）；
   - `--dual-context {bank,none}` 默认 `bank`（`none` 用于分解+DCR 基线）；
   - `--dual-guide-input {abs,raw}` 默认 `abs`；
   - `--dual-prototype-pooling {euclidean,lorentz}` 默认 `euclidean`；
   - `--dual-aggregate {euclidean,lorentz}` 默认 `euclidean`；
   - `--dual-support {mass,learned,cell,pixel,none}` 默认 `mass`；
   - `--dual-orth-weight` 默认 `0.02`、`--dual-sep-weight` 默认 `0.02`、`--dual-sep-margin` 默认 `0.5`、`--dual-sep-radius` 默认 `1.0`；
   - `--dual-fuse-abs` store_true；
   - `--dual-heads` 默认 `1`；`--dual-temp-init` 默认 `0.5`；
   - `--dual-geo-warmup-steps` 可选，默认 0；大于 0 时 λ 在前 N step 线性 warmup（防止随机原型早期几何项扰动；推荐曲线在 val 上确认）。
   - 参数校验：`--module dualstream` 时禁止 `--tar-variant` 显式非默认值（或直接忽略并记录）；`--edge-weight` 必须为 0；`--guide-weight` 默认沿用 0.1。
3. **损失函数**：
   - 保留 `loss_function`、`training_losses` 主接口；新增可选参数 `dual_orth_weight`, `dual_sep_weight`，从 `aux["dual_geom"]` 计算 `L_orth`/`L_sep` 并加入 total；`guide_terms` 继续读取 `aux["guide_logits"]`。
   - 若 `dual_context=="bank"` 但 `aux` 缺少 `dual_geom`，直接报错而不是静默跳过；若权重为 0，不改变计算图（可通过 if weight>0 跳过，但测试需覆盖）。
   - 返回的 auxiliary scalar 中记录 `orth_loss`、`sep_loss`、`sep_violation` 等，训练日志可观测。
4. **评估/辅助函数**：
   - `evaluate_auxiliary` / `evaluate` 中对 `dualstream` 走同一 `model(tar,return_aux=True)` 路径；无需单独的旧 `module difference/manifold` 兼容分支；注意 `model.tar` 属性在 dualstream 下改为 `model.dual_tar`，所有引用 `model.tar` 的脚本（`probe_*`、`profile_CASA.py`、诊断脚本）需增加属性兼容或别名。
   - 建议给 `CASANet` 保留 `self.tar = self.dual_tar` 别名仅用于通用诊断，但明确其返回 tuple 形状不同，调用方需按 `module` 判断。
5. **旧路径回归**：修改完成后，用 Run7 新协议外的短 smoke 测试确认原 `--module manifold --tar-variant cg` 与 `--module none --tar-variant cg` 能正常构造/前向，且参数计数与 `models/README.md` 速查表一致。

### 4.5 文件级改造清单

| 文件 | 操作 | 内容 |
|---|---|---|
| `models/model/dual_tar.py` | **新增** | RMSNorm（无偏置）、`DualDecompositionStage`、`MultiScaleDualTAR`（对称 M / 反对称 Δ、仅 Δ 传播、可选对称乘积项） |
| `models/model/layers/dual_stream_context.py` | **新增** | `DualStreamContext`、双库池化/224 原型、独立 Q/K/V/O、双曲打分、gate readout、guide、`DualStreamFusion`（或 `fuse` 层）、`L_orth`/`L_sep` 计算函数 |
| `models/model/casa_net.py` | **修改** | 新增 `module="dualstream"` 分派、构造参数、`_decode`、`forward` 输出、`switch_to_deploy`、`diagnostics`、`tar` 兼容别名 |
| `models/train_CASA.py` | **修改** | 新协议、CLI 参数、校验、`training_losses`/aux 损失项、manifest、评估分派 |
| `models/model/str_tar.py` | **不改** | 保留 Run7 TAR（`cg` 等）可复现；新代码不依赖其内部改动 |
| `models/model/str_dcr.py` | **不改** | 直接复用 `DCRDecoder.forward_pyramid` 与 `build_decoder` |
| `models/model/layers/hyperbolic_context.py` / `manifold_context.py` / `lorentz_ops.py` | **不改**（仅 import 复用 helper） | 旧模块保持；若需共享无偏置 RMSNorm 可放入 `dual_stream_context.py`/`dual_tar.py` 避免改旧文件 |
| `models/test_dualstream.py`（或按现有测试拆成 `test_dual_tar.py` + `test_dual_stream_context.py`） | **新增** | 换相对称、形状、零初始化 no-op、梯度、损失、几何单调性、部署一致性 smoke |
| `models/README.md` | **后续更新（实现完成后）** | 新增 DualStream 开关、TAR 结构表、参数速查、协议与实验记录入口 |
| `models/SOURCES.md`、`models/HYPERBOLIC_DESIGN.md` | **后续更新** | 说明对称/反对称分解、双流双曲检索与几何正则来源/差异 |
| `train_scripts/CASA-DualStream/Run1/*` | **后续新增** | 训练脚本/prepare/pipeline；实现前先生成 `--help` 与预检，不先启动训练 |
| `tools/CASA-DualStream/Run1/*` | **后续新增** | 日志整理、指标表、诊断/源快照工具 |
| `docs/temporary/CASA-DualStream/Run1/models_and_metrics_CASA-DualStream_Run1.txt` | **已完成** | 指标与代码 TXT 快照（2026-12-18） |

---

## 5. 参数、计算与显存预算

以下为按设计公式的**实现预算估算**（精确值以 `profile_CASA.py`/preflight 实测为准；按现网 `models/README.md` 的 `train/deploy` 统计方法报告）：

### 5.1 新增模块参数（不含旧 TAR/HRA 删除项）

| 模块 | 参数量（train=deploy） | 计算 |
|---|---:|---|
| `MultiScaleDualTAR` | ≈60,928 | 两级 1×1（4 尺度）+ RMSNorm + Δ 插值传播 |
| `DualStreamContext`（bank, heads=1, mass support） | ≈17,711 | guide 1×1、两流 Q/K/V/O、gate、温度/偏置、γ |
| 其中：Q/K/V/O 两流 | 16,384 | 每流 4×`Conv1x1(64↔32, bias=False)` |
| `DualStreamFusion`（每尺度 1×1 128→64） | 32,768 | 纯 1×1，原生可部署 |
| **新增合计（近似）** | **≈111,407** | 另加后文实装时去掉的旧 `cg` TAR 与旧 `ManifoldContext` 参数 |

- 对照 Run7 `cg + manifold` 整网（`models/README.md`）：train 2.111283 M / deploy 2.061664 M。DualStream 实现后必须在 `models/README.md` 与 preflight 中给出整网 train/deploy 精确差值，并分别报告 `DUAL_BASE`（无 context）与各带 context 臂的参数，避免用“参数量更少/多”代替结构评估。

### 5.2 主要新增张量与计算（B=1，256 输入）

- 全图位置数：`Σ_s H_s W_s = 64²+32²+16²+8² = 5440`。
- 原型 token 数：每库 `2×(64+16+16+16)=224`，两库合计 448。
- 每库注意力 logits：`5440×224 = 1,218,560` 个标量（fp32 约 4.9 MB/图；两库约 9.8 MB，训练反传另计梯度与激活）。
- 注意力打分与聚合 MAC（每库，head_dim=32）：打分 `5440×224×32 ≈ 39.0 M`，值聚合同量级 `≈39.0 M`；两库约 `156 M MAC`；Q/K/V/O 投影约 `2×[2×5440×64×32 + 2×224?]` 合计约 `44 M MAC`。
- 检索总增量约 `0.2 G MAC` 量级（两库相对单库约 2×，具体以 `profile_CASA.py` 实测 Thomson）；`Fusion` 约 `5440×128×64≈44.6 M MAC`。
- 显存风险：两库 logits + softmax 中间量使训练峰值显存高于 Run7；预检需测 `peak memory`，若超出 GPU 预算，优先减 `batch_size` 或使用 `torch.utils.checkpoint` 分尺度，不要减少 query 位置（保持完整 Q=5440 是本项目约束）。

---

## 6. 训练协议与实验矩阵

### 6.1 口径

- 数据、划分、优化器、epoch、batch size、学习率、数据增广、`--selection-split` 与 Run7 对照严格一致；manifest 记录 `selection_split` / `independent_test`。若 `selection_split=test`，结果必须标注“test 参与选模”，不可称独立盲测。
- 每个新臂必须报告（项目 AGENTS 约定）：训练/部署参数、部署折叠一致性（≤2e-4）、no-op 守卫、被替换层梯度非零、test 侧 per-image TP/FP/FN；缺一不算跑过。
- 先 LEVIR + SYSU（与 Run7 证据直接可比），通过后再扩展到 WHU / CDD；Run1 默认在全部 4 个数据集上跑前请按 GPU 预算确认队列。
- 不重复启动队列；GPU 被占用时排队等（沿用 `.codex/SERVER.md` 约定）。

### 6.2 Run1 推荐单因子臂（以 Run7 `CTRL` 与 `TAR_HRA` 为外部对照）

| 臂名 | 配置 | 目的 |
|---|---|---|
| `A0_CTRL` | Run7 `CTRL`（`module=none, tar_variant=cg, decoder=reparam`），可直接复用旧权重/指标 | 外部基线 |
| `A1_DUAL_BASE` | `module=dualstream, dual_context=none`（M/Δ 分解+传播+Fusion→DCR） | 检验“新分解本身”相对旧 cg 的收益/损失 |
| `A2_DUAL_RET` | `A1 + dual_context=bank`，`λ_orth=λ_sep=0`，euclid 池化/聚合，`guide_input=abs` | 检验双库检索本身 |
| `A3_DUAL_RET_LORENTZ` | `A2 + dual_aggregate=lorentz`（单因子） | 测双曲聚合是否在这次双库里有效（不默认假设） |
| `A4_DUAL_ORTH` | `A2 + λ_orth=0.02, λ_sep=0` | 测切空间正交去相关 |
| `A5_DUAL_ORTH_SEP` | `A2 + λ_orth=0.02, λ_sep=0.02`（`r=1,m=0.5`） | 测固定半径双曲间隔的增量 |
| `A6_DUAL_POOL_LORENTZ`（可选，资源允许时） | `A2 + prototype_pooling=lorentz`（单因子） | 复核 Run7 的 `lorentz` 池化负结论是否在当前结构复现 |

- 二阶调参（不扩成全部组合）：在 `A2` 上对 `λ_orth/λ_sep` 做 `{0.01, 0.02, 0.05}` 小网格（优先在 val/指定选模口径上选），再做 `margin {0.25,0.5,1.0}`、`r {0.5,1.0}` 的局部检查；每个变体记录 manifest。
- 若资源有限，按 `A0→A1→A2→A4→A5` 顺序推进；不把 `A3/A6` 与 `A5` 同时开始，以保持单因子可比性。
- 运行前先做 `exp` 级短 smoke（1–2 epoch、1 GPU）验证数值、loss 项、diagnostics，不先长时间训练。

---

## 7. 测试与验收

### 7.1 单元测试（新增 `models/test_dualstream.py`；`python models/test_dualstream.py` 直接运行）

1. **换相严格对称（分解级）**
   - 固定随机输入 `P,Q`，比较 `M,Δ = dual_tar(P,Q)` 与 `M_sw,Δ_sw = dual_tar(Q,P)`：
     - `max|M − M_sw| ≤ 1e-6`；`max|Δ + Δ_sw| ≤ 1e-6`；
     - 同时在 `module.train()` 与 `module.eval()` 下测试（证明无 BN running stats 破坏；若输入极小/含零，验证 eps 不导致不对称）。
2. **零初始化 no-op**
   - 构造 `DualStreamContext` 后，`γ^M=γ^Δ=0` 时 `M'==M`、`Δ'==Δ`（`max diff ≤1e-7`）；同时验证不修改输入张量。
   - 验证 `A1_DUAL_BASE` 无上下文时的输出路径与 `dual_context=none` 一致。
3. **梯度非零**
   - 在初始化时：验证 `γ^M/γ^Δ` 的梯度非零（给定含非零 `U`）；`guide` 头在 `guide_loss` 下梯度非零。
   - 由于 γ=0 时上下文 Q/K/V/O 直接梯度为 0，测试分两步：(a) 做一次 optimizer step（或临时把 γ 设为 1e-3，更直接且不依赖学习率）；(b) 对 `M'/Δ'` 回归项反向传播后，断言两流 `proj_Q/K/V/O`、`proj_M/Δ` 分解投影、`fuse`、`guide` 均有非零梯度（`grad.abs().sum()>0`），并检查范数有限/无 NaN。
   - 验证只有零权重正则关闭时不会产生 `orth_loss/sep_loss` 图（或权重为 0 时不影响总损失）。
4. **几何损失单调性与数值**
   - 对随机原型，交换两流不改变 `L_orth`（`cos²` 对交换两输入不变）；`L_sep` 随 `d_pair` 增大而减小（人工构造归一化向量验证）。
   - `arcosh` 输入钳制后无 NaN，`r,m` 默认参数合法（`m<2r` 校验）。
5. **guide / support 形状**
   - `aux["guide_logits"]` 为长度 4 的 tuple，每项 `(B,1,H_s,W_s)`；`guide_loss` 对 target 尺度匹配并可反传；
   - `support`/`attention_logits` 对两库均为 224 个 key；softmax 在 224 维归一化；无 NaN。
6. **部署一致性**
   - 在 `strict_fp32_fold_v1` 环境下比较 train/eval 与 `switch_to_deploy()` 后的 logits：`max|Δlogit| ≤ 2e-4`，二值预测零像素差；输出 `deploy_check.json` 字段并断言。
   - 说明：新模块本身无 rep 参数化，差异应主要来自既有 decoder 折叠与浮点误差；仍按协议验收。
7. **旧路径回归 smoke**
   - `module=none/manifold` + `tar_variant=cg` 的构造与前向通过，与 `models/README.md` 参数速查一致；不修改旧文件时旧测试全部通过。
8. **已存在测试集**：`models/` 下所有既有 `test_*.py` 继续保持全部通过；若测试收集依赖单个模块导入，注意新增文件不改变旧 import 行为。

### 7.2 训练期日志与诊断（必须记录）

每个新臂训练时及冻结模型诊断需包含（建议在 `aux["dual_geom"]`/`diagnostics()` 中导出）：

- `cos2_mean`（配对 `cos²`）、`sep_dist_mean`、`sep_violation_frac = mean(d_pair < m)`、`u` 范数统计；
- 每流每 query 尺度 `τ`、attention entropy、`scale_bias` 取值；
- `support_entropy`、空类/低质量 cell 比例；
- `gate_mean`、`gamma_norm`（每流每尺度）、`|U|` 比例、最后残差相对量；
- 训练 loss 分项（main/guide/orth/sep）曲线，确认正则没有压过 BCE 或导致常数预测；
- `profile_CASA.py` 的 train/deploy 参数、峰值显存、吞吐与 `deploy_check.json`。

### 7.3 预检与验收门槛（实现完成 DoD）

- [ ] 新增文件 + `casa_net.py` + `train_CASA.py` 完成，旧路径行为不回归；
- [ ] `python models/test_dualstream.py` 及既有测试全通过；
- [ ] `max|Δlogit| ≤ 2e-4`、二值零像素差、`deploy_check.json` 写入；
- [ ] `γ=0` no-op、分解换相严格对称、guide/投影/两流梯度非零测试通过并附日志；
- [ ] 训练 smoke 通过（至少 1 个数据集的短 epoch，含 `dual_geom` 日志）；
- [ ] `models/README.md` 参数表/开关表/协议说明更新，`docs/temporary/` 记录快照；训练脚本与工具目录按约定准备，但**正式开始 Run1 训练前需用户确认队列与 GPU 授权**。

---

## 8. 换相对称性与奇偶性说明（避免误用测试）

1. **分解级严格成立（必须）**：`M_s(Q,P)=M_s(P,Q)`，`Δ_s(Q,P)=−Δ_s(P,Q)`；依赖：共享权重、无 bias 线性、RMSNorm 无 bias、无逐通道 ReLU/SiLU、无 BN running mean、传播插值无 bias。测试对象是 `dual_tar(P,Q)` 返回的 `M_s, Δ_s`。
2. **上下文级（设计目标，实现后用测试固定）**：
   - guide 输入默认 `|RMSNorm(Δ)|` ⇒ class 权重 `p_s` 为偶，两库池化权重换相不变；
   - M 流线性投影无 bias → q/k/v/聚合/readout 均偶；Δ 流线性投影无 bias → q/k/v 奇；两奇向量的双曲距离为偶、softmax 权重偶、值偶组合 ↔ 奇聚合；gate 用绝对值/位置偶特征；`proj_O` 无 bias；γ 偶参数；残差后 M′ 偶、Δ′ 奇；
   - 需要 `L_orth` 对称；`L_sep` 对有符号 Δ 在换相时不等（见 §11），若做相序交换测试需另行定义符号不变量。
3. **端到端预测级**：默认融合 `T_s=Conv1x1([M';Δ'])` 中 Δ 分量是有符号的，而 DCR/head 不是奇偶等变结构，故**不保证**交换 P/Q 后最终 logits 不变；这是为保留“有符号变化方向信息”的设计取舍。如 Run2 需要端到端换相比不变，可在融合处使用 `|Δ'|`（`--dual-fuse-abs`）并重新验证精度/校准，不能把分解级换相测试误写成整网换相测试。

---

## 9. 训练稳定性与调参建议

- `λ_orth, λ_sep` 从一开始取小（0.01–0.05）；原型是随机初始化的，先观察 `A2`（无几何正则）是否稳定，再在 `A4/A5` 打开正则。若启用 `--dual-geo-warmup-steps`，建议 1000–2000 optimizer steps 线性 warmup，并在 val 上查 `sep_violation_frac` 是否下降且主 F1 不降。
- `guide` 输入 `abs` 后，guide 只预测“是否变化”的对称概率，不预测方向；方向信息由 `Δ` 的符号承载到 DCR。若发现 `abs` guide 收敛慢，先查 guide BCE 是否正常（不要立刻改回 raw，因为 raw 会破换相）。
- `support_mode=mass` 先作为 baseline；如发现原型塌缩到少数高支持 cell，再单因子试 `cell`/`pixel` 或 learned support 头，并同步检查空类比例。
- 温度采用每流/每尺度可学习；监控 `τ` 漂移和 attention entropy，防止某尺度完全被忽略或退化为均匀 attention。
- 不默认强制 `prototype_pooling=lorentz` 或 `aggregate=lorentz`；先验证 `A2` 后再以 `A3/A6` 检查双曲聚合是否真的有增益（Run7 单因子已经提示它的风险）。
- 与前作比较只用同一 `--selection-split` 口径；test 选模的数值必须标“test 参与选模”。

---

## 10. 实施步骤（建议按 Gate 推进）

1. **S0 准备**：确认基线 HEAD `9387821`；从干净工作树/新分支实施，带上本文件；不触碰现有无关脏改动。读 `models/` 测试与 `train_CASA.py` 现有接口，冻结本文件中的默认值。
2. **S1 分解模块**：新增 `dual_tar.py` 与 RMSNorm；实现换相/形状测试；先不接训练。
3. **S2 上下文与融合**：新增 `dual_stream_context.py`；实现双库、guide、attention、readout、`L_orth`/`L_sep`；单元测试通过（含 γ=0 no-op、梯度、几何）。
4. **S3 网络与训练器接线**：修改 `casa_net.py` 与 `train_CASA.py`（含 CLI/manifest/协议校验）；跑旧路径回归测试与 `--help`/构造 smoke；实现 `switch_to_deploy` 和 `deploy_check.json`。
5. **S4 预检与短 smoke**：`profile_CASA.py` 测 train/deploy 参数、显存、吞吐；单数据集 1–2 epoch smoke，确认 `dual_geom`、guide loss、无 NaN；不合入训练启动。
6. **S5 文档与配置准备**：更新 `models/README.md` 等；创建 `train_scripts/CASA-DualStream/Run1/` 与 `tools/CASA-DualStream/Run1/`；供用户确认正式训练队列。
7. **S6 Run1 实验**：按 §6 矩阵在授权 GPU 上执行，保存日志与指标快照，更新根 `README.md`、`docs/experiment_metrics.xlsx`（按项目约定）及 `docs/temporary/CASA-DualStream/Run1/models_and_metrics_CASA-DualStream_Run1.txt`。

---

## 11. 风险与待决问题

| 风险/问题 | 影响 | 应对 |
|---|---|---|
| `L_sep` 对 Δ 符号敏感：换相 `Δ→−Δ` 时距离会取反方向，等价于偏好某一相序 | 若未来做相序交换增广/端到端对称评测，可能不一致或学到相序捷径 | Run1 固定前/后时相顺序、只把分解严格对称作为硬测试；若需端到端对称，改用符号不变的投影距离/只用 `L_orth`，或 `--dual-fuse-abs` 后再验证 |
| 双库 + 224 key 使 logits 显存/计算翻倍 | 训练 OOM、吞吐下降影响实验吞吐 | 先 profile；必要时减小 batch（不减少 query 位置）或分尺度 checkpoint；保留 `batch_size` 记录在 manifest |
| guide 由 Δ 的绝对值预测，可能弱于 raw 的幅值/方向区分 | guide 监督变弱、类别权重变差 | guide loss 权重保持 0.1；监控 guide F1/BCE；若确认 abs 显著伤 guide，再以 `raw` 做单因子对照（并承认换相不严格） |
| 对称乘积项/`LocalContrast` 等附加模块增加归因复杂度 | 参数量与收益不清 | v1 默认关闭，只保留开关；Run1 不启用 |
| `prototype_pooling=lorentz` / `aggregate=lorentz` 可能在当前结构继续负收益 | 性能回退 | 默认 euclidean；按单因子臂 A3/A6 验证，不凭直觉默认双曲聚合 |
| 训练器/诊断脚本硬编码 `model.tar` 或旧 `module` 名称 | `dualstream` 路径报错 | 全仓搜索 `model.tar`, `--module`, `PROTOCOL`, `manifest` 并改分派；保留旧路径测试 |
| 提交时带入工作区既有无关改动 | 污染 PR/历史 | 只 stage 本次新增/修改文件；提交前逐项 `git status`；不要 `git add -A` |
| `models/` 仍保留旧 `cg`/`manifold` 与 STRAC 历史归档代码 | 新老路径混淆 | 新代码只放新文件与新 module 分支；README 明确标注 DualStream 为当前新线、旧 Run7 为可复现基线 |

### 待用户后续确认（不阻塞本文件生成）

1. Run1 的 GPU 队列/数据集范围（先 LEVIR+SYSU 还是四数据集全开）与 seed 设置；
2. 是否将 `--dual-geo-warmup-steps`、`support=learned`、`dual_aggregate=lorentz` 纳入首轮；建议按 §6 先做 `A1/A2` 基线，再加单因子；
3. 是否需要保留 `edge_weight` 作为独立辅助支线（本设计 v1 明确关闭，不混入分解）；
4. 若要求端到端相序交换不变性，是否接受在 DCR 融合处使用 `|Δ'|`（会改变原 `[M';Δ']` 默认输入）。

---

## 12. 决策记录（本文件定稿依据）

- **2026-12-17**：用户确认统一“对称/反对称分解 → 仅 Δ 传播 → 双流双库 → DCR 融合”的重构路线；选定机制 B（切空间正交 + 固定半径双曲间隔）而非固定半径球面化/独立曲率/平行移动；确认双库 224+224、独立 Q/K/V、每流每尺度温度、保留 support log、聚合可切换、γ 零初始化；确认 DCR 输入为每尺度 `Conv1x1([M';Δ'])` 并复用 `DCRDecoder.forward_pyramid`；要求先生成本设计文档并给出改造版本名称。
- **版本命名定稿**：`CASA-DualStream / Run1`，协议 `casa_dualstream_run1_v1`，代码短名 `DualStream-v1`。
- 本文件只定义实现方案与验收标准；正式修改 `models/`、启动训练和提交需在后续实现阶段按项目约定执行。

---

## 13. 最终实现结果（2026-12-17，以实际代码为准）

用户后续确认把 `models/` 清理成只保留 DualStream 的干净版本，删除旧 Run7 的 `TAR cg` / `ManifoldContext` / 旧 DCR reparam 与所有无关模块/开关，并把首轮实验收敛为 4 个干净消融臂 × 2 个数据集（SYSU-CD-256、LEVIR-CD-256）共 8 个任务（协议 `casa_dualstream_run1_v1`，selection=`val`）：

| 臂 | `--module` | `--decoder` | trainable | deploy |
|---|---|---|---:|---:|
| FULL | dualstream | dcr | 2,004,731 | 1,967,152 |
| WO_DUALSTREAM | encoder | dcr | 1,953,740 | 1,916,161 |
| WO_DCR | dualstream | plain | 1,923,184 | 1,923,184 |
| BASE | encoder | plain | 1,872,193 | 1,872,193 |

- 保留的模型文件（干净树）：`model/casa_net.py`、`model/dual_tar.py`、`model/str_dcr.py`、`model/str_reparam.py`、`model/mobilenet_v2.py`、`model/layers/dual_stream_context.py`、`model/layers/__init__.py`、`model/metric_tool.py`、`dataset/dataset.py`、`dataset/casa_transforms.py`、`operating_point.py`、`train_CASA.py`、`test_CASA.py`、`test_data_pipeline.py`；其他旧模型/旧上下文/旧测试文件已删除。
- 实际结构：双流分解 `MultiScaleDualTAR`（共享 `proj_m` 对 P/Q 先投影后求对称均值，共享 `proj_d` 求反对称差，各尺度 RMSNorm，仅 Δ 自粗到细双线性残差传播）；`DualStreamContext`（448 个原型 = 每流 224 个，4 尺度 grid `8,4,4,4` 每格每类 1 个；query 来自 T 归一化特征，key 来自 `support_head`/类别权重池化的原型，值取欧氏投影；双曲几何用 `acosh1p_sq` 实现 geodesic 平方；残差 `T + γ·gate·居中注意力`，γ 零初始化）；`DualStreamFusion` 每尺度 `Conv2d(128,64,1,bias=False)` 共 32,768 参数，后接未改结构的 `DCRDecoder`（deploy 折叠）。
- 几何辅助：切空间正交项 + 固定半径双曲间隔项（默认权重均 0.02，margin 0.5，radius 1.0）；guide loss 权重 0.1，guide 输入默认 `|Δ̂|`（可用 `--dual-guide-input raw` 切换）。
- 实际 CLI 仅保留干净开关：`--module {dualstream,encoder}`、`--decoder {dcr,plain}`、`--dual-guide-input {abs,raw}`、`--selection-split {test,val}`（默认 `val`）、`--detail-head` 等；不再有 `--tar-variant` / `--support` / `--prototype-pooling` / `--aggregate` / edge 等旧开关。
- 预检结果：`python models/test_CASA.py` 与 `python models/test_data_pipeline.py` 全部通过；四臂部署折叠 maxdiff 最大 3.58e-7（≤2e-4），binary disagreement=0；本地 synthetic 1-step 训练端到端通过并写出 `result.json` / `deploy_check.json` / `per_image_cm.npz`。
- 训练脚本与工具：全部位于 `train_scripts/CASA-DualStream/Run1/`（`config.py`, `environment.sh`, `environment_probe.py`, `bootstrap.py`, `validate.py`, `prepare.py`, `run_one.py`, `pipeline.py`, `compare.py`, `collect_results.py`, `README.md`）；结果目录约定 `outputs/CASA-DualStream/Run1/<ARM>/<DATASET>/`。
- **Run1 结果（2026-12-18，seed 2334，val 选模，test 阈值 0.5）**：8/8 完成。test F1：SYSU `FULL 80.17 / WO_DUALSTREAM 82.16 / WO_DCR 75.83 / BASE 73.01`；LEVIR `FULL 90.59 / WO_DUALSTREAM 90.52 / WO_DCR 89.40 / BASE 88.25`。配对差（SYSU / LEVIR，pp）：DCR at encoder +9.154 / +2.274，DCR at DualStream +4.342 / +1.189，DualStream at plain +2.825 / +1.149，DualStream at DCR −1.987 / +0.064。结论：DCR 是主要增益来源；DualStream 未显示与 DCR 叠加的独立有效贡献；尚未达到研究目标，低于 Run7 参考（仅跨轮参考）。部署折叠 maxdiff ≤ 1.04e-6、二值差 0。详见根 `README.md` 与 `docs/temporary/CASA-DualStream/Run1/models_and_metrics_CASA-DualStream_Run1.txt`。
