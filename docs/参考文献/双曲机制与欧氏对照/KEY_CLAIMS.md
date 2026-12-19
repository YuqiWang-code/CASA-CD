# KEY_CLAIMS — How Hyperbolic Are Hyperbolic VLMs?

| 项 | 内容 |
|---|---|
| 题名 | How Hyperbolic Are Hyperbolic Vision-Language Models? |
| 作者 | Freek Byrman, Partha Das, Stijn Verdenius, Pascal Mettes（University of Amsterdam / WAIR） |
| venue | PMLR，*Symmetry and Geometry in Neural Representations*（NeurReps 2026 workshop），pp. 1–25 |
| 版本 | arXiv:2611.13384v1，2026-11-10；本地 PDF 25 页，1,332,609 B |
| 本地 | `docs/参考文献/双曲机制与欧氏对照/HowHyperbolicAreHyperbolicVLMs(NeurReps2026).pdf` |
| 核验方式 | `pdftotext -layout` 全文 + 逐页 `-f/-l` 定位页码；所有页码＝PDF 物理页 |

> 用途：把"双曲无收益"从二手结论变成**可复现判据**。第 5 节给出可直接套到 CASA-CD 权重上的三步操作与阈值；第 6 节列出原文**没有**给、必须我们自补的东西。

---

## 1. 主张 (a)：`expmap ≈ 恒等` —— 度量定义与阈值

**定义（§3.2，p4）。** 取编码器输出 $v_1,v_2\in\mathbb R^n$，$\|v_i\|_E=r_i$，夹角 $\theta$，令 $x_i=\mathrm{expm}_0^{\mathcal L}(v_i)$，则三个失真比（distortion ratio）为

```
r_d(r1,r2,θ;c)   = d_L(x1,x2) / d_E(v1,v2)
r_ext(r1,r2,θ;c) = ext_L(x1,x2) / ext_E(v1,v2)
r_aper(r1;c)     = aper_L(x1) / aper_E(x1)
```

三项恰好覆盖全部训练信号与读出分数（距离→contrastive，外角→entailment，半张角→锥约束）。闭式见 Appendix B（p18）：`expm` 为 Eq.(17)，测地距离为 Eq.(20)

```
d_L = (1/√c)·arcosh[ cosh(√c r1)cosh(√c r2) − sinh(√c r1)sinh(√c r2)cosθ ]
```

**阈值。** 原文**没有给出数值阈值**，只有定性表述："ratios stay near 1"（Intro, p1；§4.1, p6）、"close to 1"（p6）。可直接引用的实测区间：

| 量 | 实测范围 | 出处 |
|---|---|---|
| $r_d$（MERU/HyCoCLIP/ARGENT，text→image） | 面板 0.60–1.10（含 $r_2$、$\theta$ 全扫描） | Fig. 3 上排，p6 |
| $r_d$（PHyCLIP） | 1.000–1.009 | Fig. 3，p6 |
| $r_{ext}$（PHyCLIP） | 0.998–1.018 | Fig. 3 下排，p6 |
| $r_{aper}$ | 恒为 1；仅 box-image 顶点最低 0.93（arcsin 在 1 附近敏感所致，非几何差异） | Fig. 4(a)，p6 |

**判据化建议（本项目口径，非原文）：** 以 $|r-1|\le 2\%$ 为"恒等"，$2\%\text{–}10\%$ 为灰区，$>10\%$ 才算几何真正参与。理由见第 4 节：$2\%$ 对应 $d_E\approx1.4$，与本项目 token 尺度同量级。

**该结论成立的两个前提（必须一起引用，否则是断章取义）：**
1. 曲率收敛到下界 $c=0.1$（Fig. 1, p5；clamp 范围 $[0.1,10]$，ARGENT 为 $[0.1,1]$，§A "Learnable scalars", p15）→ 特征长度 $1/\sqrt c\approx3.16$；
2. embedding 半径远小于该长度：Fig. 3 标注的 $r_1$ 众数为 **0.53 / 0.40 / 0.74 / 0.47**（MERU / HyCoCLIP / ARGENT / PHyCLIP，p6），即 $\sqrt c\,r\le0.23$。

---

## 2. 主张 (b)："推理删 expmap，分数不变" —— 任务/数据/Δ/n

**做法（§4.2, p7）。** 同一个 checkpoint 读两次：一次经 $\mathrm{expm}$ 用测地距离打分，一次**去掉 expmap**、在 tangent 空间用欧氏距离打分。因为共用权重，作者明确说 "these differences contain no seed variance"（p7）。

**任务与数据。**
- 分类：16 个 zero-shot benchmark 的均值（数据集清单 §3.1 p3；逐库结果 Table 3 p19）。
- 检索：COCO + Flickr30K，双向，全部 cutoff（Table 1 caption, p7；逐库结果 Table 4 p20）。
- 层级分类：WordNet/ImageNet，指标 TIE、LCA、J、PH、RH（§3.1, p3）。

**n = 8 个 checkpoint**：4 个目标（MERU、HyCoCLIP、ARGENT、PHyCLIP）× 2 个编码器（ViT-S/16、ViT-B/16），每个 checkpoint 单次读出。

**结果（Table 1, p7）：**

| 目标 | 编码器 | 分类 Δ (pp) | 检索 Δ (pp) | 单 benchmark max\|Δ\| (pp) |
|---|---|---:|---:|---:|
| MERU | S / B | +0.01 / +0.01 | +0.02 / +0.03 | 0.20 / 0.19（分类）；0.16 / 0.26（检索） |
| HyCoCLIP | S / B | −0.02 / −0.02 | +0.02 / +0.07 | 0.11 / 0.06；0.10 / 0.30 |
| ARGENT | S / B | −0.05 / −0.03 | −0.10 / −0.01 | 0.42 / 0.39；0.70 / 0.10 |
| PHyCLIP | S / B | −0.03 / −0.09 | −0.11 / +0.23 | 0.37 / 0.54；0.70 / 0.46 |

Δ 的方向在 8 个模型里不一致（分类 2 正 6 负，检索 4 正 4 负），幅度全部 ≤0.23 pp，小于单库最大波动 0.70 pp。作者据此判定"不可检测"，这是**正确但偏弱**的表述：没有做配对检验，也没有给单库的置信区间。

---

## 3. 主张 (c)："同 loss 下欧氏训练统计不可分" —— 检验方法与样本量

**训练设置（§3.1, p3；§A, p15）。** 每个双曲模型配一个欧氏对照：损失分量、权重、配对方式、数据、schedule 全部固定，只把 §2.1 的每个算子改在 $\mathbb E^n$ 中解释、expmap 换成恒等映射（§4.3, p8）。欧氏对照保留除曲率外的所有可学习标量（$\alpha_{image},\alpha_{text},\tau$），半径用 $R=2K/\sqrt{0.1}$ 匹配（p8）。

**数据与规模。** CC3M 检索到 3,016,640 个样本；**100,000 step，batch 512**；8 个模型（4 目标 × 2 编码器）各训练一次——作者注明"as is conventional given the cost of pre-training"，即**没有多 seed**。结论区间为 "final 90% of the training steps"（摘要 p1；正文 p8），即最后 90,000 step。

**检验方法（不是统计检验，是曲线比对 + 终值比对）：**
1. 逐 step 训练统计：mean distance from origin（Fig. 5, p8）、contrastive loss / structuring loss / 温度 $\tau$（Fig. 9, p24）、radius 分布（Fig. 8, p23）。前 10k step 有可见偏差，原因是曲率需要梯度更新才跌到下界；之后两条曲线重合。
2. 终值分数（Table 2, p9）：分类（16 benchmark 均值）、检索、5 个层级指标。计数：分类欧氏胜 **6/8**，检索 **7/8**，层级指标 **30 欧氏 / 9 双曲 / 1 平**。作者明确说这**不**意味着欧氏更好，而是"分数聚在一起"本身就是结论。

**样本量小结：8 对模型 × 100k step × 512 batch（≈1.5×10⁹ 图文对次）用于曲线；8 对用于分数。** 缺口：无 p 值、无 bootstrap、无 TOST 等价性检验，"indistinguishable" 是目视判断。本项目 Run14 已有 12 对 H/E 配对（均值 −0.167 pp，sd 0.64），可以直接做原文缺的配对检验。

---

## 4. 主张 (d)：结论在什么数值条件下失效

原文只给了**成立区间**，没给失效边界的显式判据；下面把边界补成可计算的形式，明确区分原文与本次推导。

**原文给出的条件：**
- 曲率必须在**下界 0.1**（Fig. 1 p5；clamp $[0.1,10]$，ARGENT $[0.1,1]$，p15）。曲率是学出来的，学不到比 0.1 更小，所以"特征长度"被钉在 $1/\sqrt c\approx3.16$；半径 0.4–0.74 在这个长度下只占 13–23%，几何自然"没被用上"。
- 半张角在 box-image 顶点出现 0.93（Fig. 4a p6）：这是 arcsin 在自变量接近 1 时的数值敏感，不是几何差异——提示**角度类判据在锥边界附近不可靠**。
- 规模限制（§5 "Scale", p9）：CC3M 比主流双曲 VLM 的语料小；作者用 released MERU/HyCoCLIP checkpoint 复核（Table 5 p21、Table 6 p22），结论不变，但 ARGENT/PHyCLIP 无公开权重。
- 精度条件（p15）：expmap 与所有损失在 **FP32** 中计算，编码器混合精度。FP16 下 expmap 自身的舍入误差会让失真比偏大，原文未测——这是移植到部署模型时的额外风险。

**本次推导的定量边界（不在原文，用 Eq.(20) 数值核对，脚本见第 6 节）：** 小 $u=\sqrt c\,r$ 展开给出

```
r_d − 1 ≈ c·d_E² / 24        （θ=90°、r1=r2=r 时 d_E² = 2r²）
```

| $c$ | $r$ | $d_E$ | $r_d$ | $r_d-1$ |
|---:|---:|---:|---:|---:|
| 0.1 | 0.5 | 0.707 | 1.00207 | +0.21% |
| 0.1 | 1.0 | 1.414 | 1.00819 | +0.82% |
| 0.1 | 2.0 | 2.828 | 1.03108 | +3.11% |
| 0.1 | 3.0 | 4.243 | 1.06418 | +6.42% |
| 1.0 | 1.0 | 1.414 | 1.07012 | +7.01% |
| 1.0 | 3.0 | 4.243 | 1.25200 | +25.20% |

由此得到三条工程判据：
- $|r_d-1|<1\%$ ⟺ $d_E<\sqrt{0.24/c}$；$c=0.1$ 时为 **1.55**。
- 恒等区：$\sqrt c\,r\le0.25$；灰区：$0.25<\sqrt c\,r<1$；几何真正参与：$\sqrt c\,r\gtrsim1$（$c=0.1$ 时即 $r\gtrsim3.16$，超出原文所有模型的实际半径）。
- 曲率从 0.1 提到 1，同一半径下失真**放大约 10 倍**：所以"换曲率"比"换损失"更能改变几何是否生效——这一点原文没有强调，但对我们是可用的旋钮。

---

## 5. 移植到 CASA-CD：三步可复现判据

本项目与原文的结构差异必须先声明：我们是 **Lorentz 直接投影**（没有 expm 层），Q/K 是 5440 个全位置 query 对 224 个压缩 KV；原文是 CLIP 主干末端一次 expmap。因此不能照搬"删 expmap"，只能照搬**度量**与**干预逻辑**。

1. **P1 数值判据（零成本，先做）**：记录每级 TAR 输出经 Lorentz 投影后的 $\|z\|$ 与半径 $r=\mathrm{asinh}(\sqrt c\|z\|)$ 的 p50/p90/p99/max，算 $\sqrt c\,r$ 的分位数。
   - 判定：p99$(\sqrt c\,r)\le0.25$ → 几何惰性；$0.25$–$1$ → 灰区；$\ge1$ → 几何可测。
2. **P2 干预判据（与主张 b 同构，最有价值）**：冻结权重，把 `squared_distance` 替换为 z-only 欧氏距离，在 WHU/SYSU test 上直接算 F1/R/P。因 $\tau$ 是在测地尺度下学的，必须同时报"原样替换"与"用 1 个标量 $\alpha$ 在 val 重拟合 $-\alpha d^2$"两版。
   - 判定阈值用本项目自己的噪声：SYSU 0.32 pp、WHU 0.18 pp、LEVIR 0.197 pp（Run1 README）。$|\Delta F1|$ 低于噪声 → 惰性成立。
   - sanity：SPP 臂（双曲 + 原始内容）应比 DIFF 臂更敏感；若相反，说明"差分内容吃掉了几何差异"，正好复现 Run14 的解释。
3. **P3 训练统计判据（与主张 c 同构，代价最高，仅在 P1/P2 落灰区时才做）**：同 loss 欧氏臂，比 radius 曲线、对比损失与温度曲线；比分数时必须做配对 bootstrap（12 对已有结构），补上原文缺的检验。

---

## 6. 原文没有给的 / 引用时必须自己补的

1. **没有数值阈值**——"near 1" 靠目视；引用时必须自己给阈值（本文件给 2% / 10%）。
2. **没有统计检验**——主张 (b)(c) 都是"看起来一样"，没有 CI、没有 TOST。
3. **没有失效边界的显式条件**——半径/曲率/FP16 三条边界是本文件补的，引用时要标注来源。
4. **单 seed 训练**——8 对模型各训一次；(c) 的"不可分"不能排除 seed 方差。
5. **任务域窄**——只有 VLM 分类/检索/层级；没有 segmentation/detection 的 spatial attention，也没有"跨尺度层级"（多尺度金字塔）场景。我们属于后两者，属于**外推**，不能直接引用为"我们的双曲也无效"。

**核对脚本（本次推导可复现，纯 numpy/math，无依赖）：**

```python
import math
def rd(r1, r2, theta, c):
    a = (math.cosh(math.sqrt(c)*r1)*math.cosh(math.sqrt(c)*r2)
         - math.sinh(math.sqrt(c)*r1)*math.sinh(math.sqrt(c)*r2)*math.cos(theta))
    dL = math.acosh(max(a, 1.0))/math.sqrt(c)
    dE = math.sqrt(r1*r1 + r2*r2 - 2*r1*r2*math.cos(theta))
    return dL/dE
# rd(1.0, 1.0, math.pi/2, 0.1) == 1.008189  (≈ 1 + c·dE²/24, dE=1.414)
```

---

## 7. 同半径退化引理（t15 新增；写分析时用这一节，不要引 §1 的 2% 阈值当结论）

**引理.** 设 c=1、q=(cosh r, sinh r·û_q)、k=(cosh r, sinh r·û_k) 同半径，θ=∠(û_q,û_k)，则

    z = −⟨q,k⟩_L − 1 = 2sinh²r·sin²(θ/2),   d = arccosh(1+z) = 2·asinh( sinh r · sin(θ/2) ).

证明见 `docs/temporary/双曲算子实现要点_20261117.md` §5.2（用 cosh a cosh b − sinh a sinh b = cosh(a−b) 的分解式，即 AURORA Eq.(5), p3 取 Δr=0）。

**推论 1.** 令 d_E=2r·sin(θ/2)，则 d = 2·asinh(k_r d_E/2)，k_r=sinh r/r 严格单调 ⇒ 一切只看距离排序的模块（softmax、top-k、kNN）与欧氏同序，双曲不增加可分性。
**推论 2.** exp(−τd²)=e^{−2τ sinh²r}·exp(2τ sinh²r·cosθ) ⇒ 同半径下 d² 是 cosθ 的严格单调函数，**softmax 排序 / top-k 与欧氏余弦完全一致**；在 θ→0 的小角度极限下等价于温度 T=1/(2τ sinh²r) 的余弦注意力。**全角域不等价**：以 max d² 归一化的仿射拟合残差在 r=0.5/1/2/4 时为 1.04%/4.11%/14.83%/38.30%。"零额外容量"的正确含义是"变换不带自由参数、排序不变"，不是"权重分布等同于某余弦注意力"。
**推论 3.** 只有 Δr≠0 时 z 才含 2sinh²(Δr/2) 项；故"半径方差 Var(r)"是几何是否有用的必要诊断，必须与有效温度 2τ·sinh²r̄ 一起报告。

**可写性**：分解式（AURORA Eq.5）与"角承载语义"（AURORA 的 s∠）、"经验上 norm 差在 cosine 之外无增量"（`docs/参考文献/Run7与MoE_Run1_机制诊断/Geometry-Operating-Point-Audit(arXiv2026v3).pdf`）、expmap≈恒等（§1）均已发表；**上述引理+推论未检索到同构陈述** ⇒ 可写 Lemma+Corollary（新分析），不可宣称新几何理论。
**与 Run14 的关系（待验证假说，勿当结论）**：若训练把半径压平，H 臂应 ≈ E 臂；这与 12 对配对均值 −0.167pp 相容，但**尚未验证**，由 D0 的半径分布/壳层方差与翻转率裁决。若半径方差很大而差异仍为零，则本引理不足以解释该现象。

**坐标约定**：本节 r = asinh(‖s‖)（内蕴半径），‖s‖ = sinh r 是 `lift()` 的空间范数；AURORA 的 ρ（c=1）等于 r。勿把 ‖s‖ 当半径代入 d=2asinh(sinh r·sin(θ/2))。
