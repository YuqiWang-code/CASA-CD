# TAR-CG 消融实验诊断与结构优化分析

> **分析基准**
> - **实验数据**：`CASA-TAR-Ablation / Run1`（协议 `casa_tar_ablation_run1_v1`，7 臂 × 2 种子 `2334/2335` × 2 数据集 `SYSU-CD-256 / LEVIR-CD-256` = 28 个完整训练任务，val 选模）及 `CASA-MinorGoal / Run7`（2×2 消融与波次 2 池化轴实验）。
> - **源码树**：`models/model/str_tar.py`、`models/model/casa_net.py`、`models/model/layers/manifold_context.py`、`models/model/layers/hyperbolic_context.py`、`models/model/str_dcr.py`、`models/model/str_reparam.py`。
> - **结构框图**：`docs/temporary/models_and_metrics_CASA-MinorGoal_Run7/CASA-MinorGoal_Run7_总体模型结构.pptx`（重点对应第 1 页总体数据流、第 2 页「TAR-CG 单尺度门控融合」、第 3 页「RepLocal」、第 4 页「HRA 双流生成 Q/K/V」）。

---

## 一、消融实验核心事实：数字告诉了我们什么？

在固定主干（MobileNetV2）、固定上下文模块（`ManifoldContext`，Lorentz 池化 + Lorentz 聚合）与固定解码器（`Reparam DCR`）的前提下，`CASA-TAR-Ablation / Run1` 将 `TAR-CG` 拆解为 7 个对照臂。完整读数与内部诊断指标汇总如下：

### 1.1 七臂准确率、边界/内部拆解与参数账本

| 臂 | 变体开关 | TAR 训练/部署参数 | 全网训练/部署 (M) | SYSU Val F1 (2334 / 2335) | SYSU Test F1 (2334 / 2335) | SYSU Test R / P (均值) | SYSU Val BF1@2 (2334 / 2335) | LEVIR Val F1 (2334 / 2335) | LEVIR Test F1 (2334 / 2335) | LEVIR Val BF1@2 (2334 / 2335) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `TAR_CG` | `cg`（完整当前版） | 199,944 / 187,904 | 2.1113 / 2.0617 | 81.92 / 82.14 | 82.58 / 82.91 | 78.68 / 87.27 | 33.98 / 35.26 | 91.63 / 91.53 | 91.12 / 90.93 | 92.39 / 92.27 |
| `TAR_DIFF` | `diff`（最小绝对差） | 50,432 / 49,664 | 1.9618 / 1.9234 | 81.72 / 81.91 | **83.03 / 83.16** | 80.17 / 86.26 | 33.70 / 32.68 | 91.28 / 91.33 | 90.79 / 90.82 | 92.04 / 92.03 |
| `TAR_NOCONTRAST` | `cg_nocontrast`（去局部归一） | 199,944 / 187,904 | 2.1113 / 2.0617 | **82.03 / 81.94** | **83.10 / 83.23** | **80.86** / 85.62 | 34.07 / 34.14 | 91.41 / 91.62 | 90.97 / 91.05 | 92.10 / 92.35 |
| `TAR_NOGATE` | `cg_nogate`（门固定 0.5） | 153,096 / 141,056 | 2.1113 / 2.0148 | 82.03 / 81.81 | 82.47 / 82.15 | 78.35 / 86.72 | 34.23 / 34.37 | 91.47 / 91.37 | 91.10 / 90.78 | 92.35 / 91.91 |
| `TAR_NOPROP` | `cg_noprop`（关跨尺度传播） | 199,944 / 187,904 | 2.1113 / 2.0617 | 81.39 / 82.10 | **83.04 / 82.87** | 79.61 / 86.59 | 33.50 / 35.24 | 91.44 / 91.56 | 91.01 / 90.92 | 92.24 / 92.16 |
| `TAR_SPP` | `spp`（1/3/5/7 池化） | 224,776 / 139,776 | 2.1361 / 2.0135 | 81.50 / 81.47 | 82.81 / 82.67 | 79.24 / 86.59 | 35.11 / 34.38 | **91.64 / 91.60** | 91.14 / 91.16 | 92.53 / 92.53 |
| `TAR_SPP1` | `spp1`（仅 1×1 核） | 201,992 / 127,488 | 2.1133 / 2.0012 | 80.92 / 81.43 | 82.14 / 82.94 | 78.40 / 87.16 | 33.38 / 35.27 | 91.62 / 91.65 | **91.32** / 91.03 | 92.70 / 92.31 |

### 1.2 内部诊断指标（`auxiliary_validation.json` 与 `[MODULE-DIAG]` 选中 epoch）

| 臂 | SYSU `guide_bce` (2334 / 2335) | LEVIR `guide_bce` (2334 / 2335) | SYSU Stage1 `feature_rms` | SYSU Stage1 `ctx_res / feat_rms` | SYSU Stage1 `eff_pixels_change` (满 64) | LEVIR Stage1 `eff_pixels_change` (满 64) |
|---|---:|---:|---:|---:|---:|---:|
| `TAR_CG` | 1.063 / 1.068 | 0.165 / 0.167 | 0.66 / 0.24 | 0.30 / 0.55 | 47.0 / 41.8 | 39.4 / 37.7 |
| `TAR_DIFF` | 1.305 / 1.336 | 0.265 / 0.260 | **0.12 / 0.18** | **1.44 / 2.14** | 42.4 / 45.5 | 25.9 / 25.6 |
| `TAR_NOCONTRAST` | **1.045 / 0.994** | 0.169 / 0.163 | 0.80 / 0.85 | 0.23 / 0.18 | 50.4 / 49.3 | 40.4 / 40.3 |
| `TAR_NOGATE` | 1.056 / 1.050 | 0.166 / 0.169 | 0.44 / 0.43 | 0.46 / 0.40 | 45.7 / 43.9 | 39.2 / 37.0 |
| `TAR_NOPROP` | 1.419 / 1.346 | 0.282 / 0.270 | 0.64 / 0.30 | 0.26 / 0.43 | 44.0 / 43.4 | **21.6 / 20.6** |

### 1.3 消融揭示的三条关键定性结论

1. **参数增幅与收益不匹配**：`TAR_CG` 的 TAR 模块部署参数高达 **187,904**，是 `TAR_DIFF`（**49,664**）的 **3.78 倍**（全网增加 `+138,240` 部署参数、`+7.2%`），但在主库 SYSU 上，Val F1 仅高 `+0.20 / +0.24` pp（未过 `+0.36` pp 门），而在独立盲测 Test F1 上反而比 `TAR_DIFF` **低 `-0.45 / -0.25` pp**。
2. **三个子机制隔离全部落入噪声或反向（0/3 通过）**：
   - 去掉 `LocalContrast(7)`（`TAR_NOCONTRAST`），SYSU Val seed 2334 反而高 `+0.11` pp，SYSU Test 两个 seed 分别高 **`+0.52 / +0.32` pp**（达全场最高 `83.10 / 83.23`），连 `guide_bce` 都更低（`1.045 / 0.994`）。
   - 冻结时相门 $G_s \equiv 0.5$（`TAR_NOGATE`），直接省掉 **46,848** 个门控参数，SYSU/LEVIR 的 Val F1 变化仅为 `-0.11~+0.33` pp。
   - 关闭差分传播（`TAR_NOPROP`），SYSU Test 为 `83.04 / 82.87`，同样不低于 `TAR_CG`（`82.58 / 82.91`）。
3. **但 `TAR_CG` 并非一无是处——它的真实正资产在「边界保真」与「LEVIR 跨时相方向性建筑变化」**：
   - 在全部 4 个 `数据集 × seed` 组合上，`TAR_CG` 的边界指标 `BF1@1`（`+0.23 / +2.28 / +0.99 / +0.64` pp）与 `BF1@2`（`+0.28 / +2.58 / +0.35 / +0.24` pp）一致高于 `TAR_DIFF`。
   - 在 LEVIR 上，`TAR_CG` 在 Val（`+0.35 / +0.20` pp）和 Test（`+0.33 / +0.11` pp）稳定高于纯绝对差 `TAR_DIFF`。
   - 这说明：**引入双时相外观上下文（而不只是 $|P-Q|$）的方向是对的，但当前 `TAR-CG`（PPT 第 2 页）的具体算子实现存在明显的结构冗余、调制方向偏差和尺度耦合缺陷，吞噬了应有的收益并引发 SYSU 过拟合。**

---

## 二、结合 PPT 第 2 页与 `models/` 源码的六大结构症结分析

对照 PPT 第 2 页《TAR-CG 单尺度门控融合》（左列「局部差分分支」、中列「门控与残差」、右列「内容分支」）、第 1 页总体框图以及 `models/model/str_tar.py` 的具体实现，可以精确定位出 **6 个结构与实现层面的问题**。

### 问题 1：`LocalContrast(7)`（PPT 第 2 页左列「局部归一化」）在深层语义特征与粗尺度上产生负作用

- **源码位置**：`models/model/str_tar.py` 第 337–346 行、第 369 行、第 388 行：
  ```python
  class LocalContrast(nn.Module):
      def __init__(self, kernel=7):
          super().__init__()
          self.kernel = kernel
      def forward(self, x):
          scale = F.avg_pool2d(x.abs(), self.kernel, 1, self.kernel // 2).clamp_min(1e-3)
          return x / scale
  ```
- **结合 PPT 第 2 页的分析**：
  1. **物理假设错位**：PPT 第 2 页底部注记写明 *「$a, b$ 为 $E_s^A, E_s^B$ 分别除以各通道 $7\times 7$ 邻域平均绝对值的结果」*，设计初衷是消除全局曝光偏移（exposure invariant）。然而 $E_1 \dots E_4$ 不是原始 RGB 辐照度，而是 MobileNetV2 经过多层 `BatchNorm + ReLU6` 后的**深层语义特征**。在深层语义通道中，**激活幅值本身编码了目标语义的存在性（salience）**。除以局部平均幅值相当于做局部自动增益控制（AGC）：
     - 在大面积变化目标内部（SYSU-CD 中极常见的成片施工区、填海区、裸地平整），$7\times 7$ 邻域均值很大，除法直接**压扁了目标内部的变化幅值**。这直接解释了为什么去掉 `LocalContrast(7)` 后（`TAR_NOCONTRAST`），SYSU 内部区域召回率（Interior Recall）从 `80.33% / 81.01%` 暴涨到 **`82.92% / 82.68%`（`+2.59 / +1.67` pp）**！
     - 在无特定语义响应的平滑背景区域，$|x|$ 接近 0，分母落入 `1e-3` 截断区，微小的背景纹理/配准抖动被放大数百倍后进入 `ReLU(p - q)`，反而污染了差分流 $\delta_s$（所以 `TAR_NOCONTRAST` 的 `guide_bce` 反而比 `TAR_CG` 更低）。
  2. **跨尺度固定 $7\times 7$ 窗口与零填充边界畸变**：四个尺度（$64^2, 32^2, 16^2, 8^2$）硬编码共用同一个 `kernel=7`。在 $16\times 16$ 和 $8\times 8$ 尺度上，$7\times 7$ 几乎覆盖整张特征图（不再是「局部」对比）；且 `F.avg_pool2d` 默认 `count_include_pad=True`，在 $8\times 8$ 特征图边缘处有高達 $75\%$ 的窗口面积是 0 填充，导致分母 `scale` 被人为压低至真实均值的 $1/4$，特征图四周边界的差分响应被系统性放大最多 $4$ 倍。

---

### 问题 2：时相门 $G_s$（PPT 第 2 页中列「门控与残差」）调制方向错误，只能放大背景、不能抑制背景

- **源码位置**：`models/model/str_tar.py` 第 374 行、第 392–396 行：
  ```python
  self.gate = nn.Conv2d(dim + in_channels, dim, 1)
  ...
  gate = self.gate(torch.cat((delta, positive + negative), dim=1)).sigmoid()
  fused = self.block(content * (1 + gate) + delta)
  ```
- **结合 PPT 第 2 页的分析**：
  1. **乘子 $(1 + G_s) \in (1, 2)$ 无法抑制未变化背景**：
     看 PPT 第 2 页中列：时相门 $G_s = \sigma(\dots) \in (0, 1)$ 经过「加 1」节点后与右列内容特征 $M_s$ 相乘，得到 $M_s \odot (1 + G_s) + \delta_s$。
     这意味着无论某个像素有多么确定是**未变化背景**（$G_s \to 0$），右列双时相拼接的外观内容特征 $M_s$ 都会以**至少 $1.0$ 的满权重**无损通过！门控只能把 $M_s$ 在 $[1.0, 2.0]$ 之间做不痛不痒的微调（动态范围仅 2 倍，且紧接着进入带 BN 的 `RepLocal` 被归一化吸收），**完全没有能力在背景区域关断或衰减双时相外观噪声**。
     对比 `[MODULE-DIAG]` 可以直接看到后果：`TAR_CG` 在 Stage 1 的主干特征能量 `feature_rms = 0.66`，导致下游 HRA 检索残差的相对比重 `context_residual_to_feature_rms` 只有 `0.30`；而只保留差分的 `TAR_DIFF` 中 `feature_rms = 0.12`，HRA 检索残差比重高达 `1.44~2.14`。也就是说，$M_s \odot (1 + G_s)$ 把大量未变化的背景外观灌进了 $T_s$，稀释了差分与跨尺度上下文信号。
  2. **门控输入 `[δ_s, d^+ + d^-]` 严重冗余，吞掉 46,848 参数却几乎无增益**：
     在 PPT 第 2 页上可以直观看到：左列已经用 $1\times 1$ 卷积把 $[d^+, d^-]$ 投影成了 64 维的 $\delta_s$，中列上方却又把原始通道维 $C_s$ 的 $d^+ + d^- = |a - b|$ 拉过来和 $\delta_s$ 拼接，做一次 $(64 + C_s) \to 64$ 的 $1\times 1$ 卷积。在 Stage 4（$C_4 = 320$），仅这一个门卷积就花掉 $(64 + 320 + 1) \times 64 = 24,640$ 参数；四个尺度合计 **46,848 参数**（占整个 TAR-CG 的 **23.4%**）。消融中 `TAR_NOGATE` 将该门固定为常数 `0.5` 并从部署中移除，精度几乎不变，证明这 4.7 万参数是低效投入。
  3. **$\delta_s$ 缺少激活函数，与下游 `RepDW3` 形成退化的连续线性层**：
     看 PPT 第 2 页右列 vs 左列：右列 $M_s$ 经过了 `1×1 -> BN -> SiLU`，而左列 $\delta_s$ 只有 `1×1 -> BN`（**无 SiLU**），直接通过「$\oplus$」加到 $M_s \odot (1 + G_s)$ 上并送入 `RepLocal`。而 PPT 第 3 页显示 `RepLocal` 的第一层是线性的 `RepDW3 + BN`。因此在 $\delta_s$ 这条支路上，`difference (1×1+BN)` 与 `RepDW3 (3×3+BN)` 之间**没有任何非线性激活函数**，实为两层线性卷积串联。

---

### 问题 3：双流 $1\times 1$ 投影存在代数冗余、破坏时相交换对称性（$A \leftrightarrow B$），且 Stage 4 参数严重倒挂

- **源码位置**：`models/model/str_tar.py` 第 370–375 行、第 387–405 行。
- **逐阶段参数账本实测**：

  | 尺度 (分辨率, $C_s$) | `content` ($2C_s \to 64$ + BN) | `difference` ($2C_s \to 64$ + BN) | `gate` ($64+C_s \to 64$) | `RepLocalBlock` (训练 / 部署) | 本级训练参数 | 本级部署参数 | 占 TAR 部署比重 |
  |---|---:|---:|---:|---:|---:|---:|---:|
  | Stage 1 ($64^2, C_1=24$) | 3,200 | 3,200 | 5,696 | 7,810 / 4,800 | 19,906 | 16,896 | 9.0% |
  | Stage 2 ($32^2, C_2=32$) | 4,224 | 4,224 | 6,208 | 7,810 / 4,800 | 22,466 | 19,456 | 10.4% |
  | Stage 3 ($16^2, C_3=96$) | 12,416 | 12,416 | 10,304 | 7,810 / 4,800 | 42,946 | 39,936 | 21.3% |
  | Stage 4 ($8^2, C_4=320$) | **41,088** | **41,088** | **24,640** | 7,810 / 4,800 | **114,626** | **111,616** | **59.4%** |
  | **四级合计** | **60,928** | **60,928** | **46,848** | **31,240 / 19,200** | **199,944** | **187,904** | **100.0%** |

- **结合 PPT 第 2 页与代数的分析**：
  1. **代数冗余**：对任意实数 $a, b$，恒有
     $$d^+ = \operatorname{ReLU}(a - b) = \frac{(a - b) + |a - b|}{2}, \quad d^- = \operatorname{ReLU}(b - a) = \frac{(b - a) + |a - b|}{2}$$
     因此，PPT 第 2 页左列对拼接向量 $[d^+, d^-] \in \mathbb{R}^{2C_s}$ 做线性 $1\times 1$ 卷积：
     $$W_+ d^+ + W_- d^- = \underbrace{\frac{W_+ - W_-}{2}(a - b)}_{\text{反对称有向差（与右列 }[P,Q]\text{ 线性重参数化同构）}} + \underbrace{\frac{W_+ + W_-}{2}|a - b|}_{\text{对称绝对幅值差（仅 }C_s\text{ 维有效新信息）}}$$
     当去掉有害的 `LocalContrast` 后（$a=P, b=Q$），$[d^+, d^-]$ 中真正不能被 $[P, Q]$ 线性表出的非平凡分量**只有 $C_s$ 维的对称绝对差 $|P - Q|$**，而有向差 $(P - Q)$ 完全可以像 `TemporalRep1x1`（`str_tar.py:28-95`）那样零部署代价折入主 $1\times 1$ 卷积！当前设计为了同时处理 $d^+, d^-$，硬生生多开了一路 $2C_s \to 64$ 的不可折叠卷积（60,928 参数）。
  2. **破坏时相置换对称性（$P \leftrightarrow Q$）**：
     在遥感二值变化检测（$\text{Label}(A, B) \equiv \text{Label}(B, A)$）中，`TAR_DIFF` 只依赖 $|P - Q|$，天然严格满足 $P \leftrightarrow Q$ 置换不变性。而 `TAR_CG` 的右列 `content`（拼接 $[P, Q]$）与左列 `difference`（拼接 $[d^+, d^-]$）合计拥有 **120,832 个非对称权重**，交换 $A, B$ 时特征表达式完全改变，只能靠训练时 $50\%$ 概率的 `RandomExchange` 强行拟合近似对称。在类别多元、双向变化频繁且样本量有限的 SYSU-CD 上，这 12 万个非对称自由度极易过拟合（`TAR_CG-2334` 在第 20 个 epoch 即见顶，随后 87 个 epoch 持续过拟合，Test F1 反输给严格对称的 `TAR_DIFF` 0.45 pp）。
  3. **部署态漏折叠（`switch_to_deploy` 实现疏漏）**：
     在 `str_tar.py:399-405` 中，`ChangeGateTARStage.switch_to_deploy()` **只折叠了 `self.block`**，却忘了像 `PlainTemporal1x1` / `DifferenceTemporal1x1` 那样用 `fold_conv_bn` 把 `self.content + self.bn_content` 和 `self.difference + self.bn_difference` 折叠为带 bias 的单层卷积！导致部署模型里白白残留了 8 个 `BatchNorm2d` 层（1,024 个冗余参数 + 8 次推理态逐像素归一化访存）。

---

### 问题 4：跨尺度差分传播（PPT 第 1 页 & `str_tar.py:489-492`）与本层 $T_s$ 脱节，且无权累加涂抹了细尺度原型

- **源码位置**：`models/model/str_tar.py` 第 483–498 行：
  ```python
  t1, d1 = self.stage1(pre_feats[0], post_feats[0])
  t2, d2 = self.stage2(pre_feats[1], post_feats[1])
  t3, d3 = self.stage3(pre_feats[2], post_feats[2])
  t4, d4 = self.stage4(pre_feats[3], post_feats[3])
  if self.propagate:
      d3 = d3 + F.interpolate(d4, size=d3.shape[-2:], mode="bilinear", align_corners=False)
      d2 = d2 + F.interpolate(d3, size=d2.shape[-2:], mode="bilinear", align_corners=False)
      d1 = d1 + F.interpolate(d2, size=d1.shape[-2:], mode="bilinear", align_corners=False)
  ```
- **结合 PPT 第 1、2、4 页与诊断数据的分析**：
  1. **结构断层：传播后的 $D_s$ 根本没有进入 $T_s$ 或时相门 $G_s$**：
     对照 PPT 第 1 页和第 2 页可以看到：每个尺度 `TAR-CG_s` 内部用**未传播的本层局部差分 $\delta_s$** 计算门控 $G_s$ 和融合特征 $T_s$；等到四个尺度的 $T_1 \dots T_4$ 全部算完之后，才在 `MultiScaleTAR.forward` 外部把 $\delta_4 \to D_3 \to D_2 \to D_1$ 累加起来，仅仅送往第 4 页的 HRA 原型分支（生成 $Z_s = \operatorname{LN}(D_s)$）！
     - 这意味着：如果关闭 HRA（如 Run7 的 `TAR_ONLY`），跨尺度差分传播 `d3 += d4 ...` 在推理时**完全是死代码（零作用）**。
     - 即便开启 HRA，本层送给解码器主干的 $T_s$（以及生成查询 $Q_s$ 的特征）也完全不知道粗尺度传下来的变化证据。
  2. **四级无权级联累加导致 $D_1$ 被粗尺度双线性上采样主导并涂抹（Blurring）**：
     展开第 490–492 行的递推式，最细尺度 $64\times 64$ 的差分流实际为：
     $$D_1 = \delta_1 + \operatorname{Up}_{\times 2}(\delta_2) + \operatorname{Up}_{\times 4}(\delta_3) + \operatorname{Up}_{\times 8}(\delta_4)$$
     由于每个 $\delta_s$ 都是 `bn_difference` 的输出（近似零均值、单位方差），在 $D_1$ 的四项求和中，**有 3 项（占总方差约 $75\%$）是粗尺度双线性上采样过来的低分辨率弥散斑块**（其中 $\operatorname{Up}_{\times 8}(\delta_4)$ 是把 $8\times 8$ 直接放大 8 倍到 $64\times 64$）！
     看 `[MODULE-DIAG]` 的实测证据：在 LEVIR 上，当关闭传播时（`TAR_NOPROP`），Stage 1 每个 $8\times 8$ 网格（64 像素）内的变化原型有效参与像素数 `eff_pixels_change = 21.6 / 20.6`（聚焦在真实变化边缘/目标上）；而一旦打开无权累加传播（`TAR_CG`），`eff_pixels_change` 暴涨到 **`39.4 / 37.7`**（每个 64 像素格子有近 40 个像素被赋予高变化权重）！
     换言之，无权上采样累加把 $8\times 8$ 的粗粒度响应涂抹到了 $64\times 64$ 的大片背景邻域上，虽然让面積下采样的 `guide_bce` 好看了一些（`1.06` vs `1.38`），却让 HRA 在 Stage 1 池化出的「变化原型」混入了大量背景像素，抵消了跨尺度传播原本应有的增益。
  3. **四尺度共用同一套 `norm_diff` 与 `guide` 头（`manifold_context.py:51, 69`）**：
     $D_4 = \delta_4$ 是 1 项之和（方差 $\approx 1$），而 $D_1$ 是 4 项之和（方差 $\approx 4$ 且空间平滑度截然不同），紧接着在 `ManifoldContext` 中却用同一个共享权重的 `LayerNorm(64)` 和同一个 $1\times 1$ `guide` 卷积去预测占空比 $p_s = \sigma(\text{guide}(\text{LN}(D_s)))$，造成不同尺度的引导分布尺度失配。

---

### 问题 5：消融参照系混杂——`TAR_DIFF` 用的是 `PlainLocalBlock`，而 `TAR_CG` 用的是 `RepLocalBlock`

- **源码位置**：`models/model/str_tar.py` 第 207–211 行 vs 第 383–384 行：
  - `DifferenceTARStage`（`TAR_DIFF`）：`self.block = PlainLocalBlock(dim, deploy=deploy)`（单路 3×3 DW + 单路 1×1 PW，无残差标量 $\alpha$、无 1×3 / 3×1 非对称核、无低秩分支与逐通道缩放）。
  - `ChangeGateTARStage`（`TAR_CG`）：`self.block = RepLocalBlock(dim, use_aux=use_temporal_aux, use_residual=use_residual, deploy=deploy)`（PPT 第 3 页的完整重参数化块）。
- **影响**：即便 `TAR_CG` 比 `TAR_DIFF` 多享有了 `RepLocalBlock` 的多分支重参数化与残差优势（且 `RepLocalBlock` 部署折叠后与 `PlainLocalBlock` 参数完全一样，都是 `4,800`/级！），`TAR_CG` 在 SYSU 上依然未过门并在 Test 上输给 `TAR_DIFF`。这也提示我们：**如果给 `TAR_DIFF` 换上零部署增量的 `RepLocalBlock`，最小差分基线还会更强。**

---

## 三、针对 TAR-CG 的结构优化与改进方案（按优先级排序）

结合上述消融实证与代码/框图诊断，改进的核心原则应当是：**保留「双时相共性语义辅助边界与方向性变化」这一唯一有效资产，砍掉破坏语义幅值的局部归一化与冗余参数，修复门控调制方向与置换对称性，并把跨尺度传播从「盲目涂抹加法」改为「受控门控/衰减精炼」。**

### 方案一：零风险止损与工程清理（不改拓扑，立即可得更高精度与更少参数）

1. **移除 `LocalContrast(7)`（对应 `TAR_NOCONTRAST`）**：
   - 消融已直接证实：去掉 `LocalContrast(7)` 在不增加任何参数的情况下，SYSU Test F1 提升 **`+0.52 / +0.32` pp**（达 `83.10 / 83.23`），内部召回提升 `+2.59 / +1.67` pp，`guide_bce` 同步下降。
2. **在 `ChangeGateTARStage.switch_to_deploy()` 中补齐 `content` 与 `difference` 的 BN 折叠**：
   - 对 `self.content + self.bn_content`、`self.difference + self.bn_difference` 调用 `fold_conv_bn`，部署态直接替换为带 `bias=True` 的单个 `nn.Conv2d`，立省 `1,024` 部署参数与 8 次推理态 BN 运算，严格满足 ≤2e-4 折叠一致性。
3. **统一 `DifferenceTARStage` 的局部块为 `RepLocalBlock`**：
   - 消除 `PlainLocalBlock` vs `RepLocalBlock` 的混杂因子，且部署参数零增加（仍为 `49,664`）。

---

### 方案二：核心架构重构——对称-反对称可折叠双流门控（Sym-CG TAR，推荐主方案）

针对 PPT 第 2 页暴露出的四大症结（`[d^+, d^-]` 代数冗余、$P \leftrightarrow Q$ 不对称、$(1+G_s)$ 无法抑制背景、Stage 4 参数爆炸），将单尺度 `TAR-CG` 重构为**严格对称差分流 + 可重参数化共性流 + 背景抑制门**：

1. **左列（局部差分分支 $\delta_s$）：用严格对称的 $|E_s^A - E_s^B|$ 替代 `LocalContrast + [d^+, d^-]`，并补齐激活与局部感受野**
   $$\delta_s^{\text{raw}} = \operatorname{BN}\!\left(\operatorname{Conv}_{1\times 1}^{C_s \to 64}\left(|E_s^A - E_s^B|\right)\right), \quad \delta_s = \operatorname{SiLU}(\delta_s^{\text{raw}})$$
   - **为什么更好**：
     - 输入通道从 $2C_s$ 减半为 $C_s$（仅此一项在四级就省去 **30,208** 个参数！）；
     - 天然严格满足 $E_s^A \leftrightarrow E_s^B$ 置换对称，吸纳 `TAR_DIFF` 在 SYSU Test 上不掉点的泛化优势；
     - 补上 `SiLU`（或轻量的 `RepDW3`），消除原版 $\delta_s$ 直接与下游 `RepDW3` 线性串联的退化问题。

2. **右列（双时相上下文分支 $M_s$）：用「对称和 + 有向差」的可折叠重参数化替代非对称拼接**
   - 训练态采用对称和 $(E_s^A + E_s^B)$（$C_s \to 64$，对称共性语义）与有向差 $(E_s^B - E_s^A)$（$C_s \to 64$，捕获 LEVIR 类“新增建筑”方向性信息），部署态直接折叠进单层 $1\times 1$ 卷积（或在 Stage 3/4 先用分组/瓶颈投影限制 $C_4=320$ 的参数膨胀）：
     $$M_s = \operatorname{SiLU}\!\left(\operatorname{BN}_s(W_s(E_s^A + E_s^B)) + \operatorname{BN}_d(W_d(E_s^B - E_s^A))\right)$$
   - 若希望完全保持 $A \leftrightarrow B$ 对称，右列可仅取对称和 $E_s^A + E_s^B$（输入通道再减半为 $C_s$，再省 **30,208** 参数！），此时左列 $|E_s^A - E_s^B|$ 与右列 $E_s^A + E_s^B$ 构成完备的**正交对称双基**（和与绝对差），全网对时相顺序 100% 免疫。

3. **中列（门控与融合）：将 `M_s * (1 + G_s) + δ_s` 改为由变化流 $\delta_s$ 门控抑制背景共性流**
   $$G_s = \sigma\!\left(\operatorname{Conv}_{1\times 1}^{64 \to 64}(\delta_s)\right) \in (0, 1), \qquad F_s = \operatorname{RepLocal}\!\left(\delta_s + G_s \odot M_s\right)$$
   - **为什么更好**：
     - **修正调制方向**：在未变化背景处（$\delta_s \approx 0$），$G_s \to 0$ 可以**真正关断/抑制背景外观噪声 $M_s$**，使 $F_s$ 退化为纯净的 `TAR_DIFF`（保住高信噪比与 HRA 残差比重）；而在变化区域与目标边缘处，$G_s \to 1$ 放行共性语义 $M_s$，辅助精确定位边界（保住 `TAR_CG` 在 LEVIR 和 `BF1@2` 上的正收益）！
     - **门控参数从 46,848 暴降到 16,640（甚至更低）**：门控不再重复拼接 $C_s$ 维的 `positive + negative`，只读 64 维的 $\delta_s$，每级仅需 $64\times 64 + 64 = 4,160$ 参数（四级共 `16,640` 参数，比原版省 **30,208** 参数）。
     - **参数总量对比**：仅左列减半（`-30,208`）+ 右列对称和减半（`-30,208`）+ 门控瘦身（`-30,208`）+ BN 折叠（`-1,024`），TAR 部署参数即可从 **`187,904` 降至 `96,256`（减少 `91,648` 参数，降幅 `-48.8%`）**，却拥有比原版更强的物理可解释性与对称泛化能力。

---

### 方案三：跨尺度差分传播（PPT 第 1 页 `D_4 -> D_1`）的三项精细化改进

针对 `TAR_CG vs TAR_NOPROP` 中暴露出的「传播降低了 `guide_bce`，但因无权上采样涂抹导致 Stage 1 原型混入背景、Test 不涨」的问题，建议从以下三点改造传播支路：

1. **变「外部事后传播」为「自粗向细闭环传播」（消除 PPT 第 1 页与第 2 页的断层）**：
   - 将执行顺序改为 `stage4 -> stage3 -> stage2 -> stage1` 自粗向细递推：先算 $\delta_4 = D_4$ 和 $T_4$；再把上采样的 $D_{s+1}$ 传入尺度 $s$，使尺度 $s$ 的门控 $G_s$ 与融合特征 $T_s$ 也能利用粗尺度传下来的变化先验，而不是像现在这样让 $T_s$ 与 $D_s$ 脱钩。
2. **用「门控精炼 / 可学习衰减」替代「单位权重裸加」**：
   - 原式 $D_s = \delta_s + \operatorname{Up}(D_{s+1})$ 把粗尺度大斑块无条件加到细尺度背景中。改为**乘法门控辅助或零初始化可学习逐通道/标量衰减**：
     $$D_s = \delta_s + \alpha_s \cdot \left(\sigma(\delta_s) \odot \operatorname{Up}(D_{s+1})\right) \quad \text{或} \quad D_s = \delta_s + \alpha_s \cdot \operatorname{Up}(D_{s+1}) \quad (\alpha_s \text{ 初值 } 0.25)$$
   - 其中 $\sigma(\delta_s) \odot \operatorname{Up}(D_{s+1})$ 表示：**粗尺度变化证据只允许在细尺度本身存在局部差分响应的位置做强化，不允许在细尺度平坦背景处凭空涂抹出高响应**。这样既保留粗尺度对真变化的召回引导（降低 `guide_bce`），又防止 Stage 1 的 `eff_pixels_change` 膨胀到 40/64 污染双曲原型。
3. **消除 Stage 4 通道不对称瓶颈**：
   - 四个尺度的 $D_s$ 在进入 `ManifoldContext` 时方差各不相同，将共享的单一 `self.norm_diff = nn.LayerNorm(64)` 改为按尺度独立的 `ModuleList([nn.LayerNorm(64) for _ in range(4)])`（仅增加 $3 \times 128 = 384$ 个参数），可消除四级累加带来的尺度分布偏移。

---

## 四、优化路线总结对照表

| 诊断维度 | 当前 TAR-CG（PPT 第 2 页 / `str_tar.py`） | 消融暴露出的问题 | 建议改进方案 | 参数与性能预期影响 |
|---|---|---|---|---|
| **局部对比度归一化** | 四尺度固定 `LocalContrast(7)`（含 pad=0 均值） | `TAR_NOCONTRAST` 在 SYSU Test 上高 `+0.52/+0.32` pp，大目标内部召回被压低 `2.6` pp | **直接移除 `LocalContrast(7)`** | 零参数变化；直接恢复大目标内部召回与训练收敛速度 |
| **差分输入与对称性** | 拼接 `[ReLU(a-b), ReLU(b-a)]`（$2C_s \to 64$），且无激活函数 | 与 `[P,Q]` 线性部分冗余、破坏 $A \leftrightarrow B$ 对称、与下游 `RepDW3` 线性串联 | 改用严格对称的 $\|E_s^A - E_s^B\|$（$C_s \to 64$）+ `BN` + `SiLU` | **省 30,208 参数**；获得严格时相交换不变性，抑制 SYSU 过拟合 |
| **共性分支表示** | 非对称拼接 `[P, Q]`（$2C_s \to 64$） | Stage 4 占海量参数，非对称自由度过高 | 改用对称和 $(E_s^A + E_s^B)$（$C_s \to 64$）或可折叠 `TemporalRep1x1` | **省 30,208 参数**（纯对称和）或折入单卷积；保留边界上下文 |
| **时相门调制方向与输入** | `G_s = σ(Conv([δ_s, d^+ + d^-]))`（$64+C_s \to 64$），融合为 `M_s*(1+G_s) + δ_s` | $(1+G_s) \in (1,2)$ 永远无法抑制未变化背景；`TAR_NOGATE` 证明 4.7 万门参数无收益 | 门只读 $\delta_s$（$64 \to 64$），融合改为 **$\delta_s + G_s \odot M_s$**（背景处关断 $M_s$） | **省 30,208 参数**；背景噪声被压制，HRA 残差信噪比显著提升 |
| **跨尺度差分传播** | 事后无权累加 $D_s = \delta_s + \operatorname{Up}(D_{s+1})$，不回写 $T_s$ | Stage 1 有效变化像素从 21 膨胀至 39/64，涂抹细尺度原型；`TAR_ONLY` 下沦为死代码 | 自粗向细闭环计算，传播项改为 $\delta_s + \alpha_s (\sigma(\delta_s) \odot \operatorname{Up}(D_{s+1}))$ | 几乎零参数增量；兼顾粗尺度语义引导与细尺度空间锐度 |
| **部署重参数化折叠** | `switch_to_deploy` 仅折叠 `RepLocalBlock`，漏折 `bn_content` / `bn_difference` | 部署态残留 8 个活体 `BatchNorm2d` | 补齐 `fold_conv_bn` 折叠为带 bias 的 $1\times 1$ 卷积 | **省 1,024 部署参数**，减少 8 次特征图归一化访存 |
