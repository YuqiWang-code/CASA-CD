# CASA-DualStream / Run3　Run2 诊断与优化方案（D1 + A1 + A2 + D3 + 四项训练增强）

**Run3 以提升指标为最高优先级：所有结构改动与训练配方改动服务于最终 F1，先把指标提升，再在后续阶段开展机制分析。** 本版按“优化 Run2 而不是重构两个模块”的目标收缩：保持 Run2 的 4 尺度编码器/解码器对称口径（S1–S4 + 4 级 DCR），不引入 S0、五尺度解码、FDH、图像级上下文分支或 EMA；同时在训练中加入 §3.3 的四项数据增强（两期共享光度、两期独立光度、只放大随机裁剪、小目标中心裁剪），并将优化器由 Run2 的 Adam+L2 替换为 **AdamW 解耦权重衰减**。只对 Run2 两个创新点做已由冻结权重探针证实的定点修复（D1 + A1），并在两个创新点内部各加入一个低风险结构精修（D3 上采样对齐、A2 可学习投影尺度）；更大的改动列为备选或后续独立实验：

- **解耦模块（MCCD-GP，含 D3 上采样对齐）**：保留 Run2 的 4 尺度分解（S1/S4 普通均值/差分，S2/S3 MCCD），只把差异流 `D` 的无门控双线性累加改为 `RMSNorm + 标量门控` 的归一化残差传播（D1），并在每次双线性上采样后加一个 identity 初始化的深度可分离 3×3 对齐卷积（D3）；不扩尺度、不改分解公式、不改内容流 `M`。
- **双曲成对原型注意力（GHPA-R3，含 A2 可学习投影尺度）**：保留 Run2 的几何与成对原型读出核心（4 尺度、8 对、16 维、固定曲率 -1、固定温度 0.16、`proj` 共享等），做四处定点修复：① 锚点改为等切向量半径约束，消除 `P+`/`P-` 半径差引入的查询无关常数偏置；② 去掉中心化与 `p(1-p)` 融合饥饿，改为直接残差 `z = z0 + 平均(Up(证据logit))`，并给证据加每尺度 2 个参数的仿射校准；③ 给证据增加直接的逐尺度 BCE+Dice 辅助监督；④ 把固定 `/4` 的投影尺度改为每尺度 2 个可学习正尺度（A2，初值 0.25，与 Run2 完全等价）。
- **解码器、四臂定义与评估口径保持不变，训练配方升级**：DCR 不解码 5 层、不增加输出头；四臂仍为 `ALL / WO_ATTN / WO_MCCD / BASE`；步数、学习率、warmup、`--guide-weight 0.1`、`selection_split=val`、test 阈值 0.5 均沿用 Run2；优化器改为 AdamW（主体组 `weight_decay=0.01`，注意力无衰减组 `0`），训练数据增强改为 §3.3 的四项（共享光度、独立光度、放大随机裁剪、小目标中心裁剪），替换 Run2 的 `RandomCropResize(8)`；证据辅助损失新增 `--evidence-weight 0.1`。A3（证据空间平滑）列为备选/下一轮；D4（MCCD 统一全尺度）作为零参数 A/B；A4（删 guide 头）作为可解释性清理；D5、A6 留到后续独立实验；D2（逐通道门控）、A5（可学习温度）也不纳入本轮。Run3 参数预算已对应到当前 `models/` 与 `train_scripts/CASA-DualStream/Run3/` 实现，并已在本机 CPU 与服务器 GPU1 预检通过（2026-12-19 20:52，`DUAL_SLOTS=3`）；**8 组训练已于 2026-12-20 09:45:41 全部完成（`failed=[]`），正式结果见 §8。**

| 关键问题 | Run2 已观测到的证据 | Run3 定点处理 |
|---|---|---|
| 解耦模块的瓶颈 | 差异流自顶向下无门控累加：S1 局部能量占比仅 SYSU 6.0% / LEVIR 5.4%，上采样粗尺度/局部 RMS 比 3.95/4.21；S2 局部占比 17.5%/15.2%；`cos(local, up)` 在 SYSU S1–S3 为 0.013/0.032/0.041，LEVIR 为 −0.016/−0.026/0.186，上采样后存在明显空间/通道错位。S2/S3 的 C/R 与 d/p 投影余弦接近 0，说明 C/R 分解本身没有塌缩。 | 保留 4 尺度与所有分解公式；D1 加 `D_s = RMSNorm_s(D_s^loc + α_s·U_s)`，`α_s` 为 3 个可学习标量（初值 0.25/0.45/0.80）；D3 令 `U_s = DWConv3x3_s(BilinearUp(D_{s+1}))`（depthwise 3×3、无偏置、identity 初始化）；新增 1,923 参数（D1 195 + D3 1,728）。 |
| 注意力为什么像 no-op | 冻结 Run2 ALL best 权重：中心化证据 std 只有主 logits std 的 3.6%（SYSU）/1.4%（LEVIR）；去掉证据后 test F1 仅变化 ≤0.0003；查询范数 0.12–0.52、锚点范数 1.2–2.3；`P+`/`P-` 半径不等带来与查询无关的常数偏置；固定 `/4` 使 query/value 与锚点几何尺度失配；`w∝p(1-p)` 权重压制主分支自信像素的证据；证据无直接监督。 | 等半径锚点（4 个半径标量）；证据仿射校准 `ẽ=exp(g)·e+b`（8 参数）；去掉中心化与 `p(1-p)`，直接残差融合；新增证据 BCE+Dice 监督（权重 0.1）；A2 把固定 `/4` 改为每尺度可学习正尺度 `η^M_s,η^D_s`（8 参数，初值 0.25 等价 Run2）。4 尺度、8 对原型、16 维、温度 0.16 等核心全部保留。 |
| 开销与参数 | Run2 ALL 训练/部署 1,991,181/1,953,537 参数、部署 0.9535 GFLOPs；四臂已完成 8 组。 | Run3 ALL 训练/部署 1,993,124/1,955,480 参数（各 +1,943，约 +0.10%），部署 GFLOPs 实测 0.9566（+0.0031，约 +0.33%）；WO_ATTN 1,988,943/1,951,364、0.9423，WO_MCCD 1,993,124/1,955,480、0.9640，BASE 1,953,740/1,916,161、0.8781；D3 在 S1–S3 上采样后增加 3 个 depthwise 3×3，A2/D1 为逐元素标量操作；四臂已完成 8 组；§3.3 数据增强不增加模型参数与 GFLOPs。 |
| 训练数据与泛化 | Run2 仅有轻量几何增强；SYSU 过拟合、LEVIR 小目标与边界误差明显。 | 新增 §3.3 四项数据增强：共享光度（p=0.50）、独立光度（p=0.30）、放大随机裁剪（p=0.45）、小目标中心裁剪（p=0.25）；裁剪与光度各自互斥分支，四臂共享同一增强配方。 |

## 1　Run2 端到端结果与诊断

### 1.1　正式结果（seed 2334，val 选模，`independent_test=true`，test 阈值 0.5）

Run2 只完成了 LEVIR / SYSU × 四臂共 8 组训练；WHU / CDD 没有 Run2 端到端结果，不能写成模型效果。

| 数据集 | 臂 | Val 最优 F1 | Test F1 | Test Recall | Test Precision |
|---|---|---:|---:|---:|---:|
| LEVIR-CD | ALL | 0.9120 | 0.9059 | 0.9016 | 0.9103 |
| LEVIR-CD | WO_ATTN | 0.9126 | 0.9062 | 0.8970 | 0.9156 |
| LEVIR-CD | WO_MCCD | 0.9125 | 0.9049 | 0.8948 | 0.9152 |
| LEVIR-CD | BASE | 0.9116 | 0.9026 | 0.8838 | 0.9222 |
| SYSU-CD | ALL | 0.8068 | 0.8155 | 0.8152 | 0.8157 |
| SYSU-CD | WO_ATTN | 0.8038 | 0.8084 | 0.7816 | 0.8370 |
| SYSU-CD | WO_MCCD | 0.7927 | 0.8035 | 0.7815 | 0.8267 |
| SYSU-CD | BASE | 0.7933 | 0.7973 | 0.7532 | 0.8468 |

| 臂 | 训练参数 | 部署参数 | 部署 GFLOPs |
|---|---:|---:|---:|
| ALL | 1,991,181 | 1,953,537 | 0.9535 |
| WO_ATTN | 1,987,020 | 1,949,441 | 0.9392 |
| WO_MCCD | 1,991,181 | 1,953,537 | 0.9609 |
| BASE | 1,953,740 | 1,916,161 | 0.8781 |

与项目目标（LEVIR F1≥92、SYSU F1≥84、WHU≥95、CDD≥97）相比：LEVIR ALL 差 1.41pp，SYSU ALL 差 2.45pp；当前结果只有单 seed，无多 seed 方差与显著性。SYSU 上 ALL 比 WO_ATTN 高 0.71pp、比 WO_MCCD 高 1.20pp、比 BASE 高 1.82pp。

### 1.2　训练日志：SYSU 过拟合与置信度漂移，LEVIR 相对平稳

从 8 份 `train_log.txt` 逐 epoch 解析（验证集每 epoch 评估，`selection_split=val`）：

| 数据集/臂 | 训练 epoch | 最优 epoch | Val 最优 F1 | Test F1 | 训练 F1（best / last） | Val loss（best / last） | 备注 |
|---|---:|---:|---:|---:|---|---|---|
| SYSU / ALL | 107 | 12 | 0.8068 | 0.8155 | 0.8869 / 0.9701 | 2.330 / 4.126 | 末段召回 0.809→0.672，precision 0.805→0.855；last test F1 0.7776 |
| SYSU / BASE | 107 | 27 | 0.7933 | 0.7973 | 0.9224 / 0.9702 | — | best 训练/测试 gap 12.5pp；last test F1 0.7774 |
| LEVIR / ALL | 181 | 116 | 0.9120 | 0.9059 | 0.9308 / 0.9357 | 0.810 / 0.877 | 训练/测试 gap 2.5pp，训练较平稳 |

- SYSU 的 val F1 在 epoch 1 为 0.7768、epoch 12 达到 0.8069 后整体回落，末段 0.7528；验证 loss 翻倍而训练 loss 继续下降，属于典型过拟合 + 后期置信度漂移。**早停在 Run2 里已经贡献了主要收益，而不是训练不足。**
- LEVIR 训练平稳，val F1 在 0.901–0.913 附近波动，最优 epoch 116 才出现；主要误差不是过拟合，而是边界分辨与小目标。
- 训练配置（Run2 `casa_dualstream_run2_v1`）：seed 2334、attention_seed 2334、40,000 steps、batch 32、基础 lr 5e-4（`learning_rate` 为 200 步线性 warmup 后按 `(1 - step/total)^0.9` 多项式衰减，**不是余弦调度**）、warmup 200、weight decay 1e-4（注意力无衰减组权重衰减 0）、guide weight 0.1。Run3 保持步数、学习率、warmup、betas 与评估口径不变，将优化器替换为 **AdamW** 并采用解耦权重衰减（主体组 `weight_decay=0.01`，注意力无衰减组 `0`）；训练增强升级为 §3.3 的四项，并增加证据辅助损失项。Run2 的 `weight_decay=1e-4` 是 Adam 内部的 L2 项，若直接搬到 AdamW 下过弱，因此 Run3 单独设为 `0.01`。

### 1.3　误差空间结构：两库问题不同

对 Run2 ALL best 权重做逐图/逐像素误差分解（`error_analysis_run2.py`，test 全量）：

| 指标（ALL, test） | SYSU | LEVIR | 解释 |
|---|---:|---:|---|
| GT 边界带（2px）Recall | 0.5003 | 0.7751 | LEVIR 边界带召回明显偏低 |
| FN 中落在 GT 边界带的比例 | 0.1451 | 0.6850 | LEVIR：约 2/3 漏检贴着边界 |
| GT 内部 Recall | 0.8331 | 0.9558 | SYSU：内部仍有 16.7% 漏检 |
| 背景边界带预测率 | 0.37517 | 0.20890 | LEVIR：边界带误报高 |
| FP 中落在背景边界带的比例 | 0.1112 | 0.7505 | SYSU：仅 11% FP 在边界带 |
| 背景远区预测率 | 0.05138 | 0.00121 | SYSU：远区仍有 5.1% 误报 |
| FP 中落在背景远区的比例 | 0.8888 | 0.2495 | SYSU：89% 误报远离边界 |
| FN 到预测边界的距离 >6.5px | 0.7003 | 0.1280 | SYSU：大块内部漏检 |
| FP 到预测边界的距离 >6.5px | 0.7781 | 0.1440 | SYSU：大块误报 |
| FP 像素落在 >2048px 大连通域 | 75.4% | 少量 | SYSU：误报是成片语义误判而非孤立噪点 |
| 空图情况 | 无空图 | 1113/2048 为空；仅 36 张有空预测，FP 12,043（约 2% 总 FP） | 两库都不是靠“空图阈值”造成误差 |

补充：LEVIR GT 尺寸召回约为 1–8px 4.1%、9–32px 17.4%、33–128px 56.0%、129–512px 83.8%、513–2048px 91.6%、>2048px 88.4%；FP 连通域中 1–8px 有 33,640 个（12.1% FP 像素），9–32px 8,198 个（22.6%），33–128px 3,554 个（34.5%）。SYSU GT 尺寸召回更依赖大块（>2048px 82.4%，513–2048px 52.4%，129–512px 31.5%）。

**结论：**
1. LEVIR 的边界/小目标误差需要保留局部差异细节；Run3 不改变分辨率，但先修复差异流中粗尺度覆盖局部的问题（§4），让已有 S1 64×64 差异细节不再被压到 5–6% 能量。
2. SYSU 的错误远离边界、成片出现，需要证据分支真正参与决策并受到监督（§5），以及后续单独验证训练正则；Run3 先把注意力从 no-op 修成有效通路。

### 1.4　Run2 两个创新点的机制探针

以下探针基于冻结的 Run2 ALL best 权重与冻结特征，验证集/测试集各全量；探针代码在 `tools/CASA-DualStream/Run3/`，结果 JSON 在 `outputs/CASA-DualStream/Run2/analysis/run3_probe/`。这些是**离线诊断**，不是端到端新模型结果。

#### 1.4.1　双曲注意力：证据幅度小、几何失配、融合饥饿、无直接监督

**（a）证据对最终决策影响很小**

| Test 统计 | SYSU | LEVIR |
|---|---:|---:|
| 主 logits `z0` 的 std | 6.40 | 13.41 |
| 中心化证据 `e_c` 的 std | 0.231 | 0.186 |
| 证据/主 logits 幅度比 | 3.6% | 1.4% |
| `corr(z0, target)` | 0.767 | 0.838 |
| `corr(e_c, target)` | 0.526 | 0.152 |
| full F1（ALL 推理） | 0.81551 | 0.90592 |
| 去掉证据（no_evidence） | 0.81552 | 0.90589 |
| 去掉中心化（no_center） | 0.81527 | 0.90597 |
| 均匀注意力（uniform α） | 0.81549 | 0.90589 |

full 与 no-evidence 的 test F1 差 ≤0.0003；证据对最终预测几乎是 no-op。SYSU 上证据相关 0.526 看似不低，但进入 logits 后只有 3.6% 的幅度且被中心化，不能翻转高置信错误的 DS 预测；LEVIR 上证据相关只有 0.152，几乎无判别力。

**（b）几何尺度失配与锚点半径偏置**

| Test 统计（S1→S4） | SYSU | LEVIR |
|---|---|---|
| Query 切向量范数均值 | 0.267 / 0.302 / 0.294 / 0.520 | 0.145 / 0.184 / 0.118 / 0.124 |
| Value 切向量范数均值 | 0.763 / 0.753 / 0.723 / 0.685 | 0.247 / 0.209 / 0.169 / 0.147 |
| 锚点范数均值（每尺度） | 1.40 / 1.35 / 1.32 / 1.22（std 0.351） | 1.93 / 2.31 / 2.12 / 1.50（std 0.632） |
| 注意力熵（nats，8 原型，max ln8=2.079） | 0.380 / 0.981 / 0.850 / 0.711 | 0.415 / 0.376 / 0.253 / 1.068 |
| 投影权重范数 `proj_m / proj_d` | 0.855 / 0.982 | 0.454 / 0.222 |

Run2 的锚点 `(K, P+, P-)` 是独立随机初始化的 16 维切向量再 Lorentz 提升，三个点的范数不保证相同。记 Lorentz 内积 $\langle Q,P\rangle=Q_0P_0-u_Q\cdot p$，则：

$$
H^- - H^+ = Q_0(P^-_0-P^+_0) - u_Q\cdot(p_- - p_+),
$$

其中第一项 $Q_0(P^-_0-P^+_0)$ 与查询方向无关。它作为每个原型的常数偏置进入对比值，被注意力加权后大部分成为空间常数，再被 `_center_evidence` 减掉；真正随空间变化的 $u_Q\cdot(p_--p_+)$ 又因为 query 范数只有 0.12–0.52、anchor 范数 1.2–2.3 而被压缩。**这解释了为什么注意力权重可以变化但证据几乎不改变输出。**

**（c）融合饥饿与无监督**

- `_center_evidence` 使用 $\log w=-\operatorname{softplus}(z_0)-\operatorname{softplus}(-z_0)=-|z_0|$，即 $w\propto \sigma(z_0)(1-\sigma(z_0))=p(1-p)$：主分支越自信的像素，证据权重越小；同时对证据做空间加权去均值，**全局/大块一致偏置被减掉**，正好与 SYSU 的“大块内部高置信错误”冲突。
- 证据只经过主损失间接回传，训练期唯一的辅助监督是 `guide` 头（1×1 Conv on `|D̂|`，面积 BCE 权重 0.1，65 个参数），它不构造原型也不监督证据；温度固定 0.16，曲率固定，没有逐尺度证据尺度校准。部署时 guide 头被删除，所以训练参数 4,161 vs 部署 4,096。
- Run2 ALL vs WO_ATTN 的 SYSU +0.71pp 与当前证据幅度偏小的情况同时存在，Run3 通过 A1/A2 与证据直接监督让证据分支真正参与输出。

#### 1.4.2　解耦模块：粗尺度无门控传播压过局部细节

| 数据集/尺度（test） | `up/local` RMS 比 | 局部能量占比 | `cos(local, up)` |
|---|---:|---:|---:|
| SYSU S1 | 3.945 | 0.060 | 0.013 |
| SYSU S2 | 2.145 | 0.175 | 0.032 |
| SYSU S3 | 1.120 | 0.427 | 0.041 |
| LEVIR S1 | 4.214 | 0.054 | −0.016 |
| LEVIR S2 | 2.397 | 0.152 | −0.026 |
| LEVIR S3 | 1.311 | 0.314 | 0.186 |
| S4 | —（最粗，无传播） | 1.000 | — |

局部能量占比按 $\|D^{\mathrm{loc}}_s\|^2/(\|D^{\mathrm{loc}}_s\|^2+\|\operatorname{Up}(D_{s+1})\|^2)$ 计算。Run2 的 `d_list[i] = d_list[i] + interpolate(d_list[i+1])` 没有可学习权重和归一化：到 S1 时局部差异只占 5–6% 能量，边界/小目标信号被粗尺度的语义差异覆盖。D 流尺度 RMS（SYSU S1→S4）为 0.312/0.536/0.787/0.908，而 M 流为 0.499/0.810/0.992/0.924；LEVIR D 0.191/0.322/0.448/0.599、M 0.290/0.436/0.733/0.550。另一方面，S2/S3 的冻结投影统计中 `cos(proj_c, proj_r)=0.018/0.157`、`cos(proj_d, proj_p)=0.016/0.0027`，C/R 与 d/p 分支没有共线退化，说明**保留 C/R 内容分解与现有 4 尺度结构是合理的，问题集中在传播失衡**。

### 1.5　由诊断形成的可证伪假设

| 编号 | 假设 | 可观测判据 | 对应改动 |
|---|---|---|---|
| H1 | 门控+归一化残差传播与上采样对齐能恢复差异流的局部细节，且不破坏尺度的粗语义 | S1 局部能量占比由 5–6% 明显上升（初始化约 50%，训练后目标 ≥35%）；传播层与对齐卷积梯度非零；no-op 守卫输出不同于 Run2 等价路径；LEVIR 边界带/小目标误差下降 | §4 MCCD-GP（D1 + D3） |
| H2 | 等半径锚点 + 可学习投影尺度 + 无中心化直接残差 + 证据直接监督能让证据真正参与推理 | 证据/主 logits std 比显著高于 1.4–3.6%；证据–target 相关提升；`η^M_s,η^D_s` 有可辨识变化且不塌缩/爆炸；ALL > WO_ATTN 在 SYSU 上成立且 LEVIR 不降 | §5 GHPA-R3（A1 + A2） |
| H3 | 结构改动统一服务于指标提升 | 四臂均用同一 4 尺度编码器/4 级 DCR/同一 §3.3 训练增强配方，只有解耦（D1+D3）与注意力（A1+A2）两处开关变化；最终以指标提升为准 | §7 |

## 2　设计边界与不变量

### 2.1　四库约束对 Run3 的约束（复核）

数据统计沿用 [RSML-3 服务器环境与变化检测数据统一说明](../../../RSML-3_服务器环境与变化检测数据统一说明.md) 与 Run2 的冻结特征分析；下表只列直接约束 Run3 设计的数字（训练/验证划分）。

| 数据集 | 变化率（train/val） | 空图比例 | 2px 边界带占比 | 其他关键观测 | Run3 设计含义 |
|---|---:|---:|---:|---|---|
| LEVIR-CD | 4.59% / 4.20% | 55.5% / 57.4% | 29.2% | 小连通域数量占 77.3%、面积占 53.7%；背景/前景 RGB 均差 44.65/60.95，背景≥前景的图占 52.6% | 边界与小目标优先；本地差异传播修复直接针对 S1；不引入新的空图误报分支 |
| SYSU-CD | 21.34% / 21.53% | 0% | 5.6% | 最大连通域面积占变化面积 95.4%；12.0% 训练图至少半幅变化；验证背景/前景 RGB 均差 35.03/58.11，背景≥前景占 7.3% | 大块语义与全局证据优先；让注意力证据真正进入 logits；过拟合留待单独正则实验 |
| WHU-CD | 4.30% / 4.93% | 74.6% | 10.2% | 小连通域面积仅 2.65%；背景/前景 RGB 均差 35.77/78.72，背景≥前景占 22.7% | Run2 未端到端训练；Run3 后先验证空图与大建筑内部 |
| CDD-CD | 12.24% / 12.00% | 0.7% / 0% | 15.5% | 小连通域数量占 78.9%、面积占 10.4%；背景/前景 RGB 均差 68.36/68.98，背景≥前景占 42.8%，p90 时相漂移 124.1 | Run2 未端到端训练；强色差不能当变化判据，后续需单独验证 |

Run3 评估顺序：先 LEVIR / SYSU（Run2 有可比基线），再 WHU / CDD；不能把 Run2 的冻结特征分析或四库统计当作 WHU/CDD 的模型结果。

### 2.2　必须保持的不变量

1. **编码器-解码器对称**：编码器只取 S1–S4 四个尺度（24@64²、32@32²、96@16²、320@8²），DCR 保持 Run2 的 4 级结构（64²/32²/16²/8²）与 4 个深监督输出；不使用 S0（16@128²），不新增 128² 解码级或 256² 细节头。
2. **两个创新点的核心思路不变**：解耦仍是“内容 M / 差异 D 双流 + 粗到细差异传播”，只在传播中加入门控、RMSNorm 与 identity 初始化的 depthwise 3×3 上采样对齐（D1+D3）；注意力仍是“完整逐像素空间查询 Q + 每尺度 8 对（K, P+, P-）压缩原型 KV + Lorentz 双曲内积/对比 + 标量证据”，只把固定 `/4` 改为每尺度可学习正尺度（A2）并做 A1 修复。
3. **四臂与评估口径不变，训练配方升级**：`ALL / WO_ATTN / WO_MCCD / BASE` 的开关含义与 Run2 相同；`WO_MCCD` 仍是全尺度普通均值/差分分解（不更名、不换成其他分解）；步数、batch、学习率、warmup、`--guide-weight 0.1`、`selection_split=val`、test 阈值 0.5 均沿用 Run2。优化器替换为 **AdamW**（betas `(0.9, 0.99)`、eps `1e-8`、主体组 `weight_decay=0.01`，注意力无衰减组 `0`）；训练数据增强改为 §3.3 的四项（共享光度、独立光度、放大随机裁剪、小目标中心裁剪），替换 Run2 的 `RandomCropResize(8)`；证据辅助损失新增 `--evidence-weight 0.1`。
4. **不改变评估口径**：正式指标只取完整 `TEST RESULTS` 区块；不通过调 test 阈值补救；单 seed 结果不写成稳定显著性结论。

## 3　改后的 DualStream 总体结构

### 3.1　结构总览（ASCII）

```text
  a: 1x3x256x256                         b: 1x3x256x256
        \                                   /
         +---------------+------------------+
                         | concat -> 6ch stem |
                         v
        +------------------------------------------+
        | MobileNetV2 shared encoder (ImageNet)    |
        | 出口: S0 16@128^2 (丢弃, 不接入)          |
        |       S1 24@64^2   S2 32@32^2            |
        |       S3 96@16^2   S4 320@8^2            |
        +-----+------------+-----------+-----------+
              |            |           |           |
        +-----+------------+-----------+-----------+
        |   MCCD-GP 解耦模块 (§4, 含 D3 对齐)       |
        |   尺度仍为 S1..S4；M,D 各 64ch            |
        |   S1/S4: 普通均值/差分；S2/S3: MCCD        |
        |   仅 D 流: U_s = DWConv3x3_s(Up(D_s+1))    |
        |            (depthwise 3x3, identity init) |
        |            D_s = RMSNorm(D_s^loc+alpha_s U_s)|
        |   M 流保持尺度内 local                    |
        +-----+------------+-----------+-----------+
              |            |           |
              | M_s,D_s    |           |
              v            v           |
    +----------------+  +----------------------------+
    | GHPA-R3 (§5)   |  | DualStreamFusion (Run2)    |
    | 4 尺度双曲成对 |  | 每尺度 [M;D] 128->64 1x1   |
    | 原型注意力     |  | 无偏置                     |
    | + A2 投影尺度  |  +--------------+-------------+
    | 输出 e~_s      |                 | t1..t4
    | (1@各尺度)     |                 v
    +-------+--------+                 v
            |             +----------------------------+
            |             | DCRDecoder (Run2 原样)     |
            |             | 4 级: d4=t4 -> d3 -> d2    |
            |             |       -> d1=refine(64@64)  |
            |             | 共享 head 64->1 x4 深监督   |
            |             +--------------+-------------+
            |                            | z0 = Up(head(l1)) 1@256^2
            |                            v
            +-----> 直接证据残差: z = z0 + (1/4)*sum_s Up(e~_s)
                               (无中心化, 无 p(1-p) 权重, 无 detach)
                                         |
                                         v
                    主 logits 1@256^2 -> sigmoid -> 阈值 0.5
                    深监督: z 以及 Up(head(l2..l4))，共 4 个输出
```

> 四臂说明：`ALL` = MCCD-GP（D1 + D3）+ GHPA-R3（A1 + A2）+ DualStreamFusion + DCR；`WO_ATTN` = MCCD-GP（D1 + D3）+ Fusion + DCR（无注意力，无证据残差）；`WO_MCCD` = 普通分解（全部 S1–S4）+ 同样的门控/对齐传播（D1 + D3）+ GHPA-R3（A1 + A2）+ Fusion + DCR；`BASE` = 不经过 DualStream，编码器 S1–S4 特征经 `EncoderFusion`（每尺度 2c→64，共 60,416 参数）接同一个 DCR（与 Run2 完全一致）。

### 3.2　各阶段张量形状（输入 1×3×256×256，B 省略）

| 阶段 | 输出/中间量 | 形状 | 训练 / 部署参数 |
|---|---|---|---:|
| MobileNetV2 | S1..S4（S0 丢弃） | 24@64², 32@32², 96@16², 320@8² | 1,811,712 / 1,811,712 |
| MCCD-GP（§4，含 D3） | M_s,D_s（s=1..4） | 每流 64ch，逐尺度同空间 | 62,851 / 62,851 |
| DualStreamFusion | t1..t4 | 64@64², 64@32², 64@16², 64@8² | 32,768 / 32,768 |
| GHPA-R3（§5，含 A2） | ẽ_s | 1@64², 1@32², 1@16², 1@8² | 4,181 / 4,116 |
| DCRDecoder（Run2 原样） | l1,d2,d3,d4 | 64@64², 64@32², 64@16², 64@8² | 81,547 / 43,968（含折叠） |
| 主 head（共享） | 4 个深监督 logits | 1@64²,1@32²,1@16²,1@8² | 65 / 65 |
| **ALL 合计** | — | — | **1,993,124 / 1,955,480** |

`ALL` 相对 Run2 仅增加 **1,943 个参数**（训练端 +1,943、部署端 +1,943，约 +0.10%）：解耦传播 D1 +195、上采样对齐 D3 +1,728，注意力等半径锚点 +4、证据校准 +8 与可学习投影尺度 A2 +8。训练/部署差仍为 37,644（DCR 折叠差 37,579 + guide 头 65 个仅在训练期保留的参数）。

### 3.3　训练数据增强（Run3 新增，提升指标优先）

Run2 训练阶段只有轻量几何增强（`RandomCropResize(8)`、水平/垂直翻转、90° 旋转、时相交换），没有光度增强。Run3 以提升指标为最高优先级，在保持验证/测试流程、数据划分与模型结构接口不变的前提下，将训练增强升级为以下四项；四项均同步作用于 `a/b` 两期图像，标签只做几何同步变换，不改变二值标注语义。

#### 3.3.1　四项增强定义

| 编号 | 名称 | 触发概率 | 参数采样 | 作用与实现要点 |
|---|---|---:|---|---|
| `Aug-1` | 两期共享光度（Shared Photometric） | 0.50 | 亮度 `±0.20`、对比度 `±0.20`、饱和度 `±0.15`、Gamma `∈[0.8, 1.2]` | 两期使用**同一组**随机参数；在 `[0,1]` 浮点空间执行，顺序固定 Gamma→亮度→对比度→饱和度，每步 clip 到 `[0,1]`；仅改图像、不改 mask；模拟两期共有的光照/传感器差异。 |
| `Aug-2` | 两期独立光度（Independent Photometric） | 0.30 | 每期独立采样：亮度 `±0.10`、对比度 `±0.10`、Gamma `∈[0.9, 1.1]`（无饱和度项） | 两期使用**独立**参数；在 `[0,1]` 浮点空间执行，顺序 Gamma→亮度→对比度，每步 clip；仅改图像、不改 mask；模拟跨时相光照/阴影/传感器变化。 |
| `Aug-3` | 只放大随机裁剪（Zoom-only Random Crop） | 0.45 | 缩放因子 `s∈[0.80, 1.00]`，裁剪边长 `L=round(256·s)`（即 205–256） | 随机选择裁剪左上角，对 `a/b/label` 同步裁剪后 `a/b` 双线性、`label` 最近邻缩回 `256×256`；提供 1.0–1.25× 放大，不改变标签；替代 Run2 的 `RandomCropResize(8)`。 |
| `Aug-4` | 小目标中心裁剪（Small-object Center Crop） | 0.25 | 窗口边长 `L∈[128,192]`，等效放大 `(256/L)²≈1.78–4.0×` | 从 `label` 连通域中优先选择面积 `1–32 px` 的变化小目标（多目标时随机加权选取一个），以其质心为窗口中心，采样并夹紧窗口使目标完整保留且窗口不越界；对 `a/b/label` 同步裁剪并缩回 `256×256`（`a/b` 双线性、`label` 最近邻）；无 1–32 px 小目标时回退到随机变化连通域，整幅无变化时回退为不裁剪。 |

光度操作的逐样本公式（`x` 为 `[0,1]` 浮点图像）：

- Gamma：`x ← clip(x^γ, 0, 1)`；
- 亮度：`x ← clip(x + δ_b, 0, 1)`；
- 对比度：`x ← clip((x - μ) · c + μ, 0, 1)`，`μ` 为该期图像的空间均值；
- 饱和度（仅 Aug-1）：`x ← clip(luma + s·(x - luma), 0, 1)`，`luma` 为 3 通道亮度。

`Aug-1` 的两期共享同一组 `(γ, δ_b, c, s)`；`Aug-2` 的 `a/b` 分别独立采样 `(γ, δ_b, c)`。所有光度变换在 `Normalize` 之前、`[0,1]` 上完成；`RandomExchange` 之后两期图像块仍按上述规则处理。

#### 3.3.2　组合方式与执行顺序（互斥分支，避免叠加越界）

四个增强不是全部同时叠加到同一张图上，而是分两个互斥分支执行：

- **裁剪分支（每样本单选）**：`Aug-4 小目标中心裁剪 p=0.25` / `Aug-3 放大随机裁剪 p=0.45` / 不裁剪 `p=0.30`；概率和为 1，每样本只走一个裁剪分支。互斥避免两次裁剪叠加放大（最坏约 `1.25×1.33×2≈3.3×`）以及小目标被裁出视野，同时保留两种尺度增强并控制图像失真。
- **光度分支（每样本单选）**：`Aug-1 共享光度 p=0.50` / `Aug-2 独立光度 p=0.30` / 不光度 `p=0.20`；概率和为 1，每样本只走一个光度分支。互斥避免共享与独立光度叠加成过宽扰动区间（若按顺序独立触发，任一光度概率为 65%，两者同时触发为 15%），保证每种增强的参数范围与设计一致。

固定训练流水线：

```text
train:
  Scale(256,256)
    -> CropBranch: Aug-4 SmallObjectCenterCrop(0.25) | Aug-3 ZoomRandomCrop(0.45) | Identity(0.30)
    -> RandomFlipH(0.5) -> RandomFlipV(0.5) -> RandomRotate90
    -> RandomExchange(0.5)
    -> PhotoBranch: Aug-1 SharedPhotometric(0.50) | Aug-2 IndependentPhotometric(0.30) | Identity(0.20)
    -> Normalize(mean/std, 输入已为 [0,1] float)
    -> ToTensor
val / test:
  Scale(256,256) -> Normalize -> ToTensor        (保持不变，无 TTA、无随机增强)
```

- **保留的既有增强**：`RandomFlip`（水平/垂直各 p=0.5）、`RandomRotate90`、`RandomExchange`（p=0.5，交换两期 3 通道块，mask 不变）全部保留；`RandomCropResize(8)` 由上述裁剪分支替代并从 Run3 训练流水线中移除（旧类保留仅用于历史复现）。
- **样本平衡（可选，默认关闭）**：若训练后 LEVIR 小目标/小连通域仍欠拟合，可启用按“含 1–32 px 小目标”加权的 `WeightedRandomSampler`（需 `shuffle=False` + `sampler=...`，不能与 `shuffle=True` 同用）；该项不计入四项增强，作为后续单因素开关记录。
- **不改变的部分**：数据划分、seed 组织、`selection_split=val`、test 阈值 0.5、模型参数、GFLOPs、部署折叠与四臂定义均不变；四项增强在所有臂使用完全相同配置。

## 4　创新点一：解耦模块的定点优化——门控传播与上采样对齐 MCCD（MCCD-GP，含 D3）

### 4.1　改什么、不改什么

**改的只有差异流的粗到细传播**：Run2 的 `D_i ← D_i + BilinearUp(D_{i+1})` 在 S1/S2 处让上采样粗语义压过局部差异（§1.4.2），且探针测得上采样后的 `cos(local, up)` 接近 0，说明存在明显空间/通道错位。Run3 改为门控 + 传播后 RMSNorm 的残差（D1），并在上采样后加 identity 初始化的 depthwise 3×3 对齐卷积（D3）：

- 保留 4 个尺度 S1–S4，不接入 S0；
- 保留所有分解类与分解公式：S1/S4 仍为 `PlainDualDecompositionStage`，S2/S3 仍为 `MCCDDecompositionStage`（`m,d,p,C,R` 公式与 32+32 分组投影逐项不变）；
- 保留内容流 `M` 只在尺度内计算、不传播；
- 去掉原样无门控累加，D1 改为 `D_s = RMSNorm_s(D_s^loc + α_s·U_s)`，其中 `α_s ∈ (0,1)` 是每尺度一个可学习标量，共 3 个；
- D3 令 `U_s = DWConv3x3_s(BilinearUp(D_{s+1}))`：每个传播边一个 depthwise 3×3 卷积（`groups=64`、无偏置、padding=1），kernel 以 identity 初始化（中心为 1、其余为 0），因此初始化时严格退化为 `U_s = BilinearUp(D_{s+1})`，不破坏 Run2 的初始行为；3 条边共 `3×64×3×3 = 1,728` 参数，保留在部署模型中；
- 不引入通道混合的上采样卷积或更强的 GConv/UpConv：D3 只做轻量的空间对齐，避免把修复传播变成重建模块。

### 4.2　结构公式

对尺度 $s=1,2,3,4$，输入编码器特征 $a_s,b_s\in\mathbb{R}^{c_s\times H_s\times W_s}$，$c=(24,32,96,320)$，空间为 $64^2,32^2,16^2,8^2$。

**（1）尺度内分解（与 Run2 完全相同）**

- 对 $s=1,4$（普通均值/差分）：
  $$
  m_s=\frac{a_s+b_s}{2},\quad d_s=a_s-b_s,\quad
  M_s^{\mathrm{loc}}=\operatorname{RMSNorm}(W^M_s m_s),\quad
  D_s^{\mathrm{loc}}=\operatorname{RMSNorm}(W^D_s d_s).
  $$
- 对 $s=2,3$（MCCD）：
  $$
  m_s=\frac{a_s+b_s}{2},\quad d_s=a_s-b_s,\quad p_s=|a_s|-|b_s|,
  $$
  $$
  C_s=\operatorname{sgn}(m_s)\left(|m_s|-\frac{|d_s|}{2}\right)_+,\quad R_s=m_s-C_s,
  $$
  $$
  M_s^{\mathrm{loc}}=\operatorname{RMSNorm}\big([W^C_s C_s;\,W^R_s R_s]\big),\quad
  D_s^{\mathrm{loc}}=\operatorname{RMSNorm}\big([W^d_s d_s;\,W^p_s p_s]\big).
  $$

其中各 $W$ 为无偏置 1×1 卷积，MCCD 每路 32 通道，拼接 64 通道；$M_s^{\mathrm{loc}},D_s^{\mathrm{loc}}$ 均为 64 通道。

**（2）差异流门控归一化传播与上采样对齐（D1 + D3，解耦模块唯一新增部分）**

$$
D_4=D_4^{\mathrm{loc}},\qquad
U_s=\operatorname{BilinearUp}\big(D_{s+1};\ (H_s,W_s)\big),\quad s=3,2,1,
$$
$$
\tilde U_s=\operatorname{DWConv3x3}_s(U_s),\qquad
\alpha_s=\sigma(\theta_s)\in(0,1),\qquad
D_s=\operatorname{RMSNorm}_s\big(D_s^{\mathrm{loc}}+\alpha_s\,\tilde U_s\big),
$$
$$
M_s=M_s^{\mathrm{loc}}\quad (s=1,2,3,4).
$$

- 每个尺度 $s=1,2,3$ 有一个新的可学习标量 logit $\theta_s$，$\alpha_s=\sigma(\theta_s)$；初值使 $\alpha_s=0.25,0.45,0.80$（即 $\theta_s=\operatorname{logit}(0.25),\operatorname{logit}(0.45),\operatorname{logit}(0.80)$）。依据是 Run2 冻结特征测得的 `local/up` RMS 比：SYSU S1–S3 为 0.253/0.466/0.893，LEVIR 为 0.237/0.417/0.763；取整后作为初始化，让初始局部分量与传播分量大致同量级（初始局部能量占比约 50%），而不是 Run2 的 5–6%。初值只是初始化，后续全由训练学习，不依赖 test 标签。
- D3 的 $\operatorname{DWConv3x3}_s$ 对每个 64 通道分别做 3×3 空间卷积，无偏置、groups=64、padding=1，每边 576 个参数，3 边共 1,728 个；kernel 初始化为 identity（每通道仅中心位置为 1），因此初始 $\tilde U_s=U_s$，不改变上面的初始行为。D3 针对的是探针观测到的上采样空间错位（`cos(local,up)` 在 SYSU/LEVIR 的 S1 仅为 0.013/−0.016），而不是替代门控作用；它不做通道混合，也不改变双线性上采样本身。
- `RMSNorm_s` 沿用现有 `RMSNorm(dim=64)`，每尺度一个（s=1,2,3 共 3 个，权重 3×64=192 参数）；它在残差相加后归一化整体幅度，防止粗尺度逐级累积导致 D 流尺度漂移。
- 不改变 `MultiScaleDualTAR.forward` 的从粗到细顺序：先得到全部 `D_s^loc`，再按 `s=3→2→1` 原地更新 `d_list[s]`；这样 `D_{s+1}` 已包含更粗尺度的传播结果，保持 Run2 的跨尺度路径。
- `M` 流不做跨尺度传播：它是两期共有内容流，保持本地细节，避免把粗语义强加到细网格。

### 4.3　MCCD-GP ASCII 结构图

```text
  单个尺度 s ∈ {1,2,3,4}（c_s = 24/32/96/320）：
  a_s (c_s @ H_s)                     b_s (c_s @ H_s)
        \                                  /
         +---------------+----------------+
                         |
         +---------------v----------------+
         | 分解（与 Run2 完全相同）        |
         | s=1,4: 普通均值/差分            |
         |   m=(a+b)/2, d=a-b              |
         |   W_m: c_s->64, W_d: c_s->64    |
         | s=2,3: MCCD                    |
         |   m=(a+b)/2, d=a-b, p=|a|-|b|   |
         |   C=sgn(m)*ReLU(|m|-|d|/2)     |
         |   R=m-C                        |
         |   W_C,W_R,W_d,W_p: c_s->32     |
         +-------+----------------+--------+
                 |                |
                 v                v
           M_s^loc (64)     D_s^loc (64)
                 |                |
                 |                +-------------------------------+
                 |                |  s=4: D_4 = D_4^loc           |
                 |                |  s=3,2,1 (从粗到细):           |
                 |                |   U_s = bilinear_up(           |
                 |                |           D_{s+1} -> H_s)      |
                 |                |   U~_s = DWConv3x3_s(U_s)      |
                 |                |     depthwise, identity init   |
                 |                |   g_s = sigmoid(theta_s)       |
                 |                |   theta_s init:                |
                 |                |     S1 0.25, S2 0.45, S3 0.80  |
                 |                |   D_s = RMSNorm_s(             |
                 |                |           D_s^loc + g_s * U~_s)|
                 |                +-------------------------------+
                 |                                |
                 v                                v
          M_s (64@H_s)                    D_s (64@H_s)
                 \                               /
                  +-------------+---------------+
                                |
                                v
                    [M_s ; D_s] 128ch -> DualStreamFusion
```

**跨尺度传播链（仅差异流 D，S4→S1）：**

```text
S4 (8x8):   D4loc ----------------------------------------> D4
                    |
                    v  Up_3 = bilinear(D4->16x16) -> DW3x3_3 (identity init)
                    |  alpha_3=.80
S3 (16x16): D3 = RMSNorm_3(D3loc + alpha_3 * Up_3) --------> D3
                    |
                    v  Up_2 = bilinear(D3->32x32) -> DW3x3_2 (identity init)
                    |  alpha_2=.45
S2 (32x32): D2 = RMSNorm_2(D2loc + alpha_2 * Up_2) --------> D2
                    |
                    v  Up_1 = bilinear(D2->64x64) -> DW3x3_1 (identity init)
                    |  alpha_1=.25
S1 (64x64): D1 = RMSNorm_1(D1loc + alpha_1 * Up_1) --------> D1
M1..M4: 各尺度本地计算，不做跨尺度传播
```

> D3 参数：每个传播边 `DWConv3x3` 为 64×3×3=576，S3/S2/S1 共 3 条边 → 1,728；identity 初始化下初始输出与纯双线性一致。D1 参数：3 个门控 logit + 3 个 RMSNorm（3×64） → 195。

### 4.4　与 Run2 解耦模块的逐项对照

| 项目 | Run2 MCCD | Run3 MCCD-GP | 说明 |
|---|---|---|---|
| 尺度数 | 4（S1–S4） | 4（S1–S4） | 保持编码器-解码器 4 尺度对称，不接入 S0 |
| S1/S4 分解 | 普通均值/差分 | 普通均值/差分（不变） | 不改已有分解公式 |
| S2/S3 分解 | MCCD（C/R + d/p，32+32） | MCCD（不变） | 探针证明分支未退化 |
| 内容流 M | 尺度内 local | 尺度内 local（不变） | 不引入 M 跨尺度传播 |
| 差异流传播 | `D_i + bilinear(D_{i+1})`，无归一化 | `RMSNorm(D_i^loc + α_i·DWConv3x3_i(bilinear(D_{i+1})))` | D1 门控 + 归一化；D3 上采样对齐 |
| 传播门控 | 无 | 每尺度 1 个标量 `α_s=σ(θ_s)`，初值 0.25/0.45/0.80 | 3 个参数，可学习强弱 |
| 传播后归一化 | 无 | 每尺度 1 个 RMSNorm（3×64 参数） | 控制 D 流幅度 |
| 上采样对齐 | 无（仅双线性） | 每传播边深度可分离 3×3（groups=64，无偏置，identity 初始化，+1,728） | D3：针对 `cos(local,up)≈0` 的错位，无通道混合 |
| 参数（解耦模块） | 60,928 / 60,928（训练/部署） | 62,851 / 62,851（+1,923） | 部署无需折叠 |
| 部署折叠 | 无折叠（RMSNorm 保留） | 无折叠（门控标量、RMSNorm 与 DWConv3x3 对齐均直接部署） | 同 Run2 的 RMSNorm 语义，D3 不是可折叠重参数化层 |

**参数核算（MCCD-GP）：**

| 组成 | 参数 |
|---|---:|
| 原有分解投影与阶段内 RMSNorm（S1–S4，与 Run2 相同） | 60,928 |
| 传播门控 `θ_s`（s=1,2,3，每尺度 1 个） | 3 |
| 传播后 `RMSNorm_s` 权重（s=1,2,3，每尺度 64） | 192 |
| 上采样对齐 `DWConv3x3_s`（s=1,2,3，每组 64×3×3） | 1,728 |
| **合计** | **62,851** |

**`WO_MCCD` 等价对照**：关闭 MCCD 时四个尺度均用普通分解（`use_mccd=False` 的 Run2 路径），但共享同一套门控/对齐传播代码（3 个 gate + 3 个传播 RMSNorm + 3 个 DWConv3x3 对齐）。由于 Run2 普通分解与 MCCD 分解参数量严格相等，`WO_MCCD` 与 `ALL` 的参数仍严格相等（62,851 解耦模块），继续提供同宽消融。

### 4.5　诊断与验收

- 单测：四尺度前向形状不变；参数数校验为 62,851；D3 的 kernel 在初始化时必须精确等于 identity（初始 `U_s` 与纯双线性一致）；`switch_to_deploy()` 前后输出差 ≤2e-4（应接近 0，因为无折叠层）；`WO_MCCD` 与 `ALL` 相同参数但输出不同（no-op 守卫）。
- 梯度：被替换/新增的可学习参数 `θ_s`、传播 RMSNorm 权重、`DWConv3x3_s` 的 kernel 及 S2/S3 投影层梯度非零；注入对照（把传播退化回 `D_loc + Up(D_next)` 或设 `α_s=1` 且去掉 RMSNorm）必须使输出不同于新路径。
- 记录诊断（建议写入 `module_diagnostics.jsonl`）：每尺度局部能量占比、`up/local` RMS 比、对齐前/后 `cos(local, U_s)` 与 `cos(local, Ũ_s)`、对齐 kernel 中心/非中心能量、`α_s` 训练值、每尺度 D/M RMS、传播前后余弦、各层梯度范数；目标 S1 局部能量占比从 5–6% 明显提升（初始化约 50%，训练后不塌缩到 0 或 1 附近），且对齐后 `cos(local, Ũ_s)` 不劣于对齐前。
- 注意：`α_s` 是标量门控，若训练后 S1 的 `α_1` 趋近 0，意味着网络选择纯局部差异，仍需观察是否丢失粗语义；D3 的 identity 初始化保证初始不破坏 Run2 行为，训练后检查 kernel 是否偏离 identity 过度（可能过拟合/不稳定）。诊断后只在后续轮次调整初始化/结构，不在 test 上调。

## 5　创新点二：双曲成对原型注意力的定点优化（GHPA-R3，含 A2）

### 5.1　Run2 失败的根因与 Run3 只修哪四处

结合 §1.4.1 探针，Run2 注意力不是“几何想法不行”，而是以下实现层面问题叠加；Run3 按最小改动原则只处理最直接的四处（其中 A2 是低风险结构精修），不重建几何：

1. **融合饥饿（必改）**：`_center_evidence` 用 `w∝p(1-p)` 压制自信像素并对证据做空间去均值，使证据 `std` 仅有主 logits 的 1.4–3.6%，对 test F1 影响 ≤0.0003，且无法修正 SYSU 大块内部的高置信错误。
2. **证据无直接监督（必改）**：证据只靠主损失间接回传；训练期唯一辅助是 `guide` 头（监督 `|D̂|`，不监督证据）。
3. **锚点半径不等（必改，小改）**：`P+`/`P-` 独立初始化导致对比公式含查询无关常数项，真实随空间变化的分量被压缩；用等半径约束消除这一项，不引入上下文分支、不归一化 query/value 切向量、不改温度 0.16。
4. **投影尺度固定且与锚点失配（A2，低风险精修）**：Run2 把 `proj_m/proj_d` 输出固定除以 4，实测 query 切向量范数仅 0.12–0.52，而锚点范数 1.2–2.3，几何尺度失配；把 `/4` 改为每尺度可学习的正尺度 `η^M_s,η^D_s`（初值 0.25，与 Run2 严格等价，共 8 个参数，部署保留），让网络自行平衡 query/value 与锚点的相对尺度，不引入切向量归一化或温度改动。

**明确保留不改的几何**：4 尺度、每尺度 8 对原型、每对 `(K, P+, P-)` 三个 16 维 Lorentz 点、固定曲率 -1、固定温度 0.16、`proj_m/proj_d` 共享 64→16、投影后使用每尺度可学习正尺度 `η^M_s,η^D_s`（初值 0.25，等价 Run2 的 `/4`）、`u_s=η^M_s·proj_m(M̂_s)`、`v_s=η^D_s·|proj_d(D̂_s)|`、`φ(x)=(sqrt(1+||x||²),x)`、注意力 `softmax(-(H(Q,K)-1)/0.16)`、对比 `(H^- -H^+)/(H^-+H^+)`、`e_s=Σ α_j·contrast_j`、`guide` 头训练期保留并部署删除。

### 5.2　结构公式

对每个尺度 $s=1,2,3,4$：

**（1）上下文归一化与投影（A2：每尺度可学习正尺度，其余与 Run2 相同）**

$$
\hat M_s=\operatorname{RMSNorm}(M_s),\quad
\hat D_s=\operatorname{RMSNorm}(D_s),
$$
$$
\eta^M_s=e^{\ell^M_s},\quad \eta^D_s=e^{\ell^D_s},\qquad
\ell^M_s,\ell^D_s\text{ 初值}=\ln 0.25,
$$
$$
u_s=\eta^M_s\operatorname{proj}_m(\hat M_s),\quad
v_s=\eta^D_s\big|\operatorname{proj}_d(\hat D_s)\big|,
\quad
Q=\phi(u_s),\ X=\phi(v_s).
$$

- A2 只增加 8 个参数（4 尺度 × M/D 各 1 个），用 `exp(log_scale)` 保证正尺度；初值 0.25 使初始前向与 Run2 的 `/4` 完全一致（no-op 等价性），训练后允许每个尺度独立调整 query 与 value 的投影强度。它不改变 `proj_m`/`proj_d` 的权重共享、不归一化切向量、不改变温度 0.16，也不引入图像级上下文。
- 参数保留在部署模型中；它属于 M/D 逐尺度逐元素乘法，不新增卷积/矩阵乘形状。

**（2）等半径原型锚点（定点修复一）**

- 保留 `anchors` 参数张量形状 `(4, 8, 3, 16)`（每尺度每对 `[K, P+, P-]` 的方向向量），另加每尺度一个可学习标量半径 $\rho_s$，初值 $\rho_s=1.0$（与原来 `N(0,1/16)` 初始化的典型模长约 1 一致）。
- 归一化每个锚点的方向后再乘共享半径：
  $$
  \hat a_{s,j,k}=\rho_s\,\frac{A_{s,j,k}}{\|A_{s,j,k}\|_2+\epsilon},
  \qquad k\in\{K,P^+,P^-\},
  $$
  $$
  \phi(\hat a_{s,j,k})=\Big(\sqrt{1+\|\hat a_{s,j,k}\|^2},\ \hat a_{s,j,k}\Big).
  $$
- 于是同一尺度所有 `K/P+/P-` 的切向量范数都等于 $\rho_s$，时间坐标都为 $\sqrt{1+\rho_s^2}$，特别有 $P^+_0=P^-_0$。对比分子变为
  $$
  H(X,P^-)-H(X,P^+)=v\cdot(p^+ - p^-),
  $$
  不含查询无关的常数 $Q_0(P^-_0-P^+_0)$，空间变化项直接由 value 与原型方向决定。

**（3）证据读出与仿射校准（定点修复二）**

- 注意力权重与对比值计算保持不变：
  $$
  \alpha_{ij}=\operatorname{softmax}_j\!\left(-\frac{H(Q_i,K_j)-1}{0.16}\right),\quad
  c_{ij}=\frac{H(X_i,P^-_j)-H(X_i,P^+_j)}{H(X_i,P^-_j)+H(X_i,P^+_j)},
  $$
  $$
  e_s(i)=\sum_{j=1}^{8}\alpha_{ij}\,c_{ij}\in(-1,1).
  $$
- 每尺度增加 2 个可学习参数：对数增益 $g_s$（初值 $\ln 2$，即初始 $\gamma_s=2$）和偏置 $b_s$（初值 0），得到用于融合与监督的证据 logit：
  $$
  \tilde e_s=\exp(g_s)\,e_s+b_s.
  $$
  证据从 `(-1,1)` 校准为近似 logit 量级，并允许网络按尺度放大证据；校准参数部署时保留（参与前向）。

**（4）直接证据残差融合（定点修复三，替换 `_center_evidence`）**

- 主路径不变：DCR 主头输出 `z0`（64×64 的 `head(l1)` 双线性上采样到 256×256）。
- 不再使用 `_center_evidence` 的 `p(1-p)` 权重、空间加权去均值与 detach 权重路径；直接把四个尺度的校准证据上采样后等权相加：
  $$
  z=z_0+\frac{1}{4}\sum_{s=1}^{4}\operatorname{BilinearUp}\big(\tilde e_s;\ 256^2\big).
  $$
- `z` 直接参与主 BCE+Dice 损失；证据通路保留梯度，无 detach 权重饥饿，没有空间去均值，因而全局/大块一致偏置可以保留并翻转错误的大块 DS 预测。
- 深监督仍为 4 个输出（主 logits `z` 以及 DCR 的 3 个辅助尺度），与 Run2 一致；次级输出不加证据。

**（5）证据直接监督（训练期）**

- 总损失：
  $$
  \mathcal L=\mathcal L_{\mathrm{deep}}+\lambda_g\mathcal L_{\mathrm{guide}}+\lambda_e\mathcal L_{\mathrm{evidence}},
  $$
  其中 $\mathcal L_{\mathrm{deep}}$ 为 Run2 的四尺度 BCE+Dice 深监督，$\lambda_g=0.1$（Run2 `--guide-weight` 保留），新项 $\lambda_e=0.1$（`--evidence-weight`）。
- 证据损失在四个尺度上平均：
  $$
  \mathcal L_{\mathrm{evidence}}=\frac14\sum_{s=1}^{4}
  \Big[\operatorname{BCEWithLogits}(\tilde e_s,Y_s)
  +\operatorname{Dice}\big(\sigma(\tilde e_s),Y_s\big)\Big],
  $$
  其中 $Y_s=\operatorname{AreaDownsample}(\mathrm{GT}, H_s\times W_s)$（面积下采样/自适应平均池化到证据分辨率）。这会直接把每个尺度的证据推向变化/不变化标签，而不仅靠主 logits 的间接梯度。
- `guide` 头保留：输入 $|\hat D_s|$，输出 `guide_logits` 并受原面积 BCE 监督；部署 `switch_to_deploy()` 时删除（训练 65 参数、部署不含），不参与证据推理。

### 5.3　GHPA-R3 ASCII 结构图

```text
  单个尺度 s (s=1..4)：
      M_s (64@H_s)                    D_s (64@H_s)
          |                               |
          v RMSNorm_m                     v RMSNorm_d
        M̂_s                             D̂_s
          |                               |
     proj_m: 64->16                  proj_d: 64->16, abs()
     A2: eta^M_s = exp(l^M_s)        eta^D_s = exp(l^D_s)
         (8 params, init 0.25 = Run2 /4)
     u_s = eta^M_s * proj_m(M̂_s)     v_s = eta^D_s * |proj_d(D̂_s)|
          |                               |
          v                               v
     Q = φ(u_s)                        X = φ(v_s)
     (完整空间逐像素, N=H_sW_s)         (值, N=H_sW_s)
          |                               |
          |       +-----------------------+
          |       |
          |       v
          |  anchors A_s: (8, 3, 16)  [K, P+, P-] 方向向量
          |  rho_s = 每尺度 1 个可学习半径 (init 1.0)
          |  a_hat = rho_s * A / (||A|| + eps)  # 等切向量半径
          |  φ(a_hat): K,P+,P- 时间坐标相同 -> P+_0 = P-_0
          |
          +------> 对每个空间位置 i 与原型对 j=1..8：
                   H(Q_i, K_j) = Q_i0*K_j0 - u_i·k_j
                   alpha_ij = softmax_j( -(H(Q_i,K_j)-1) / 0.16 )
                   H_pm = H(X_i, P±_j)
                   c_ij = (H^- - H^+) / (H^- + H^+ + 1e-6)
                   e_s_i = sum_j alpha_ij * c_ij
                           |
                           v
                 证据仿射校准（每尺度 2 参数）：
                   e~_s = exp(g_s) * e_s + b_s
                   g_s init = ln 2 (gamma=2), b_s init = 0
                           |
           +---------------+----------------------------+
           |                                            |
           v                                            v
   训练辅助证据损失:                          部署/推理残差融合:
   L_ev = mean_s[ BCEWithLogits(              z = z0 + (1/4)*sum_s Up_256(e~_s)
      e~_s, AreaDown(GT, H_s x W_s))          (无中心化, 无 p(1-p), 无 detach)
      + Dice(sigmoid(e~_s), Y_s) ]                    |
   (乘 evidence_weight=0.1)                          v
                                             主 logits z 1@256^2 -> sigmoid -> 0.5

 注: guide 分支保留原样：|D̂_s| -> Conv1x1(64->1) -> guide_logits
     (仅训练期存在, 受 guide_weight=0.1 面积BCE监督, deploy 时删除)
```

### 5.4　与 Run2 注意力对照与参数核算

| 项目 | Run2 GHPA | Run3 GHPA-R3 | 改动性质 |
|---|---|---|---|
| 尺度/原型/维度 | 4 尺度 × 8 对 × 3 点 × 16 维 | 完全相同 | 不重建 |
| Q/V 投影 | `proj_m/proj_d` 共享，固定除以 4，`v=\|proj_d(D̂)\|/4` | `proj` 共享，`u=η^M·proj_m`，`v=η^D·\|proj_d\|`，`η=exp(ℓ)` 每尺度可学习、init 0.25（+8 参数） | A2：低风险几何尺度精修，初始与 Run2 等价 |
| 曲率/温度 | 固定 -1 / 固定 0.16 | 完全相同 | 不改 |
| 锚点参数化 | 自由向量直接提升 | 归一化方向 + 每尺度共享半径 `ρ_s`（+4 参数，init 1.0） | 去掉半径不等偏置 |
| 证据读出 | `e_s∈(-1,1)` | 相同，再乘 `exp(g_s)` 加 `b_s`（+8 参数，`γ` init 2，`b` init 0） | 证据 logit 校准 |
| 融合方式 | `_center_evidence`: `w∝p(1-p)` 加权去均值 | `z=z0 + mean_s Up(ẽ_s)` | 去掉饥饿与去均值 |
| 辅助监督 | 仅 guide 头（65 参数，训练期） | 保留 guide 头 + 新增直接证据 BCE+Dice（四尺度平均，权重 0.1） | 让证据有梯度目标 |
| 图像上下文/可学习温度/切向量归一化 | 无 | 仍无 | 不引入，避免重构 |
| 参数（注意力） | 4,161 / 4,096（训练/部署） | **4,181 / 4,116**（+20：+4 半径，+8 校准，+8 A2 投影尺度） | guide 仍仅在训练期 |

**参数核算（GHPA-R3）：**

| 组成 | 训练 | 部署 |
|---|---:|---:|
| RMSNorm（4 尺度 × M/D × 64） | 512 | 512 |
| `proj_m`, `proj_d`（64×16×2，无偏置） | 2,048 | 2,048 |
| `anchors` 方向（4×8×3×16） | 1,536 | 1,536 |
| 等半径 `ρ_s`（4×1） | 4 | 4 |
| 证据校准 `g_s, b_s`（4×2） | 8 | 8 |
| 投影尺度 `ℓ^M_s,ℓ^D_s`（4×2，A2） | 8 | 8 |
| `guide` 头（64×1×1 + bias） | 65 | 0（deploy 删除） |
| **合计** | **4,181** | **4,116** |

## 6　明确不做与后续边界（保持对称与最小改动）

| 不做的事 | 不在本轮做的原因 | 何时另开 |
|---|---|---|
| 使用 S0 16@128² / 五尺度双流 / 五尺度解码 | 会打破当前 4 尺度编码器-解码器对称；需要完整第 5 级 DCR（约 +24.6k 训练 / +13.1k 部署参数、+0.211 GFLOPs）与折叠验证，属于独立架构实验 | 若 Run3 后 LEVIR 边界仍是主要瓶颈，再单独立项“对称五尺度 DCR”，不采用轻量 S0+FDH 混合 |
| FDH 256² 原始 RGB 细节残差头 | 不是 Run3 两个创新点；LEVIR/CDD 背景-前景色差统计表明原始差不可靠，且会新增非对称高分辨率分支 | 独立消融实验，且需先解决空图误报 |
| D3 之外的传播 UpConv/GConv/通道混合卷积 | D3 已用最轻的 depthwise 3×3 对齐处理 `cos(local,up)≈0` 的错位；更强上采样或通道混合会把定点修复变成重构 | 若 S1 局部能量或边界对齐仍不足，下一轮单独做上采样对齐单因素消融 |
| 图像级 GAP 上下文（A6）、可学习温度（A5）、query/value 切向量归一化 | 与本次诊断直接相关的只有锚点半径不等与投影尺度失配；一次引入多个几何变化会增加调试与验证负担 | 每次只做一个单因素消融后再决定是否进主线；A6 留后续独立实验 |
| 证据空间平滑（A3，4 尺度 1ch DW3x3，36 参数） | 本轮先把证据从 no-op 修成有效通路；A3 与 A1/A2 同时加入会增加调试与验证复杂度 | 列为备选/下一轮：若 Run3 证据仍噪声大或空间不一致，再做单因素 A3 实验 |
| MCCD 统一到全尺度（D4，S1/S4 也用 MCCD） | 本轮冻结所有分解公式，只改 D 传播；D4 作为后续零参数 A/B 对照，本轮不叠加 | 后续对照参数不变，单独比较全尺度 MCCD 与 S1/S4 普通分解 |
| 删除 guide 头（A4） | guide 头仅监督 `\|D̂\|`、不构造原型也不监督证据；本轮保留以保证与 Run2 训练项一致 | 作为可解释性清理：在 Run3 之后单独做去 guide 消融，记录是否影响 `D̂` 学习 |
| 逐通道门控（D2）、M 流轻量传播（D5） | D1 标量门控 + D3 对齐已覆盖已证实的差异流失衡；D2/D5 属于进一步结构扩展，超出本轮小修范围 | 留到后续独立实验；若 Run3 后局部能量或粗语义仍失衡，再按单因素方式逐个验证 |
| EMA（指数滑动平均） | 本轮已加入 §3.3 四项数据增强与证据辅助损失；EMA 需额外维护模型副本并影响选模/导出流程，暂不引入 | 后续若验证集波动仍大，再单开 EMA 实验并记录配置与选模口径 |
| DCR 解码器改动、增加深监督输出数 | 保持编码器-解码器对称与 Run2 解码器完全一致 | 不纳入本轮；高分辨率需求走对称五尺度方案 |
| test 阈值调参 / test 选模 | 沿用 Run2 的 `selection_split=val` 与 test 主阈值 0.5 | 不改变评估口径 |

## 7　实现边界、参数预算与消融

### 7.1　代码接口与实现清单（已实现）

- `models/model/dual_tar.py`
  - `MultiScaleDualTAR.__init__`：增加 `prop_gate_logits = nn.Parameter(torch.tensor([...]))`（形状 `(3,)`，初值 `logit(0.25), logit(0.45), logit(0.80)`）；增加 `prop_norms = nn.ModuleList([RMSNorm(dim) for _ in range(3)])`；增加 `align_convs = nn.ModuleList([nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim, bias=False) for _ in range(3)])`，并在 `__init__` 中把每个 `align_convs[i].weight` 置零后把中心位置 `[:, :, 1, 1]` 置 1（identity kernel）。
  - `forward`：保留四尺度分解与 `use_mccd` 逻辑；传播循环从 `d_list[i] = d_list[i] + interpolate(...)` 改为先 `up = F.interpolate(d_list[i+1], size=d_list[i].shape[-2:], mode="bilinear", align_corners=False)`，再 `up = self.align_convs[i](up)`，最后 `d_list[i] = self.prop_norms[i](d_list[i] + torch.sigmoid(self.prop_gate_logits[i]) * up)`（`i=2,1,0` 从粗到细；对齐卷积索引与边一一对应）。`switch_to_deploy()` 返回 `self`（无折叠变化，D3/A2 参数保留）。
  - `PlainDualDecompositionStage`、`MCCDDecompositionStage`、`mccd_terms` 不变。
- `models/model/layers/hyperbolic_attention.py`
  - `HyperbolicPairedAttention.__init__`：保留所有原有模块与 `temperature=0.16`；新增 `anchor_log_radius = nn.Parameter(torch.zeros(4))`（正半径 `ρ_s = exp(anchor_log_radius_s)`，初值 1）、`evidence_log_scale = nn.Parameter(torch.full((4,), math.log(2.0)))`、`evidence_bias = nn.Parameter(torch.zeros(4))`、`proj_log_scale = nn.Parameter(torch.full((4, 2), math.log(0.25)))`（A2：每尺度 M/D 一个正尺度，初值 0.25）；`anchors` 形状保持 `(4,8,3,16)`。
  - `forward`：对每个尺度将 `anchors[index]` 按 `norm(dim=-1)` 归一化后乘 `torch.exp(anchor_log_radius[index])` 再 `lorentz_lift`；投影部分先取 `eta_m, eta_d = torch.exp(self.proj_log_scale[index])`，`u = eta_m * self.proj_m(m_hat)`、`v = eta_d * self.proj_d(d_hat).abs()`（对应 A2；`m_hat`/`d_hat` 经上下文 RMSNorm 后的结果），再保持 `q = lift(u)`, `x = lift(v)`, `keys/positive/negative` 的原有计算；对比值 `value` 计算完成后 `evidence_logit = torch.exp(evidence_log_scale[index]) * value + evidence_bias[index]`；返回 `evidence_logit` 列表作为证据输出；`return_aux` 时在 `auxiliary` 中带 `guide_logits`（原样）和 `evidence_logits`（校准后的四尺度证据，供训练损失）；保持 `diagnostics` 字段兼容。
  - `switch_to_deploy()`：仍只删除 `guide`（`self.guide=None`），新增参数保留。
- `models/model/casa_net.py`
  - 删除 `_center_evidence`；新增 `_fuse_evidence(z0, evidence_logits, size)`：将四尺度 `evidence_logits` 双线性上采样到输入分辨率，float32 等权平均后直接加到 `z0.float()`，返回与 `z0` 同形状。注意力内部已含 A1 仿射校准与 A2 投影尺度，casa_net 不再额外乘除。
  - `forward`：当 `self.attention is not None` 时 `evidence, auxiliary = self.attention(...)` 返回的是校准证据列表；`primary = self._fuse_evidence(primary, evidence, a.shape[-2:])`；其余 DCR/4 深监督输出/sigmoid 输出逻辑与 Run2 相同。`BASE` 与 `WO_ATTN` 不调用 `_fuse_evidence`。
  - `switch_to_deploy()`、`diagnostics()` 接口不变。
- `models/train_CASA.py`
  - 增加 `--evidence-weight`（默认 0.1），写入 `config`/manifest；
  - 损失函数增加 `evidence_logits` 分支：若存在，将 GT 面积下采样到每个证据尺度，逐尺度计算 `BCEWithLogits(ẽ_s, Y_s) + Dice(sigmoid(ẽ_s), Y_s)` 取平均，乘 `evidence_weight` 加入总损失；原 guide loss、深监督 loss、优化器分组结构、warmup 与 `(1 - step/total)^0.9` 多项式调度（`learning_rate`，不是余弦调度）、选模逻辑均不变；
  - `make_optimizer`：将 `torch.optim.Adam` 替换为 `torch.optim.AdamW`，betas `(0.9, 0.99)`、eps `1e-8`、lr `5e-4` 不变；encoder/body/attention_decay 组 `weight_decay=0.01`，attention_no_decay 组 `weight_decay=0`；`optimizer` 类型与权重衰减写入 `run_manifest.json`，与 Run2 的 Adam+L2 配置区分。
  - `evaluate` 仍只按主输出（或 Run2 验证口径）算 F1/val loss；证据 loss 只训练期计算，不改变 test 推理和阈值。
- 数据管道：`make_loader` 训练变换使用 §3.3.2 流水线（裁剪分支与光度分支互斥），验证/测试流水线不变；默认值统一由 `casa_transforms.AUGMENTATION_DEFAULTS` 定义，`train_CASA.DATA_PROTOCOL` 合并该字典，`run_manifest.json` 记录增强版本、概率、分支策略；裁剪实际结果按 `small/fallback/empty/zoom/none` 分别统计（Aug-4 的空 mask 不裁切、无小目标回退、小目标裁剪不再合并到 `small`），光度为 `shared/independent/none`；`write_augmentation_report` 校验 `crop`/`photo` 各自计数合计等于 `counted_samples`，写 `scope="cumulative"`、`configured`、计数和比例；`--resume` 缺 checkpoint、缺报告或旧报告统计不一致会显式报错。数据增强不增加模型参数、不改变部署图与 GFLOPs。
- `models/dataset/casa_transforms.py`
  - 新增 `SmallObjectCenterCrop`、`ZoomRandomCrop`、`SharedPhotometric`、`IndependentPhotometric`（或统一 `PhotometricAugment(mode=...)`），实现 §3.3.1 的参数范围、`a/b/label` 同步裁剪（图像双线性、label 最近邻）与 `[0,1]` 浮点空间光度；保留旧 `RandomCropResize` 仅用于历史复现，不进入 Run3 默认训练流水线。
  - `Normalize`/`ToTensor` 适配“光度增强后已是 `[0,1]` float”的输入顺序；建议记录裁剪/光度分支的实际触发计数，便于核对采样比例。
- `models/test_data_pipeline.py` 与 Run3 `validate.py`
  - 增加增强单测：四项增强后的形状/类型/取值范围、`a/b/label` 裁剪窗口一致、label 只做最近邻几何变换、小目标与无变化回退、裁剪/光度分支互斥、验证/测试流水线不启用增强；部署折叠与 no-op 守卫仍须通过。
- 不变文件：`models/model/str_dcr.py`、`str_reparam.py`、`mobilenet_v2.py`、`dataset/dataset.py`、`operating_point.py`、`metric_tool.py`；不新增解码器代码。
- 本地与 Run3 runtime 的验证脚本（已实现）：`validate.py` 校验 8-job 矩阵、参数数（MCCD-GP 62,851、GHPA-R3 4,181/4,116）、CLI/无旧文件、部署折叠一致性（≤2e-4）、no-op 守卫（MCCD vs plain、attention on/off）、D3 identity 初始化与传播门初值、AdamW 四组及权重衰减与 loss 组合一致性，以及被替换/新增层梯度非零（`prop_gate_logits`、`prop_norms`、`align_convs`、`anchor_log_radius`、`evidence_log_scale`、`evidence_bias`、`proj_log_scale`、原 anchors/proj）；更细的对称性、等宽结构与数学性质由 `models/test_CASA.py` 覆盖；`test_data_pipeline.py` 覆盖 §3.3 增强与默认值/报告统计；`prepare.py` 在 staged runtime 存在时保留 bootstrap 的 `runtime_manifest.json` 不覆盖；本地 fallback 会复制 `models/` 与本轮脚本，并以与 bootstrap 相同的 schema（`protocol/base_commit/files/count`）写入完整 SHA-256；smoke/预检沿用 Run2 设备约定，只使用物理 GPU1。

### 7.2　四臂矩阵与参数预算

| 臂 | 分解 | 传播 | 注意力 | 融合/证据残差 | 解码器 | 训练损失 | 训练参数 / 部署参数 |
|---|---|---|---|---|---:|---|---:|
| `ALL` | S1/S4 普通，S2/S3 MCCD | MCCD-GP（D1+D3） | GHPA-R3（A1+A2） | 直接证据残差 | DCR 4 级（Run2 原样） | main+guide+evidence | **1,993,124 / 1,955,480** |
| `WO_ATTN` | 同 ALL | MCCD-GP（D1+D3） | 关闭 | 无证据（z=z0） | 同上 | main（无注意力/无 guide） | **1,988,943 / 1,951,364** |
| `WO_MCCD` | 全尺度普通分解 | MCCD-GP（D1+D3） | GHPA-R3（A1+A2） | 直接证据残差 | 同上 | main+guide+evidence | **1,993,124 / 1,955,480** |
| `BASE` | 无（EncoderFusion） | 无 | 关闭 | 无 | 同上 | main | **1,953,740 / 1,916,161** |

相对 Run2 的参数变化：`ALL`/`WO_MCCD` +1,943（解耦 D1 +195、D3 +1,728；注意力 A1 +12、A2 +8）；`WO_ATTN` +1,923（D1 +195、D3 +1,728）；`BASE` 不变。部署 GFLOPs 与 Run2 的差异来自 D1 的逐元素门控、RMSNorm，D3 在 S1–S3 传播边上新增的 3 个 depthwise 3×3 卷积，以及 A1/A2 的逐元素校准与投影尺度。2026-12-20 在服务器 GPU1 按原 `fvcore 0.1.5.post20221221` 口径（`switch_to_deploy()`、FP32、batch=1、两期 `1×3×256×256`、1 MAC=1 FLOP，仅支持算子）实测部署 GFLOPs：**ALL 0.956617274、WO_ATTN 0.942338048、WO_MCCD 0.963957306、BASE 0.878096384**；表格回填四位小数 0.9566 / 0.9423 / 0.9640 / 0.8781（报告 `outputs/CASA-DualStream/Run3/analysis/flops/run3_deploy_flops.json`）。相对 Run2，`ALL`/`WO_ATTN`/`WO_MCCD` 各 +0.0031 GFLOPs（约 +0.33%），`BASE` 不变；MCCD 的逐元素算子多被 fvcore 归为 unsupported，故 `WO_MCCD` 的 support-only GFLOPs 数值略高于 `ALL`。该口径不包含全部 unsupported 算子，不能当作完整算术量或实测延迟。

所有四臂共用同一 §3.3 数据增强配方；增强本身不改变参数量、部署折叠与 GFLOPs，但会改变训练样本分布与收敛过程，训练日志需记录实际裁剪/光度分支触发比例。

### 7.3　实验协议、门槛与运行顺序

1. **实现后本地验证**：`python models/test_CASA.py`、`python models/test_data_pipeline.py`、新的 Run3 `validate.py`（四臂参数/折叠/no-op/梯度）、`prepare.py --fold-device cpu`；全部通过后再打包 runtime 与服务器预检。当前记录：本地 CPU 测试与预检通过；服务器 GPU1 `prepare.py --fold-device cuda` 通过（`readiness.json` passed=true、仅 GPU1、`DUAL_SLOTS=3`；四臂 smoke 与折叠一致性最大差 4.172e-7 ≤2e-4、二值差 0、no-op/梯度/AdamW/证据损失审计通过；runtime `runtime_manifest.json` 保留 bootstrap 的 28 文件 SHA-256；预检产物在本地 `outputs/CASA-DualStream/Run3/`）。**8 个任务于 2026-12-19 22:50:38 在 GPU1 以三槽启动，2026-12-20 09:45:41 全部完成（8/8，`failed=[]`，总时长 10h55m；实际优化步数 LEVIR 40,182、SYSU 40,125），正式结果见 §8。**
2. **训练配置**：seed 2334、attention_seed 2334、40,000 steps（或按 Run2 config 的相同设置）、batch 32、base lr 5e-4、warmup 200、`AdamW`（betas `(0.9, 0.99)`、eps `1e-8`、主体组 `weight_decay=0.01`、注意力无衰减组 `0`）、`--guide-weight 0.1`、`--evidence-weight 0.1`、`--selection-split val`；启用 §3.3 四项数据增强（裁剪分支 0.25/0.45/0.30，光度分支 0.50/0.30/0.20，均为互斥单选），不加入 EMA，不改数据划分、不调 test 阈值。
3. **先跑 LEVIR / SYSU × 四臂 8 组**（仅物理 GPU1），与 Run2 同协议对照；WHU / CDD 在 LEVIR/SYSU 通过初步门槛后再跑，不能提前宣称四库 SOTA。
4. **机制门槛（先看机制再看分数）**：
   - 解耦：S1 局部能量占比明显高于 Run2 的 5–6%（初始化约 50%，训练后不应退化到 <20% 或饱和到 1）；`α_s` 有可辨识的变化；D3 对齐核保持 identity 附近的稳定值、对齐后 `cos(local,Ũ_s)` 不劣于对齐前；`θ_s`/RMSNorm/`align_convs` 梯度非零。
   - 注意力：证据 `std / z0 std` 从 Run2 的 1.4–3.6% 提升到可见水平（目标至少 >5% 并能改变错误高置信像素）；验证集上 `corr(evidence, target)` 改善；A2 的 `η^M_s/η^D_s` 有可辨识变化且不塌缩到 0/不爆炸。
   - 消融：SYSU 上 `ALL > WO_ATTN` 且 `ALL > WO_MCCD` 的方向应与此前机制一致；LEVIR 上 `ALL` 不得低于 Run2 `ALL`（0.9059）并应尽量接近目标 0.92；任何下降需先按诊断定位，不通过改 test 阈值掩盖。
5. **结论口径**：Run3 仍是单 seed 对照；若声称稳定收益，需要多 seed 与配对检验。Run3 目标是验证两个定点修复是否有效、把 Run2 的两个短板修好，不一次性承诺达到四库 SOTA；若仍不足，按 §6 的边界另开独立实验（例如对称五尺度 DCR 或单独训练正则）。

**Run3 结果门槛核对（2026-12-20）**：SYSU 上 `ALL > WO_ATTN`（82.30 vs 82.26，+0.039 pp）和 `ALL > WO_MCCD`（82.30 vs 80.48，+1.821 pp）的方向满足，但前者幅度仅 0.039 pp，且 `WO_MCCD` 低于 `BASE`（80.48 vs 81.16），不能据此把 SYSU 增益归于 GHPA-R3；同轮对照更支持 MCCD-GP 分解（`WO_ATTN − BASE` +1.106 pp）的作用。LEVIR 上 `ALL` 90.35% 低于预设对照 Run2 ALL 90.59%，未通过该门槛，且四臂极差仅 0.27 pp。本轮尚未完成训练后的机制探针复核（传播门、锚点半径、校准证据幅度等），因此§7.3 第 4 条的机制门槛仍无证据，只能作后续工作。

### 7.4　风险与应对

| 风险 | 表现 | 预先约定的应对 |
|---|---|---|
| 传播门控塌缩 | `α_s→0`（退化为纯局部 D）或 `α_s→1`（无抑制传播） | 记录 `α_s` 与局部能量占比；不据此调 test；在后续轮次调整初始化或加简单正则，作为新实验记录 |
| 证据监督过强/过弱 | `evidence_weight=0.1` 下证据 logits 压过主路径或仍无变化 | 先跑四臂与诊断；必要时仅在 val 上做预设的权重小扫描，不改 test 阈值；不把扫描结果当独立盲测 |
| 等半径约束抑制原型方向多样性 | 锚点方向夹在一起、注意力熵异常 | 诊断锚点方向范数差、注意力熵；若需更强几何变化，再单独做归一化/温度消融 |
| D3 对齐核退化/过拟合 | 训练后 kernel 偏离 identity 过大，S1–S3 对齐结果不稳定或验证集变差 | 记录中心/非中心能量与对齐前后余弦；若无稳定收益，下一轮单独做 D3 开关消融或回退到仅 D1，不通过 test 调参 |
| A2 投影尺度漂移 | `η^M_s/η^D_s` 趋近 0（切向量消失）或指数增长 | 记录 8 个尺度值；初始严格等价 Run2（0.25），若不稳定在后续轮次对 log-scale 加轻度约束或回退固定 `/4`，本轮不改 test 口径 |
| AdamW 权重衰减过强/过弱 | 主体组 `weight_decay=0.01` 过强导致欠拟合或 train/val gap 仍大，过弱则接近原 Adam+L2 | 记录训练/验证 F1 与 loss 曲线；若过强，在新一轮中试 `0.005`/`0.002`；若仍过拟合可试 `0.02–0.05`；选模仍只按 val F1，不改 test 阈值 |
| 小目标中心裁剪偏置/过拟合 | LEVIR 小目标召回提升但整图/背景 precision 下降，或小目标分布被过度重复 | 记录 Aug-4 实际触发率与采样连通域；若验证集精度下降，下一轮先降低 p 或改成加权采样，不通过 test 调参 |
| 光度增强过强/分布漂移 | 训练 loss 波动、验证 loss 抬升，或 CDD/WHU 色差分布受影响 | 参数范围按 §3.3.1 固定并在每步 clip；先检查输入范围与分支统计；若不稳定在新轮次下调范围，不影响 test 评估 |
| 裁剪分支叠加或放大越界 | 小目标被裁出视野或有效放大倍数超出设计范围 | 裁剪分支互斥由流水线保证；记录 `s`/`L` 与窗口统计，单测覆盖分支互斥与目标保留 |
| 单 seed 与过拟合 | SYSU val 早停但 test gap 大 | 沿用 val 选模与早停；结构性改善后再补独立正则实验（§6） |
| 部署折叠/数值漂移 | `switch_to_deploy()` 输出差 >2e-4 | 新模块无可折叠层，重点检查 RMSNorm、门控、DWConv3x3 对齐、锚点归一化、证据校准与 A2 投影尺度在部署前后的一致性，差异超限即阻止开训 |

## 8　Run3 正式结果与结论（2026-12-20）

### 8.1　执行与正式结果

8 个任务全部在服务器物理 GPU1 上以 `DUAL_SLOTS=3` 跑完（2026-12-19 22:50:38 → 2026-12-20 09:45:41，10h55m，`failed=[]`；三槽并行，GPU0 无关任务未触碰）。每个任务只有 1 个完整 `TEST RESULTS` 区块，正式指标只取该区块。协议 `casa_dualstream_run3_v1`，seed 2334 / attention_seed 2334，`selection_split=val`、`independent_test=true`，test 主阈值 0.5；`optimizer=AdamW`，`guide_weight=0.1`，`evidence_weight=0.1`；四个训练增强分支默认值生效。

| 臂 | 数据集 | Recall (%) | Precision (%) | OA (%) | F1 (%) | IoU (%) | Kappa (%) | 训练 / 部署参数 | 部署 GFLOPs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ALL` | LEVIR-CD-256 | 89.07 | 91.66 | 99.03 | 90.35 | 82.40 | 89.84 | 1,993,124 / 1,955,480 | 0.9566 |
| `ALL` | SYSU-CD-256 | 81.29 | 83.34 | 91.76 | **82.30** | 69.93 | 76.93 | 1,993,124 / 1,955,480 | 0.9566 |
| `WO_ATTN` | LEVIR-CD-256 | 88.82 | 91.73 | 99.02 | 90.25 | 82.24 | 89.74 | 1,988,943 / 1,951,364 | 0.9423 |
| `WO_ATTN` | SYSU-CD-256 | 82.34 | 82.19 | 91.63 | 82.26 | 69.87 | 76.78 | 1,988,943 / 1,951,364 | 0.9423 |
| `WO_MCCD` | LEVIR-CD-256 | 89.43 | 91.46 | 99.04 | **90.43** | 82.53 | 89.92 | 1,993,124 / 1,955,480 | 0.9640 |
| `WO_MCCD` | SYSU-CD-256 | 76.95 | 84.35 | 91.20 | 80.48 | 67.34 | 74.81 | 1,993,124 / 1,955,480 | 0.9640 |
| `BASE` | LEVIR-CD-256 | 88.68 | 91.70 | 99.01 | 90.16 | 82.09 | 89.64 | 1,953,740 / 1,916,161 | 0.8781 |
| `BASE` | SYSU-CD-256 | 77.59 | 85.07 | 91.50 | 81.16 | 68.29 | 75.69 | 1,953,740 / 1,916,161 | 0.8781 |

部署折叠一致性（`TEST RESULTS` 的 `DEPLOY-CHECK`）：各臂最大绝对差 1.132e-6 / 6.557e-7 / 1.311e-6 / 5.364e-7 / 8.941e-7 / 5.662e-7 / 6.855e-7 / 3.874e-7（按 LEVIR/SYSU 对 ALL、WO_ATTN、WO_MCCD、BASE 排列），全部 ≤2e-4，二值预测差均为 0。最佳 epoch：ALL 106/8、WO_ATTN 161/8、WO_MCCD 162/28、BASE 155/13（LEVIR/SYSU）。`augmentation_report.json` 记录累计分支触发计数（例如 ALL/LEVIR `counted_samples=1,285,824`，`crop={small: 39072, fallback: 103706, empty: 178663, zoom: 577723, none: 386660}`，光度 `{shared: 642822, independent: 386603, none: 256399}`），四臂裁剪/光度各自计数合计均校验为样本数。

同轮配对 F1 差值（左 − 右，pp；另存 `outputs/CASA-DualStream/Run3/comparison.md` 与 `comparison.json`）：

| 对比 | LEVIR-CD-256 | SYSU-CD-256 |
|---|---:|---:|
| `ALL − WO_ATTN` | +0.096 | +0.039 |
| `ALL − WO_MCCD` | −0.083 | +1.821 |
| `ALL − BASE` | +0.187 | +1.145 |
| `WO_ATTN − BASE` | +0.091 | +1.106 |
| `WO_MCCD − BASE` | +0.270 | −0.676 |

### 8.2　与 Run2 的跨轮对照（只作参考）

同口径（LEVIR/SYSU、val 选模、test 主阈值 0.5、seed 2334）的 F1 变化：

| 臂 | LEVIR Run2 → Run3（Δpp） | SYSU Run2 → Run3（Δpp） |
|---|---|---:|
| `ALL` | 90.59 → 90.35（−0.24） | 81.55 → 82.30（+0.75） |
| `WO_ATTN` | 90.62 → 90.25（−0.37） | 80.84 → 82.26（+1.43） |
| `WO_MCCD` | 90.49 → 90.43（−0.06） | 80.35 → 80.48（+0.13） |
| `BASE` | 90.26 → 90.16（−0.10） | 79.72 → 81.16（+1.43） |

Run3 是同时改动 MCCD-GP、GHPA-R3、AdamW 与数据增强后的结果，没有做“仅训练配方变化”的对照臂，不能把跨轮 SYSU 提升归因于某个模块或增强；跨轮数据只用于判断总体方向是否改善。

### 8.3　结论与限制

- **SYSU**：`ALL` 82.30% 为四臂最高，较 `BASE` +1.145 pp；`WO_ATTN` 82.26% 与 `ALL` 几乎持平（+0.039 pp），也高于 `BASE`（+1.106 pp）；`WO_MCCD` 80.48% 低于 `BASE`（−0.676 pp）。在本轮配方下，SYSU 上的正增益主要随 MCCD-GP 出现；GHPA-R3 在已有 MCCD 时没有可分辨的边际贡献，且在无 MCCD 时不足以单独改善 `BASE`。`ALL` 相比 `WO_ATTN` 的差别主要是 Precision（83.34 vs 82.19）与 Recall（81.29 vs 82.34）互换，F1 基本持平。
- **LEVIR**：四臂 90.16–90.43%，极差 0.27 pp，`WO_MCCD` 名义最高但无结构分辨力；`ALL` 90.35% 低于 Run2 ALL 90.59%（−0.24 pp），未通过预设的“不低于 Run2 ALL 0.9059”门槛，且离目标 0.92 仍有距离。
- **对照结论**：Run3 相对 Run2 在 SYSU 四臂均有提升，在 LEVIR 四臂均略降；SYSU 与 LEVIR 的模块排序不一致，且单 seed 无误差条。不能声称 GHPA-R3 或 AdamW/增强已带来稳定收益；若把 SYSU 的 `ALL` 增益作为结构结论，需要更多 seed、同口径配对检验及同训练配方的结构开关对照。
- **成本与口径**：`ALL` 1,993,124 训练 / 1,955,480 部署参数、0.9566 部署 GFLOPs；相对 `BASE` +39,384 训练 / +39,319 部署参数、+0.0785 GFLOPs（+8.94%），相对 Run2 `ALL` +1,943 训练与部署参数、+0.0031 GFLOPs（+0.33%）。`ALL` 相对 `WO_ATTN` 的注意力成本为 +4,181 训练 / +4,116 部署参数、+0.0143 GFLOPs（+1.52%），对应 SYSU F1 +0.039 pp、LEVIR +0.096 pp。GFLOPs 为 `fvcore` 支持算子口径，不计元素级/双曲等 unsupported 算子，不是完整算术量或延迟。
- **边界**：WHU/CDD 未做 Run3 端到端训练；单 seed 下不将排序差解释为结构显著性；训练后机制诊断（传播门、锚点半径、投影尺度、证据校准幅度）未在本归档中复核，§7.3 的机制门槛不作已通过声明。完整正式指标与源码快照见 [Run3 TXT 快照](models_and_metrics_CASA-DualStream_Run3.txt)、[`docs/experiment_metrics.xlsx`](../../../experiment_metrics.xlsx) 与根 [`README.md`](../../../../README.md)；原始日志与逐图评估产物在 `outputs/CASA-DualStream/Run3/<ARM>/<DATASET>/`。

## 9　证据边界与复现入口

- **Run2 正式结果**：本地 `outputs/CASA-DualStream/Run2/<ARM>/<DATASET>/`（`train_log.txt`、`result.json`、`evaluation_manifest.json`、`operating_point.json` 等）；正式指标只取完整 `TEST RESULTS` 区块；服务器权重在 `/share_datasets/yqwang/checkpoints/CASA-CD/CASA-DualStream/Run2/`。
- **诊断探针**：`tools/CASA-DualStream/Run3/probe_run2_attention.py`、`error_analysis_run2.py`；本地输出 `outputs/CASA-DualStream/Run2/analysis/run3_probe/ALL_{SYSU,LEVIR}_best.json` 与 `outputs/CASA-DualStream/Run2/analysis/run3_probe/error_analysis/`；探针基于冻结 Run2 ALL best 权重，属于离线诊断，不是 Run3 模型结果。
- **Run2 方案与附录**：[DualStream_Run2_四库分析与重构方案.md](../Run2/DualStream_Run2_四库分析与重构方案.md)、[Run2_附加导出表.md](../Run2/Run2_附加导出表.md)、Run2 TXT 快照 `models_and_metrics_CASA-DualStream_Run2.txt`；Run2 训练/部署参数、GFLOPs、指标以这些文档与 `docs/experiment_metrics.xlsx` 为准。
- **Run3 端到端正式结果**：本地 `outputs/CASA-DualStream/Run3/<ARM>/<DATASET>/`（`train_log.txt`、`result.json`、`evaluation_manifest.json`、`operating_point.json`、`per_image_cm.npz`、`augmentation_report.json`、`arch.json`、`deploy_check.json` 等）；服务器权重在 `/share_datasets/yqwang/checkpoints/CASA-CD/CASA-DualStream/Run3/<ARM>/<DATASET>/`；正式汇总为 `docs/temporary/CASA-DualStream/Run3/models_and_metrics_CASA-DualStream_Run3.txt`、`docs/experiment_metrics.xlsx` 和根 `README.md`。8 组只覆盖 LEVIR/SYSU，WHU/CDD 仍无 Run3 结果；正式数字以完整 `TEST RESULTS` 区块为准，单 seed 结论不作显著性声明。
- **服务器与数据口径**见 [RSML-3_服务器环境与变化检测数据统一说明](../../../RSML-3_服务器环境与变化检测数据统一说明.md)；Run3 只使用获授权的物理 GPU1，远端操作统一走 `.codex/ssh.py` 与 `outputs/remote_cmds/` 工具。
