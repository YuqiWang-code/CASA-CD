# CASA-CD：V5 仿真复核与最终收尾实验执行方案

> 版本：2026-11-26；审查基准 `YuqiWang-code/CASA-CD` main@`487dbe94c3f395f339178ba730ef9808bc3ead0c`。
>
> 本文是下一轮科研执行任务书，不是已经完成的 V6 实验报告。以当前 CASA-MinorGoal / Run10 的 Lorentz ManifoldContext（下文简称 HRA）为对象，不混用早期 Poincaré QKV 实现。与 V1–V4 任务书冲突之处以本轮为准，旧实验、代码和日志全部保留。

## 0. 任务目标与执行边界

### 0.1 这轮要回答的问题

V1–V5 的仿真已基本排除把双曲半径当作主要创新自由度的必要性。V5 进一步进入真实 checkpoint 的反事实诊断，但仍没有确定低预算压缩、几何形式和伪变化传播之间的任务关系。

本轮只完成四项收尾工作：

1. **S9a-final（最高优先级）**：修正评价、注意力统计和温度拟合，在完整验证集上确定上下文机制、K/V 池化、距离和 V 聚合的真实贡献。
2. **S9b**：同一 checkpoint 的 KV 预算曲线（224/128/64/32），辅以少量全量 KV 参考，确定压缩保真与检测收益是否一致。
3. **S8b-final**：只允许再做一次修正后的自适应分区试验，优先 32 原型。如果没有实质优势，结束自适应分区路线，不继续开发复杂分配器。
4. **S13a-final**：复现真实 log-support 梯度路径，分别隔离 support、尺度计数偏置、学习尺度偏置，定位上下文是否放大伪变化。

**最终研究问题：极低 KV 原型预算下，如何保留有效变化上下文并避免传播伪变化；双曲几何在哪一个环节具有不能被强欧氏对照替代的任务收益。**

本轮结束后必须做结构决策，不继续无限扩展仿真。冻结权重反事实只是筛选证据，正式贡献仍须重新训练、统一评价并验证实际部署效率。

### 0.2 执行约束

- 本次只授权诊断、修复仿真工具和离线反事实。不得擅自启动正式训练、停止活动任务、修改活动 runtime、覆盖 checkpoint 或读取 test 进行机制选择。
- 执行前读取 AGENTS.md、README、`.codex/STATE.md`、`.codex/SERVER.md`、实时 pipeline 状态和 GPU/CPU 负载。实际模型以 Run10 冻结运行源码、manifest、checkpoint 对应配置为准；本文引用的 GitHub 工作源码只用于审查与设计。
- 保留全部历史结果。新增诊断脚本放 `tools/simulation/`；建议报告目录 `docs/simulation/hyperbolic_v6/`。服务器大张量、日志、临时文件归入 `outputs/.../analysis/simulation/`（服务器实际输出根以运行配置为准），不提交 checkpoint、数据、凭据和大量张量。
- 使用 train/val；不使用 test 选样、拟合温度、调整阈值、选择结构。模型预测口径保持 prob > 0.5，标签 gray >= 128。验证集用于诊断与结构选择，不把冻结反事实结果作为正式测试性能。
- 对应 Run10 当前约 2.043M 部署参数（检索臂，历史配置记录），目标仍是轻量或极轻量。KV 数量下降不自动意味着实际延迟下降；本轮效率数据须注明设备、batch、精度、同步、输入和统计方式，CPU 诊断不能代替目标 GPU 延迟。

## 1. 已有实验的最新结论与证据边界

### 1.1 V5 已完成情况

| 项目 | 实际范围 | 结论与处理 |
|---|---|---|
| S7c | R_FULL 两 seed（2334/2335）× SYSU/LEVIR，共四个 checkpoint；每套 60 val + 32 train | 半径增量很小；正确坐标统计已基本闭合；不再扩大半径实验 |
| S9a | 上述四个 checkpoint，每库 8 张 val，12 个冻结反事实臂 | 有真实输出证据，但报告的逐图 F1 平均不等于正式全局 F1；样本偏小；必须收尾重评 |
| S8b-A | 每库 6 张 val、seed2334、s0/s2，FIX/ADA-E/ADA-H/RAND | 当前自适应分区实现误差更大；存在权重和分裂目标错误，不能排除全部自适应方法 |
| S13a-0 | V4 最小梯度实验 | 已证明零初始化 confidence 的绝对值与截断会阻断梯度；尚未评价真实先验作用 |
| S9b / S13a-1 | 无相应完整运行产物 | 未做，不得写成已完成 |
| A3/A4 | 历史 C2c、C3b、R1b/R2b 余留问题 | 不再扩展实验矩阵；修正影响现有结论的文字/口径即可 |

V5 的 README、S7C_REPORT 和 CORRECTIONS_V5 部分段落仍保留“S9a 未做”的旧状态；以实际 S9A_REPORT、S8B_REPORT、脚本及 CSV 为准。

### 1.2 半径语义：结束主动探索

S7c 的正确内在半径为 `rho = asinh(norm(z))`，z 是真正送入 Lift 的空间部分。Q/K 已除过 sqrt(D)，V 没除；禁止重复缩放。

两 seed 平均的 guide logit 与 guide logit + Q 半径探针 AUC 差：

| 数据集 | s0 | s1 | s2 | s3 |
|---|---:|---:|---:|---:|
| SYSU | +0.13 pp | +0.14 pp | +0.04 pp | +0.09 pp |
| LEVIR | 约 0 | 约 0 | +0.04 pp | −0.29 pp |

来源：S7C_REPORT 与 `s7c_paired.csv`。单 seed 的最大正效应约 +0.24 AUC pp。SYSU seed2334 的部分尺度 CI 排除零，但 seed2335 未形成同等稳定证据；LEVIR 部分细小正效应也不能支持跨库一致提升。

**允许表述**：在当前 R_FULL 表示、所选验证样本和探针形式下，未发现足以支持专门径向机制的跨库、跨 seed 一致增量。半径并非没有语义，也不等于双曲距离没有价值。P5 单方向探针弱，只能说明该探针弱，不能断言全部方向信息都来自 guide。

**停止**：OEM、径向重锚、主动扩半径、显式半径分层、可学习曲率、继续合成半径扫描。除非以后获得新的任务级证据，不再启动 S10/S11/S12 等扩展几何仿真；不以此否定整个双曲理论。

### 1.3 K/V 压缩：真实数值与可解释范围

S7c 报告的半径保留率（同区域原型半径 / 成员加权平均半径，两 seed 均值）：

| 数据集 | 侧 | s0 | s1 | s2 | s3 |
|---|---|---:|---:|---:|---:|
| SYSU | K | 0.896 | 0.827 | 0.850 | 0.876 |
| SYSU | V | 0.796 | 0.682 | 0.671 | 0.792 |
| LEVIR | K | 0.883 | 0.791 | 0.811 | 0.893 |
| LEVIR | V | 0.830 | 0.737 | 0.767 | 0.956 |

Q 中位约 0.78–1.17；K 成员约 1.04–1.22；V 成员约 3.08–3.77。SYSU 的 V 中间尺度相对径向收缩更明显。实际 Q 和 K 来自不同流，不能用 Q 半径乘以 K 保留率推算 K 原型半径。

必须撤回“V 半径损失更多，因此 V 的语义损失一定更多”。在等半径成员的特例下，设归一化权重 w_i、单位方向 u_i、A=||Σw_i u_i||，则 `rho_pool = atanh(A*tanh(rho))`；即使 A 一样，较大的初始 rho 也可能出现更强相对径向收缩。V 与 K 的量纲和实际几何不同，不能直接比较绝对 SSE。`2min(rho_Q,rho_K)` 只是固定两点半径下的角度距离端点跨度，不代表整个注意力的分辨能力；K 原型半径可能低于 Q，不能断言永远由 Q 决定。

因此只把 V 侧作为优先诊断对象。真正的任务证据来自 S9a-final 的独立池化、聚合反事实及 S9b 的全量参考，而不是半径比例。

### 1.4 S9a 原始 CSV 重新统计：最重要的评价纠正

V5 的报告以逐图 F1 平均为主，且空 GT、空预测样本在脚本里被计为 F1=0。项目正式评价应累加像素混淆矩阵后计算 F1。以下根据 GitHub 已提交的四套 `*__s9a_arms.csv` 重新计算；每个 checkpoint 内先汇总 8 张图的 TP/FP/FN，再对两个 seed 的 F1 等权平均。数值为百分数，差值为百分点，取两位小数。

| 臂 | SYSU seed2334 | SYSU seed2335 | SYSU 均值 | LEVIR seed2334 | LEVIR seed2335 | LEVIR 均值 |
|---|---:|---:|---:|---:|---:|---:|
| BASE | 56.94 | 30.57 | 43.76 | 92.19 | 91.74 | 91.97 |
| NOCTX | 64.20 | 31.09 | 47.65 | 86.41 | 79.35 | 82.88 |
| UNIFORM | 67.34 | 32.93 | 50.14 | 91.07 | 89.13 | 90.10 |
| PRIORONLY | 67.36 | 32.88 | 50.12 | 90.92 | 88.29 | 89.61 |
| DISTONLY | 61.55 | 30.53 | 46.04 | 92.17 | 91.72 | 91.95 |
| KE | 54.44 | 30.42 | 42.43 | 92.10 | 91.72 | 91.91 |
| VE | 52.76 | 29.71 | 41.24 | 92.30 | 91.68 | 91.99 |
| KVE | 51.55 | 29.56 | 40.56 | 92.22 | 91.65 | 91.94 |
| DE | 55.59 | 30.43 | 43.01 | 92.08 | 91.68 | 91.88 |
| DECAL | 63.57 | 30.63 | 47.10 | 92.15 | 91.75 | 91.95 |
| AGG | 49.18 | 28.94 | 39.06 | 91.50 | 90.47 | 90.99 |
| DEAGG | 50.78 | 29.14 | 39.96 | 91.75 | 90.83 | 91.29 |

注：汇总源数值显示精度有限，末位可能有 0.01 pp 四舍五入差异。以上是 8 图诊断数据，不是 Run10 正式指标，也不等同全验证集 F1。

对 BASE 的关键差异：

- SYSU：NOCTX +3.89 pp、UNIFORM +6.38 pp、DECAL +3.35 pp、AGG −4.70 pp。原报告的宏平均 F1 给出了不同方向，不能再沿用“移除 HRA 导致 SYSU 下降 10.1 pp”作为总体结论。
- LEVIR：NOCTX −9.09 pp、UNIFORM −1.87 pp、DECAL −0.02 pp、AGG −0.98 pp。说明在这些样本与当前冻结权重下上下文有重要作用，但不能推出重新训练无 HRA 的模型一定差同样多。
- SYSU seed2335 的 sample_id=7，GT 变化 1079 像素，BASE FP=21109，TP=0；另一些样本接近完美。极端错误对全局 F1 有很大影响。这不是删除异常样本的理由，而是预注册困难样本诊断的起点。
- 冻结模型中 Lorentz V 聚合比直接换成欧氏聚合更值得保留作为起始方案，但后者造成的幅度/分布漂移可能被固定读出放大，不构成重新训练的几何优越性证明。
- DECAL 有潜力作为强欧氏对照；当前拟合未真正按查询行中心化，所以本表仅是初步信号。

### 1.5 S8b：现有负结果不能直接判死所有自适应分区

S8b-A 的自适应 E/H 划分相较固定网格的重构误差多数组合更大。报告范围约 E 1.23–2.78×，H 1.16–2.11×。但脚本使用原网格归一化权重、局部分母计算分裂收益、以及各自最优中心计算保真指标，且没有接入真实下游预测。因此结论是“当前实现未显示优势”，而非“固定网格已最优”。

只允许修正一次并在 32 原型下重点判断；如果可靠任务证据仍不支持，结束自适应路线。

## 2. 基准模型、数据流与冻结来源核查（P0）

### 2.1 当前 Run10 检索机制

```text
A/B → 共享编码器/HFEA → TAR 融合 T_s 与差分 D_s
  Q_s = Lift(qk(LN(T_s)) / sqrt(d))          # 所选尺度完整 Q
  S_s = LN_diff(D_s)
  p_s = sigmoid(guide(S_s))                 # 变化证据
  K_member = qk(S_s) / sqrt(d)
  V_member = v(S_s)                        # 无 sqrt(d) 缩放
  p_s, 1-p_s → 每区归一化权重 → K/V 原型（共享分配）
  同一分配 → pooled source → prototype_occupancy
  independent support_head(S_s) → support  # 不等于原型分配质量
  logits = -d_H(Q,K)^2/(2*tau_s^2) + log(support) + learned_scale_bias - log(N_source)
  softmax → Lorentz V 聚合 → retrieved / occupancy / gate / level / discrepancy
  update → gamma_context * update + local/detail residual + T_s → DCR → logits
```

- 四级特征 64²、32²、16²、8²；总完整查询位置 5440；粗两尺度 320。head_dim=32，heads=1（Run10 R_FULL）。
- `class_assignments` 类编号 0 对应 p（变化证据），1 对应 1-p（背景证据），不是 GT 数字标签直接对应。新模块必须保留 `[r0c0,r0c1,r1c0,r1c1,...]` 或同步重排全部元数据。
- R_FULL/R_RES：224 原型（8/4/4/4 方形网格），分别全部/粗两尺度 Q；R_COMPACT/R_LEAN：32 原型（各尺度 2×2 网格），分别全部/粗两尺度 Q。
- 前两者名义 mass，实际 ManifoldContext 使用独立 support_head 的 pooled sigmoid；后两者 confidence 使用 `abs(2*share-1)`。原历史跨臂对比混合了预算与先验，不能当单变量证据。
- V5 `runtime_inventory.md` 显示四套 R_FULL 已具备；R_COMPACT/R_LEAN 当时只有 SYSU，执行时查实时可用状态，不假定 LEVIR 已完成。四个 R_FULL 仍为本轮主对象。

### 2.2 启动前必须检查

从真实运行目录读取 `run_manifest.json`、`arch.json`、对应 runtime config、checkpoint 元数据、最后完整 TEST 区块（仅用于既有正式结果记录，不参与本轮机制选择）。核对冻结源码来源、步数、val 选模、输入与输出形状、训练评价实现、温度、原型计数、support 和 readout 配置。V5 已核对不同层级 protocol 字段，不重复新增哈希机制。

```text
Run10/runtime/models
Run10/runtime/train_scripts/CASA-MinorGoal/Run10/config.py
/share_datasets/yqwang/checkpoints/CASA-CD/CASA-MinorGoal/Run10/<arm>/<dataset>/best_model.pth
/share_datasets/CD/<dataset>/list/{train,val}.txt
```

已有的 V5 parity 仅 R_FULL-2334/SYSU 3 图 smoke 实际执行；正式采集关闭 parity。S9a BASE 只执行首图输出一致性。不要声称四套 checkpoint 已完成全量中间张量一致性。新一轮每个 checkpoint 至少 4 图 smoke，比较四级 logits 与 aux，阈值按真实 evaluator；额外对在线替换的 K/V、guide、support、logits 和 residual 记录实际对齐项。不能比较到的中间量写明，不用初始化为 0 的变量充当结果。

## 3. 必须修复的仿真代码（阶段 A，先于新实验）

### A1. S9a 指标与样本口径

源码：`tools/simulation/s9a_counterfactual.py` 的 `main()` 评价与 CSV 写入部分。

现有问题：逐图 `2TP/max(2TP+FP+FN,1)` 把空 GT 且空预测样本计为 0；再对各图 F1 平均导致报告与正式微平均口径不一致。代码使用 `interpolate(sigmoid(out[0]))` 到 256²，报告据此解释绝对 F1 偏低，但尚未验证该操作与实际 `evaluate()` 是否不同。不能直接认定插值导致低 F1；8 图选择、FP 和 macro 口径也是主要原因。

改法：

1. 复用冻结 `train_CASA.py::evaluate` 的输出尺度、阈值、标签和混淆矩阵更新逻辑；不凭经验加入插值。如果确需插值，必须按训练评测的真实顺序与模式执行。检查 `out[0].shape` 与 GT，输出四级形状。当前工作源码曾使用 `outputs[0] > 0`；实际以冻结版本为准。
2. 每图存 `filename, scene_id, sample_id, arm, seed, split, TP, FP, FN, TN, GT_pixels, pred_pixels, output_shape`。确认 `TP+FP+FN+TN=H*W`、`TP+FN=GT_pixels`。
3. 每臂每 checkpoint 汇总整数计数得到 Recall、Precision、OA、F1、IoU、Kappa。P/R/F1/IoU 零分母情况明确标记 NA 或按项目统一实现，不把 NA 随意设成 0 再平均。
4. 辅助报告 macro-image F1（明确空空规则，并另报仅有变化样本的 macro）、无变化图 FP、每图变化召回、分位数。主判据仍为全局 F1。
5. 所有臂使用同一完整 val 清单及顺序。预检可用固定 8–16 图，最终不得只取排序后的前 8 张，也不得删除异常图。train 温度拟合样本单独固定，验证集不拟合参数。

```python
# 示意；实际优先复用冻结 evaluator
for arm in arms:
    totals = np.zeros(4, dtype=np.int64)  # TP, FP, FN, TN
    for sample in fixed_val_manifest:
        logits, gt = evaluate_one_with_frozen_contract(sample, arm)
        pred = logits > 0               # 若实际 evaluator 为此口径
        counts = confusion_counts(pred, gt)
        totals += counts
        write_per_image(sample, arm, counts)
    tp, fp, fn, tn = totals
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else np.nan
```

验收：BASE 在完整 val 上的指标与该 checkpoint 同一验证口径的已知结果一致（若 checkpoint 与日志时刻或数据版本不一致，先解释，不强行对齐）。插桩/未插桩同图输出一致；旧 8 图 CSV 的汇总能够复现 §1.4。所有阈值、样本及聚合方式固定后再运行反事实。

### A2. S9a 注意力 JS 与中间量统计

现有 `js_distance` 已经计算 `js=0.5*KL(P||M)+0.5*KL(Q||M)`，返回又乘 0.5 再开方，低估 sqrt(2) 倍。`base_prob` 在 BASE 循环中不断覆盖，`rec` 每张图也覆盖，最终只比较最后一张图。旧报告的 JS 不代表全部样本。

改法：在线以同一图为外层循环，每图运行 BASE 和各变体；保存当图的 BASE attention，逐尺度逐头对齐后立即统计，不保留全验证集大矩阵。每行对概率做稳定处理与归一化，使用自然对数：

```python
p = p.double().clamp_min(1e-12)
q = q.double().clamp_min(1e-12)
p = p / p.sum(-1, keepdim=True)
q = q / q.sum(-1, keepdim=True)
m = 0.5 * (p + q)
js = 0.5 * (p * (p / m).log()).sum(-1) + 0.5 * (q * (q / m).log()).sum(-1)
js_distance = js.clamp_min(0).sqrt()
```

自然对数 sqrt(JS) 最大 sqrt(log 2)，不是百分比；若归一化到 [0,1] 则显式除 sqrt(log 2)，全轮一致。用同分布 JS=0、不同离散点分布 JS≈sqrt(log 2)、对称性、有限性单元测试验收。不同 KV 预算不得直接比较维度不同的分布；使用 §5 的成员/区域映射。

每图每尺度记录：attention JS、TV、entropy/log(K)、top1 agreement（同一键集才有意义）、来源尺度质量、变化/背景槽质量，以及 retrieved、discrepancy、gate、level、update、gamma_context*update 的 RMS、相对误差、余弦、残差相对原特征 RMS。VE/AGG 只改 V，JS=0 不是无作用。相对误差分母接近零时同时报绝对误差，避免放大比值。比较中间量需实际抓取，不能从最终 logits 一致倒推出全部中间量一致。

### A3. S9a 温度拟合：真正逐查询中心化

现有 `make_logits('fit')` 在保存距离时直接 flatten，随后全局去均值；报告却称按查询行中心化。正确目标是 softmax 对逐行加常数不变，而不是对全局均值不变。必须修正 DECAL。

记真实距离 D_H²、同一实际 z 的欧氏平方距离 D_E²，按最后一维 K 中心化 `C(X)=X-X.mean(-1,keepdim=True)`。原温度为每尺度/头 tau_s，拟合全局正标量 a，使距离 logits 尽可能接近：

\[
a^*=\arg\min_{a>0}\sum_j\omega_j\|C(D_{H,j}^2/(2\tau_j^2))-aC(D_{E,j}^2/(2\tau_j^2))\|_2^2.
\]

无约束最小二乘闭式解为 `Σ ω<x,y> / Σ ω||x||²`，约束 a>0；若解不为正、分母过小或不稳定，记录失败，不用 val 重新选 a。可按图/尺度等权（每组行数归一）作为主要拟合口径，另列像素等权敏感性，不混合。保持 support、learned bias、count bias 不变。`DECAL` 的 `a*DE²/(2*tau²)` 等效 tau_E=tau_H/sqrt(a)，不能同时二次调整温度。

```python
# 在线累积 float64，避免保留所有矩阵；train only
x = de2.double() / (2 * tau.double().square())
y = dh2.double() / (2 * tau.double().square())
x = x - x.mean(-1, keepdim=True)
y = y - y.mean(-1, keepdim=True)
num += weight * (x*y).sum().item()
den += weight * x.square().sum().item()
a = num / max(den, 1e-30)
```

固定至少 32 张确定性 train 图（可复用 S7c 训练清单），每 checkpoint 各自拟合。不使用 test/val 标签，不在 val 调参。若实际可用 train 数少于 32，全部用并说明。只在全局标量明显不匹配且真实温度确实按尺度变化时，预先指定每尺度标定作为额外诊断，不能从多个标定形式中挑最高 val F1。

val 报告真实 a、tau、中心化 RMSE、相对中心化能量误差、logit 跨度归一残差、匹配后 JS/TV、输出差异。不要用“残差/跨度=0.009”推出“吸收了99.1%的几何差”；需明确归一化分母和实际拟合前后误差。V4 C2c 的合成结论撤回该夸张解释；不再重跑一整套 C2c。

### A4. S7c 最小补齐（不新开半径研究）

- 保留正确 `asinh(||z||)` 口径和 `acosh(t)` 交叉核对；原始投影范数诊断区分 Q/K 已缩放与 V 未缩放。V5 S7c 半径结论足够决定暂停径向路线，无需再做 S7d 大矩阵。
- 仅在收尾在线实验中顺带抓实际 K/V 及 raw p、各 region 的原型占比、支持度、实际 tau、残差。保存每类有效权重和分配前质量，避免 S8 继续使用已经按旧网格归一化的权重。
- S7c 的 CI 为图像重采样，不等同跨 seed 稳定性；现有 direction 探针形式有限。避免用方向或 ESS 的单指标推出模型失活/无信息。按真实场景 ID 验证分组是否合理，不能直接用去除文件名尾缀当已知场景独立性。
- parity 注记更正：3 图 smoke 的结果不等于每个 checkpoint 已完成全量 parity。收尾执行中补齐各套 smoke。

### A5. 历史 C1–C3/R1/R2 余留问题处理

只修改结论边界、报告状态和能影响本轮的复用函数；不要再启动大规模合成 sweep。C2c 的间接 K 半径、全局中心化、geo_norm 恒等操作、全键一致计数偏置等不再作为最终证据；C3b 噪声和 seed 混淆、同点对照、固定 Q 未落实等保留为限制；R2b 只代表影像替身特征。若今后论文必须引用某一合成图，单独修复对应实验再引用；否则标记历史探索，不列为核心证据。

## 4. S9a-final：真实任务反事实（最高优先级）

### 4.1 对象、样本与执行规模

四套 R_FULL checkpoint：SYSU/LEVIR × seed2334/2335；完整 val 优先。执行顺序：每套 8–16 图 smoke → 固定分层 60 图短筛 → 全 val 主结果。短筛只确认数值、耗时、方向性问题，不用于挑选最有利图片或阈值。若计算资源不允许完整所有臂，至少完成主臂 BASE/NOCTX/UNIFORM/DE/DECAL/AGG 的完整 val；其余明确限定在统一固定子集并写实际分母，不能混称全量结论。四库中 WHU/CDD 暂不新增训练，本轮结论仅限现有两库。

为避免反复全网编码，允许同一图缓存被冻结的 encoder/TAR 输出与上下文输入，再对每臂调用实际 context + decoder；必须先证明这种路径与完整 model.forward 一致，且不修改任何共享输入。若难以保证，使用整网在线反事实即可。不要在 CPU 上过度并行线程影响活动训练。

### 4.2 实验矩阵（一次冻结权重，只换一个因素）

| 臂 | 修改 | 目的 |
|---|---|---|
| BASE | 原始前向 | 绝对基准 |
| NOCTX | 仅 gamma_context*update 置零，保留 local/detail 和 TAR | 当前权重对检索残差的依赖 |
| UNIFORM | 全部 logits 置零 | 均匀聚合是否已经足够；所有先验同时关 |
| PRIORONLY | 移除距离，保留完整先验与尺度偏置 | 先验单独作用 |
| DISTONLY | 移除 support、learned scale bias、count bias | 距离单独作用（不是单独关闭 support） |
| KE | 仅 K 成员欧氏加权均值，再 Lift | K 池化几何 |
| VE | 仅 V 成员欧氏加权均值 | V 池化几何 |
| KVE | 同时替换 K/V 池化 | 池化交互 |
| DE | 仅欧氏平方距离，同原 tau | 检索度量 |
| DECAL | 欧氏平方距离，train 标定 a | 强欧氏对照 |
| AGG | 仅 V 注意力聚合改为欧氏加权和 | 聚合几何 |
| DEAGG | 欧氏距离 + 欧氏 V 聚合（原 tau） | 距离/聚合 2×2 的交互 |
| DECAL-AGG（条件性） | 标定欧氏距离 + 欧氏聚合 | 若 DECAL 或 AGG 有明显效果才补 |

K/V 使用完全相同的成员与分配权重，`prototype_occupancy`、support、source_bias、原型计数、投影、tau 和后续读出均保持。KE 仍输出有效 Lorentz 点；VE 返回空间向量，不混用切空间 log 映射。欧氏聚合是 `P@V`，Lorentz 聚合是对 Lift(V) 做加权和并 Lorentz 归一化后取空间部分，二者输出量纲同属 z 空间，但幅度与分布可能不同。

如 AGG 明显劣化，只追加一个低成本幅度校准诊断：train 拟合单标量把 Euclidean retrieved 的 RMS 对齐 BASE（按预定尺度或全局口径）；冻结参数在 val 上评估。它不是正式结构，也不证明两种几何等价，只检查分布失配。不得用 val 选择缩放因子、阈值或额外模块。

### 4.3 逐图伪变化与下游诊断（S9a 与 S13 共用）

重点比较 BASE、NOCTX、UNIFORM、DECAL、AGG、DISTONLY；所有图保留，针对 GT、BASE 预测和替换后预测制作转移矩阵。

| 子集/统计 | 操作 |
|---|---|
| GT 全背景 | FP 像素数、误检面积率、图像是否产生误检 |
| 变化面积比例 | 0、(0,1%]、(1,5%]、(5,20%]、>20%；按预定义分层报告 |
| 小目标 | 在原 GT 分辨率做连通域，报告面积分档，例如 ≤64、65–256、>256 像素（预先固定，不等于图像变化占比） |
| 边界 | 固定形态学边界带（如原图 2 像素），报边界 F1、FP/FN；不要调带宽选结果 |
| BASE FP/FN | 固定 BASE 错误像素集合，记录各反事实纠正与新增错误，分母固定 |
| guide 不确定区 | 预先固定 p∈[0.4,0.6]；另报 p 很高/低的 FP/FN；匹配尺度和上采样方式 |
| 异常图 | 复查旧 8 图 SYSU sample_id=7 的实际文件名及高 FP；在全 val 报 FP 尾部 P95/P99，列典型图，仅作诊断不排除 |

对实际 context 残差方向与最终预测建立对应：保存 `T_s`、`gamma_context*update` 的 RMS、变化/背景槽的注意力质量、各尺度贡献、`retrieved_occupancy`、gate、discrepancy、level、最终 logit。比较错误像素上 BASE 与 NOCTX 的 logit 差，并记录哪些原型得到权重（仅对有证据的 FP/FN 分析）。注意，残差是多通道特征，不可直接解释某一通道正值为增加变化概率；最终预测差才是方向证据。

### 4.4 统计与判定

- 主结果：每 checkpoint 全局 F1/IoU/P/R/OA/Kappa，配对 Δ；两个 seed 分列，再平均。不得把 seed/图像/像素混为独立重复。
- 对配对差进行图像级或可信原始场景级 bootstrap：每次对同一批图索引重采样，分别累计两个臂的计数后计算 F1 差（2000 次，固定随机种子）。不能 bootstrap 已计算的逐图 F1 代替全局差。若无可靠场景 ID，明确使用图像级 CI、可能低估空间相关性。两个 seed 不足以声称普适性。
- 若 NOCTX/UNIFORM 在 SYSU 全局仍明显更好，而 LEVIR 依赖检索，优先诊断伪变化传播，不全盘删除 HRA；若在全量 val 上结论反转，旧 8 图结果仅是困难样本线索。
- 若 DECAL 与 BASE 接近且没有一致劣化，双曲距离不作为已证明创新；进入正式训练时保留标定欧氏对照。如果 BASE 对 DECAL 稳定占优且支持度、池化、读出均匹配，才认为距离几何值得进一步训练验证。
- 若 Lorentz AGG 在两库更可靠，先保留，检查幅度匹配是否解释差异；不因一次冻结替换劣化宣称双曲聚合 SOTA。

## 5. S9b：低预算 KV 压缩与全量参考（P0）

### 5.1 实验目的与正确预算

在同一个 R_FULL checkpoint 内改变原型数量，避免把 R_COMPACT/R_LEAN 的 confidence 失活、不同训练权重与预算混淆。Q 始终保留原选定尺度所有位置。每区域严格两个原型，预算是 K 的位置数（与 V 一一对应），不是区域数，也不是 K 与 V 两套相加。

| B（KV 位置） | s0 网格 | s1 网格 | s2 网格 | s3 网格 | 区域总数 |
|---|---|---|---|---|---:|
| 224 | 8×8 | 4×4 | 4×4 | 4×4 | 112 |
| 128 | 4×4 | 4×4 | 4×4 | 4×4 | 64 |
| 64 | 4×4 | 4×2 | 2×2 | 2×2 | 32 |
| 32 | 2×2 | 2×2 | 2×2 | 2×2 | 16 |

64 是本任务书提出的一个确定性预算分配，不代表最优；4×2 矩形需要局部诊断适配，不可直接修改只支持整数 grid 的原函数后假装等价。若无法可靠实现，先跑 224/128/32，64 明确标记未做；不把 80 或 64 区域误称 64 原型。若做 64，固定方向，可用 2×4 作为预先声明的方向敏感性对照，不择优报告。

### 5.2 重建原型与元数据

抓取同一模型实际 `S_s, p_s, K_member, V_member, support_head logits`。根据新区域重新计算类别 membership：m_i,c=p_i 或 1-p_i，区域质量 M_r,c=Σ m_i,c，w_i,c=m_i,c/M_r,c。不得复用旧区域内归一化的权重或对已池化 K/V 再池化充当原始成员重建。

- K：对实际缩放后的成员 Lift 后使用原 Lorentz 重心；V：实际未缩放的成员按原算子压缩，取空间部分。原型中心计算与 BASE 一致。
- `prototype_occupancy`：同权重对 `S_s` 求欧氏均值，再应用原 guide；不把 `mean(p)` 和 `sigmoid(guide(mean(S)))` 混为一个量。
- support：原独立 support_head 的 sigmoid，在新区域对应原实现的均值与变换；count bias 使用真实每尺度原型数 N_s，学习尺度偏置不变。基准 B=224 重建必须逐项对齐原 forward。
- 区域空质量处理遵循实际模型 fallback 并记录，不能使用 GT 构造类别中心；预算中若保留空槽，明确它是预留槽还是实际有效原型，参考展开时对空质量的语义需一致。

每库两 seed，先固定 60 图做预算曲线，再至少将 B=224 与 B=32 扩到完整 val；若 128/64 是实际候选，也在同一完整 val 上补齐。保持输入、选样、读取方式不变。可在 S13a 确认 support 机制后复核 B=224/32 的 OFF 先验版本，避免多因素混合；不做全组合爆炸。

### 5.3 全量参考：区分“原型近似误差”和“不同模型”

全量像素注意力不是部署方案，也不是理论 F1 上界。只在预先固定的少量 val 图（建议每库 4–8 图，覆盖无变化、小目标、较大变化、FP 困难样本的事先定义分层）上运行。

参考 A（优先）：**组质量匹配的全成员展开**。固定某个预算下的区域/类别槽 g。压缩版 `ell_g=-d(Q,K_g)^2/(2tau²)+b_g`，`b_g=log(support_g)+source_bias_g`。对该槽内每个真实成员 i 展开：

\[
\ell_{g,i}=-d(Q,K_i)^2/(2\tau^2)+b_g+\log w_{g,i},\qquad \sum_i w_{g,i}=1.
\]

成员 K/V 来自同一真实投影，允许同一位置分别作为两类成员出现；对 w=0 的成员屏蔽，不人为提高权重。各组完整展开后使用全局 softmax。将成员概率求和得到 `P_full(g)=Σ_i P(g,i)`，与压缩版同槽 `P_comp(g)` 比较 JS/TV；`b_g` 保持压缩组一致，不因展开成员数再次减 log count。对于零质量预留槽，先定义与 BASE 等价的 fallback/虚拟槽，不强行套归一化公式；报告实际触发次数。

说明：这个参考依赖固定分组，是分析该分组压缩造成的差异，不是无类别的普通全像素 attention；不同预算展开的先验和组边界也不同，所以主要在同预算内比较。sanity：若每组 K_i=K_g，则分组注意力质量完全相同。若 V_i 也恒等于 V_g 且读出元数据相同，输出应对齐。一般情况下，即使组质量相同，逐组 Lorentz 重心再做外层重心也不等于对全部成员一次归一化，需单独记录该非结合性影响。

下游 readout 参考分两步：第一步只替换 attention/V 成员表达，`prototype_occupancy` 按组广播给成员，以隔离压缩差异；第二步若确有必要再改为逐像素 guide occupancy（另标不同参考），不要把 occupancy 的改变混入 K/V 压缩收益。

参考 B（条件性）：无类别、每真实位置一个 K/V 的全像素参考，可取消类别槽与先验或使用清楚定义的像素先验。它是另一种注意力机制，仅作容量与输出诊断，不当公平等价替代。资源有限时不做 B。

### 5.4 计算与数值实现

四级成员总数 N=5440；双类展开最多 10880 KV 成员位置，全部 Q 时 attention 元素约 5920 万/图/头（仅一个 FP32 矩阵约 226 MiB，实际中间量更多）。不得直接无约束分配完整 Q×KV 的多份矩阵。建议按 Q 分块（如 64–256 个查询，依据可用内存调整），必要时 KV 也分块，用稳定 streaming softmax。

```text
每个 Q chunk：
  running_max = -inf; running_den = 0; running_num = 0
  对每个 KV chunk：计算 logits，更新全局最大值
    旧 den/num 乘 exp(old_max-new_max)
    累加 exp(logits-new_max) 与其加权 V（欧氏）或 Lift(V)（Lorentz）
  输出 num/den；Lorentz 再做原模型的 Minkowski 归一化
  按组累积质量、必要时第二遍计算 entropy/JS
```

先用小张量 dense vs streaming FP32/FP64 对照，检查 finite、质量和、输出偏差、数值边界；确保真实模型 clamp 路径与参考一致。若高半径导致浮点抵消，记录 FP64 诊断与 FP32 实现差异，不能悄悄改变模型几何。只保存统计量和少量代表图，默认不保存完整 attention。

### 5.5 输出及预算决策

输出 `budget_metrics.csv`、`budget_per_image.csv`、`reference_fidelity.csv`、`efficiency.csv`：预算、实际槽数、有效槽数、每尺度 Q 数、全局 F1/P/R/IoU、FP/FN 分层、相对 BASE 与匹配展开参考的 retrieved/残差/logit 误差、耗时与内存。

比较 224→128→64→32 的压缩曲线，不强行要求单调（训练权重固定，压缩有可能正则化或失配）。若 B=32 在两库、两 seed 均表现可接受且效率收益明确，优先选择简单固定 32/64；若低预算明显损害小目标/边界或放大 FP，分析失效尺度与内容，而不是直接加回所有原型。若 full-reference 不提高 F1，不能说压缩无损，只能说当前冻结权重下该参考未形成任务上界。

## 6. S8b-final：自适应分区的最后一次验证（P1，设停止门）

### 6.1 先修复现有三个实质性问题

源文件 `tools/simulation/s8b_partition.py`：

1. `members_of` 使用 `manifold_pool` 的 `weights`，它是原固定区域内的归一化权重。移动区域边界后继续用该权重，会把原区域质量引入新分区。例如两个原区域的变化概率总质量不同，各自归一化后却都成为单位质量；这不等价于真实 guide 的逐像素 membership。必须从在线抓取的 raw p 重建，而不是从旧归一化权重猜原质量。
2. `total_cost` 在每次 `split_gain` 调用中，以当前 parent 或其 children 合计质量重新归一化。比较不同 parent 的收益时，分母随区域改变，大区域的总误差和小区域的局部平均误差失去可比性。必须预先计算每尺度全域固定的 class mass，用可加代价比较所有区域的收益。
3. `total_cost` 返回的是 E 最优中心的 SSE 与 H 最优中心的弦代价，报告却称最终中心一律 Lorentz。作为划分目标的最小代价本身可以成立，但不能把它解释成同一个真实原型的共同保真评价。划分目标与最终评价必须分开。

附加检查：`random_boxes` 遇到不可分裂区域会提前 break，可能实际槽数不足。只在可分裂叶子中抽样；所有臂覆盖全部像素、无重叠、无遗漏、严格达到同一预算。候选树应包含 FIX，不能使用与 FIX 不可比较的候选空间。当前 V5 的结论只限定在这一版空间 dyadic 贪心实现。

### 6.2 统一分配目标的数学定义

在某尺度 s 上，对空间区域 R 与类 c（0=变化证据，1=背景证据），设 m_i,c 为 raw guide membership，定义：

- M_R,c=Σ_{i∈R}m_i,c（区域类质量）；M_s,c=Σ_{i∈scale}m_i,c（固定全尺度类质量）。
- z_i 为 K 或 V 的真实 Lift 前空间坐标，x_i=Lift(z_i)=(sqrt(1+||z_i||²),z_i)。
- 质量为零的类别对分裂代价贡献为 0，原型输出的 fallback 另按 BASE 口径处理。

欧氏最小加权重构代价：

\[
J_E(R,c)=\sum_{i\in R}m_{i,c}\|z_i\|^2-\frac{\|\sum_{i\in R}m_{i,c}z_i\|^2}{M_{R,c}}.
\]

双曲弦代价（不是平方测地 Fréchet 目标）：

\[
S_{R,c}=\sum_{i\in R}m_{i,c}x_i,\quad a_{R,c}=\sqrt{-\langle S_{R,c},S_{R,c}\rangle_L},
\]

\[
J_H(R,c)=\min_{y\in\mathbb H^d}\sum_{i\in R}2m_{i,c}(\cosh d_H(x_i,y)-1)=2(a_{R,c}-M_{R,c}).
\]

最优中心为 `S/a`（Lorentz 归一化的加权和）。可用 `2*(a²-M²)/(a+M)` 计算小失真场景，FP64 诊断防止抵消。负的极小数值误差按明确容差处理；不能用大量 clamp 隐藏无效输入。

类平衡代价：

\[
J_G(R)=\sum_{c=0}^1\frac{J_G(R,c)}{\max(M_{s,c},\epsilon)},\quad G\in\{E,H\}.
\]

若尺度某类总质量近零，明确跳过该类或使用预先规定的稳定归一化；记录触发频率。整个尺度的分母固定，不能在每个 parent/child 内重新估计。分裂收益 `gain(R→R1,R2)=J(R)-J(R1)-J(R2)`，在同一目标下原则上非负（除有限精度误差）。这是本轮必须通过的数学 sanity。

### 6.3 公平的候选区域与预算

优先测试 B=32（每尺度 4 个区域、2 类原型），同时用 B=224 作为现有固定网格参考；需要时 B=128 只作预算敏感性，不扩展矩阵。所有候选均在同一尺度的真实 H×W 特征上进行：

- FIX：真实均匀网格；B=32 每尺度 2×2。
- ADA：从整尺度矩形开始，候选为合法水平/垂直中点二分；所有 E/H 共享候选树、最小边长、平局规则、槽数；预先固定每尺度预算。
- RAND：同候选树、同预算，从可分裂区域及方向中随机选择；仅 sanity/对照，不择 seed。
- 若修复后的 greedy 仍不如 FIX，不马上发明新规则。在 B=32 的小树上做一次精确动态规划对照（可作为实现检查和候选空间上限）：`D(R,k)=min_{split, j=1..k-1}[D(R1,j)+D(R2,k-j)]`，`D(R,1)=J(R)`。同候选树同固定全局分母；FIX 可由两层中点二分实现，因此 DP 的目标值不能高于 FIX（在相同目标与约束下）。DP 是诊断，不强求部署，不扩展到 224 的高成本组合。如果 DP 目标值仍高于 FIX，先查代价/候选树/预算实现，不称“自适应失败”。

### 6.4 实验臂与评价分层

第一层：真实特征表示保真。

| 臂 | 分区驱动 | 代价 | 最终 K/V 原型 |
|---|---|---|---|
| FIX | 固定 | 无 | Lorentz / Lorentz |
| RAND | 随机 | 无 | Lorentz / Lorentz |
| K-E | K 成员 | J_E | Lorentz / Lorentz |
| K-H | K 成员 | J_H | Lorentz / Lorentz |
| V-E | V 成员 | J_E | Lorentz / Lorentz |
| V-H | V 成员 | J_H | Lorentz / Lorentz |

固定分配之后，K/V 必须使用同一组区域、同一 raw p membership，分别构造自己的原型；不能 K 按一种分区、V 按另一种分区而仍假装槽索引一一对应。每臂在 K、V 两侧均评价实际输出中心的欧氏 SSE、平方测地、弦代价、方向余弦和原型质量，不再用各自最优中心的目标值冒充统一中心评价。单独报告被优化的 J_E/J_H 及其实际中心失真，明确哪一个是优化下界，哪一个是实际保真。

另做 guide-only 简单对照（条件性）：如果任一 ADA 有明显收益，比较同预算基于 raw p 空间变化/不确定性的简单分裂策略，确定复杂几何代价是否真的需要。不默认增加复杂分配器。

执行范围：先用两库 seed2334、预固定每库 16–32 张 val（含无变化与小目标）和所有尺度。修复后仍无实质收益就结束，不扩大；若 B=32 的真实表示保真出现明显、一致改善，再补 seed2335，并开展第二层。数据选择在前向前完成；所有方法用同一清单。

第二层（只有通过第一层才做）：真实下游任务。将分区接入当前 context，按 §5.2 统一重建 K/V、support、prototype_occupancy、scale bias，在线对照 FIX 与预先定义的有效候选。先 16 图 smoke，再固定 60 图配对诊断；若决定进入正式候选，补两 seed 完整 val。禁止使用 GT、错误标签或人为选择困难图区域直接生成分区。保持预算和 Q 数相同。

### 6.5 是否要做 K/V 联合失真？

仅在 K 驱动与 V 驱动都分别显示任务收益，且误差纠正方向互补时，允许增加一个联合代价验证。不同侧的原始 SSE/弦代价量纲不同，先用 train 上同预算 FIX 的全尺度目标统计量做固定归一化：

\[
J_{joint}(R)=\frac{J_K(R)}{\bar J_{K,FIX}+\epsilon}+\frac{J_V(R)}{\bar J_{V,FIX}+\epsilon}.
\]

其中分母是 train 固定参考（按尺度和代价类型对应），不得根据 val 结果选择权重。不默认扫大量系数，不叠加新门控、频域、曲率、OEM 等机制。如果某单侧已达到同等任务收益，保留更简单的单侧方案。

### 6.6 自适应路线停止标准

以下条件均为本任务书预设筛选原则，而非已有实验结果：

- 修复实现并通过 DP/固定分区 sanity 后，若 B=32 在真实特征上没有一致的实际中心保真优势，不再开展复杂自适应下游实验。
- 即使重构误差下降，若任务层没有改善全局 F1/FP/FN，或改善仅来自少数样本且伴随明显跨库劣化，不作为下一轮正式结构。
- 即使任务层有微小提升，如果需昂贵逐图 Python 循环、CPU/GPU 同步、动态 gather 或额外大张量，必须在效率可行性检查后才进入候选。仅降低参数数量不构成极轻量优势。
- 不把“该 dyadic 分区无收益”写成“所有自适应 token 压缩理论上无效”。本项目就此停止投入即可。

## 7. S13a-final：先验机制与伪变化传播（P0，与 S9a 共用前向）

### 7.1 已确认 bug 与真实接口

当前 ManifoldContext 的 support_head 权重和偏置为零初始化。confidence 分支：

```python
share = adaptive_avg_pool2d(sigmoid(support_head(x)), grid)
support = abs(2*share - 1).clamp_min(1e-6)
logits = distance_logits + support.log() + source_bias
```

初始化 share=0.5、abs 输入=0，PyTorch abs 在零点梯度为 0，clamp 输入严格低于下界也阻断梯度。即使上游任务损失对先验有梯度，这条路径仍然为零。V4 S13a-0 已复现零梯度，但使用了直接加 support 的简化路径，所以不同替代公式的梯度范数不能直接比较为真实模型结果。

名义 mass 在 ManifoldContext 中其实是独立 support_head 的 pooled sigmoid，而非父类的参与率/ESS 或 p 的真实质量。不得用 mass 这个历史名字代替数学定义。父类 class_support 的权重分配与最终 attention support 是不同对象。

### 7.2 S13a-0b：最小真实 log-prior 单元测试

用冻结模型同公式复制最小 support_head、实际尺度区域、distance_logits、source_bias 和有非平凡目标的注意力输出，比较下列情形。使用相同输入、相同损失、相同随机种子；对全部候选只取一次 log 或直接给 log prior，避免二次 log。

| 臂 | support 定义 | 初始化与作用 |
|---|---|---|
| OLD | abs(2*share−1).clamp_min(eps) | 零初始化；已知待复现失活 |
| SHARE | share.clamp_min(eps) | 零初始化；中性常数但有导数 |
| NONZERO-CONF | 原 confidence | 非零初始化；仅定位是否能启动梯度，不保证语义正确 |
| LOGSHARE（可选） | 稳定计算 log(平均 sigmoid) | 与 SHARE 同语义、log 接口显式；不把先 avg logits 再 log-sigmoid 当精确同式 |

对中性常数先验，softmax 输出应与 OFF 相同（仅数值容差）。OLD 的 support_head grad 应为零；SHARE 在非退化的构造任务上可有非零梯度。真实网络梯度需要考虑 gamma_context 零门控、aux loss 路径及 optimizer；不能要求所有内部参数第一步非零。若做真实数据 backward，使用独立进程、冻结训练环境、不 optimizer.step，不写回 checkpoint，报告实际任务梯度。对当前已训练 R_COMPACT/LEAN 若可用，直接读取 head 的权重/偏置范数、精确 support min/max/std、有效 logprior 范围、梯度；确认是否仍为常数，而非仅凭四舍五入日志。

注意：`logsigmoid(mean(logit))` 与 `log(mean(sigmoid(logit)))` 在非恒定区域一般不等。若尝试新语义，单独命名，不称 bug 的等价修复。任何修复候选只需证明接口、数值、梯度正确；不允许在本轮直接修改活动模型并宣布检测提升。

### 7.3 S13a-1：冻结先验独立反事实

真实 attention 的先验包含三部分：

\[
L_{q,g}=L_{dist,q,g}+\log s_g+b_{learned}(q,s(g))-\log N_{s(g)}.
\]

S9a 的 DISTONLY 同时去掉所有先验，不能解释哪一部分有效。基于同一 checkpoint、同一原型/温度/距离/聚合，补以下对照；与 S9a-final 共用 BASE 和样本。

| 臂 | 唯一改变 | 目的 |
|---|---|---|
| BASE | 无 | 基准 |
| SUPPORT-OFF | log s_g = 0，保留两种尺度偏置 | 独立 support 作用 |
| COUNT-OFF | 仅移除 −log N_s | 尺度计数校正作用 |
| SCALE-OFF | 仅移除学习尺度偏置 | 学习尺度选择作用 |
| GUIDE | 用原 guide 的区域类均值代替独立 support_head：s=(mean(p),mean(1−p)) | 简单、无新增参数的变化感知先验候选 |
| DISTONLY | 三项先验全关（复用 S9a） | 总体先验影响 |
| ORACLE（非必需） | 使用 GT 区域占比替换 support | 诊断可利用先验的可能空间；不是上界或可部署方案，不参与结构选择排序 |

GUIDE 的语义是 class fraction，不是 confidence。将 guide occupancy 与最终 logprior 区分。固定为单位强度，先观察真实 FP/FN；不进行 val 上的大规模 lambda 扫描。如果研究需要校准强度，只在固定 train/dev 子集上拟合，锁定后在 val 评价，并把它单独标为校准臂。

对 B=224 与 B=32 优先复核 SUPPORT-OFF/BASE，区分压缩效应与先验失配。如果已有真实 R_COMPACT/LEAN 可用，可对这些 checkpoint 独立复核 OFF/原 confidence；不要将不同 checkpoint 的变化归因于单一支持度。

### 7.4 伪变化诊断的具体判据

采用 §4.3 的固定分层与转移矩阵，对 BASE 的 FP/FN 分别记录：

- 支持度、计数偏置、学习尺度偏置各自的 logit 幅度和注意力质量变化。
- 哪些原型（来源尺度、区域、变化/背景槽）贡献了较高质量；是否指向 guide 高响应但 GT 无变化的位置。GT 只用于事后解释，不用于改前向。
- SUPPORT-OFF、COUNT-OFF、GUIDE 是否减少大面积误检，以及是否同步损害真正变化、小目标、边界；不仅看 F1，还要看 P/R 及错误尾部。
- NOCTX/UNIFORM 与先验替换的 FP 变化是否一致。如果 NOCTX 改善，但先验替换无改善，不能归咎 support；进一步检查 retrieved/discrepancy、gate、gamma_context 与 V 聚合。

若某一种简单先验在冻结模型中明显有益，可成为下一轮重新训练候选；若仅修复梯度但未观察到任务收益，保留为工程修复或删除冗余 head，不能作为主要科研创新。若所有先验替换效果均不稳定，不增加多分支先验，不再开展新一轮先验仿真。

## 8. 实验实现组织、数值检查与产物管理

### 8.1 建议新增脚本（名称可按项目惯例微调）

```text
tools/simulation/
  s9a_final.py             # 同图多臂在线反事实 + 正确 evaluator
  s9b_budget.py            # 同 checkpoint 重新分区、KV 预算、匹配全量参考
  s8b_partition_final.py   # raw membership + 可加分裂目标 + 统一实际中心评价
  s13_support_final.py     # log-prior 梯度测试与冻结先验替换
  finalize_summary.py     # 汇总整数计数、配对 bootstrap、按数据集/seed/预算报告
```

不要求为每项创建独立复杂框架：优先复用 V5 的 Recorder/Patcher，只改具体错误；若共享逻辑少，可合并为一个简单模块。旧 `s7c_capture.py`、`s8b_partition.py`、`s9a_counterfactual.py` 保留以便复现历史。不得修改冻结 Run10 runtime 或将新仿真工具与正式训练入口耦合。

### 8.2 必须执行的 sanity / smoke

| 风险 | 检查 | 验收 |
|---|---|---|
| 加载不一致 | strict load + manifest/架构/步数/选模核对 | 不缺键、不多键；不明来源停止该 checkpoint |
| 插桩改变模型 | 每 checkpoint ≥4 图，BASE vs 原 forward | 四级 logits、实际 aux、二值差；首级 max≤2e-4 且报其余级差；必要时逐项中间量 |
| 实际评价不一致 | 同 frozen evaluator 对比 BASE | 同样本相同混淆计数，阈值/shape 一致 |
| JS 计算错误 | 同分布、不同离散点、对称性 | 正确公式、有限、明确 log 底 |
| 预算与槽顺序错 | 每尺度实际原型数、类对及映射 | 严格预算，metadata 同步，无空缺/错位 |
| 池化与分区错误 | 224 重建、FIX 对照、区域覆盖 | BASE 对齐；每像素恰归一空间区域；共享 K/V 分配 |
| 权重质量错 | raw p 与 1−p、区域 mass、w | 每像素两类和为1；有效槽 Σw=1；空槽规则明确 |
| 分裂代价错 | 全局固定分母、parent−children、DP sanity | 可加、非负收益容差、FIX 可达 |
| 温度拟合错 | 人造 D_H²=aD_E²+b_q | 正确恢复 a、逐行偏移不影响 softmax；val 不参与拟合 |
| 展开参考错 | 组内 K/V 恒等、dense vs streaming | 分组质量、retrieved、readout 对齐；误差与精度明确 |
| 先验梯度错 | 真 log(support)、零点、实际任务梯度 | OLD 零梯度复现，候选 finite；不二次 log |
| 状态污染 | 反事实 restore + 重跑 BASE | 顺序不改变 BASE；异常时 try/finally 恢复；不写 checkpoint |

注意：当前部署折叠验证的首级 2e-4 只是已有检查门槛，不代表所有新中间张量都允许同样误差。反事实 BASE 理应近似或完全等价，实际误差异常需追查。不能用“没看到 NaN”代替任务一致性。

### 8.3 结果结构（建议）

```text
docs/simulation/hyperbolic_v6/
  README.md                       # 本轮已完成/未完成、复现入口、真实样本量
  CORRECTIONS_FINAL.md            # V5 错误、修改位置、验收、撤回结论
  S9A_FINAL_REPORT.md              # 真实任务反事实
  S9B_BUDGET_REPORT.md             # 预算与全量参考
  S8B_FINAL_REPORT.md              # 自适应最后验证/终止条件
  S13_FINAL_REPORT.md              # 先验与伪变化
  FINAL_DECISION.md                # 最终研究方向与正式训练建议
  results/
    metrics.csv                    # arm/dataset/seed/budget/split/coverage + 指标与计数
    paired_delta.csv               # 配对全局差、CI、样本数量、统计单位
    budget_curve.csv
    partition_summary.csv
    support_summary.csv
    efficiency.csv
    sample_manifest_summary.md     # 清单位置、选样协议、数量、实际分层
```

服务器逐图 CSV、完整样本清单、温度拟合参数、诊断 tensor/图像放该轮 `analysis/simulation` 子目录。正式 Git 只提交项目允许的源码、文档、摘要表和规定快照；不要把含大张量、权重或数据的输出目录提交。旧报告不改历史数值，只增加明确的后续勘误及状态链接；README 的最新结论与文件实际完成状态同步。

### 8.4 效率检查（候选通过后才做）

- 当前 Run10 检索部署参数约 2.043M。无新增学习参数的自适应划分仍可能更慢；FLOPs 统计若漏掉 acosh、sqrt、log、softmax、gather 等算子必须注明。
- 同设备、256×256 双时相输入、batch=1 和实际需求 batch，FP32 与计划部署精度分开。eval + inference_mode；GPU 同步或 CUDA events，预热后统计中位、P95、均值及峰值显存，说明迭代次数（建议预热50、测量200次，资源紧张时写明实际）。用同一折叠部署图和相同输入，不把整个 Python 诊断流程的计时当模型延迟。
- 若目标 GPU 正在训练，不抢占；本轮先记录 CPU 反事实代价与理论 attention 元素数，GPU 正式效率等资源允许或获得明确授权再测。缺失真实效率就写“效率证据待补”。
- 特别比较 224/32 固定网格、候选欧氏/双曲几何、候选 ADA。不要只比较参数或 THOP 数字就宣称极轻量。

## 9. 最终研究决策：停止条件与正式训练入口

### 9.1 本轮不再研究的内容

| 方向 | 处理 |
|---|---|
| 径向语义/OEM/重锚/扩半径 | 结束主动探索；历史结果保留，不继续复修全部合成实验 |
| 可学习曲率/流形卷积 | 不启动 |
| C2c/C3b 等历史抽象仿真 | 只做必要勘误，不扩展 sweep |
| 非矩形动态聚类/复杂 token 路由 | 本轮不新增；除非 S8b-final 已有任务与效率证据 |
| 复杂联合 K/V 分区 | 条件性，只在独立侧互补且部署可行时做一个联合候选 |

### 9.2 关键问题—证据—行动表

| 结果模式（待验证） | 允许得到的结论 | 下一步 |
|---|---|---|
| NOCTX/UNIFORM 在 SYSU 全量 val 仍改善，LEVIR 依赖检索 | 当前上下文在不同库/样本具有不同效果 | 优先可靠检索与伪变化抑制，不把 HRA 有无作普适断言 |
| NOCTX 在两库都劣化、DECAL 接近 BASE | 上下文机制重要，但距离几何未显示独立优势 | 下一轮用简洁欧氏检索与原双曲检索公平重训；不强行主张双曲创新 |
| BASE 对 DECAL 有一致优势，CI 与误差诊断支持 | 真实权重下距离形式可能有额外贡献 | 保留双曲距离作为正式待验证因素 |
| AGG 明显劣化但 train 幅度校准后接近 BASE | 原冻结读出可能存在分布失配 | 不把冻结差异直接归因于几何；训练后再验证聚合 |
| Lorentz V 聚合在匹配对照中仍表现更好 | V 聚合是更合理的候选几何作用点 | 保留聚合为独立训练对照，不再优化半径 |
| 固定 32/64 的性能接近 224，实际速度收益明确 | 更低预算可作为结构候选 | 优先固定、简单压缩，不再引入自适应 |
| 32 退化、224 表现更好，展开参考定位到特定尺度/侧 | 当前预算压缩存在任务损失 | 优先最简单的预算分配或已验证的内容改进，不直接堆新模块 |
| S8b-final 通过保真和任务层且效率可行 | 自适应分区值得正式验证 | 选一个最简单候选，对照固定等预算 |
| S8b-final 未通过 | 当前分区路线无继续投入理由 | 终止自适应分区，采用固定网格 |
| SUPPORT-OFF/GUIDE 明显改善误检且未明显增加漏检 | 先验可能参与伪变化放大 | 将简单先验作为待重训候选；修复失活，不包装成创新 |
| 先验均无稳定任务效果 | 冗余或未充分利用 | 优先精简，或保留最简单原实现；不继续先验结构搜索 |

### 9.3 筛选阈值及不确定性

本轮以实际验证指标、配对 CI、两 seed 符号一致性、P/R 变化、困难样本及效率共同判断。历史 Run10 配置的 +0.59 pp 与 −0.36 pp 是该轮训练对照的经验门槛，不是本轮冻结反事实的统计显著性或通用非劣效界值。可将其作为项目历史尺度参考，但不直接用它们宣布几何等价。若需要严格非劣效结论，须事先设定实际容忍区间、计算配对 CI，且在独立的正式重训评价中验证。

建议在开始最终实验前记录一个实际可接受的 F1 退化量（若选择沿用历史 −0.36 pp，应注明仅为筛选阈值）及最小效率收益要求；未获得用户对正式模型性能/速度取舍的确认时，不替用户设定最终部署接受门槛。微小正向点估计、CI 包含零、单库正单库负均只能称未决或候选；不能称稳定提升。没有足够资源完成全量验证时，不宣称跨库普适结论。

### 9.4 正式训练建议（本轮只产出方案，未授权不启动）

收尾后最多提出一个主要结构候选与必要独立对照，不再同时设计多种几何模块。根据实测证据从以下矩阵择必要臂，而非整表全跑：

- 共同 CTRL：同训练协议、同 TAR/编码器/解码器，不含待验证上下文模块（现有 D_CG 可作历史参考；新轮仍需同轮 CTRL）。
- FIX-BASE：现有变化感知固定 KV 与原几何实现，选已验证预算。
- FIX-E：同预算、同权重分配、同参数量的匹配欧氏方案，训练中温度可学习策略一致，初始化或标定策略预先规定。
- CANDIDATE：仅替换已被收尾实验证据支持的单个环节（可靠检索/聚合、低预算分配，或极简 support）。若自适应未通过，禁止把 ADA 加回；若支持度无益，禁止加复杂先验。
- 最必要的单因素消融：只有主候选表现出收益才安排额外组合，保持因果归因清晰。若主候选是欧氏精简而双曲没有收益，论文贡献应回到变化感知压缩机制、可靠性和效率，而非强行寻找非欧几何卖点。

新一轮从共同预训练骨干初始化、统一数据协议和训练步数；不使用反事实探针或 val 诊断权重继续训练充当公平对照。正式使用独立 val 选模、确定结构后在 test 评价，四库完整报告 Recall/Precision/OA/F1/IoU/Kappa 与参数、计算、实测延迟/显存；正式指标只取同一次 `train_log.txt` 最后完整 TEST 区块。多 seed 证据不足时不宣称稳定或 SOTA。此处是后续计划，不是训练授权。

## 10. 最终执行顺序与交付验收清单

按以下顺序执行，资源不足时优先保证主问题，不以补齐大量历史仿真为目标。

| 阶段 | 必做内容 | 退出条件 |
|---|---|---|
| P0-0 | 冻结来源核对、评价/JS/温度修复、各 checkpoint BASE smoke | 正确汇总、公式 sanity、BASE 对齐 |
| P0-1 | S9a-final | 两库两 seed 主反事实的完整 val；其他臂实际覆盖明确 |
| P0-2 | S13a-0b/1（与 P0-1 共享） | logprior 梯度复现与独立先验贡献；伪变化诊断 |
| P0-3 | S9b 固定预算 | 224/32 主对照与曲线；少量组质量匹配展开参考，记录数值/资源限制 |
| P1 | S8b-final | 修复权重、全域质量分母、实际中心；B=32 最终判定；无证据立即停止 |
| P2 | 汇总与候选效率检查 | 一份明确的 FINAL_DECISION，列停止路线和待授权的最小训练矩阵 |

实际可先对 S8b 做低成本修正与 sanity，但不因它延迟 P0 真实任务证据。全量参考或所有预算受算力限制时，明确未做项目；优先完成同一 checkpoint 的 224/32 真实预测，不用合成结果替代。不得一轮又一轮追加半径研究。

最终报告必须逐一回答：

- [ ] V5 的全局 F1 重算是否复现？全验证集反事实是否支持旧 8 图观察？
- [ ] 真实上下文在哪个数据集、哪些图像/像素帮助或损害检测？有无可确认的伪变化传播？
- [ ] 在相同 checkpoint、相同预算下，K 池化、V 池化、距离和 V 聚合各自的贡献是什么？温度标定欧氏对照是否足够强？
- [ ] 224/128/64/32 的任务与效率曲线是什么？低预算损失主要出现在哪一尺度或环节？
- [ ] 组质量匹配展开与压缩参考的注意力、V、残差和实际预测关系如何？
- [ ] 修复后的 ADA 是否在真实任务上优于固定网格？若否，是否已明确终止？
- [ ] Confidence 梯度问题是否通过真实路径复现？support、计数偏置和学习尺度偏置的独立效果是什么？
- [ ] 最终保留哪些机制、删除或暂停哪些机制？是否有一个足够简单、有真实任务依据、符合极轻量目标的待训练候选？
- [ ] 哪些是直接事实、哪些是证据支持的推断、哪些仍是待验证假设、哪些因资源或实现缺失而未完成？

**总原则：本轮的成功标准是做出可信的结构选择，而不是所有仿真实验都得到正向结果。负结果足以排除低价值方向时，同样是有效科研产出。**

## 11. 源码与实验依据（固定版本）

以下链接固定到审查提交 `487dbe94c3f395f339178ba730ef9808bc3ead0c`，避免后续 main 更新导致证据错配。

- [V5 实验目录](https://github.com/YuqiWang-code/CASA-CD/tree/487dbe94c3f395f339178ba730ef9808bc3ead0c/docs/simulation/hyperbolic_v5)
- [V5 修正报告](https://github.com/YuqiWang-code/CASA-CD/blob/487dbe94c3f395f339178ba730ef9808bc3ead0c/docs/simulation/hyperbolic_v5/CORRECTIONS_V5.md)
- [S7c 报告](https://github.com/YuqiWang-code/CASA-CD/blob/487dbe94c3f395f339178ba730ef9808bc3ead0c/docs/simulation/hyperbolic_v5/S7C_REPORT.md)；[采集脚本](https://github.com/YuqiWang-code/CASA-CD/blob/487dbe94c3f395f339178ba730ef9808bc3ead0c/tools/simulation/s7c_capture.py)；[配对 CI](https://github.com/YuqiWang-code/CASA-CD/blob/487dbe94c3f395f339178ba730ef9808bc3ead0c/docs/simulation/hyperbolic_v5/results/s7c_paired.csv)
- [冻结运行来源清单](https://github.com/YuqiWang-code/CASA-CD/blob/487dbe94c3f395f339178ba730ef9808bc3ead0c/docs/simulation/hyperbolic_v5/results/runtime_inventory.md)；[parity 实际范围](https://github.com/YuqiWang-code/CASA-CD/blob/487dbe94c3f395f339178ba730ef9808bc3ead0c/docs/simulation/hyperbolic_v5/results/s7c_parity_note.md)
- [S9a 报告](https://github.com/YuqiWang-code/CASA-CD/blob/487dbe94c3f395f339178ba730ef9808bc3ead0c/docs/simulation/hyperbolic_v5/S9A_REPORT.md)；[S9a 源码](https://github.com/YuqiWang-code/CASA-CD/blob/487dbe94c3f395f339178ba730ef9808bc3ead0c/tools/simulation/s9a_counterfactual.py)
- S9a 逐图原始 CSV：[SYSU seed2334](https://github.com/YuqiWang-code/CASA-CD/blob/487dbe94c3f395f339178ba730ef9808bc3ead0c/docs/simulation/hyperbolic_v5/results/R_FULL-2334_SYSU-CD-256__s9a_arms.csv)、[SYSU seed2335](https://github.com/YuqiWang-code/CASA-CD/blob/487dbe94c3f395f339178ba730ef9808bc3ead0c/docs/simulation/hyperbolic_v5/results/R_FULL-2335_SYSU-CD-256__s9a_arms.csv)、[LEVIR seed2334](https://github.com/YuqiWang-code/CASA-CD/blob/487dbe94c3f395f339178ba730ef9808bc3ead0c/docs/simulation/hyperbolic_v5/results/R_FULL-2334_LEVIR-CD-256__s9a_arms.csv)、[LEVIR seed2335](https://github.com/YuqiWang-code/CASA-CD/blob/487dbe94c3f395f339178ba730ef9808bc3ead0c/docs/simulation/hyperbolic_v5/results/R_FULL-2335_LEVIR-CD-256__s9a_arms.csv)
- [S8b 报告](https://github.com/YuqiWang-code/CASA-CD/blob/487dbe94c3f395f339178ba730ef9808bc3ead0c/docs/simulation/hyperbolic_v5/S8B_REPORT.md)；[S8b 分区源码](https://github.com/YuqiWang-code/CASA-CD/blob/487dbe94c3f395f339178ba730ef9808bc3ead0c/tools/simulation/s8b_partition.py)
- [V4 S13a 梯度脚本](https://github.com/YuqiWang-code/CASA-CD/blob/487dbe94c3f395f339178ba730ef9808bc3ead0c/tools/simulation/s13_support.py)；[S13a 原始日志](https://github.com/YuqiWang-code/CASA-CD/blob/487dbe94c3f395f339178ba730ef9808bc3ead0c/docs/simulation/hyperbolic_v4/results/log_s13a.txt)
- [HyperbolicContext](https://github.com/YuqiWang-code/CASA-CD/blob/487dbe94c3f395f339178ba730ef9808bc3ead0c/models/model/layers/hyperbolic_context.py)；[ManifoldContext](https://github.com/YuqiWang-code/CASA-CD/blob/487dbe94c3f395f339178ba730ef9808bc3ead0c/models/model/layers/manifold_context.py)；[class_pooling](https://github.com/YuqiWang-code/CASA-CD/blob/487dbe94c3f395f339178ba730ef9808bc3ead0c/models/model/layers/class_pooling.py)；[pyramid_context](https://github.com/YuqiWang-code/CASA-CD/blob/487dbe94c3f395f339178ba730ef9808bc3ead0c/models/model/layers/pyramid_context.py)
- [Run10 配置](https://github.com/YuqiWang-code/CASA-CD/blob/487dbe94c3f395f339178ba730ef9808bc3ead0c/train_scripts/CASA-MinorGoal/Run10/config.py)

### 12. 审查范围及方案说明

本文根据已经读取的 GitHub V5 报告、源码、四套逐图 S9a CSV，以及此前 V4 任务书编制。§1.4 是对已有 CSV 的重新汇总，不是新模型推理。本文未直接访问 RSML-3 上的冻结 runtime、原始张量或 checkpoint，未重新运行仿真、修改仓库或启动训练。新增 64 原型网格、展开参考、分层标准、采样数量、候选实验名、DP sanity 和停止门属于本次设计建议，需在执行前结合真实源码、数据和资源确认；不代表已经实现或得到收益。未完成项须如实保留，不用 V5 的局部证据替代正式实验。

**执行完本任务书，即进入结构决策阶段。没有新的任务级证据时，不再开展 V7、V8 式重复仿真修补。**
