# CASA-CD 仿真封存、Run7/Run10 结构选型与正式训练执行方案

- 编制日期：2026-11-27
- 审查基准：GitHub `YuqiWang-code/CASA-CD`，main@`ff11d2a500d598a9397d57f06db7d5c01635271d`
- 适用主线：**CASA-MinorGoal**，不是早期 CASA/Run7，也不是 CASA-Pyramid/Run7 或 CASA-Pyramid/Run10。
- 文档性质：科研决策及可执行任务书。尚未授权启动新一轮正式训练；本次只制定方案，不修改仓库、不访问服务器、不执行实验。

## 0. 结论先行：下一阶段到底采用什么结构

| 部分 | 建议 | 理由与边界 |
|---|---|---|
| 仿真 | 结束 V1–V6 主体研究，仅纠错、补测预算、封存 | 已不需要新的数学合成实验；不再开启 V7 探索轮次 |
| 骨干 | 沿用 MinorGoal Run10 的共享原生 MobileNetV2 | 现有四尺度及真实 checkpoint 与其一致；不重新引入 HFEA、VMamba 等其他版本模块 |
| DCR | **暂定 Run10 DCR + FineRefine**，深监督权重沿用 Run10 | 维持本轮共同底座，避免 HRA 与解码器同时变化；不是已证明 Run10 DCR 优于 Run7 |
| TAR | **工程默认先保留 Run10 竞争式 CG-TAR；Run7 加法式 CG-TAR 作为必须保留的同底座候选** | Run7 有正向历史证据，Run10 有真实特征诊断但公开正式成绩缺失。最终由同 Run10 底座的 val 配对选型决定，不凭版本号确定 |
| HRA | **在 Run10 ManifoldContext 上做最小、可归因的精简改造，不推倒重来** | 保留 Q=融合特征、KV=差分证据、guide、完整 Q、类条件压缩和残差回写；预算、几何、先验分别验证 |
| 普通欧氏模块 | 建立与双曲 HRA 数据流、参数、训练损失一致的 E-HRA | 不直接拿旧 EuclideanContext 或 MatchedEuclideanContext 当完整欧氏孪生：它们的输入/回写等可能不同 |
| 双曲模块 | H-HRA 保留为独立研究候选；V 聚合为单独消融 | 当前没有普适双曲优势证据，不能预设一定保留双曲作为论文主贡献 |
| 预算 | 32 KV 为优先训练档；224 为历史参照；20/8 仅通过收尾验证后决定是否训练 | V6 的低预算证据很强，但尚无完整验证集及部署效率结论 |
| 自适应分区 | 封存已通过的保真结果，暂不并入主网络 | 若低预算出现可靠任务损失且固定预算自适应能够挽回，才允许一次有明确目标的验证 |

**下一阶段研究问题：极低原型预算下的变化感知非对称上下文建模，是否能够在控制实际部署开销的前提下，为二值变化检测带来可重复的精度收益？双曲几何能否提供独立、可归因的额外收益？**

不再以“证明双曲一定有效”为目标。若双曲没有增益，保留严谨的负结果，普通欧氏方案仍可独立推进；若普通压缩也没有对无检索基线的收益，则停止把该结构包装成创新，重新评估问题而不是添加更多组件。

---

## 1. 现有证据、版本身份和缺失信息

### 1.1 Run7（MinorGoal）的历史证据

来源：`docs/temporary/models_and_metrics_CASA-MinorGoal_Run7/RESULTS.md`、Run7 config、该轮 TXT 指标快照。协议 `casa_minor_run7_manifold_pooling_v1`，seed 2334，val 选模、固定 0.5 阈值。以下为仓库已收集的历史 TEST 汇总，尚未独立重开服务器原始 `train_log.txt`；正式报告仍须核对最后一个完整 TEST 区块。

| arm | TAR | HRA | SYSU F1 (%) | LEVIR F1 (%) | train/deploy (M) |
|---|---|---|---:|---:|---:|
| CTRL | reparam | 无 | 81.392 | 90.885 | 2.0471/1.9358 |
| TAR_ONLY | Run7 cg | 无 | 81.995 | 91.095 | 2.0935/2.0438 |
| HRA_ONLY | diff | manifold、Lorentz pool | 82.533 | 90.851 | 1.9618/1.9234 |
| TAR_HRA | Run7 cg | manifold、Lorentz pool | 83.016 | 90.713 | 2.1113/2.0617 |

- TAR_ONLY − CTRL：SYSU +0.603 pp、LEVIR +0.210 pp（原汇总记 +0.209，舍入差）；单 seed 证据，值得保留候选。
- TAR_HRA − TAR_ONLY：SYSU +1.021 pp、LEVIR −0.382 pp。在同一个 cg 桥接上添加整套 HRA 的历史结果存在跨库差异。
- 特别注意：HRA_ONLY 用 `diff`，CTRL 用 `reparam`。因此这不是严格的 TAR×HRA 正交 2×2，不能把 HRA_ONLY−CTRL 完全归因给 HRA，也不能从四个数直接断言两模块存在特定大小的交互效应。
- Run7 补跑（协议名 `casa_minor_run8_pooling_axis_v1`）固定 cg/manifold/Lorentz aggregation，SYSU 单 seed：POOL_EUCLID 83.212，POOL_LORENTZ 82.824（−0.388 pp，原汇总 −0.387）；没有证据支持将成员池化搬到流形上一定更好。该补跑不能与不同协议的历史绝对值直接比较。

### 1.2 Run10（MinorGoal）的结构与状态

来源：`train_scripts/CASA-MinorGoal/Run10/config.py`、`docs/temporary/models_and_metrics_CASA-MinorGoal_Run10/README.md`、`.codex/STATE.md`、V5 `runtime_inventory.md`、V6 报告。Run10 协议名 `casa_minor_run10_lean_v1`，pipeline manifest protocol 是 `casa_pyramid_40k_testselect_heads_detail_v12r3`，两字段不同并非冲突。

| arm | TAR | 查询尺度 | KV 位置数 | 支持度 |
|---|---|---|---:|---|
| D_CTRL | reparam | 无 | 0 | 无检索 |
| D_CG | Run10 cg | 无 | 0 | 无检索 |
| R_FULL | Run10 cg | 0,1,2,3 | 224 | learned share（历史名 mass） |
| R_RES | Run10 cg | 2,3 | 224 | learned share |
| R_COMPACT | Run10 cg | 0,1,2,3 | 32 | confidence（已证实失活） |
| R_LEAN | Run10 cg | 2,3 | 32 | confidence（已证实失活） |

两库两 seed，共计划 24 项；本次 GitHub 核查发现 Run10 TXT 的指标段仍为占位符，仓库 `docs/experiment_metrics.xlsx` 主表未找到 CASA-MinorGoal/Run10 行；`.codex/STATE.md` 只记载 Run10 起跑。V6 报告证明四个 R_FULL best checkpoint 可用于冻结反事实；另有 SYSU 的部分 compact/lean checkpoint，但不能据此推断整个训练队列状态或正式 TEST 指标。

**第一项实际操作**：从服务器查队列、各臂运行状态和最后完整 TEST 区块，核对冻结 `source_code.tar.gz`、manifest、训练步数、val 选模、seed、参数与折叠验证，使用 Run10 原 collector 汇表。不要从 V6 子集 F1、best 文件名或验证日志填正式指标。不存在的结果保留空白，未授权不得补启、重启或覆盖活动训练。

历史 `.codex/STATE.md` 记录参数（训练/部署）：D_CTRL 2,042,324/1,933,891；D_CG 2,072,276/2,025,539；检索臂 2,090,099/2,043,362。属于该轮预检/结构记录，最终以实际已部署模型和正式日志为准。预算改动本身不改变投影参数数目。

### 1.3 版本不能直接拼装的原因

- Run7 DCR 的主预测来自 64²；Run10 增加 stem 融合 FineRefine 后在 128² 做细化，再插值到 256²，深监督也改了。因此跨轮 F1 不能用来判定 TAR 优劣。
- Run7 与 Run10 的 cg 都返回融合特征和差分，但门控公式、局部对比核、归一化及训练初始行为不同，Q 的分布也会变化。不能拿 Run7 TAR 权重接 Run10 HRA 后当正式结果。
- 本主线为原生 MobileNetV2 `(24,32,96,320)` 四尺度，TAR 映射至 64 通道；stem 两时相各16通道拼接为32通道。不要将早期 CASA-STRNet 的 HFEA 或庞加莱 Exp/Log/Möbius 模块误写成当前 Lorentz 实现。

### 1.4 V6 的可信收尾结论

V6 以 R_FULL-2334/2335 × SYSU/LEVIR 四 checkpoint 评价，S9a/S9b 分别每 checkpoint 36/48 张 val（不是完整验证集），不涉及 test。

| 冻结反事实 | SYSU 2334 | SYSU 2335 | LEVIR 2334 | LEVIR 2335 |
|---|---:|---:|---:|---:|
| BASE F1 (%) | 79.6367 | 77.5956 | 92.1137 | 91.8726 |
| NOCTX ΔF1 (pp) | −9.952 | −1.541 | −4.165 | −16.424 |
| KE Δ | +0.123 | −0.002 | +0.027 | +0.007 |
| VE Δ | −0.062 | +0.081 | −0.102 | −0.048 |
| KVE Δ | +0.184 | +0.141 | −0.081 | −0.046 |
| DE Δ | +0.078 | +0.115 | +0.015 | −0.002 |
| DECAL Δ | +0.152 | +0.113 | −0.029 | −0.005 |
| AGG Δ | +1.542 | +0.955 | −1.068 | −0.891 |
| COUNT-OFF Δ | +0.287 | +0.052 | −0.014 | −0.008 |

数字按 `table_metrics.csv` 的全局 F1 减 BASE 重新计算，单位 pp；不是 bootstrap 均值。NOCTX 显示当前冻结模型依赖上下文回写，不等价于重训后 HRA 的独立提升。AGG 跨库符号相反，SYSU 的配对 CI 包含 0，LEVIR 的 CI 不含 0（图像级 bootstrap，场景相关性仍待处理）。DE/DECAL 及 K/V pool 变动很小，但不能作统计等效或训练无收益的最终证明。

预算曲线（两 seed 均值，%）：

| KV | 网格 | SYSU F1 | LEVIR F1 |
|---:|---|---:|---:|
| 224 | 8/4/4/4 | 78.6162 | 91.9932 |
| 128 | 4/4/4/4 | 78.5856 | 92.0100 |
| 56 | 4/2/2/2 | 78.5662 | 92.0399 |
| 32 | 2/2/2/2 | 78.6081 | 92.0419 |

224→32 差值分别约 −0.0081/+0.0487 pp。源表 `b64` 只是历史名称，实际为 56 个 KV。S8b-final 报 K_SSE 约 −7.4%、V_SSE 约 −9.1%（自适应相对 FIX、不同最优臂），表示保真有改进、下游尚未证实；S13 真实 compact/lean 的 support_head 为零，且 OLD 的 log-prior 梯度为零。S7c 半径探针增量极小、无跨库一致性。以上均是研究方向筛选证据，不是最终四库检测成绩。

---

## 2. 阶段一：仅纠错，不再开启 V7 探索轮

新建收尾子目录建议 `docs/simulation/hyperbolic_v6/final_addendum/` 和 `outputs/.../Run10/analysis/simulation/FinalClosure/`。保留旧脚本、旧 CSV 与 V1–V6 历史报告，修正版标记来源；在副本上改，不覆盖训练冻结 runtime。仅运行影响决策的补测。

### 2.1 修正尺度先验消融（必须重测）

`tools/simulation/s9a_final.py::Patcher.make_logits` 的 SCALE-OFF 当前 `bias - source_bias(zeros,...)` 实际得到 `b_s`，和 COUNT-OFF 完全一样。明确实现三个独立项：

```python
# q: query scale; s: source scale; Ns = number of KV slots in source scale
learned = repeat_by_scale(ctx.scale_bias[:, q, :], counts)
count = repeat_by_scale(-log_counts, counts)
log_support = support.clamp_min(1e-6).log()[:, None, None, :]
# repeat_by_scale 的输出形状须与 (B, heads, Nq, M) 广播一致，沿原 tensor device/dtype
L_base = distance_logits + log_support + learned + count
L_count_off = distance_logits + log_support + learned
L_scale_off = distance_logits + log_support + count
L_support_off = distance_logits + learned + count
L_distonly = distance_logits
```

实际实现复用 `source_bias` 也可：SCALE-OFF 直接 `base + log_support + source_bias(torch.zeros_like(ctx.scale_bias), q, counts)`。先构造三尺度不同 token 数和非零 bias 的单元测试，逐项比较与预期，保证不是仅在零初始化下相等；同一 source 内常数只影响跨尺度质量。

### 2.2 修正 GUIDE 顺序（必须重测）

现有 GUIDE 将全部变化槽放前、全部背景槽放后，与模型 `[r0-change,r0-bg,r1-change,r1-bg,...]` 不匹配。改为：

```python
p = F.adaptive_avg_pool2d(ctx.guide(x).sigmoid(), grid).flatten(1)
share = torch.stack((p, 1 - p), dim=-1).flatten(1)
```

尺度顺序 0→3，拼接后的 M 与 K/V、prototype_occupancy 一致。用 p=[.1,.9] 验证顺序 [.1,.9,.9,.1]（不要仅测全 .5）。报告中的 GUIDE 负结果必须在修正前标为无效。

### 2.3 修正 UNIFORM、样本、记录和复现守卫

- UNIFORM 的实际含义是全部 logits=0（同时移除距离及所有先验），不是只去距离；PRIORONLY 才是只去距离。UNIFORM 也调用统一 attention 记录函数，不再通过不记录的 lambda；JS 与 BASE 同图同尺度比较，使用自然对数的 sqrt(JS)，上界 sqrt(log 2)，不是百分比。
- `finalize_summary.py` 分开记录 `delta_point = F1(arm) - F1(base)` 与 `bootstrap_mean_delta` 和 CI；所有 seed 顺序固定 2334/2335。用完整文件名一一配对，assert 无重复、两臂样本集合一致、每图四项混淆计数和为 65536、GT 正像素数在各臂一致；不默默取交集。
- 原报告把 LEVIR 两 seed 的 NOCTX 值对调，且把 COUNT-OFF/SCALE-OFF +0.29 pp 写成两个 seed 都显著；按 §1.4 更正。COUNT-OFF seed2335 CI 包含零；SCALE-OFF 的证据作废直至重测。不得把每槽 `log support` 当成跨所有槽相同的常数，也不得声称已被温度或 bias 完全吸收。
- V6 S8b 的四个原始 CSV 数据行数 480/360/480/360（四尺度×10臂），SYSU 每 checkpoint 9 张、LEVIR 12 张；修正报告实际分母。DP 仅是候选树与指定目标下的最优值，不是所有空间划分的上界；贪心允许比候选集内 FIX 差。目标用类均衡整尺度分母，实际中心评估用质量加权，两者分别说明，不能混为同一指标。报告的聚合权重（每图/每尺度/每 checkpoint/每库）明确，按现存 CSV 复算，优先逐 checkpoint 展示，不额外扩大 S8b。
- 禁止向数据集根目录共用 `_s9afinal_list.txt`、`_s8bfinal_list.txt`；在每个输出 job 专属目录生成不可变清单，防止不同 checkpoint/预算的并发覆盖。使用独立 args 和输出路径，不用当前工作源码覆盖历史 runtime。
- 校准 `a` 只用 train，保留实际拟合 query 数和 logit 对数量（不是统称像素数）；无校准文件、非正数或非有限值时直接失败，不默默用 a=1。需要严谨时用 float64 距离重算；本轮无需再做新的 MATLAB C2c。
- parity：每 checkpoint 至少4张；BASE 与冻结 evaluator 首级 logit 最大绝对差≤2e-4、预测翻转为0，记录真实比较项。若声明四级/aux/KV 一致，就实际比较；否则只声明首级。替换臂在 `try/finally` 恢复 patch，执行前后 BASE 一致。原 V6 已用拆分 forward 对首级做 smoke，不能称已比较全部四级输出。
- S13 单元测试中 LOGSHARE 代码实际上 `logsigmoid(share)`（share 是 sigmoid 后平均，零点是 .5），并非 `logsigmoid(pooled_logits)`；随机 base 也非各臂完全共享。若引用梯度大小须修复共享输入和同一个 base，按真实 per-cell 布局运行 `log(mean(sigmoid(logit)))` 与 `logsigmoid(mean(logit))` 两个不同定义；不要额外取 log。OLD 严格零梯度的事实仍成立，不必再开展候选先验搜索。

**重测最小集**：四个 R_FULL，V6 原清单上的 BASE、SCALE-OFF、GUIDE、UNIFORM（如日志缺失也复查 COUNT-OFF、SUPPORT-OFF）。只纠正这些臂；旧有效算子结果保留。若确认原清单被并发覆盖，则该批受影响臂全部重新评价一次；不扩展探索因素。报告中附修复前后表。

---

## 3. 阶段二：最后一项实质性仿真——全 val 低预算验证

### 3.1 实验目的及固定设置

验证 224→32 是否在**完整验证集**仍保持效果，并观察继续降到 20/8 是否出现任务瓶颈。对四个现有 R_FULL checkpoint（两个库、两个 seed）仅改变网格和对应 counts，严格加载历史源码、固定其它权重/分支/温度/阈值，四个尺度的 Q 全保留。不更改 support 算法；网格改变时 support、occupancy、原型按新网格重新计算，`−log N_s` 随实际槽数更新，学习的 bias 原样保留。说明这是一条冻结权重预算反事实而非独立训练曲线。

| arm | 每尺度网格边长 | 每尺度 KV | 总 KV | 总查询数 | 注意力元素（单图单头） |
|---|---|---|---:|---:|---:|
| B224 | (8,4,4,4) | 128/32/32/32 | 224 | 5440 | 1,218,560 |
| B32 | (2,2,2,2) | 8/8/8/8 | 32 | 5440 | 174,080 |
| B20 | (2,2,1,1) | 8/8/2/2 | 20 | 5440 | 108,800 |
| B8 | (1,1,1,1) | 2/2/2/2 | 8 | 5440 | 43,520 |

B20 不是 B16；B56 不再重跑（已有子集）。若最终要比较 B16，可预定义矩形网格总8个区域，但这需要改变现有方形网格 API，不属于收尾必做。不要事后根据不同库选不同网格再报告统一模型。

### 3.2 数据、指标和统计

1. 重新使用完整 `list/val.txt`，确定性评估预处理同冻结 trainer；不筛除纯背景或困难样本，不使用 test。清单按 filename 唯一固定，保存场景分组依据；如不能恢复切片原场景，说明图像级 CI 的相关性局限。
2. evaluator 用 return_aux=True 的 logits，首级 `logit>0`（等价概率>0.5）；无多余插值。逐图记录整数 TP/FP/FN/TN、变化像素、预测像素，先汇总再计算 Recall/Precision/OA/F1/IoU/Kappa。每 seed 单列，之后报告等权均值；不用 pooled seed 混淆替代独立结果。
3. 小目标：固定 8-connectivity GT 组件（裁片内），面积区间 ≤16、17–64、65–256、>256 px；每个区间像素召回、组件检测率（预先固定组件覆盖率≥0.5）、组件数量；空背景图 FP/image 与 FP 像素比例。边界：复用冻结 `SpatialMetrics` 的半径1/2/3容差边界 F1，内部 F1。不可按实验结果修改阈值。
4. 配对场景 bootstrap 2000次，同一场景下各预算成组重采样，每个 seed 单独计算实际 ΔF1 与 CI，固定抽样种子。预算非劣门建议 −0.36 pp（沿用 Run10 预登记工程容忍度，不是统计定律）；报告 CI 与该门的关系。辅助保护门建议小目标召回/边界 F1 不下降超过1 pp（样本稀少则标不确定）；这些为建议门限，执行前固化，不能事后放宽。
5. 记录各查询尺度的注意力质量分配、熵、更新 RMS/输入 RMS、gate、gamma、V 聚合输出变化。只需用少量固定样本抓中间量，不必保存完整 val 注意力矩阵。不得只看熵或 gamma 大小判断失活。

### 3.3 实际效率（同一设备上测）

在授权 GPU 空闲时测 B224/B32/B20/B8、无检索基线。使用已折叠 eval 模型（非含 CPU patch 记录版本）；相同 GPU RTX5090、PyTorch/CUDA、FP32、TF32 关闭、256²双时相、batch=1，额外 batch=32 或固定可部署 batch；warmup≥50、正式≥200 次（可按稳定性增至500），CUDA event 计时并同步；至少三次独立测量，记录 P50/P95、mean、FPS、峰值 allocated/reserved、GPU时钟/并发负载、是否含 H2D/后处理。训练显存与部署显存分开。参数统计训练/部署、MACs/FLOPs 口径及双曲逐元素操作遗漏单列。优先使用现有 benchmark 工具，勿重复写框架。

QK 与 AV 两次主要矩阵乘法理论 MACs 为约 `2*Nq*M*d`（d=32、1头）；B224→B32 这部分缩小7倍，KV 槽减少85.71%，不代表整个网络速度或 FLOPs 减少7倍。全像素 K/V 投影、guide、池化、decoder 仍有成本，且低预算可使 GPU kernel launch 主导。只接受真实端到端速度证据。

### 3.4 预算选择和停机规则

- 默认 B32：两库两 seed 的点估计满足 −0.36 pp，分层指标无严重恶化且实测收益存在；CI 越过非劣边界时只称候选，不称已证实非劣。B20/B8 只有在同标准及实测进一步受益时才替代 B32 成为一个更小候选；不要每库一个不同配置。
- 若 B32 实际损失明显：先保留 B56/B128 或 B224，检查小目标、边界、回写与尺度分配；不自动重启全量参考。若需要自适应，只有既有 S8b 保真优势、真实低预算任务损失和相同预算下游提升三者具备时，允许一次低预算 FIX vs ADA 验证（见 §7）；失败即封存。
- 若 B8 仍然平坦：优先检查检索是否真的使用差异（NOCTX、UNIFORM、分尺度残差）及实际延迟，不无限将预算减到0。
- 若没有 GPU 授权或资源：先完成 val，效率标缺失，不把理论估计写成实测。不得为了验证启动新训练。

不做 F-MATCH/F-RAW 全量展开、C3c 噪声×seed、更多半径/OEM/曲率/流形卷积仿真；它们并非当前结构选择的必要前提。未完成不等于已被否定。

---

## 4. 阶段三：冻结仿真最终报告

完成 §2–3 后，形成一份唯一的 `docs/simulation/FINAL_REPORT.md`，建议附 `FINAL_INDEX.md` 指向 V1–V6、最终补测清单、CSV、实际运行命令及对应提交。历史报告保留，不回写或删除旧数值；以勘误链接标记失效口径。最终报告不继续新增研究问题。

### 4.1 建议采用的最终结论分级

| 结论 | 证据等级 | 对正式模型的约束 |
|---|---|---|
| 双曲距离与欧氏距离不是同一函数，归一化/半径/温度会改变二者的关系 | 数学事实；相关合成实验为受控条件证据 | 保持公平温度与坐标口径，不能仅凭几何性质宣称更高精度 |
| 半径在当前已训练 guide 之外未呈现跨库一致的大幅判别增量 | S7c 真实特征探针 | 停止独立径向分支、OEM、重锚、扩大半径等路线 |
| Lorentz 成员池化相对欧氏成员池化未呈现明显稳定的冻结任务收益 | V6 KE/VE/KVE；Run7 单轴训练补跑提供额外历史证据 | 允许精简为欧氏成员池化；保持几何全量对照，禁止直接认定训练等价 |
| 改用欧氏距离或标定欧氏距离时，V6 子集预测变化很小 | DE/DECAL | 双曲距离是待检验因素，而不是已经成立的主贡献 |
| 欧氏与 Lorentz V 聚合的效果因数据集而异 | AGG 与 DEAGG | 保留 V 聚合的独立训练消融；不按数据集切换部署模块 |
| 当前模型利用了上下文回写 | 四个 checkpoint 的 NOCTX 均降低全局 F1 | 值得训练验证；不把冻结移除造成的性能下降称为独立训练提升 |
| 224→32 的冻结任务表现近似平坦 | V6 两库两 seed；完整 val 结论待补测 | 低预算原型优先，但实测精度/延迟/显存须满足门限 |
| 自适应分区改善了真实 K/V 表示保真 | S8b-final；不是下游精度实验证据 | 封存，不默认实现动态分区；仅当极低预算出现真实瓶颈时再考虑 |
| confidence 支持度在旧实现中可能成为恒定项且梯度阻断 | S13 梯度与真实零权重证据 | 新一轮禁止使用旧 confidence 分支；不能以 R_COMPACT/R_LEAN 直接隔离预算贡献 |
| count 与 learned scale bias 的独立作用 | V6 存在实现错误，须等 §2 纠正 | 不依据错误的 SCALE-OFF 结果删除学习尺度偏置 |
| 双曲模块是否优于普通欧氏模块、是否存在可投稿的提升 | 尚待从预训练骨干重新训练的配对对照 | 禁止在仿真最终报告中写成已证实 |

### 4.2 必须撤回或限定的表述

- “双曲空间能天然解决遥感变化检测的小目标与边界问题”“更大的半径必然更有判别力”“高变化类原型就是变化类别语义”均没有充分证据。
- “V 比 K 收缩更多，所以 V 语义丢失更多”不成立：两者原始尺度、非线性半径和读出功能不同。收缩只是诊断量。
- “32 与 224 相同，因此不存在任何可恢复信息、自适应完全无用”不成立；当前只是缺少可归因的下游收益及部署必要性。
- “NOCTX 下降 16 pp，所以 HRA 重训提升 16 pp”不成立。NOCTX 是冻结模型分布干预，且其幅度依赖 seed。
- “两个 SYSU seed 的两个先验关闭臂均显著提升 0.29 pp”须撤回，按实际点估计与 CI 重新报告。
- “所有几何算子都没有作用”改为“当前冻结反事实中，成员池化和距离的替换影响较小；V 聚合存在跨库差异，正式训练证据不足”。
- “轻量模型具有 SOTA”只能在四库、相同划分与指标口径、合理比较和完整效率实测后讨论。

### 4.3 仿真封存的验收条件

1. §2 的关键错误均有修复或明确的失效标注；不得用旧错误臂支持正式结构选择。
2. §3 的完整验证集预算结果及实际效率有记录；不能取得的部分写明缺失和原因，不以计划值冒充结果。
3. 整个过程未读取 test 作为选样、选阈值或结构选择依据；现存历史 TEST 只能用于回顾和预登记研究问题。
4. 所有正式指标仍由原始完整 TEST 区块产生，冻结反事实表独立命名。
5. 写明最终候选预算、哪些因素保留、哪些因素需要重训，以及停做事项。通过后结束仿真任务，不再建立 hyperbolic_v7 探索目录。

---

## 5. 阶段四 A：TAR 与 DCR 的正式选型

### 5.1 Run7 与 Run10 TAR：差别到底在哪里

设共享编码器在尺度 s 输出双时相特征 A_s、B_s；经已有变化证据构造和卷积投影得到共有/内容分支 C_s 与差分分支 D_s，二者均为 64 通道。以下是针对两版融合结构的等效描述，不替代冻结源码中的逐算子实现。

两版的具体实现（Run7 来自该轮 TXT 的代码快照，Run10 来自本次 GitHub 工作源码；部署前仍以实际冻结归档核对）：

$$P'=P/\max(\operatorname{AvgPool}_k(|P|),10^{-3}),\quad Q'=Q/\max(\operatorname{AvgPool}_k(|Q|),10^{-3}),$$
$$d^+=\operatorname{ReLU}(P'-Q'),\quad d^-=\operatorname{ReLU}(Q'-P').$$

共有分支 $C=\operatorname{SiLU}(\operatorname{BN}(W_c[P,Q]))$；差分分支 $D=\operatorname{BN}(W_d[d^+,d^-])$。两者均输出64通道；D 本身不是额外激活后的绝对差。

| 项 | Run7 CG-TAR | Run10 CG-TAR |
|---|---|---|
| 局部对比核 | 四尺度均为7 | 3/5/7/7 |
| 门控输入 | `[D, d+ + d-]` | `d+ - d-` |
| 门控 | `sigmoid(Wg([D, d+ + d-]))` | `sigmoid(Wg(d+ - d-))`，Wg 与 bias 零初始化 |
| 融合 | `RepLocalBlock(C*(1+g)+D)` | `RepLocalBlock(g*channel_norm(C)+(1-g)*channel_norm(D))` |
| 差分输出 | 原 D | 原 D |

- Run7：加法式变化增强。门只放大 C（系数1至2），D 以单位权重进入，已取消 β。已有历史结果说明它值得作为强候选。
- Run10：竞争门对归一化后的两路特征作加权融合，初始 g=.5；可能限制某一路的无控制叠加，也可能压制弱变化信号。不是已证明更优。Run10 的逐像素通道归一化是运算的一部分，不能随意移除；局部对比只能在条件满足时削弱曝光变化，不能保证任何光照扰动完全抵消。
- 两版均应保留对 HRA 所需的融合特征 T_s 与差分证据 D_s 的输出契约。注意：不带 HRA 的 TAR 基线也要使用同样的 TAR 输出和监督契约；若旧 reparam 分支不返回差分，只为该对照使用其原生输出，不为它额外添加新的可训练差分模块。

**建议：Run10 作为默认工程底座，Run7 CG-TAR 作为正式候选；不得直接将 Run7 整网 checkpoint 或 DCR 拼入 Run10。** 只迁移 Run7 TAR 的必要实现到 Run10 同一底座。保留两版明确的配置名，例如 `cg_run7`、`cg_run10`，默认 `cg` 指向何者要在 config 和 manifest 记录。先验证两版代码的数据流、通道及部署接口，不顺便修改激活函数、归一化、差分构造、decoder 或训练 loss。

### 5.2 为什么暂时不回退 Run10 DCR

Run10 的 FineRefine 使用较高空间分辨率的编码器 stem，将 DCR 主预测从 64² 进一步细化至 128²，再恢复输入尺寸；这为边界和小区域提供额外空间信息。它与 Run7 解码路径、深监督权重不同，是跨轮混杂因素之一。

暂保留 Run10 DCR、FineRefine、结构重参数化和四级监督，以确保 TAR 与 HRA 归因。现阶段不另开 DCR 研究线。若整网部署延迟或显存成为瓶颈，先用同设备 profiler 证明 FineRefine 是主要开销，再提出独立 DCR 对照；不能在 HRA 几何对比中同时删除 FineRefine。

### 5.3 TAR 选型矩阵：先用无 HRA 条件控制差异

| ID | 编码器/DCR | TAR | HRA | 比较用途 |
|---|---|---|---|---|
| T0 | 统一 Run10 | reparam | 无 | 传统融合基线；对应可核验的 D_CTRL |
| T7 | 统一 Run10 | cg_run7 | 无 | Run7 CG 在新底座下的真实收益 |
| T10 | 统一 Run10 | cg_run10 | 无 | Run10 CG 在新底座下的真实收益；对应可核验的 D_CG |

使用 SYSU、LEVIR，seed 2334、2335。TAR 选型三臂沿用 Run10 无检索 `AuxiliaryContext`（guide 基于归一化 T_s，训练辅助监督同口径），避免 T7/T10 的 guide 来源不同。T0/T10 若 Run10 已有完整、同协议的训练/val 记录、权重及一致代码，可在审查后复用，不要重复启动。T7 是必要的新对照，不能拿 Run7 历史成绩代替。若 T0/T10 的 guide 辅助监督、优化器、初始化、decoder 或数据划分与新计划不同，必须重新训练匹配对照，而不是混用历史值。

选型依据仅用 val：每个库、每个 seed 的最佳 val F1 与选模步数，辅以完整 val 的边界、小目标、部署参数与延迟。优先使用单一 TAR 配置覆盖全部四库。

- T10 对 T7 无可靠优势且效率、参数相近：保留 T10 的工程默认，结论写成“没有可靠差异”，不宣称竞争门优越。
- T7 相对 T10 在两库两 seed 总体一致改善，且无严重退化或超预算：切换为 T7。若两个库符号相反，报告取舍，不能分别为各库调结构以制造普适收益。
- 若 T7/T10 均未优于 T0：先确认 guide/loss 与训练过程，保留最简单有效融合方案；由于 HRA 需要 D_s，若 T0 无差分流，则优先用表现可靠的 CG 作为 HRA 共同底座，另报告 T0 整网基线。不得给 T0 暗加未经训练对照的差分支路。
- 若选型差距小或只有一库有效：在相同 HRA 下增加一次 T7+HRA vs T10+HRA 的配对验证，确认是否存在耦合（不必全面做 3×所有 HRA 组合）。若需要明确宣称 TAR 与 HRA 的独立交互，应使用两个 TAR 各自有/无同一 HRA 的完整 2×2。

历史 Run7 的正结果用于确定保留候选，并不等于已经在 Run10 底座上通过选型。最终在 `TAR_SELECTION.md` 写明选择依据及复用记录。

---

## 6. 阶段四 B：HRA 在现有设计上怎么改

### 6.1 核心数据流保持不变

新模块建议暂用内部名称 `E-HRA`（Euclidean HRA）与 `H-HRA`（Hyperbolic HRA），正式论文命名待证据充分后确定。两者均从 MinorGoal Run10 `ManifoldContext` 派生，而不是将旧 CASA 主线的 Poincaré QKV 或旧 EuclideanContext 直接拼接过来。

```text
A/B RGB (B,3,256,256)
      │ 共享原生 MobileNetV2
      ├── 四尺度 A_s/B_s (24/32/96/320 channels; 64/32/16/8)
      │   └── 选定 CG-TAR → T_s, D_s (64 channels)
      │         ├─ T_s → 归一化/共享投影 → 完整空间 Q_s
      │         └─ D_s → guide p_s、K/V 成员投影
      │                    └─ 固定网格、局部两类权重 → 共享压缩分配
      │                         └─ 4 尺度拼接，共 M 个 K、M 个 V
      │         Q_s × K → 距离 logits + 统一先验 → softmax
      │                   └─ 聚合 V → 原有 readout/gate/level
      │                        └─ gamma 残差回写到 T_s
      └── 两时相 stem → FineRefine ← DCR(增强后四尺度 T)
                                      └─ 四级 logits → 首级二值预测
```

只压缩 KV，Q 不做 pooling、token pruning 或 query merge；正式主对照保留 0–3 四尺度查询。Run10 R_RES/R_LEAN 的 coarse-only 查询是**另一效率因素**，不得与预算或几何改变绑定。若后续端到端延迟仍不达标，再在选定 HRA 上单轴验证 0–3 vs 2–3；明确后者细尺度未执行 HRA，不宣称四尺度完整 Q 都做了检索。

### 6.2 类条件压缩的公平实现

每尺度区域 r 内使用同一份 guide 概率 p_i∈[0,1]（标签仅参与训练监督或评价，不参与推理分配）。

令原始成员权重 m_i^+=p_i、m_i^−=1−p_i，对每个区域和类别独立归一化：

$$M_{r,c}=\sum_{i\in r}m_i^c,\qquad w_{i,r,c}=\frac{m_i^c}{\max(M_{r,c},\epsilon)}.$$

注意有限精度下的空类：优先保持 Run10 冻结实现的有效权重/数值保护；若测试发现空类退化，统一定义零质量的有限回退（例如区域均值及显式小质量保护），E/H 共用同一规则且独立记录。不能只有 H 使用 GT 筛选、硬类别或不同温度的 guide。每个区域输出两个原型，按 `(scale, region, class)` 固定顺序。变化/背景是 guide 的相对分配槽，不等于完美语义标签。

为了保证独立贡献，pool、距离、V aggregate 是三个单独的轴；各 arm 使用同一 q/k/v 投影维度 d=32、同一共享/独立关系、同一归一化位置、同一 guide 和类槽权重。

### 6.3 E/H 几何算子定义：匹配输入而不是匹配名称

使用 Run10 实际坐标：Q/K 的欧氏投影经 `1/sqrt(d)` 缩放一次形成空间坐标 z；V 使用已有未按 `sqrt(d)` 缩放的值投影 u。具体 qk/v 的 bias、归一化与投影共享关系以冻结代码核对为准。

Lorentz 曲率固定为 −1，`L(z)=(sqrt(1+||z||²), z)`。内在半径 `rho=asinh(||z||)`；不再次除 sqrt(d)，也不把 V 的原始范数当作与 Q/K 同量纲的语义量。

**成员池化**：

$$\bar z_E=\sum_i w_i z_i,\qquad S=\sum_i w_i L(z_i),\qquad \bar z_H=\operatorname{spatial}\left(\frac{S}{\sqrt{-\langle S,S\rangle_L}}\right).$$

V 的成员池化用相同公式但输入为 u。上述 H 是 Lorentz 归一化加权重心，不是一般 Fréchet/Karcher 均值，不把二者混称。若 K 采用欧氏成员池化而后续仍需双曲距离，则将同一个欧氏质心 lift 一次。

**检索距离**：

$$d_E^2(z_q,z_k)=\|z_q-z_k\|_2^2,$$
$$d_H^2(z_q,z_k)=\operatorname{acosh}^2\left(\max(1,-\langle L(z_q),L(z_k)\rangle_L)\right).$$

沿用 `lorentz_ops.py` 的稳定实现与小距离分支，非负下界、FP32/FP64 参考交叉验证；梯度不能因粗暴 clamp 在相同点附近变成异常。不要新增可学习曲率或特殊激活。

统一 logits（H/E 都相同）：

$$\ell_{qj}=-\frac{d^2(q,k_j)}{2\tau_{s_q}^2}+\log a_j+b_{s_q,s_j}-\log N_{s_j},\quad P_{qj}=\mathrm{softmax}_j(\ell_{qj}).$$

保持温度参数化与初始化策略公平；可以使用同样的正温度学习机制，DECAL 的离线拟合仅用于已有 checkpoint 的诊断。若要对 H/E 采用不同初始化标定，必须预先规定共同 train-only 校准规则，并报告校准前后效果；不允许使用 val/test 为某一几何单独挑温度。不可在正式 E arm 复用 H 的已训练温度或权重而声称独立重训。

**V 聚合**：

$$r_E=\sum_j P_{qj}v_j,\qquad r_H=\operatorname{spatial}\left(\frac{\sum_jP_{qj} L(v_j)}{\sqrt{-\left\langle\sum_jP_{qj}L(v_j),\sum_jP_{qj}L(v_j)\right\rangle_L}}\right).$$

两者最终输出同维度欧氏空间坐标，直接进入原 readout。E32-HV 只在此处使用 Lorentz 聚合；不能称为全双曲模块。H32 的 Q/K lift、K/V Lorentz 成员池化、双曲距离、Lorentz V 聚合均保留，为真正的全几何候选。

### 6.4 先验支持度：保留什么、修改什么

**第一轮正式几何/预算对照统一沿用 R_FULL 的 learned-share 实现（代码历史名 `mass`）**，保留同样的尺度 bias 与 `−log N_s`，仅修复命名、注释和数值保护，不同时修改可学习先验。这是为了直接比较 H224/H32/E32 等，而非断言 learned-share 必然有效。

- 删除新配置中使用旧 `confidence` 的入口或明确拒绝该组合；历史代码保留供复现，不全局覆盖。旧 `abs(2share−1).clamp_min` 在 share=.5 时导致梯度阻断；两个 support_head 输出槽是学习的相对权重，不是语义置信校准概率。
- 若 §2 修正后的先验反事实、任务梯度和正式训练成本都支持精简，则在 HRA 选定几何与预算后增加独立 `prior_off` 臂（真正 `log a=0`，保留其它项）。若进一步检查尺度项，只做 `count_off` 或 `scale_off` 的单轴对照；不一起切换、不为不同库挑先验。
- 不默认新增 `logsigmoid`、class mass、guide support、entropy gate 或新的额外损失。只有现有先验在真实训练中确有明显问题且一项最小修改有可验证机制时，才启动对应对照。若无益且耗时，选择直接关闭，需重新训练确认。

### 6.5 回写与局部支路：先保留后验证

Run10 已训练模型中的 HRA 除检索还包含 readout、gate、level 和局部细节分支。第一轮 H/E 比较必须保持这些结构一致，保留原 gamma 零初始化、局部 DW 分支、输出投影及原有监督，不因某一几何而改变门控容量。

为了回答“提升是否真的来自变化感知上下文，而不是多了一条局部卷积”，增加一个严格的检索关闭训练基线 `LOCAL`：同一 TAR 和 guide/差分/局部细节分支，移除实际全局 retrieval→readout 的回写通路；保留能公平比较且仍有用途的参数，不保留无用死参数。相对于普通 `CTRL`，LOCAL 的收益反映局部增强或其附加能力；相对于 LOCAL，完整 HRA 的收益才更接近压缩检索的独立任务贡献。实际两臂参数不同应公开，不做无意义的参数填充。

如果未来需进一步精简 readout，必须先用验证反事实确定有效分支，再做独立训练消融；V6 只表明冻结模型使用上下文，不能据此删除/保留每个 gate 的独立作用。

### 6.6 实现建议（路径为建议，落地先检查仓库现有结构）

- `models/model/layers/manifold_context.py`：保留历史行为，提炼当前 HRA 共同数据流与 pool/distance/aggregate 的小函数；普通欧氏和双曲的公开配置分开，复用同一输入/回写，避免复制整份网络导致不公平。可在新模块文件实现两种封装，保持旧 Run10 可复现。
- `models/model/layers/lorentz_ops.py`：仅复用已验证的 Lorentz 几何算子，E arm 的推理图不应为了共享接口执行无用 lift/距离；hybrid arm 只在确需 H 的位置转换。
- TAR：在 Run10 的共同输入/输出接口中保留 `cg_run7` 和 `cg_run10` 两版，旧名称含义不静默变化。
- `models/model/casa_net.py`：仅注册新配置/模块选择与既有 DCR；尽量复用现有结构。修改前检查实际运行路径及装配方式，不把下面的示意配置当作已存在 API。
- `models/train_CASA.py`：仅增加真正需要的实验选择和记录；训练 loss、数据、采样、optimizer、阈值等共同协议不变。
- `train_scripts/CASA-MinorGoal/<新轮次>/`：独立 config/pipeline/collector，默认不启动；每个 arm 显式指定 TAR、KV budget、retrieval scales、pool、distance、aggregate、support 及训练协议。建议新轮次暂称 Run11，实际编号先查仓库/队列，避免占用已有目录。

示意配置（不是实际 API）：

```yaml
backbone: mobilenetv2_native
trunk: run10_dcr_fine_refine
tar: selected_cg
hra:
  q_scales: [0, 1, 2, 3]
  kv_grids: [2, 2, 2, 2]
  head_dim: 32
  heads: 1
  assignment: guide_two_slots
  member_pool: euclidean       # euclidean | lorentz
  distance: euclidean_sq       # euclidean_sq | lorentz_geo_sq
  value_aggregate: euclidean   # euclidean | lorentz
  support: learned_share       # 默认匹配 R_FULL，禁用旧 confidence
  scale_bias: true
  count_normalize: true
  readout: run10
```

原则：只保留真正需要的轴，训练实验使用清晰的显式配置；部署时静态构图，不引入动态多分支选择、MoE、额外兼容层或无效参数。

---

## 7. 阶段五：正式训练与消融矩阵

### 7.1 最小主矩阵（先做 SYSU/LEVIR，配对两 seed）

先完成 TAR 选型，固定唯一 T* 与 Run10 DCR；以下所有训练从相同 MobileNetV2 预训练重新初始化，不续用 V6 checkpoint，不使用仿真探针权重。`B*` 默认 32，若 §3 证明更小或更大档更适合，执行前统一修改并冻结预算。

| arm | TAR | Q | KV | K/V 成员池化 | 距离 | V 聚合 | 目的 |
|---|---|---|---:|---|---|---|---|---|
| CTRL | T* | — | 0 | — | — | — | 同 TAR、D-guide 监督，无 HRA 局部增强与全局检索 |
| LOCAL | T* | — | 0 | — | — | — | 保留 guide/局部细节、无检索，隔离全局上下文贡献 |
| H224 | T* | 四尺度 | 224 | H/H | H | H | R_FULL 式几何与高预算参考 |
| H32 | T* | 四尺度 | B* | H/H | H | H | 全双曲、低预算；与 H224 单轴比较预算 |
| E32 | T* | 四尺度 | B* | E/E | E | E | 全欧氏匹配低预算 |
| E32-HV | T* | 四尺度 | B* | E/E | E | H | 在 E32 上单独验证 Lorentz V 聚合 |

若 B*≠32，arm 名随实际预算更改；例如 H20、E20、E20-HV。H224 只有在 TAR 版本、训练协议、实现及所有相关因素完全一致时才能复用 Run10 R_FULL；T* 若切换为 Run7 CG，则必须重新训练。CTRL 在主矩阵中建议作为与 HRA 匹配的 **D-guide 无检索、无 HRA 局部增强** 基线（T* 已返回 D_s，保留 HRA 相同的 norm_diff/guide 与训练监督，但不作检索/回写）；LOCAL 在此基础上仅增加原 HRA 局部细节支路。历史 D_CG 或 TAR 选型中的 T7/T10 使用的是 T-guide，不能冒充严格匹配 CTRL；将其单列为 `CTRL_T`/历史整网基线，只有 guide 来源、监督等真正一致时方可复用。这避免把 guide 改用 D 的收益误归因于上下文机制。不因复用而更改预登记的筛选规则。

**建议优先级**：T0/T7/T10 选型（复用已有可核对数据）→ H32/E32/LOCAL 与 CTRL/H224 对照 → E32-HV。不是强制同时跑所有 24 个新任务；应按已存在的合格结果去重。先有 geometry pair 与无 HRA 基线再讨论额外创新。正式前需要用户确认矩阵和资源授权。

### 7.2 核心比较与可归因边界

| 比较 | 可回答的问题 | 不可直接推出的结论 |
|---|---|---|
| T7 vs T10 | 两种 CG-TAR 在统一底座的优劣 | 不能推出任何 HRA 几何优劣 |
| LOCAL vs CTRL | 局部增强与附加分支的整体收益 | 不能归因于 KV 压缩 |
| H32 vs H224 | 相同几何下低 KV 预算的训练精度/效率取舍 | 不能说所有数据集、所有更低预算均无损 |
| E32 vs LOCAL、H32 vs LOCAL | 欧氏/双曲压缩检索的附加任务价值 | 不能自动证明 guide 两槽机制优于其他压缩方案 |
| E32 vs H32 | 整体几何组合的差异（pool/distance/aggregate 同时变化） | 不能把差值归因于某一个双曲算子 |
| E32-HV vs E32 | 固定欧氏成员池化与距离时，Lorentz V 聚合的独立效果 | 不能证明全部双曲结构有效 |
| H32 vs E32-HV | 相同 V 聚合下，成员池化与距离的联合效果 | 不能区分成员池化与距离各自的作用 |

如果全双曲与全欧氏形成可靠差异，需要进一步明确几何来源。只增加必要的匹配臂，例如 `E32-HD`（E/E 成员池化、H 距离、E 聚合），或在 E32-HV 上单独切换 H distance，再比较 H pooling；根据预先登记的科学问题选择，而非看到 test 后拼出最优组合。若 H32 与 E32 已没有任务优势，不必做完整 2³ 几何因子矩阵。

### 7.3 不能遗漏的变化感知压缩本身的对照

即使 E32/H32 优于 LOCAL，也不能仅凭完整 Q、低 KV 预算就认定压缩分配构成论文创新。正式投稿前至少安排一个**同预算的非变化感知压缩对照**，使用最终选定几何、TAR、readout、guide 监督及完全相同的 Q；仅改原型成员分配。

建议首选 `UNIFORM-KV`：每尺度固定空间区域均匀平均，每尺度的原型槽数量与主 arm 相同（B32 时 8 槽，可采用 2×4 或 4×2 的规则空间网格，预先统一方向）。这是预算匹配的普通空间压缩基线；因区域划分和类别分配同时变化，只能解释为普通空间压缩与变化感知两槽压缩的整体差异。若要严格隔离 guide 对分配的影响，再补一个同区域同槽数的 `SHUFFLE-GUIDE` 诊断：在区域内以确定性无标签方式打乱 p，使分布/质量相同但与内容位置关系失配，固定同一规则且不改变 guide 自身监督。推理打乱仅用于机制诊断，不把随机破坏后的劣化当作唯一创新证据。两个槽都赋均匀权重会产生重复原型，不可作为唯一的强对照。

非变化感知对照仍须同样处理 support 的槽顺序和区域分配，不为某一臂专门增加先验。若不能在相同先验语义下公平对齐，先统一关闭 support 后做一次配对比较，并如实写出比较范围。

### 7.4 只在触发条件满足时启动的研究分支

- **自适应分配**：只有 B20/B8（或实际选定的目标预算）出现超过预登记容忍度的可靠任务损失，且 S8b 的表示保真结果在同预算真实特征上仍成立，才允许一次 FIX vs ADA 的下游冻结对照。保持区域数和每类槽数一致、K/V 共用划分、同 support/occupancy/位置/读出。用修正的可加类平衡代价，最终用真实 emitted center 计算 K/V 保真。若效果不能恢复任务损失、开销不降或不具跨库一致性，结束，不再设计 DP/k-means/多个新路由；若通过，先进行一个同预算独立训练对照再决定纳入论文。
- **减少 Q 尺度**：仅当低预算 KV 已验证而 profiler 指向细尺度检索为瓶颈；保持其余因素相同，验证 all-scale vs coarse-only 的延迟、边界、精度。此为额外工程效率轴，不与核心完整 Q 机制混称。
- **先验精简**：只在修正后的先验反事实与部署分析提示实际价值时，增加单轴重训 `prior_off`。不新增一系列先验候选。
- 不启动新的半径/OEM/重锚/曲率/流形卷积或损失函数创新实验。若核心假设失败，先完成负结果分析并重新界定科研问题，不延长仿真周期。

---

## 8. 正式训练执行协议、数值检查与效率评价

### 8.1 训练协议

以 Run10 **冻结实际 manifest 与训练源码**为共同基准。当前建议沿用 `casa_minor_run10_lean_v1` 对应设置：MobileNetV2 ImageNet 预训练、256×256、batch 32、两 seed 2334/2335、40K 目标向上取整至完整 epoch；SYSU/LEVIR 先验证，确定结构后 WHU/CDD 补齐。确切 optimizer、weight decay 分组、poly/warmup 实现、增广概率、loss 权重、迭代次数需从 Run10 冻结代码和 manifest 逐项抄录确认，不把早期 CASA-STRNet 的训练参数自动套入 MinorGoal。当前工作源码记录 Adam lr 5e-4、betas=(0.9,0.99)、eps=1e-8；encoder/body 权重衰减1e-4，context 投影独立解耦衰减1e-4，其余 context no_decay=0；这只是工作源码线索，须对照冻结 optimizer 分组及实际更新逻辑，而不是直接认定为历史运行事实。若具体实现冲突，以该轮实际运行来源为准。

- 深监督沿用 Run10 四级 BCE+Dice，权重 (1,0.5,0.25,0.125)；当前工作源码 `raw_area_bce` guide 系数默认0.1，geometric retrieval 默认0，Run10 config 边缘权重0、额外 detail_head=False（FineRefine 仍在）；实际系数和调用路径以冻结代码/manifest 为准。guide 辅助监督在主矩阵各臂之间完全一致。无 HRA 基线不得为了对照而添加不存在的推理分支；必要时保持训练期可公平对照的 guide 监督，并记录参数与训练目标差异。
- train/val/test 划分固定；A/B 与 label 的几何增广同步，标签灰度≥128，预测概率>0.5。选择独立 val 上最高 F1 的 checkpoint，遵循现有 tie rule；不调阈值、不用 test 选结构或种子。
- 相同 seed 使用可复现初始化、数据顺序、采样与增广；各变体初始化共享层尽量配对，避免模块构造顺序意外改变 backbone/TAR/DCR 初始化；新增层按统一规则初始化。
- 如需新增协议编号，在共同设置明确后生成 run manifest，写清和 Run10 的差别。正式训练不使用探针或上一轮 checkpoint 权重，不接续未授权旧任务。

### 8.2 训练前的必要检查（只做会影响决策的检查）

| 检查 | 验收 |
|---|---|
| 数据流和配置 | 四尺度通道/尺寸、Q 数量、KV budget 与原型顺序正确；E/H 的分配权重、共享投影和回写契约一致 |
| 几何与数值 | Lorentz lift 满足双曲面约束（合理 FP32 容差），距离非负有限、相同点/相近点梯度有限、H 池化和聚合与 FP64 小张量参考一致；E 与直接公式一致 |
| 特殊输入 | 同时相输入、时相交换、常量特征、几乎全背景/全变化 guide、零质量类、极端 logits、单区域；无 NaN/Inf，变化输出的合理性与对称性用实测误差记录，不声称整网天然逐位对称 |
| 梯度 | zero gamma 时内部参数第一步梯度可为零；gamma 打开后检查 qk/v/guide/gate/回写与 support_head 的真实任务梯度，旧 confidence 不再启用；不要求所有参数第一步非零 |
| no-op/BASE parity | 相同配置/权重下新实现与原 Run10 R_FULL 首级 logit 在容差内一致；若明确改几何或预算则不要求输出一致 |
| 真实数据短训 | 每个新结构先跑固定小规模 train/val 健康检查，确认 loss 正常下降、回写非零且无数值爆炸，记录峰值显存；探针权重不得进入正式训练 |
| 结构重参数化 | eval 下 TAR/DCR 按既有机制折叠；HRA 注意力保留。关闭 TF32，记录四级输出误差与首级二值差，按现行 `strict_fp32_fold_v1` 首级 max abs≤2e-4 为代码通过条件，二值差实际报告；不强行把不可折叠归一化/注意力折成卷积 |

失败时保留现场并定位原因；不可通过更改阈值、随机挑 seed 或偷偷减少难例规避。若两种几何实现的参数量不同来自实际必要算子，应报告差值和计算成本，而非填充虚假参数。

### 8.3 训练、队列与结果管理

- 使用 RSML-3，项目 `/home/yqwang/projects/CASA-CD`，环境 `casacd`，两张 RTX5090；从 `.codex/SERVER.md`、对应 run 脚本确认依赖和路径。连接只使用项目已有 `.codex/ssh.py`/`.codex/status.py` 与 `.vscode/sftp.json`，不得打印凭据。
- 开始前确认实时 Run10 pipeline、物理 GPU 占用、已有任务与实际空闲显存；按用户授权的并行规则和安全余量补位，禁止停止无关进程、重复启动、覆盖活动源码。新轮次必须获得明确授权；本任务书不自动授权训练。
- 日志、checkpoint、源码冻结包和 manifest 使用独立新轮次目录。历史模型只读；新失败保留日志/权重，续训检查 optimizer、全局步数与 RNG 等完整状态，缺失时不宣称精确续训。
- 先跑完配对组再作结构决策。正式结果从同一 `train_log.txt` 最后一个完整 `=== TEST RESULTS ===` 到 `=== END TEST RESULTS ===` 区块提取，指标表逐单元格保留历史；禁止用冻结仿真、val、health result 填 TEST 字段。
- 按实际运行源码生成冻结 TXT，并更新对应 current TXT、README、指标表与 `.codex/STATE.md`。Git 仅含源码、文档、表格和规定快照；不提交数据、权重、输出大文件或凭据。需要提交/推送时依用户任务范围执行。

### 8.4 评价与研究决策门

正式训练选型用 val，test 在方案冻结后按统一协议最终评价。四库报告 Recall、Precision、OA、F1、IoU、Kappa，以及 Params、MACs/FLOPs、实际 latency、FPS 和峰值显存。逐 seed 列结果、均值/离散程度、配对差；两个 seed 不足以宣称稳定普适优势，若差异很小而影响论文主张，应至少追加预登记的第三 seed（不按结果挑种子）。跨库 macro 平均不能掩盖某一库明显下降。

| 决策 | 建议预登记条件 |
|---|---|
| 采用较低 KV 预算 | 相对高预算的配对 val 差在 −0.36 pp 工程容忍内，边界/小目标无严重退化，端到端实测效率有收益；两 seed 分列、CI 如不充分则谨慎措辞 |
| HRA 进入最终模型 | 相对同 TAR 的 LOCAL/CTRL 有可重复的任务改善，或在明确效率目标下有可解释的准确率/效率优势；不以 NOCTX 代替重训对照 |
| TAR 主张 | 同 Run10 底座配对结果支持，且与 HRA 的效果可区分；小差异不称稳定创新 |
| 双曲作为独立贡献 | H32 或明确的 H 单轴变体优于对应 E 变体，幅度超过重复训练噪声（参考已有 −0.36/+0.59 pp 工程门而非普适显著性），有一致机制解释和成本收益；若仅一个库受益，限定适用范围 |
| 欧氏变化感知压缩作为独立贡献 | 同预算普通空间压缩对照及 LOCAL 支持其收益，完整 Q、KV 压缩和实际延迟/显存有清楚贡献链 |
| 选择最终发布模型 | 四库统一结构、部署参数≤5M（优先维持当前约2M级），精度有竞争力，实际速度与显存达到预先定义目标；不以参数小自动替代创新证明 |

工程门 −0.36 pp 与 +0.59 pp 是既有 Run10 规则的参考，执行前根据配对重复结果确认，不能事后根据 test 调整。推荐附场景级配对 bootstrap（样本独立性有限时说明）与独立 seed 差；不将大量像素数当成大量独立训练重复。未获得可靠优势时保留负结果，优先选择更简单且效率更好的统一结构。

### 8.5 两个最终可能的研究出口

**出口 A：普通欧氏模块有优势，双曲没有独立收益。** 以变化感知的非对称 KV 压缩与完整 Q 检索作为核心，结合经过验证的 TAR/结构重参数化。双曲部分写作公平消融或负结果，不强行成为第二创新点。结构重参数化本身若沿用已有设计也不能自动宣称创新。

**出口 B：双曲的某一明确算子有独立收益。** 保留 E-HRA 作为匹配基线；H-HRA 或仅 Lorentz V 聚合的 hybrid 作为经验证的机制贡献。只保留有收益的几何部分，不为了“全双曲”名称保留成本高且无益的运算。若仅 hybrid 有效，应准确描述为混合几何 V 聚合而非全双曲 QKV。

若两种模块均没有正向任务收益且不能带来有意义的精度/效率折衷，则不进入论文结构定稿，重新审视变化上下文建模是否解决了真实薄弱点；这属于下一项新的科研决策，不是 V7 仿真延续。

---

## 9. 交付物与执行顺序（供 Codex 按阶段验收）

| 顺序 | 具体交付 | 停止/进入下一阶段条件 |
|---|---|---|
| 0 | Run10 最新 pipeline/GPU/manifest/正式 TEST 收集；Run7 历史证据核对 | 确认已有可复用对照，不自行启动补训练 |
| 1 | V6 final addendum：SCALE-OFF、GUIDE、UNIFORM、统计与清单竞态修正；必要重测 | 错误结论已撤回，修正版 parity/样本配对检查通过 |
| 2 | B224/B32/B20/B8 全 val 预算表、分层结果、实际效率 | 选定一个候选预算；不无限降低或新增合成实验 |
| 3 | `docs/simulation/FINAL_REPORT.md` 与索引 | 封存 V1–V6，终止主动仿真 |
| 4 | Run7/Run10 TAR 统一底座的配置、差分对照与 `TAR_SELECTION.md` | 通过真实训练选定一个共同 TAR（有新训练需授权） |
| 5 | E/H 匹配实现、单元测试、真实短训、部署折叠与 profiling | 确认几何/预算/先验单轴可控、无数值及部署问题 |
| 6 | 主矩阵训练方案、预算/资源/运行顺序确认 | 用户明确批准新轮次；准备完成不等于已启动 |
| 7 | SYSU/LEVIR 配对正式训练、val 机制决策，必要单轴消融 | 固化统一结构，不使用 test 做下一次选择 |
| 8 | WHU/CDD 补齐和四库最终 TEST、效率及论文证据表 | 形成可投稿的准确率与效率证据，保留失败结果 |

**当前最先要做的是步骤 0–3。** 代码可先离线准备 T7/T10 与 E/H 的匹配实现，训练前完成确认；不要将所有 TAR/HRA/DCR 变体同时投入服务器。核心研究从“能否设计更复杂双曲操作”转为“低预算变化感知压缩能否真正改善精度–效率，双曲在哪个明确算子上值得保留”。

## 10. 可核查的仓库来源与限制

全部链接固定于本次审查提交，便于避免将当前源码误认为历史运行源码：

- [仓库基准 ff11d2a](https://github.com/YuqiWang-code/CASA-CD/tree/ff11d2a500d598a9397d57f06db7d5c01635271d)
- [MinorGoal Run7 汇总 RESULTS.md](https://github.com/YuqiWang-code/CASA-CD/blob/ff11d2a500d598a9397d57f06db7d5c01635271d/docs/temporary/models_and_metrics_CASA-MinorGoal_Run7/RESULTS.md)
- [MinorGoal Run10 快照与说明](https://github.com/YuqiWang-code/CASA-CD/tree/ff11d2a500d598a9397d57f06db7d5c01635271d/docs/temporary/models_and_metrics_CASA-MinorGoal_Run10)
- [Run10 TAR 工作源码](https://github.com/YuqiWang-code/CASA-CD/blob/ff11d2a500d598a9397d57f06db7d5c01635271d/models/model/str_tar.py)、[训练入口](https://github.com/YuqiWang-code/CASA-CD/blob/ff11d2a500d598a9397d57f06db7d5c01635271d/models/train_CASA.py)
- [Run10 配置目录](https://github.com/YuqiWang-code/CASA-CD/tree/ff11d2a500d598a9397d57f06db7d5c01635271d/train_scripts/CASA-MinorGoal/Run10)
- [状态记录](https://github.com/YuqiWang-code/CASA-CD/blob/ff11d2a500d598a9397d57f06db7d5c01635271d/.codex/STATE.md)
- [指标表](https://github.com/YuqiWang-code/CASA-CD/blob/ff11d2a500d598a9397d57f06db7d5c01635271d/docs/experiment_metrics.xlsx)
- [V6 实验目录与 FINAL_DECISION](https://github.com/YuqiWang-code/CASA-CD/tree/ff11d2a500d598a9397d57f06db7d5c01635271d/docs/simulation/hyperbolic_v6)
- [V6 算子反事实](https://github.com/YuqiWang-code/CASA-CD/blob/ff11d2a500d598a9397d57f06db7d5c01635271d/tools/simulation/s9a_final.py)、[结果汇总](https://github.com/YuqiWang-code/CASA-CD/blob/ff11d2a500d598a9397d57f06db7d5c01635271d/tools/simulation/finalize_summary.py)、[自适应分区](https://github.com/YuqiWang-code/CASA-CD/blob/ff11d2a500d598a9397d57f06db7d5c01635271d/tools/simulation/s8b_final.py)、[先验诊断](https://github.com/YuqiWang-code/CASA-CD/blob/ff11d2a500d598a9397d57f06db7d5c01635271d/tools/simulation/s13_support_final.py)
- [ManifoldContext](https://github.com/YuqiWang-code/CASA-CD/blob/ff11d2a500d598a9397d57f06db7d5c01635271d/models/model/layers/manifold_context.py)、[HyperbolicContext](https://github.com/YuqiWang-code/CASA-CD/blob/ff11d2a500d598a9397d57f06db7d5c01635271d/models/model/layers/hyperbolic_context.py)、[网络装配](https://github.com/YuqiWang-code/CASA-CD/blob/ff11d2a500d598a9397d57f06db7d5c01635271d/models/model/casa_net.py)

**证据限制与本方案主动选择：** 本次根据已提交源码、历史汇总、仿真 CSV 与报告制定计划，没有读取 RSML-3 实时队列、服务器原始完整训练日志、实际冻结权重或运行新实验；GitHub 上缺少 Run10 的正式成绩，不代表服务器一定没有结果。因此 Run10 TAR 与 DCR 是暂定工程底座，不是已经证明的最优方案。T7 同底座对照、B20/B8 预算、LOCAL、普通空间压缩对照及建议的验收门是为了建立清晰归因而提出的新计划，均需执行或按已有匹配证据复用。任何新训练启动均须另行授权。
