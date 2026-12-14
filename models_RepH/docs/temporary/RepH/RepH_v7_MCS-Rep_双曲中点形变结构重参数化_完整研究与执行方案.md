# RepH v7 / Run7：MCS-Rep 双曲中点非等距形变结构重参数化

## Run6 实验审查、遗留问题修复、数学设计、仿真、代码改造、服务器训练与迭代任务书

> 仓库：`YuqiWang-code/CASA-CD`。审查基准提交：`476f24974d29ad6c6fe03df4629939689f759320`。研究目录 `models_RepH/Code/`；不要改动 CASA-CD 主线 `models/`。本文是待执行任务书，不是已完成的实验报告。
>
> 任务：普通 RGB 双时相影像，256×256，全监督二值变化检测；本轮仅 LEVIR-CD-256 与 SYSU-CD-256。继续研究双曲空间结构重参数化，最终追求真实精度贡献、严格部署等价、部署参数 ≤5M、可接受的实测计算与延迟。
>
> 本文依据当前对话已核实的 Run6 工作源码、14组验证结果、仿真原始记录及上一轮任务书制定。服务器冻结源码、完整训练曲线、实际权重及运行环境仍需本地执行者核实。新增 MCS-Rep 为研究候选名称，不代表已有论文创新性或精度优势已经成立。

---

## 0. 总结：本轮先修复，再验证，再迭代

### 0.1 不要再重复的研究路径

- Run5 已完成30个40K任务，证明 TAR 后置 LA-LGR 在当前设定下没有跨库稳定精度收益。不再重训这30个旧任务，也不继续在 TAR 后堆叠 Boost、Rotation、RMS、低秩生成元或旧 Strain。
- Run6 将几何度量前移到双时相融合前，首次在 SYSU 上获得 H-Plain 相对 CTRL +0.810pp、相对 E-Plain +0.502pp 的单种子正向信号；但 H-Rep 相对 H-Plain −0.996pp。不能把该正向信号直接称为稳定贡献，也不应把整个跨时相双曲度量路线判为失败。
- 共享 Lorentz 李代数生成元在恒等点附近对共享跨时相距离的一阶变化为零。继续仅用反对称生成元、冻结因子的低秩展开或重复空间核，不能解决这一结构性问题。下一轮直接学习**非等距的相对位移形变**。
- 保留原始 TAR 与 DCR 的强基线路径；不同时改变骨干、解码器、损失、训练增强或测试阈值。新机制通过可控几何证据残差接入，之后再依据证据考虑替换旧结构。

### 0.2 执行顺序与硬门槛

```mermaid
flowchart TD
 A[冻结 Run6 证据与 R0 修复] --> B[D1-D6 旧 checkpoint 机制诊断]
 B --> C[MCS 最小实现与 M1-M6 验收]
 C --> D[S0 真实数据梯度及部署验收]
 D --> E[P1-A 真 Fixed/Plain 两库短训]
 D --> F[旧 CTH-Plain 正向信号复核]
 E --> G{双曲表示与形变是否有机制证据}
 G -->|有或尚不确定| H[P1-B 同族 Rep 与优化对照]
 G -->|发现明确缺陷| I[I1 单变量迭代]
 I --> H
 F --> J[P2 40K 配对多种子确认]
 H --> J
 J --> K{几何、展开、基线增益与效率}
 K -->|均有证据| L[锁定结构 独立 test 与部署]
 K -->|仅部分有效| M[保留有效机制 针对性迭代]
 K -->|均无有效证据| N[记录负结果 不再无依据堆分支]
```

R0 是正确性硬门；D1–D6 与新模块实现可以并行，但不能以没有完成诊断为由跳过关键对照。P1 只是稳定性和机制筛查，不是以单种子微小差异裁决整个研究的终点。只要没有严重精度退化、几何异常或资源问题，核心候选应获得完整40K配对多种子验证。具体实验数量及停止/继续规则见第11–14章。

### 0.3 本轮研究问题

1. 原始双曲跨时相几何是否比匹配的欧氏几何提供更有价值的变化证据？
2. 中点相对位移的对称非等距形变能否提供一阶可学习的距离判别能力，并改善真实变化/背景区分？
3. 在相同部署函数族、相同初始输出、相同训练设置下，低秩训练展开是否优于直接对称矩阵训练？其收益是否超过欧氏对应展开？
4. 部署时能否严格折叠形变矩阵并有效减少训练展开的存储和运算，同时保持整体模型轻量？

这四个问题分别回答；数学正确、梯度非零、任务有效、重参数化有效、实际轻量化是不同的结论。

---

## 1. Run6 事实复核与结论

### 1.1 证据位置（固定提交）

- [Run6 结论](https://github.com/YuqiWang-code/CASA-CD/blob/476f24974d29ad6c6fe03df4629939689f759320/models_RepH/docs/temporary/RepH/RepH_v6_CTH-Rep_结论.md)
- [P1 原始14行 CSV](https://github.com/YuqiWang-code/CASA-CD/blob/476f24974d29ad6c6fe03df4629939689f759320/models_RepH/Simulation/CTH_Rep/results/p1/p1_summary.csv)
- [C4 原始梯度记录](https://github.com/YuqiWang-code/CASA-CD/blob/476f24974d29ad6c6fe03df4629939689f759320/models_RepH/Simulation/CTH_Rep/results/c4_grad.csv)
- [cth_geometry.py](https://github.com/YuqiWang-code/CASA-CD/blob/476f24974d29ad6c6fe03df4629939689f759320/models_RepH/Code/model/layers/cth_geometry.py)
- [cth_rep.py](https://github.com/YuqiWang-code/CASA-CD/blob/476f24974d29ad6c6fe03df4629939689f759320/models_RepH/Code/model/layers/cth_rep.py)
- [calibrate_cth.py](https://github.com/YuqiWang-code/CASA-CD/blob/476f24974d29ad6c6fe03df4629939689f759320/models_RepH/Code/tools/calibrate_cth.py)
- [check_reph_v6.py](https://github.com/YuqiWang-code/CASA-CD/blob/476f24974d29ad6c6fe03df4629939689f759320/models_RepH/Code/tools/check_reph_v6.py)
- [C5 合成度量仿真](https://github.com/YuqiWang-code/CASA-CD/blob/476f24974d29ad6c6fe03df4629939689f759320/models_RepH/Simulation/CTH_Rep/c5_metric.py)
- [成本统计](https://github.com/YuqiWang-code/CASA-CD/blob/476f24974d29ad6c6fe03df4629939689f759320/models_RepH/Code/tools/cth_cost.py)
- [训练入口](https://github.com/YuqiWang-code/CASA-CD/blob/476f24974d29ad6c6fe03df4629939689f759320/models_RepH/Code/train_CASA.py)

本地执行者先读取 Run6 的服务器冻结 runtime、run_manifest、每项任务 `source_code.tar.gz`（若存在）、完整 train.log、best_model/last checkpoint、真实标定文件及实际 argv。记录工作源码与运行源码差异。不得用当前工作代码覆盖解释历史任务；没有的材料标注缺失，不能自行补造。Run5 已有40K负向证据可引用，但不可与 Run6 8K F1 直接比较。

### 1.2 P1 验证集 F1（%，seed=2333，目标8K）

| arm（Run6 原名） | LEVIR F1 | SYSU F1 | LEVIR ΔCTRL (pp) | SYSU ΔCTRL (pp) |
|---|---:|---:|---:|---:|
| none | 90.7289 | 80.8855 | — | — |
| e-metric-fixed | 90.9082 | 80.8049 | +0.1793 | −0.0807 |
| e-metric-plain | 90.8581 | 81.1939 | +0.1292 | +0.3083 |
| e-metric-rep | 90.9238 | 81.4195 | +0.1949 | +0.5340 |
| h-metric-fixed | 90.8940 | 80.8116 | +0.1651 | −0.0739 |
| h-metric-plain | 90.8007 | 81.6959 | +0.0718 | +0.8104 |
| h-metric-rep | 90.8911 | 80.6995 | +0.1622 | −0.1860 |

| 对照 | LEVIR (pp) | SYSU (pp) |
|---|---:|---:|
| H-Plain − E-Plain | −0.0574 | +0.5020 |
| H-Plain − H-Fixed（实际是仅无空间核） | −0.0933 | +0.8843 |
| H-Rep − H-Plain | +0.0904 | −0.9964 |
| E-Rep − E-Plain | +0.0658 | +0.2256 |
| (H-Rep−H-Plain)−(E-Rep−E-Plain) | +0.0246 | −1.2221 |

以上按原始 F1 浮点数相减后乘100；四舍五入可能产生末位差异。不是正式 TEST 指标。原报告称只有 E-Rep 跨库同号不准确，E-Plain 和 H-Plain 相对于 CTRL 也是两库正向；只是 LEVIR 增益很小，不能据此断言可重复性。原报告的 P1 NO-GO 是其预设决策判断，不是双曲度量普遍无效的证明。

### 1.3 SYSU 的重点：Recall

| arm | Precision (%) | Recall (%) | F1 (%) |
|---|---:|---:|---:|
| CTRL | 84.774 | 77.338 | 80.886 |
| E-Plain | 84.347 | 78.268 | 81.194 |
| E-Rep | 84.097 | 78.907 | 81.420 |
| H-Plain | 84.494 | 79.077 | 81.696 |
| H-Rep | 84.310 | 77.385 | 80.699 |

H-Plain 的 Recall 相对 CTRL +1.739pp，Precision −0.280pp；H-Rep 相对 H-Plain Recall −1.692pp。上一轮 Run5 的 SYSU H-Rep 则表现为 Recall 普遍低于 CTRL。这是值得进一步核验的任务现象：双曲证据可能在减少漏检上有效，但不能从整体 Recall 推断一定改善小目标或边界。D3/D4 必须按真实标签分桶验证。

### 1.4 已有可信证据与证据边界

- 14/14 8K短训完成，按当前代码训练用 train，val 用于选模，未建 test loader；命令行帮助文字 `train on the val list only` 是过时描述，必须修复，不能据此认定本轮发生泄漏。
- CTH 初始零证据头与 CTRL 对齐，构造时 `fork_rng` 有助于保护公共权重初始化，是真正值得保留的做法。
- CTH 的分支系数可代数相加并部署，P1 CSV 中概率最大差约 1.997e-6、二值差异0（单个采样输入口径）。它不证明几何梯度充分、真正训练多分支前向加速、全部样本严格等价或部署实际开销符合报告。
- 本轮没有 P2 40K 或 test 结果，没有新的多种子波动估计。不能把 Run5 的不同结构种子方差直接当作 Run6 的显著性检验。
- C5 是合成幅度实验，不是真实数据几何可分性实验。真实 D5 尚待完成；低秩分支 `g` 在 C4 中极小梯度不等于饱和，也不等于整个8K过程失活。

---

## 2. R0：逐项解决 Run6 实现与实验问题

### 2.1 R0-1：保留历史 arm 名称，但为真正 Fixed 建立新定义

当前 `CTHGeometryLevel(spatial="none")` 仍创建 `bias` 与 `omega`，16个组×36=576个训练几何系数；因此 Run6 的 `fixed` 实际是 channel-only，而非完全固定度量。

新版本不覆盖旧 arm 的含义，旧 checkpoint 仍使用旧类加载。对新实验明确：

- `*-fixed`：无可学习几何参数，不计算零核卷积或零矩阵乘法，仅 Lift/相对位移及距离。证据头可学习；标定尺度固定。无 train-time 几何参数。
- `*-plain`：完整可学习形变直接参数化。
- `*-rep`：同一部署函数族的训练冗余展开。
- `cth-v6-*-plain`：Run6 原有可学习空间+李代数，保持旧公式；用于复核正向信号。若保留旧 fixed 复现，显示名必须标 `CTH-v6-Channel`，不叫 TrueFixed。

对于旧权重做“Fixed 消融”，设几何核、b、Ω 全为0，复用旧 evidence 与 backbone，只代表后验去除几何学习，不是重新训练的真正 Fixed；两种结果严格分开。E 路径共享平移 b 在差分中完全抵消，是不可辨识参数，旧版只作历史复现，不将其参数计作有效自由度；新 MCS 不含 b。

### 2.2 R0-2：纠正任务梯度诊断

`tools/check_reph_v6.py` 默认调用 `model()` 得到概率，又传入 `binary_cross_entropy_with_logits`；它还使用 last checkpoint，在不清零的多个 batch 上累积梯度，反复统计累计梯度平方，最后得到的量既非单 batch 梯度，也非严格平均梯度。报告把这类结果当作训练任务梯度是不充分的。

修复建议：新增独立 `tools/diagnose_cth_v7.py`（历史工具可修正并保留版本说明），从 manifest 重建对应冻结模型，选择 best/last 两个 checkpoint 分别执行。训练集上选固定样本列表，eval 模式保持 BN 不变但开启 autograd；另在独立复制模型上测 train 模式真实训练梯度，明确两者口径。真实损失复用 `train_CASA.py` 四级 BCE+Dice 实现，raw logits 通过 `forward_logits` 或真实训练接口获得。不能只对第一级概率做 BCEWithLogits。

```python
# 伪代码：调用本项目真实损失函数，不自行改变损失权重
for batch in batches:
    model.zero_grad(set_to_none=True)
    logits = model.forward_logits(a, b)
    loss = actual_four_level_loss(logits, label)
    loss.backward()
    for name, p in model.named_parameters():
        if p.requires_grad:
            # 记录 grad is None、L2、RMS、max、finite、参数范数
            record_batch_grad(name, p)
```

若需要平均任务梯度，明确是 `mean(norm(g_batch))`、`sqrt(mean(||g_batch||²))` 还是 `norm(mean(g_batch))`，三者不得混用。按几何主核、各方向分支、b、Ω、f/g、evidence 分项报告；除 L2 外提供每系数 RMS、实际优化更新量、训练后有效生成元范数、分支输出和消融。使用真实训练轨迹或冻结权重的短复制训练，不能拿单次随机梯度非零判定有效。

### 2.3 R0-3：尺度校准修复

Run6 使用 pretrained encoder 的全元素 RMS（LEVIR 0.789/0.514，SYSU 0.659/0.412，报告值）直接乘特征。这虽然只访问 train，但不等同于控制每组空间坐标模长。

新 MCS 的尺度固定为：

\[
s_l=\operatorname{clip}(r_* /(Q_{.95}(\|F_{l,g,p}\|_2)+\varepsilon),s_{\min},s_{\max}).
\]

默认 `r_*=1`，`eps=1e-8`，`s_min=1e-3, s_max=10` 为数值防护；出现触及防护边界须报告原因，不得静默接受。仅使用训练集固定样本（先1024对，若分布估计不稳定扩展至全 train），预训练骨干 eval，A/B 共同统计每层每组每位置的 d=8 模长，不合并两个尺度，不取整幅图 L2。训练标签不参与尺度估计。用确定性抽样或分批分位数估计，记录实际方法、样本名、样本数及误差；不要每轮自动更新 s。

输出 `scale_manifest.json`：dataset、split、encoder 权重来源、层索引/通道/尺寸、目标模长、量化统计、s、是否 clamp。E/H 全部 MCS 臂共享同一份标定文件。对于旧 CTH 复核，先保持历史 RMS 乘法不变（重现旧结构），新尺度作为独立 I1 对照，不把修复后差异混称为原版结果。不要把已训练模型的尺度替换后所得 F1 当作公平新模型训练成绩。

训练后分别记录 train/val 的实际输入模长 p50/p90/p95/p99/max，几何半径 `asinh(||z||)`，位移及梯度分位数。0.5、1、2 三个目标只用于 train-side 机制/数值比较；默认1锁定，除非有明确的数值或可分性证据才预先确定另一个目标。不能通过 test 或反复搜索 val F1 选择尺度。

### 2.4 R0-4：统一训练数值口径和初始化

Run6 `torch.backends.cudnn.allow_tf32 = args.cth_arm == "none"` 导致 CTRL 开启 TF32 而 CTH 关闭；下一轮所有核心臂统一关闭 cuDNN 与 CUDA matmul TF32，`torch.set_float32_matmul_precision('highest')`，记录 cudnn benchmark/deterministic 及 AMP 状态。默认 FP32，不强迫所有运算永久 FP64；几何核使用 FP32，必要时局部 FP64 作为经验证的稳定实现对照。部署严格比较也使用同一设定。禁止不同 arm 分别启用 AMP、TF32 或不同 batch 以补偿速度。

公共骨干/TAR/DCR/head 权重逐张量比对：同一 seed 初始化应完全一致。继续使用 `fork_rng` 或独立局部 RNG 生成新增分支参数、零头。数据采样、worker、几何增强 RNG 与模块构造隔离；记录前若干 batch 的 sample ids/增强参数，检查相同 seed 的配对序列。相同 seed 并不保证 CUDA 全确定，记录剩余非确定性，不宣称逐步位同。所有新训练由 MobileNetV2 预训练开始，不加载旧探针权重；诊断不写回历史 checkpoint。

### 2.5 R0-5：部署与成本统计纠正

`verify_deployment` 现已正确取得 raw logits，并在 sigmoid 后比较概率，但通过条件仍只检查首级概率最大差≤2e-4；CSV `max_diff` 是概率差，不是 raw logits。新增逐级记录（四级 raw logit、概率、二值翻转）、真实输入覆盖、重建/保存/加载和设备迁移，不能改写历史结果。原有 strict_fp32_fold_v1 门槛继续满足，新增 MCS 独立模块 FP64/FP32 检查与整网 logits 目标见第9章。

`cth_cost.py` 仅 hook `nn.Conv2d/Linear`，漏掉功能卷积、einsum、几何逐元素操作。按当前32²×4组、16²×12组，H-Plain/Rep 有效组像素数合计7168，两个时相环境 DW 9坐标×9槽共1,161,216 MAC、Ω 8×8乘法共917,504 MAC、64维证据头458,752 MAC，总计2,537,472 MAC（不含其它几何运算），远多于报告458,752；这是计算量修正而非实测时间。若实现方式变更，按实际图重算。

Run6 每16组理论紧凑几何720系数（9+8+28），实际 deploy `om` 保存完整8×8矩阵，几何为16×(9+8+64)=1296个浮点数，另有2个尺度 buffer、1024个证据头权重，合计2322个浮点部署资产。训练 Fixed/Plain/Rep 总 parameter numel（含冻结 f）=1600/1728/2144；Rep 真正可训练数=2000，冻结 f=144。旧 E 的 b 对距离无影响，H 旧 Fixed 的 b/Ω 初始一阶不可辨识。不能用报告中的独立自由度代替实际存储。新方案第8章重新计数。

### 2.6 R0-6：修订报告、采集及验收口径

Run6 结论中的 `μ`、CF-RELU、每组32维、混合距离、特殊 ρ 槽核等描述与公开源码不一致：当前实现为 direct Lorentz lift、局部回缩、8维组、纯平方双曲距离、主/水平/垂直/对角零和核、低秩生成元。不得沿用这些无实现支撑的描述。应保留原始历史报告并追加更正说明，冻结实际 runtime 后核实是否确实同一代码；如果运行版本不同则按运行证据解释。

C5 的随机合成斜率约2只是平方距离局部二次性，不说明真实数据度量退化。C4 `grad > 0` 不能作为充分学习能力标准。测试 `test_spatial_kernel_zero_sum_and_center` 当前取 `[0,0]` 而非 `[1,1]`，且 `center == -rest` 对任意槽均等价于总和零，不能验证中心和方向支持；修复为直接检查中心负和、显式每个槽及分支支持位置。新增独立 dense/几何参考、实际训练初始化的梯度、部署重载测试。对于 CTH `squared_distance_stable` 小 h Taylor 三次项，正确展开是 `2h - h²/3 + 4h³/45`，原 `h³/45` 在阈值1e-4下影响很小，但新实现按正确公式，不必为此重训历史任务。

### 2.7 R0-7：旧遗留任务与资源调度

检查 Run6 对上一轮 R0、D1–D4 的执行记录。尚未完成的 Run5 原始曲线/半径/消融，只补足与本轮机制直接相关的部分，不重复训练旧30组。旧 Strain 仍有中心核 stub、Boost 时间分量、双零低秩、尺度及同族对照缺陷：本轮不启用其旧 arm，不需要把所有历史变体重写；将它标记为冻结历史实现。新 MCS 使用独立正确的对称形变，不复用错误的 `StrainLocal`。如其他代码路径继续调用旧 Strain，应明确隔离并加防止误启动的检查，而非默默改变旧 checkpoint 语义。

保存本次 R0 对照清单，每项附源码位置、验证结果、是否影响历史训练、尚缺证据。完成后新训练源码冻结，避免再次用不断更新的工作代码解释已运行实验。

---

## 3. D1–D6：已有14组权重的机制诊断

### 3.1 样本、数据与复用原则

用 Run6 全部14个 best checkpoint 做性能和证据诊断，必要时加 last（保留原始训练状态），先重点 SYSU 的 CTRL/E-Plain/E-Rep/H-Plain/H-Rep，LEVIR 同组作跨库验证。训练集固定抽样1024对作为诊断/拟合样本，val 固定至少256对作为初步分析，正式复核全 val；资源受限时先256 train/128 val，明示抽样名单，不能挑最容易看到效果的图。所有方法同一批样本，按原始场景/连通区域分层（能取得原场景 ID 时），不把相邻像素当独立统计样本。train 用于拟合诊断头、尺度与设计，val 用于阶段比较；禁止访问 test。

对每对图像缓存或流式统计两级骨干 A/B 特征（32×32×32，16×16×96）、原 TAR T、CTH 几何变换前后张量、分组原始 d²、log1p 证据、64维 residual、decoder 输入及预测概率。若缓存较大，优先分批流式汇总、只保留有限固定样本供图示。标签下采样须同时保留覆盖率和原始尺寸，避免小目标消失后误判几何失效；硬标签采用固定面积覆盖阈值0.5并记录消失数，连续覆盖率用于补充分析；最终 F1 始终在256×256标准标签上计算。

### 3.2 D1：真实 Fixed 与几何可分性

在同一个冻结 CTRL encoder 输出上直接计算 E/H 原始距离，在同一尺度、同一组、同一真实标签下比较。分别提供每组 AP/AUROC、固定聚合（均值或 train 拟合的线性头）后的微平均 AP/AUROC、含无变化图像的像素微平均。宏平均 AP/AUROC 对无正例/无负例图像采用明确口径并报告样本数，不能用空场景 AP=0 混入另一方法而制造差异。使用 sklearn 或经人工小样本核验的指标函数；AUC ties 正确处理。保持方向为距离越大越可能变化，不以反转分数掩盖失败。

同时比较 CTH 已学习几何前/后距离，分组标准化只用 train 统计。E/H 的同一个 checkpoint 特征与各自训练后特征是不同问题：前者隔离几何表达，后者含端到端 encoder 改变，不可混为一谈。分别记录。此阶段的 E/H 真 Fixed 探针不是端到端重新训练的 Fixed arm，后者在 P1-A 补齐。

### 3.3 D2：分支贡献与参数可辨识性

对每个 H-Plain/H-Rep 复制模型，在不重训、不改动原模型的 eval 模式下做以下单变量干预：全部 CTH residual 置零；空间核置零；b 置零；Ω 置零；低秩贡献置零（保留主生成元）；方向展开单独移除（有实际参数时）；两个尺度分别关闭。E 对照执行匹配干预。记录 val F1/IoU/Precision/Recall、AP、概率改变、原始 evidence 与 residual 改变。分支移除的幅度不等是重要混杂，补充对总有效核进行小幅缩放的对照。后验消融受训练后协同适应影响，只是局部机制证据，不代替重新训练消融。

输出 b、Ω、A_aux、有效 K、f/g 的范数及相对初始变化；每个分支输出的局部位移量、两时相距离变化率、真实梯度 RMS 和参数更新 RMS。记录 E 的共享 b 消失这一解析事实作为单测，不据其梯度0判定整体模型失败。H 的中心生成元在零空间更新与恒等初始化下第一阶距离梯度0也是预期，不应把浮点残差当学习信号。

### 3.4 D3：漏检、误检、边界及完整性

在原始256标签上分析 SYSU H-Plain 相对于 CTRL、E-Plain、H-Rep 的预测差异。对所有模型共用固定分桶：真实变化连通区域面积（建议 1–16、17–64、65–256、>256像素，先 train 检查样本量，必要时合并稀有桶）、GT 边界内外2像素带、区域内部、背景。提供区域 Recall/像素 Recall、固定 IoU 条件下的目标命中率、Boundary F1（明确容忍距离）、每桶 TP/FP/FN 与样本数。背景误检分布按场景类型可补充人工少量审查，不凭视觉猜测类别。用固定0.5预测阈值，不针对模型/桶调阈值。比较 H-Rep 是否主要损失 H-Plain 的弱变化/小目标召回；若无法定位，保留不确定性。

### 3.5 D4：几何半径、方向与尺度漂移

按两个实际层分别统计 `r=||sF||`、`rho=asinh(r)`、双时相半差与中点半径，变换前后距离分布，按 true change/unchanged 和半径分位桶统计 AP、Recall、背景 FPR。分解 `delta_z` 相对于中点空间方向的径向/正交成分；比较 radial compression 与真实标签关系。只有真实数据支持“径向主要对应外观干扰”时，才把该现象写成机制解释；否则仅为待验证假设。同步检测高半径/近相同点距离的消减误差、零截断比例和梯度有限性。

### 3.6 D5：与 TAR 的冗余及独立信息

不只报告距离与 TAR 差分的全局 Pearson。对相同分辨率的原始 E/H 距离、简单 `abs(A-B)` 组均值、TAR difference（若该运行确实提供该张量）及 TAR 64维 T，计算 Spearman/分桶相关和基于 train 拟合的轻量冻结探针：T-only、metric-only、T+E、T+H。共享相同样本、固定探针结构和参数预算（T+metric 增加输入维度，补充匹配参数的 T-only 对照或对 T 做同样降维）；按独立 val 比较 AP/F1/Recall。可用 train 拟合线性 logistic 或小型1×1头，不能在 val 拟合头或权重。T+H 优于 T+E 才支持双曲的增量信息，单独 H AP 高不自动表示与 TAR 互补。后验将 residual 置零的整网指标作为另一证据。

### 3.7 D6：曲线与真实梯度复核

从 train.log/last.pth/epoch event 恢复实际 steps、每 epoch train loss/val F1/Recall/Precision、best/last、LR、grad、运行版本。Run6 SYSU best epoch 约6–7（以索引口径标注），LEVIR 多在短训末端；与 Run5 SYSU 早期 best 现象一致，但不能仅据 best epoch 断言过拟合。比较 train/val 曲线与相同 epoch/step 的候选，验证 H-Plain 的提升是否存在于连续多个 epoch 而非一个偶然峰值。必要时对同样的 train/val 小批分别执行 R0-2，报告实际梯度而非旧错误 BCE。

输出：`diagnostics/d1_metric.csv`、`d2_ablation.csv`、`d3_regions.csv`、`d4_radius.csv`、`d5_complement.csv`、`d6_curves.csv`、`sample_manifest.json` 与 `D_summary.md`。如果旧 checkpoint 缺失、运行源码不一致或完整曲线无法恢复，写明缺项，不用模拟数据冒充。

---

## 4. 为什么改成 MCS：本轮数学根因

采用时间正号约定 \(J=\mathrm{diag}(1,-I_d)\)，\(\langle X,Y\rangle_J=X^\top JY\)，未来单位双曲面 \(\mathbb H^d=\{(t,z):t>0, t^2-\|z\|^2=1\}\)。检查实际仓库 `mink_inner/q_form` 使用的符号约定，不混用负号版本。

### 4.1 共享李代数生成元与距离学习的一阶限制

CTH 的共享中心生成元 \(A^\top J+JA=0\)。公共变换 \(G=\exp(A)\) 是 Lorentz 等距变换，\(d_L(GX_A,GX_B)=d_L(X_A,X_B)\)。旧 CTH 使用回缩而非严格矩阵指数；但在恒等点且空间更新为零时，\(Y_i(\epsilon)=X_i+\epsilon AX_i+O(\epsilon^2)\)，因而

\[
\frac{d}{d\epsilon}\langle Y_A,Y_B\rangle_J\bigg|_0=X_A^\top(A^\top J+JA)X_B=0.
\]

平方距离在该点的方向导数也为0（包括相同点的连续延拓）。这不意味着有限回缩永远等距，也不意味着空间核已经非零时 A 没有梯度。它准确说明原中心生成元在初始共享距离任务上缺乏一阶辨识能力。

原 C4（随机合成任务）中，证据头启动后的 step1 主空间核梯度3.3836e-4，b 3.3971e-13，Ω 3.6402e-13，g 5.4358e-13；step2 分别约3.2485e-5、9.4264e-9、5.7363e-9、7.2097e-9。相差多个数量级符合上述推导。这里不能称为训练饱和；也不能由两步梯度推断全部8K过程。需要 D2/D6 的真实数据证据。

欧氏共享 b 对距离完全抵消；共享 Ω 为反对称，\(\|(I+\epsilon\Omega)\delta\|^2=\|\delta\|^2+\epsilon^2\|\Omega\delta\|^2\)，同样没有一阶项。原固定 f 的低秩 \(fg^\top J-gf^\top J\) 关于 g 是线性的，只是改变部分有效系数的优化权重，不是两个可学习因子产生的非线性展开。

### 4.2 下一轮机制假设

不再试图让公共等距生成元学习不同距离，而是直接在**成对特征的双曲中点局部坐标系**中对相对位移施加对称非等距线性形变。它具有通常非零的距离一阶导数，能表达方向选择性伸缩；同时在形变之前建立双曲相对参考系，形变之后重建合法双曲点。多分支只作用于可线性合并的形变矩阵，共享中点/读出不折叠。

它是否能够减少伪变化、保留弱变化、改善分离程度，是研究假设，不是由公式直接推出的任务结论。特别注意：中点局部空间坐标依赖选定的参考标架；固定的学习矩阵一般不与任意 Lorentz 等距变换后的标架旋转交换，因此不能宣称整个 MCS 任意等距等变。交换 A/B 不变性可严格证明。

---

## 5. MCS-Rep 数学定义（唯一首版主方案）

MCS = Midpoint-Centered Strain Re-parameterization，双曲中点参考系非等距形变结构重参数化。与 Run5 旧 Strain 的区别：不对单时相点的空间坐标直接施加全局原点的径向更新，不需要 b/Ω/空间零和核，不把形变放在 TAR 后面；直接作用于两时相之间的几何位移。不要在首版加入额外空间卷积、频域、注意力、loss 或动态专家。

### 5.1 输入与尺度

第 l 层双时相特征 \(F_A,F_B\in\mathbb R^{B\times C_l\times H_l\times W_l}\)，原生通道32和96，分组 d=8，组数4和12。以下公式逐位置、逐组成立。定义 \(z_i=s_l F_{i,g,p}\)，\(s_l>0\) 为训练集固定标定尺度，A/B 共用。Lift：

\[
X_i=(t_i,z_i),\qquad t_i=\sqrt{1+\|z_i\|^2}.
\]

### 5.2 几何中点和相对位移

\[
M=\frac{X_A+X_B}{\sqrt{\langle X_A+X_B,X_A+X_B\rangle_J}}=(m_t,m_z),\qquad \Delta=\frac{X_B-X_A}{2}=(\delta_t,\delta_z).
\]

分母 \(\sqrt{2+2\langle X_A,X_B\rangle_J}\ge2\)。由于两点 Minkowski 范数相同，\(\langle M,\Delta\rangle_J=0\)。将 M 送往原点的标准 Boost：

\[
B_M=\begin{pmatrix}m_t&-m_z^\top\\-m_z&I+m_zm_z^\top/(1+m_t)\end{pmatrix},\qquad B_M M=O=(1,0).
\]

\[
v=[B_M\Delta]_s=\delta_z+m_z\left(\frac{m_z^\top\delta_z}{1+m_t}-\delta_t\right)=\boxed{\delta_z-\frac{m_z\delta_t}{1+m_t}}.
\]

后一个闭式利用切正交性，减少运算；不能漏掉 \(\delta_t\) 项。两时相在此标架中的点是

\[
B_MX_A=(\sqrt{1+\|v\|^2},-v),\quad B_MX_B=(\sqrt{1+\|v\|^2},v),\quad \|v\|=\sinh(d_L(X_A,X_B)/2).
\]

对于相同输入 A=B，\(v=0\)。交换输入时 M 不变、v 取反。若两点具有相同 t，则 \(\delta_t=0\)，v 恰为普通空间半差；双曲表示的优势必须来自具体径向修正或非线性读出，不能只因使用 Boost 宣称额外信息。中点参考系并不凭空产生新观测，它重新组织已有 A/B 信息。

进一步：若在非零共同背景处做微小变化，direct lift 的局部度量为

\[
ds^2=\|dz\|^2-\frac{(z^\top dz)^2}{1+\|z\|^2}.
\]

径向变化有压缩而正交变化保留；这可能抑制光照幅值变化，也可能损害真实径向弱变化。D4/M5 必须区分，不能预设抑制就是好事。

### 5.3 非等距形变与完整双曲点重建

\[
W=I+S,\qquad S=S^\top,\quad v'=Wv.
\]

\[
Y_A=B_M^{-1}L(-v'),\qquad Y_B=B_M^{-1}L(v'),\qquad L(u)=(\sqrt{1+\|u\|^2},u).
\]

重建保证未来单位双曲面合法性（精确实数运算下）。两个点的中点仍为 M。其距离平方可直接写为：

\[
D_H=4\operatorname{asinh}^2(\|Wv\|).
\]

推导：两局部点内积 =1+2\|Wv\|²，\(\operatorname{acosh}(1+2q)=2\operatorname{asinh}(\sqrt q)\)。生产前向使用闭式，无需显式构建 Y_A/Y_B；调试与几何验收保留独立显式重建。严格说这是在双曲中点标架上的成对几何变形，不是独立逐点的全局 Lorentz 等距映射；输入对依赖的 Wv 距离未证明三角不等式，称“几何判别量/成对度量证据”，不宣称严格全局 metric。W 可能奇异或有负特征值；其距离只依赖 WᵀW，不承诺正定。监测 W 的特征值、奇异值及条件数，若需要 SPD 约束作为独立迭代而非偷偷加入首版。

### 5.4 一阶学习性质

令 \(W=I+\epsilon S\)，\(r=\|v\|>0\)，则

\[
\left.\frac{dD_H}{d\epsilon}\right|_0=\frac{8\operatorname{asinh}(r)}{r\sqrt{1+r^2}}v^\top S v.
\]

其系数在 r→0 时趋于8；v=0 时整体导数0。对于一般对称 S 与非零 v，该值可非零；反对称 S 的二次型恒为0。该性质解决旧 CTH 恒等初始化的共享李代数一阶限制，但不保证每一真实 minibatch 的每个参数梯度都非零，不保证训练后精度提升。

对 W 的一般梯度为 \(\nabla_W D_H = 8\operatorname{asinh}(r')/(r'\sqrt{1+r'^2}) (Wv)v^\top\)，\(r'=\|Wv\|\)；对称参数化需使用相应对称化/上三角映射梯度。欧氏对应 \(D_E=4\|Wv_E\|^2\) 的方向导数为 \(8v_E^\top S v_E\)。

### 5.5 欧氏对照与读出

欧氏位移严格匹配尺度：\(v_E=s_l(F_B-F_A)/2\)，不是不缩放的输入。E/H 两族分别使用同维 W、同样的训练展开、同一 evidence 头结构与初始化：

\[
D_E=4\|Wv_E\|^2,\qquad C_E=\log(1+D_E/s_l^2),\qquad C_H=\log(1+D_H/s_l^2).
\]

输出每组一个标量，形状 `[B,G,H,W]`。固定 CTH v6 的 log1p 证据形式；不额外做 BN 或门控。E 的缩放在上述公式中抵消（无 bias 的线性 W），H 的 s 会改变几何曲率相对特征尺度，这是预期。另提供下述轻量机制对照以区别“中点位移”与“asinh 读出”：

| 输入相对位移 | 读出 4q | 读出 4asinh²√q |
|---|---|---|
| 欧氏 v_E | E-MCS（主 E 对照） | E-SoftRead（非双曲的相同压缩读出） |
| 双曲 v | H-Chord（双曲局部半弦平方） | H-MCS（主 H 候选） |

四者都对 `D/s²` 使用 log1p，W 与预算匹配。先在冻结 train/val 探针上做2×2，必要时将 E-SoftRead 与 H-Chord 加入真实短训。尤其在 Fixed 且同一组尺度固定时，H-Chord 与 H-MCS 是单调映射，单组 AP 排序理论相同（数值 ties 除外）；多组融合或训练梯度仍可不同。不要把单调读出变化本身当作新增几何判别信息。

### 5.6 数值稳定实现

- 计算 \(t_A,t_B\) 后使用 `dt = ((zB-zA)*(zB+zA)).sum()/ (tA+tB)`，避免相近大 t 相减。注意这里 dt 是完整差；进入 \(\delta_t\) 时再除2。
- 中点归一化可用 `h=0.5*(||zB-zA||²-dt²)`，`den=sqrt(4+2*h)`，再算 `M=(XA+XB)/den`。必须检测 h 的负值幅度、比例、半径范围和 `den` 正性；只允许浮点误差范围内的小负值 clamp，不允许严重非法值静默归零。高半径诊断使用 FP64 直接 Minkowski 参考或下面正项分解，必要时局部 FP64/更稳的实现。
- 稳定参考：\(h=2\sinh^2((\rho_A-\rho_B)/2)+\tfrac12 r_A r_B\|e_A-e_B\|^2\)，\(r_i=\|z_i\|,\rho_i=\operatorname{asinh}(r_i),e_i=z_i/r_i\)。零半径角项为0；若用于可微生产前向，必须额外检查 r=0 的梯度，不能用不连续方向 mask 偷换导数。优先保留有界输入下的简单闭式，只有稳定性测试支持时才采用更复杂的分解。
- 不直接对 q=0 计算 `sqrt(q)` 再平方导致 0×∞ 梯度。使用 q=\(\|Wv\|^2\) 的小量 Taylor：

\[
4\operatorname{asinh}^2\sqrt q=4q-\frac43q^2+\frac{32}{45}q^3+O(q^4).
\]

  建议 q<1e-4 走 Taylor，regular 路径在 sqrt 前用 `q.clamp_min(q0)`，确保 `torch.where` 未选分支也有有限导数。q 由平方和得到，不需要用大数相减。极大输入、完全相同输入、全零输入、单边零、径向近邻、交换 A/B、W 接近奇异、FP32/FP64 均要覆盖。
- 不引入人为截断所有大半径特征、每像素独立的强行归一化或 loss trick。若实际数据不稳定，I1 先检查尺度，再采用可解释的有界形变，保持 E/H 对照一致。

### 5.7 已独立完成的数学核查（非生产验收）

本任务书生成时用 NumPy FP64、seed2333、1000对随机8维特征（每坐标标准正态×0.5），随机对称 T，W=I+0.03T，对闭式与显式9×9 Lorentz Boost、逆 Boost 重建比较：

| 项目 | 最大绝对误差 |
|---|---:|
| 形变后局部位移 vs 显式 Boost | 6.6613e-16 |
| 重建两点双曲面约束 | 4.8850e-15 |
| 闭式 D_H vs 重建后 acosh 内积距离平方 | 4.4409e-15 |
| W=I 的闭式 vs 原始距离平方 | 3.5527e-15 |
| 对称形变一阶导数 vs 中心差分（ε=1e-6） | 2.2554e-9 |

这仅验证普通半径下公式的一致性和导数，不是完整 MCS 代码、训练任务、真实 FP32、折叠部署或精度验收。M1–M6 必须在本地生产源码中独立执行。

---

## 6. 结构重参数化：同函数族、同起点、有效梯度

### 6.1 Plain 与 Rep

每组对称主形变 \(S_0\) 由 d(d+1)/2=36个上三角独立参数生成。`sym_from_upper` 直接将上三角元素复制到下三角（对角只写一次），不要先填一半再乘0.5导致非对角实际系数减半。Plain：

\[
W_P=I+S_0.
\]

Rep：

\[
W_R=I+S_0+\alpha aa^\top,
\qquad a\in\mathbb R^8,\ \alpha\in\mathbb R.
\]

\(a\) 和 \(\alpha\) 均可学习。\(\alpha\) 允许正负；低秩分支可学习某方向的放大/压缩。完整 S0 在两臂都存在，所以部署函数族相同（任意对称 W），不是把对角 Plain 与可产生非对角矩阵的 Rep 作不公平对照。首版仅 rank1，不叠加多个秩或额外空间分支。

初始化：S0=0；a 以独立局部 RNG 生成每组非零单位向量；α=0。W 初始严格 I。若所有因子均零会导致死分支；若冻结 a 则退化为固定方向的线性过参数化，不能等同于本轮方案。a 的每个坐标均参与前向，无人为丢掉第一个坐标。

初始 α 的几何距离导数与 \((a^\top v)^2\) 成比例，一般可非零；a 的梯度初始因 α=0 为0，这是数学预期。证据头 Wc=0 时，整网几何分支初始还受到输出门控，见第7章。测试正确的激活次序，而不是强制每个参数第一个 step 都非零。

### 6.2 精确折叠

训练可显式计算 `v + S0v + alpha*a*(aᵀv)`，分支相加后统一进入平方范数/asinh/证据头；部署冻结成

\[
W^*=I+S_0+\alpha aa^\top,
\quad v'=W^*v.
\]

训练显式分支与部署单矩阵实数严格等价。训练阶段若为效率直接构造 W 再 matmul，数学与梯度相同，但不应冒充执行了多个独立几何变换；这只是折叠前向、展开参数化。实现显式分支参考及独立 deploy 类，实际训练路径在 manifest 标记。矩阵合并只能在固定输入 v 的同一位置、同一组、同一坐标系下进行；分支内不插入不可折叠非线性。绝不将各分支分别计算距离再相加（一般不能折叠）。

同样可以形式上保存 \(G=W^\top W\) 并计算 \(v^\top Gv\)，但首版部署保存 W 并取 `||Wv||²` 更易保证非负数值。G 为 PSD，G 与 W 并非可唯一识别（符号/谱退化）；不宣称学习到唯一的物理形变矩阵。若研究 G-packed 为后续等价存储方案，独立验证数值、输出、MAC与速度，不能混入训练机制判断。

### 6.3 重参数化优化机制与必要控制

Rep 并未新增部署表达能力；它的潜在价值来自参数化改变的优化路径。以 Frobenius 内积下的对称有效梯度 \(G_S\) 为例：

\[
\partial_\alpha L=a^\top G_Sa,\qquad \partial_aL=2\alpha G_Sa.
\]

在 SGD 初始 α=0 时，辅助项给有效矩阵更新增加一个沿 aaᵀ 的方向分量。Adam、上三角坐标和实际学习率会改变尺度，不能直接从梯度推断精度或声称 matched step。记录每步（先1–20，再每固定间隔）的 `||ΔS_eff||_F`、与负梯度的余弦、α/a 更新、低秩输出/主输出 RMS、梯度 RMS、loss 下降，比较同初始输出条件的 Plain/Rep。

若 Rep 负向：先做纯诊断 `FrozenA`（a 固定，α 可学）、`Rep-MatchedUpdate`（保持其它参数 lr/WD 相同，仅预先校准几何组学习率，使早期有效矩阵更新 RMS 与 Plain 同量级），以及 `FoldedForward`（同一个 Rep 参数化，只改变显式/合并前向；验证二者等价而非新精度臂）。不要同时改变 weight decay 和 lr；禁止用训练后直接选择最好 seed。FrozenA 与 Rep 的差异才有机会分离非线性因子适应的作用。必要时新增普通重复对称矩阵的同预算对照，避免把训练参数数量本身误判成特殊几何机制。

### 6.4 独立空间更新不混入首版

旧 CTH 正向 H-Plain 可能来源于空间更新。MCS 首版刻意移除空间核，只验证中点与方向形变；如果 D2 明确表明原空间更新有任务价值，而 MCS 无法替代，后续才考虑对相对位移场施加共享线性零和邻域更新 `v' = Wv + sum_delta k_delta v_{p+delta}`。不同像素的中点标架不同，直接混合不同局部切向位移依赖坐标选择；若主张几何一致性须引入并证明正确的平行移动，不能把普通局部卷积说成内在几何算子。该扩展不是本轮默认训练臂；先保留旧 CTH-Plain 的独立复核作为空间机制对照。

---

## 7. 网络结构与文件级改造

### 7.1 保留强基线与接入点

当前 `models_RepH/Code/model/casa_net.py` 使用共享 MobileNetV2 返回原生四级特征，Legacy `MultiScaleTAR` 进行内容/差分/局部融合，输出四级64通道，DCR 自顶向下解码。本轮只在 `features_a[1:]`、`features_b[1:]` 中索引1和2（原编码器输出索引2和3，实际需 hook 核实）接入 MCS；与当前 CTH 接入位置相同。原生4级通道24/32/96/320，尺寸64/32/16/8，MCS 只用32和96维。禁止误把 TAR 已输出的64通道送入 MCS，禁止先丢弃 A/B 再声称跨时相几何。

```mermaid
flowchart LR
 A[T1] --> E[共享 MobileNetV2]
 B[T2] --> E
 E --> FA[A 四尺度原生特征]
 E --> FB[B 四尺度原生特征]
 FA --> TAR[原始 TAR]
 FB --> TAR
 FA --> M[32和16尺度 MCS]
 FB --> M
 M --> X[分组尺度 Lift / 中点 / v]
 X --> W[对称形变 Plain 或 Rep]
 W --> D[平方距离 / log1p / 1x1]
 TAR --> F[两尺度残差相加]
 D --> F
 F --> DEC[原始 DCR 与四级预测头]
```

| 张量 | scale index=1 | scale index=2 |
|---|---|---|
| A/B native | B×32×32×32 | B×96×16×16 |
| 分组 z | B×4×8×32×32 | B×12×8×16×16 |
| 完整 Lorentz 点 | B×4×9×32×32 | B×12×9×16×16 |
| v / Wv | 同分组 z | 同分组 z |
| C | B×4×32×32 | B×12×16×16 |
| evidence WcC | B×64×32×32 | B×64×16×16 |
| TAR residual output | B×64×32×32 | B×64×16×16 |

四级 TAR 输出的0/3级保持不变。MCS 的内部 `C` 对 A/B 交换严格对称，Legacy TAR 整网未必交换严格对称（原始 concat/signed difference），因此单独验证 MCS 与整网，不强行宣称整网结构对称。零变化 `A=B` 时 C=0、无偏置 evidence=0，仍不能要求 Legacy 最终预测完全0。

### 7.2 证据头与初始化

每层 `Conv2d(G,64,1,bias=False)`，weight=0。`T_l'=T_l+W_cC_l`。固定/Plain/Rep、欧氏/双曲都使用完全相同头结构。零头保证新增分支初始输出为0，公共权重保持相同则初始预测等同 CTRL。真实梯度启动序列：

- 初始 step0：Wc 通常有梯度；几何参数梯度0（正常）。
- Wc 更新后：非退化 v、有效上游任务梯度下，S0 与 α 通常有一阶梯度；a 在 α=0 时仍为0。
- α 更新后：a 通常有梯度。若某分支一直极弱，检查数据、梯度方向与更新量；不能仅用任何梯度>0 即判定通过。若 Wc 一直为0，诊断任务梯度和证据，不立即增加辅助 loss。

### 7.3 文件计划（新增与最小改动）

| 文件 | 工作内容 |
|---|---|
| `models_RepH/Code/model/layers/mcs_geometry.py` | 分组 Lift、稳定中点半差、显式 Boost/逆 Boost 参考、平方距离 Taylor、对称矩阵构造、可选 E-SoftRead/H-Chord 诊断读出 |
| `.../layers/mcs_rep.py` | MCSMetricLevel、MCSDeployLevel、MultiScaleMCS、ARM 注册、fold/ledger、诊断接口 |
| `.../model/casa_net.py` | 新增 `mcs_arm`, `mcs_scales`；与 CTH/LA/Strain/Reph 非 Legacy/context 模块互斥；保持基线初始化、forward_logits/predict，接入 TAR residual；switch_to_deploy |
| `models_RepH/Code/train_CASA.py` | 新参数与 manifest；统一 TF32；MCS 几何和 evidence 的 wd=0；部署检查、正确 probe 元数据及 step 日志；修复 val-only 帮助 |
| `.../tools/calibrate_mcs.py` | train-only 每层分组 p95 标定，不复用错误 RMS 文件 |
| `.../tools/diagnose_cth_v7.py` | R0 修复后的 D1–D6，对旧冻结 runtime 执行 |
| `.../tools/diagnose_mcs.py` | 新版任务梯度、证据、特征可分性、分支消融、曲线、错误分桶 |
| `.../tools/profile_mcs.py` | 实际存储、完整已知 MAC 及逐元素开销、延迟/显存/吞吐 |
| `.../tests/test_mcs.py` | M1–M6 的硬验收及网络集成、部署序列化测试 |
| `models_RepH/Simulation/MCS_Rep/` | `m1_geometry.py ... m6_controls.py`, `run_all.py`, `results/`, `figures/`, README |
| `train_scripts/CASA-RepH/Run7_MCSRep/` | pipeline.py、run_one.sh、jobs_P1A/P1B/P2.json、collect.py、analyze.py、eval_locked.py |
| `models_RepH/docs/temporary/RepH/RepH_v7_MCS-Rep_结论.md` | 本轮实施、真实运行快照、所有结果、负向证据、结论 |

历史 `cth_geometry.py/cth_rep.py` 保持旧 arm 语义。可以新增可复用稳定函数，但不得让旧 checkpoint 静默变为不同函数。`--mcs-arm none` 必须与同一快照 Legacy 对齐；原 `--cth-arm` 可用于复现。严格拒绝不兼容组合，避免增加无用配置开关。建议按 `mcs-e-fixed`, `mcs-h-fixed`, `mcs-e-plain`, `mcs-h-plain`, `mcs-e-rep`, `mcs-h-rep` 命名；读出2×2及匹配步长只在确认要运行时增加专用 arm。不可用默认参数隐式开启其它组件。

### 7.4 核心实现草案（接口与公式参考）

以下代码是实现草案，实际需适配项目 tensor 布局、dtype/device、训练接口，完成 M1–M6 后才允许用于服务器。

```python
# mcs_geometry.py, [B,G,d,H,W], d=8, time axis dim=2
import torch

def midpoint_half_displacement(za, zb):
    ta = (1 + za.square().sum(2, keepdim=True)).sqrt()
    tb = (1 + zb.square().sum(2, keepdim=True)).sqrt()
    dz = zb - za
    sz = zb + za
    tsum = ta + tb
    dt = (dz * sz).sum(2, keepdim=True) / tsum
    h_raw = 0.5 * (dz.square().sum(2, keepdim=True) - dt.square())
    # Record and check h_raw in diagnostic / tests; clamp only roundoff.
    den = (4 + 2 * h_raw.clamp_min(0)).sqrt()
    mt, mz = tsum / den, sz / den
    v = 0.5 * (dz - mz * dt / (1 + mt))
    return v  # optional diagnostics: mt,mz,h_raw

def d2_from_q(q):
    q0 = 1e-4
    regular = 4 * torch.asinh(q.clamp_min(q0).sqrt()).square()
    small = 4*q - (4/3)*q.square() + (32/45)*q.pow(3)
    return torch.where(q < q0, small, regular)

def sym_from_upper(p, d=8):
    # p: [G, d(d+1)//2]; actual coefficients, no factor 0.5
    ij = torch.triu_indices(d, d, device=p.device)
    m = p.new_zeros(p.shape[0], d, d)
    m[:, ij[0], ij[1]] = p
    m = m + m.transpose(-1, -2) - torch.diag_embed(m.diagonal(dim1=-2, dim2=-1))
    return m

def apply_matrix(w, v):
    return torch.einsum('gij,bgjhw->bgihw', w, v)
```

`d2_from_q` 的未选分支对于极大 q 可能因 q³ 溢出，生产版应让 Taylor 使用 `q_small=q.clamp_max(q0)` 或仅在有效范围计算，避免无效分支反向 NaN；上述草案先强调数学形式。`h_raw` 监测需要按实际运行成本采用调试/定期统计而非每一步同步 CPU。所有非法有限性/半径检查在验收脚本强制执行。

```python
# mcs_rep.py core
# each level, family in {'e','h'}, mode in {'fixed','plain','rep'}
za = fa.reshape(B, G, 8, H, W) * scale
zb = fb.reshape(B, G, 8, H, W) * scale
v = midpoint_half_displacement(za, zb) if family == 'h' else (zb - za) * 0.5
if mode == 'fixed':
    u = v
else:
    S0 = sym_from_upper(self.upper)
    u = v + apply_matrix(S0, v)
    if mode == 'rep':
        a = self.a[None, :, :, None, None]
        al = self.alpha[None, :, None, None, None]
        u = u + al * a * (a * v).sum(2, keepdim=True)
q = u.square().sum(dim=2)  # [B,G,H,W]
D2 = d2_from_q(q) if family == 'h' else 4*q
C = torch.log1p(D2 / self.scale.square())
return self.evidence(C), D2  # diagnostics may expose v,u,C, but avoid retaining graphs
```

实际生产建议统一把可选读出明确配置为 `readout='hyperbolic'|'quadratic'`，默认跟 family 对应；只给需要的机制对照暴露。`scale` 必须有限正数，shape 标量，部署 buffer。上三角和 α/a 都使用与输入一致的 dtype/device，防止 GPU索引错误。若使用 `torch.where` 分支，验证梯度。不要以 `nn.Parameter(requires_grad=False)` 假装不存在存储开销。恒等矩阵在 deploy 可由上三角重建或存完整 W，明确实际存储方式。

### 7.5 部署类要求

`MCSDeployLevel` 不保留训练分支参数或 optimizer state。独立接收 `W_star`（full 或 packed）、scale、evidence_weight、family/readout 与结构元信息。TrueFixed 无 W（直接 u=v）。通过 `register_buffer` 或部署常量权重保存几何系数，evidence 可保留 Conv2d 权重。`switch_to_deploy` 幂等，拒绝 training 模式下未冻结的转换，或先明确 eval；不得每次 forward 重新计算 α/a 乘积。新对象 fresh rebuild→strict load→CPU/GPU迁移→真实输入核验。若使用 packed W，解包矩阵的实际每次成本要计；若缓存 full W，持久化与运行时缓存都要报告，不可同时按 packed 计存储和 full 缓存不计内存。

---

## 8. 参数与计算账本（首版）

共16组，d=8，evidence 头无 bias：4×64+12×64=1024权重，两层固定尺度2个 buffer。以下仅为新增模块，不包括原 TAR/DCR 训练/部署差异。

| 模式 | 每组可训练几何 | 几何训练 | evidence训练 | 总可训练新增 | 紧凑几何部署 | 实际 full W 几何存储 | full 部署总浮点资产（含尺度） |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fixed | 0 | 0 | 1024 | 1024 | 0 | 0 | 1026 |
| Plain | 36 | 576 | 1024 | 1600 | 576 | 1024 | 2050 |
| Rep | 45 | 720 | 1024 | 1744 | 576 | 1024 | 2050 |

紧凑部署若仅持久化36上三角且不保留 full 矩阵，Plain/Rep 总新增资产1602（576+1024+2）。几何局部训练/紧凑部署比为720/576=1.25；若把 evidence 也计入，比值约1744/1600=1.09（不计固定尺度）；full 实际存储则几何训练720<1024，不能声称实际参数已经压缩。要使“训练多分支部署紧凑”的工程目标成立，至少提供真实 compact 存储路径并报告展开代价。整网仍约2M级训练参数（历史 CTRL=2,047,125），预计新增量很小，但完整部署参数必须实测，不能拿历史估计填正式表。

部署两级组像素数4×1024+12×256=7168；单次成对相对位移只需一次 Wv，full group 8×8矩阵约458,752 MAC，evidence 64×G 约458,752 MAC，合计约917,504 MAC（Plain/Rep），Fixed 仅证据投影458,752 MAC；未含 z Lift、中点、点积、sqrt、asinh、log1p、reshape、内存访问等逐元素开销。真实 PyTorch kernel launches、融合与硬件效率另测。相比 Run6 分别对两时相执行空间核+Ω，本设计可能更轻，但不能从 MAC 直接宣称延迟改善。

训练和部署分别报告：`trainable_parameters`, `all_parameters`, `deploy_parameter_coefficients`, `persistent_asset_buffers`, `running_stat_buffers`, `state_dict_bytes`, `runtime_materialized_coefficients`, 理论独立自由度、实际 MAC、未包含的几何算术、峰值显存、延迟/吞吐。包括整网与 MCS 模块两层账本。禁止将每组 W 的 full 与 packed 混记，禁止把固定 buffer 当作零存储。

---
## 9. M1–M6：必要数学仿真与正确性硬门

新建 `models_RepH/Simulation/MCS_Rep/`，不再大规模重复 ILSR、LC、LA 的历史实验。每项用固定随机种子、明确 dtype、CPU/GPU、独立参考实现和可重复的原始 CSV。脚本遇到失败必须非零退出；总调度 `run_all.py` 检查退出码与实际断言，不以打印 `ALL_PASS` 代替失败传播。默认 NumPy/PyTorch；不强制 MATLAB，因为这里的训练接口、自动微分与部署直接在 PyTorch 中验收。数学测试不用真实测试集。

### M1：中点参考系及距离恒等式

- 独立参考实现：从完整 X_A/X_B 构造 M，显式形成 (d+1)×(d+1) Boost，分别变换两点，验证时间分量相等、空间分量相反；另通过逆 Boost 重建 Y_A/Y_B，直接计算 Lorentz 内积与平方距离。不得只调用同一个生产闭式两次。
- 随机维度8、至少1000对；普通空间模长0–2、高模长2–8和真实特征 p99/max 压力组分别记录，不以平均掩盖最大误差。覆盖相同点、零点、单边零、近邻径向/切向、互换、不同尺度和批次；不强制所有高半径 FP32 在消减敏感的内积公式上达到普通半径精度，应用 FP64 参考判断。
- 对 W=I 验证 H 输出等于原始平方双曲距离；E 输出严格等于缩放后欧氏距离平方。对任意对称 W（包括奇异或负特征值）验证重建点 future-sheet 合法性、中点不变、A/B 交换、`A=B -> D=0`。
- `M1_geometry.csv` 保存闭式误差、M/Y 的 q 残差、time>0、距离误差、有限性、h_raw 最小值/负值率。

### M2：对称形变一阶学习与退化对照

- 固定同一非零 v、同一上游任务目标；比较反对称扰动 Ω、对称扰动 S、rank1 αaaᵀ；用 FP64 中心差分（如1e-6，扫描1e-4至1e-7）与自动微分验证第5章方向导数。对非退化随机 S 应得到与解析值一致的一阶响应，而反对称扰动的一阶响应趋于0。用相对/绝对误差混合门槛，接近0的值不能用不稳定相对误差。
- 再现 CTH 共享李代数零空间更新时的一阶零梯度：明确它是理论预期，不能以浮点误差 `>0` 当作通过的学习能力证据。非零空间更新时，另记录梯度恢复程度。
- 测试 S0、α、a 的梯度在初始 W=I、α非零后和证据头非零后的情况；以 `torch.func.functional_call` 或正确参数替换的 gradcheck 检查所有参数类型与输入，避免先填随机非零参数却未检验真实初始化。
- 记录典型有意义任务梯度（非退化人工标签/真实任务），不要以 `loss=sum(Y²)` 的非任务梯度代替真实 BCE+Dice；M2 数学梯度测试与 S0 真任务梯度分别标注。

### M3：真实冻结特征的几何表达验证

沿用 D1 固定 train/val 样本，使用共同冻结 CTRL 编码器和相同尺度。分别训练冻结探针（只训练形变矩阵及证据/分类小头，不改 backbone）：

| 探针 | 作用 |
|---|---|
| E/H TrueFixed | 基础几何位移对照 |
| E/H FullSym-Plain | 可学习方向选择性形变 |
| E/H FullSym-Rep | 相同部署函数族的学习展开 |
| E-SoftRead / H-Chord | 分离中点表示与 asinh 距离读出 |
| T-only / T+E / T+H | 几何证据是否提供独立于 TAR 的信息 |

两个尺度分别分析，不将高度相关的像素当作独立数据点。固定统一探针预算（建议 Adam lr=1e-3，wd=0，batch8，600步，seed2333/2334/2335；若 train loss 未收敛，所有对照统一延长至1800步并记录理由）。所有拟合参数及尺度仅来自 train，val 用于评价；探针权重不得加载进正式端到端训练。报告 AP、AUROC、F1（固定阈值用于分类头）、Recall、Precision、组级分布、空场景口径与配对差异。若冻结探针有负结果，不自动否决可端到端学习的候选，但要区分冻结特征与真实训练的结果。

### M4：严格折叠、独立部署与真实存储

- 采用实际初始化、训练后参数、随机非零 S0/α/a 三类；显式分支 `v+S0v+αa(aᵀv)` 与独立 deploy `W*v` 对比，包括 v、u、q、D、C、64维 evidence；E/H 两族都做。
- 错误对照：移除非零 αaaᵀ、错误上三角复制、交换组矩阵、符号错误等必须改变输出；低秩为零时移除分支应等价，不能错误要求恒等情况必须不同。
- 验证 `.state_dict()` 真正包含矩阵/尺度/头，fresh deploy skeleton 重新加载，CPU→GPU→CPU（资源允许）、不同 dtype、B1/8/32，重复 `switch_to_deploy`，确保无训练分支遗留及重复 fold 产生不同结果。实际训练/部署文件大小及系数核对第8章账本。
- 固定臂必须没有形变参数，也不得运行零矩阵乘法；Plain/Rep 的 `W_eff` 初始相同。证明 `FoldedForward` 与显式训练参数化梯度一致；不能将已经合并前向与训练显式多分支称作两种不同部署表达能力。

### M5：弱变化、大半径、外观干扰与稳定性

- 合成数据只用于隔离机制：背景模长 {0,0.5,1,2,4,8}；扰动幅值 {1e-5,1e-3,0.01,0.1,0.5}；径向、正交、随机、等幅度真实/伪方向两类。比较 E/H Fixed 与同 W 下的 MCS，对固定 W 的形变效果不能归因于训练。
- 不使用“2%噪声 vs 20%变化”作为主要成功标准；幅度本身即可区分，必须设置等幅度、不同方向、背景半径变化、真实特征的近重复对等困难控制。合成数据的标签定义不是现实遥感变化标签。
- 可在真实 train 对中构造保持 GT 的温和光照/对比度扰动，仅用于诊断真实变化与伪变化的敏感性，不在首轮训练增强中加入新扰动；所有候选同一干预，记录强度、数据范围与干预前后特征。外观干预也可能改变可见性，结果只作条件性解释。
- 监测 q 的小量分支、有限梯度、时相交换、W 奇异值、位移比例、radius 漂移；尤其覆盖真实训练出现的最大 r。出现 FP32 异常优先回查输入尺度及数值公式，不先改 loss 或添加任意 clamp。

### M6：公平网络集成与独立控制

- 同一初始化种子、同一预训练，公共 `state_dict` 完全一致，所有 MCS 关闭/零头时四级 logits 与 CTRL 一致（目标逐位相同，无法逐位则说明 backend 与实际最大差）。确认 MCS 仅接入层1/2，dtype、device、reshape、组数、梯度流正确。
- `A=B` 时 MCS evidence 必须为0；A/B 互换时 MCS 证据一致；batch 内混入其它样本不会改变 eval 单个样本的 MCS 结果。原始整网未必有严格交换对称性，只记录而非强制修改原 TAR。
- E/H Fixed/Plain/Rep 参数拓扑真实区分；MCS 不可与 LA/Strain/CTH 同时开启；旧 `--cth-arm` 保持原语义并能加载历史 checkpoint。
- 同样 raw logits 损失，测试真实标签、所有四级监督、零头后几何参数逐步解锁；记录 backbone/TAR/DCR/evidence/MCS 的梯度路径。

### 9.7 建议验收阈值和失败处理

| 项目 | 普通半径建议阈值 / 要求 |
|---|---|
| FP64 闭式与参考、折叠 | max abs ≤1e-10，接近0时不依赖相对误差 |
| FP32 模块闭式/折叠 | max abs ≤2e-5，或事先明确 scale-aware 混合容差；大半径单独报告，不得临时放宽通过 |
| FP64 梯度检查 | gradcheck atol=1e-5, rtol=1e-3；解析方向导数相对≤1e-4（非近零值） |
| 相同输入、交换、未来双曲面 | 普通输入满足数学不变量，浮点误差在对应精度门槛内，无 NaN/Inf |
| 整网首级概率 | strict FP32 max abs≤2e-4（沿用项目规则），记录四级差 |
| 整网 raw logits | 建议各级≤2e-4；若因基础 TAR/DCR folding 的数值误差无法达标，先对 CTRL 同样测量并分析；不得只用 sigmoid 掩盖误差 |
| 二值翻转 | 目标0；有翻转必须列出原 logit 距0的 margin、数量/比例及原因，单独判断，不可忽略 |
| 实际任务梯度 | 所有预期活跃参数在正确的解锁时点有限且有实质更新；不能用固定阈值把数值噪声当有效学习 |
| 部署重载 | fresh model 与已折叠模型一致；权重资产真实可序列化，无训练分支遗漏 |

对极端输入区分“数学参考本身消减误差”“生产数值不稳定”“合法但超出当前实际特征范围”。失败先保留日志、定位公式/实现，修复后完整重跑相关验收。不以通过多少项测试来替代关键不变量。

---

## 10. S0：真实数据冒烟与服务器训练前验收

每库至少取固定真实 train batch，真实输入尺寸256×256，先 B=2/8（便于定位），再用实际 B=32、实际预训练、实际 optimizer 与四级损失连续运行20–100步，包含 CTRL、MCS-E/H-Plain、MCS-E/H-Rep，Fixed 至少检查正确的几何无参数/证据头梯度。使用单独 `smoke/` 目录，不污染正式训练目录，不用 smoke 权重初始化 P1。

记录每个早期 step 的 loss、logit 范围、梯度 RMS、Wc norm、S0 norm、α/a、W_eff 更新量、低秩输出贡献、输入模长/几何半径、分组 q、NaN/Inf、峰值显存与单步耗时。若 step0 几何梯度0、step1 α/S0 获得梯度、随后 a 获得梯度，属于预期解锁；如果实际数据不充分导致某些分支在首个 batch 恰好无信号，换预设多个真实 batch 诊断，不通过随机目标制造虚假活跃。

之后 eval 并 fold：在两库固定32对真实 val 图像做首轮部署一致性测试（B=1和可行 batch），包括重新加载。P1/P2 结束后再对训练后的模型重复该过程。记录实际 strict FP32 和训练计算精度，必要时 AMP/TF32 单独做效率实验，不混入同轮精度对照。

S0 的训练稳定性门槛：没有几何非法值、持续非有限梯度或明显 loss 爆炸；实际 batch32 可运行且 GPU 留有安全余量；实际初始输出与基线一致；关键几何参数有合理更新或其无梯度有清楚数学解释。通过后方可启动 P1。S0 loss 不用于最终候选选模。

---

## 11. 实验设计：先验证真实度量，再验证结构重参数化

### 11.1 统一协议

数据集：仅 LEVIR-CD-256、SYSU-CD-256，原生 train/val/test 划分。A/B/label 按 list 样本名读入；标签 `gray>=128`，预测 `prob>0.5`。四级 BCE+Dice 等权求和，第一级评价；保持 Run6 原始 crop-resize、翻转、90°旋转、时相交换、ImageNet normalization。A/B/label 几何增强同步。不额外加入类别权重、辅助 loss、频域或新 backbone。独立 train/val，test 在方案锁定前不访问；所有 P1/P2 使用 `--val-only --selection-split val`，不生成 `TEST RESULTS`。

优化器：沿对应 RepH 实际运行的 GradMultAdam/Adam（lr5e-4, betas=(0.9,0.99), eps=1e-8），核对代码的 GradMult 行为与参数分组。共同骨干/主干 wd=1e-4（按实际协议），MCS/CTH 几何与 evidence wd=0。全组一致的 poly(0.9) 和实际 warmup 实现；不要只在文档中写200步而未核对 `learning_rate` 的参数到底是全局 step 还是 epoch 内 step。若调整学习率调度，必须另列协议版本并在所有关键臂同时应用。训练 B=32，目标步数向上取整到完整 epoch；按实际 list 长度、drop_last 计算，报告实际 optimizer steps（历史40K为 LEVIR40182、SYSU40125；8K预计 LEVIR8214、SYSU8250，执行时核实）。

统一 FP32、TF32关闭（R0），相同 seed 配对训练批次和公共权重。P1 seed2333；P2 seed2333/2334/2335（如果资源允许及差异小，可预先统一扩到5种子2336/2337，所有选定核心臂同时扩）。每个任务均从相同来源 MobileNetV2 预训练重新初始化，不从8K继续到40K冒充同一40K协议。8K与40K poly 总预算不同，P2 必须按完整40K调度从头训练。

### 11.2 P1-A：固定/直接形变阶段（9臂×2库=18任务）

| 编号 | arm | 作用 |
|---|---|---|
| A0 | `none` | 同轮 CTRL，原 TAR+DCR |
| A1 | `cth-v6-e-plain`（映射旧 CLI e-metric-plain） | 复核 Run6 欧氏学习度量 |
| A2 | `cth-v6-h-plain`（映射旧 CLI h-metric-plain） | 复核 SYSU +0.81pp 正向候选 |
| A3 | `mcs-e-fixed` | 真正零几何参数的欧氏度量 |
| A4 | `mcs-h-fixed` | 真正零几何参数的双曲度量 |
| A5 | `mcs-e-plain` | 欧氏完整对称形变 |
| A6 | `mcs-h-plain` | 双曲中点完整对称形变 |
| A7 | `mcs-e-softread-plain` | 欧氏相对位移+asinh 读出 |
| A8 | `mcs-h-chord-plain` | 双曲中点位移+欧氏平方读出 |

默认执行 A0–A6（14任务）；A7/A8 是优先级较低的**机制控制**，若 M3 发现读出影响明显或主 H/E 对照有差异，则执行额外4任务；最大18任务。原上一条回复的七臂方案中 Rep 在 P1-B 单独安排，这里为了纠正 Fixed 与读出混杂，明确补充两臂 TrueFixed 及条件性2×2控制。A1/A2 保持历史 CTH 的 RMS 标定数值与数学结构，但训练 TF32 等共同协议采用本轮统一设置，因此不是逐位复现历史 Run6；用 A0 比较，保留差异说明。旧 Run6 CTRL 不替代本轮 A0。

重点对照：

- `H-Fixed−E-Fixed`：原始双曲表示与默认读出联合效果；2×2探针/短训分离读出因素。
- `H-Plain−H-Fixed`、`E-Plain−E-Fixed`：各自学习形变收益。
- `H-Plain−E-Plain`：相同形变容量下的几何与读出联合效果。
- `H-Chord−E-Plain` 和 `H-Plain−H-Chord`：分别考察中点位移与读出（相同训练结构的端到端差异，不是严格相互独立的加性效应）。
- `CTH-H-Plain−CTH-E-Plain`：旧候选复核；不能将 MCS 无空间核与 CTH 有空间核的差异单独解释为中点机制收益。

### 11.3 P1-B：Rep 学习展开阶段（2臂×2库=4任务）

完成数学/S0 后，且不存在明显失败原因时，继续训练：

| 编号 | arm | 对照 |
|---|---|---|
| B1 | `mcs-e-rep` | 对应 A5，同函数族、同初始化的欧氏多分支 |
| B2 | `mcs-h-rep` | 对应 A6，同函数族、同初始化的双曲多分支 |

因此默认 P1 共18个任务（7个 A 核心+2个 Rep），含2×2读出控制时22个。若出现明确的错误、几何不稳定或训练质量问题，停止相应新候选、修复并记录新 attempt 后再运行，不在错误源码上补齐矩阵。若所有新候选数值稳定但短训差值很小，不因单种子 +0.1/−0.1pp 直接跳过 P2。

Rep 对照必须报告 \(\Delta_H=H_{Rep}-H_{Plain}\)、\(\Delta_E=E_{Rep}-E_{Plain}\)、交互 \(\Delta_H-\Delta_E\)，以及每个 seed 的 paired F1/Recall/AP。若只有 Rep 相对 Plain 正向而仍明显低于 CTRL，不称为成功模型；若 H 比 E 好但 Rep 无收益，说明双曲几何有潜在价值而训练展开尚未证明。不能把额外训练自由度带来的可能收益称为部署表达能力提升。

### 11.4 D7：P1 完成后的针对性诊断

对所有新增臂输出第3章同样的真实分桶、证据/残差消融、train/val 曲线、每层/每组 v 和 Wv、谱特征、低秩输出占比及梯度。特别检查：

- H-Plain SYSU 的 Recall 是否再次改善，是否集中于弱变化、小目标或内部完整性。
- S0 形变是否真正改变不同方向距离，而非只使整个证据放大/缩小。比较各方向特征值、同幅度扰动、真实组级 AP。
- CTH 正向收益是否被移除空间更新的 MCS 继承；若没有，D2 证据能否解释。
- H-Rep 低秩 α/a 是否实际更新，与 S0 的分支移除是否改变预测，是否造成有效矩阵过大的步长、条件数或距离抑制。
- MCS evidence 是否有新增判别信息，还是只与 TAR 变化证据重复；若关掉 residual 后 F1 几乎不变，先看输出和训练后协同适应，不以范数小直接判失活。

---

## 12. I1：允许的单变量迭代（依据诊断，不全做）

本章不是新增大规模超参搜索。每个候选应有“观察到的问题→待验证机制→最小改动→匹配控制→否定条件”。同一时间只改一个主要因素，至少保留同轮父模型；不把多项修复合并后归因到某个新增分支。没有证据不启用该变体。

| 观察到的现象 | 优先处理 | 对照与否定条件 |
|---|---|---|
| H/E 原始证据几乎相同或 H AP更差 | 看径向/正交、同幅度真实变化/干扰，执行 M3 的2×2读出 | 若中点位移在真实标签下无优势，不能继续声称几何有效；保留 CTH-Plain 复核 |
| 实际 r_p99 大、径向变化被过度压缩 | 在 train 诊断中选预设0.5/1/2目标的一个替代 s，重训匹配 E/H | 必须同时改善数值/预设机制与独立 val，不以单次 F1 选择尺度 |
| W 奇异值漂移、某方向被极端抑制 | 先确认更新/梯度幅值；必要时采用公共形变步长或显式统一谱约束 | E/H Plain/Rep 同规则，折叠在确定 W 后做；若没有实质不稳定，不加约束 |
| MCS H-Plain 未继承旧 CTH H-Plain 的收益 | 用旧权重 D2 隔离空间核，必要时保留原空间更新作为独立候选 | 先 CTH-Plain 的完整训练；不默认加回所有李代数和低秩分支 |
| H-Plain 有收益、H-Rep 退化 | 记录 ΔW、α/a、删除低秩和 FrozenA、MatchedUpdate | 若控制更新后无收益，不能认定 rank1 参数化有效；不继续堆 rank |
| H-Plain 几何证据 AP 好但整网增益小 | 比较 T+H/T+E/T-only 冻结探针及后验 residual | 若确有互补但零头融合未利用，试唯一匹配融合变化；无互补就不加新融合复杂度 |
| Recall 改善但 Precision 明显降 | 检查背景干扰分桶、局部径向/正交变化，保持0.5阈值 | 不通过 test 或不同阈值换 Recall/Precision；不能把所有漏检/误检归于几何 |
| 训练曲线早期好、后期降 | 全部关键臂的 train/val 曲线、同 epoch 指标、数据分布、实际学习率 | 共同协议改动需要独立控制，不给 H 特殊调参；仍用独立 val 选 best |

### 12.1 可选最小融合变体（仅 D7 支持时）

若 H 的几何证据本身与 T 互补、但残差投影弱或不能被 decoder 利用，可研究同一 `W_cC` 的逐通道可学习缩放或仅在 TAR 输出融合前的证据注入（选一个最小变体）。所有 E/H 对应组一起采用，初始化与 CTRL 对齐，新增非线性或参数量需记账。不能只给 H 增加更强头，不能为了让低秩分支获得梯度引入额外监督并称作纯几何创新。若研究辅助监督作为诊断，单独标记训练策略实验，非本轮核心贡献。

### 12.2 关于是否继续空间重参数化

MCS 是成对局部形变，不再重复旧 LA-LGR 的 DW 空间核。若旧 CTH 空间更新在真实任务上有独立正向证据，可以保留它作为冻结/独立前置处理，与 MCS 形成后续单变量实验；首先保持相同 E/H 前置处理与参数量。若要研究跨像素中点切空间的平行移动，应先做数学与资源评估，不作为本轮临时追加。完全双曲 TAR/DCR 仍暂不改造。

---

## 13. P2：40K 多种子完整确认与预先规定的决策

### 13.1 不能再次用8K单种子代替完整实验

Run5 已经为旧 TAR 后置路线提供负向40K证据；Run6 新作用位置仍只经过8K单种子。特别是 SYSU CTH-H-Plain +0.810pp 是值得复核的信号。只要新实现正确、资源可控，旧候选对照也要完成40K确认，不因本轮更换研究名称就放弃上轮正向证据。

建议最小正式矩阵：

| 优先组 | arms | 数量（2库×3种子） |
|---|---|---:|
| 基线 | CTRL | 6 |
| 旧正向候选 | CTH-v6-E-Plain、CTH-v6-H-Plain | 12 |
| 新直接形变 | MCS-E-Plain、MCS-H-Plain | 12 |
| 新结构重参数化 | MCS-E-Rep、MCS-H-Rep | 12 |
| 合计 | 7臂 | 42 |

如 GPU 资源阶段性有限，先并行完成 CTRL + CTH-E/H-Plain + MCS-E/H-Plain 共30任务；再补 MCS-E/H-Rep 12任务。前者不是 Rep 结论，后者未完成不得声称已验证展开。若 MCS 在 P1/D7 中出现明确严重问题（例如数学/数值失效、跨库显著退化且机制诊断无支持），不盲目完成无效42组，先修复或执行已经预定的 I1；仍至少对旧 CTH-Plain 进行18任务（CTRL、E、H）完整复核，除非运行源码本身错误无法确认。

TrueFixed 两臂若 P1 表现与 Plain 接近、胜过 Plain，或需要作正式几何/学习归因，追加12个40K任务；否则只在 P1/M3 中报告 Fixed 的阶段证据，不能对40K学习形变效果作严格结论。E-SoftRead/H-Chord 若诊断表明主要差异来自读出、需宣称具体几何贡献，则纳入匹配 P2（另12任务）。这些扩展依据机制必要性，不无条件展开。任何 I1 替代模型应重新与同族 Plain/Rep 对照配对，不能跨协议拼结果。

### 13.2 统计与证据

每臂报告每个 seed best-val、last-val、best epoch/step、Recall/Precision/OA/F1/IoU/Kappa、AP（若导出），以及参数与效率。配对比较基于同库、同 seed、同协议，提供均值、样本标准差、配对差值和正向 seed 数。样本数3很小，置信区间仅作辅助，不将单次微小差异称为显著。可在锁定模型的 val 预测上按图像/原场景做配对 bootstrap（同场景多个切块按场景簇；缺场景 ID 标注限制），它描述评估样本不确定性，不替代训练 seed 不确定性。

预先建议如下实用候选门槛（pp=百分点评估差；是研究决策线，不是统计显著性定义）：

- 双曲几何候选：H-Plain 对 E-Plain 平均 F1 在至少一库有 ≥0.3pp 的正向差，另一库不明显退化（建议 ≥−0.3pp），至少主要库多数配对 seed 同向，且真实证据/AP 或错误分桶有支持。若差异小但不确定，统一扩 seed，不单独挑最好 seed。
- 重参数化候选：H-Rep 对 H-Plain 在至少一库平均 ≥0.3pp、另一库不明显退化（≥−0.3pp）、多数配对 seed 同向，且低秩展开具独立机制证据；比较交互 ΔH−ΔE，若欧氏同样受益则不能归因于特殊双曲训练优势。若两库均 ≥0.3pp 且相对 CTRL 提升，更有说服力。
- 整网候选：最终相对 CTRL 在两库无明显退化，并有明确精度/效率取舍；目标平均提升 ≥0.5pp 或有可重复的任务收益及实际资源优势。若主要效果是效率而非精度，应以相同精度的部署替代实验另证，不能用“参数很小”替代创新贡献。

这些门槛在 P2 结果前锁定。不能为了某个结果恰好高0.28pp 而事后改阈值。若没有满足门槛，但真实 AP、Recall 等预先定义机制有可靠优势，作为待确认发现记录，不称稳定整体提升。原用户目标 F1≥92/84 可作为远期目标，不把未达目标当作单模块独立失败的唯一理由。

### 13.3 结果不同对应的研究决策

| 40K 多种子观察 | 下一步 |
|---|---|
| CTH-H-Plain 稳定正向而 MCS 无优势 | 保留 CTH 正向路线，D2 定位空间更新与几何贡献；不强行推 MCS |
| MCS-H-Plain 优于 E/CTRL，H-Rep 无收益 | 双曲中点形变有任务价值，重参数化未证实；按 D7/I1 研究展开机制，不更换全部架构 |
| H-Rep 优于 H-Plain，E-Rep 同等改善 | 证明过参数化可能有优化价值，但未证明双曲专有收益；继续几何归因 |
| H-Rep、H-Plain 及匹配对照均有明确优势 | 锁定候选，开展独立 TEST 与实际效率验证 |
| H/E Fixed 或 Plain 与 Rep 相近且无独立证据 | 记录负结果；不要继续靠增加 rank/层数反复试探，重新审视任务判别瓶颈 |
| H/E MCS 都明显负向但旧 CTH 正向 | 中点成对形变替换不成立，保留旧路径，查空间作用、尺度、读出和融合，单变量改进 |
| 两库、多种子均无收益且诊断无支持 | 停止当前 MCS 结构族的盲目扩展，不等于证明所有双曲重参数化不可能；下一次新设计需独立任务证据 |

---

## 14. P3：正式测试、部署与论文证据

仅当实验结构、协议、seed 列表、选择规则已冻结后进行独立 test。使用同轮 best-val checkpoint，固定阈值0.5，不以 test 选 seed 或结构，不在 test 校准尺度。正式指标读取同一完整训练/锁定评价日志最后一个完整 `=== TEST RESULTS ===` 到 `=== END TEST RESULTS ===` 区块，注明协议、seed、checkpoint 来源、是否部署状态。P1/P2 的 VAL PROBE 不是 TEST，不能在正式指标表中混用。每个锁定核心对照按同样口径测试，保留每个 seed，不只测试“最好”的模型。

部署在 RTX5090 实测，记录驱动、Torch/CUDA、实际精度、输入(B,3,256,256)双图、batch=1/8/32（内存允许时）、是否含预处理/数据传输、模型 eval+inference_mode、CUDA event 与同步方式。建议100次 warmup、500次测量（必要时按实际稳定性调整并统一），报告 p50/p90 延迟、吞吐、峰值显存 allocated/reserved、实际模型文件大小；严格 FP32 与部署可用 AMP 分开报告，不能用 AMP 精度结果与 FP32 混报。分别测整网 `predict()` 首级推理和完整四级输出，注明口径；对 operator-only 及整网都测。

比较 CTRL、E/H-Plain、E/H-Rep 折叠后的真实部署、Rep 未折叠训练结构在 eval 的成本、packed/full W 方式（如均实现）。重点：Rep vs 未折叠可证明折叠节省，Rep vs Plain 由于同部署族应近似同成本；新增 MCS vs CTRL 是否增加延迟必须如实报告，不把训练到部署的局部比例当作整网轻量化贡献。如果需要实际单核速度优势，再考虑编译/结构化融合；不能把多个实际 GPU 算子称为一个普通卷积核。当前 MCS 的几何中点及 asinh 不折叠，折叠的是对称形变矩阵及低秩展开。

论文潜在贡献需要独立核实新颖性。后续检索重点：hyperbolic metric learning、pairwise midpoint / relative tangent frame、hyperbolic neural networks、non-isometric Lorentz deformation、Mahalanobis learning、structural re-parameterization；优先核实2024–2026相关高水平工作及原始基础理论、正式 venue、官方实现。本文没有进行新增系统文献检索，不能据此宣称“首次提出”或 SOTA。仅以本轮真实对照、数学证明和部署实测支撑可写入论文的主张。

---

## 15. 服务器执行、调度、记录与交付

### 15.1 环境与目录

以本地项目 `.codex/STATE.md`、`.codex/SERVER.md`、`AGENTS.md`、README、当前实际 run_one.sh、RSML-3 服务器说明为准。项目环境说明中 `casacd` 是 CASA-CD 的项目环境，历史 Run5/Run6 脚本可能使用其它环境（如 lsrep）；不要假设两者相同，先检查实际 Python/Torch/CUDA/依赖并锁定本轮环境。严禁在输出中展示 `.vscode/sftp.json` 凭据。使用项目 `.codex/ssh.py` / `.codex/status.py` 的现有连接方式，仅在本地授权范围内执行。

| 项目 | 路径或约定 |
|---|---|
| 本地源码 | `F:\Code_Repositories_2\CursorCode\CASA-CD` |
| 服务器源码 | `/home/yqwang/projects/CASA-CD` |
| 数据 | `/share_datasets/CD/{LEVIR-CD-256,SYSU-CD-256}` |
| 预训练 | `/home/yqwang/projects/CASA-CD/pretrained_weight/mobilenet_v2-b0353104.pth` |
| Run7 输出 | `/home/yqwang/outputs/CASA-CD/CASA-RepH/Run7/` |
| Run7 checkpoint | `/share_datasets/yqwang/checkpoints/CASA-CD/CASA-RepH/Run7/`（若现有 RepH 运行采用独立 checkpoint 根，先核对并记录，不迁移旧资产） |
| 冻结 runtime | `Run7/runtime/v7-mcs/Code/` |
| 本地脚本 | `train_scripts/CASA-RepH/Run7_MCSRep/` |

当前任务书本身只授权设计交付；实际服务器启动、续训、重跑、修改共同协议遵守用户当前授权。先查进程、GPU显存、运行队列，禁止停止无关任务、重复启动、覆盖活动 runtime。两张RTX5090可按实测显存/余量补位，按项目规则优先 LEVIR→SYSU，可跨库填补空槽。并发数根据真实测量，不假设3槽可行；Run5 曾出现3槽 OOM，不以降低 batch 或更改数值精度来凑并发。

### 15.2 运行命令模板（新增 CLI 实现后才可执行）

```bash
# 环境、实际路径及 GPU 先按服务器说明核对
cd /home/yqwang/projects/CASA-CD/models_RepH/Code
python -m pytest tests/test_mcs.py -q
python ../Simulation/MCS_Rep/run_all.py

# train-only scale，两个数据集分别执行，所有 MCS 臂共享对应文件
python tools/calibrate_mcs.py \
  --dataset-root /share_datasets/CD/LEVIR-CD-256 \
  --pretrained /home/yqwang/projects/CASA-CD/pretrained_weight/mobilenet_v2-b0353104.pth \
  --out /home/yqwang/outputs/CASA-CD/CASA-RepH/Run7/scales/LEVIR-CD-256.json \
  --target-radius 1 --device cuda:0

# 从冻结 runtime 启动，实际 GPU/根目录由唯一 pipeline 分配
python -u train_CASA.py \
  --dataset-root "$DATASET_ROOT" --output-dir "$OUT" --checkpoint-dir "$CKPT" \
  --pretrained "$PRETRAINED" --module none --tar-variant reparam \
  --decoder-variant reparam --reparam-mode reparam --reph-arm legacy \
  --la-arm none --strain-arm none --cth-arm none \
  --mcs-arm mcs-h-rep --mcs-scale-file "$MCS_SCALE_FILE" \
  --max-steps 8000 --batch-size 32 --seed 2333 \
  --selection-split val --val-only --device cuda:0
```

CTRL 与旧 CTH 命令分别使用 `--mcs-arm none`、对应 `--cth-arm e-metric-plain/h-metric-plain` 与旧 RMS scale 文件。不要把 MCS 标定文件传给 CTH 历史复核。40K 从头训练设置 `--max-steps 40000`，按 seed 列表生成 job；实际 train steps 与 epochs 在 manifest/collector 核对。命令为待实现模板，不表示现有源码已经具备这些 CLI，也不表示已执行。

### 15.3 单调度器与任务唯一标识

每个 job key 至少包含 stage/dataset/arm/seed/steps/attempt，路径同结构；任务状态必须与实际进程、manifest、输出完整性、退出码对应。新 attempt 不覆盖旧失败日志/权重；不再通过 `rm -rf` 清理冲突后重跑。pipeline 单实例锁、重启时检查存活子进程（不能将旧进程当作空槽重复启动）；placement 记录物理 GPU、PID、开始/结束时间、实际峰值、log/ckpt 路径。状态写入原子替换，异常退出后保留证据。只有成功退出且完整结果、manifest、实际步数、对应 arm/seed 均核对一致才标完成。失败原因先调查，不自动重启。collector 不能只 glob 最新 attempt 而无条件选最后一个文件，应按已登记合法完成 attempt 采集。

每个任务保存实际运行 `source_code.tar.gz`、run_manifest、evaluation_manifest、arch、scale_manifest、完整日志、best/last checkpoint、grad/event/diagnostics、环境及完整 argv。使用项目现有归档方式，不新增无意义哈希/校验和。代码与真实运行文件冲突时以该轮归档为准。续训只有在显式授权后且 optimizer、全局步数、LR、随机状态与采样状态均可恢复时才声明精确续训，否则标注轨迹不同，不混入完整配对矩阵。

### 15.4 Collector 和报告结构

`collect.py` 逐任务读取正确的 VAL PROBE/正式 TEST 区块与 JSON，列至少包括：`protocol, stage, dataset, arm, seed, attempt, actual_steps, epochs, best_epoch, best_step, best_val_f1, last_val_f1, recall, precision, oa, f1, iou, kappa, ap, train_params, deploy_params, asset_buffers, state_dict_bytes, per_scale_logit_diff, per_scale_prob_diff, binary_diff, peak_memory, latency, source_ref, status`。缺失项留空并标明缺失原因，不将缺失统计为0。字段大小写与 JSON 真实结构核对；raw logits/prob 差分开。所有历史结果逐单元格保留，不覆盖前轮 CSV。

`analyze.py` 输出每 seed 读数、paired deltas、mean±sample SD、正向 seed 数、资源统计、分支诊断。图表用于说明真实差异，不使用截断图轴暗示微小变化具有大幅提升。正式报告结构：

1. 元信息、冻结源码、协议、任务状态与未执行项；
2. Run6 R0 问题修复清单及旧权重复核；
3. MCS 数学和代码实现（注明任何与任务书不同的地方）；
4. M1–M6/S0 原始验收与失败处理；
5. P1 每组、真实机制 D7、条件性 I1；
6. P2 多种子配对、归因、跨库一致性；
7. 锁定后的 TEST 与部署（若尚未执行明确标注）；
8. 结论、负结果、限制、下一步条件。

交付 Git 只含源码、脚本、文档、允许的指标表和规定快照；数据、权重、outputs、凭据不提交。将原始结果和分析按项目 tools/collector 汇总，README/STATE 更新以实际已完成任务为准，用户要求时提交推送。不得在未跑 P2 时写“多种子稳定”，不得在 P1 日志中生成 TEST 区块，不得写假造的服务器状态。文档中明确是否完成40K、是否实际 test、是否测部署延迟、是否有缺失原始材料。

---

## 16. 最终验收清单（给执行者）

- [ ] 从 Run6 冻结运行源码、manifest、14组真实日志复核当前报告，区分可核实与缺失。
- [ ] 真 Fixed 无几何参数，旧 Fixed 明确重命名含义；修复梯度脚本 raw logits/正确 loss/逐批清零；统一 TF32 与标定方式。
- [ ] 对 Run6 权重完成 D1–D6（尤其 SYSU H-Plain Recall、空间/中心/低秩分支贡献），不重复训练历史30组。
- [ ] 完整实现 MCS 中点相对位移、对称 W、稳定距离、低秩 αaaᵀ、共享证据头、E/H 对照；不擅自改变公式。
- [ ] 低秩 a 非零可学习，α=0；真实任务解锁后验证梯度与更新，而非仅 `grad>0`。
- [ ] M1–M6 与 S0 通过；独立 deploy 重载与 CPU/GPU 迁移，明确 packed/full 存储，实际统计新增 MAC 和几何算术。
- [ ] P1 默认18任务，条件性读出4任务；D7 分离几何、读出、形变、多分支及融合收益。
- [ ] 仅按 D7 证据进行必要 I1 单变量迭代；保留原始 P1 负结果和修复轨迹。
- [ ] 核心候选在正确性通过后进行40K配对3种子；旧 CTH 正向候选必须单独复核；不以8K单种子小差否决整个研究。
- [ ] 锁定后独立 test，固定阈值0.5；真实参数/计算/延迟/显存及论文新颖性核查；如未完成逐项注明。

## 17. 本轮最重要的判断

本轮不是单纯增加一个新的 Strain 分支，而是改变几何学习的直接对象：从两个时相各自共享的近等距变换，改成以两时相几何中点为参考的非等距相对位移形变，使距离具有一阶可学习性；再用同一函数族的低秩展开研究结构重参数化是否改善优化。数学可行性已有小型独立检查，真实任务价值尚未证明。必须先纠正 Run6 的 Fixed、梯度、尺度和成本口径，保留 SYSU 的正向候选，使用多种子完整实验回答几何贡献与重参数化贡献，而不是根据一次8K波动再更换整个研究结构。

继续坚持双曲结构重参数化，但只在真实任务、数学正确性、公平归因和实际部署证据共同支持时确认研究贡献。
