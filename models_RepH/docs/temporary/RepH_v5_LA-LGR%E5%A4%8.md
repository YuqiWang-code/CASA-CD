# RepH v5：LA-LGR-Corrected 实验复核、几何尺度诊断与 Lorentz Strain 迭代研究方案

> 任务书｜CASA-CD / `models_RepH/Code/` 探索线
> 审查基准：GitHub `YuqiWang-code/CASA-CD`，main commit `78820af65033ddaa939aed56b7c20eebf6b308b6`。
> 数据集仅 LEVIR-CD-256、SYSU-CD-256。普通 RGB 双时相全监督二值变化检测；部署参数目标 ≤5M；训练多分支、部署严格折叠为单个结构化几何核及共享几何读出。
> 本文包含仓库实际证据、数学推导和下一轮待验证设计。未访问服务器实时进程、实际 checkpoint 或运行源码归档；不声称已修改代码或训练新模型。所有新阈值均为建议预注册的工程/实际意义门槛，而非统计显著性阈值。

## 0. 结论先行：这次不是完全没有收益，下一步不能再只做短训

本轮 Corrected 已解决 v3 的两个主要问题：低秩分支双零初始化和错误的先指数变换再回缩。原定统一局部回缩已进入工作源码，低秩分支在报告的训练后统计中也确实非零。两库双曲 Rep 相对同族 Plain 均有小幅正向差异，并均略高于同轮 Legacy。**但是，这些差异不足以主张稳定精度贡献，也没有证明低秩展开独立贡献，更没有证明部署更快。**

本轮最重要的新发现不是“又需要一种新几何”，而是：

- SYSU 多数实验最佳 epoch 在第6–7个索引附近，但训练结束后 F1 下降；H-Rep 的 best 优于基线而 last 低于基线。需要诊断训练轨迹与泛化，而非只看最好一行。
- LEVIR 上空间-only 比完整 H-Plain 好；SYSU 上相反。空间、通道、低秩作用具有数据依赖，不能用一个数据集解释全部。
- 低秩已激活，却仍没有隔离“重复空间 tap”和“低秩中心生成元”的收益。Rep 一次改变两个训练参数化机制，无法归因。
- 当前直接 Lift + 局部回缩 + 空间坐标读出，其局部 Jacobian 随特征半径改变。大半径可能放大径向更新与梯度，这是可以严格推导的数学事实；是否为本轮负结果根因必须真实特征检查。
- 现有欧氏和双曲核都不具有自由的对称通道伸缩矩阵。下一版可在保留折叠理论下研究 Lorentz Strain；但不能将新增表达自由度带来的收益误称为双曲收益。

**执行顺序：R0 证据与代码修复 → D1 真实 checkpoint 诊断 → V4-F 完整配对训练（不可再跳过）→ I1 单变量优化与尺度诊断 → V5-S 对称形变试验（条件性，最多一次小矩阵筛选）→ V5-F 锁定结构后的正式验证 → 工程替换与部署。**

核心原则：不同时重写 TAR、DCR、HRA；不反复扩张合成仿真；不为得到正结果事后调整 seed、测试阈值、评价样本或验收条件。研究仍然围绕真正的双曲结构重参数化，不把训练技巧、正则化或普通线性通道扩展包装成核心创新。

---

## 1. Run4 真实结果的复核

### 1.1 证据范围

本次读取了 `docs/temporary/RepH/RepH_v4_LA-LGR_结论.md`、14份 `server_p1/*json`、`p1_table.csv`、`paired_deltas.json`、`d1_diagnostics.csv`、`deploy_check.csv`，及 Corrected 工作源码、单元测试、冒烟、部署检查、训练入口、调度与 collector。当前结论文件第0、5、6节仍有占位，不能将其当成完整结果。应以已经保存的14份 VAL PROBE JSON 为主要指标来源，交叉核对 CSV。此处均为验证集结果，不是独立 test 指标。

Run4：7臂×2库，seed 2333，batch32，目标8000步。报告记录实际 LEVIR 8214、SYSU 8250 步；需由每臂运行 manifest 复核。若每 epoch 分别222/375批，则为37/22 epoch，索引从0开始。P2 40K、多种子与实际部署计时未执行。`e-lgr-c-plain` 出现在 arm table 和报告的协议描述中，但 jobs_p1.json 没有这个任务，所以没有真实结果，不得补造。

### 1.2 最佳验证集 F1 复算

| arm | LEVIR F1 (%) | 相对 CTRL (pp) | SYSU F1 (%) | 相对 CTRL (pp) | 训练参数(M) |
|---|---:|---:|---:|---:|---:|
| none / Legacy | 90.6469 | 0 | 80.8370 | 0 | 2.047125 |
| h-lgr-c-plain | 90.8921 | +0.2452 | 80.6628 | -0.1743 | 2.047253 |
| e-la-c-plain | 90.8365 | +0.1896 | 80.5381 | -0.2989 | 2.047829 |
| e-la-c-rep | 90.7561 | +0.1092 | 80.8877 | +0.0507 | 2.048245 |
| h-la-c-plain | 90.6567 | +0.0098 | 80.8795 | +0.0425 | 2.047829 |
| h-la-c-rep | 90.8662 | +0.2193 | 81.0075 | +0.1705 | 2.048245 |
| h-la-c-channel | 90.6119 | -0.0350 | 80.4364 | -0.4006 | 2.047701 |

| 配对差 (pp) | LEVIR | SYSU | 正确含义 |
|---|---:|---:|---|
| H-Rep - H-Plain | +0.2095 | +0.1280 | 双曲展开联合效应；尚非稳定 |
| E-Rep - E-Plain | -0.0805 | +0.3497 | 欧氏展开联合效应 |
| 上述两差之差 | +0.2899 | -0.2217 | 几何×展开交互方向不一致 |
| H-Plain - E-Plain | -0.1798 | +0.3414 | 当前两个实现的几何对照 |
| H-Rep - E-Rep | +0.1101 | +0.1197 | 同参数组差，两个库均小幅正向 |
| H-Plain - H-LGR | -0.2354 | +0.2167 | 增加中心生成元的联合影响 |
| H-Plain - H-Channel | +0.0449 | +0.4431 | 增加空间更新的联合影响 |
| H-Rep - H-LGR | -0.0259 | +0.3447 | 不可直接归因为低秩，模型族不同 |

最有价值的候选是 H-Rep，而不是盲目选择任意一组最高值。它在两库均略优于 CTRL，且两库同族 Rep-Plain 为正。但跨几何交互方向相反，没有足够证据认为双曲重参数化特别有效。H-Rep 相对 E-Rep 的约0.11pp差异同样不能由单种子认定为稳定。

### 1.3 最优与最后模型：SYSU 的重点问题

由 `d1_diagnostics.csv` 复算（last 原值仅保留6位，以下差值为近似）：

| arm | LEVIR best / last (%) | SYSU best / last (%) | SYSU best-last (pp) |
|---|---|---|---:|
| CTRL | 90.6469 / 90.6331 | 80.8370 / 79.8563 | 0.981 |
| H-LGR | 90.8921 / 90.7211 | 80.6628 / 79.1799 | 1.483 |
| E-Plain | 90.8365 / 90.8365 | 80.5381 / 79.8010 | 0.737 |
| E-Rep | 90.7561 / 90.7163 | 80.8877 / 80.0435 | 0.844 |
| H-Plain | 90.6567 / 90.6567 | 80.8795 / 79.3186 | 1.561 |
| H-Rep | 90.8662 / 90.8662 | 81.0075 / 79.5428 | 1.465 |
| H-Channel | 90.6119 / 90.6119 | 80.4364 / 79.8975 | 0.539 |

SYSU H-Rep 相对 CTRL 的 last F1 为 -0.3135pp，而 best 为 +0.1705pp；相对 E-Rep 的 last 为 -0.5007pp，best 为 +0.1197pp。LEVIR H-Rep 最后与最好相同，且优于 CTRL 最后约0.2331pp。

SYSU CTRL 也在第6个 epoch 索引达到最佳，说明早峰不是双曲独有问题。可能原因包括过拟合、验证阈值校准变化、增强/训练分布差异、学习率轨迹、BN 运行统计、数据随机性等。当前没有完整 loss/AP/precision-recall 时间序列，不能直接认定过拟合或几何半径爆炸，更不能假定延长训练一定改善。40K 需从头训练，不用8K best 权重续训代替；因为 poly 总预算改变会影响整个学习率轨迹。

### 1.4 低秩已激活，但独立贡献尚未证实

报告中 Run3 的 SYSU best checkpoint 四个 u/v 均为0；该读取是仓库报告中的证据，本次未直接读取服务器权重。Run4 D1 汇总：

| 数据集 | H-Rep f_norm | g_norm | a_aux | E-Rep a_aux |
|---|---:|---:|---:|---:|
| LEVIR | 2.84550 | 0.20032 | 0.28319 | 0.72530 |
| SYSU | 2.80655 | 0.13640 | 0.19481 | 0.37759 |

说明辅助因子并非保持全零。不能用 E/H 参数范数大小比较有效位移，因为输入、度量及参数化不同。D1 没有注明 `a_aux` 的精确计算、聚合范围和 checkpoint 来源，`h-la-c-channel` 所有 b/upper 统计为 NaN，然而该模型确有参数；需追回诊断脚本修正。非零因子并不等同于提升 F1，且主生成元与辅助生成元可相互抵消。需要分支输出和移除实验，详见第4章。

### 1.5 现有精度与效率的结论边界

可确认：工作源码与单测支持局部回缩及静态系数折叠；本轮保存的验证结果显示 H-Rep 小幅正向；低秩参数非零。不可确认：实际训练快照完全一致、独立 test 性能、跨种子稳定性、低秩的独立收益、部署模型文件可重载、硬件效率、SOTA 或论文新颖性。

---

## 2. R0：本轮代码及实验问题与修复任务

### R0.1 上轮核心修复是否真正落地

`model/layers/la_lgr_corrected.py` 已实现 `corrected_h`、`low_rank_parts`、独立 `LGCorrectedLocal`、`LGCorrectedDeploy`、`LGCorrectedDenseRef`；空间中心对齐，回缩基点为 X，f 非零、g 为零；存在 E-Rep 对照；部署核已注册 buffer。数学主体正确。不要再将 Run3 的旧指数版本当成当前运行结构。

结论报告使用 q(X)=-1 的记号，同时写 `P_X(S)=S-<X,S>X`；若内积采用时间负号，正确投影应为 S+<X,S>X。代码使用 J=diag(1,-I)、q=1，代码投影是正确的。全文统一正时间符号，并统一称 Lorentz 双曲面/双曲空间，而非四元数“超双曲”。此处属于文档符号冲突，不是代码公式错误。

### R0.2 真实部署检查存在二次 sigmoid 错误（必须修复）

`tools/deploy_check_la.py` 的变量 `logits = model(a,b)[0]` 实际是概率，因为 `CASANet.forward(return_aux=False)` 返回四级 sigmoid 概率。随后又写 `torch.sigmoid(logits)>0.5`，对于绝大多数正概率恒为真，导致后处理 `binary_disagreement=0` 基本失去判别意义。

改为：

```python
with torch.no_grad(), strict_fold_precision():
    logits_pre, _ = model(a, b, return_aux=True)
    logits_post, _ = deploy(a, b, return_aux=True)
    prob_pre = tuple(x.sigmoid() for x in logits_pre)
    prob_post = tuple(x.sigmoid() for x in logits_post)
    mismatch = ((logits_pre[0] > 0) != (logits_post[0] > 0)).sum()
```

如果不要求 logits，则直接 `model(a,b)[0] > 0.5`。禁止二次 sigmoid。`train_CASA.py::verify_deployment` 的原始概率比较和 `>0.5` 是正确的，但只取1张真实验证图像且只将首级差作为硬门；其 JSON 中的差值与 posthoc 随机输入 CSV 是不同实验，不可混为一列。14份训练 JSON 首级最大概率误差约 2.0564e-6，posthoc 随机输入 CSV 最大1.6764e-8；后者的二值检查有上述错误。修复后重新评估现有 checkpoint，不需要重训。

`tools/smoke_la_corrected.py` 也把 `model(a,b)` 的概率传给 BCEWithLogits。改为复用真实 `training_losses` 或对原始 logits 使用 BCEWithLogits；随机标签只做形状与梯度检查，不得称为真实数据冒烟。`--pretrained` 并不会让随机张量变成真实遥感样本。额外实现真实 train batch 的3–10步冒烟（独立目录）。

### R0.3 欧氏执行路径额外计算未使用的双曲卷积

`LGCorrectedLocal.forward()` 和 `LGCorrectedDeploy.forward()` 在 family 分支之前计算 `S_sp=shared_group_conv(X,kernel)`，E 分支又计算 `shared_group_conv(z,kernel)`；前一个结果对 E 不使用。`MultiScaleLGCorrected` 对 E 也调用 `lift_grouped`。这不一定改变 E 的数值或任务梯度，但浪费计算、显存，导致延迟对照不公平。

修改：H 分支才进行 Lift 与环境卷积，E 分支直接接收 `[B,G,d,H,W]`；统一接口传入分组欧氏 F，在 H 模块内部 lift，E 不 lift。DenseRef 也相应区分。用固定参数和特征验证 E 旧路径与新路径数值一致；H 路径不改变数学模型。

### R0.4 参数账本错误和部署资产不完整

`p1_table.csv` 的 deploy_params 对完整 LA、纯 LGR 都为1,968,082，`deploy_check.csv` 却对所有臂均为1,935,810，且 `train_params` 列为空；与实际 arm 定义不一致。不能将任一表直接当作论文的部署参数量。原始 JSON `total_params_m` 可确认训练参数。`tools/deploy_check_la.py` 当前把所有浮点 buffer 加到 parameter 数，包括非权重统计量；但输出 CSV 又像是只统计 parameter 的结果，需查实际运行脚本和生成过程，而不是推断一个数字正确。

当前每组 d=8：空间8自由系数，中心36自由系数，Rep 空间16与中心36+18低秩，共70。两个尺度、每尺度8组（16组）。

| 模块 | 训练系数 | 独立部署自由度 | 当前紧凑 buffer 系数 | 说明 |
|---|---:|---:|---:|---|
| H-LGR-only | 128 | 128 | 720 | 当前构造为9+36每组，含恒零 b/upper；应改为仅9个空间核槽或仅8自由系数 |
| H/E-LA-Plain | 704 | 704 | 720 | 每组9+36 |
| H/E-LA-Rep | 1120 | 704 | 720 | 同部署族；去除训练因子与额外方向参数 |
| H-LA-Channel | 576 | 576 | 576 | 无空间核 |

若采用仅存8个非中心 tap 的 compact 格式，完整 LA 的部署系数为704；若将完整9×9×3×3展开为 DenseRef，则两尺度每组一核合计11664个系数（16×729），不可按704计算实际存储。部署参数与 MAC 必须区分。训练数2,048,245不能与未计 buffer 的部署数直接相除宣称压缩率。统计整网中训练可学习参数、所有参数、部署权重（包括折叠系数 buffer）、其他非权重 buffer、实际 state_dict 字节、部署函数族自由度及运行时展开缓存字节；逐项列名，避免双计。

注册 `kernel/b/upper` 是正确修复，但测试名 `test_la4_serialization_and_device_migration` 实际只对训练 state_dict 重载、同进程转换；未对部署 state_dict 新建 deploy skeleton、磁盘保存/加载及设备迁移。增加真正部署重载测试：构建 deploy-only 类，严格加载 state_dict，CPU→GPU、GPU→CPU、FP32/FP64，检查所有权重/buffer device 和 dtype 一致。省略无效常零 b/upper 需重新记录部署格式版本。

### R0.5 当前仿真与测试仍不够全面

- `la_verify.py` 只包含小半径 FP64 数据，无学习任务、无大半径压力、无真实分布；`ambient_ref` 最后又归一化，可能掩盖原始输出流形误差。应先检查未归一化参考的 q、t，再比较坐标。
- `LA1_identity` 把五个样本当 batch、b/Ω 第一维设为5，实际触发 group 广播；比较全零情况下成立却不能证明 B/G 轴契约正确。加入严格形状断言：X=[B,G,d+1,H,W]，b=[G,d]、Ω=[G,d,d]，测试 B≠G 且独立组参数不同。
- `test_la3_gradients_and_lowrank_activation` 检查了真实初始化 g 有梯度、f 首步为零，这是正确的；但“一次 Adam 更新后 A_aux 非零”使用的是已经被随机填充的模块，不证明从真实初始化激活。应 fresh init → 实际任务反传 → step → 检查 A_aux 非零 → 第二次反传检查 f 的预期梯度。对每个分支单独报告，而非仅 any(nonzero)。
- `test_la2_negative_control_padding` 只是将卷积乘0.9，并没有测试不同 padding；应比较零填充、复制填充与边缘手算参考；常值场、脉冲、非对称 tap 都覆盖。
- `test_la1_identity_at_init` 使用 `torch.allclose` 未设置 rtol=0，不能声称绝对误差1e-14。所有硬门直接计算 max_abs，并报告 max_rel 及输入范围。
- 报告中 LA5 未执行，本轮仅需补能影响下一步判断的诊断，不再重复数千项随机几何测试。

### R0.6 训练协议、调度、collector 仍存在遗留问题

`PROTOCOL` 仍为 `rep_h_v2_htar_lgr_rms_v1`，日志 `[MODE]` 仍称 rep_h_v3，无法精确识别 Run4。新协议名使用 `rep_h_v5_strain_v1`，历史原值保留；记录实际 arm、模块数学版本、尺度、scale、branch topology、seed、actual_steps、选择 split。工作源码与实际运行快照分别保留。

`train_CASA.py` 已对 `la.` 参数使用 WD=0，这一修复有效。注意当前 warmup 为 `step<200`，与更早主线仅首 epoch 的实现不同；本轮共同协议不随意更改。

续训问题：checkpoint 只保存 `loader_rng_state.train`，恢复时还访问 `loader_rng_state.evaluation`，可能 KeyError。保存 train sampler/worker generator 和 select loader 的 generator 状态；严格恢复步数、优化器与 RNG；对旧 checkpoint 缺项明确不支持精确续训，不能假装完全可复现。8K→40K 必须从预训练重训，不是 resume。

`collect.py` 从 `probe.get('f1')` 等顶层取值，实际指标在 `probe['val_probe']['F1']`；AP 也未写入原始 JSON。应从正确字段读取 Recall、Precision、OA、F1、IoU、Kappa，并记录 best/last、实际步数、运行时间、是否 test、训练参数/部署资产。AP 需要正确评估后才能写，不得把 `Pre` 当作 AP。缺失用显式 null 与失败状态，不用0填补。正式 TEST 从最后完整区块解析；P1/P2-F 只用 VAL PROBE，严禁混入正式表。

当前 pipeline 比 Run3 进步，但 key 仅 dataset/arm，目录也没有 seed/预算，存在后续多种子相互覆盖风险。`state.completed` 与 JSON 存在即跳过，不验证配置；`placement.json` 只保存活动 PID/log，不保存物理 GPU 与历史；重启 running 字典为空可能重复调度仍运行的任务。修复方法见第10章。禁止根据文件存在就判完成。

### R0.7 最重要的实验归因缺口：空间重复与低秩同时开启

现在 Rep 相对 Plain 同时从8→16个空间系数，并增加18个低秩因子参数。因而 H-Rep-Plain 不是低秩独立贡献。必须构建小型2×2因子矩阵：SpatialExpand=false/true × CenterFactor=false/true。同部署函数族、同初始有效参数、相同训练步数。优先在现有 H-Rep 上做后验分支干预，再选择最少新增训练臂。另补 E-LGR 同接入位置、E/H 低秩公平对照；不把历史 v2 的替换 TAR 实验当作同位置 H-LGR。

### R0.8 验收缺失与报告更新

修正报告第0、5、6节占位，7臂/8臂描述，符号、真实参数、数据与统计范围。P2 40K、部署效率未执行必须明确保留。不得沿用此前“没有可学额外信号”的绝对化结论。无足够证据时使用“本轮未证明稳定收益”。

---

## 3. 新的根因分析：为什么修正以后收益仍小？

### 3.1 当前通道更新不是纯等距变换，但其表达族仍受限

Run3 的 exp(A) 是同组全局等距变换；Run4 是 `R_X(P_X(S)+AX)`，有限步回缩一般不等距。不能再套用 Run3 的“距离不变”否定 Run4。其中心生成元只包含 b 与反对称 Ω，没有独立的对称空间矩阵。原点附近退化为普通旋转加平移，难以直接学习任意各向异性线性伸缩。这是模型族的真实约束，并非已经证实的性能瓶颈。

### 3.2 直接 Lift、回缩与读出的半径依赖（本轮优先数学诊断）

统一 J=diag(1,-I)，X=(t,z)，t=sqrt(1+||z||²)。局部正交标架变换记为 B_X。令

$$L(u)=(\sqrt{1+\|u\|^2},u),\qquad Y=B_X^{-1}L(u).$$

空间读出为

$$Y_s=u+z\left(\sqrt{1+\|u\|^2}+\frac{z^\top u}{1+t}\right).$$

在 u=0 处的局部 Jacobian 为

$$J_{read}=I+\frac{zz^\top}{1+t}.$$

沿 z 方向特征值 t，正交方向特征值1。因此相同大小的局部切位移，经空间坐标读出后，径向扰动可以放大 t 倍。当前通道 b、Ω 和空间核产生的 u 本身还依赖 X，不能把 t 当作全网络 Jacobian 或直接推断梯度爆炸。实际输入半径越大，数值消减、局部位移到读出的尺度差异越值得检查。

若增加对称空间矩阵 S，令 D=diag(0,S)，则

$$u_S=[B_XDX]_s=Sz+\frac{z(z^\top Sz)}{1+t}=J_{read}Sz.$$

在其它更新为零且 S 为小量时，读出一阶增量为

$$\Delta z\simeq J_{read}^2Sz=(I+zz^\top)Sz.$$

径向增益可达 1+||z||²。**这意味着 Strain 并不是随便增加一个对角参数就能安全训练；必须同步控制有效几何尺度和测量真实径向响应。** 该推导是数学事实，不是已观测到的 Run4 根因。

### 3.3 为什么重复方向分支可能没有独立优化收益

修复后的四个空间支路在每个非中心 tap 上有两份独立参数，当前训练 `spatial_kernel()` 先合并再卷积。它是训练系数的展开，而不是四次不同的非线性几何处理；数学上完全成立，但优化机制有限。在无正则、相同梯度历史的理想 SGD/Adam 下，重复 tap 梯度相同，有效步长约翻倍。匹配单支路更新后可能与直接核轨迹近似一致。若观察到收益，需要区分有效步长、低秩因子化、泛化及随机性。

低秩中心生成元 f/g 非线性参数化可能改变优化路径，但当前各组初始 f 完全相同（f0=.8，空间分量均为.6/sqrt(d)），会产生相同的初始辅助方向偏置。暂不武断认为是缺陷，先测量每组 f/g、生成元和实际切位移的多样性，若确有同向集中再改用固定 seed 的分组不同单位向量；对应 E/H 共用初始化，初始 g=0、有效 A=0。只改初始化需独立对照，不与 Strain 合并归因。

### 3.4 真实任务适配与接入位置

当前 LA 作用于已经完成 TAR 时相融合和空间处理的特征，之后仍有 AuxiliaryContext 与欧氏 DCR。已经学习的局部特征可能不需要第二次邻域更新；额外几何算子既可能改善，也可能破坏边界。LEVIR/SYSU 的中心-only 和空间-only 结果方向不同支持“作用位置/数据分布需诊断”的假设，但不证明过平滑。

先保留旧 TAR+DCR、接入32和16两个尺度完成公平验证；之后若稳定收益再考虑替换 TAR 局部 DW/PW，而不是无证据地将骨干、TAR、解码器全部双曲化。此前 CALE 学习度量探针显示双曲距离存在任务适配可能性，但不可直接外推到当前重参数化。

---

## 4. D1：用已有真实 checkpoint 做诊断，优先于新训练

### 4.1 数据与运行证据追回

读取 Run4 实际 runtime、运行 manifest、train.log、best_model.pth、last.pth、pipeline_status、placement。保留实际代码归档。以实际运行源码为准，不将当前工作源码默认为历史实现。若无权重或日志，记录缺失并跳过依赖该证据的判断，不伪造。

固定 train/val 图像子集（例如 train、val 各128张，按原始场景与变化占比分层；数量不足则全用），仅依据训练/验证集，不访问 test。用完整模型 eval 的实际 TAR 输出，而非随机特征或跨轮不匹配的冻结特征。对 CTRL、E/H-Plain、E/H-Rep、H-LGR、H-Channel 读取对应 best 和 last；若可恢复 epoch checkpoints，可增加 epoch2、6、末期，不能用 last 冒充 best。记录样本清单、场景标识、来源、标签缩放、尺度、阈值。

### 4.2 训练轨迹与泛化诊断

读取每 epoch train 总 loss/四级损失、val loss、F1、Recall/Precision、IoU、学习率、best epoch、实际 step、梯度状态。如果能从验证概率离线评估，增加像素 micro AP、AUROC、Brier score 与固定阈值下 PR；若只有 best/last 权重，就只评估这两点，不捏造完整 AP 曲线。AP 采用 sklearn.average_precision_score 等校验实现；无正样本的图像不计 macro AP，但负像素仍进入 micro AP；明确口径。固定0.5是主指标，val 校准仅辅助诊断，不能改变正式 test 门槛。

- 若 SYSU train loss 持续下降而 val loss/AP 恶化：支持泛化问题；若 AP 稳定而 F1 下降：优先检查阈值/分数校准及 FP/FN 变化；若 loss、AP 与 F1 同步波动：进一步检查数据和数值/优化。
- 对比 CTRL 的退化与 H/E 各组退化，判断共同协议问题还是 LA 特异问题。训练集及验证集指标必须在各自正确模式下评估，训练增强分布上的 loss 与无增强 val loss 不直接比较绝对大小。
- 统计各图像及场景的 paired Δ，连通域小目标、边缘（GT dilation-erosion 2px）和内部；不把所有背景误检称为伪变化。背景困难样本须预先定义或人工确认。bootstrap 按原始场景聚类，仅反映样本不确定性，不代替训练 seed 变异。

### 4.3 真实半径、几何数值与梯度

在两个接入尺度逐组统计输入欧氏范数、Lift 空间模长 r=||z||、测地半径 ρ=asinh(r)、时间坐标 t、q 误差（FP64 参考与 FP32）、回缩后 r/ρ；分别给 p50/p90/p95/p99/max、按变化站点/背景站点分组。标签下采样采用面积占比，定义纯变化/纯背景和混合站点；主分割评价仍256分辨率。避免用 `atanh(||z||)` 错误计算半径。

统计 u_sp、u_b、u_Ω、u_aux 的 Riemannian 范数（局部正交标架欧氏范数），总 u，实际更新距离 asinh(||u||)，空间读出更新 ||Y_s-z||、相对更新率以及径向/正交分解。报告 ||u||>某值的比例而非只看均值。计算分支余弦与抵消率 `||sum u_i||/(sum ||u_i||+eps)`，记录高半径样本是否与 FP/FN 或梯度异常相关；不要用参数范数替代输出贡献。

用相同输入对 FP32/FP64 参考、TF32 on/off 分别测量局部运算误差；训练路径默认保持已使用的共同精度协议，但建议 H 几何运算明确 FP32、禁用低精度矩阵运算的风险点，若改变所有 E/H 对照的共同策略则新版本统一执行。记录相对/绝对流形误差，不能靠 clamp/重投影掩盖失败。

### 4.4 分支后验干预（不用重训，但不是训练消融）

在同一 best/last checkpoint 上做以下 eval 模式干预：完整；去掉空间更新；去掉 b；去掉 Ω；去掉 aux；仅主空间核；去掉全部 LA（恢复 identity）。所有其它权重固定，不重新校准、不改变阈值；保留独立 JSON。对 Plain 不存在的分支明确标 N/A；channel arm 的 b/Ω 必须正确统计。分支干预衡量已训练网络对当前分解的依赖，不等于独立训练贡献，因为参数之间可能协同补偿。另测等效总生成元与总核保持不变的重分配负控制，输出应相同。必要时以固定小幅插值 λ∈{0,0.5,1}诊断更新幅值，不按 val 最优 λ 修改主结果。

### 4.5 量化“通道受限”的证据

测量每组 z 的协方差谱、有效秩（例如熵秩 exp(-sum p_i log p_i)）、真实变化/背景在训练集的差异方向；局部切向量及中心更新矩阵的奇异值、对称/反对称部分。对固定 train features 学习一个同维小线性分类头（train），val 评价 AP，使用同样采样、参数、初始化与优化器。比较 CTRL 特征、LA 输入输出及 H/E 对照。此探针用于诊断变化信息是否受损，不代表端到端性能，不以低秩小或秩低单独判失败。若采用新 Strain，验证它是否改善对称方向伸缩与真实变化分离，而不是仅增加通道容量。

---

## 5. I1：先完成 v4 的真实确认和最小优化控制

### 5.1 不再以8K单种子为终点

本轮 H-Rep 两库都略优于 CTRL，同族展开差均为正，符合上一轮“数值稳定、无明显退化、值得完整训练”的条件。即使尚未证明收益，也不应自动淘汰。先完成 R0+D1，再冻结 v4-corrected 版本；不改数学结构，仅修复统计、正确性、执行路径与公平初始化。

**V4-F 主确认矩阵**：CTRL、E-LA-C-Plain、E-LA-C-Rep、H-LA-C-Plain、H-LA-C-Rep；2库×3个预先固定配对种子2333、2334、2335×40K，共30个任务。每个任务从相同 MobileNetV2 预训练重新开始；只用 train/val 选模和诊断。可先两库 seed2333 的10任务，再补2334/2335，不根据第一种子结果更换种子或只报告成功者。若硬件资源不足，按预定顺序完成并明确未完成，不声称稳定。若预算允许追加 H-LGR/E-LGR 及 H-Channel，用于精确归因，不强制首批扩张。

不使用 test 做 V4-F/I1/S1 筛选；所有候选锁定后再统一 test。只有数值不合法、任务梯度不可修复、严重资源不足等硬门可中止单任务，保留失败记录。精度差异是研究结果，不是删任务的理由。

### 5.2 空间重复与低秩的因子拆分

在统一 v4 函数族和相同接入位置，定义：

| arm | 空间展开 | 中心低秩 | 每组训练系数 | 部署自由度 |
|---|---|---|---:|---:|
| H-C-P | 否(8) | 否(36) | 44 | 44 |
| H-C-SRep | 是(16) | 否(36) | 52 | 44 |
| H-C-ARep | 否(8) | 是(36+18) | 62 | 44 |
| H-C-FullRep | 是(16) | 是(36+18) | 70 | 44 |

当前已有 P 与 FullRep，新增中间两组即可；若要在新协议比较，应重跑对应 P/FullRep，不能混用不同训练条件。首轮 SYSU seed2333 8K，仅4臂；LEVIR 复核同一修改。计算空间主效应、低秩主效应与交互，不把多个改变混成一个贡献。若 D1 表明某支路近乎无效且完整训练没有增益，停止它的扩展；若中心低秩有贡献，优先保留它，不必强制四方向空间重复。H-C-ARep 是本轮最值得保留的低成本候选。

### 5.3 MatchedSpatialStep 只用于机制诊断

所有 LA 核 WD=0，主协议 lr=5e-4，空间重复 tap 参数 lr×0.5；中心与低秩因子学习率保持一致。记录每次更新的有效 k、A（总量、方向、范数）及实际局部更新变化。用单步与100步固定 batch、小模型比较直接核、重复核、重复核 matched step。若不含低秩且近似完全重合，说明普通重复空间分支没有新增优化机制；若 matched 与原 Rep 差异明显，先解释优化效应，不将学习率调整作为核心创新。只在 D1/因子实验需要时运行真实额外臂。

### 5.4 共同协议的训练优化，只在有证据时改

SYSU 普遍早峰，先完成 train/val loss/AP 诊断。若 CTRL 与 E/H 都存在明显同类退化，可另开公共协议实验（所有核心臂共同采用）：例如 encoder lr_mult=0.5（保留 body 原lr）作为唯一变量，先 CTRL/H-Plain/H-Rep 同库配对；若没有证据，不改。禁止单独给 H 增强、loss、额外监督或阈值优势。不能将普通优化收益归为双曲创新。不要预设 40K 比8K更好，允许最佳 epoch 提前出现并如实报告。

---

## 6. V5 新设计：Lorentz Strain-Reparameterization（LSR，候选名）

### 6.1 研究假设与范围

如果 v4 完整训练或 D1 显示通道方向变换受限，下一版在同一回缩框架中增加显式的对称通道形变，而不是继续叠加空间分支。首选小型对角 Strain 验证问题，只有它具有机制证据才升级完整对称矩阵与低秩训练展开。同步验证输入尺度是否是放大效应的原因。目标仍是完整双曲点→局部几何更新→完整双曲点，且静态环境线性分支在部署精确合并，不是全局切空间普通卷积后再 Lift 的伪双曲算子。

三个独立假设：

- H-S1：对称方向伸缩改善真实变化与背景的特征可分性，相比相同几何尺度的 A-only 有收益。
- H-S2：相同对称变换容量下，双曲局部几何的收益超过欧氏对应算子，或提供明确精度-部署成本折中。
- H-S3：在相同部署函数族及初始输出下，非线性矩阵因子化的训练展开优于直接训练，而非仅增加部署表达能力。

不能同时宣称三个假设成立。S1 若不成立，不为凑论文堆叠 Strain+RMS+DC+新 attention。

### 6.2 几何定义

空间输入 F∈R^{B×64×H×W} 按8组，每组d=8。每尺度可使用固定正尺度 s（第7章），z=sF，X=L(z)。不使用额外全局原点 Log/Exp 线性模块。

$$J=\operatorname{diag}(1,-I_d),\quad q(X)=X^TJX=1,\quad t>0.$$

$$P_X(U)=U-\langle X,U\rangle_J X.$$

中心矩阵定义为：

$$A=\begin{pmatrix}0&b^T\\b&\Omega\end{pmatrix},\quad \Omega^T=-\Omega,\quad D=\begin{pmatrix}0&0\\0&T\end{pmatrix},\quad T^T=T.$$

首版 T=diag(λ_1,...,λ_d)，允许正负，初始0。完整 T 作为后续条件性变体。D 不属于 Lorentz 李代数（一般），不能称为等距变换；投影后的切向量合法。

$$S_{sp,p}=\sum_{\delta\in\{-1,0,1\}^2} k_\delta X_{p+\delta},\quad k_0=-\sum_{\delta\ne0}k_\delta.$$

$$V_p=P_{X_p}(S_{sp,p}+AX_p+DX_p),\quad Y_p=\sqrt{1-\langle V_p,V_p\rangle_J}X_p+V_p.$$

这对任意有限环境矩阵都保证理论流形合法（若输入合法且数值精确），但不能宣称每个环境分支本身在流形上，也不能宣称输出等距。t>0 由局部正交标架中的 L(u) 和未来向 boost 证明。实际实现用局部正交标架避免 vv 的大数相减。

### 6.3 生产闭式（不显式构建完整 boost）

令 X=(t,z)，空间核输出 S_sp=(a,w)，有

$$u_{sp}=w+z\left(\frac{z^Tw}{1+t}-a\right),$$
$$u_A=\Omega z+tb-z\frac{z^Tb}{1+t},$$
$$h=Tz,\quad u_T=h+z\frac{z^Th}{1+t},$$
$$u=u_{sp}+u_A+u_T.$$

$$r_u=\sqrt{1+\|u\|^2},\quad c=z^Tu,$$
$$Y_t=tr_u+c,\qquad Y_s=u+z\left(r_u+\frac{c}{1+t}\right).$$

最终交给原 DCR 的读出为 `Y_s/s`。当所有更新为0时 Y_s=z，因此输出精确恢复 F（有限精度按容差）。不将坐标除以 s 后的欧氏结果宣称仍在单位双曲面上。模块内部保留完整 Y_t/Y_s 供诊断。

参考实现（形状说明：X=[B,G,d+1,H,W]，T=[G,d,d]，b=[G,d]，Ω=[G,d,d]）：

```python
def strain_update(X, S_sp, b, omega, T):
    t, z = X[:, :, :1], X[:, :, 1:]
    bmap = b[None, :, :, None, None]
    u_sp = 0.0 if S_sp is None else boost_spatial(X, S_sp)
    u_A = torch.einsum('gij,bgjhw->bgihw', omega, z) + t*bmap
    u_A = u_A - z*(z*bmap).sum(dim=2, keepdim=True)/(1+t)
    h = torch.einsum('gij,bgjhw->bgihw', T, z)
    u_T = h + z*(z*h).sum(dim=2, keepdim=True)/(1+t)
    u = u_sp + u_A + u_T
    return inverse_boost(X, lift_grouped(u))
```

对角 T 用逐通道乘，不构造完整矩阵；Ω 与完整 T 可以提前合并为空间矩阵计算 `h` 与 `Ωz` 的联合部分，但投影修正仍依赖 T，不能错误地删掉。更通用部署可先计算环境场 `S=shared_conv(X,K)+(A+D)X` 再调用 `boost_spatial(X,S)` 和逆 boost。Compact 与 DenseRef 对照必须比较完整 Y 和读出。

### 6.4 欧氏公平对照与近原点极限

E 对应分支不 Lift：

$$F'=F+\operatorname{Conv}(F,K)+\beta+\Omega F+TF.$$

H 使用 b=sβ，训练直接存 β，与 E 同数、同初始化、同学习率。旧 v4 s=1 时 β=b，完全恢复现有数学族。对于固定有限 F、K、β、Ω、T，当 s→0，t=1+O(s²)，z=sF；u_sp=sConv(F,K)+O(s³)，u_A=s(β+ΩF)+O(s³)，u_T=sTF+O(s³)，逆 boost 空间输出 Y_s=sF+u+O(s³)。所以

$$Y_s/s=F+\operatorname{Conv}(F,K)+\beta+\Omega F+TF+O(s^2).$$

这提供一个严格的近欧氏极限对照，帮助解释几何尺度是否影响性能。不要称“s 就是流形曲率”；单位 Lorentz 流形未变，s 改变欧氏特征进入流形的有效半径及拉回度量。E 在对应公式中尺度完全抵消，保持同函数族。若采用有限步长限制等额外机制，必须为 E 提供同等函数并独立对照。

### 6.5 训练多分支设计：先对角诊断，再完整对称展开

第一阶段 Strain-Diag-Plain：原始 v4 空间单核(8) + A(36) + 对角 T(8)，每组52。与同一接入位置、相同尺度的 A-only(44) 比较，并提供 E 对应组，明确是函数族扩展，不是同容量重参数化。对角版本既便宜又能隔离各向异性伸缩，不立即做复杂矩阵分解。

若需要更强通道关系且诊断支持，第二阶段 Strain-Sym：T 是独立的8×8对称矩阵，36自由系数（含8对角、28非对角）。Plain 直接学习这些系数；Rep 在主对称矩阵之外增加低秩对称辅助分支

$$T=T_m+T_a,\quad T_a=ab^T+ba^T.$$

注意这里 a,b 为对称因子（建议代码命名 `strain_f,strain_g`，不与 Boost b 混淆）。a 为每组固定 seed 的非零单位向量、b=0，初始 T_a=0，b 有梯度，a 的首步零梯度符合理论。不要同时双零初始化。T_a 的秩≤2，符号不受 PSD 限制，因此可学习伸缩与压缩。对称矩阵加法封闭，整个展开部署仍为相同完整对称 T，不提升部署自由度。

主 A 的低秩辅助分支可继续采用 `A_aux=fg^TJ-gf^TJ`；是否保留由 v4 因子实验决定。为了隔离 T 的展开收益，首轮固定 A 和空间的参数拓扑（例如都用 Plain），只比较 T 直接 vs T+低秩。只有两类低秩分别有证据才组合；不能一个 Rep 同时增加空间、A、T 三种展开后将提升归因给单个分支。

**一个更简洁的正式候选**：空间单核 + A 主生成元 + T 主对称矩阵 + T 低秩辅助（如 A-Rep 无证据则删除），所有分支同一切空间。若对角 T 已足够且完整 T 无收益，保留对角版，承认该几何扩展本身没有独立结构展开证据，继续使用已验证的 A-Rep 或停止该候选。

### 6.6 严格折叠证明与工程口径

令 k*=Σ_i k_i，A*=Σ_j A_j，T*=Σ_l T_l。构造 Wδ：

$$W_\delta=k^*_\delta I_{d+1}\quad(\delta\ne0),\qquad W_0=k^*_0I_{d+1}+A^*+\operatorname{diag}(0,T^*).$$

因为所有分支在同一个 X 的切空间投影之前以环境向量线性相加，P_X 对环境输入线性，故训练展开与部署聚合严格相同：

$$Y_p=\mathcal R_{X_p}\left(P_{X_p}\left(\sum_\delta W_\delta X_{p+\delta}\right)\right).$$

该结论对所有合法 X、相同 padding、相同系数、相同共享几何映射成立；不要求各分支单独归一化。禁止在分支回缩后再平均并声称可折叠。任何动态统计若不能冻结为静态线性系数，不能算进这个静态折叠证明。

- **DenseRef**：实际用 grouped 3×3 环境矩阵卷积，再共享切投影与回缩，作为独立正确性参考。
- **CompactDeploy**：保存 k、β、Ω 上三角、T 对角/上三角及固定 s；执行共享空间卷积与中心矩阵乘法，联合成一次局部回缩。这是一个结构化核的计算实现，但不是一次普通稠密 conv 调用。公开文稿应区分“一个部署几何算子/矩阵核”与“一个硬件卷积算子”。
- 条件性 fused CUDA/Triton 只有在 PyTorch Compact 真实 profiling 证明瓶颈后再研究；本轮不强制编写内核，不虚报已实现。

### 6.7 参数与计算账本

每尺度8组，两尺度16组。下列均为局部算子，不含骨干、TAR、DCR；完整核存储比独立自由度多每组一个中心 tap，固定 s 另计。

| 函数族/训练拓扑 | 每组训练参数 | 每组部署自由度 | 两尺度训练参数 | 两尺度完整紧凑系数 |
|---|---:|---:|---:|---:|
| v4 Plain | 44 | 44 | 704 | 720 |
| v4 FullRep | 70 | 44 | 1120 | 720 |
| Strain-Diag-Plain | 52 | 52 | 832 | 848 |
| Strain-Sym-Plain | 80 | 80 | 1280 | 1296 |
| Strain-Sym-TRep（只展开 T） | 96 | 80 | 1536 | 1296 |
| Strain-Sym-A/TRep（不展开空间） | 114 | 80 | 1824 | 1296 |
| Strain-Sym-FullRep（含空间） | 122 | 80 | 1952 | 1296 |

最后一行是容量账本，不是本轮默认运行臂。Strain-Sym-TRep 训练/部署独立自由度比1.2，按完整紧凑系数约1.185；整网比例由于骨干占主体会远小于局部比例。不要夸大参数压缩。

16组完整稠密 H 矩阵核仍为11664系数；在32×32+16×16（1280站点）两尺度上，每像素8×9×9×9=5832 MAC，约7.46M MAC / 单对已融合特征；紧凑空间共享卷积每像素8×9×9=648 MAC，中心环境矩阵乘8×9×9=648 MAC（若按全矩阵计），合计约1.66M MAC，未含 Lift/boost/retract、内积、除法、sqrt、padding、展开权重等；不是完整 FLOPs。实际 E/H 延迟与显存必须实测。参数少不保证更快。

---

## 7. 几何尺度诊断与尺度受控变体（不能省略）

### 7.1 先做固定模型的数学/真实特征诊断

以 train 固定子集、原始 TAR 输出为准，统计每尺度每组 r 分布。选择共同尺度 s 不使用 val/test 标签，不按最终 F1 搜索。推荐每尺度单标量，使用预先固定的训练分位数公式：

$$s_i=\min(1,\;2/(Q_{0.95}(\|F_{i,g,p}\|)+\epsilon)).$$

该选择是工程候选，目标使参考特征95分位空间模长约≤2，不是证明这是最优半径。用统一 CTRL train checkpoint 或预先固定的初始化参考提取（记录选择）；所有配对 H/E 臂使用同一 s_i，并记录实际训练中的漂移。无效/零分位数设 s=1。不得依据各臂最终 val F1 分别挑选 scale。若 v4 真实 r 本来较小、无径向放大证据，则直接 s=1，跳过额外训练。

用同一固定 F、固定 β/Ω/T/k 在 s∈{1,0.5,0.25,0.125}（合成数值诊断，不是四个训练超参）比较 H 与 E 差值、径向/正交响应、梯度奇异值估计与 q 误差。验证近欧氏极限、检查小 s 除法放大舍入误差；不将 s→0 的极限用于实际 s=0。真实训练只比较 s=1 与预注册 s_i 两种；若 s_i 与1相同不重复运行。

### 7.2 可选稳定步长，不改变本轮核心公式

若观测到实际 u 的长尾和几何错误，首先减少输入有效半径、统一优化器并检查代码。只有仍有长尾时才考虑共享、平滑、无学习参数的局部更新界（例如 u'=u/sqrt(1+||u||²/τ²)），τ 由训练分布及预注册策略决定。该非线性必须位于所有分支求和之后、训练与部署共同保留，所以不破坏静态系数折叠；但它改变部署函数族，E 需使用相应相同形式，并且作为单变量独立试验。不默认启用，不把裁剪掩盖为数学正确。若采用则近欧氏极限仍须重新验证。没有真实证据就不加。

---

## 8. 数学仿真与正确性验收（本轮精简且针对风险）

新目录 `models_RepH/Simulation/Lorentz_Strain/`，不覆盖 `LA_LGR_Corrected/`；以 PyTorch FP64 为主要独立参考，MATLAB 如需使用只验证矩阵与几何公式，不重复大规模合成训练。

### S0 基础修复回归

- v4 正确性、各 arm 参数拓扑、旧 E 路径去冗余后输出一致；真实 g 激活；真实 logits 概率阈值；完整部署 state_dict 往返与设备迁移。
- 比较 `none` 与所有零更新臂整网四级 logits、概率；同一初始化权重、BN eval、固定输入。初始输出差目标≤1e-6 FP32（实际按层尺度记录），不强求训练/验证不同 BN 模式逐位相同。
- 对训练、val、test 划分代码做单元测试：val-only 不构建/访问 test；正式模式强制 `--selection-split val`。数据标签灰度≥128、形状与增强同步。

### S1 局部几何代数与形状

- d=2,4,8（生产8，参考可扩展）与 B≠G；随机合法输入、b、Ω、T、signed k。独立构造 Wδ 与 P_X、R_X，比较完整点与闭式。
- 检查 q=1、t>0、切正交、恒等、常量场（空间-only 应保持不变，中心 strain 可以合法改变）。检查旋转/boost 的特例；T 只非零某个对角元素的响应，验证对称矩阵的正负方向；对称因子 rank≤2。
- 验证 Strain 一阶公式：固定 z，小 εT，用中心差分比较 `(Y_s(εT)-Y_s(-εT))/(2ε)` 与 `(I+zz^T)Tz`。验证通道局部读出 Jacobian `I+zz^T/(1+t)`。验证 s→0 时 H-E 差按 O(s²) 下降，报告失去精度的最小 s 区间。
- FP64 适度输入半径范围 max_abs 目标1e-10；压力档 r=4/8/16 另列，并报告尺度相对误差。禁止默认把压力档失败算通过。

### S2 折叠和负控制

- Plain / 空间Rep / ARep / TRep，H/E，固定 s=1与s_i，复制 padding。随机非零参数和真实训练参数分别检查展开与 Compact 与 DenseRef；检查完整 Y 和输出概率。
- 训练态若无动态统计，则仅参数展开不同、前向同函数；eval fold 是工程验收口径。误差同时记录最大绝对值/相对值、四级 logits/概率及阈值翻转率；整网 strict FP32 首级最大概率差≤2e-4（历史口径），目标所有四级差都≤2e-4；真实 val 固定样本二值差目标0，非0时定位近阈值样本，不宣称逐位等价。
- 负控制：错 padding、错中心符号、漏掉 T、错误 group broadcast、重复 sigmoid、漏 buffer，应由检查实际捕获。测试部署状态无训练分支，严格重载后的输出一致。

### S3 梯度、学习与实际分布

- FP64 finite diff / autograd gradcheck：空间 tap、β、Ω、T diagonal、T off-diagonal、低秩 f/g、strain_f/strain_g；检查输入梯度及每组可达性。远离不可微分点（本模块无 abs 的地方使用通用连续参考）。
- fresh init：所有主系数0，f非零、g0；第一步 g 梯度应有非零任务信号（选非退化样本）；f首步可零；一次真实 Adam 更新后 A_aux 或 T_aux 非零，随后 f 获得有效梯度。分别验证 E/H，冻结/静态不误判。
- 小学习实验只做两个：固定 teacher 核回收（验证同部署族可达、匹配初始化、学习率/优化预算）和真实 train/val 特征上的短 probe。teacher 目标若由不同 H/E 映射生成，只做同族误差比较；AP/F1 任务必须同标签。禁止用近机器精度的 NMSE 细微差异宣称泛化优势。无合成增益不自动阻止真实短训。
- 实际 train batch 3–10步、同一增强/监督，记录损失、梯度、有效参数、半径、输出更新；独立冒烟目录，不污染正式任务。GPU 实际32批先试一个稳定任务再安排并行。

### S4 本轮独立快速数值检查

本文末尾附本次辅助 Python FP64 检查的结果（若当前执行成功）：验证公式与独立环境投影、Strain 一阶导数、近原点 E 极限和折叠。它只验证候选数学，不代替仓库测试、GPU 或训练结果。


本次独立数值核对：NumPy FP64，随机种子2333，100个8维站点，F 每维正态标准差0.4，b/Ω/T 使用非零小随机系数，环境空间分支为随机向量。结果：

| 检查 | 实测最大误差 |
|---|---:|
| 完整闭式 vs 独立环境切投影+回缩（不做二次归一化） | 4.44e-16 |
| q(Y)-1 | 1.78e-15 |
| 对称形变中心差分 vs 一阶导数（ε=1e-5） | 1.55e-11 |
| 两个零和邻域核+中心矩阵 vs 合并环境场 | 2.91e-16 |

近原点极限检查（无空间项，E 与 H 使用相同 β、Ω、T）：s=1/0.5/0.25/0.125 时 max|H-E| 分别为0.751960/0.167304/0.040314/0.009982，符合小尺度差异近似二阶衰减的预期。不是任务性能或实际特征统计。以上仅为本次独立小型数学核对，并未执行仓库新模块的 autograd、GPU、训练及部署测试。

## 9. 源码文件级改造与实现要求

仅修改探索线 `models_RepH/Code/` 与本轮脚本；保持 `models/` 主线及以前运行的冻结源码不动。已有 `la_lgr.py`、`la_lgr_corrected.py` 的旧接口用于复现，不删除历史实现。对 Corrected 做非数学行为修复时，使用新的运行版本并记录变更。

| 文件 | 修改内容 | 验收重点 |
|---|---|---|
| `model/layers/lgr_geometry.py` | 复用 Lift/boost/inverse_boost、对齐零和核；检查 shape/device/dtype 与有效半径，不改变旧数学 | 独立 FP64 参考与边界负控制 |
| `model/layers/la_lgr_corrected.py` | E 路径不重复 Lift/环境卷积；去除部署无效 buffer；补齐独立空间/中心展开开关，导出实际系数 | V4 同参数相同输出，旧 arm 可复现 |
| 新 `model/layers/lorentz_strain.py` | Strain-Diag、Strain-Sym、TRep、对应 E；固定尺度 s；H 保留完整坐标；compact 与 dense 参考 | 统一局部回缩、梯度、真折叠 |
| `model/casa_net.py` | 显式新 arm 配置表，保持 legacy TAR 和 DCR；LA 位于 TAR 输出与 context 之间的第2、3尺度；支持诊断输出 | 无隐式 string prefix 选择、共享基线初始参数 |
| `train_CASA.py` | 正确 logits/prob、协议名、seed、优化器参数组、train/val/test、best/last、完整训练与部署账本 | 真实8K/40K统一协议、严格无 test 泄漏 |
| `tools/smoke_la_corrected.py` | 使用真实 logits 与共同 loss；synthetic smoke 与 real smoke 分开 | 正确监督、fresh init、每分支梯度 |
| `tools/deploy_check_la.py` | 修复 sigmoid 错误、真实验证样本、四级输出、保存加载、明确权重统计 | 重新核查 Run4 和新模型 |
| 新 `tools/diagnose_la.py` | 读实际 manifest/checkpoint，输出分支统计、几何诊断、val 干预、分桶 | 正确 checkpoint、同图像样本、无 test |
| `profile_CASA.py` | 支持新 arm/deploy-only，实际参数与 FLOPs/MAC 账本、延迟、吞吐、显存 | 不漏非线性几何成本，不重复 Lift E |
| `tests/test_la_lgr_corrected.py`、新 `tests/test_lorentz_strain.py` | 按 R0 与 S0–S3 验收；部署重建严格重载 | 失败必须非零退出，非空测试 |
| `Simulation/Lorentz_Strain/` | 独立数学参考与结果表、D1/I1 分析、最小学习诊断 | 旧实验保留、原始结果可复现 |
| `train_scripts/CASA-RepH/Run5_LorentzStrain/` | 唯一 pipeline.py、run_one.sh、分阶段 jobs、collector | 单任务独立 seed/预算/attempt，队列可恢复 |

### 9.1 新模块接口与数据流

约定输入是 `F:[B,64,H,W]` 的普通 TAR 特征，内部重排为 `[B,G,8,H,W]`。H 路径 Lift(sF)，计算空间场/李代数场/形变场，统一回缩，返回 `Y_s/s:[B,64,H,W]`；E 路径直接计算对应欧氏增量，无 Lift、无 Boost、无未使用卷积。两条路径共享相同核参数化、相同固定尺度设置（E 可不执行被抵消的数值操作）。

`forward(x, return_diagnostics=False)` 默认只返回特征；诊断模式用显式 hook 或返回结构，不改变正常输出。不要每个 step 把大张量转 CPU、强制 `.item()` 或存整幅双曲特征，避免显存和同步瓶颈。只在预定义采样步或独立 eval 诊断时采集。

```text
MobileNetV2 (A/B 共享，24/32/96/320)
  -> 原始四尺度 TAR (64ch, 64/32/16/8)
  -> [Identity, GeometricAdapter, GeometricAdapter, Identity]
  -> AuxiliaryContext (module=none 的既有行为不变)
  -> 原始 DCR -> 共享 head -> 四级 logits
  -> BCE+Dice 共同训练；主级 prob>0.5 评价
```

本轮仍为欧氏骨干+双曲局部算子+欧氏解码的混合模型，不称全双曲网络。若日后替换 TAR 局部块，应先保留原时相融合和 SiLU 位置，构造 E/H 对照，不能只改变 H 的整个局部拓扑。全双曲 TAR/DCR 本轮不执行。

### 9.2 新 arm 配置建议（实际实现时明确字段，不靠名字猜）

```python
@dataclass(frozen=True)
class GeometryArm:
    family: str                # e / h
    spatial: str               # none / plain / rep
    center: bool               # A 主生成元
    center_lowrank: bool
    strain: str                # none / diag / sym
    strain_lowrank: bool
    scale_mode: str            # unit / train_calibrated
    matched_spatial_step: bool
    levels: tuple[int, ...] = (1, 2)  # 0-based
```

只注册实验矩阵实际使用的臂，不引入大量未用兼容开关。`strain_lowrank=True` 只允许 `strain='sym'`；A 低秩只有中心族存在才启用；空间-only 不创建无效 b/Ω 训练参数或无效零 buffer；`none` 整个模块不构造。每个 arm 自动打印训练系数、部署自由度、实际资产系数和各尺度 shape；异常配置直接报错。

### 9.3 初始化与优化器配对

所有候选从相同预训练初始化骨干；相同 seed 的 TAR、DCR、head、context 公共参数必须一致，而不仅是整个程序 `manual_seed(seed)`。尤其将来随机初始化每组低秩 f 时，使用独立 `torch.Generator` 或 `torch.random.fork_rng()`，避免消耗公共 RNG 令后续层不同。启动前比对公共 state_dict 张量；同种子同数据顺序，记录 sampler/worker RNG。低秩 f 非零、g零，主有效系数全零。全部模型共享同一主训练预算、WD、损失与学习率调度；不将 H 的低秩额外调参而 E 不调作为公平对照。新形变参数采用同类 LA no_decay 组（统一 WD0），默认 lr5e-4；MatchedSpatialStep 是单独诊断组，只有重复 tap lr 减半且 WD 保持一致。日志打印 optimizer groups 中实际参数名/数量与 lr_scale。禁止使用上轮训练权重初始化正式新候选。

---

## 10. 服务器运行与结果管理

### 10.1 启动前

先读项目 `AGENTS.md`、`README.md`、`.codex/STATE.md`、`.codex/SERVER.md`，核实真实运行环境和 GPU 占用。用户本次要求的是方案，执行代理需依据用户对新训练轮次的明确授权再启动。服务器连接通过现有 `.codex/ssh.py`、`.codex/status.py` 或项目指定工具，不输出凭据。禁止停止外部任务或覆盖活动源码。

项目路径 `/home/yqwang/projects/CASA-CD`，数据 `/share_datasets/CD`，预训练 `pretrained_weight/mobilenet_v2-b0353104.pth`。Run4 脚本使用 `/home/yqwang/miniforge3/envs/lsrep/bin/python3`；实际新轮先确认可用依赖，不因默认 `casacd` 而盲目切环境。记录 Python、Torch、CUDA、cuDNN、GPU、驱动和精度设置。

新轮运行根目录建议 `/home/yqwang/outputs/CASA-CD/CASA-RepH/Run5`，checkpoint 按项目现行规则优先放 `/share_datasets/yqwang/checkpoints/CASA-CD/CASA-RepH/Run5`（如果项目当前 RepH 有独立约定，使用一致的对应路径并在 manifest 明示）。旧 Run4 checkpoint 不移动、不删。日志按 `train_scripts/CASA-RepH/Run5_LorentzStrain/` collector 统一适配，建议规范 `train_log.txt`；保留完整原始日志。

### 10.2 唯一调度器

`pipeline.py` 是本轮唯一调度器。job identity 必须包含 stage/dataset/arm/seed/steps/runtime_version/attempt；输出与 checkpoint 路径同样包含这些字段。建议示例：

```text
Run5/outputs/V4F/SYSU-CD-256/h-la-c-rep/seed2333/steps40000/attempt01/
Run5/runtime/v4-corrected-fixed/Code/
Run5/runtime/v5-strain/Code/
Run5/analysis/D1/
```

每个冻结 runtime 保存实际 `source_code.tar.gz`、manifest、启动命令；不覆盖旧运行目录。不新增哈希机制。使用原子状态写入与单实例锁；启动/重启先核实状态中的 PID、命令、物理 GPU 及实际进程是否仍存活。仅 `rc=0`、对应阶段完整结果、manifest 匹配实际训练预算与 seed、必要部署检查通过才可判为完成。不能仅凭 `val_probe_result.json` 文件存在跳过。失败保留原日志与权重，记录原因，不自动重启。重跑需新 attempt 与明确授权。

根据实际显存与留量两卡补位，默认 LEVIR→SYSU；可跨库填空。先测单任务真实峰值再决定 slots，不能照搬 Run4 默认 GPU0 两槽。记录每个任务实际物理 GPU、开始/结束时间、PID、退出码、资源情况和 attempt；placement 不只保留 active 项，也保留历史。使用项目规定的实时 `pipeline_status.json`。自动化不得用工具目录假冒实际后台任务状态。

### 10.3 训练协议（首轮固定）

| 项目 | 值 |
|---|---|
| 数据 | LEVIR-CD-256、SYSU-CD-256，原 A/B/label/list |
| 输入 | 256×256 RGB，label gray≥128，A/B/label 几何同步 |
| batch | 32（若实测不能运行，优先减少并行槽；必要时共同改变 batch 并重建对照） |
| seed | P1=2333；完整配对2333、2334、2335；事先固定 |
| 优化器 | 当前 Adam/GradMultAdam 路径，betas=(0.9,0.99)，eps=1e-8，主 lr5e-4，LA WD0，其它沿用当前协议 |
| lr | poly 0.9，step<200 warmup，以实际当前实现为准；不沿用旧版仅首 epoch 的描述 |
| loss | 原四级 BCE+Dice、`module=none` 下现有共同辅助监督行为，不添加新 loss |
| 增强 | resize、随机裁剪恢复、翻转、90°旋转、时相交换；维持工作源码共同协议 |
| 训练选模 | train 训练，val 最高 F1@0.5，ties 更新；val-only 不访问 test |
| 正式评价 | 方案锁定后独立 test，prob>0.5，不调阈值；报告 Recall/Precision/OA/F1/IoU/Kappa |
| 步数 | 8K 或40K目标，按完整 epoch 向上取整；运行日志记录实际 steps |

按 Run4 报告推算 LEVIR 8K=8214（37×222），40K=40182（181×222）；SYSU 8K=8250（22×375），40K=40125（107×375）。以实际 loader 长度核实，不直接硬编码为结果。当前 40K 预算与此前 8K 不同，必须从预训练重新训练。

示例命令（新 arm 名称以实现和验收为准，现有 `--la-arm h-la-c-rep` 已存在；建议新参数使用明确 arm config，而非擅自改变同名 arm 行为）：

```bash
cd "$RUN_ROOT/runtime/v4-corrected-fixed/Code"
CUDA_VISIBLE_DEVICES="$PHYSICAL_GPU" "$PY" -u train_CASA.py \
  --dataset-root /share_datasets/CD/SYSU-CD-256 \
  --output-dir "$OUT" --checkpoint-dir "$CKPT" \
  --pretrained /home/yqwang/projects/CASA-CD/pretrained_weight/mobilenet_v2-b0353104.pth \
  --module none --reph-arm legacy --la-arm h-la-c-rep \
  --tar-variant reparam --decoder-variant reparam --reparam-mode reparam \
  --max-steps 40000 --batch-size 32 --seed 2333 \
  --selection-split val --val-only --device cuda:0 --num-workers 2
```

正式评价建议提供独立 `eval_locked.py`：读取已锁定的最佳 val checkpoint 与实际 runtime manifest，转换部署模型后对 test 只做一次固定协议评价，避免为 test 重跑选模。正式区块及 collector 与项目规范一致。`--val-only` 时 `test_evaluated=false`，不得生成 `=== TEST RESULTS ===`。

---

## 11. 下一轮实验矩阵与执行决策

### 11.1 阶段 A：立即执行的最小工作

R0 + D1：修复运行时与报告的真实错误，读取 existing checkpoint，重做部署检查；不重训即可完成的任务优先。S0–S3 验证 v4 修复版本与新 Strain 数学。不要因此阻塞已经数值稳定的 v4 完整训练。

V4-F：5臂×2库×3seed×40K，共30任务，第5.1节固定矩阵。目的不是寻找最高单个 seed，而是确认目前 H-Rep 的微弱正向究竟是否稳定。优先完整核心矩阵而非新一轮几十个8K变体。

可先补 2×2 低秩/空间因子短训（第5.2节）。其定位是解释 V4-F，不是替代 V4-F；若资源紧张，D1 后验移除先做，新增因子臂在 v4 核心完整验证后安排。若 I1 的新候选要替代旧 H-Rep，则完整训练时必须同时重训对应同族 Plain 和 E 对照。

### 11.2 阶段 B：几何尺度与 Strain 的最小筛选

若 D1 发现实际半径较高、径向放大/数值长尾，首先做尺度受控试验：同一 H-Plain 或 H-Rep 在 s=1 与 train_calibrated 下配对（E 数学族不变，保留同轮 E/CTRL）。先 SYSU 8K，LEVIR 用相同预定策略复核，不能分别试多种 s 挑最好。若有收益且证据支持，则锁定 s 供后续 Strain 所有 H/E 对照共享。若无收益则保留 s=1，不重复调参。

V5-S1 只测试对角 Strain 的函数族扩展，4臂：

| arm | geometry | 空间 | 中心 A | T | 展开 |
|---|---|---|---|---|---|
| E-A-P | E | Plain | 是 | 无 | 无 |
| H-A-P | H | Plain | 是 | 无 | 无 |
| E-Sdiag-P | E | Plain | 是 | diag | 无 |
| H-Sdiag-P | H | Plain | 是 | diag | 无 |

同一尺度、接入位置、预算；先 SYSU seed2333 的4任务，LEVIR 同4任务验证，共8个8K短训。若已经有完全同版本同配置的 A-P 对照，可复用并写明；不能复用不同尺度或不同协议的老结果。A-P 与 Sdiag-P 部署族不同，比较的是新增伸缩表达，不是重参数化贡献；H/E 的 Sdiag-P 参数数和初始状态相同。

计算 Δ_strain_H=H-Sdiag-P−H-A-P，Δ_strain_E=E-Sdiag-P−E-A-P，以及交互 Δ_strain_H−Δ_strain_E。结合变化/背景可分性、方向伸缩、FP/FN 和实际更新幅值。若两族都同幅获益，说明伸缩容量有价值，不足以证明双曲。若 H-only 明显负向，检查真实半径/几何数值；不能将 H 额外调 s 而 E 不同条件作为公平结果。

### 11.3 阶段 C：真正的对称低秩结构重参数化

仅在 S1 显示方向伸缩有值得继续的证据（例如小目标/背景判别改善、两库无明显退化，或 D1 显示跨通道对称变换确实不足）时，进入 V5-S2：完整对称 T；所有其它空间/A 拓扑固定。四臂如下：

| arm | 每组训练系数 | 每组部署自由度 | 目的 |
|---|---:|---:|---|
| E-Sym-P | 80 | 80 | 欧氏直接完整对称矩阵 |
| H-Sym-P | 80 | 80 | 双曲直接完整对称矩阵 |
| E-Sym-TRep | 96 | 80 | 欧氏对称低秩展开 |
| H-Sym-TRep | 96 | 80 | 双曲对称低秩展开 |

先 SYSU 8K，再 LEVIR 8K，共8任务（若资源限制可按任务队列分批，最终仍需两库）。已有同轮 CTRL 和 A-P/Diag-P 用作容量比较。此处 T 的完整部署族是相同的，TRep 的任何收益才有机会归因为训练参数化而非部署扩容。

若 A-Rep 与 TRep 均有独立贡献，才考虑 A/TRep 联合（不增加空间重复）；用单独 ARep、TRep、联合、直接 Plain 进行因子对照。若没有证据，不执行。**本轮默认不做所有变体的全排列。**

### 11.4 40K 正式确认与锁定

V5-F 仅在候选数值合法、梯度与分支贡献得到证据、无持续明显退化且部署成本合理时启动；候选选择依据 val，与 test 无关。最小矩阵：CTRL、E-Sym-P、E-Sym-TRep、H-Sym-P、H-Sym-TRep，2库×3seed×40K=30任务。若最终采用其它同部署族（例如对角 Strain + 已验证 ARep），用其真实 Plain/Rep E/H 替换，不混用 Sym 结果。必要时加入 H-A-P/旧 H-Rep 证明新增 Strain 独立贡献。已经完全相同的 CTRL 可复用，但必须记录共同协议、实际 runtime 和 seed 一致。

预算安排原则：先完成 V4-F；V5-S 是条件性迭代，不保证所有阶段都要运行。若 V4-F 已经给出可信正向收益，先验证部署效率和替换旧 TAR 局部块，再决定是否还需要 Strain。若 V4-F 仍无收益，结合 D1/S1 选择新的机制，不能只通过改变名称继续重复同样实验。资源不足时先做已锁定的完整配对任务，不能仅保留成功模型。

建议实际意义门槛：平均提升约0.3pp 值得作为候选正向证据；约0.5pp 一致退化需要重点定位；但必须提供配对均值/标准差、每个 seed、跨库方向、实际成本及不确定性。没有经过多种子估计的“噪声带”不能作为显著性阈值。三种子结果仍要谨慎，不用“普遍、显著、SOTA”代替数据。最终固定模型后才访问 test，正式指标不用于选择新结构、seed、阈值或报告最有利样本。

### 11.5 三项核心贡献的分离

对每库和每 seed 分别计算：

- 几何：H-Plain−E-Plain，及 H-Rep−E-Rep。
- 重参数化：H-Rep−H-Plain；欧氏对应 E-Rep−E-Plain。
- 交互：上述 H 与 E 的 Rep 差之差。

对新增形变另计算 Strain−A-only，并报告增加的实际系数与计算成本。整体收益=候选−CTRL。以上差值使用 F1 百分点（乘100），每库单独报告配对均值与标准差，不能将不同数据集的像素池合并为独立训练样本。若只有同族 Rep 相对 Plain 有收益而不高于 E/CTRL，应定位为特定双曲算子的优化证据，不能夸大整体价值。若 H/E 均不优且成本变差，应如实判断当前机制无足够任务价值。

---

## 12. 部署与轻量化：实际工程验收

### 12.1 完整部署模型不是仅 `to_deploy()` 的数学结果

- 训练模型 eval → 独立复制转换 → 删除训练分支和训练辅助系数 → 保存实际部署 state_dict/arch → 新建 deploy-only skeleton 严格加载 → CPU/GPU 迁移 → 重新评价固定 val 样本。
- 完整四级 logits、概率、阈值翻转、双曲点 q 与 t、各尺度误差；训练入口首级概率门2e-4、目标四级均通过。随机输入、真实小/大变化、全背景、边界样本及训练后高半径样本均覆盖；任何异常单独记录。
- 参数账本逐项统计训练可学习参数、部署权重/折叠 buffer、运行统计 buffer、实际文件大小。紧凑存储与 DenseRef 实际系数分开，不用整网训练参数冒充部署参数。

### 12.2 GPU 实测（RTX5090，实际机器为准）

统一 256×256 RGB 图像对，batch1 延迟与 batch32 吞吐（若显存不允许，统一较小 batch），FP32 strict 对比及实际部署精度模式分别记录。固定硬件、Torch/CUDA、TF32/AMP 状态、同输入、同计时方法，运行 `eval()+torch.inference_mode()`，GPU 同步；建议 warmup100、测量300次、三轮重复，报告中位数、p90、均值与峰值显存。训练显存另测（包括 backward）。报告整网及局部模块，比较 CTRL、E/H Plain、未折叠 Rep（eval）、CompactDeploy、DenseRef；如果训练实现本来先合并核再前向，未折叠 eval 与部署差可能极小，这是事实，不虚报结构速度收益。

THOP 等统计若忽略 boost、逐元素、sqrt、除法、矩阵重构或函数式 conv，需要单独手算并注明；MAC 与 FLOPs 约定统一。不能把完整稠密 grouped conv 视为普通 depthwise，也不能把结构化实现的多个实际 kernel 调用虚报为一个硬件算子。

### 12.3 若结构最终有效，才做替换实验

目前是额外 adapter，不会自动减少旧 TAR/DCR 成本。若确认 H-Rep 或 Strain-Rep 精度与机制优势，下一轮独立替换原 TAR 第2、3尺度局部 RepLocalBlock：保留 temporal 融合及输入输出64ch，在相同位置分别比较旧 DW+PW、E 几何替代、H 几何替代，必要时使用相同输出通道混合层保证容量公平。计算实际移除的原权重与新增几何核；先测精度-延迟折中，不能仅靠“参数少”证明轻量化。此阶段不在 Run5 主矩阵内。

---

## 13. 失败模式、下一步判断与止损

| 观测结果 | 支持的判断 | 下一步（单一主要因素） |
|---|---|---|
| V4-F H-Rep−H-Plain 两库多种子均正，且 H/E 交互合理 | 展开机制存在初步证据 | 因子消融、效率与替换验证；不必强制 Strain |
| V4-F H-Rep 只改善一个库或少量 seed | 数据依赖/不稳定 | 报告配对分布，结合 D1 定位具体场景与尺度，不挑 seed |
| SYSU best 提升、last 退化，E/H/CTRL 都类似 | 共同训练或泛化问题 | 先查 train/val 曲线与校准，必要时统一优化协议单变量对照 |
| H 高半径、径向增益与错误相关，scale 控制缓解 | 有效几何尺度可能为原因 | 固定尺度策略后同族重训，不额外加多个 gate |
| ARep 非零但移除几乎不影响、训练因子实验无收益 | 低秩展开未证明有价值 | 删除该辅助，保留直接中心；尝试有证据的 TRep |
| 空间重复 matched 后与 Plain 轨迹相同 | 重复 tap 只是步长重参数化 | 停止重复空间分支扩张，保留真正有独立优化行为的因子分支 |
| Strain 在 E/H 均提升且幅度类似 | 通道容量而非几何特殊优势 | 诚实归因；保留 E 对照，不能包装为双曲贡献 |
| H-Strain 提升、TRep 不提升 | 几何表达候选有效，展开无证据 | 保留 H-Plain 作候选，继续独立验证展开，不宣称重参数化精度贡献 |
| H-Strain 与 H-Rep 都无收益，且 E 对照更好 | 当前空间/通道算子未证明任务价值 | 停止该局部族继续堆叠；转向明确任务作用点（见13.1） |
| 数值错误、无真实任务梯度、fold/reload 失败 | 实现不正确 | 修复并重新验收，不将失败当作机制负结果 |
| 精度相当但实际延迟/显存明显变差 | 工程价值不足 | 先定位瓶颈，必要时缩减接入尺度；不宣称轻量部署 |

### 13.1 如果 Strain 也不成功，还能怎么坚持双曲结构重参数化？

不要求放弃研究主题，但停止在已经融合后的 TAR 特征上无目标地叠加几何通道变换。结合历史 CALE 学习距离的正向探针，下一条更有任务针对性的路线是：**将几何重参数化作用于共享的双时相特征编码，再在学习后的双曲空间里提取对称时相距离/位移证据。** 这与将同一个静态 Lorentz 等距变换作用于 A/B 后直接取距离不同：共同等距变换不会改变距离，因此必须使用已经验证的非等距局部回缩/形变或不同邻域上下文，才能改变变化判别。具体应先以两库真实 train/val 分析确定尺度和特征作用点；同一共享 H/E 编码器、同预测头、同部署函数族 Plain/Rep、对称时相融合；对比当前 post-TAR 与 pre-TAR 接入。保留原有共同内容路径，禁止重演 H-TAR v1 丢弃内容或 batch 门控的问题。这只是下一阶段备选，**不在本轮 Strain 主实验中同时实施**。若本轮无证据支持，不得直接宣称下一条路线一定能成功。

---

## 14. 相关工作定位及论文表述边界

下列是本次检索核实的基础参考和相关研究，不是完整新颖性检索：

1. Chen 等，*Fully Hyperbolic Neural Networks*，ACL 2022，[官方论文页面](https://aclanthology.org/2022.acl-long.389/)。已有 Lorentz boost/rotation 网络设计，不能把使用这些变换本身声称为创新。我们的关注是共享局部回缩前的环境矩阵分支折叠及真实变化检测贡献。
2. *Fully Hyperbolic Convolutional Neural Networks for Computer Vision*，ICLR 2024，[会议论文页面](https://proceedings.iclr.cc/paper_files/paper/2024/hash/d0e83f2f6efb967577a7ec4239edefd5-Abstract-Conference.html)。该工作将 Lorentz 模型用于视觉网络的卷积、归一化和分类等部件；不能以“视觉领域没有双曲卷积”作为动机。
3. RepVGG，CVPR 2021，[官方实现](https://github.com/DingXiaoH/RepVGG)；RepOptimizers，ICLR 2023，[官方实现](https://github.com/DingXiaoH/RepOptimizers)。已有结构重参数化与梯度重参数化研究；要区分结构合并与优化路径改变，特别是重复 tap 与有效步长。
4. *Fast and Geometrically Grounded Lorentz Neural Networks*，[arXiv:2601.21529](https://arxiv.org/abs/2601.21529)，2026 年预印本页面（本次未确认正式发表 venue）。其摘要讨论 Lorentz 网络输出范数的训练尺度及计算效率问题，可作为进一步研究几何尺度与数值成本的相关线索，不是本项目已经发生相同问题的证据。

投稿前需进一步核对2024–2026年相关视觉双曲网络、Lorentz 非等距线性层、流形卷积、低秩因子化与结构重参数化工作的正式发表信息和官方代码；先区分方法族重合与实际差异，再判断 Strain 是否有新颖性。本文对公式的推导和小型数值检查不等于新颖性证明。不能将常规的矩阵加法、对称/反对称分解、低秩外积、固定尺度校准单独包装为创新。

---

## 15. 交付物、验收及最终指令

### 15.1 本轮交付清单

- Run4 审查补充报告：原始14份 JSON 与 CSV 复算，修复部署二次 sigmoid、冒烟 logits、collector、参数账本、报告占位；注明已修/未验证。
- R0/S0–S3 单测、独立数学结果、真实数据短冒烟日志，包含失败档。新 Strain 算子完整公式、Plain/Rep 及 E/H 对照。
- D1：best/last 训练轨迹、分支输出和任务梯度、真实半径与数值分布、val 分支干预、分桶评价；原始数据和图表保留于 analysis 子目录。
- V4-F：40K核心配对矩阵的所有任务结果、失败/未完成状态、实际 manifest、冻结运行源码；如有 I1/Strain 矩阵，另保存独立结果与候选选择理由。
- 正式 test 只在锁定后完成；完整 TEST 区块与实际部署指标，历史逐单元格保留，不覆盖旧指标。
- 更新 `models_RepH/Code/README.md`、本轮实验文档与项目要求的状态记录；Git 仅提交允许的源码、文档、指标表和规定快照，数据/权重/outputs/凭据不提交。提交推送依据用户授权。

### 15.2 本轮最小验收清单

- [ ] 原始结果、训练源码版本及实际 steps 核对完成，Run4 未知项如实记录。
- [ ] 真实 logits/概率、二值阈值、部署重载和参数账本修复；独立回归通过。
- [ ] fresh init 后低秩因子真实激活，E/H 路径对照公平。
- [ ] 完整40K配对矩阵已安排，不能仅凭8K小差异结束；资源/授权限制时明确未完成。
- [ ] D1 给出实际半径、更新强度、分支独立贡献、SYSU best/last 的解释证据。
- [ ] 若进入 Strain，先对角、再条件性完整对称与低秩展开；同族函数与初始化一致。
- [ ] 折叠后真实资产、四级概率/logits、保存加载、GPU延迟/显存测量完成；正式精度与效率声明仅使用实际证据。

### 15.3 给本地执行模型的任务说明

首先阅读仓库长期规则及本轮基准 commit 对应源码，确认当前本地、服务器 runtime、历史运行版本与实际 GPU 队列。按 R0→D1→S0 验收→V4-F 真实配对训练的顺序执行；在用户已授权的范围内推进，不启动未授权轮次，不干扰外部任务。V4-F 和 Strain 数学验证可分别推进，但不得用尚未验证的 Strain 替换 v4 完整确认矩阵。遵循第11章的条件分支，仅在有真实证据时安排额外试验；不得擅自更改核心数学公式、初始化、数据划分、评价阈值、训练预算或实验臂。失败不是删除证据的理由。先分析，再修改；每一次代码变更应有与问题对应的验证。

**下一轮核心目标不是继续增加几何模块，而是用正确且充分的真实任务证据，验证双曲非等距通道形变与同部署函数族的结构展开能否带来独立价值。**

---

## 附录 A：本次审查的精确源码与结果入口

以下链接均固定在本次检查的 commit，便于复核工作源码；服务器实际运行版本仍需由本地执行者追回。

- [Run4 结论报告](https://github.com/YuqiWang-code/CASA-CD/blob/78820af65033ddaa939aed56b7c20eebf6b308b6/docs/temporary/RepH/RepH_v4_LA-LGR_%E7%BB%93%E8%AE%BA.md)
- [Run4 原始结果目录（14份 JSON、CSV、D1）](https://github.com/YuqiWang-code/CASA-CD/tree/78820af65033ddaa939aed56b7c20eebf6b308b6/models_RepH/Simulation/LA_LGR_Corrected/results/server_p1)
- [Corrected 实现](https://github.com/YuqiWang-code/CASA-CD/blob/78820af65033ddaa939aed56b7c20eebf6b308b6/models_RepH/Code/model/layers/la_lgr_corrected.py)
- [数学检查](https://github.com/YuqiWang-code/CASA-CD/blob/78820af65033ddaa939aed56b7c20eebf6b308b6/models_RepH/Simulation/LA_LGR_Corrected/la_verify.py)
- [Corrected 单元测试](https://github.com/YuqiWang-code/CASA-CD/blob/78820af65033ddaa939aed56b7c20eebf6b308b6/models_RepH/Code/tests/test_la_lgr_corrected.py)
- [整网装配](https://github.com/YuqiWang-code/CASA-CD/blob/78820af65033ddaa939aed56b7c20eebf6b308b6/models_RepH/Code/model/casa_net.py)
- [训练入口](https://github.com/YuqiWang-code/CASA-CD/blob/78820af65033ddaa939aed56b7c20eebf6b308b6/models_RepH/Code/train_CASA.py)
- [后验部署检查](https://github.com/YuqiWang-code/CASA-CD/blob/78820af65033ddaa939aed56b7c20eebf6b308b6/models_RepH/Code/tools/deploy_check_la.py)
- [冒烟脚本](https://github.com/YuqiWang-code/CASA-CD/blob/78820af65033ddaa939aed56b7c20eebf6b308b6/models_RepH/Code/tools/smoke_la_corrected.py)
- [Run4 调度、collector、jobs 与启动脚本](https://github.com/YuqiWang-code/CASA-CD/tree/78820af65033ddaa939aed56b7c20eebf6b308b6/train_scripts/CASA-RepH/Run4_LALGR_Corrected)
