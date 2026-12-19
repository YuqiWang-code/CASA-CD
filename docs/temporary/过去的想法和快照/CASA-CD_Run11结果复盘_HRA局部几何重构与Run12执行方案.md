# CASA-CD｜Run11 结果复盘、HRA 局部几何重构与 Run12 执行方案

> 版本：2026-11-29；审查基准：GitHub main `c1fe3068ba48c1fb26acec8a821c907fea7e65fa`。本文件为研究与实现任务书，不是训练已经启动的记录。Run12 指 CASA-MinorGoal/Run12 的建议编号，创建前检查是否已经存在，禁止覆盖既有轮次。

## 0. 核心决策（先阅读）

**Run11 没有证明现有 HRA 值得保留为默认模块。下一轮不再给旧 HRA 增加几何算子，不再围绕 32/224 个全局原型反复改造。建议重新定义 HRA 的职责，而不是推倒整个 CASA-CD。**

- 保留当前原生 MobileNetV2、Run10 竞争式 TAR、DCR 与 128×128 FineRefine 作为共同底座；保留训练多分支、部署折叠的现有机制。Run7 TAR 作为独立备选，暂不与新 HRA 同时更换。
- 新 HRA 优先解决**小目标漏检、变化边缘不完整以及局部伪变化**，从「融合后跨尺度原型检索」改为「融合前双时相局部几何关系提取，解码后空间对齐残差注入」。主方案不使用原型压缩，也不构造全局 QK 矩阵。
- 主实验先在 64×64 细尺度，用同一组原生双时相特征构建中心时间变化与四邻域关系变化，分别用欧氏/ Lorentz 几何比较；在 DCR 的 d1 特征位置回写。保留各位置的变化向量，不用 guide 把弱变化过滤掉。若需要 128×128 细化，作为有证据后的独立位置实验。
- **双曲不是必须成立的创新点。** 欧氏新模块必须先证明任务功能；只有匹配双曲版本在多个种子、数据集上更有效且部署代价合理，才保留双曲贡献。否则采用欧氏局部关系模块，双曲作为系统性负面研究证据。
- 全局 HRA 有条件保留为单独对照，32 个原型已足够作为低成本参照；不把原型自适应、OEM、扩半径、学习曲率、完整流形 CNN、边缘辅助损失一股脑加进去。
- 下一轮重点做 4 个核心臂（CTRL、POINT、E-REL、H-REL）× 2 库 × 2 seed = 16 项；后续位置、局部锚点、WHU/CDD 扩展均有明确触发条件。不默认启动训练，不在 test 上调参或挑选结构。

**研究叙事：** 先前研究证明全局检索的原型数量与几何形式都不是目前性能瓶颈，因此把有限计算预算用于局部时相关系变化的保真与高分辨率定位。这个研究问题比继续证明双曲距离具有特殊性更贴合遥感二值变化检测。

---

## 1. 审查范围、事实和缺失材料

### 1.1 本次实际核查的材料

对比 `ff11d2a`，最新 main 已前进 16 个提交；新增 Run11 训练套件、`hra_context.py`、V6 最终纠错附录和 Run11 指标快照。已阅读：

- [Run11 PROTOCOL.md](https://github.com/YuqiWang-code/CASA-CD/blob/c1fe3068ba48c1fb26acec8a821c907fea7e65fa/train_scripts/CASA-MinorGoal/Run11/PROTOCOL.md)：24 项结果、训练配置、门限与说明。
- [Run11 models and metrics TXT](https://github.com/YuqiWang-code/CASA-CD/blob/c1fe3068ba48c1fb26acec8a821c907fea7e65fa/docs/temporary/models_and_metrics_CASA-MinorGoal_Run11.txt)：模型文件及历轮指标表（头部声明指标取正式 TEST 区块，表中数值四舍五入）。
- [.codex/STATE.md](https://github.com/YuqiWang-code/CASA-CD/blob/c1fe3068ba48c1fb26acec8a821c907fea7e65fa/.codex/STATE.md)：Run11 进度、失败/恢复与收尾记录。
- [HRAContext / LocalContext](https://github.com/YuqiWang-code/CASA-CD/blob/c1fe3068ba48c1fb26acec8a821c907fea7e65fa/models/model/layers/hra_context.py)、[CASANet](https://github.com/YuqiWang-code/CASA-CD/blob/c1fe3068ba48c1fb26acec8a821c907fea7e65fa/models/model/casa_net.py)、[HyperbolicContext](https://github.com/YuqiWang-code/CASA-CD/blob/c1fe3068ba48c1fb26acec8a821c907fea7e65fa/models/model/layers/hyperbolic_context.py)、[ManifoldContext](https://github.com/YuqiWang-code/CASA-CD/blob/c1fe3068ba48c1fb26acec8a821c907fea7e65fa/models/model/layers/manifold_context.py)、[DCR](https://github.com/YuqiWang-code/CASA-CD/blob/c1fe3068ba48c1fb26acec8a821c907fea7e65fa/models/model/str_dcr.py)、[TAR](https://github.com/YuqiWang-code/CASA-CD/blob/c1fe3068ba48c1fb26acec8a821c907fea7e65fa/models/model/str_tar.py)、[Lorentz 运算](https://github.com/YuqiWang-code/CASA-CD/blob/c1fe3068ba48c1fb26acec8a821c907fea7e65fa/models/model/layers/lorentz_ops.py)、[训练入口](https://github.com/YuqiWang-code/CASA-CD/blob/c1fe3068ba48c1fb26acec8a821c907fea7e65fa/models/train_CASA.py)。
- [V6 修正后封存附录](https://github.com/YuqiWang-code/CASA-CD/blob/c1fe3068ba48c1fb26acec8a821c907fea7e65fa/docs/simulation/hyperbolic_v6/final_addendum/CLOSURE_SUMMARY.md)，优先于旧 V6 结论。
- [MinorGoal Run7 结果](https://github.com/YuqiWang-code/CASA-CD/blob/c1fe3068ba48c1fb26acec8a821c907fea7e65fa/docs/temporary/models_and_metrics_CASA-MinorGoal_Run7/RESULTS.md)、Run10 README/config 及 TXT 中历轮记录。

### 1.2 证据边界

本次未 SSH 连接 RSML-3，也未直接读取服务器 24 份 `train_log.txt` 最后完整 TEST 区块、`source_code.tar.gz`、逐图 CM、逐 epoch 曲线、原始权重或部署 benchmark。因此下文 Run11 数字来自仓库正式 TEST 汇总及其交叉核对，不声称独立重跑评价或逐份验证原始日志。TXT 头部也写明训练源码最终以对应轮次冻结归档为准；实际 `runtime` 与当前工作树的一致性仍需执行者确认。不得将未上传的指标、边界表现、模型失活或当前 GPU 状态写成事实。

Run11 的 24/24 完成来自 2026-11-29 15:05 的 STATE：H32-2334/SYSU 曾在 epoch 96 遇 CUDA launch timeout，从 last.pth 续训补齐，best epoch 25。不能仅据另一 seed 成功断言硬件故障根因已定位；但目前无证据证明 HRA 数学错误导致此中断。记录续训轨迹、随机状态恢复及实际步数，不删除历史失败日志。

---

## 2. Run11 的正式成绩及研究结论

### 2.1 全部 24 项 F1（%，固定阈值 0.5，val 选模）

以下每组均值为两个 seed 的 F1 算术平均，非跨 seed 像素混淆矩阵合并。F1 的单个 seed 值取 PROTOCOL.md 的较高精度记录。

| Arm | SYSU 2334 | SYSU 2335 | SYSU mean | LEVIR 2334 | LEVIR 2335 | LEVIR mean |
|---|---:|---:|---:|---:|---:|---:|
| CTRL | 82.2096 | 83.0125 | 82.6111 | 90.9837 | 90.9636 | 90.9737 |
| LOCAL | 82.3558 | 82.4180 | 82.3869 | 91.0824 | 90.9858 | 91.0341 |
| H32 | 81.9459 | 82.4082 | 82.1771 | 90.7570 | 91.1338 | 90.9454 |
| E32 | 82.5605 | 81.9721 | 82.2663 | 91.0605 | 90.6895 | 90.8750 |
| E32_HV | 82.2317 | 83.5686 | 82.9002 | 91.1184 | 90.8912 | 91.0048 |
| H224 | 82.1960 | 82.8406 | 82.5183 | 90.9508 | 90.9689 | 90.9599 |

表中末位差异来自显示精度；不应把 0.0001 pp 的差别当成结果。Run11 原协议以 SYSU、LEVIR 两库为筛选库，没有 WHU/CDD 的本轮成绩。

### 2.2 P/R 与参数（两 seed 均值，%）

| Arm | SYSU R/P | LEVIR R/P | 训练参数 M | 部署参数 M | 报告训练峰值 MiB |
|---|---|---|---:|---:|---:|
| CTRL | 79.22 / 86.32 | 90.18 / 91.78 | 2.072404 | 2.025795 | 9852 |
| LOCAL | 78.88 / 86.22 | 90.02 / 92.08 | 2.077204 | 2.030595 | 10097 |
| H32 | 78.41 / 86.34 | 90.19 / 91.72 | 2.090099 | 2.043490 | 10727 |
| E32 | 78.13 / 86.89 | 90.21 / 91.55 | 2.090099 | 2.043490 | 10465 |
| E32_HV | 80.12 / 85.91 | 90.36 / 91.66 | 2.090099 | 2.043490 | 10487 |
| H224 | 80.15 / 85.03 | 90.19 / 91.74 | 2.090099 | 2.043490 | 12160 |

F1/IoU/Kappa/OA/Recall/Precision 的每 seed 值可见 TXT 历轮表；其中 OA、IoU 等按 4 位小数呈现，不虚构更高精度。正式终稿由 collector 读取最后完整 TEST 补齐。训练峰值是训练指标，不是单张部署峰值。HRA 比 CTRL 多约 17.7K 部署参数；H224 比 H32 的报告峰值高约 1433 MiB（不同任务峰值并非严格 benchmark）。项目当前约 2.04M，参数预算仍有余量；不代表所有几何操作都便宜。

### 2.3 关键因果对照（pp，配对 seed 差）

| 对照 | SYSU 2334 / 2335 / mean | LEVIR 2334 / 2335 / mean | 解释 |
|---|---|---|---|
| LOCAL−CTRL | +0.1462 / −0.5945 / −0.2242 | +0.0987 / +0.0222 / +0.0605 | 旧局部高通支路未达门限 |
| H32−LOCAL | −0.4099 / −0.0098 / −0.2099 | −0.3254 / +0.1480 / −0.0887 | 全双曲检索无可重复增益 |
| E32−LOCAL | +0.2047 / −0.4459 / −0.1206 | −0.0219 / −0.2963 / −0.1591 | 全欧氏检索同样不稳定 |
| H32−E32 | −0.6146 / +0.4361 / −0.0893 | −0.3035 / +0.4443 / +0.0704 | 几何整体替换无稳定优势 |
| E32_HV−E32 | −0.3288 / +1.5965 / +0.6339 | +0.0579 / +0.2017 / +0.1298 | SYSU 均值由一 seed 拉升；LEVIR 小于噪声 |
| E32_HV−CTRL | +0.0221 / +0.5561 / +0.2891 | +0.1347 / −0.0724 / +0.0312 | 即使最有希望的混合结构，对强基线提升也小 |
| H32−H224 | −0.2501 / −0.4324 / −0.3413 | −0.1938 / +0.1649 / −0.0145 | 32 预算均值接近旧容忍线，SYSU 单 seed 超出 −0.36 |

**结论：** Run11 六臂都没有形成稳定、具有实际幅度的新增精度优势。不能说三种几何完全等价，只能说当前设计、两库两种子及现有噪声下，没有证据支持将其中任何一轴作为精度创新。Run11 不是完整三轴 2³ 因子试验：只比较 H/H/H、E/E/E、E/E/H；独立成员池化/距离训练效应仍未完全分离，但没有必要为此再做全因子扩张。

Run11 原门限 `H224 vs H32 >= −0.36` 的方向写反：要验证 32 不劣于 224，必须检查 **H32−H224 >= −0.36 pp**（或 H224−H32 <= +0.36 pp）。按均值 SYSU 勉强满足，2335 不满足；LEVIR 满足。只称「低预算具有竞争力」，不称严格统计非劣效（未给出以训练 seed 为单位的非劣效 CI）。

### 2.4 与目标的实际差距

| 数据集 | 用户目标 F1 | Run11 公平参考 | 差距 |
|---|---:|---:|---:|
| LEVIR-CD-256 | 约92 | CTRL 两 seed mean 90.974；LOCAL 91.034 | 约1.0 pp |
| SYSU-CD-256 | 约84 | CTRL 82.611；E32_HV 82.900（非稳健） | 约1.1–1.4 pp |
| WHU-CD-256 | 约95 | Run11 未评；历史 MinorGoal Run2 DIFF_S2334 约94.42 | 历史参考约0.58 pp，不是本轮差距 |
| CDD-CD-256 | 约98 | Run11 未评；历史 CASA/Run7 双曲/普通约97.47，历史 baseline/Run1 97.75 | 历史参考约0.25–0.53 pp，协议未核对，不能直接归因 |

注意：84/92/95/98 是研发目标，不等于经过同数据划分与评价协议核验的 SOTA。不能挑历史 best seed 与他人论文最优数对比，就宣称达到 SOTA。四库本轮均值必须按相同口径重新得到。

固定精度时，提高召回可改善 F1。按 F1=2PR/(P+R)，SYSU CTRL 的 P≈86.32%，达到 F1=84% 需要 R≈81.80%（现约79.22%，约+2.6 pp）；LEVIR CTRL P≈91.78%，达到 F1=92% 需要 R≈92.22%（现90.18%，约+2.0 pp）。这是基于均值 P/R 的近似目标分解，不是实际性能预测；P 与 R 可能同时变化。不能用调阈值代替学习更好的变化证据。

### 2.5 Run7、Run10、Run11 怎样串起来

- MinorGoal Run7：SYSU CTRL 81.392、TAR_ONLY 81.995、HRA_ONLY 82.533、TAR_HRA 83.016；LEVIR 分别 90.885、91.095、90.851、90.713。HRA_ONLY 用 `diff` TAR 而非 CTRL 的 `reparam`，所以其 +1.141 pp 不能纯归因 HRA；TAR_HRA−TAR_ONLY 在同 cg TAR 上较干净（SYSU +1.021，LEVIR −0.382），仍是单 seed。Run7 补跑固定结构的欧氏成员池化 83.212、Lorentz 82.824（SYSU），不支持全局池化双曲优势。
- MinorGoal Run10：共同底座改了 TAR 竞争门、128² FineRefine、深监督权重等；已有 TXT 中 SYSU D_CG 两 seed 约82.41/82.35，R_FULL 82.17/82.83；R_COMPACT 82.82/82.57 的 confidence 分支实际锁死，预算与先验混杂；Run10 LEVIR 完整同臂 TEST 尚未在该快照齐备，不填空值。不要把 Run7/Run10/Run11 绝对成绩当作单轴消融。
- MinorGoal Run11：相同 Run10 主干 + diff guide、更严格的 LOCAL 对照，证明旧式全局检索在强对照上无稳定额外价值。这比「把冻结模型的回写清零会掉点」更适合判断模块是否应进入正式主线。

**这不是“再换一个双曲激活函数就能解决”的问题，而是旧 HRA 负责的任务与当前瓶颈没有对齐。**

---

## 3. 结合 V1–V6：哪些假设已经被削弱，哪些尚未被验证

| 证据 | 支持什么 | 不支持什么 |
|---|---|---|
| S7c 半径探针，SYSU/LEVIR 两 seed | 半径额外 AUC 贡献很小，跨库不一致；直接 Lift 的半径是原坐标范数的单调函数 | 不证明双曲空间完全无信息；不能以半径直接表示目标层级、变化强度或置信度 |
| S7c K/V 半径保留 | V 尤其中尺度收缩更多；但两者半径尺度不同 | 半径收缩不是语义损失；不能据此认定 V 必然损害小目标 |
| V6 修正 S9a NOCTX | 现有冻结 Run10 模型已依赖上下文回写，去掉会破坏协作 | 不证明重新训练带 HRA 优于 CTRL；Run11 实际不支持这一强结论 |
| V6 DE/DECAL 与 Run11 H32/E32 | 当前全局检索度量的 H/E 可替代性较高 | 不能外推到逐像素双时相关系、局部共锚点或不同任务 |
| V6 S9b、Run11 H32/H224 | 224→32 对当前总体 F1 影响较小；减少注意力规模有现实潜力 | 不证明所有 32 原型任务均充分；未排除边界、稀疏目标、类内结构损失 |
| V6 S8b 最终纠错 | DP 的类别均衡目标 J_rel 约0.90–0.91，可在固定预算改善某些表示代价；greedy J_rel 约1.03–1.05，不能沿用旧正向结论 | 不能说 DP 已提高检测精度；没有新分区的下游反事实，复杂动态分区不值得直接部署 |
| S13 修正真实 checkpoint | confidence 在零初始化与 abs/clamp 下锁死；Run11 已固定 learned share | 不证明所有先验都无效，也不证明 learned share 自动具有语义可靠性 |
| V6 修正先验对照 | SCALE-OFF 和 COUNT-OFF 已分开；SYSU/LEVIR 效应小且方向依赖数据 | 不应把去先验当主要创新或继续为几十分之一 pp 扩展实验 |

V6 附录的绝对均值与配对 Delta/CI 统计口径不同，历史报告部分有手工转录问题；以最新 CSV 和冻结评价为准。本方案不复用错误数字，不另开 V7。此前计划的完整验证集 224/32/20/8、全量展开、下游自适应等未见完整产物；Run11 已经回答了主要低预算问题，不作为本轮启动前阻塞项。

---

## 4. 为什么还达不到目标？源码层面的六个问题

### 4.1 现有 HRA 的表示位置太晚：TAR 之后才构建几何

实际 Run11 数据流（注意：不是早期 CASA-STRNet 的 HFEA 版本）：

```text
RGB A/B 256²
    shared native MobileNetV2
    paired features at 128²/64²/32²/16²/8², C=16/24/32/96/320
    four-scale TAR(cg) -> T_s (fused 64ch), D_s (signed difference 64ch)
    HRA: Q = qk(LN(T_s)); K,V = projected LN(D_s) pooled by guide
    HRA: distance + support + source_bias -> attention -> V aggregate
    gated residual -> enhanced T_s
    DCR top-down -> d1(64²), d2(32²), d3(16²), d4(8²)
    shared head + stem-based FineRefine(128²) -> 256² output
```

双曲几何没有直接比较同一个空间位置的两个时相点，而是比较融合特征与已经混合过的差异原型。即使几何度量更好，也不能恢复 TAR/下采样之前丢失的信息。Q 与 K 来源不同，检索具有一定语义关联，但不能解释为真实跨时相对应、地物拓扑或变化边缘。此为机制推断；是否真的丢失目标信息，须用第 5 节真实特征诊断验证。

### 4.2 全局原型不保留目标身份与局部对应

32 原型为 4 个尺度×4 区域×2 类；s0 每个区域覆盖 32×32 特征位置（约128×128输入像素范围）。高/低 guide 成员软分配是类别证据，不是实例分割；小变化与背景/多个目标可以落入同一原型。所有空间 Q 从同一全局 token bank 检索，只有读出的 query 位置与门控保留位置，但 K/V 不携带可恢复的逐目标几何邻域。更多原型并未带来稳定 F1，说明问题可能不是数量，而是建模对象、空间对应和任务读出。不要宣称原型压缩已经被证实造成漏检。

### 4.3 双曲空间现有用法与监督不匹配

`Lift(z)=(sqrt(1+||z||²),z)` 是双曲面的空间坐标参数化，并非自动学习层级语义。`z_Q/z_K` 已缩放一次，V 不缩放；点没有层级监督和稳定半径语义。Q/K 共享线性投影且 LayerNorm 后，距离排序可能接近欧氏；全局归一化质心和最终聚合容易消除局部方向差异。这正与仿真及 Run11 负结果相符。**应寻找确实需要非欧度量的关系结构，而非给普通卷积/QKV 改名。**

### 4.4 旧 LOCAL 不是小目标/变化边缘的直接模型

`local_dw(highpass(LN(T_s)))` 在 s0/s1 提取融合特征高频，未显式比较 A/B 各自的邻域关系。静态屋顶、道路、树冠和纹理边界同样产生高频；TAR 已经融合后，LOCAL 不知道哪些边缘随时间改变。Run11 LOCAL−CTRL 无收益，不能据此排除利用原始 A/B 提取时变边界的局部模块。

### 4.5 召回与高分辨率空间细节仍是优先嫌疑

SYSU 各臂 P 大约 85–87%、R 约78–80%，召回明显偏低；E32_HV seed2335 的高 F1 同时有较高 R，但不能挑它作为最终结构。LEVIR 需要在已较高 P/R 的基础上进一步减少边界及小建筑误差。64² 的最细 TAR/全局检索以及 128² 的 FineRefine 仍只依赖较低分辨率特征和简单 stem 融合，256² 最终输出是上采样。小目标可能在下采样后变弱，后期全局检索不能重新创造信息。这个解释合理，但尚无本轮目标分层 CM 和 boundary F1 佐证。须先测量，不把所有错误归为边缘。

### 4.6 训练/泛化噪声可能比模块差异更大

SYSU 最佳 epoch 多在 6–50（实际约107 epoch），LEVIR 多在125–180（约181 epoch）；同一 40k 更新步对不同库的每样本训练次数不同。SYSU 的现象提示早期泛化峰值、过拟合或样本异质性，但不能只用 best epoch 断定过拟合；应看完整 val/train 曲线及任务梯度。两 seed 的差异约0.3–1.6 pp，几何收益大多更小。下一轮固定原协议，不通过 loss、阈值或挑 seed 制造优势。若控制臂存在持续明显的 train/val gap，另设共同训练协议的独立对照，而不是夹带在新 HRA 里。

---

## 5. 正式训练前的必要诊断（不是新一轮大仿真）

目标：判断错误发生在小目标、边界、内部还是大面积背景，并确定 HRA 的作用位置。只用 val 做设计；训练数据用于拟合或短训。test 既往结果仅用于回顾，后续不参与候选筛选。

### 5.1 收集 Run11 原始证据

1. 检查实时队列、GPU 与 Run11 是否确已结束；原始文件只读，不覆盖。收集 24 份最后完整 TEST、run_manifest/arch、best epoch、完整 train/val 曲线、`per_image_cm.npz`、验证集文件列表和源归档；核对 H32-2334 中断前后实际 optimizer step、RNG 与最优权重来源。用当前项目 collector 更新历史记录，保留全部旧单元格。
2. 在四个主要模型（CTRL/LOCAL/E32/H32，两 seed、两库）用**完整 val** 重新评价；E32_HV 与 H224 在成本允许时附加，已有 val 完整预测/CM 可直接复用。保存逐图 filename/scene_id、TP/FP/FN/TN、概率图（必要子集）和现有 `SpatialMetrics` 的边界/内部统计。
3. 统一错误定义：基于 GT 8 连通组件，按原始256²像素面积预注册分组（≤16、17–64、65–256、>256，若无样本则 NA）；统计各组像素召回、组件检出率（预测覆盖至少20% GT组件面积作为诊断口径，另报告覆盖≥50%）、未检出率。面积阈值仅按训练/val预先确定，不在 test 改。边界使用项目 `SpatialMetrics` 原始匹配半径 0/1/2/3，主报告 BF1@2；背景图记录 FP 面积和有 FP 图比例；内部记录非边界像素 CM。切片接触边界的组件单列，不将截断目标当完整实例。
4. 仅从 train/val 分层固定困难样本：弱变化、小目标、狭长边缘、背景伪变化、正常大变化；每类约8–12对，允许实际不足并记录。诊断 stem、s0、s1、TAR T/D、HRA residual、d1/d2、FineRefine 输出，保存真实特征的中心差值、局部关系差、任务梯度和图像叠加图。区分 GT 目标内/邻近背景；原始输入边缘与变化边缘分开。

### 5.2 最小可决定的三个诊断量

| 量 | 要回答的事情 | 若结果不符合假设 |
|---|---|---|
| 小目标、BF1、内部 F1 的差距 | 是否真正需要更细尺度的变化特征 | 若错误主要是大目标内部，优先研究局部一致性/语义编码，不承诺边缘方案解决 |
| `U_s=gamma_context*update` 在变化、边界、背景上的 RMS 与任务梯度 | 旧 HRA 是否有响应，是否在弱变化处引入背景传播 | gamma 小、熵高不单独判失活；若强响应且有效但重训无收益，属冗余或泛化问题 |
| 双时相原生特征 s0 与 stem 的局部关系差对变化/静态边缘的判别能力 | 关系差是否是有用的新证据 | 若两种尺度均不能区分困难样本，暂停新增局部几何层，先查表征和标注 |

允许在冻结 checkpoint 上做一次低成本 E/H 局部距离图探针（同一 train 拟合、val 评估，无 test），只用于健康检查，不需要 MATLAB、多轮合成实验或大规模搜索。无需先训练一轮几何探针才开发主结构。真实小样本短训只检查数值、学习信号与错误模式，不能作为正式成绩或新轮初始化权重。

---

## 6. 新 HRA 的定位：局部时相关系差分，而非全局原型检索

### 6.1 选择空间位置

| 位置 | 能获得的信息 | 风险 / 选择 |
|---|---|---|
| A/B encoder 每层、TAR 之前 | 原始对应时相特征，变化关系未被混合 | 适合提取证据；不在所有层都改双时相骨干 |
| TAR 输出 T/D、DCR 之前（旧位置） | 融合语义、变化流 | 语义上下文强，但旧 HRA 多轮无稳健收益；保留旧对照，不默认复用 |
| DCR 的 d1（64²）解码完成之后 | 已融合四尺度语义，位置与 s0 精确对应 | **主方案的残差注入位置**；直接服务小目标和边缘预测 |
| d2(32²)→d1(64²)融合之前 | 中尺度语义可继续影响上采样 | 位置消融备选，不与新几何同时变化 |
| FineRefine 内部 128²、最终上采样之前 | stem 高分辨率细节 | 若 s0 小目标仍不足，再将同机制移至此处；stem 更易受纹理/光照影响，需保留粗语义底座 |
| 最终 256² logits | 最接近边缘，但语义已变成单通道分数 | 不推荐直接做复杂几何；容易仅改变阈值与平滑 |

**最重要的分离：证据的提取位置与证据的注入位置可以不同。** 用 encoder 原始 A/B 的 s0 特征计算关系变化，DCR 用已有语义生成 d1，再在 d1 注入高定位价值的差异证据。不是在 DCR 输出上凭空制造双时相点。

### 6.2 主方案命名与故事

暂用代码名 `HRA-Rel`（Hyperbolic/Euclidean Relational Change Residual，简称 HRA-R）；论文最终命名应以结果为准，若无 QKV 检索，不再将 R 解释成 Retrieval。核心为**位置对齐的双时相关系差分**（Aligned Bi-temporal Relational Change）。

真实问题：变化检测不是单幅图像的边缘检测；需要识别同一地理位置的变化，以及该位置与周围地物关系是否发生变化。静态边缘可能具有很强梯度，但两个时相对应的局部关系相似；新建筑、小目标消失、扩建的边界则可能改变中心与邻域的关系。单点变化能够保留区域内部，局部关系变化能够补充边缘与结构信息。两个信号都从完整空间位置计算，不需要先分成变化/背景原型。

```text
A, B -> shared MobileNetV2
   |                     |
   | native F_A^s0,F_B^s0|  (24ch, 64²)
   |      shared LN + 1x1 projection (d=16)
   |      center temporal discrepancy + aligned 4-neighbor relation discrepancy
   |      H / E matched metric (no global tokens, no guide threshold)
   |      full-resolution local evidence R: [B,21,64,64]
   |                     |
   +-> TAR(cg) -> DCR -> d1 [B,64,64,64]
                            + gamma * bias-free 1x1(R)
                            -> head -> existing FineRefine(128²) -> 256²
          D_s -> existing matched auxiliary guide (training only, same across arms)
```

说明：DCR 的 d2/d3/d4 以及原有 stem FineRefine 不变；主输出由增强后的 d1 生成。局部模块不在 A/B 上各自重复引入不同权重；不新增背景分支、特殊 loss、MoE、频域支路或第二种激活函数。

### 6.3 准确数学定义（主方案无原型压缩）

设 `F_A,F_B ∈ R^{B×24×H×W}`，H=W=64。共享逐位置 LayerNorm（channels last）和无偏置投影 `W:24→d`，d=16：

$$z^t_i= W\operatorname{LN}(F^t_i)/\sqrt d,\quad t\in\{A,B\}.$$

E 版本在同一 z 坐标上计算 `d_E²(x,y)=||x−y||²`。H 版本使用曲率−1的 Lorentz 空间：

$$X_i^t=\operatorname{Lift}(z_i^t)=(\sqrt{1+\|z_i^t\|^2},z_i^t),\quad d_H^2(X,Y)=\operatorname{arcosh}^2(-\langle X,Y\rangle_L).$$

这里 Lift 不是原点 Exp；空间坐标不能误称 Log_o。已有 `lorentz_ops.acosh1p_squared` 提供零距离有限导数，可复用。对对应位置而非全排列计算，稳定公式：

$$\xi=\tfrac12(\|z_x-z_y\|^2-(t_x-t_y)^2)\ge0,\quad d_H^2=\mathrm{acosh1p\_squared}(\max(\xi,0)).$$

`clamp_min(0)` 仅用于数值误差防护，不能掩盖错误的 Lorentz 点。用 float64 参考验证，再在 FP32 计算；不增加全 pairwise 矩阵，不先做 L2 单位归一化压平全部半径。

设 `Ω={(-1,0),(1,0),(0,-1),(0,1)}`，邻居 `j=i+δ`。两个分量：

1. **中心时间差**：`a_i = |z_i^A−z_i^B|`（d 维，保留通道差异）；`m_i = log1p(d_g²(z_i^A,z_i^B))`（1维）。两者都有，对均匀区域变化不会仅靠边缘。
2. **同位关系差**：`r_{i,δ}=|log1p(d_g²(z_i^A,z_j^A))−log1p(d_g²(z_i^B,z_j^B))|`（每个方向1维，4维）。对应同一偏移，不能任意匹配附近位置消除真实小目标变化。边界越界采用 replicate padding；对应方向与时相一致，边界处无虚构图像框边缘。

`log1p` 为两臂相同的距离动态范围压缩（不是新激活创新，也可在训练前确定统一无 log1p 的固定口径）；不对 E/H 单独搜缩放超参数。拼接：

$$R_i=[a_i,m_i,r_{i,(-1,0)},r_{i,(1,0)},r_{i,(0,-1)},r_{i,(0,1)}]\in\mathbb R^{21}.$$

$$\tilde d_{1,i}=d_{1,i}+\gamma\odot W_oR_i,\quad W_o:\mathbb R^{21}\to\mathbb R^{64}.$$

`W_o` 无 bias、普通初始化，`gamma` 为 64 维零初始化参数。不要同时零初始化 W_o 和 gamma，否则双重锁死。此设计的残差初始为零；HRA 分支对 A/B 交换严格对称（浮点容差内），A=B 时 R=0、残差=0；不声称现有有序 concat/有符号 TAR 整网严格交换不变。主模型保留已有时相交换增广。

**为什么不加空间平滑/普通高通？** 局部关系差已显式构建有位置的结构变化，先证明其作用。`abs(zA−zB)`保留直接差异且不过滤弱变化；DCR 的语义底座控制全局解释，零初始化残差防止一开始破坏特征。单点和关系差的联合是一个功能明确的机制；几何 H/E 只有度量公式区别，不靠额外参数形成优势。

局限：共享等距变换时，同一时相内的距离对该空间等距变换不变；真实光照、季节、遮挡、配准偏差不保证等距。因此不能宣称结构差天然抑制所有伪变化。邻域关系对错位敏感；若错位样本上 FP 增加，应停止或独立验证对齐，而非用邻域最小距离抹掉真实变化。方向差使用绝对值不代表识别变化方向；当前任务是二值变化。

### 6.4 为什么值得再次尝试双曲？与旧实验的本质区别

旧 HRA：在融合后用双曲距离排序「Q 对全局压缩原型」，同半径时排序近似欧氏，softmax 温度可吸收大量差异。新 HRA：比较两个独立时相的局部边长与中心距离，再直接构建**几何关系变化**，没有 softmax 排名、全局质心或温度吸收路径。因此这是不同的任务与机制，值得一次匹配对照，而不是重复 Run11。仍不能先验认定双曲更优：如果训练后 H/E 没有稳定差异，双曲路线到此止损。

### 6.5 计算与参数预算（解析估算，不是实测）

s0=64²，共4096位置。每位置1次时相中心距离 + 每时相4次邻域距离，合计9×4096=36,864次对应距离计算。d=16；每次仅做逐通道运算，复杂度 O(BHWkd)，不会生成 N×N logits。4 方向可依次计算，避免展开成巨型 `[B,2,4,d,H,W]`，FP32 暂存并复用 time 坐标。

新增参数：LN 48、共享投影24×16=384、输出投影21×64=1344、gamma64，共1840（若代码额外归一化/参数须重新统计）。没有新增大卷积。1×1 投影 MAC 约2×4096×24×16=3.15M；残差投影约4096×21×64=5.51M MAC；距离、LN、abs、log1p 等逐元素算子额外开销另列。真实 kernel launch、显存、速度以 GPU benchmark 为准，不将 MAC 与 FLOPs混用。

旧四级 Q 总数5440：32 KV 注意力矩阵174,080元素；224 KV 1,218,560；全量四级 KV=5440 时全局5440²=29,593,600，单张单头 FP32 的单个矩阵约113 MiB，bs32约3.53 GiB，还未包括反向、中间概率和梯度。**不做原型压缩可以，但不等于采用全量全局注意力。** 局部全分辨率算子同时避免压缩与平方级复杂度，最符合当前轻量目标。注意不同算子每元素成本不相同，不直接拿36,864和174,080推断速度比。

---

## 7. 其他双曲运算怎么做？只保留有触发条件的备选

本节给出用户关心的池化、卷积、残差、原型压缩等可选路线。**不是让 Run12 一次实现全部路线。** 当前先做第6节 HRA-Rel；其余仅在诊断支持时立项。

### 7.1 不压缩空间位置的双曲局部池化：共同邻域锚点残差（HRA-Anchor）

普通欧氏邻域平均会使小目标与背景混合；旧 Lorentz 池化在全局原型和 V 聚合上也没有稳定收益。若要研究池化，不应再次把空间像素压成少数全局 token，而是将池化用于**构造每个位置的局部参考点**。中心特征与其原始位置始终保留，参考点不是输出特征的替代品。

对位置 i，构造中心以外四邻域、两个时相共享的锚点（先用均匀非负权重，每个邻居/时相 1/8；不再引入 guide 可靠性网络）：

$$S_i=\tfrac1{8}\sum_{t\in\{A,B\}}\sum_{\delta\in\Omega}X^t_{i+\delta},\qquad M_i=\frac{S_i}{\sqrt{-\langle S_i,S_i\rangle_L}}.$$

实际用 `lorentz_ops.normalize_sum` 的 FP32 稳定重建，确保锚点在上半双曲面。邻域排除中心；图像边界 replicate 会重复中心，需记录这一限制，或用有效邻域 mask 归一化并为 E/H 完全共享。`M_i` 对 A/B 交换不变。若目标区域较大，邻居也可能发生变化，故不称锚点必然是背景点。

在共同锚点的切空间内比较时相位移。令 `c=-<M,X>_L≥1`、`r=acosh(c)`：

$$\operatorname{Log}_M(X)=\frac{r}{\sinh r}(X-cM),\qquad \operatorname{Log}_M(M)=0.$$

同一点处系数极限为1。相减的两个切向量属于同一切空间：

$$u_i=\operatorname{Log}_{M_i}(X_i^B)-\operatorname{Log}_{M_i}(X_i^A).$$

不同位置的切空间基不同，不能直接对 u_i 的 ambient 分量执行普通卷积并宣称是内在几何运算。用平行移动到统一原点 `o=(1,0,...,0)`：

$$\operatorname{PT}_{M\to o}(u)=u+\frac{\langle o,u\rangle_L}{1-\langle M,o\rangle_L}(M+o).$$

记 `v_i=spatial(PT(u_i))`。它属于同一个 `T_o H`，可以合法进行通道线性映射与局部方向残差。时相交换 v→−v；若采用二值任务对称输出，使用 `|v_i|`。如要提取位移边缘，先算 `|v_i−v_j|`（此量对全局时相交换也不变），而不是先取 abs 再求差；后一种会丢失相反位移方向的边缘。默认第二阶段锚点实验仅用 `|v_i|` 与中心距离；若要增加位移边缘，另设独立臂，不能把它和主方案关系差全部堆叠。

匹配 E 版本：锚点是同一邻域的欧氏均值，`Log_M(X)=X−M`，平行移动恒等，`v=z_B−z_A`。**在欧氏空间，共同锚点从线性位移差中抵消；双曲情形 Log/传输是非线性的，邻域参考会改变向量。** 这给出明确的几何差异，而不是只换一个距离排序。非线性不自动带来任务收益：要检验局部锚点是否提高变化/背景分离、是否牺牲目标内部和边缘。

数值注意：`r/sinh(r)` 近零使用解析展开（例如 `1-r²/6+7r⁴/360`）；不要让 torch.where 的未选分支产生 NaN 导致反向污染。`X-cM` 可因大半径相消，双精度参考、同点/近点检查、切空间约束 `<M,u>=0`、PT 后 `<o,v>=0` 与范数守恒都必须通过。此备选需要新增独立几何运算及专项单测，不默认进入 Run12。只有当 E-REL 已显示局部关系有用，并且训练/val 证据表明局部参考有必要（例如中心变化易被公共背景扰动混淆）时，才在相同底座比较 E-Anchor 与 H-Anchor。不能因 H-REL 失败就自动改名继续追求双曲。

### 7.2 双曲卷积能否做？

可以，但分清三类操作：

1. **本轮主方案的局部几何关系算子**：空间邻接图上的双曲距离差；不是完整双曲卷积。
2. **双曲中心-邻域卷积**：每个位置以 `X_i` 或公共锚点 `M_i` 为参考，将邻居通过 Log 映射至共同切空间，用可学习的偏移权重或通道线性层组合，再 Exp 映回。卷积的感受野固定，空间位置不压缩。若需要把切向量相加/比较，先运输到同一切空间。Exp 形式 `Exp_X(u)=cosh(||u||_L)X+sinh(||u||_L)/||u||_L·u`。必须验证切向约束与数值；不对 Lorentz 时间坐标直接做 DWConv 后当成合法流形点。
3. **全网双曲 CNN**：连线性映射、归一化、激活等都重新设计，参数和运行时复杂度远超本轮归因需要。现有 MobileNetV2、TAR、DCR 的预训练/重参数化优势会被破坏，明确不做。

如果 HRA-Rel 能提升但需要邻域向量特征，优先 7.1 的锚点残差；只有其不足由局部空间混合解释时才考虑 7.2(2)。不把双曲卷积作为缺乏证据时的下一次随机尝试。普通卷积作用于 Lorentz 空间坐标 z，再 Lift，是 chart-based 欧氏卷积加流形投影，不能等同内在卷积。

### 7.3 原型压缩如果还想做：保留为低预算全局候选

Run11 证明当前全局原型检索的整体增益不足，因此不优先花预算改善其压缩。若新局部模块解决小目标/边缘，但大面积变化内部碎片或跨对象语义关联仍是主要 val 错误，允许验证**粗尺度全局语义补充**：

- 只在 s2/s3 的 Q（256+64=320）检索，每个查询保留位置；K/V 来自粗层差异 D，空间原型按2×2分区、变化/背景两个软类，两个来源层总16 KV；全局语义压缩在粗尺度，小目标细节由新局部机制而非全局 KV 负责。具体实现必须只构造所需源层 KV，不将原有 `retrieval_scales` 误当成 source scales。
- 对照：无粗全局 / 16 KV固定 / 无压缩粗层 KV=320（仅320×320=102400注意力元素）。这是任务有需求时的预算研究；不是直接在全局5440²上做无压缩检索。是否采用32或16由 val 和部署实测决定，均不得宣称为目前已完成的结果。
- 使用相同 learned-share 或显式无先验（选择一个预注册共同口径）；禁止 dead confidence；不把粗层语义补充和 TAR 更换、局部几何改造同时混入对照。优先欧氏低成本检索作为功能候选，双曲仍需 matched 对照。
- 自适应分区仅当固定预算出现明确、可复现的任务损失时重启。V6 的类别均衡 DP 目标可作离线理论参考；推理 greedy 无稳定保真优势，复杂 DP/动态切分成本可能超过节省的 QKV。不要直接移植成主模块。

**最终优先级：无原型的局部关系差分 > 同一机制的位置验证 > 有需求的粗层全局补充或局部锚点（择其一） > 自适应原型压缩/真正双曲卷积。** 不并行铺开四条新路线。

---

## 8. 具体怎么改 `models/`：实现任务书

### 8.1 新增文件与职责

| 文件 | 修改范围 |
|---|---|
| `models/model/layers/relational_change.py` | 新增 `RelationalChangeResidual`，共享投影、逐点 E/H 距离、四邻域关系图、空间残差；不继承 ManifoldContext，不包含旧 KV、support、temperature、level/gate 等死代码 |
| `models/model/layers/lorentz_ops.py` | 添加对应位置的稳定 squared distance（不调用 pairwise NxN）；复用 acosh1p_squared；锚点版本后续另开最小改动 |
| `models/model/casa_net.py` | 保留现有 encoder/TAR/DCR/FineRefine；新增 `module=rel` 或清晰独立枚举，`context` 负责原 guide 与关系残差；在 `_decode` 取得原生 s0 A/B 特征，在 decoder.forward_pyramid 后仅增强 d1；forward/predict 共用路径 |
| `models/model/layers/pyramid_context.py` | 新对照统一 diff-guide 的规范化路径；明确 guide 与几何分支输入分别是什么；不修改旧臂历史结构 |
| `models/train_CASA.py` | 新 module/几何选项、`axis_report`、manifest、训练/评价调用兼容；`evaluate_auxiliary` 不可继续假设所有 context 都只接收 T/D；新分支损失仍用原 guide 和主四级 loss |
| `models/test_relational_change.py` | 针对本模块的几何、空间邻域、交换、no-op、梯度和折叠单元测试 |
| `train_scripts/CASA-MinorGoal/Run12/` | 新轮次 config/prepare/validate/pipeline/run_one/benchmark/collector；根据授权创建和运行，不覆盖 Run11 |
| `models/README.md`、`models/SOURCES.md`、项目 README、STATE | 记录实际设计、来源及训练状态；不预写正向结论 |

实现原则：尽量把新增模块放在 `model.context` 名下，以延续 `context_decay_names()` 对 context Conv/Linear 的权重衰减口径，且原 guide 参数的初始化随机流和 CTRL 一致。若不得不放在 `model.fine` 或 `decoder` 内，要显式统一新模块的 optimizer group，而不是随着位置改变而隐式改变正则。不同位置相同容量与操作必须作为单独变量。

### 8.2 可直接实现的 PyTorch 骨架（示意，未执行）

```python
# models/model/layers/relational_change.py
import math
import torch
from torch import nn
from torch.nn import functional as F
from model.layers.lorentz_ops import acosh1p_squared

OFFSETS = ((-1, 0), (1, 0), (0, -1), (0, 1))


def point_sq_distance(a, b, geometry, ta=None, tb=None):
    # BCHW -> B1HW; geometry in {euclidean, lorentz}
    ds = (a - b).square().sum(dim=1, keepdim=True)
    if geometry == 'euclidean':
        return ds
    if geometry != 'lorentz':
        raise ValueError(geometry)
    if ta is None:
        ta = (1.0 + a.square().sum(dim=1, keepdim=True)).sqrt()
    if tb is None:
        tb = (1.0 + b.square().sum(dim=1, keepdim=True)).sqrt()
    xi = 0.5 * (ds - (ta - tb).square())
    return acosh1p_squared(xi.clamp_min(0.0))


def neighbor_from_padded(xpad, h, w, dy, dx):
    return xpad[..., 1+dy:1+dy+h, 1+dx:1+dx+w]


class RelationalChangeResidual(nn.Module):
    def __init__(self, in_ch=24, out_ch=64, width=16,
                 geometry='euclidean', relations=True):
        super().__init__()
        self.width = width
        self.geometry = geometry
        self.relations = relations
        self.norm = nn.LayerNorm(in_ch)
        self.project = nn.Conv2d(in_ch, width, 1, bias=False)
        # POINT 与 E/H-REL 使用相同输出投影尺寸；POINT 的关系通道置零，
        # 参数量相同但 4 个关系输入列无任务梯度是预期，不作为坏实现。
        self.out = nn.Conv2d(width+1+len(OFFSETS), out_ch, 1, bias=False)
        self.gamma = nn.Parameter(torch.zeros(out_ch))

    def embed(self, x):
        x = self.norm(x.movedim(1, -1)).movedim(-1, 1)
        return self.project(x) / math.sqrt(self.width)

    def evidence(self, fa, fb):
        # 正式训练默认 FP32。混合精度 benchmark 须使几何部分始终 FP32；
        # 实际实现用 autocast(enabled=False) 包住必要区域，并核对参数 dtype。
        a, b = self.embed(fa).float(), self.embed(fb).float()
        h, w = a.shape[-2:]
        ta = tb = None
        if self.geometry == 'lorentz':
            ta = (1 + a.square().sum(1, keepdim=True)).sqrt()
            tb = (1 + b.square().sum(1, keepdim=True)).sqrt()
        center = point_sq_distance(a, b, self.geometry, ta, tb).log1p()
        maps = [(a-b).abs(), center]
        if self.relations:
            ap = F.pad(a, (1,1,1,1), mode='replicate')
            bp = F.pad(b, (1,1,1,1), mode='replicate')
            tap = F.pad(ta, (1,1,1,1), mode='replicate') if ta is not None else None
            tbp = F.pad(tb, (1,1,1,1), mode='replicate') if tb is not None else None
            for dy, dx in OFFSETS:
                aj = neighbor_from_padded(ap, h,w,dy,dx)
                bj = neighbor_from_padded(bp, h,w,dy,dx)
                taj = neighbor_from_padded(tap,h,w,dy,dx) if tap is not None else None
                tbj = neighbor_from_padded(tbp,h,w,dy,dx) if tbp is not None else None
                da = point_sq_distance(a,aj,self.geometry,ta,taj).log1p()
                db = point_sq_distance(b,bj,self.geometry,tb,tbj).log1p()
                maps.append((da-db).abs())
        else:
            maps.extend([torch.zeros_like(center) for _ in OFFSETS])
        return torch.cat(maps, dim=1)

    def forward(self, fa, fb, decoded):
        assert fa.shape == fb.shape
        assert fa.shape[-2:] == decoded.shape[-2:]
        r = self.evidence(fa, fb)
        u = self.out(r.to(self.out.weight.dtype))
        return decoded + (self.gamma[None,:,None,None]*u).to(decoded.dtype)
```

实现时不直接把上述骨架当成已通过训练的代码：依据真实 autocast 策略调整 dtype；保证 `self.out` 输入和参数精度一致，保留任务梯度。共享 LN/投影不能 detach；FP32 计算如显式转换须支持反向。若改成每方向同时堆叠，先测实际峰值。`torch.movedim` 后用 contiguous 视需要，避免大张量隐式复制。

### 8.3 CASANet 接线与 guide 公平性

实际最新 `AuxiliaryContext(guide_source='diff')` 对 D 执行 `norm_diff` 后又 `norm`，HRA/LOCAL 则对 D 只执行 `norm_diff`。即使两层 LN 初始近似一致，学习后的仿射自由度不同；因此 Run11 CTRL 的 guide 不完全是相同计算图。不要夸大这一细节解释 Run11 全部差异；下一轮消除它。

推荐新轮统一复用一个 `DiffGuide`：共享一层 64ch LN 和一个 1×1 guide Conv，对每级 D 生成原 `guide_logits`（面积软标签、原 loss 权重不变）。所有 CTRL/POINT/E-REL/H-REL 只使用这套 guide，不复制旧 norm；同一 seed 确保初始 guide 权重完全一致、在相同 RNG 流创建。若采用原 Run11 CTRL 的双 LN 保持历史复用，则全部新臂也必须沿用其双 LN，不能一边改。本文推荐单 LN，**因此新 CTRL 必须重训**，旧 Run11 CTRL 只作历史参考。

最小接线示意：

```python
features_a, features_b = self.encoder(a), self.encoder(b)
tar, difference = self.tar(features_a[1:], features_b[1:])
aux = self.context.make_guide(difference)  # 每臂共享、明确返回 dict
pyramid = self.decoder.forward_pyramid(tar)
if self.module == 'rel':
    pyramid[0] = self.context.refine(features_a[1], features_b[1], pyramid[0])
# 原 head/FineRefine/resize 逻辑不变
```

`DiffGuide` 与 `RelationalChangeResidual` 可组成小而明确的 wrapper；训练、val 和 predict 走同一个 `_decode`。若部署时要去除训练专用 guide（对新局部分支的主预测无依赖），通过 deploy API 统一处理 CTRL 与新臂，确认辅助输出语义：`predict` 不计算它；如仍承诺 `return_aux=True` 可用，导出部署时明确该行为变化，不假称训练辅助输出也等价。仅主部署参数口径允许排除确定无前向依赖的 guide；训练参数仍计入。首轮为减少混杂也可以保留 guide，单独报告可删部分；不把“删掉 unused guide”算作 HRA 精度创新。

### 8.4 对现有代码要做的有限修正

- `HyperbolicContext.forward` 的诊断默认按 Lorentz 点 `query[...,1:]`、`key[...,1:]` 取空间维；Run11 E32 的 Q/K 本身是 d 维欧氏点，诊断会误删第一空间通道并把其范数经 asinh 当作双曲半径。修正诊断为依 geometry 分支：E 记录 Euclidean norm/方向；H 才记录 intrinsic radius。此问题主要影响诊断（不直接改变 attention forward）；不要据此宣布 Run11 正式 F1 无效。历史日志保留，若再分析旧模型重新采集。
- `compare.py` 的非劣效方向（第2.3节）和缺 seed 处理：只用同 dataset/seed 成对差；缺任一 seed 标 pending，不用不同 seed 均值硬比。`mean |delta|` 标签如果代码实际 `sum(deltas)/len`，应改为 mean signed delta 或正确绝对值。此为汇总修复。
- `evaluate()` 通过 `model.context.collect_diag` 控制旧诊断；新模块提供轻量 diag 接口或清楚地不记录。`evaluate_auxiliary` 不能按旧 HRA 输入契约直接调用新 context；最简统一通过模型 `forward(return_aux=True)` 获得 `guide_logits`，避免重复编码、错误的位置调用。对旧历史臂保持原输出。
- 修正 Run11 文档中的预检输出形状描述：原 `CASANet.forward` 四级 raw logits 都 resize 到输入大小256²；128²是 FineRefine 原生主细化尺寸，不是最终四级输出形状。
- `HRAContext` 保留历史可复现实现，不删除 Run11 代码或改其已训练权重。新增模块不得借用旧 support/gate/mean_gate 造成无效参数；只新增必要配置，不建立通用兼容框架或加入新哈希机制。

### 8.5 单元测试与验收（正式启动前）

| 检查 | 具体判据 |
|---|---|
| 几何公式 | 随机及 near-identical 点，`d²(x,x)=0`、对称、有限非负；FP64 直接 Lorentz inner product/acosh 参考对 FP32 稳定式，合理 atol/rtol；极端值不溢出；记录最大误差与半径分布 |
| 欧氏/H 匹配 | 参数键、尺寸、初值（共同参数逐项比）一致；相同 E/H 输入；相同数据与 guide；E 不使用 Lift；H 距离确实使用 t 差值；开启 gamma 后选有非零几何差异的样本，输出不同；不是改模式却执行同一分支 |
| 位置和边界 | 解析小矩阵及四方向手算；replicate 边界与实际尺寸一致；不允许 torch.roll 环绕边缘；1×1边界、非正方形尺寸也检查 |
| 对称与相同输入 | 分支 `R(A,B)=R(B,A)`；相同输入 R≈0，输出残差≈0；整网只报告交换差而非强制对称性 |
| 初始残差 | gamma=0 时与同权重 CTRL 的主输出一致；新参数 RNG 不得改变 backbone/TAR/DCR/guide；用 state 对齐而不是只比较两个随机网络 |
| 梯度 | 初始任务梯度能到 gamma（非平凡真实样本）；正常优化步 gamma 离开0后，project/out/gamma 有有限非零任务梯度；不要强制 POINT 的 4 个零关系列非零；guide 的辅助梯度独立核对 |
| 真实短训 | 每臂固定相同 train mini-batch/seed 做 20–100 步观察 loss、gamma、实际 residual RMS、梯度、NaN；可补1个 epoch 只判健康，不选最终模型；正式训练重新从 ImageNet 初始化 |
| 部署 | 使用 strict_fp32_fold_v1，关闭 TF32，eval，原四级 logits vs fold 后逐级 max abs diff，首级≤2e−4，二值差报告并力争0；FineRefine BN 按现实现保留，不强行折；新几何/残差保持推理图 |
| 训练接口 | CPU 和 CUDA（有设备时）验证 predict/forward、A/B 输入、label、四级损失、manifest；新 module 不产生旧 geometric loss、support dead parameters 或 edge 辅助头 |

额外注意：旧 `LocalContext` 的 norm_highpass 和新版直接关系差是不同机制，不用历史 LOCAL 当同构 POINT 对照。前者仅作历史参考即可。

---

## 9. 下一次训练与测试：可归因的阶段化 Run12

### 9.1 共同底座和训练协议（固定，直到本轮结束）

- 原生 ImageNet 预训练 MobileNetV2，共享编码器，当前 native 五级输出，**不是早期 HFEA 版本**。采用 Run10/11 cg TAR（竞争式、kernel=3/5/7/7）、相同 DCR、128² FineRefine、64通道 TAR/decoder。不得从 Run11 模型或短训权重续初始化。
- 本轮不同时试 Run7 TAR、骨干、DCR结构、loss 等。Run7 加法 TAR 可在同一底座、同一胜出 HRA 上做后续独立对照；目前 Run10 TAR 的正式优势未与 Run7 在相同 DCR 上证明，但它是已验证可工作的工程底座，而非宣称最优。
- `256×256, batch=32, max_steps=40000, seeds=(2334,2335)`；同数据划分和相同训练/验证增强；RGB归一化 mean=(.485,.456,.406)，std=(.229,.224,.225)，mask gray≥128，增强含同步几何与时相交换，沿用冻结 pipeline。
- 当前 Run11 训练入口（与早期 CASA 40k 协议不同）：Adam lr=5e−4, betas=(.9,.99), eps=1e−8，poly指数.9，实际全局 `step<200` warmup；按完整 epoch 向上取整（SYSU 40125、LEVIR 40182、WHU 40145、CDD 40248 步，后两库启动时按真实 loader 再核对）。相同 encoder_lr_mult，encoder/body coupled L2=1e−4、context Conv/Linear projection decoupled decay=1e−4、context 其余无 decay；具体以冻结 Run11 manifest 核实，不套用早期 stage_modules 全无 decay 的规则。
- 四级 BCE+Dice 权重 1/.5/.25/.125；raw area guide BCE 权重 .1，retrieval_weight=0，edge_weight=0，detail_head=False（既有 FineRefine 仍保留），所有臂完全一致。若实际冻结 manifest 与此有差别，先报告再统一，不私自改。
- 按 val F1@0.5 选 best（相同 F1 更新），全部候选和位置选择只看 val。`logits>0` 等价主阈值，禁止使用 test 最优阈值。已有 test 历史不可作为重新选模的依据，不能宣称最终 test 是从未见过的盲测。
- 独立随机性：训练数据 sampler/worker 由相同配对 seed 初始化，新模块单独 fork_rng；保持相同主体初值。context_seed 沿用冻结协议，记录其实际值；相同几何臂共用初值，不用 seed 搜索。补第三 seed 应对所有涉及的候选和基线使用同一个预注册 seed，不挑最优。

### 9.2 Wave A：先回答机制是否有效（16项）

| 臂 | 共同 guide | s0 双时相中心差 | 四邻域关系差 | 几何 | 注入位置 |
|---|---|---|---|---|---|
| `CTRL` | diff-guide | 无 | 无 | — | 无 |
| `POINT` | 同上 | abs(zA−zB)+d_E² | 0（4列零） | Euclidean | DCR 后 d1 |
| `E_REL` | 同上 | 同上 | 有 | Euclidean | DCR 后 d1 |
| `H_REL` | 同上 | abs(zA−zB)+d_H² | 有 | Lorentz | DCR 后 d1 |

全部 4 arms × SYSU/LEVIR × seeds2334/2335=16 项。此矩阵同时回答：

1. `POINT−CTRL`：绕过旧全局检索的原生双时相差异支路是否有效？
2. `E_REL−POINT`：同位关系差是否有独立任务增益，而不是仅因为新增一条细节直连？
3. `H_REL−E_REL`：相同局部关系机制上，双曲几何是否额外有价值？
4. 最终候选−CTRL：总效果是否达到精度与效率要求？

`H_REL−E_REL` 同时替换中心距离和关系距离，回答几何整体价值；只有该对照稳定为正时，才补一个 `H_POINT` 或单轴 H-center / H-relation（先选一个与诊断最相关的），明确几何作用位置，不默认做全因子。

旧 `E32/H32/H224` 不直接和新结构组合。若需要同轮严格证明旧全局 HRA vs 新 HRA，作为单独参考补 `OLD_E32`（保持相同新 DiffGuide 或明确兼容，参数按实测），不为凑齐所有历史组合而再跑全轴。已有 Run11 数据已经明确旧方案不能作为默认精度候选。

### 9.3 预注册裁决规则（val，非 test）

建议将 Run11 的历史噪声0.39 pp和原 +0.59 pp 门限作为实用筛选参考，不当作严格显著性统计阈值。正式启动前由用户确认，写在 protocol；不得运行后调低门限。

- 目标功能：两库分别报告。优先 SYSU，候选−CTRL 两 seed 同号、均值至少+0.59 pp，LEVIR 不低于 CTRL−0.36 pp；若 LEVIR 同样提升更好。反过来，若 LEVIR 有明确收益且 SYSU 非劣，也允许作为后续候选。均需小目标召回/BF1 或主要错误类改善；不能只由明显 Precision 损失换 Recall 得到临界增益。
- 几何：H−E 在主要库均值至少+0.36 pp，两个 seed 同号，另一库不显著退化，且主要任务诊断改善；用 scene-level 配对 CI 辅助判断。若两个 seed 反向或关键门限临界，补第三 seed（例如2336，预注册）同时运行 E/H/CTRL 必要配对，仍不稳定就选择 E。固定模型图像 CI 不覆盖训练 seed 方差。
- 关系：E_REL−POINT 应有正向可归因结果，并能在边界/小目标中体现；若不成立，删关系分支，保留 POINT 或 CTRL 中更简洁的版本。若 H_REL 对 E_REL 为正但 E_REL 不优于 POINT，需要 H_POINT 才能判断是真实关系几何还是中心距离贡献；不直接称局部关系创新。
- 效率：部署 Params≤5M 为硬目标，新模块期望整网约2.03M，实际 GFLOPs、GPU延迟、峰值显存必须报告；推荐初始工程容忍线相对 CTRL batch1 FP32 p50 latency增幅≤10%（设备稳定实测，另报 p95 与吞吐；这是待确认的研发门限而非已验证事实）。若收益显著但开销超线，先分析实现/融合核，不做无依据的功能扩展；若无收益且更慢直接停止。
- 92/84/95/98 为最终目标，不承诺一次达成。报告相对改进和实际差距。若只获得一个数据集的稳定增益，结论限定有效域；若两库均无收益，主线回 CTRL，启动针对根因的独立研究，不以负结果为理由不断扩大 HRA。

### 9.4 Wave B：位置验证，只在 Wave A 过门后开展

根据完整 val 的错误分布选择**一个**位置实验：

- 若小目标/边界改善有限、stem 的原生信息显著更强：同一 REL 机制改用 `features_[0]`（16ch,128²），投影 width16、关系4方向不变；注入 FineRefine 的64通道 hidden（DW/BN/SiLU 之后、out之前），保留原 head 与 FineRefine 残差，避免新建独立 logits head。实际原 FineRefine 最后一层零初始化，初始阶段新分支梯度可能受 out 和 gamma 双重门控；专项检查 out 已开始学习后 gamma 是否收到信号。也可将 gamma 初值改为小非零值但须单独解释与公平初始化；优先保持现有零残差策略。比较 s0→d1 vs stem→FineRefine，二者输入尺度也改变，结论是「尺度+注入策略」的组合，不冒称纯位置效应。
- 若更需要中尺度内部语义，使用同一 s0 证据和参数，改为注入 TAR 的 T0（DCR 之前）对比 d1（DCR之后）；这是最干净的单位置轴。保持所有其他部件，包括输入特征、投影、残差形状和 optimizer group 完全不变。

不要同时做 64²、32²、16²、8²、128² 五个位置；不能先跑多个位置再用 test 挑。固定选中的几何，先在目标库两 seed 与 Wave A 配对比较（最多2–4项），另一个库验证泛化；必要时再比较另一几何以确认没有位置/几何交互。

### 9.5 Wave C：四库确认与最终对照

只有在 Wave A/B 通过后，冻结统一结构和协议，扩展 WHU/CDD。建议首先 CTRL+最终候选 × WHU/CDD × 2 seed=8项；若论文主张双曲独立贡献，加入严格匹配的 E 版本（再4项）。必要时在 LEVIR/SYSU 重跑最终位置的缺失基线/候选，确保四库同结构同口径。不能用四库各自最优几何/预算拼成一个虚假的通用模型。

每个正式臂的 test 只在预注册方案和候选比较确定后执行；可实现阶段性 `--val-only` 收集 best，所有已确定臂最终一次统一评估 test，不改变训练选择。若当前 pipeline 自动完成 test，保留其日志但由负责结构选择的流程只读 val 表，不依据 test 反馈迭代。新增结构、位置与训练协议的 test 候选要事前锁定。最终论文报告全部预登记的结果，失败/中断如实记录。

### 9.6 如果 Run12 无效，下一轮怎么走？

- POINT 与 REL 都无效：说明「增加局部原生差异读出」本身证据不足。先检查 stem/s0 表征对静态伪变化与小目标的可分性、标注边缘、DCR输出错误分层。若原始特征已经不可分，移动 HRA 或卷积无法恢复不存在的信息；考虑轻量高分辨率编码增强（保留更多细尺度信息）作为新的问题定义，另设 matched baseline，而不是不断增加 HRA。若主要误差是伪变化，则研究时相特征一致性/光照扰动稳健性，而非扩大局部半径。
- E_REL 有效、H_REL 打平或更差：采用欧氏关系模块；除非新诊断直接支持共同锚点的作用，否则结束双曲结构线。论文可将几何作为实证对照，不硬写为主要贡献。
- H_REL 稳定有效：保留，补 H_POINT/单距离轴以及位置消融，证明双曲局部关系真正贡献。不额外叠加原型压缩或多尺度几何。
- 局部有效但大目标内部仍碎裂：依据7.3只加一个粗全局上下文臂，和无粗全局匹配比较。若全局增益仍小则终止全局原型线。
- TAR 仍有明确上限：在已经选定的 HRA 与相同 DCR 上比较 Run7 cg（`block(content*(1+gate)+delta)`，固定 kernel7）和 Run10 cg（归一化后 `g*content+(1-g)*delta`，kernel3/5/7/7）。先单独验证整体 TAR 版本，若有大差异才拆竞争/核大小，不在主实验混入。

---

## 10. 训练资源、评价与报告管理

### 10.1 服务器执行边界

本文件不授权直接启动或停止新训练。实际操作前用 `.codex/status.py` / `.codex/ssh.py` 查询 GPU、队列、运行目录；连接仅从 `.vscode/sftp.json` 读取凭据且不输出。RSML-3 项目 `/home/yqwang/projects/CASA-CD`，env `casacd`，RTX5090×2。用户最新明确授权的物理 GPU/并发槽数优先；不能把11月29日 STATE 的 GPU 状态当作当前实时状态。只在实测峰值+保留显存允许时并行补位，不停止他人进程、不覆盖任何活动 runtime。先 SYSU/LEVIR 是机制筛选顺序；四库扩展遵守最新调度授权。

Run12 新脚本应继承 Run11 的单调度器/pipeline/placement 机制，路径 `train_scripts/CASA-MinorGoal/<Run>/`，冻结运行目录 `/home/yqwang/outputs/CASA-CD/CASA-MinorGoal/<Run>/runtime`，checkpoint `/share_datasets/yqwang/checkpoints/CASA-CD/CASA-MinorGoal/<Run>/`。本地项目 `F:\Code_Repositories_2\CursorCode\CASA-CD`。运行前审查 `prepare.py`、`validate.py`、`run_one.py` 参数和 resume 守卫；实际源码归档及 manifest 为最终身份。不要直接在运行副本上修代码。新失败保留日志和权重；确认故障后再按用户授权续训，检查精确 resume 的随机状态与 optimizer，记录不足。

### 10.2 运行前与运行后的记录

- 预检生成 train/deploy 参数、模型轴、输入输出尺寸、fold差异、二值差、峰值显存、一步真实梯度。只有通过测试才允许创建正式队列；健康探针权重不复用。
- 记录每轮 val 指标、train/val loss、guide BCE、最佳 epoch、实际步数、新 residual RMS 与 gamma（按通道 RMS和任务梯度），不以熵或 gamma 单值宣称支路无效。
- 正式结果必须按最后完整 TEST 区块解析，输出 Recall、Precision、OA、F1、IoU、Kappa、train/deploy Params、GFLOPs/MACs、实际硬件时延、吞吐、显存；指标表逐单元格保留历轮记录。收集完整 `per_image_cm`（推荐包含 TN、filename/scene_id、面积 strata），可复算全局混淆矩阵；禁止逐图 F1 平均充当正式结果。
- 训练/val 诊断报 BF1@0/1/2/3、小目标各面积档召回、组件检出、静态边缘 FP、内部 F1；test 只做方案冻结后的最终报告，不回流调结构。配对 bootstrap 以 scene 为单位（若 scene 标识可信），分层/相同名单配对；场景标识缺失时报告图像级结果与限制。跨 seed 分别列 Δ、均值、范围；至少3 seed 的正式稳健证据优于2 seed 临界结果。图像 bootstrap 不能替代种子统计。

### 10.3 实际效率 benchmark

在同一张空闲 RTX5090、固定软件/CUDA版本、相同 deploy 图、同输入256²双时相、batch1与batch32分别测。FP32 TF32 off 为主一致性和效率基准，可额外报告 AMP（独立注明）。`model.eval()`, `inference_mode()`, `predict` 主输出，CUDA events，同步，至少100 warmup、1000次测量（根据负载合理调整并记录），多个重复；报告 p50/p95/mean、FPS=1000*batch/mean_ms、独立测 allocated/reserved peak，注明是否包括数据搬运。不要在 GPU 同时有另一训练进程时宣称公平速度；若无法独占，延迟标注为共享负载诊断不作为论文结果。

解析复杂度补计 Lorentz sqrt/acosh1p、log1p、距离、逐元素乘加、归一化与 padding；THOP 若遗漏逐元素操作，清楚注明其 GFLOPs/MAC 范围，不把几何开销当零。目标不是参数更少，而是精度—效率实际 Pareto。重参数化只折 TAR/DCR 的已证等价分支，HRA-Rel 的非线性距离不要求折卷积。

---

## 11. 论文逻辑、文献依据与创新点成立的条件

### 11.1 不是“为了双曲而双曲”

建议的研究问题表述：

> 轻量变化检测网络常通过融合后的上下文检索强化语义，但低分辨率聚合可能不能针对性地恢复双时相局部结构变化。我们希望通过位置对齐的时相关系差分，在不压缩空间位置的前提下将局部变化证据注入多尺度语义解码器，从而改善稀疏小变化和边界定位，并控制部署开销。欧氏与双曲度量在严格匹配的局部关系机制下分别验证。

这段话是待实验支撑的研究动机，不是已证实创新。Run11 与仿真支持的是「旧全局检索的几何与预算没有足够独立精度收益」；并非已经证明所有全局模型无法建模小目标。新机制必须通过真实分层结果支持其定位功能，才能提出新的科学结论。

论文贡献应是功能清晰的模块，不把常规操作堆叠当创新：

1. 局部、同位、双时相关系差分：中心变化与对应空间边关系变化联合建模；不用原型全局压缩，保留空间对应与细节。
2. 对局部非欧几何的有效性进行独立验证：若 H 相较 E 有稳定、可归因收益，才将双曲关系几何作为独立贡献；否则以欧氏方案为主、几何对照为实证研究。TAR/DCR 的结构重参数化作为轻量部署实现与既有底座贡献，是否单独列创新需历史公平消融支持。

项目最初的变化感知压缩 QKV 可以成为历史研究路线或粗语义候选；如果主模型完全不再压缩、不再执行 QKV，应同步修改标题/摘要和机制表述，不能为了原来题目而声称新模块仍是 compressed QKV。

### 11.2 相关文献（已核查出版页面；只作为机制依据，不冒称结果可迁移）

| 文献 | 可借鉴点 / 与本项目区别 |
|---|---|
| Zang et al., **Feature Spectrum Learning for Remote Sensing Change Detection**, CVPR 2025, pp.12647–12657. [CVF](https://openaccess.thecvf.com/content/CVPR2025/html/Zang_Feature_Spectrum_Learning_for_Remote_Sensing_Change_Detection_CVPR_2025_paper.html) | 强调伪变化与潜在特征的成像差异；支持先解决时相表征的扰动问题，而非把更强全局检索当万能解。其为特征频谱学习，不等同于本地几何关系差分；本轮不照搬频域模块。官方代码链接本次未可靠核实，不能虚构。 |
| **Fully Hyperbolic Convolutional Neural Networks for Computer Vision**, ICLR 2024. [会议论文](https://proceedings.iclr.cc/paper_files/paper/2024/hash/d0e83f2f6efb967577a7ec4239edefd5-Abstract-Conference.html) · [官方代码 HyperbolicCV](https://github.com/kschwethelm/HyperbolicCV) | Lorentz CNN 的卷积、归一化和分类算子说明视觉流形网络可以有严谨设计。其图像分类等任务结果不证明遥感 CD 会涨点。用于7.2的公式与实现调研，不直接替换整网。 |
| Li et al., **Hyperbolic Anomaly Detection**, CVPR 2024, pp.17511–17520. [CVF](https://openaccess.thecvf.com/content/CVPR2024/html/Li_Hyperbolic_Anomaly_Detection_CVPR_2024_paper.html) | 双曲表示用于异常判别提供跨领域启发。但异常检测和配准双时相变化检测不同，不能将异常半径直接当变化强度。官方代码本次未核实。 |
| Qu et al., **Hyperbolic Kernel Convolution: A Generic Framework**, Third Learning on Graphs Conference (LoG 2024；PMLR 2025), vol.269. [PMLR](https://proceedings.mlr.press/v269/qu25a.html) · [官方代码](https://github.com/BruceZhangReve/Hyperbolic-Kernel-Convolution) | 为局部几何卷积提供方法参考。会议与论文集年份区分，不将其误报 CVPR/ICLR 主会，也不保证对图像边缘有效。 |
| Guo et al., **OpenDPR: Open-Vocabulary Change Detection via Vision-Centric Diffusion-Guided Prototype Retrieval for Remote Sensing Imagery**, CVPR 2026, pp.20399–20409. [CVF](https://openaccess.thecvf.com/content/CVPR2026/html/Guo_OpenDPR_Open-Vocabulary_Change_Detection_via_Vision-Centric_Diffusion-Guided_Prototype_Retrieval_for_CVPR_2026_paper.html) | 原型检索在特定任务上仍有研究价值；开放词汇扩散/视觉语义原型与当前全监督、普通RGB、极轻量二值任务不同。不能拿其证明我们32原型的损失，也不能凭其采用原型就继续旧 HRA。官方代码本次未核实。 |
| Madani et al., **DiffRegCD: Integrated Registration and Change Detection with Diffusion Features**, WACV 2026, pp.7503–7512. [CVF](https://openaccess.thecvf.com/content/WACV2026/html/Madani_DiffRegCD_Integrated_Registration_and_Change_Detection_with_Diffusion_Features_WACV_2026_paper.html) | 对局部同位关系受配准误差影响提供问题参照；不是本轮引入扩散或配准网络的理由。只在真实错位样本证据支持时考虑轻量对齐。 |

文献仅核实题名、venue/年份、摘要及部分官方代码，不声称完成所有全文与最新 SOTA 系统综述。正式投稿前补 2024–2026 TGRS/PR/TPAMI 等同任务相关工作及四库公开结果；逐项核实数据 split、crop、预训练、输入分辨率、阈值、参数/算量。将已核实论文放入 `docs/参考文献/`、更新索引，确有复用的官方代码放 `others/` 并注明来源与许可，避免无关仓库堆积。

---

## 12. 给 Codex 的最终执行清单（按顺序，不扩展任务）

- [ ] **确认来源**：读取实际 Run11 runtime、manifest、完整 TEST 日志、val 曲线、失败与续训记录。复算每 seed 指标并修正 compare 的预算方向/成对统计。说明与 GitHub 汇总的任何差异。
- [ ] **收集真实错误证据**：用已有 checkpoint 的完整 val，优先 CTRL/LOCAL/E32/H32，对小目标、边界、内部、FP 背景作分层统计。确认 s0 和 stem 局部关系证据；不用 test 选图或选位置。无必要不再跑旧仿真。
- [ ] **冻结方案**：Run10/11 TAR/DCR/训练协议，单一共享 DiffGuide；选定第6节主结构（64²、d=16、四邻域、d1回写），创建新轮次文档，写明 val 门限与参数预算。不改旧 Run11 实现与记录。
- [ ] **最小代码改造**：新增 relational_change.py 和逐点 Lorentz 距离接口；CTRL/POINT/E_REL/H_REL 四臂；配套 CASANet、训练/评价、optimizer/manifest、benchmark、测试。不要默认加入锚点、卷积、原型、额外 loss 或粗层全局模块。
- [ ] **健康与部署检查**：第8.5节针对性单测、同权重 no-op、真实任务梯度、两几何张量匹配、FP32 fold一致、实测 GPU 显存/时延；失败先定位，不启动正式训练。
- [ ] **用户批准后启动 Wave A**：2库×2 seed×4臂，按服务器实时资源调度。所有模型从同一预训练策略全新初始化；同轮 val 选模，保留全部日志。
- [ ] **统一分析**：按预注册对照与门限确定是否推进；只用 val 结果选机制与位置，必要时补统一第三 seed。若不达门，不启动 Wave B。
- [ ] **有证据才做 Wave B**：只选择一个位置或尺度策略；若真实诊断更支持锚点/粗语义，可另立独立后续轮次（二选一），不把多个因素混成“升级版”。
- [ ] **冻结最终结构、Wave C 四库评价**：WHU/CDD 扩展、统一 test 与对照，完整效率指标；整理历史负结果与正面机制证据，更新 README/STATE/指标表/TXT。Git 只提交允许的源码、文档、指标和规定快照，不提交数据、权重、outputs 或凭据。

### 最终判断

Run11 的主要成果不是精度上涨，而是用严格得多的重训练对照验证了：**在目前融合后全局检索的数据流中，32原型已具有足够竞争力，欧氏/双曲几何选择和旧局部高通支路没有可重复的实质收益。** 这与 V1–V6 逐步削弱原型数量与半径假设的结论一致。

下一轮应把有限模型容量和计算资源从全局压缩几何转向真正困难的定位任务：**在完整细尺度空间上，从双时相原生特征显式比较局部关系变化，在语义解码后回写差异证据。** 双曲空间是否能增加判别力，由 H/E 公平实验决定；如果不能，应有勇气结束双曲作为精度创新的路线。不能保证一次迭代达到四库目标，但这是当前证据支持、风险清晰、训练可归因的下一步。

> 本文完成的是 GitHub 源码与已发布结果的科研审查及设计任务书。新模块骨架、计算量估算、H/E 相对收益、局部锚点方案、完整验证集诊断和未来 GPU benchmark 均未实际执行。所有候选选择与门限为建议，用户批准后执行。未修改 GitHub、服务器、运行队列或权重。
