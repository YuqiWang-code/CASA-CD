# CASA-CD：双曲几何与原型压缩仿真实验完整执行方案

> 研究对象：极轻量 RGB 双时相全监督二值遥感变化检测；重点为 HRA（双曲／流形跨尺度上下文检索）的 K/V 原型压缩。
>
> 制定日期：2026-11-26。依据：GitHub `YuqiWang-code/CASA-CD` 当前 `main`（审查目录树 SHA `1a42f6eef450d6f34f09826aaeb4ae48735c1432`）、`docs/simulation/hyperbolic`、`docs/simulation/radius_semantics`、当前 HRA 源码和 CASA-MinorGoal/Run10 配置。本文是后续执行规范，不是新增实验结果。

## 0. 总目标与执行原则

### 0.1 核心研究问题

在固定 K/V 原型预算、保持启用尺度的 Q 空间位置完整的条件下，如何减少稀疏、非均衡、多模态变化证据的压缩损失，并验证双曲几何是否比同等条件下的欧氏几何具有独立贡献？

依次回答六个问题：

1. 已有仿真结论是否建立在正确的数学运算、公平对照及独立数据划分上？
2. 真实训练后的半径、方向、局部关系到底携带什么变化信息？
3. 固定网格、固定双类原型压缩主要丢失什么信息？
4. 这些损失是否影响真实软注意力、V 聚合、残差回写和最终预测？
5. 什么样的特征分布使双曲几何真正优于欧氏几何？该分布是否出现在真实 CASA-CD 中？
6. 应该采用几何失真驱动的自适应层次池化，还是具有空间结构感知能力的流形步长卷积？

### 0.2 总体路线

```mermaid
flowchart TD
    A[阶段0：修正 H1–H5 / S1–S6] --> B[S7：真实训练特征诊断]
    B --> C[S8：原型压缩信息损失]
    C --> D[S9：完整软注意力与下游影响]
    B --> E[S10：几何适用条件]
    D --> E
    E --> F{根据证据确定瓶颈}
    F -->|多模态与区域预算失配| G[S11：自适应层次池化]
    F -->|局部结构或边界关系缺失| H[S12：流形卷积压缩]
    F -->|几何无独立收益| I[保留有效欧氏机制或停止几何路线]
    G --> J[冻结候选结构，申请正式训练授权]
    H --> J
```

**执行原则：先修正，再诊断，后设计；先离线验证，再训练。** 不根据合成 AUC、原型半径或 top-1 单项指标直接启动大规模训练。不要求双曲方法必然取胜。负面结论同样属于有效研究结果。

本文只安排代码审查、仿真、特征提取和实验设计；不构成启动、停止、续训或更改服务器活动训练的授权。遵循 AGENTS.md、README、.codex/SERVER.md 及对应轮次运行源码；执行前确认仓库和 GPU 队列状态。

### 0.3 当前模型事实（必须以实际 checkpoint 对应源码为准）

当前 `main` 的 HRA 主要由 `HyperbolicContext` 与 `ManifoldContext` 实现。以 MinorGoal/Run10 配置为参考：

- 共享骨干与 TAR 产生四级融合特征 T_s 和差分证据 D_s；Q 来自 `norm(T_s)`，K/V 来源为 `norm_diff(D_s)`，不能用 Run7 早期庞加莱球跨时相 QKV 解释当前运行。
- 当前配置一头、head_dim=32；Q/K 共享 `qk` 投影。每像素 K 投影除以 sqrt(head_dim) 后直接 Lift；V 投影不采用这个缩放。曲率 −1。
- 分配权重来自 `guide(D_s).sigmoid()` 的 p 和 1−p，在各空间区域内分别归一化。K 与 V 共用分配权重。`manifold_pool` 计算 Lorentz 归一化重心；V 输出保存的是空间坐标，不是严格的原点 Log 映射。
- 四级特征分辨率为 64、32、16、8（256 输入）。FLAT_GRIDS=(8,4,4,4)，原型配额=(128,32,32,32)，总224；COMPACT_GRIDS=(2,2,2,2)，原型配额=(8,8,8,8)，总32。任一启用检索的尺度保留该尺度完整 Q，粗层检索时 Q 总数为320，而不是5440。
- `forward` 即使使用 Lorentz 压缩，仍会生成欧氏加权内容 `prototype` 并通过 `guide` 计算 `prototype_occupancy`，供 `readout` 使用。更换分配机制时必须同步构建该内容及 occupancy；不能只替换 K/V 而不说明不一致。
- `ManifoldContext.support_term()` 忽略传入的 `support`，实际由独立 `support_head` 的两个通道进行区域均值池化得到 share；confidence 模式再取 `abs(2*share-1)`。因此当前 arm 名称 mass 不代表实际使用 `class_assignments` 的 mass 公式。所有实验必须以真正加到 logits 的 prior 为准。
- attention_logits = −d²/(2τ_s²) + log(support) + source_bias；source_bias 使用尺度偏置和每尺度 token 数。`geometric_change_logit` 假定原型按每区域 [变化,背景] 交替排列。
- `ManifoldContext.aggregate` 用注意力对 Lift(V) 加权，再归一化取空间坐标；`readout` 还使用 occupancy、retrieved_occupancy、位置通道、mean_gate、level_scale；最终由 gamma_context 控制残差。只对比 top-1 或 K 半径不足以评价完整 HRA。

| 源码位置 | 审查重点 |
| --- | --- |
| `models/model/layers/hyperbolic_context.py` | `geometric_point`, `head_regions`, `manifold_pool`, `manifold_keys_and_values`, `attention_logits`, `geometric_change_logit`, `forward` |
| `models/model/layers/manifold_context.py` | `prototype_features`, `support_term`, `aggregate`, `readout` |
| `models/model/layers/class_pooling.py` | `class_assignments`，权重与 support 区分 |
| `models/model/layers/pyramid_context.py` | `feature_regions`, `pool_features`, `source_bias`, `split_heads` |
| `models/model/layers/lorentz_ops.py` | Lift、重心、稳定平方距离 |
| `train_scripts/CASA-MinorGoal/Run10/config.py` | 当轮参数和对照关系 |

Run10 的 R_COMPACT / R_LEAN 同时改变原型预算和 support 模式，因此不能直接将其与 R_FULL / R_RES 的差异归因于压缩率。先单因素离线对照，最终训练时也须拆开这两个变量。

---

# 1. 阶段0：修正现有仿真实验

## 1.1 保存历史，建立修正版本

已有目录：

```text
docs/simulation/
  hyperbolic/                # H1–H5
  radius_semantics/          # S1–S6
```

不删除、不覆盖已有日志、图和总结。建议保留原目录为历史记录，新建 `docs/simulation/hyperbolic_v2/` 与 `docs/simulation/radius_semantics_v2/`，复制必要脚本并最小修改；大型数据、MAT 文件、真实特征、模型权重和逐样本输出放至项目规定的 outputs，不提交 Git。新文档必须列出修正前后差异和受影响的结论。不新增哈希校验体系；使用已有运行标识、源码版本和项目 manifest。

## 1.2 修复欧氏距离误用（必做）

文件：`hyperbolic/hyper_setup.m`、`h3_prototypes.m`、`h5_geometry.m`，并全目录检查所有 `H.cdist`、`H.pdist` 调用。

问题：`H.cdist=@geo_cdist` 是 Poincaré 测地距离，H3 和 H5 多处将未经映射的欧氏坐标传给它，充当欧氏对照；这甚至会使坐标落在合法球外。原 H3/H5 部分排序、相关性和检索结果不能采信。

新增明确命名的接口，避免把 `cdist` 当作通用距离：

```matlab
H.euc_cdist = @euc_cdist;
H.geo_cdist = @geo_cdist;

function D = euc_cdist(X,Y)
    D2 = sum(X.^2,2) + sum(Y.^2,2)' - 2*(X*Y');
    D = sqrt(max(D2,0));
end
```

- 所有欧氏分支直接使用原始特征空间坐标的欧氏距离；双曲分支使用 Poincaré 合法点或等价 Lorentz 点。
- 用 64 位数值计算检查 Poincaré 输入范数严格小于球半径；非法输入直接报错，不允许分母 clamp 掩盖错误。
- 区分平方距离与距离；距离排序可一致，平方距离与 softmax 的数值则不同。
- `expmap0` 的注释错误：标准 Exp 映射与直接 Lorentz Lift 的 Poincaré 像不是同一映射（仅局部近似）。修正注释及零点极限实现；若 `logmap0` 的零点缩放默认值与极限不一致，一并修正。
- H5 将 L2 单位化称为 LayerNorm。分别设置 `L2-normalize`、真实 LayerNorm（逐通道去均值、总体方差、eps、可学习仿射参数）、LN→qk 投影三种对照。固定半径实验可以使用 L2 单位化，但不能将其结果直接归因于真实 LN。

最小数学测试：欧氏矩阵距离与直接逐对计算一致；Poincaré 与 Lorentz 距离在同一输入下相等；距离非负、对称、同点为0；等半径 K 的两种距离最近邻一致（排除平局或统一索引打破平局）；小范数极限接近欧氏。双精度受控输入目标误差约1e-10，近边界另报误差而非机械使用同一容差。

**特别说明：** 对固定 Q 且所有 K 半径相同，测地距离与欧氏距离均随夹角单调变化，因此无偏置时最近邻排序一致。但它们一般不是相同的 softmax 算子，单个温度也不能在所有角度上精确吸收非线性差异。

## 1.3 修复 OEM 与池化定义（必做）

文件：`radius_semantics/rs_setup.m` 中 `pool_amb`、`pool_einstein`、`pool_oem`、`pool_euclid`，以及 S2/S4 的实验标签与图例。

以曲率 −1 为例，令 `x_i=(sqrt(1+||z_i||²),z_i)`，`t_i=x_i0`。Lorentz 归一化记作 `NormL`。根据 HypRAG 官方代码（先转 Klein 再聚合）推导：

\[
\operatorname{OEM}_\alpha(X,w)=\operatorname{NormL}\left(\sum_i w_i t_i^\alpha x_i\right).
\]

标准 Einstein 中点等价于 `OEM_0`，也等价于当前 Lorentz 加权重心。原脚本 `pool_einstein` 实际多乘一次 t；`pool_oem(p)` 多乘 p+1 次方。因此原 S4 的 ambient、Einstein、OEM1、OEM2 实际对应官方指数0、1、2、3。

```matlab
function z = pool_oem(z,w,alpha)
    X = lorentz_lift(z);
    u = w(:).*X(:,1).^alpha;
    u = u / max(sum(u),1e-12);
    v = lorentz_normalize(u'*X);
    z = v(2:end);
end
```

需保留以下独立对照：

| 名称 | 实际计算 |
| --- | --- |
| E-Coord | 欧氏空间坐标均值后 Lift；不是严格切空间均值 |
| Tangent | 先 Log_o，再欧氏加权均值，再 Exp_o |
| Lorentz/Einstein | 当前重心；两种坐标实现应数值等价 |
| OEM-0/0.5/1/2 | 官方代码定义的指数；0为精确退化对照 |
| Fréchet | 少量离线迭代求平方测地距离均值；仅作参考，不列为默认部署方案 |

真正的原点切空间均值（单位曲率、空间坐标 z）：

\[
v_i=\frac{\operatorname{asinh}(\|z_i\|)}{\|z_i\|}z_i,\qquad \bar v=\sum_iw_iv_i,\qquad z'=\frac{\sinh(\|\bar v\|)}{\|\bar v\|}\bar v.
\]

零向量比例取连续极限1。OEM 正文公式与官方实现存在一个指数偏移；本项目以官方实现定义命名，历史结果重新标注。原论文关于最终径向深度普适单调性的主张在一般分布中不成立，不能作为本项目理论保证。

测试：α=0与当前 Lorentz 池化一致；等半径时所有α得到相同原型；相反方向等半径点抵消；构造不同半径反向点验证 OEM 可能减小输出半径；权重同时乘正数不改变非退化重心；零/极小质量区域使用与当前实现一致且明确记录的回退机制。HypRAG 代码 `beta` 饱和项本轮设0，不新增长期超参数。

## 1.4 修复半径 CV、方向相关性及解析式的口径

文件：`rs_setup.m:measured_anchors`、`s2_our_radius.m`、`s4_hierarchy_pooling.m`、`s5_decision_gate.m`、`s6_radius_knobs.m`、对应 SUMMARY。

必须区分：

| 量 | 定义及统计范围 |
| --- | --- |
| CV_Q | 单图、单头、单查询尺度的 Q 像素半径变异系数 |
| CV_Kmember | 单图、单头、单尺度、单区域、单类，池化前 K 成员的加权半径 CV |
| CV_Kproto | 单图、单头、单尺度原型之间的 CV；另报跨尺度全库 CV |
| CV_Vmember / CV_Vproto | V 空间坐标 Lift 后分别统计，不能用 K 替代 |

CV = std / mean；使用总体方差，近零均值单列或记 NaN，不用一个全局常数掩盖退化。加权 CV 使用同一实际分配权重，同时记录 ESS=1/sum(w²)。现有 `q_cv≈0.145` 不能作为 K 成员或 K 原型的实测锚点。12 组历史记录是不同运行/配置、首个验证 batch 或历史平均，不是同一真实分布；S2 的随机矩阵谱上界也不是已训练模型的上界。

LN 半径上界：无仿射 LN、总体方差且输入非退化时 `||LN(x)||≤sqrt(C)`，得到 `rho≤asinh(||W||_op sqrt(C/D))`。真实 affine LN 应将 gamma、beta 和 W 一起考虑，例如上界 `asinh((||W diag(gamma)||_op sqrt(C)+||W beta||)/sqrt(D))`（仅为上界，可利用零均值子空间进一步收紧）。S2 使用的随机投影应称为随机均匀初始化，不称正交投影；如需正交对照，额外构造 QR 并独立命名。

S6 的等半径聚合解析式在权重归一化下为：

\[
A=\left\|\sum_i w_i u_i\right\|,\quad \rho_K=\operatorname{atanh}(A\tanh\rho),\quad A\in[0,1].
\]

其中 u_i 为单位方向。若等权且平均两两方向内积为 c，则 A²=c+(1−c)/n；一般加权情形直接用加权方向合成长度与 ESS 计算。增大 c 表示提高方向一致性，而非提高独立性。不能用 Q/K 均值比直接唯一反推真实池内 c（Q 来自 T_s、K 来自 D_s，且压缩前尺度不同）。S6 所称 K 增益×1.2 要真正对已池化空间坐标乘1.2，即 `asinh(1.2*sinh(rho_K))`；不可简单把 A 乘1.2 当作相同操作。缩小网格会同时改变 c，不能将固定 c 仿真推广为网格大小无关。

角度对比度 `d(theta=pi)-d(theta=0)=2 min(rq,rk)` 是端点距离跨度，而非所有角度区分能力或注意力 logit 幅度。与真实角度、温度及 bias 联合评估。

## 1.5 修复数据划分、标签使用与公平性

### H2：内容与几何归因

- 原 `arm_features` 使用同一场景的真实标签构造类别原型，且 `diff-euc` 与 `diff-geo`、prototype 分支评分不一致；只能称为带 oracle 成分的联合机制测试。保留为明确标注的 oracle 上限，不作为真实预测式 HRA 的证据。
- `single_auc`、`sweep_noise` 的拟合与评估掩码是独立随机抽样，存在重叠。统一在函数入口生成 `fit_idx` 与 `eval_idx`，确保 `intersect` 为空，所有对照共用。
- 所有臂共用相同合成场景、同一折索引、同一扰动 realization；不使用按 arm 变化的 CV 种子。完整 probe 的划分以独立场景/源图为单位，同一场景多尺度像素不能跨训练与评价折。
- 在固定评分函数下比较内容 T2 与 D=T2−T1：对于每种内容构造相同类型的两个类别原型，然后都用 `d(bg)^2−d(ch)^2`。几何变化仅替换距离形式；若要对比方向内积，另设 score 因子而非混入 content 因子。
- 分离完整方向/向量 probe 与一维标量 probe 的维度、参数量、训练样本；完整向量欧氏 vs 双曲需要明确相同解码器。支持度对照仅增减同一个实际 prior，不把额外标签或维度隐含地提供给其中一臂。
- 原型分配使用预测概率或仅依赖输入的固定打分；真实标签只用于评价。oracle 标签池化单列。不能借拟合半边标签构造的原型宣称无标签泄漏式推理。
- H2c 粗尺度没有正类导致 NaN 时，报告有效场景数和缺失原因，按预先约定汇总；不要把 NaN 当0，也不要只保留有利尺度。

### H3：检索任务重建

- 原代码虽收集 held-out `Qm`，实际 `QQ` 却由目标原型加噪声构造，并非使用 held-out 特征。拆成两项：受控自检索（目标原型加噪）与真正独立查询（使用 Qm 或新场景查询）。后者采用独立场景并按实际同图/跨图任务定义；不要将跨图固定原型库描述为当前每图动态原型。
- 实际 HRA 每幅图构建其自身 K/V 库；主实验应在同图内从未参与某项拟合的查询检索图内原型，跨图库只作辅助。
- H3 原始 support 来自 GT 类别占比，属于 oracle；新增 noisy predicted p 分配及与当前 support_head 对应的输入。λ 只用独立开发场景拟合，不在评估噪声条件上逐项选最优。
- 保留区域/尺度匹配与类别匹配两个不同任务；跨尺度检索在真实 HRA 中不一定是错误，只有受控仿真设定明确期望尺度时才称跨尺度误配。

### S3：真实影像替身前端

- 原 S3 使用 `list/test.txt` 前60对，且仅人工影像统计特征+随机投影，不是真实训练后的 HRA。历史结果保留并明确标注。新结构设计和选样改用 train/val；不再用 test 标签进行诊断、调参和算法选择。
- 统一读取 A/B/label、list 文件及灰度阈值 `gray>=128`；按数据集实际文件名及后缀处理，不假设 CDD 一定为某种格式。缺失和重复样本记录后停止或按预定义规则处理，禁止静默跳过导致样本偏差。
- 预先固定样本清单：随机抽样而非文件排序前 N 张。若同源大图切片可识别，以原始场景分组；分层样本用于困难诊断，整体报告使用代表性抽样或全验证集。
- 标签只在计算统计指标时读取；特征构造与真实推理无关的人工算子单列。现有 S3 池化只挑选几乎纯变化/纯背景网格并使用均匀权重，不能代表真实 HRA 在混合区域的 p/1−p 软池化；补混合区域和预测引导对照。
- Matlab `var(X,0,2)` 使用样本方差，与 PyTorch LayerNorm 总体方差不同；使用 `var(X,1,2)` 并按实际 gamma/beta 模拟。S3 只从 A 提取的高频通道也要明确时相不对称性质，若用于双时相对照增加交换一致性检查。

## 1.6 修正已有结论中的外推问题

| 原结论/说法 | 修正为 |
| --- | --- |
| H1 平坦树意味着双曲几何无优势 | 当前人为定义的树度量不编码尺度深度；嵌入优化与尺度语义未证明，不能排除其他结构 |
| H5 同壳层时两种注意力完全相同 | 固定 Q、等半径 K、无偏置时最近邻排序一致；软注意力通常不同 |
| H4 温度惰性，可以删除 τ | 固定单一标量的正缩放不改 AUC；多原型 softmax、prior 和训练可改变输出 |
| H4 曲率越接近欧氏越好 | 仅当前生成条件和固定表示如此；不排除其他分布及共同学习的曲率 |
| S3 真实数据证明半径是纹理 | 替身特征中观察到弱类别关系与纹理关联；需真实特征和定量对照 |
| S4 OEM 无效 | 指定合成半径及方向分布中收益有限；需真实成员 CV 与方向联合验证 |
| S5 翻转率是检测 F1 收益上限 | 仅反映硬检索索引变化；不能约束 V 聚合、软注意力或 F1 |
| S5 0.8pp 以下不可区分 | 历史噪声估计仅作初始参考，不是通用统计门槛；需要配对种子与置信区间 |
| S6 scale_bias 已完全吸收径向效应 | 受控条件下尺度常数偏移有近似效果；实际 scale_bias 是否吸收需冻结 checkpoint 干预 |

## 1.7 修正后复现实验与验收

执行顺序：数学单元检查 → H3/H5 → H2 → H4/H1 相关复核 → S2/S4/S5/S6 → 修正版 S3（train/val）。在可用 MATLAB R2022a 环境中运行；确认所谓无工具箱依赖（原代码中 `ttest`、`corr` 指定类型、`boxplot` 等可能依赖工具箱，应检查环境并如实声明，必要时采用经过验证的基础实现）。不为无关图形美化增加依赖。

输出 `CORRECTIONS.md`、新旧结果对照表、日志和重绘图。每一条原结论标为「仍成立／仅受控条件成立／失效／证据不足」。关键验收：无非法欧氏调用；池化命名与数学一致；数据划分无重叠；统计量范围明确；所有新数值可从日志追溯。阶段0完成前，不使用旧 H3/H5 排名结果确定新结构。

---

# 2. S7：真实训练特征诊断（最高优先级）

## 2.1 目标

用实际监督训练得到的 Encoder、TAR 和 HRA 特征替代 S3 的人工统计前端，回答半径是否有独立判别信息、方向是否携带变化语义、池化收缩发生在哪一步、OEM 是否值得继续。

## 2.2 Checkpoint 与样本选择

- 优先选择具有完整运行源码、配置、最佳验证 checkpoint 的 MinorGoal/Run7 Lorentz HRA 与当前 Run10 R_FULL / R_RES（待完成并可获得后使用），另选其同轮欧氏池化/无 HRA 对照。不要为了诊断新启动训练，不混用现行源码解释历史 checkpoint。
- 首选 SYSU、LEVIR 的 val；再扩展 WHU、CDD（若有协议一致且实际可加载的 HRA checkpoint）。不存在的组合标为缺失，不使用其他模型冒充。
- 快速阶段每库预先固定代表性验证样本 64–128 对；完整阶段按成本扩展至全 val 或至少 200 对。用 train 的独立场景拟合 probe、设置困难分层阈值或校准参数。val 用于诊断与设计，不作最终独立泛化结论；test 保留至冻结方案后的正式评价。
- 另选困难样本诊断集：无变化、小目标、复杂变化、边界、疑似阴影/季节干扰。GT 连通域面积阈值由 train 统计预先确定（可先用≤64、65–256、257–1024、>1024 原图像素作为候选分箱），困难样本结果与整体均值分开。
- 模型 `eval()`、`torch.inference_mode()`、FP32、关闭 TF32，读取冻结 checkpoint。批量提取时不改变模型权重、BN 状态、预测阈值和原训练协议。禁止占用活动训练保留显存；先查实时 GPU。

## 2.3 实现与抓取位置

建议在项目 `tools/` 下建立独立诊断脚本（具体名称遵循仓库约定，例如 `tools/simulation/extract_hra_features.py`），避免污染正式部署代码。优先 hook；必要时在隔离的实际运行源码副本中加仅诊断的 tensor tap，默认关闭。先用一个 batch 检查未插桩与插桩输出完全一致或处于 FP32 容差内。

| 抓取节点 | 内容（按单图、头、尺度保留） |
| --- | --- |
| Encoder/HFEA | A_s、B_s 原始双时相特征 |
| TAR | T_s 融合输出、D_s 差分流；若分支结构不同按实际记录 |
| norm/norm_diff 前后 | 原始范数、均值/方差、LN 仿射输出 |
| qk/v projection | Qraw（T_s）、Kraw/Vraw（D_s），K/Q缩放前后分别记录 |
| Lift | Q、逐像素 K、逐像素 V 的 Lorentz 坐标与半径；注意 V 缩放口径 |
| class_support | guide logits、p、w+、w−、区域和类别 id、原始 membership mass、ESS |
| manifold_pool | 每个区域 K/V 加权环境和、归一化因子、池化后原型、对应 occupancy |
| support_term | 真正用于 attention 的 support、每尺度 bias、实际 τ_s |
| attention/readout | 距离/logits、softmax、retrieved_occupancy、V aggregate、discrepancy、gate、level、update、gamma_context 后残差 |
| 最终预测 | 主输出 logits、prob、GT、二值预测、FP/FN/TP/TN、边界和目标面积标签 |

数据形状参考：逐像素投影 `[B,h,H,W,d]`；区域成员 `[B,h,R,P,d]`；基础分配 `[B,R,2,P]`；原型 K `[B,h,M,d+1]`、V `[B,h,M,d]`；查询 `[B,h,Nq,d+1]`；attention `[B,h,Nq,M]`。当多头或动态分配时支持 head 轴，保持 K/V 同一组分配。避免全验证集保存全量注意力矩阵，使用在线统计；只对固定小样本保存可视化所需原始张量。

GT 映射：在各尺度以 area pooling 得到变化占比；保留连续标签并分别统计纯背景、纯变化、混合格点。定义像素级判别时可用预先约定的多数标签（>0.5），同时对小目标/混合区域用软标签比例或任何变化占比作单独分析，不因下采样消失而忽略小目标。主输出评价始终用原图标签和 prob>0.5。

## 2.4 诊断实验组

### S7-A：半径与任务语义

计算每级 Q、K 成员和 V 成员的半径分布，按 GT 背景/变化、TP/FP/FN/TN、目标大小、边界/内部及 guide 置信度分组。报告图级中位数、分位数、CV、ROC-AUC、AP、低 FPR 召回及有效图数。FP/FN 分组要用同一 checkpoint 的主输出映射，不用事后人为选择阈值。

重点观察 FN 是否被较低半径系统性覆盖，FP 是否集中在高半径。不能仅凭真实变化平均半径较大就认定 OEM 有益。

### S7-B：半径是否提供额外信息

在 train 拟合轻量固定维度 logistic probe，在独立 val 评价（相同拟合/评价样本、标准化只从 train 获得）：

| probe | 输入 |
| --- | --- |
| P | guide logit 或概率 |
| R | 半径 ρ |
| N | 原始投影范数（与 R 单调对应的必要对照） |
| P+R | guide logit + 半径 |
| P+N | guide logit + 欧氏范数（同容量） |
| Dir | 单位方向向量 |
| Dir+R | 方向与半径联合 |

R 与 N 的原始单标量 ROC-AUC 排序理论应相同；probe 非线性参数化可能导致联合拟合差异，故不能将 P+R 与 P+N 的微小差异直接称为曲率优势。重点看 ΔAP、ΔAUC、低 FPR 召回与置信区间；补 guide 置信度分层后的半径增量信息。

### S7-C：LN、投影、池化的逐阶段归因

分别测 LN 前原始特征范数、LN 后范数、qk 投影谱与方向分布、逐像素 K 半径、压缩 K 半径。对相同 D_s 做幅度缩放（正标量）、空间位置内方向固定的受控诊断；观察 LN 是否抹除幅度、学习后 affine 是否改变统计关系。保持真实模型原计算不动，合成干预只用于诊断。

每个区域分别记录：加权成员半径、CV_Kmember、CV_Vmember、加权方向合成长度 A、ESS、重心半径与时间坐标收缩、方向合成前后分布、变化比例。按类、尺度、单图汇总；不以 Q 的半径代替 K 成员半径。

### S7-D：OEM 冻结权重干预

只在真实特征上替换聚合权重，不训练。使用 K 半径统一构建 K/V 权重：`w_oem ∝ w * K_time^alpha`，α=0、0.5、1、2；第一轮主要对照0和1，其他用于敏感性诊断，不按 test 选指数。保留原始 support 与 occupancy 作为纯池化干预，另做联动 occupancy 敏感性（明确区分）。报告权重分布变化、ESS、真实变化成员贡献、K/V 失真和 S9 的 soft attention 输出差异；若变化概率和半径冲突，分开统计高半径 FP。

### S7-E：support_head 与实际残差贡献

记录 support_head 权重、bias、输出方差、clip 比例、实际 `log(support)` 幅度与距离 logits、scale_bias 的相对 RMS。confidence 的零初始化可能经 abs(0) 与 clamp 导致梯度为0，检查其参数是否变化及实际任务梯度（用独立 train 小 batch，不执行 optimizer.step，保持其他状态不变）。区分历史 class_support 与 ManifoldContext 实际 prior。用冻结模型分别执行 support→1、原 prior、固定区域 prior；比较真实软注意力及预测。不要重复已失败的逐像素 prior 正式训练；只有新增证据支持才考虑。

## 2.5 验收与决策

交付半径语义图、真实 CV 表、池内方向—收缩散点图、probe 配对增益表、OEM 干预结果。若半径相对 guide 无稳定补充信息，或 OEM 主要提高 FP 权重而不改善 attention/预测，结束 OEM 优先路线。若存在少数类/特定尺度稳定的半径增益，保留小规模分层研究；不要将其推广到四库。若原型方向抵消明显且伴随任务错误，进入 S8。

---

# 3. S8：原型压缩信息损失（核心机制实验）

## 3.1 目标与假设

当前固定空间网格内每类一个质心，可能混合多个方向或语义模式。检验损失来自径向收缩、类内多模态、变化引导错误、空间硬划分、还是过少原型。分别验证几何表达与分配机制，不把两者绑定。

## 3.2 数据构造

使用两类数据：受控合成特征，以及 S7 导出的真实 K/V/p/GT。合成特征统一 d=32（另作64维敏感性）、四尺度分辨率与真实配置一致，原型预算和成员分布参考 S7；不要直接把历史 q_cv 当作 K 成员 CV。每个场景同时生成 K、V、变化引导 p 与标签，仅标签用于评价。

建议分布：在背景与变化类别各设若干单位方向中心，按指定夹角和角噪声生成 u_i，再设置半径 ρ_i，令 `z_i=sinh(ρ_i)*u_i`，Lift 为合法双曲点。V 使用与 K 相关但不完全相同的方向/内容（同位置一一对应），并设置与任务相关的信号和独立噪声。对 p 用类别条件 logit 加噪得到，设置校准良好、漏检、伪变化三种情况；oracle p=GT 仅为参考。

| 场景 | 变量 | 重点观察 |
| --- | --- | --- |
| 单模态 | 同类方向集中、低噪声 | 简单池化是否已足够 |
| 双/多模态 | 2–4 个变化方向；分离角从小到大 | 单质心能否覆盖不同变化模式 |
| 稀疏小目标 | 变化占比1%、3%、5%、10%；连通/离散 | 少数类信号是否被稀释 |
| 异常点/伪变化 | 背景中少量高半径或高 guide 点 | OEM/几何分配是否放大噪声 |
| 相反方向 | 等/不等半径、近180° | 径向加权能否消除方向抵消 |
| 空间跨格/混合 | 同目标跨网格、网格内不同对象 | 固定网格是否造成重复或混合 |

生成场景时独立控制方向分离、半径、空间布局和 p 误差；不构造一个天然有利双曲的唯一分布。先做少量单因素，再做有依据的关键交互，不必穷举全部笛卡尔积。每个条件建议至少20个独立场景种子，所有方法共用同一输入。可先10个种子验证流程，再扩展。合成开发/评价种子分开。

## 3.3 对照矩阵（严格等预算）

| ID | 分配 | K/V 聚合 | 用途 |
| --- | --- | --- | --- |
| FIX-E | 固定网格+p/1−p | 欧氏空间坐标均值 | 基线 |
| FIX-H | 同上 | Lorentz 重心 | 当前几何基线 |
| OEM-H | 同上+K径向因子 | Lorentz 重心 | 径向加权 |
| GEO-E | 欧氏距离类内软分配 | 欧氏均值 | 自适应分配基线 |
| GEO-H | Lorentz 代价类内软分配 | Lorentz 重心 | 流形分配候选 |
| GEO-E/H cross | 分配与聚合几何交叉替换 | 另一种几何 | 必要时分离分配/聚合贡献 |
| ADA-E | 欧氏失真驱动空间划分 | 欧氏均值 | S11 预研 |
| ADA-H | Lorentz 失真驱动空间划分 | Lorentz 重心 | S11 预研 |
| ORACLE | GT 条件分配、相同预算 | 指定聚合 | 仅估计分配误差影响 |

第一轮只执行 FIX-E/H、OEM-H、GEO-E/H；ADA 在 S11 实现。保持检索几何、V readout 不变的压缩单因素对照优先；完整欧氏管线另列。固定预算先用每尺度8个、总32；重复 FLAT 的224做敏感性。若固定网格与自适应方法存在不同候选初始化，另设相同初始化对照。

类内软分配最小版本：每尺度每类4个中心，由同一组初始网格质心生成。欧氏代价用 `||z_i-c_j||²`；双曲代价可用 `2(-<x_i,c_j>_L-1)`，此代价与 Lorentz 重心闭式更新一致。对每个 Token 的类内中心 softmax，然后乘 p 或1−p，得到分配 `a_ij`，对每个中心归一化并用同一权重构建 K、V 和 occupancy。一轮分配+重心更新，避免全 N² 矩阵和迭代聚类。双曲代价与平方测地距离不完全相同；温度先用共同开发集匹配典型距离/分配熵，不让某臂因为数值尺度不同而占优。若进一步比较平方测地距离，需明确其严格均值应为 Fréchet 均值。

## 3.4 评价指标：必须同时包含几何与任务内容

1. **压缩失真**：同一组原始 Token 和对应重建原型，分别报告公共欧氏重建误差与公共平方测地误差；所有方法使用同一评价度量。还可报告各自优化目标，但不能用不同几何下的数值直接比较优劣。soft assignment 可报告期望代价以及由分配权重重构的代价。
2. **类别条件失真**：用 GT 在评价时分别计算真实变化与背景的失真，按类归一化，另报小目标、边界和混合区域。不能只报像素总平均让背景占比掩盖变化损失。
3. **原型纯度/污染率**：变化原型纯度 `sum(a_ij*y_i)/sum(a_ij)`；背景原型将 y 换成1−y。区分由 guide 预测的类与 GT 真实类。对每个原型权重质量、空原型数、ESS 一起报告，避免只保留少数点的虚假高纯度。
4. **变化模态覆盖**：合成数据有真实 mode ID，记录每种 mode 被至少一个合适原型覆盖的比例；真实数据使用目标连通域及方向聚类作为辅助代理，不宣称具有语义真值。
5. **方向保真**：原始/重构单位方向的余弦相似度、加权合成长度、原型间距离分布、重复原型比例（阈值由开发集固定）；近零向量单列。
6. **任务保真**：同等 probe 或相同冻结下游 soft attention 的 AUC、AP、低 FPR 召回；S9 继续验证实际输出与预测变化。
7. **计算开销**：原型构建时间、显存、token 数、候选距离计算量；不因零参数而声称零延迟。

## 3.5 决策规则

若固定网格的主要损失只出现在 guide 错误，且 oracle 分配能够大幅恢复，而几何分配仍无效，优先研究差分证据/guide；若类内多模态、方向抵消和区域预算失配是主要因素，进入 S11；若在保持相同分配后，欧氏/双曲重心差距仍小，则不把聚合公式当作创新。若自适应欧氏与自适应双曲同样有效，结论应为分配改进有效而非双曲有效。

---

# 4. S9：完整软注意力保真度及因果链实验

## 4.1 目标

验证压缩失真是否真正经过 `attention → aggregate → readout → gamma residual → decoder` 影响预测。替代原 S5 仅用 top-1 翻转率作为收益上限的错误判断。

## 4.2 建立全量 K/V 参考（仅离线）

从 S7 的相同冻结权重和同一输入获取四尺度逐像素 Q/K/V 与 p。全部尺度共5440个原始位置，Q 取真实启用尺度（320或5440）；按 query chunk 计算距离和 softmax，避免构造巨大全 batch 矩阵。FP32、固定精度，先 batch=1、小样本；使用稳定 logsumexp 或逐块流式 softmax 归约，先与小矩阵直接实现对照。

全量参考有两个明确版本，不能混为一谈：

- **R0 无类拆分参考**：每个像素一个 K/V，使用相同 per-scale 温度、尺度 bias；support 与 occupancy 采用明确的像素级定义。原型类别几何辅助 logit 在此版本不适用。用于观察未经压缩的上下文，但和实际类别条件 HRA 并非同一目标。
- **R1 类条件质量匹配参考**：每个位置的相同 K/V 按 p 和1−p 展开成两个概念成员（或等价地用两类 log mass 计算，不必复制物理 tensor）；以未归一化 membership mass 作为 measure。压缩后以相同质量约定使用原型总权重 `m_j`。对每个尺度统一以该尺度总质量归一化并保留尺度 bias，确保 full/compact 的区别主要是代表点近似而不是原型数量带来的先验变化。

R1 用于压缩保真度主比较。对同一源尺度 s，某原型质量为 m_j，则其质量偏置可写 `log(m_j/sum_s m)`。如果沿用原函数 `source_bias` 内置 `−log M_s`，就应把该项替换为上述质量项或作等价补偿，不能重复归一化。对 full 参考使用同样的基准测度。对于无有效质量的槽，使用明确 mask/回退规则；防止全 mask 导致 NaN。R1 的质量 prior 不等于当前 learned support，需另设忠实真实运行的对照。

**关键分离：**

- R-faithful：原模型原有 learned support、occupancy、scale_bias 和 attention，作为实际运行基线。更改原型分配时使用真实规则重构该 region 的 support 和 occupancy（详见 S11），或者先冻结其影响做纯 K/V 干预。
- R-matched：统一质量测度的 full/compact 比较，用于研究近似误差。两套结果分别报告。全量注意力并非精度 oracle，也不必优于压缩模型。

## 4.3 原型预算与对照

| 总原型数 | 各尺度配额示例 | 说明 |
| --- | --- | --- |
| 224 | 128/32/32/32 | 当前 FLAT |
| 128 | 32/32/32/32 | 各尺度4×4双类 |
| 64 | 16/16/16/16 | 每尺度8个区域，需要矩形网格或层次区域实现 |
| 32 | 8/8/8/8 | 当前 COMPACT |
| 16 | 4/4/4/4 | 每尺度两个区域，需要矩形分割实现 |

当前 `grid_sizes` 只接受每尺度单个方形 grid，不能直接设置得到64或16。若暂不实现统一矩形/层次划分工具，先执行224/128/32；64/16 延后，不声称已覆盖。主实验严格保持同一每尺度配额，跨尺度动态预算为后续单独变量。

比较 FIX-E/H、OEM、S8 筛选出的 GEO/ADA；保持 Q 来源、检索尺度、τ、readout、V 聚合相同。距离几何消融用同一 K/V 和同一 bias；先原温度比较，再用 train 开发数据做固定、无标签或有明确监督的温度匹配，防止把 logit 尺度误当作几何优势。

## 4.4 逐层因果干预

同一输入、同一权重逐项替换：

| 干预臂 | 改动 | 保持不变 |
| --- | --- | --- |
| BASE | 不变 | 所有项 |
| K-only | 更换 K 原型 | V、occupancy、support、τ、readout |
| V-only | 更换 V 原型 | K、attention 权重、其他项 |
| KV | 共享新分配后更换 K/V | 其他项 |
| KV+meta | 同步更新 occupancy 和 support（真实机制） | Q、尺度 bias规则、τ、readout |
| DIST-E/H | 同一 Q/K 的欧氏/双曲评分 | V、bias、读出 |
| AGG-E/H | 同一 attention/V，改值聚合 | Q/K/attention |
| NO-CTX | context 残差置0（不删除局部残差） | 骨干/TAR/DCR及其他支路 |

K-only、V-only 只在原型索引和槽意义可对齐时适用；对动态划分无自然对应的情况，要先在相同区域/分配条件下比较或记录对齐规则，不做错误槽位拼接。这些干预不是正式重训消融，冻结模型可能与新表示不匹配，因此负面结果也不是最终能力上限。

## 4.5 评价指标与图表

- 距离/logit：原型集合相同时计算排序相关、top-1/top-k、logit 差异；不同数量原型不能直接逐元素比较。对不同原型集合将 attention 按归属映射回原始 token 空间（或按相同区域/类别/尺度聚合），再计算 KL/JS、类别质量分布与尺度质量分布。
- soft attention：熵、有效原型数 `exp(H)` 或 `1/sum(a²)`，注明定义；跨预算比较归一化熵/归一化有效数量。记录真正用于读取的概率，不用仅距离排序代替。
- 聚合输出：相对 L2 误差 `||O_comp−O_full||/(||O_full||+eps)`、余弦相似度、绝对 RMS、需要时公共流形距离；参考接近0时额外报告绝对误差，避免比值爆炸。
- 读出：retrieved_occupancy、retrieved、discrepancy、gate、level、update 和 gamma 后 context residual；报告 `RMS(context residual)/RMS(T_s)` 及空间变化。gamma 小不是自动判定失活，结合实际输出和梯度。
- 预测：同一 val 样本上的 logit/prob 变化、阈值0.5下像素翻转及正确/错误方向、F1/IoU/Recall/Precision；同时按边界、内部、小目标及困难类型分层。全图以累积混淆矩阵为主，配对逐图结果作诊断。不要把 soft attention 保真度直接等同于精度。
- 效率：同硬件、batch、输入、精度、warmup和同步方法；单模块压缩耗时与整网耗时分开，区分离线 reference 与部署方法。

## 4.6 决策

若原型几何失真明显，但 readout、残差和预测几乎不变，则几何保真不是当前任务瓶颈，检查残差门控及检索本身贡献；不要为降低抽象失真继续加模块。若224→32导致变化区域输出严重偏移且明显增加漏检，才认定紧凑预算存在任务损失。若同预算自适应分配改善小目标/多模态保真并传播至预测，则 S11 值得推进。

---
# 5. S10：双曲几何适用条件与任务语义解耦

## 5.1 目标

现有仿真说明直接 Lift 不产生新信息，但不意味着非线性距离、重心和分配没有表达价值。本实验回答：在什么特征分布、监督关系和压缩条件下，双曲几何能够提供欧氏空间同预算模型无法获得的有效收益？该条件在真实 CASA-CD 中出现多少？

## 5.2 正交构造径向、方向、语义三个因素

统一特征维度 d、原型预算、变化面积、信号噪声、分配器、查询数及评价数据。生成单位方向 u、半径 ρ 以及标签 y，令 `z=sinh(ρ)*u`。该方法精确控制半径；欧氏组使用相同 z，不额外提供标签。另设范数匹配或单位方向欧氏组，检查径向大小与坐标表达的影响。

| 场景 | 变化与半径关系 | 方向结构 | 作用 |
| --- | --- | --- | --- |
| A | 正相关：真实变化更远 | 方向可分 | OEM 的有利条件 |
| B | 负相关：真实变化更近 | 方向可分 | 检验盲目向外加权风险 |
| C | 独立：两类半径分布相同 | 方向可分 | 隔离径向贡献 |
| D | 真实变化与伪变化均处于外围 | 高半径背景与变化方向重叠程度可控 | 检验特异性和 FP |
| E | 所有成员等半径 | 方向不同 | 验证最近邻等价与软注意力差异 |
| F | 变化/背景各有多种模态 | 类内角度分散 | 验证自适应原型价值 |
| G | 真正嵌套的粗细语义关系 | 方向相似性随层级变化，半径与深度相关 | 检验层次结构条件 |
| H | 非树型平坦结构/同类跨尺度一致 | 不设置径向深度 | G 的必要反事实 |

A–F 为主要实验，G/H 仅在真实 S7 发现合理层级线索时深入；不为了证明双曲有效，强行把二值变化标签解释为树结构。树型生成时应从同一抽象树构造欧氏与双曲表示，比较相同维度、相同优化预算的应力及任务效果，避免给双曲组直接输入深度标签而欧氏组没有。

参数扫描建议（最终值依据 S7 开发样本调整并在评价前冻结）：变化比例1%、3%、5%、10%、20%；半径中位数0.3、0.5、1.0；成员半径 CV 0、0.05、0.15、0.30、0.50；类内方向中心夹角30°、60°、90°、150°；弱/强信号与噪声比逐级变化；guide 误检/漏检率由低到高。先以真实分布附近的范围为主，再用极端值说明机制边界。每个扫描固定基础随机 realization，只改变目标因子；同时用独立场景重复以估计不确定性。切忌每个曲率或 CV 点都重新生成无关特征，造成曲线变化来源不清。

## 5.3 公平的几何与表示对照

建议两层实验：

**第一层：固定表示、固定分配，只换距离或聚合。** 对同一 z 使用 E-squared、H-geodesic-squared、H-Lorentz-cost；固定 K/V 以及其他 readout 时，只改距离。增加 E-cosine 与欧氏径向 bias 对照；若 H 的优势被简单的范数、角度分离或尺度偏置复现，应承认没有双曲独占贡献。相同的正温度缩放不能改变无偏置硬排序，但软注意力、类别 logsumexp 及 V 聚合可能变化。必要时对欧氏/双曲匹配 logit 方差或开发集最优温度；记录固定温度和校准后两种结果。

**第二层：允许表示随任务学习。** 在独立合成开发集训练相同容量的轻量投影与预测头，分别使用欧氏和 Lorentz 几何；控制参数量、初始化策略、训练步数、数据、优化器及读出容量，比较新场景泛化。冻结表示负面结果不能排除共同学习后的可能性。曲率扫描仅作为固定表示敏感性或受控单因素训练，不同时引入可学习曲率、温度和额外特征层。

| 因子 | 主要水平 |
| --- | --- |
| 表示 | 原始 z / 单位方向 / 方向+范数（显式） |
| 原型分配 | FIX / GEO（S8） |
| 聚合 | 欧氏 / Lorentz / OEM（仅 A、B、D 有必要重点测） |
| 检索 | 欧氏平方距离 / 双曲平方测地距离 / 欧氏余弦 |
| 先验 | 关闭 / 同一 support / 欧氏显式半径 bias |

先做固定表示的关键配对，再做小规模可学习验证；不穷举所有因子组合。关键比较为 H-FIX vs E-FIX、H-ADA vs E-ADA，以及 `(H-ADA−H-FIX)−(E-ADA−E-FIX)`，分别隔离几何贡献、分配贡献及交互效应。

## 5.4 从合成条件映射至真实特征

使用 S7 真实统计构建每图、每尺度的描述向量：CV_Kmember、CV_Kproto、变化/背景径向 AUC、guide 误差、方向合成长度、类内离散度、近邻夹角、变化面积、跨格目标比例。对实际样本按预先定义的分层规则判断其更接近 A–H 中哪些机制条件，而非强行单一归类。

在真实 val 上对每层分布检验 S10 的预测是否正确：例如合成中只有径向与类别正相关的场景有 OEM 收益，则真实样本的 OEM 改善是否集中于该分层；若合成中多模态时自适应分配有效，则真实高离散区域是否有更大失真/检索改善。优先关注条件匹配与效应方向一致性，而不是把人工仿真准确率当作真实 F1 预测器。

## 5.5 交付与判定

交付几何胜负条件热图、按径向/方向关系分层的配对效应表、真实样本分布与条件匹配表。只有当双曲组在真实常见分布中对同等欧氏组出现可重复优势，且欧氏范数/尺度校准对照无法解释收益，才保留“几何独立贡献”假设。若优势仅存在远离当前真实分布的极端径向条件，不为追求双曲增益而强行扩大半径。若欧氏自适应池化同样有效，则研究贡献定位应是任务自适应压缩，而非非欧几何本身。

---

# 6. S11：基于流形失真的自适应层次池化（优先候选）

## 6.1 前置条件与设计目标

当 S8 证明固定网格的主要损失来自类内多模态、方向冲突、区域预算失配，并且 S9 表明损失能影响变化预测时，执行 S11。目标不是恢复原型半径，而是在固定原型预算下，用更合适的空间粒度表示变化相关特征。

暂定机制名称 CDMP（Change-aware Dispersion-adaptive Manifold Pooling），只是项目内部候选名，不宣称为已发表或全网首创。核心机制：**变化条件权重 + Lorentz 闭式失真 + 自适应空间分配**。第一版不加 OEM、不加新 loss、不加可学习曲率、不堆卷积。

## 6.2 数学依据：闭式流形压缩代价

曲率 −1 下，Lorentz 内积定义为 `<x,y>_L=−x0*y0+xsp·ysp`。使用非负权重 u_i（无需预先归一化），定义区域统计量：

\[
S=\sum_i u_i x_i,\qquad M=\sum_i u_i,\qquad a=\sqrt{-\langle S,S\rangle_L}.
\]

取 Lorentz 代价 `ell(x,c)=2(-<x,c>_L−1)=2(cosh(d_H(x,c))−1)`。在 M>0 时，最优中心为 `c=S/a`，总代价为

\[
\boxed{J_H=2(a-M)}.
\]

推导：对于固定权重，`sum_i u_i ell(x_i,c)=2(-<S,c>_L-M)`，由 Lorentz 反向 Cauchy–Schwarz 不等式，最小值在 c=S/a 处取得。它不是严格平方测地距离，但在小距离下与之近似，并且与当前重心形式严格匹配。无需逐像素 acosh 或 N×N 距离矩阵。

欧氏对照使用同样的权重和区域划分候选：

\[
J_E=\sum_i u_i\|z_i\|^2-\frac{\|\sum_i u_i z_i\|^2}{M}.
\]

两种代价各自优化，结果用 S8 的公共评价度量比较。不得直接比较 J_H 与 J_E 的绝对大小来宣布几何优劣。

## 6.3 分层统计量与区域划分

每尺度保持变化/背景成对原型。对于一个候选矩形区域 R：

- 变化权重 `u+=p`，背景权重 `u−=1−p`；原始 K Lorentz 点用于决定划分，V 不独立聚类。
- 分别保存 `S_K+/-`、`S_V+/-`、`M+/-`，以及为欧氏对照所需的平方范数和、用于 occupancy 的源特征加权和、用于真实 support 的预测 head 区域均值统计。
- 对父子区域使用未归一化统计量相加；不能直接对已归一化子原型再取平均，因为会丢失质量和方向相关性。
- 初版使用二叉矩形树或预定义候选二叉切分（水平/垂直中分，优先最长边，平局统一规则）。二分每次增加一个区域即增加两个原型，容易保持每尺度4个区域/8个原型；四叉树单次增加3个区域，不适合任意预算，除非采用明确的预算约束。保持 2×2 基线与候选树能覆盖同样规则网格。
- 最小叶区尺寸、最大深度、可切分方向由特征分辨率预先定义；例如64/32级最小边长4，16/8级最小边长2（只是初始设计值，在开发阶段确认，不在 test 选择）。

为避免背景面积独占预算，采用类条件归一化区域代价：

\[
J(R)=\frac{J^+(R)}{M^+_{s}+\epsilon}+\frac{J^-(R)}{M^-_{s}+\epsilon}.
\]

这里 M_s 为同图同尺度的全局类别质量，而不是区域内的质量。该定义对所有区域可加；拆分收益为 `Delta=J(parent)−J(left)−J(right)`。当某类质量近零时，固定类缺失的 mask/回退规则，避免少量假阳性获得无限相对权重。首轮使用预先规定的全尺度质量下限或置信权重；额外比较不做类平衡版本，仅当证据显示背景压制是瓶颈时才保留平衡机制。不能用 GT 质量决定实际划分。

## 6.4 算法 V1：固定预算贪心二分

```python
# 概念伪代码：单图、单尺度；工程实现需 batch 化
leaves = [root]
while len(leaves) < n_regions:
    candidates = all_valid_binary_splits(leaves)
    # 同一候选集合用于欧氏与双曲两组
    best = argmax([J(parent)-J(left)-J(right)
                   for parent, left, right in candidates])
    replace_parent_with_two_children(leaves, best)
leaves = sort_by_spatial_order(leaves)
for region in leaves:
    for cls in [CHANGE, BACKGROUND]:
        K = lorentz_normalize(region.S_K[cls])
        V = lorentz_normalize(region.S_V[cls])[1:]
        meta = build_aligned_metadata(region, cls)
        emit(K, V, meta)
```

- 选择索引离散，不对 argmax 反传；被选中的统计量与原型聚合应保留梯度。训练时记录选区稳定性、切分频率与真实任务梯度。若使用真实训练，不得声称选择过程可微。
- 固定总预算，不因某图空背景/纯变化而改变张量形状。空类槽采用同一预定义回退或 mask，并与对照一致。
- 基线为每尺度4个区域、每区域2个类原型，共32；可在224预算做对照。224 下各尺度区域数为64/16/16/16，二叉树可达到配额，但需检查最小尺寸及有效候选数。
- 候选选择不追求无条件全局最优。贪心适合快速预研；在小候选树上使用动态规划求固定叶数最小失真作为诊断上限：`DP(node,b)=min_{bL+bR=b, split} (DP(left,bL)+DP(right,bR))`，`DP(node,1)=J(node)`。仅在贪心损失明显时考虑优化，不默认把 DP 引入部署。

## 6.5 工程实现与接入细节

建议独立压缩函数接口，初版先离线，不改当前训练入口：

```python
compress(keys, values, source, guide_prob, support_map,
         budget_per_scale, mode) -> (key_proto, value_proto,
                                     prototype_content, support,
                                     occupancy, region_meta)
```

数据与当前 `HyperbolicContext.forward` 对齐：

- 每尺度输出 `[B,h,2R,d+1]` K、`[B,h,2R,d]` V，原型按 `[变化,背景]` 成对排列，保留 `scale_id/region_id/class_id`；四级 concat 顺序一致。首版一头为主，若扩展多头，应明确区域划分在各头间是否共享，不能无声改变 occupancy/support 形状。
- `prototype_content` 仍由原始 source 按同一类分配加权求和，再由原 guide 生成 `prototype_occupancy`。注意当前 occupancy 是 guide 对池化内容的预测，并非直接等于类标签。新旧定义应保持一致。
- 对当前 learned support：用同一个 `support_head(source)` 输出在所选矩形区域计算两通道均值，confidence 时按原公式变换；如果改用类内权重质量，那是额外 prior 改动，必须单独消融。禁止用 GT 生成 support。
- `source_bias` 继续使用各尺度原型数；固定每尺度预算时保持原偏置不变。跨尺度预算重新分配是后续独立研究，不在第一版混入。
- `geometric_change_logit()` 依赖双类交替索引；首版区域成对正是为了兼容。若后续允许变化/背景独立数量，应显式 class_ids 与 masked logsumexp，并验证分类几何辅助损失及原型顺序一致性。
- 可通过分块求和池化、前缀和或固定二叉候选树构造统计量。GPU 上避免每图 Python 循环、大量 `item()`、CPU/GPU 同步、反复 unfold、大 N² 距离矩阵；尽量批量计算候选代价、固定槽位和掩码。只有实测确实更快时才采用前缀和；不能因渐近复杂度低就宣布延迟低。
- Lorentz 范数 `t²−||s||²` 在 FP32 可能有消减误差；保持现有稳定 Lift/归一化约定，对极小质量及无效点单列；使用 FP64 做离线对照，clamp 事件必须记录。

## 6.6 消融矩阵与候选筛选

| ID | 区域机制 | 聚合几何 | 用途 |
| --- | --- | --- | --- |
| FIX-E | 规则区域 | 欧氏 | 基础对照 |
| FIX-H | 规则区域 | Lorentz | 当前压缩基线 |
| ADA-E | 欧氏失真二分 | 欧氏 | 自适应非几何对照 |
| ADA-H | Lorentz 失真二分 | Lorentz | 主候选 |
| ADA-E→H | 欧氏失真划分 | Lorentz | 如需分离划分与聚合 |
| ADA-H→E | Lorentz 失真划分 | 欧氏 | 同上 |
| RANDOM-SPLIT | 同候选树、随机合法二分 | 与主对照一致 | 排除仅改变区域形状的收益 |
| AREA/GUIDE-SPLIT | 按区域变化质量或不确定性二分 | 与主对照一致 | 排除普通变化自适应已足够 |

首先离线在 S8/S9 的共同样本上完成前四臂；仅在发现增益后增加随机/guide 划分等关键对照。可接受的成功证据：同预算下真实变化失真下降；小目标/混合区信息保留改善；改善传播到 soft attention、实际残差与 val F1/Recall，且 FP 未恶化到抵消收益；真实部署成本满足极轻量要求。若仅 J_H 下降但公共误差或任务预测不改善，不能认定成功。

第一版固定每尺度配额，后续若有必要才研究类间/尺度间预算动态分配。不要把“动态数量、径向加权、卷积、最优传输”同时叠加。

---

# 7. S12：变化感知流形卷积压缩（条件候选）

## 7.1 启动条件

如果 S8/S9 发现错误主要来自局部空间结构不足，例如同一区域内建筑边界、细长道路、相邻变化模式需要不同空间位置权重，而单纯几何分配或层次区域划分无法恢复，才优先研究 S12。它与 S11 解决不同问题：S11 决定哪些区域分到多少原型，S12 决定窗口内如何利用空间关系形成特征。

流形卷积不是一个唯一算子。必须区分流形值图像（规则网格上的双曲特征）与流形定义域图卷积（曲面/图上的采样）。CASA-CD 需要前者，不直接移植三维曲面或大规模图聚类。

## 7.2 第一条路线：可学习的正权重 Lorentz 池化（轻量局部结构对照）

在规则窗口 R 内引入位置相关的可学习非负权重 `a_delta=softmax(theta)_delta`（也可用可分离行列权重减少参数）。按变化条件构建 `u_i^+=p_i*a_delta`、`u_i^-=(1-p_i)*a_delta`，使用同一 u 聚合 K/V 与内容。固定区域、固定双类输出。

优点：保持 Lorentz 归一化重心，可学习窗口相对位置，不新增通道混合；若 `theta=0`，位置权重均匀，可退化为当前池化（数学上，非退化权重；需验证与源码 clamp/空类行为一致）。此方法属于流形加权均值卷积/核池化，而非能任意使用负权重的标准卷积。

欧氏严格对照使用完全相同 theta、p、窗口、输出维数，只把重心换成欧氏加权均值。由于固定位置核本身不能跨格自适应，若 S8 指向硬划分问题，不建议把该机制当作主创新。

## 7.3 第二条路线：Lorentz 步长卷积（HCNN 思想对照）

参考 ICLR 2024 的 Fully Hyperbolic Convolutional Neural Networks for Computer Vision：对窗口中的双曲点进行流形拼接 HCat，再进行 Lorentz 全连接变换 LFC，形成一个输出点。该方向包含可训练的通道和位置变换，表达能力比正权重质心更强，但可能增加参数和计算。

工程上优先查阅官方实现后构建最小卷积算子，严格区分完整 HCNN 算子与项目简化版。简化版可在空间坐标拼接后作共享线性变换并 Lift；它是有效的流形到流形映射，但不能仅因为最后 Lift 就宣称复现完整 HCNN 或具有一般 Lorentz 等变性。

固定网格下，无重叠 kernel=stride=s 对应空间下采样率约1/s²。各尺度选择实际能输出所需区域数的核与步长：COMPACT 输出2×2区域时，64/32/16/8 对应32/16/8/4大小窗口；直接大核 HCat+LFC 可能非常昂贵，先用小核级联步长或可分离低秩实现，并与相同架构欧氏卷积比较。FLAT 按8/4/4/4区域设置。必须保留每区域变化/背景两个原型或明确使用与基线等数量、等标签语义的两槽方案。

推荐的最小设计：共享一个局部特征变换得到每像素候选表示，再用同一变化条件分配构建两个原型。这样能够隔离局部结构增强与几何池化。但如果只是普通 Conv 后 Lift，则准确称为欧氏局部卷积+流形池化，不能称流形原生卷积。若使用真正 Lorentz 步长卷积生成 K/V，应保持共享的分配/位置对应及独立的 K、V 内容投影，避免两个独立卷积学习到无法对应的槽。复杂两分支版本留待初版通过后考虑。

## 7.4 第三条路线：测地双边池化（无需新可学习卷积）

使用当前每区域的初始类质心 c_j 作为参考中心，在同一窗口中融合原权重与几何相似度：

\[
u_{ij}=g_i^{\pm}\exp(-\|s_i-s_j\|^2/(2\sigma_s^2))\exp(-\ell_H(x_i,c_j)/(2\sigma_h^2)).
\]

其中 g^+=p、g^−=1−p；空间核与几何核的尺度用独立开发集固定，或先分别关闭验证单因素。只重加权一次，再更新 Lorentz K/V 重心。该方法本质是空间与流形距离联合的核池化，并非原版 HKConv。初始质心若被多模态严重污染，可能错误抑制少数变化，因此需与 S11 比较，不默认更优。

## 7.5 实验矩阵

| ID | 算子 | 关键控制 |
| --- | --- | --- |
| Pool-E/H | 固定欧氏/Lorentz 池化 | 相同 p 与预算 |
| WPool-E/H | 可学习空间核均值池化 | 相同位置核参数、初始化 |
| Tangent-Conv | Log→普通卷积→Exp | 明确切空间对照，不作为原生几何创新 |
| Conv-E | 欧氏局部/步长卷积 | 与 Conv-H 同 kernel、stride、通道、容量 |
| Conv-H | 参考 HCNN 的流形值卷积 | 与 Conv-E 同输出 token 形状和训练数据 |
| Bilateral-E/H | 欧氏/流形距离双边重加权 | 相同空间核、guide、更新次数 |

不要求一次全部运行。首先在可控合成数据上对 WPool-E/H 或 Bilateral-E/H 与固定池化比较；只有局部信息改善明确时实现完整 Conv-E/H。严格匹配参数量或同时报告参数不等的幅度；计算量、显存、延迟差必须单列。不能用随机初始化卷积的零样本表现否定可学习机制。可学习算子应在独立合成 train 场景拟合（如公共任务预测 loss，或明确相同的全量上下文参考重建目标），在独立 val 场景评价，训练步数、优化器、初始化分布及监督一致。辅助重建目标只用于仿真机制验证，不默认加入正式 CASA-CD loss。

重点观察边界、细长目标、小目标、配准偏差和相邻不同变化类型；输出公共失真、注意力保真度、任务指标和计算成本。如果 Conv-H 的效果不超过 Conv-E，或者改善完全来自更大的局部感受野/参数量，就不能宣称双曲卷积具有独立贡献。

参考来源：

- HCNN, ICLR 2024：[论文](https://arxiv.org/abs/2303.15919)，[官方代码](https://github.com/kschwethelm/HyperbolicCV)。
- ManifoldNet, IEEE TPAMI：[DOI](https://doi.org/10.1109/TPAMI.2020.3003846)。
- Poincaré ResNet, ICCV 2023：[论文](https://openaccess.thecvf.com/content/ICCV2023/html/van_Spengler_Poincare_ResNet_ICCV_2023_paper.html)，[HyPLL](https://github.com/maxvanspengler/hyperbolic_learning_library)。
- HypRAG, ICML 2026：[论文](https://proceedings.mlr.press/v306/madhu26a.html)，[官方代码](https://github.com/Graph-and-Geometric-Learning/HypRAG)。

这些是前期调研中已经识别的相关参考；本执行文档不重新主张文献新颖性或最新性。若进入论文创新定稿，应对实际选中机制另行做现有工作及源码核查。

---

# 8. 通用实验规范、输出结构与决策门

## 8.1 建议的文件组织

保留现有 MATLAB 入口与历史结果。新真实特征和网络机制使用 PyTorch，合成几何实验可使用 MATLAB 或 PyTorch；若某阶段采用两种实现，先对小输入交叉验证，不要求维护两套完全重复代码。

```text
docs/simulation/
  hyperbolic/                         # 原始，不覆盖
  radius_semantics/                   # 原始，不覆盖
  hyperbolic_v2/                      # H1–H5 修正版
  radius_semantics_v2/                # S1–S6 修正版
  prototype_compression/              # S7–S12 说明、汇总、小型图表
    README.md
    CORRECTIONS.md
    S7_real_feature_diagnostics.md
    S8_compression_information_loss.md
    S9_soft_attention_fidelity.md
    S10_geometry_conditions.md
    S11_adaptive_manifold_pooling.md
    S12_manifold_convolution.md
    DECISION.md
    results/                          # 仅按项目 Git 规则保存轻量汇总

tools/simulation/                     # 建议路径，按仓库实际组织调整
  extract_hra_features.py
  diagnose_radius.py
  compare_compression.py
  compare_attention.py
  simulate_geometry.py
  adaptive_pooling.py
  manifold_conv.py
  run_diagnostics.py                  # 唯一新增诊断入口（不启动训练）
  tests/

outputs/CASA/<对应轮次>/analysis/simulation/
  S7/ ... S12/                        # 特征缓存、日志、逐样本结果、图、临时模型
```

如仓库已有更合适的工具目录或对应 run 属于 CASA-MinorGoal，则复用该轮 collector 和既定 outputs 路径，避免平行建立无用框架。上面的文件名是建议而非现有文件。禁止将原始影像、权重、凭据、活动训练 outputs、大型 MAT/NPZ 张量提交 Git。

## 8.2 实验记录字段

每个阶段记录：实验 ID、日期、源码版本/对应运行 manifest、checkpoint 标识、数据集、划分与固定样本列表、真实模块配置、seed、原型预算与各尺度配额、分配策略、距离/聚合类型、guide 和 support 定义、温度/曲率、精度、硬件及耗时、样本数和缺失原因。正式训练结果仍由项目 collector 读取 `train_log.txt` 最后一个完整 `=== TEST RESULTS ===` 到 `=== END TEST RESULTS ===` 区块，不将仿真 AUC、val 结果或 checkpoint 名称填入正式 TEST 表。

建议输出以下轻量表：

| 表 | 主要列 |
| --- | --- |
| corrections.csv | 实验、原值、修正值、差异、原因、旧结论状态 |
| radius_stats.csv | dataset/split/image/scale/head/role/class、count、mean、median、CV、ESS |
| compression_metrics.csv | sample、arm、budget、scale、class、public distortion、purity、coverage、runtime |
| attention_metrics.csv | sample、arm、budget、reference、JS、effective tokens、retrieval error、residual RMS、logit delta |
| task_metrics.csv | dataset、split、arm、seed、stratum、TP/FP/FN/TN、F1、IoU、Recall、Precision、OA、Kappa |
| decision_table.md | 假设、当前证据、反证、结论、下一步、是否需要训练授权 |

同时记录图像级有效样本数及样本配对关系。所有图表轴、单位、误差线含义明确；半径 ρ 与 Poincaré 坐标范数不混用。AUC 和 F1 的百分点统一为 100×差值，不使用“相对百分比”冒充 pp。

## 8.3 统计方法与验收规则

- 合成实验以独立场景为统计单位，真实影像以图像或可识别的源场景为单位；不将高度相关的像素当作独立重复。配对 bootstrap（建议2000次，固定随机种子）报告差异的95%置信区间；若采用配对 t 检验，说明独立性与样本量假设。单一场景的多个尺度、噪声条件不自动成为独立样本。
- 开发集用于选择配置与敏感性分析，独立评价集只验证事先确定的候选。真实 val 可用于设计；若反复查看 val，明确其非最终泛化证据，最终 test 只在模型方案与评价口径冻结后使用。
- 每个阶段预先指定主要指标，避免看完结果再选择有利指标。建议 S7 主指标为 guide+半径相对 guide 的 ΔAP；S8 为变化类公共压缩失真及小目标覆盖；S9 为变化区域聚合输出误差、正确/错误翻转和 val F1；S10 为配对几何效应；S11/S12 为同预算 val F1 与部署开销。其余指标用于解释原因。
- 不设脱离数据的通用“0.8pp 才有效”阈值。冻结干预的图级置信区间与正式重训的随机种子方差是不同误差来源。正式训练可先参考 Run10 已预设的 +0.59pp 增益门和 −0.36pp 简化门，但应在选定对应 trunk/协议后，用同轮配对重复及实际噪声重新确认，不跨轮机械套用。两个种子只作初步证据，正式可发表结论至少考虑3个配对种子和四库。
- 对优越性：希望配对增益方向一致，置信区间支持正效应，且关键困难分层改善。对等效/简化：使用事先设定的可接受下降界限，结合实际计算收益判断；未发现显著差异不等于已证明等效。
- 诊断实验的停止条件不是“所有指标都变好”，而是能够区分备选原因并决定下一步。若信号极弱、机制收益不传播到预测或同容量欧氏对照完全复现，则及时停止该方向。

## 8.4 数值、几何与部署检查

任何新压缩算子至少执行下列与改动直接相关的测试：

1. 形状：四尺度、完整启用 Q、每尺度原型配额、类别交替顺序、K/V 对齐、单图和多图 batch 独立性。
2. 数值：Lorentz 约束、距离非负、FP32/FP64 差异、有限输出和梯度、零输入、极小权重、p 接近0/1、全相同 Token、反方向 Token、极端半径与 clamp 比例。
3. 退化一致性：OEM α=0 对原池化、均匀空间核对固定池化、固定区域模式对当前 HRA、无变化的相同特征、不同预算的尺度偏置正确性。使用实际源码容差并区分数学等价与浮点舍入。
4. 任务一致性：时相交换前后输出差异、相同 A/B 输入响应、各类原型权重和预测变化。注意原网络不是必然严格时相对称，比较新模块相对于原基线的差异，不把原有误差归因新模块。
5. 梯度：真实小 batch 损失与任务梯度，分别记录 qk/v/guide/新池化参数及残差门控。gamma=0 时内部梯度受门控，不要求第一步所有参数非零；检查实际训练初期和已有 checkpoint 上的有效梯度。离散选择仅选中路径反传，记录是否造成长时间无效候选。
6. 部署：保持 TAR/DCR 的 eval 折叠；新池化/注意力保留推理图。沿用对应轮次严格 FP32 折叠检查、四级输出差值与首级二值差异，适用当前 MobileNetV2 时以项目既有首级 max abs diff≤2e-4为基准，并明确统计二值差；不可将零初始化残差恒等解释为 train/eval 全网一致。
7. 效率：使用 RSML-3 RTX5090 时明确设备、输入 `[B,3,256,256]` 双时相、batch=1 延迟及 batch=32 或可承载 batch 的吞吐、FP32/其他精度分开。固定 warmup（建议50次）、同步测量（建议200次或多轮稳定统计），报告 median/P95、峰值显存、部署 Params 与 FLOPs/MACs 统计口径；双曲逐元素运算若未计入 THOP 明确注明。实际 GPU 排队和测量次数由环境决定，未授权不启动新训练。

---

# 9. 实际执行顺序与阶段交付

| 优先级 | 阶段 | 必须交付 | 进入下一阶段的条件 |
| --- | --- | --- | --- |
| P0 | 现有仿真修正 | CORRECTIONS、修正代码、日志、新旧对照 | 数学/数据划分测试通过 |
| P1 | S7 | 真实特征统计、真实 CV、半径补充信息与 support 诊断 | 确认真实 checkpoint 特征可获得并记录实际语义 |
| P2 | S8 | 等预算压缩损失、方向/纯度/覆盖对照 | 识别可验证的主要损失来源 |
| P3 | S9 | 软注意力、readout、残差及预测变化 | 确认压缩损失是否为任务瓶颈 |
| P4 | S10 | 几何适用条件、真实分布匹配 | 判断几何独立贡献是否值得继续 |
| P5 | S11 或 S12 | 选定一种新机制的等预算实验和效率数据 | 真实任务证据支持；不存在明显数值/部署问题 |

S7 需要真实 checkpoint 与数据，若当前桌面/服务器权限不可用，先完成阶段0和独立合成 S8/S10 的开发验证，并明确 S7 缺失；不能拿替身前端补作真实 checkpoint 结论。S9 的全量 reference 计算只在真实特征可用且 GPU 留量允许时执行。避免阻塞式反复等待活动训练结束，先做与活动任务不冲突的 CPU/小规模诊断。

### 9.1 最终候选训练（仅在另行明确授权后）

优先从同轮主干和固定协议出发，使用 SYSU/LEVIR 的 train/val 进行候选筛选。保持数据增广、训练步数、batch、优化器、学习率、损失、选模规则不变，按照当轮协议从同一预训练初始化，不复用上一轮诊断/探针权重。示例首轮矩阵：同轮无 HRA CTRL、FIX-E、FIX-H、ADA-E、ADA-H（若选卷积则替换为 CONV-E/H），相同原型数量、检索尺度及 prior；先少量配对种子，确认收益再补齐四库和至少三个种子。不要同时重构 TAR/DCR 或改训练 loss。

正式训练脚本放 `train_scripts/CASA/<Run>/` 或对应实际 MinorGoal 系列；该轮 `pipeline.py` 为唯一调度器。先检查实时队列、GPU reservation、进程与活动源码，未授权不启动/停止。运行后使用实际源码快照与完整 TEST 区块汇总，明确 F1/IoU/Recall/Precision/OA/Kappa、部署参数和实际效率。单 seed 增益不称稳定，不使用 test 挑配置或 seed。

### 9.2 科研判断树

```text
真实半径是否在 guide 之外提供判别信息？
├─ 否：不继续径向加权、重锚作为主线
└─ 是：仅在有证据的尺度/类别验证 OEM 或径向机制

固定网格压缩是否造成变化相关信息损失？
├─ 否：检查检索残差是否有效，必要时减少或移除 HRA
└─ 是：损失能否传播到软注意力及实际预测？
   ├─ 否：停止优化无任务价值的几何失真
   └─ 是：主要原因是什么？
      ├─ guide/差分内容错误 → 优先改善变化证据，不靠几何弥补
      ├─ 多模态与固定区域预算失配 → S11 自适应层次池化
      └─ 局部空间结构/边界不足 → S12 流形卷积或核池化

新机制是否优于同容量、同预算的欧氏对照？
├─ 是：保留双曲几何独立贡献假设，申请正式复现
└─ 否：如自适应机制仍有效，保留普通欧氏版本；不强行维持双曲叙事
```

---

# 10. 交付前核对清单（供 Codex 执行）

- [ ] 读取 AGENTS.md、README、实际运行源码/manifest 与服务器说明；检查活动队列，不修改活动 runtime。
- [ ] 保存旧仿真日志；修复欧氏距离接口、OEM 定义、真实 LN 与统计口径。
- [ ] 修复 H2 拟合/评价重叠及不同臂 CV；修复 H3 查询来源与 oracle 标记；H5 统一随机场景及开发/评价偏置选择。
- [ ] 新 S3 与所有真实诊断只使用 train/val，不在 test 上进行结构决策。
- [ ] 运行阶段0必要数学检查及修正版脚本；标注所有失效或弱化的旧结论。
- [ ] S7 插桩与原模型一致；真实 K 成员 CV、K 原型 CV、Q CV 分开；真实 p/weight/support/occupancy/τ 均可追踪。
- [ ] S8 共享 K/V 分配，预算一致，公共几何/任务指标齐全，oracle 单列。
- [ ] S9 全量 reference 明确质量测度与 prior，比较 softmax、V aggregate、readout、gamma 后残差与预测，而非只看 top-1。
- [ ] S10 独立控制半径、方向与类别语义；欧氏范数/余弦/偏置对照与相同表示/学习容量比较完成。
- [ ] 根据证据选择 S11 或 S12，不同时堆叠两条路线；同预算欧氏对照必做。
- [ ] 记录每项实验的停止条件、失败原因、实际耗时、代码版本及缺失数据；按项目既有规则更新文档和结果表。
- [ ] 若需要正式训练，提交候选配置和实验矩阵，等待明确授权；不私自启动、停止、重启或变更活动运行。

---

# 11. 源码与文献入口、已知限制

## 11.1 直接证据来源

- [CASA-CD 仓库](https://github.com/YuqiWang-code/CASA-CD)
- [H1–H5 README](https://github.com/YuqiWang-code/CASA-CD/blob/main/docs/simulation/hyperbolic/README.md) / [完整运行日志](https://github.com/YuqiWang-code/CASA-CD/blob/main/docs/simulation/hyperbolic/run_all_log.txt)
- [hyper_setup.m](https://github.com/YuqiWang-code/CASA-CD/blob/main/docs/simulation/hyperbolic/hyper_setup.m) / [H2](https://github.com/YuqiWang-code/CASA-CD/blob/main/docs/simulation/hyperbolic/h2_decisive.m) / [H3](https://github.com/YuqiWang-code/CASA-CD/blob/main/docs/simulation/hyperbolic/h3_prototypes.m) / [H5](https://github.com/YuqiWang-code/CASA-CD/blob/main/docs/simulation/hyperbolic/h5_geometry.m)
- [S1–S6 总结](https://github.com/YuqiWang-code/CASA-CD/blob/main/docs/simulation/radius_semantics/results/SUMMARY.md) / [决策表](https://github.com/YuqiWang-code/CASA-CD/blob/main/docs/simulation/radius_semantics/results/decision_table.md) / [rs_setup.m](https://github.com/YuqiWang-code/CASA-CD/blob/main/docs/simulation/radius_semantics/rs_setup.m)
- [S3 替身数据特征](https://github.com/YuqiWang-code/CASA-CD/blob/main/docs/simulation/radius_semantics/s3_datasets.m) / [S4 池化](https://github.com/YuqiWang-code/CASA-CD/blob/main/docs/simulation/radius_semantics/s4_hierarchy_pooling.m) / [S5 判定](https://github.com/YuqiWang-code/CASA-CD/blob/main/docs/simulation/radius_semantics/s5_decision_gate.m) / [S6 半径旋钮](https://github.com/YuqiWang-code/CASA-CD/blob/main/docs/simulation/radius_semantics/s6_radius_knobs.m)
- [HyperbolicContext](https://github.com/YuqiWang-code/CASA-CD/blob/main/models/model/layers/hyperbolic_context.py) / [ManifoldContext](https://github.com/YuqiWang-code/CASA-CD/blob/main/models/model/layers/manifold_context.py) / [class_pooling.py](https://github.com/YuqiWang-code/CASA-CD/blob/main/models/model/layers/class_pooling.py) / [lorentz_ops.py](https://github.com/YuqiWang-code/CASA-CD/blob/main/models/model/layers/lorentz_ops.py)
- [MinorGoal/Run10 配置](https://github.com/YuqiWang-code/CASA-CD/blob/main/train_scripts/CASA-MinorGoal/Run10/config.py) / [项目状态记录](https://github.com/YuqiWang-code/CASA-CD/blob/main/.codex/STATE.md)
- [HypRAG OEM 官方实现](https://github.com/Graph-and-Geometric-Learning/HypRAG/blob/main/src/contrastors/models/encoder/modeling_albert.py)（`OutwardEinsteinMidpointPooler`）。

## 11.2 边界声明

本方案根据已审查的 GitHub 源码、历史仿真报告、日志以及上一轮研究讨论编制。重新核查了当前 HRA 的 forward、原型构建、support 和 readout。没有访问实时服务器、没有加载实际权重、没有运行 MATLAB、没有修改仓库或启动训练。文中的数学恒等式是理论依据，实验效果仍待复现；伪代码不是已测试的可直接运行补丁。具体样本数量、预算中间档、合成扫描范围、最小区域尺寸、诊断路径和停止条件为本方案提出的初始执行选择，须结合实际运行源码与开发数据确认。若旧日志、README 与源码矛盾，以对应运行实际源码和复现结果为准，不静默修改历史结果。

**最终研究目标：不是证明双曲空间一定优于欧氏空间，而是确定真实变化证据在何处被压缩丢失，并在同等预算和公平几何对照下，寻找具有任务收益、可解释机制和可部署效率的原型压缩方案。**
