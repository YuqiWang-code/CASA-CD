# CASA-CD：仿真 V2 复核、修正与 S7–S9 本轮执行方案

> 制定日期：2026-11-26。审查基准：GitHub `YuqiWang-code/CASA-CD` main 提交 `0d9cffd391239329e81f57144e5a77b248871986`。本文依据该提交的 MATLAB 源码、仿真日志及上一轮完整执行方案制定，是本轮待执行的科研任务书，不是新的实验结果。
>
> 研究任务：极轻量 RGB 双时相全监督遥感二值变化检测。保持启用尺度的 Q 空间位置完整，重点改善 K/V 原型压缩并验证双曲几何的独立贡献。

## 0. 本轮任务与最终目标

### 0.1 当前状态

原始仿真 `docs/simulation/hyperbolic/`（H1–H5）与 `radius_semantics/`（S1–S6）已保留。新增 `hyperbolic_v2/`（C1–C3）和 `radius_semantics_v2/`（R1–R2）完成了上一份执行方案的部分阶段 0。仓库内尚未发现 S7–S12 的执行产物；新版 README 也明确说明尚未开始。新版距离、映射、OEM 命名及验证集口径已经改善，但 C2、C3、R1、R2 仍有计算或归因问题，不能直接据其结论修改生产模型。

本轮只解决三个问题：

1. 修正 V2 仿真，明确此前哪些结论仍然成立、哪些需要撤回；避免继续将合成 top-1、径向指标或 AUC 当作真实 F1 收益上限。
2. 从已训练 checkpoint 提取真实 Q/K/V，确认半径、方向、原型形成及软注意力的实际作用。
3. 在相同原型预算下，比较固定压缩与自适应压缩，明确后续应研究双曲自适应池化、普通自适应池化，还是无需继续改变压缩机制。

### 0.2 执行顺序

```mermaid
flowchart TD
    A[修复 C1/C2/C3/R1/R2] --> B[数学单元检查与日志复核]
    B --> C[S7 真实 checkpoint 特征诊断]
    C --> D[S8 固定与自适应原型压缩离线对照]
    D --> E[S9 完整软注意力及下游反事实]
    E --> F{证据支持哪条路线}
    F -->|自适应有效且双曲有额外优势| G[S11 双曲低失真自适应池化候选]
    F -->|自适应有效但双曲无额外优势| H[欧氏自适应压缩候选]
    F -->|局部结构与边界损失突出| I[S12 流形/欧氏局部卷积对照]
    F -->|几何作用条件仍不清楚| J[S10 受控分布补充]
    F -->|压缩损失不影响下游或HRA无贡献| K[转向检索内容、回写或精简HRA]
```

本轮必须做：V2 修复、S7、S8、S9。S10、S11、S12 仅在相应触发条件满足后开展；本轮不要求完成其正式训练。没有 checkpoint 时可先完成纯 MATLAB 修复和合成版 S8，但必须明确真实特征部分未完成，不使用随机投影冒充任务训练特征。

### 0.3 操作权限与产物约定

- 执行前读 `AGENTS.md`、`README.md`、`.codex/STATE.md`、`.codex/SERVER.md`（以实际仓库存在的文件为准），核对当前队列、GPU、训练 runtime 和所选 checkpoint 对应的 manifest/源码快照。不得直接把当前 main 当成历史 checkpoint 的实现。
- 旧仿真目录与已有日志保持原样；推荐新增 `docs/simulation/hyperbolic_v3/`、`radius_semantics_v3/`，保留 `CORRECTIONS_V3.md` 解释差异。实际目录命名可遵循仓库规范，不重复制造兼容框架。
- 真实数据诊断用独立脚本，可放在 `tools/simulation/`（先查看现有工具，若已有对应目录则复用），不侵入活动训练 runtime。训练和验证集可用于诊断和选方案；不再使用 test 标签或 test 结果指导方案。
- 服务器项目 `/home/yqwang/projects/CASA-CD`，环境 `casacd`，数据 `/share_datasets/CD`，checkpoint 根 `/share_datasets/yqwang/checkpoints/CASA-CD`。实际轮次、路径及激活方式依 manifest、run_one.sh、SERVER.md 为准。先检查空闲 GPU 或采用 CPU/分块方式；不终止无关训练、不修改活动源码、不覆盖 checkpoint。正式训练需要用户另行授权。
- 本轮默认在 `outputs/CASA-CD` 对应项目约定的仿真/analysis 子目录保存大体积张量、日志、图像（具体输出根沿用项目实际配置）；Git 只提交源码、方案、摘要、轻量结果表及规定快照，不提交数据、权重、完整特征或凭据。
- 记录源码提交、checkpoint 路径及轮次、split、样本清单、随机种子、dtype、张量形状、实际运行命令。无需额外哈希或校验和。
- 如运行失败，保留输出并记录原因；不将未执行项标记为通过，不用旧结果填充新结果。最终报告区分已验证事实、受控仿真结果、真实特征证据和待训练验证假设。

## 1. 当前模型实际数据流（决定所有实验口径）

以审查时 main 的 `HyperbolicContext` / `ManifoldContext` 和 MinorGoal Run10 配置为参考，实际诊断时再次对照 checkpoint 源码。

| 项目 | 当前实现 |
|---|---|
| 输入 | 256×256 RGB A/B，标签灰度 ≥128，预测概率 >0.5 |
| 编码/TAR | 四级融合特征 T_s 和差分证据 D_s，64通道，空间尺寸 64/32/16/8 |
| Q | `qk(norm(T_s))/sqrt(d)`，完整查询位置，仅启用的尺度执行检索 |
| K | `qk(norm_diff(D_s))/sqrt(d)`，先缩放再 Lift；与 Q 共享 qk |
| V | `v(norm_diff(D_s))`，不除 sqrt(d)；Lift 后做 Lorentz 压缩，返回空间坐标，不是 Log 映射 |
| 权重 | guide 输出 p，区域内分别归一化 p 与 1−p，K/V 共用同一分配 |
| 224 原型 | grid=(8,4,4,4)，每尺度 (128,32,32,32) |
| 32 原型 | grid=(2,2,2,2)，每尺度 (8,8,8,8) |
| Query 数 | 全尺度 5440，粗尺度 16²/8² 合计 320；两种均可访问四尺度全部 K/V |
| 注意力 | −d²/(2τ_s²) + log(support) + scale_bias − log(N_s) |
| 读出 | V 重心、prototype occupancy、own_value、mean_gate、gate、level_scale、gamma_context、局部残差 |

约定：`z` 为真正进入 Lorentz Lift 的空间坐标；`r=asinh(||z||)` 为测地半径。原始投影记为 `a`，Q/K 的 `z=a/sqrt(d)`，V 的 `z=a`。不能在半径、池化或距离计算后再重复除 sqrt(d)。直接 Lift 与标准 Exp 映射不是一个算子。欧氏匹配对照使用同一 `z`，不是 Poincaré 球坐标，也不是原始未缩放投影。

真实 support 必须单独记录：当前 `ManifoldContext.support_term` 实际由独立 `support_head` 的 sigmoid 后区域均值得到 share；`confidence` 再取 `abs(2*share−1)` 并 clamp。`mass` 臂的实际 logit prior 不等于 `class_assignments` 的质量公式。后者返回的 class_support 也不能代替最终 support。guide 的 `prototype_occupancy` 是对欧氏压缩后的内容再执行 guide，参与 readout；新分配必须保持内容/K/V/occupancy 的对应关系。`geometric_change_logit` 假定每区域 `[change, background]` 交替排列。

Run10 `R_COMPACT/R_LEAN` 与 `R_FULL/R_RES` 同时改变预算及 support 模式，不能将其差异直接归因于 token 数；真实诊断应优先使用同一个 checkpoint 内的单因素替换。

源码参考：[hyperbolic_context.py](https://github.com/YuqiWang-code/CASA-CD/blob/0d9cffd391239329e81f57144e5a77b248871986/models/model/layers/hyperbolic_context.py)、[manifold_context.py](https://github.com/YuqiWang-code/CASA-CD/blob/0d9cffd391239329e81f57144e5a77b248871986/models/model/layers/manifold_context.py)、[Run10 config](https://github.com/YuqiWang-code/CASA-CD/blob/0d9cffd391239329e81f57144e5a77b248871986/train_scripts/CASA-MinorGoal/Run10/config.py)。

## 2. 阶段 A：修正 V2 仿真（必须先做）

### A0. 保留已有正确部分

原样保留已验证的欧氏/双曲距离接口分离、球外点报错、LN 与 L2 区分、标准 Exp/Log 往返、OEM α=0 等价于 Lorentz 重心、等半径方向抵消及等半径固定查询下的距离排序一致。C1 日志报告 16/16 通过，但这只代表所写单元检查通过，不代表 C2/R2 的数据流正确。不要重复大规模树嵌入或曲率扫描。

统一工具函数的输入约定：几何运算优先使用显式二维 `[N,d]` 行向量，三维输入先 reshape，运算后恢复形状。若保留 `lift_direct` 三维支持，必须改为 `cat(ndims(Z),sqrt(1+sum(Z.^2,ndims(Z))),Z)`，不能使用 `[t,Z]` 默认沿第二维拼接。建议直接限制二维输入并加断言，减少误用。`radius` 明确接收真正的 Lorentz 空间坐标，不在函数内部推断是否已缩放。

OEM 官方代码口径：`Norm_L(sum_i w_i * t_i^alpha * Lift(z_i))`。α=0 为当前 Lorentz 池化；α=1、2 为附加径向加权。非负权重、非零质量、有限数值必须检查。当前 `hyper_setup2.m` 的 `frechet_mean` 使用近似球坐标方向及非严格梯度更新，不应作为准确 Fréchet 均值或理论上限；本轮不用它，如后续需要则单独实现严格 Riemannian 优化并验证目标下降。

### A1. C2：修正每个 Token 的范数与径向扰动（P0）

**来源**：[c2_retrieval.m，L76–88](https://github.com/YuqiWang-code/CASA-CD/blob/0d9cffd391239329e81f57144e5a77b248871986/docs/simulation/hyperbolic_v2/c2_retrieval.m#L76-L88)、`eval_support` L373–407、`hyper_setup2.m`。

原问题：P/Q 为 `[场景,token,维度]`，`P(:,:)` 将后两维合并，计算的是整场景范数；`randn(size(P,1),1)` 只给每个场景一个增益。两者共同造成实际 Token 半径偏小、原型间扰动不足。`std(sinh(rP))/mean(sinh(rP))` 测量空间范数而非测地半径 CV，且三维数组 CV 的默认维度也不可靠。C2 的接近完美排序一致不能继续当作真实区间的硬结论。

修复步骤：

1. 每次变换后计算 `sqrt(sum(P.^2,3))` 得到 `[scene,key]`，Q 同理。以全局 Token 范数中位数设置目标半径，例如统一中位半径 0.5 时 `scale=sinh(0.5)/median(n(:))`。必须确认 `median(asinh(norm_token))` 实际落在目标附近（中位数插值有微小差异）。同时保留不重锚的 raw 臂，避免将真实 Q/K 半径差抹去。
2. 径向扰动为每个 Token 一个独立乘子，形状 `[scene,key,1]` 与 `[scene,query,1]`；预先生成随机标准正态，同一批乘子跨比较方法共享，改变 κ 只改变幅度，不重抽方向。
3. 对固定半径/不同半径分别构造实验。若考察 L2 或 LN 是否消除输入幅度，应先加幅度噪声再归一化；若考察归一化后径向扰动，应明确称为 `post-norm radius intervention`，不能将其称为 LN 的真实输出分布。LN 不等价于 L2。
4. 计算总体方差的测地半径 CV，同时保留空间范数 CV 作为独立指标。每场景、每尺度、跨尺度分别统计，不把 Q 的 CV 用作 K 的锚点。记录真实均值、p10/p50/p90、min/max 和实际达到的 CV。
5. `eval_support` 复用同一预处理函数，不复制一套错误的缩放/扰动。

核心示意（MATLAB，供接入，非已执行补丁）：

```matlab
% P: [nScene, nKey, d]; Q: [nQScene, nQuery, d]
nP = sqrt(sum(P.^2, 3));
nQv = sqrt(sum(Q.^2, 3));
assert(median(nP(:)) > 0 && median(nQv(:)) > 0);
P = P .* (sinh(rhoK0) / median(nP(:)));
Q = Q .* (sinh(rhoQ0) / median(nQv(:)));
% epsP/epsQ 在实验外一次生成，跨方法与 kappa 使用相同随机数
P = P .* exp(kappa .* epsP);  % epsP [nScene,nKey,1]
Q = Q .* exp(kappa .* epsQ);  % epsQ [nQScene,nQuery,1]
rP = asinh(sqrt(sum(P.^2,3)));
rQ = asinh(sqrt(sum(Q.^2,3)));
cvK = std(rP(:),1) / max(mean(rP(:)),eps);
cvQ = std(rQ(:),1) / max(mean(rQ(:)),eps);
```

目标半径预设至少两档：受控低半径 `(rhoQ,rhoK)=(0.47,0.345)` 与同半径 `(0.5,0.5)`；再用 S7 实测的分尺度分布复测。历史均值只作合成工况参考，不宣称真实 K CV 已知。κ 可沿用 [0,.05,.1,.2,.4,.8]，但报告按实际半径 CV 横轴绘制；必要时增设更大半径工况，不根据最终结果选择显示范围。

验收：同半径 κ=0 时半径达到设定值；κ>0 时单场景内乘子不是常数，Token CV 可变化；同一输入按单样本循环计算与向量化结果一致；重复运行相同 seed 可复现；raw/L2/LN/LN+proj 各臂实际分布明确。近零均值 CV 记 NaN 并记录样本数，不把 eps 分母产生的大值当作真实离散度。

### A2. C2：修正评价指标、值聚合、support 和实验解释（P0）

当前 `mism = mism + mean(ig == ie)` 实际是 top-1 一致率；报告中的 `argmax异` 错误。`hyper_setup2.js_divergence` 返回 `sqrt(JS)`，是 Jensen–Shannon 距离，不是 JS 散度。`Vk=Pk` 且 `Ag=Pg*Vk` 只是同 K 值的欧氏平均，不是完整 HRA。

- 同时输出 `top1_agree`、`top1_flip=1-agree`、geo/euc 各自的 class/scale accuracy、top-k overlap、逐查询 Spearman（不是只将全部距离展平）、JS divergence（自然对数）或明确命名 JS distance、attention entropy、V 相对误差与绝对 RMS。零向量时单独报告；输出更多有效数字，避免 0.0000 被理解为严格为零。
- 值向量先固定一组独立但与场景语义相关的 V，两个几何臂共享；另报 `V=K` 的简化对照。欧氏平均和 Lorentz 重心作为独立因素，测试距离效应时 V 聚合保持一致。C2 仍然只是合成检索，不是 S9 的真实网络实验。
- 原型按尺度的数目与类标签保持一致。当前场景方向跨场景共享，这只验证相同生成分布下的检索，不代表真实跨图像检索能力。开发/评价场景固定；本轮为合成实验，可用新的独立 eval 生成集，不使用遥感 test。
- `eval_support` 的 `trueFrac` 随机生成，而 YQ 每尺度实际 50/50；所谓 oracle 未由真实生成标签得到。修复时使场景的实际变化比例随预设 1/3/5/10/20/50% 变化，support 按对应源区域/原型的真实类质量计算，仅作 oracle 诊断；predicted support 用同一质量加可控误差或由训练集拟合的无标签推理器得到；无先验为全 1。不得把查询 GT 比例当部署可用先验。
- support 强度只在合成 dev 上选择，eval 固定；对照 `distance only`、`+ prior`、`+ scale/count bias`、`+ both`。注意温度缩放仅作用于距离项，不能将所有 logits 同时缩放来冒充真实温度对照。
- 同心壳表 5 保留，但只能说明特定噪声、固定壳半径与最近原型分类规则下的结果。新增直接半径阈值/范数探针和余弦基线；由于标签由半径生成，直接半径分类应接近完美，用于检查检索规则是否丢失径向证据。不能从“大半径测地检索 AUC≈0.5”推出双曲空间普遍不能表达层级。

数学表述修正：`2(cosh d_H−1)` 与 `||z_q−z_k||²` 的角度项才严格同为 `2 sinh(r_q)sinh(r_k)(1−cosθ)`；`cosh d_H−1` 本身少一个 2，且最终 `d_H²` 不是线性变换。双曲相对于同坐标欧氏的径向差惩罚不同，但并非一般性的半径归一化。保留同壳排序等价的理论结论，不外推到不同半径、不同先验或完整 softmax。

### A3. C1-C6：统一坐标系和温度吸收检验（P0）

**来源**：[c1_math_checks.m，L238–274](https://github.com/YuqiWang-code/CASA-CD/blob/0d9cffd391239329e81f57144e5a77b248871986/docs/simulation/hyperbolic_v2/c1_math_checks.m#L238-L274)。当前 C6 将 `rq/rk` 直接作空间坐标长度，同时对 Poincaré 坐标计算欧氏距离。真实模型匹配欧氏对照使用 Lorentz 空间坐标，因此之前的温度/偏置残差数字不能直接外推到 HRA。

改为：

```matlab
qz = [sinh(rq), 0, 0];
kz = sinh(rk) .* [cosv, sqrt(max(1-cosv.^2,0)), zeros(size(cosv))];
Lg = -S.lorentz_dist(qz,kz).^2; % 按工具实际接口确认输入为 z，不是已 Lift 的点
Le = -S.euc_sqdist(qz,kz);
Lg = Lg(:); Le = Le(:);
```

若 `lorentz_dist` 接口接受全坐标，则使用 `S.geo_dist(S.pball(qz),S.pball(kz))`，并以相同 z 的欧氏平方距离为对照。不得混用。

- 先固定 rQ/rK、扫描角度，再扩展为不同 K 半径及多尺度混合；每个查询行单独中心化，报告 row-centered logit RMS、最大误差和相对 logit 跨度误差。
- 在合成 dev（后续 S7 真实 train 子集）拟合正温度缩放与可选尺度常数偏置；在独立 eval/val 评价。若 `Lg≈a*Le+b`，保持 `a>0`；真正温度系数对应 `1/(2τ²)`，不要将 a 直接命名为 τ。行常数偏置会被 softmax 消除，尺度偏置不会一般性消除。
- 加入原始 support 和 scale_bias 后复测 JS、V 聚合差异。`τ` 对单一标量 AUC 的不变性不等于对多原型注意力无效。当前不冻结/删除温度。
- C1 报告残差使用一致口径：绝对残差与相对比例分列。旧日志 C6 低半径档是 5.67e-3 绝对残差、0.89% 相对跨度，并非 CORRECTIONS 所述 0.2%。重新计算后替换引用。

### A4. C3：真正公平地解耦差分内容和几何（P0）

**来源**：[c3_content_geometry.m，L55–167、L219–255](https://github.com/YuqiWang-code/CASA-CD/blob/0d9cffd391239329e81f57144e5a77b248871986/docs/simulation/hyperbolic_v2/c3_content_geometry.m)。C3 的 +7.56/+9.38 pp 是受控合成场景下的报告值，但存在三类混淆：每个 geometry 臂重新随机 K-means；bootstrap 重新生成了场景；内容改变时 Q 和 K 都改变。另一个根本问题：生成器先令 T1=u1，T2=u1+变化/扰动，因此 T2−T1 完全抵消共同基底噪声；变化占比固定 50%，大半径簇被直接标作变化。这构造了天然利于差分的分布，而非中立的任务检验。

**C3a：修复当前对照，保留历史可比性。**

- 同一 `(scene,scale,content)` 仅拟合一次 K-means，缓存中心/成员；欧氏与双曲评分共享中心。几何改变的是距离而不是聚类结果。若要比较几何聚类另设独立因素。
- 相同噪声档使用相同场景及随机数；跨噪声档尽量固定干净场景与噪声 realization，只改变幅度。每个场景单独保存四臂 AUC，再直接按场景配对 bootstrap，不另生成场景。主表区分 pooled AUC 与 macro scene AUC，CI 与对应统计量一致；报告尺度最差值基于全部场景，而非循环最后一张图。
- 每场景原型使用无监督输入形成，GT 仅计指标；同图无监督压缩是部署允许的 transductive 操作，不等于标签泄漏。另加严格独立拟合/评价版以判断拟合优势：拟合和评价掩码互斥，尽量按独立图或空间块分割，不随机交错近邻造成过乐观评价。
- 若保留 GT 构造的 oracle 臂，注明上限式诊断，不把 oracle 与新版的全部差值说成“标签泄漏量”，因为原型策略与评价协议也有差异。`randsample` 若未有本地替代，使用 `randi/randperm`，与无工具箱约定一致。

**C3b：面向真实 HRA 的内容 2×2。** 固定 Q 来自融合特征 T（合成可定义 `T=fuse(T1,T2)`；固定同一个变换）。只改变 K/V 来源 `T` vs `D=T2−T1`，同一个预训练/固定映射、同一压缩权重、相同预算、同一 V 聚合及 readout；几何对照用同一组 z。合成阶段没有真实 guide 时，先用独立于半径的共享变化分配 p（由合成开发场景拟合的轻量探针或明确的已知误差分布），oracle p 只作上限对照。附加范数/余弦探针，验证几何是否在范数之外贡献信息。

| 臂 | Q | K/V 来源 | 距离 |
|---|---|---|---|
| T-E | 固定 T | T | 欧氏 |
| T-H | 固定 T | T | 双曲 |
| D-E | 固定 T | D | 欧氏 |
| D-H | 固定 T | D | 双曲 |

合成特征需共享坐标语义；若融合 T 与 D 查询匹配天然失配，应单独报告并在开发集拟合一致的轻量投影，不通过更换 Q 来掩盖来源差异。分别测试 K-only、V-only 和 K+V 来源替换属于后续真实 S9 的细化，而非本轮先堆训练臂。

数据生成：真实变化由多方向的变化增量与背景内容共同组成，变化占比预设 1/3/5/10/20%，50% 仅作 sanity。加入 T1/T2 独立传感噪声、共享噪声、非变化外观扰动、弱变化、强伪变化、局部配准误差模拟；噪声和真实变化标签独立生成，不强制大半径就是变化。至少 30 独立场景/主工况，3 个生成 seed；先用小矩阵（变化率 3/10%、两档噪声、单/多模态），机制明确后才扩大。GT 不参与原型拟合或打分参数选择。报告 AUC、AP（注明基准正类占比）、弱变化/小目标召回、FP/FN，配对场景 bootstrap CI，记录差分几何交互 `(D-H−D-E)−(T-H−T-E)`。AUC pp 绝不可直接当 F1 pp。

### A5. R1：修正半径口径与上界解释（P1）

**来源**：[r1_radius_anatomy.m](https://github.com/YuqiWang-code/CASA-CD/blob/0d9cffd391239329e81f57144e5a77b248871986/docs/simulation/radius_semantics_v2/r1_radius_anatomy.m)。R1 的等半径解析式校验正确，但其 CV 部分对 K 成员用 `rmod`（除 sqrt(D)）、直接池化未经缩放的 `mem` 再用 `rmod(P)`，与实际 K 路径不等价；V 又错误沿用 K 的缩放。所谓“利用率43.3%”将历史已训练 Q 的中位数除以随机初始化 W 和随机 LN 的上界，不能解释真实模型利用率。`Uq*Uq(1,:).'` 对正交矩阵近似得到坐标基向量，不是多个正交输入方向。

- 分开 `raw_proj`、`z`、`rho`，K 用 `pool_oem(mem/sqrt(D), w, 0)` 后直接 `S.radius`，V 不缩放。Q/Kmember/Kproto/Vmember/Vproto 五类都单独测，不把历史 q_cv 当作 key_cv。
- 保留带仿射 LN 的上界推导，但明确这是给定 W、γ、β 的理论上界，不一定可达。随机权重的上界只能与同一随机权重的采样比较；真实谱上界与实际半径对比必须从同一个 checkpoint 提取真实 `qk.weight`、各流 LN 仿射参数计算。T_s/D_s 可能使用不同 LN。采样最大值不是精确最优解。
- 正交投影基线如果需要，用 QR 生成具有明确行/列正交约束的投影，匹配输入输出维度和权重尺度；不要把正交输入基与正交投影混为一谈。非核心则删去该对照的结论，不额外造实验。
- 方向一致性解析式只对等半径成员成立：`rho_pool=atanh(A*tanh(rho))`，`A=||sum_i w_i u_i||`。实测 A 才能用于推断；等权时 `A²=1/n+(n−1)c/n` 中 c 是平均两两内积，不是与主轴平均余弦。非等半径使用真实权重与点坐标直接计算；不要从 Q/K 均值比反解 c。
- 对固定成员分布比较池大小变化可以控制变量；真实图像中改变区域也改变方向/类混合度，因此不能排除小区域或自适应网格。

### A6. R2：修正流形池化顺序、CV、数据语义（P0）

**来源**：[r2_dataset_radius.m，L251–290](https://github.com/YuqiWang-code/CASA-CD/blob/0d9cffd391239329e81f57144e5a77b248871986/docs/simulation/radius_semantics_v2/r2_dataset_radius.m#L251-L290)。原代码先 Lift 未缩放 Z，再对聚合结果除 sqrt(D)。这与 CASA-CD 的真实 K 池化先缩放后 Lift 不等价。

```matlab
function r = pool_radius_k(Z, w, sqD)
    z = Z / sqD;
    w = w(:);
    assert(all(isfinite(w)) && all(w>=0) && sum(w)>0);
    w = w / sum(w);
    t = sqrt(1 + sum(z.^2,2));
    m = w.' * [t,z];
    n2 = m(1)^2 - sum(m(2:end).^2);
    assert(isfinite(n2) && n2 > 0);
    c = m / sqrt(n2);
    r = asinh(norm(c(2:end)));
end
```

修复后重算各 cell size 的保留率。分母必须是同一 cell、同一类、同一归一化权重下的成员半径均值，分别记录带权比值和等权参照；不要用不同数量的原型平均除以全像素平均来解释每个原型的保真度。半径收缩量不等于信息损失。近零分母跳过并报告计数。

R2 当前所谓硬分簇是按半径中位数分组，软混合是能量加权单原型；两者都不是 CASA-CD 的 p/1−p 双原型。保留为替身诊断，明确命名，若比较固定双类池化，应使用同一个外部估计 p 生成两类权重；不将半径大自动赋予真实变化标签。零能量/零质量单独处理（全零 z 的有效等权中心为原点）。

数据与统计：

- 已使用 `list/val.txt`，保留现有固定 40 对抽样作为复现对照；若扩大至 100–200 对或全 val，先固定清单、记录缺失项、有效正负混合图数，尽量按原始大图/场景分组抽样，不按文件名顺序当随机抽样。不能使用测试集补样本。
- AUC 只对同时含前景和背景的图有效；全背景/全前景图仍用于类别半径统计、pooling、伪变化/FP 分析。当前 `if ~any(Y(:)), continue` 使后续统计只剩正样本图，需重构。
- 当前 `spStr` 仅用 `~Y` 背景像素，报告应命名 `Spearman_bg`；同时记录全图、变化区域各自相关性。相关性 1.0 不等于数值相等；A/B 交换需另报最大绝对差和 RMS。标签遵循灰度 ≥128；若 RGB 标签不一致需读取实际数据管线，不直接取第一通道冒充灰度。
- 区分 `CV_Kmember_within_cell`（每 cell/class 加权 CV，再聚合）、`CV_Kmember_global`、`CV_Kproto_within_scale` 与跨尺度 CV。旧 R2 将全部成员半径拼接后算 CV，不是池内 CV。记录 ESS 与样本数，避免误把总体离散度当池内离散度。
- 比较前后半径必须基于同一个 K 流；不使用 K/Q 比值估计真实压缩收缩。四库 40 对结果 CI 很宽，仅用于替身特征；真实语义由 S7 回答。R2 不需要反复调人工特征或随机投影以追求正结果。

### A7. 阶段 A 验收和结论报告

执行顺序：工具函数测试 → C1 → C2 → C3 → R1 → R2。MATLAB R2022a，基本运算；显式记录实际依赖。对照结果保留 v2 与 v3 的差值，不覆盖旧日志。必要的数学 parity 用 FP64；模型实际运算在 S7/S9 中 FP32 对照，不能用 FP64 仿真替代部署数值检查。

| 旧结论 | 本轮验收时应采用的表述 |
|---|---|
| 差分内容 +22.84 pp | V1 数字不再引用；V2 C3 +7.56/+9.38 pp 也只是当前合成工况，修正后重新报告 |
| 双曲与欧氏 Spearman≈1/JS≈0 | C2 修复后再判断实际半径区间，不能以当前日志作为硬事实 |
| 大半径不利于双曲分层 | 仅限现有同心壳检索条件，不能外推为双曲层级表示无效 |
| OEM 无效 | 等半径时确实与原重心一致；真实成员半径离散度及任务收益未确认，降优先级 |
| K/Q 比值证明池化损失 | 撤回，Q/K 来源不同 |
| top-1 翻转率是 F1 收益上限 | 撤回，不成立 |
| 小于0.8 F1 pp必然不可区分 | 撤回；历史 σ 只能参考，正式比较需当前协议配对种子、实测变异与预先定义的实际效应阈值 |
| τ 可删除 | 暂停，完整注意力及真实输出尚未验证 |

产物：`CORRECTIONS_V3.md`，`log_c1/c2/c3/r1/r2.txt`，`results/*.mat`，逐场景结果表及图。同步更新旧临时决策文档 `docs/temporary/双曲半径线_仿真结论与改码准备_20261126.md` 的状态引用或另写替代结论，不删除历史原文。该文仍包含旧 AUC、Q/K 比、2.3% 上限、+22.84 pp 与删除 τ 的建议，不能继续作为当前决策依据。

## 3. S7：真实训练特征诊断（本轮最高优先级）

### 3.1 研究问题

S7 不是重新训练，也不是继续用手工影像特征替代骨干。它要确定真实模型中：①半径是否具有变化语义；②K 压缩是否造成径向/方向/变化内容损失；③真实 Q/K 的几何差异是否影响软注意力及下游；④guide 和实际 support 是否已经吸收相关信息。

### 3.2 Checkpoint 与数据选择

- 优先选择有对应冻结源码、完整 manifest、验证集 best checkpoint 的 `ManifoldContext` 臂。建议先 SYSU（HRA 历史收益相对明显）与 LEVIR（收益较弱），再 WHU/CDD；以实际存在的 checkpoint 为准。不要求四库都拥有同一轮可用权重，缺失必须明确记录。
- 优先同一轮同架构的 `R_FULL` 与 `D_CG`（若已有完成的 Run10），以及两 seed 2334/2335；必要时选有明确源码快照的 MinorGoal Run7/Run8。`D_CG` 无 HRA，只能作下游效果对照，不能提取不存在的 Q/K/V。若当前 Run10 未完成，不干预活动训练或把 last 当 best；使用已有正式完成臂并标注差异。仅为诊断时可使用训练中冻结快照，但与正式 best 分开。
- 先以 8–16 对 val 图运行 parity，再固定每库 100–200 对 val 图（资源允许可用全 val）。采样覆盖全背景、小变化面积、较大变化面积、多个连通变化目标、复杂背景。分层采样如使用标签，应说明仅诊断，保存分层比例；整体汇总按实际 val 分布或采用全 val，不将富集难样本的均值当总体性能。
- train 中抽取与 val 不重叠的固定样本，用于拟合 `p+radius` 等诊断探针、温度匹配或自适应超参数；val 只评价冻结方案。按原始图幅/场景分组，避免相邻切片跨诊断训练与评价。如数据没有原始场景 ID，明确说明局限性。绝不读取 test 标签调结构。
- 模型 `eval()`、`torch.inference_mode()`；FP32、关闭 TF32、关闭随机增广。遵循实际数据预处理及对应 checkpoint 加载逻辑。需要梯度的诊断单独少量 batch 运行，不修改权重，不执行 optimizer.step。

### 3.3 采集位置和数据结构

以真实 `forward` 调用为准，通过独立诊断入口、hooks 或复制的分析 forward 导出中间量；不得重新构造近似 Q/K/V 冒充原实现。先确认诊断包装与原模型的四级输出一致（同 FP32 路径；建议首级 maxabs≤1e-5 且二值差为0，若不满足先追踪原因；项目既有部署折叠门限另按对应协议执行）。

| 采集阶段 | 张量 / 元信息 | 用途 |
|---|---|---|
| Encoder/TAR | A/B四级特征、T_s、D_s | 定位内容来源和时相差分 |
| Norm | norm(T_s)、norm_diff(D_s)，LN γ/β，qk/v权重 | 区分归一化、投影与压缩影响 |
| Q | 原始投影、scaled z_Q、Lift(Q) | 查询半径与方向 |
| K member | 原始投影、scaled z_K、区域坐标 | 同一 K 流压缩前数据 |
| V member | 原始投影 z_V（无 sqrt(d) 缩放） | V 的信息保留 |
| 分配 | guide logits/p、p与1−p归一化权重、区域/class id | 分配纯度、ESS、类质量 |
| K/V proto | K全坐标、V空间坐标、对应区域边界 | 压缩后半径、方向、失真 |
| 先验 | class_support、support_head原始输出、最终support、prototype_occupancy | 分清实际先验来源 |
| 检索 | τ_s、scale/source bias、距离项、完整 logits、softmax | 几何、先验、尺度偏置影响 |
| 聚合/回写 | retrieved、own_value、discrepancy、gate、update、gamma_context/level/detail、各残差 | 验证实际输出作用 |
| 任务输出 | 四级 logits、主输出prob、预测mask、GT、样本ID | TP/FP/FN/TN、验证指标 |

Q/K/V 保留空间索引及尺度；`[B,heads,H,W,d]`、`[B,heads,R,P,d]`、`[B,heads,K,d+1]` 等维度严格核对。K/V 共享分配时必须验证对应原型编号一致。辅助 `prototype_occupancy` 与最终 K/V 同序。全量注意力不需永久落盘；分块即时统计，按图保存必要原型、采样查询及逐图诊断结果。S8/S9 可从同一 checkpoint 流式重算真实成员特征，避免将大张量提交 Git。

### 3.4 S7-A：半径实际编码什么？

按数据集、seed、stage、Q/Kmember/Vmember/Kproto/Vproto 分别报告：均值、中位数、std、CV、p05/p25/p75/p95、直方图；成员池内 CV 按类权重计算，另报告原型间 CV 和跨尺度 CV。近原点方向不稳定的点单独计数，不对零向量随意解释角度。

GT 与预测的空间匹配：主预测在 256² 计算 TP/FP/FN/TN。映射到各 stage 时按对应感受位置的标签面积占比聚合，记录纯背景、纯变化和混合区域；可预设 `fraction≥0.95` 纯变化、`≤0.05` 纯背景，混合区独立统计。另使用软标签占比或最近邻作为敏感性检查。不能把 8² token 当作 256² 精确像素标签。FN/FP 可按相同原图区域的错误像素比例划分。原型不是像素，用其分配支持下的 GT 加权比例或所属区域定义统计标签，仅用于评价。

重点对照：

| 探针 | 目的 |
|---|---|
| 真实 guide p | 现有变化证据基线 |
| radius / norm(z) | 半径单独的判别能力；两者排序理论相同 |
| p + radius | 半径是否提供 p 之外的额外信息 |
| p + ||z|| | 排除单纯范数效应，与 p+radius 匹配容量并控制非线性 |
| p + 方向特征 | 检查方向信息是否优于径向信息 |
| p + radius + 方向 | 检查联合信息是否互补 |

同容量线性/逻辑探针，参数只在固定 train 子集拟合；val 报 AUROC、AP、配对 bootstrap CI、增量效应。对范数与半径，若使用线性探针二者参数化不同，额外采用同单调基函数或分位数匹配，避免将函数形状差异当几何独立贡献。探针评价固定，不调主模型阈值。报告半径与差分强度、变化占比、目标面积、内部/边界、纹理/伪变化的相关性；按图和尺度分别统计。R2 的替身结果只作参考，不替代 S7。

判读：若 `p+radius` 不优于 p 或与 `p+norm` 无差别，则 OEM 与径向重锚仍低优先级；若 FN 或小目标有一致的额外径向信息，且 FP 未同样放大，则进入 S9 的一次 OEM/半径反事实。不能仅凭单点 AUC 不高就否定双曲两点距离的作用。

### 3.5 S7-B：压缩前后方向、半径及内容损失

对每个真实 K/V 区域和类别，采用实际权重 w 计算：

- `rho_mean=sum(w*rho_member)`，`rho_proto`，收缩差/比率；仅比较同一流；零半径单独处理。
- 方向一致性 `A=||sum(w*u)||`，u 为有效非零成员的单位方向；有效权重重新归一化，记录忽略比例。
- `ESS=1/sum(w²)`；类质量为未归一化 membership 的和（与实际 support 区分）。同时记录每个原型的 GT purity、区域大小、变化面积、成员半径 CV。
- 欧氏失真 `sum(w*||z_i−c_z||²)`、双曲平方测地失真 `sum(w*d_H²)`、Lorentz 弦代价 `sum(w*2(cosh d_H−1))`。K、V 各自计算；对真实和候选压缩使用同一评估坐标及权重。
- 原型内多模态线索：加权切向/空间协方差特征值、第一主方向能量、方向离散度、高失真区域中独立变化连通域数量。协方差仅作为诊断，不直接引入 SPD 模块。
- 变化概率高/低、小目标、边界和 FP 集中区的失真分层；不要将高半径、低 ESS 或高熵本身定义为无效。

输出高失真样本可视化：A/B、GT、预测、guide p、K 半径、K/V 失真、网格、注意力变化。固定选择规则（各分层中位及高分位），不只挑支持假设的图片。对于反向等半径聚合，使用已验证的解析结果解释，不强制真实模型所有区域都满足等半径条件。

### 3.6 S7-C：真实 support、温度和回写是否有效

检查 `ManifoldContext.support_term`：`confidence` 模式的 `support_head` 为零初始化，初始 sigmoid=0.5，`abs(2*share−1)=0`，再 clamp 到 1e-6。标准 abs 在0处的导数为0，clamp 下方也为0，因此存在初始化后无任务梯度的风险。不能直接判定整个 HRA 失活；需验证真实 checkpoint 中 weight/bias 是否为零、support 分布是否恒定、support_head 是否从其他路径得到梯度。`class_assignments` 的 confidence 分支实际上取 `weights[...,0]`，也不等于 cell share；但 ManifoldContext 覆盖最终 support，因此区分调用路径。

- 记录最终 prior 的 min/median/max/std、不同类别/尺度的分布与饱和比例；单独统计 guide p、class_support 和 support_head 输出的相关性。
- 对同一已训模型离线取消 support、取消 scale bias、取消 context 残差（保留 local/detail）、分别置换距离形式，测真实 logits/V/readout 的影响；不修改训练权重。
- 可选真实梯度检查：在 1–2 个 train batch 上，记录任务 loss 对 support_head、qk、v、guide、gamma_context 的梯度范数；区分 guide 辅助 loss 与最终任务 loss。初始化 gamma=0 可能屏蔽内部梯度，不能据此要求第一步全部非零。梯度仅诊断，不更新权重。
- 对已训练 `mean_gate/level_scale/gamma_context`，记录实际残差 RMS 与原特征 RMS，进一步测替换前后的输出差异；gamma 小或熵高不能单独作为失活证据。

### 3.7 S7 交付与判定

建议产物：`s7_summary.md`、`s7_samples.json`、`s7_radius_stats.csv`、`s7_pool_stats.csv`、`s7_probe_results.csv`、`s7_prior_gradient.csv`、`s7_per_image.csv`、特征诊断图与必要运行日志。S7 不要求半径一定有用；其成功标准是获得真实可复现的诊断，并能够区别“半径无额外信息”“方向混合”“先验或回写吸收”“数据集差异”等假设。若只有真实 Q/K 均值、没有成员/原型、注意力和任务输出，则不能标记 S7 完成。

## 4. S8：固定网格原型压缩的信息损失实验

### 4.1 核心问题与预算

固定网格不是错误本身；要检验同样数量的原型是否被分配到不适合的区域，以及一个 cell 内单类多模态是否导致变化信息丢失。先从真实 checkpoint 的同一 K/V 特征上离线比较，无需训练新网络；合成版用于验证机制和实现边界。

原型预算固定：32 是首要预算（每尺度 4 个区域×2类），224 为当前标准参照（64/16/16/16 个区域×2类）。可选 64（每尺度8个区域×2类）和128（每尺度16个区域×2类）用于预算曲线。Q 的启用尺度、K/V 投影、guide、每尺度 token 数、类配额、支持度规则及 readout 均固定。若实验改变每尺度配额则作为独立预算分配实验，不能混入主 2×2。

### 4.2 先做合成 sanity（S8a）

以 32 维 K/V、四尺度及与 S7 相符的半径/方向离散度为依据构造。固定场景和随机噪声，在所有方法间复用；每类至少 30 场景、3 seed，先小规模运行确认结果正确，再扩大。

| 工况 | 生成方式 | 验证目标 |
|---|---|---|
| 单模态、同方向 | 单一类方向+小扰动 | 自适应不应无条件大幅占优 |
| 等半径反向 | 两个相反/大夹角方向，各自成区域或交错 | 验证方向抵消与 OEM 无法区分等半径 |
| 多模态 | 同类2–4个方向、不同幅度 | 验证原型分配是否覆盖类内多模态 |
| 稀疏小目标 | 1/3/5%变化，局部小连通域 | 少数类是否被大区域稀释 |
| 噪声/伪变化 | 局部高范数非变化、独立时相噪声 | 不能只放大高失真噪声 |
| 边界混合 | 两类相邻或细条带、配准轻微偏差 | 验证空间边界/局部结构损失 |

同一场景中 K 与 V 应语义相关但不完全相同；另外构造 K 方向一致、V 多模态的压力工况，检验仅基于 K 选择划分是否足够。分配 p 使用独立预测误差（误检、漏检、软概率），GT 只评价；oracle p 仅 sanity。测试同预算、不同压缩率，以及方向不一致发生在空间可分区域与空间交错区域两种情形，后者可能无法由层次空间划分解决。

### 4.3 主对照（S8b）

| 实验臂 | 分配 | K/V 池化 |
|---|---|---|
| FIX-E | 固定网格 | 欧氏空间加权平均后 Lift（需要时） |
| FIX-H | 固定网格 | 当前 Lorentz 重心 |
| ADA-E | 欧氏失真驱动空间划分 | 欧氏空间加权平均后 Lift |
| ADA-H | 双曲失真驱动空间划分 | Lorentz 重心 |

这是候选机制对照，不是四个模型训练。必须使用同一 guide p、同一实际 z_K/z_V、同一归一化权重规则，控制每尺度区域数和类原型数。FIX-E 优先使用同一投影后的 z 直接均值，与当前无 bias 线性投影前的加权均值在精确算术中可交换；实际实现仍需 parity。两类原型按区域交替排列。对 FIX-H 先与真实基线 `manifold_keys_and_values` 数值核对。

该 2×2 中几何因素同时决定自适应代价与聚合算子，因此 ADA-H−ADA-E 是候选整体差异。若差异明显，额外固定 ADA-E/ADA-H 生成的同一 partition，交叉用 E/H 重心（`ADA-E/Hpool`、`ADA-H/Epool`），分别归因于分配与重心；S9 再隔离距离。不要将不同划分和不同重心的全部增益归因于某一公式。

### 4.4 最小可实现的自适应算法：成对区域层次划分

暂称 CDMP（Change-Aware Dispersion-Adaptive Manifold Pooling），仅作为候选机制，不预先宣称创新有效。初版用空间二分树，避免全局聚类、Python 逐像素循环、动态原型数及复杂路由。每个叶区域生成两个类别原型，保持总区域数和类排列不变。

给定区域 R、类别 c 的软 membership `u_i=p_i` 或 `1−p_i`，定义 `M=sum(u_i)`。

欧氏统计量：`S_E=sum(u_i z_i)`，`B_E=sum(u_i ||z_i||²)`；最优中心 `c_E=S_E/M`，区域总失真 `E_E=B_E−||S_E||²/M`。

Lorentz 统计量：`S_H=sum(u_i Lift(z_i))`，`a=sqrt(−<S_H,S_H>_L)`，中心 `c_H=S_H/a`。对于代价 `ell=2(cosh d_H−1)`，该中心精确最小化加权和，区域总失真为 `E_H=2(a−M)`。注意这里不是平方测地距离的 Fréchet 均值；不得将两种目标混同。用 FP64 验证公式与直接求和一致；真实 FP32 实现使用稳定的 `a−M=(a²−M²)/(a+M)`，只对浮点舍入负值使用合理容差。`M=0` 时不构造无意义中心，记录 mask/无质量；两几何臂采用一致的零质量策略。

利用父子区域的原始统计量可加性，计算所有 dyadic 区域的 S、M、B。不能将已归一化的子质心直接相加代替父区域统计。对每个候选水平/垂直二分计算失真下降：

`gain(R→R1,R2)=J(R)−J(R1)−J(R2)`。

默认类别均衡代价 `J(R)=E_change(R)/M_change_scale + E_background(R)/M_background_scale`（分母为该图该尺度的全局类质量，固定不随 region 变化；零质量类跳过）。E/H 使用各自对应的失真；这样避免背景像素数量天然占优。另保留总质量加权版本作为敏感性分析，不在 val 上事后选择结果最好的版本。首轮以 K 为划分依据，K/V 共用区域和 w；如果 K 失真改善但 V 不改善，才触发 K+V 联合代价诊断，权重仅在 train 子集设定。

算法伪代码：

```text
for each image and source scale:
    R_budget = token_budget_scale // 2
    init leaves = [full_scale_region]
    precompute additive statistics for eligible dyadic cells
    while number_of_leaves < R_budget:
        enumerate eligible binary splits of current leaves
        gain = parent_cost - sum(child_costs)
        choose largest gain (deterministic tie-break by region id and axis)
        replace that leaf with its two children
    order leaves deterministically by spatial position/tree id
    for each leaf:
        normalize p and 1-p independently
        pool K and V using exactly the same weights
        pool original source content using same weights for occupancy
        compute support by the specified prior rule
        append [change, background]
```

保证区域覆盖整张特征图、无重叠、没有丢失 token，每个叶区域至少1个像素；可以根据实际尺度设置最小 cell 尺寸，但必须保证预算可达。对于空间均匀区域出现 gain=0 时也按确定规则分裂至预算，不能让原型数动态变化。无须证明贪心全局最优；明确这是低开销候选。

若预算224下某尺度区域数较多，先复用预计算统计量、批量选择，避免每次重新扫描全像素。离线算法允许 CPU/FP64 参考；如果进入正式部署候选，再实现批量固定步数 GPU 算法并实测开销，不声称零参数就零延迟。若空间交错多模态证实为主要瓶颈，再考虑区域内软几何分配，而不是首轮同时引入全局聚类。

### 4.5 真实特征与评价（S8c）

对 S7 相同样本及 checkpoint 运行四臂，先32、再224；若计算负担较大先固定一库/一seed 完成无误的流程，再扩到 SYSU/LEVIR 与其余可用库。记录每个原型的区域边界、class id、权重、K/V/occupancy、support 与代价。真实部署推理不得用 GT 生成划分或原型。

评价须共用同一度量和统计权重，不能仅比较“E 的欧氏代价 vs H 的 Lorentz 代价”后判定谁更低。所有臂同时计算：欧氏重构误差、双曲平方测地误差、弦代价、方向余弦误差、类条件 V 重构误差；按类、尺度、区域、小目标、边界及全图汇总。另报分配熵/ESS、变化原型的 GT purity（分配加权正类比例）、背景纯度、各真实变化连通域的覆盖、原型间冗余与失真分位数。小目标覆盖应提前定义，例如分配质量集中到至少一个变化原型且重构误差低于固定 train 阈值；不以高 p 自证覆盖。使用 S9 的软注意力保真度检验实际价值。

主要对照关系：`ADA-E−FIX-E`、`ADA-H−FIX-H`（自适应机制效应），`FIX-H−FIX-E`、`ADA-H−ADA-E`（几何候选效应）；再报交互项 `(ADA-H−FIX-H)−(ADA-E−FIX-E)`。误差指标中负差代表改善，应在表格注明方向。

成功条件：相同原型预算、相同样本、相同下游条件下，至少对主要变化/弱变化分层得到一致失真下降，且 S9 证明改善不是只发生在几何指标上。如果 ADA-H 在自身优化代价下更低、但 V/任务输出无改进，则不能进入正式训练；如果 ADA-E 达到同等保真，应优先选更简单低延迟方案。

## 5. S9：完整软注意力保真度与下游反事实（决定是否改模型）

### 5.1 三类参照必须分开

1. **真实 checkpoint 原生压缩基线**：用实际运行的 grid、guide、support、temperature、scale bias、V 重心、occupancy、gate 与残差。验证诊断实现等于原 forward。
2. **同一原型上的距离/聚合反事实**：固定 K/V/occupancy/分配及先验，只切换 E/H 距离或 E/H 值聚合，用于解释几何独立作用。
3. **全量像素 K/V 参考**：用于测压缩保真，不是已训练最优模型或 F1 上限。全量和压缩的 softmax 基础质量必须明确，不直接将原型先验重复 N 次。

全量参考有两种合法口径，分别报告，不混在一起：

- 原生固定分配展开：对原生第 j 个原型定义先验质量 `b_j = support_j * exp(scale_bias_s) / n_s`，其成员归一化分配 `w_ij`。全量参考把每个原型展开为成员 `(i,j)`，用对应像素 K_i/V_i，logit 为 `−d²(Q,K_i)/(2τ²)+log(b_j)+log(w_ij)`，零权重 mask；同像素可分别属于 change 和 background。组质量满足 `sum_i b_j*w_ij=b_j`。这保持原生 prior 的总质量，可验证固定网格压缩误差。若各成员 K/V 与该组中心完全相同，展开与压缩在数学上应等价（readout 中 occupancy 也需同组重复），用于强制 sanity。
- 统一像素质量参考：比较不同 partition/预算时，定义共享、与区域无关的每像素类别质量，例如 `mu_i^+=p_i/N_s`、`mu_i^-=(1−p_i)/N_s`，乘上固定 query-scale→source-scale bias。新原型质量 `M_j=sum_{i in j}mu_i^c`，中心使用同一组归一化质量；压缩 logit 使用 log(M_j)+scale bias，不再额外除以原型数以免重复计数。全量参考为 log(mu_i^c)。这仅是质量守恒诊断口径，不等于当前 native support。必要时也可将固定基线的像素级 `b_j*w_ij` 作为统一测度再聚合至新区域，注明来源。两口径结果必须分列。

自适应候选在原生接口下的替换还需用同一区域内的原 `support_head` 输出均值（confidence 同原公式）、原 guide 计算 occupancy；源尺度 token 数按实际配额，保持 `[change,bg]` 顺序。若只想测试分配变化，额外用统一质量参照，区分 prior/occupancy 改变造成的影响。不要将先验修改当作压缩独立贡献。

### 5.2 实验矩阵：先最小，再按证据扩展

| ID | 只改变什么 | 固定什么 | 回答问题 |
|---|---|---|---|
| B0 | 无，原生基线 | 全部 | parity 和真实基准 |
| B1 | H→E 距离 | 同一 Q/K/V、τ、prior、V聚合 | 距离本身的作用 |
| B2 | H→E 距离，train上拟合温度/尺度偏置 | 同一Q/K/V及V聚合 | 差异是否可被简单欧氏校准吸收 |
| B3 | H→E 值聚合 | 同一注意力权重、K/V | V 流形重心的独立贡献 |
| B4 | 取消 context 残差 | 保留 local/detail 和其余模块 | 已训 HRA 实际是否改变预测 |
| B5 | 224/128/64/32 原型预算 | 同一来源、Q尺度、prior规则、几何 | 压缩率与误差关系 |
| B6 | FIX-E/H、ADA-E/H（S8） | 同预算、同注意力度量（优先用原生H） | 压缩方法的作用 |
| B7 | 原生/统一质量全量参考 | 明确相同 prior 总质量 | 压缩输出保真 |

条件性诊断（仅当 S7 指向相应机制）：OEM α=0/1/2，统一用 K 的径向权重对 K/V 聚合；K/V 来源 T vs D 时固定 Q、p/分配、先验和 readout，随后才测试内容自适应 guide；radius shuffle/flatten 时固定方向、尺度和先验，按图/尺度内无 GT 的随机置换半径，并保持范数统计或固定半径，分别观察方向和径向贡献。禁止根据 test F1 选择 α、τ、偏置或原型预算。半径置换是因果诊断，不是部署结构建议。

### 5.3 实施要点

- 距离 H 用真实 `pairwise_squared_distance`，E 用当前 `MatchedEuclideanContext` 的同坐标平方欧氏公式；保持数值精度与 τ 定义一致。
- V 重心使用真实 `ManifoldContext.aggregate`；E 仅替换为 `probability @ values`，V 数值相同。避免将 Log/Exp 额外插入产生其他变量。
- Q 不进行空间压缩。全量参考可按查询块 128–512 计算 softmax，key 不够显存时用在线 logsumexp/分块分子分母，确保全 K/V 的 softmax 归一化正确（不能每个 K 分块独立 softmax 再平均）。FP64 小例验证流式/一次性结果一致，实际 FP32 执行。
- 每个 query chunk 先生成完整 retrieved 和 retrieved_occupancy；拼回整张 feature map 后再运行 `mean_gate`、level、gate、残差等原 readout。不能在每个查询 chunk 内独立算空间均值。粗层 Q 与全尺度 Q 分开对照，保持原生 local/detail 分支不变。
- 原生展开参考中，`prototype_occupancy` 对每组成员复制用于严格 parity；若改用每像素 guide p，则属于额外 occupancy 变化，应另报。统一像素质量口径可用每像素 p、压缩组对应的加权 p 或当前 guide(pool_content) 二者分别作为固定定义/原生读出变体，不能无说明混用。
- 可通过诊断专用 wrapper 把替换后的 enhanced features 送入冻结 DCR/共享头，记录同一 checkpoint 的反事实预测。由于权重未适配新算子，反事实变好是候选证据，变差不能证明重新训练后必然无效。无 HRA 的 CTRL 为训练对照，不能通过在其上随机插入 HRA 生成公平比较。

### 5.4 必须报告的指标

| 层面 | 指标与注意事项 |
|---|---|
| 距离/logit | row-centered RMS、maxabs、相对跨度、逐查询 Spearman、top1一致/翻转、topk重叠 |
| 注意力 | JS divergence、L1/TV、熵、有效原型数量、变化/背景注意力质量、尺度注意力质量 |
| V 聚合 | 绝对 RMS、相对 L2/RMS、余弦相似度、空间变化量 |
| 回写 | gate与原基线差异、update/残差 RMS、残差相对原特征、level/detail分支 |
| 预测 | 主输出 logit/prob 差、二值翻转率、TP/FP/FN/TN、验证集 Recall/Precision/OA/F1/IoU/Kappa |
| 分层 | 小变化面积、多目标、边界/内部、全背景、弱变化和高FP区域的上述指标 |
| 效率 | 实际运行时间、峰值显存、原型构建与检索分项时间；全量只作参考 |

如果注意力的 K 数不同，不能直接对两个概率向量计算 JS；先对全量注意力按候选 partition 求和，得到同组原型质量再比较，或统一映射到像素/尺度/类别。若采用软分配，按同一分配展开/归并规则，防止重复计数。相对误差示例：`||O_new−O_ref||/(||O_ref||+eps)`；近零参考另报绝对误差与数量。报告逐图和全体像素聚合，不让少量大目标支配结论。边界宽度可预设 1/3/5 px，按原始256² GT 计算；小目标面积阈值先在 train 上确定（可复用既有 <1k px 分层作为参考），同一标准应用所有臂。

预测阈值始终 prob>0.5，不为反事实优化阈值。F1/IoU 由累计混淆矩阵计算，同时保留逐图配对结果；bootstrap 按图或原始场景重采样并重算目标指标，不能把像素视为独立样本。单 seed 的 val 反事实仅是诊断，不能宣称稳定的最终测试增益。

### 5.5 S9 单元检查与运行次序

1. 原生诊断 wrapper 与实际 forward 输出一致；K/V 原型数量、尺度标签、support、occupancy 排列与实际实现一致。
2. 同一距离、同一 prior、同一聚合的 no-op 必须一致；人工不同方向/半径/权重案例应产生预期非零差异；不能用随机噪声改变输出充当机制有效性。
3. 全量参考展开在组内 K/V 相等且 occupancy 对应时应与压缩基线等价；分块/一次性结果一致；注意力行和为1、无 NaN/Inf。
4. S7 样本中的 8–16 图运行所有基础臂；确认无错后先 SYSU/LEVIR 的固定 val 清单；其他可用库按同一协议补充。
5. 先 B0–B4，再 B5/B7，再 B6。若 B4 显示 context 残差影响很弱，继续分析 gamma、gate、support 与训练适配，不直接花大量时间扫描自适应算子。若全量参考与原生压缩预测差异明显，也应确认是否来自 prior/occupancy，而非直接宣布压缩瓶颈。
6. 记录原型构建与注意力耗时、显存。对候选结构的部署效率不能用 MATLAB CPU 耗时推断；若进入下一阶段，在同 GPU、batch1、256²、FP32（或项目规定精度）、充分 warmup、同步测量下报告 latency/FPS、峰值显存、Params、MACs/FLOPs（注明逐元素几何运算是否纳入）。当前只作诊断，不修改部署图。

产物：`s9_per_image.csv`、`s9_attention_metrics.csv`、`s9_prediction_metrics.csv`、`s9_budget_curve.csv`、`s9_ablation_summary.md`、固定样本预测/残差可视化以及完整运行日志。S9 完成标准是能够回答几何、压缩和读出是否对真实任务输出产生影响，而不是要求任何臂一定涨分。

## 6. 后续条件性实验：S10 / S11 / S12（不提前大规模展开）

### 6.1 S10：几何适用条件

触发条件：修复后的 C2/C3 与 S7/S9 之间仍无法解释 E/H 差异，或真实数据呈现某种几何特征但当前合成场景未覆盖。复用 S8a 的场景生成器，不另建复杂框架。

正交控制：径向标签相关性（正相关、负相关、无关、真实与伪变化都大）、方向模态数（1/2/4）、方向分离角、半径离散度（以 S7 实测为中心，附极端 sanity）、变化比例（1/3/5/10/20%）、独立时相噪声、空间聚集/交错。先选 S7 最接近的两三个工况和代表性反例，而非全因子爆炸。固定 Q、K/V 来源与分配，分别测试 E/H 距离、E/H 压缩、OEM、ADA-E/H；范数、余弦、欧氏温度校准为必要简单对照。若双曲仅在远离真实模型分布的极端工况获益，不作为当前模型创新依据。

### 6.2 S11：自适应层次池化进入候选实现

触发条件：S8 的固定预算下 ADA-H 或 ADA-E 明显改善真实变化/弱变化的 K/V 失真，且 S9 至少在真实 retrieved、readout 或 val 任务指标上得到一致支持。S11 将 S8 的离线算法变成简洁可训练模块：固定 token 预算、批量 dyadic 统计、确定性分裂、同一 K/V 分配、同步 occupancy 和 support、保留完整启用尺度 Q。离散 split 索引本身不可导，不能宣称端到端对索引可微；被选区域的聚合及特征路径应保留梯度。是否需要软分配另经证据决定。

如果 ADA-H 优于 FIX-H 但与 ADA-E 相当，应先做更简单的 ADA-E，不能把自适应分配的共同收益包装为双曲独立贡献。若 ADA-H 额外获益，最小训练矩阵为 FIX-E/FIX-H/ADA-E/ADA-H + 无HRA CTRL，同一主干、同预算、同 prior、同训练协议、配对 seed；必要时先做同一 partition 交叉重心的消融，避免混淆。正式训练仅在用户授权后开展，至少优先 SYSU/LEVIR 两库配对，最终四库测试、效率与折叠检查按项目规则执行。

### 6.3 S12：流形卷积/局部结构压缩

触发条件：S7/S8 表明主要损失集中在边界、局部邻域和空间结构，空间划分无法有效解决，或 S11 在同预算下保真不足。先用局部距离引导重加权池化（空间位置+几何相似）和欧氏/双曲匹配对照，不直接堆复杂流形卷积。若确有必要，比较 Pool-E/H、Conv-E/H（相同输出 token 数、尽可能匹配参数与 MACs）、局部 Geo-Pool-H。可学习卷积使用独立合成 train 或真实 train 训练，val 评价；随机未训练卷积不代表方法能力上限。流形卷积是规则图像网格上的流形值特征处理，而非假定图像坐标本身是双曲空间。

## 7. 决策表：根据结果决定下一步，而不是预设双曲必胜

| 实验结果 | 决策 |
|---|---|
| C2修正后距离差异增大，但真实 S9 V/readout 不变 | 仅证明几何有数值差异，不支持立即修改模型 |
| S7半径无独立信息，OEM也无真实收益 | 暂停 OEM、径向重锚、单纯扩大半径 |
| S7真实径向信息明显且FN改善不伴随FP放大 | S9做一次 OEM/范数匹配对照，之后才决定是否训练 |
| 固定压缩高失真，ADA-E/H 均显著改善 | 研究自适应分配，优先复杂度更低的有效版本 |
| ADA-H在共同评估指标和实际输出上优于ADA-E | 有理由进入S11双曲自适应候选，并正式训练验证 |
| ADA-H只改善其自身弦代价 | 不构成任务价值，先检查V信息和检索/回写 |
| 32原型与224的实际任务输出近似、效率更好 | 优先保留精简预算，避免为几何指标增加复杂度 |
| 32明显丢失小目标，224改善 | 优先同预算自适应分配或中等预算，量化效率代价 |
| B4显示HRA残差对任务几乎无影响 | 优先诊断训练、门控、support、任务梯度与内容；不直接堆新池化 |
| 主要是边界/局部空间结构损失 | 触发S12，建立同容量欧氏卷积对照 |
| 无真实几何独立收益且欧氏更轻 | 接受当前几何假设未成立，保留有效变化感知机制或精简HRA |

判定原则：不设置“top-1 翻转率小于10%就关闭几何”之类未经论证的硬门；不把合成 AUC 的百分点和真实 F1 的历史波动混比较。主对照报告配对均值、效应方向、95% CI、各库/seed/尺度一致性和实际计算开销。CI 包含0表示证据不足，不等于证明两者完全等价；若需要主张等价，应预先规定有实际意义的等效区间并采用相应检验。正式训练效果门限遵循当轮预注册协议，历史噪声仅用于参考。离线候选选择依据 train/val，不使用 test。

## 8. 执行清单与最终交付

### 8.1 本轮执行清单

- [ ] 查看当前 Git 分支、项目规则与活动训练状态，确认不覆盖 runtime。
- [ ] 建立 V3 仿真目录，保留 V1/V2 与旧结果。
- [ ] 修正 C2 每 token 范数/随机增益/CV/一致率/JS 命名与 support 生成逻辑。
- [ ] 修正 C1-C6 的真实坐标、温度匹配及报告数值；补关键维度单元检查。
- [ ] 修正 C3 共享原型、同场景 bootstrap、数据生成及固定 Q 的内容因子对照。
- [ ] 修正 R1/R2 的 K/V 缩放、池化顺序、CV 和统计分层，重跑日志。
- [ ] 输出 V3 逐条纠错报告，更新旧结论引用，明确哪些结论撤回。
- [ ] 选取真实 checkpoint 与其实际运行源码，固定 train/val 清单；完成原生前向 parity。
- [ ] 完成 S7 半径/方向/分配/原型/先验/回写诊断（至少两个可用数据集优先）。
- [ ] 完成 S8 合成 sanity、真实特征固定/自适应同预算四臂，计算共同失真指标。
- [ ] 完成 S9 真实软注意力、全量参考、几何/压缩/回写反事实，记录预测与效率。
- [ ] 汇总所有修复后的实际数值、失败及未执行项，按第7节选择是否触发 S10/S11/S12。
- [ ] 按项目约定更新 README/STATE 与仿真索引；仅提交允许的源码、文档及轻量指标，不启动未经授权的正式训练。

### 8.2 推荐交付目录

```text
docs/simulation/
  hyperbolic/                     # 旧版保持原样
  hyperbolic_v2/                  # 旧修正版保持原样
  radius_semantics/              # 旧版保持原样
  radius_semantics_v2/           # 旧修正版保持原样
  hyperbolic_v3/                 # C1–C3 修正、结果及纠错报告
  radius_semantics_v3/           # R1–R2 修正、结果及样本清单
  README.md                     # 若已存在则更新，统一各版本状态
  S7_S9_REPORT.md               # 真实特征、压缩、软注意力综合结论
tools/simulation/               # 仅建议，优先复用项目现有工具
  s7_capture.py                 # 真实模型提取和前向 parity
  s8_compression.py             # 同预算压缩离线实现与评估
  s9_retrieval.py               # 完整注意力与预测反事实
  common.py                     # 仅共享必需逻辑，不堆框架
outputs/.../analysis/simulation/ # 实际输出根依项目规范
  manifests/ samples/ logs/ tables/ figures/ feature_chunks/
```

以上脚本名为实施建议，不是仓库已经存在的可执行入口；实际完成后在 README 写入真实命令及环境，不提供无法复现的伪命令。每一阶段输出简洁说明：研究问题、数据和源码、控制变量、结果表、异常、结论状态及下一步。综合报告至少明确回答：

1. 修正后的 C2/C3/R1/R2 是否改变旧结论？哪些原始数值不再有效？
2. 真实训练后的半径是否提供 guide 之外的判别信息？方向和池内混合程度如何？
3. 同预算下自适应分配是否优于固定网格？欧氏和双曲的独立差异是什么？
4. 压缩/几何差异能否传递到 V 聚合、残差与预测？影响哪些错误类型？
5. 是否有必要开发 S11 或 S12？如果没有，是否应该保留欧氏有效机制或简化 HRA？

## 9. 本文依据与局限

- [GitHub 审查版本仿真目录](https://github.com/YuqiWang-code/CASA-CD/tree/0d9cffd391239329e81f57144e5a77b248871986/docs/simulation)
- [V2 CORRECTIONS](https://github.com/YuqiWang-code/CASA-CD/blob/0d9cffd391239329e81f57144e5a77b248871986/docs/simulation/hyperbolic_v2/CORRECTIONS.md)、[V2 README](https://github.com/YuqiWang-code/CASA-CD/blob/0d9cffd391239329e81f57144e5a77b248871986/docs/simulation/hyperbolic_v2/README.md)
- [C1 log](https://github.com/YuqiWang-code/CASA-CD/blob/0d9cffd391239329e81f57144e5a77b248871986/docs/simulation/hyperbolic_v2/results/log_c1.txt)、[C2 log](https://github.com/YuqiWang-code/CASA-CD/blob/0d9cffd391239329e81f57144e5a77b248871986/docs/simulation/hyperbolic_v2/results/log_c2.txt)、[C3 log](https://github.com/YuqiWang-code/CASA-CD/blob/0d9cffd391239329e81f57144e5a77b248871986/docs/simulation/hyperbolic_v2/results/log_c3.txt)
- [R1 log](https://github.com/YuqiWang-code/CASA-CD/blob/0d9cffd391239329e81f57144e5a77b248871986/docs/simulation/radius_semantics_v2/results/log_r1.txt)、[R2 log](https://github.com/YuqiWang-code/CASA-CD/blob/0d9cffd391239329e81f57144e5a77b248871986/docs/simulation/radius_semantics_v2/results/log_r2.txt)
- 上一轮《CASA-CD：双曲几何与原型压缩仿真实验完整执行方案》（2026-11-26）；[HypRAG 官方实现](https://github.com/Graph-and-Geometric-Learning/HypRAG)（OEM 公式按此前已核查的官方代码口径）。

本文件只完成源码审查后的执行设计。MATLAB 修复尚未实际运行，S7–S9 的真实 checkpoint、GPU 队列、最终数值及耗时尚未由本次对话核验。样本数量、目录建议、初始压缩算法及运行次序为本轮设计默认值，可依据实际可用资源调整并在运行记录中说明。不得把本方案中的假设、伪代码、建议阈值或候选机制写成已取得的实验成果。

**本轮核心：先消除错误的几何证据，再用真实训练特征验证原型压缩是否造成任务信息损失。只有确认损失存在、修复能改善实际检索和下游预测，才进入新模型结构开发。**
