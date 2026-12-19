# CASA-STRAC / Run1：源码、模型设计与预检审核意见

审查日期：2026-12-01  
仓库：YuqiWang-code/CASA-CD  
审查版本：[8eb8c34a974394ad71ba174fab28c96f2e190025](https://github.com/YuqiWang-code/CASA-CD/commit/8eb8c34a974394ad71ba174fab28c96f2e190025)  
基准：Run13 诊断提交 `a8875c6`；本轮协议 `casa_strac_run1_v1`；已同步预检报告。  
用途：供 Codex 直接修改、复检与冻结源码。本文不授权启动正式训练，不直接改动仓库。

## 1. 总体审核意见

**模型设计方向通过；当前代码尚不满足正式训练准入条件。**

新结构正确响应了 Run13 的主要失败原因：取消粗 logits 的独立直通路径，恢复多通道语义融合，引入原图像素级差分和亚像素预测，同时把双时相结构重参数化放在注意力 V 构造内部，而不是与注意力无关地堆叠一个局部分支。没有必要重新设计整个 STRAC，也不建议恢复 HRA-LSD、双曲空间或增加其他注意力模块。

但本次发现一个明确的正式训练启动错误：`GuideContext` 没有 `geometry` 属性，而 `train_CASA.py` 无条件读取它。LEGACY 和 REFINE 会在创建训练 manifest 时失败。已有 20 项预检使用独立训练循环，未覆盖这一真实 CLI 路径。此外，梯度审计误用 BCE、诊断时相索引错误、判别性工具未实现其声称的细粒度诊断、裁决门限与协议不一致。以上均应修改；不要仅依据现有 `readiness.json` 启动训练。

本轮已具备值得验证的研究假设，但尚无正式训练结果，不能宣称提升小目标、边缘 F1 或整体精度，更不能声称 SOTA。结构方面应保留目前的主要机制，先完成针对真实风险的最小修改和诊断；对于未经训练证实的设计风险，以可否定的检查约束，而不是继续凭推测增加算子。

## 2. 审核依据、已完成工作和证据范围

本次通过 GitHub 读取最新树及相对 `a8875c6` 的四次提交，重点核查 `models/model/casa_net.py`、`fine_refine.py`、`layers/{strac,compress_kv,temporal_spatial_rep,diff_guide}.py`、`models/test_strac.py`、`models/train_CASA.py`、Run1 的协议、配置、预检、验证、启动、比较、benchmark、诊断工具及状态记录。旧 TAR/DCR、MobileNetV2 和重参数化函数沿用既有实现。冻结 runtime 的 base commit 为 `ec09254`，预检报告称最终树与其 34 个文件的实际清单一致；本次没有服务器 SSH、权重或原始 readiness 文件，不能独立复核该一致性、复跑 CUDA 或确认当前 GPU 状态。以下实测数字均来自仓库预检报告，不是我的独立实测。

| 审查项 | 记录/结论 |
|---|---|
| 活动源码 | HRA-LSD、Lorentz 运算与旧单测已移出当前模型树 |
| 实验矩阵 | LEGACY、REFINE、STRAC_FIXED、STRAC_PLAIN、STRAC_FULL；SYSU/LEVIR；2334/2335；20 jobs |
| 静态单测 | 仓库记录 CPU 33 项、服务器 33 项通过 |
| 真数据预检 | 20 个 arm/dataset/seed 实例，batch32，每项20步 + 全量 val；记录通过 |
| 折叠 | CUDA 随机初始化检查约 1.19e-7–2.09e-7，记录二值差0；不是已训练权重折叠证明 |
| 正式训练 | STATE 与预检报告均写明未启动；没有正式 TEST 可用于精度结论 |

| 臂 | 训练参数 | 部署注册参数（当前口径） | 预检峰值 allocated MiB | 典型步时 |
|---|---:|---:|---:|---:|
| LEGACY | 2,072,276 | 2,025,667 | 9,522–9,530 | 166–185 ms |
| REFINE | 2,079,594 | 2,030,422 | 11,088–11,093 | 213–227 ms |
| STRAC_FIXED | 2,096,540 | 2,042,758 | 12,585–12,594 | 273–293 ms |
| STRAC_PLAIN | 2,092,060 | 2,042,758 | 12,454–12,456 | 289–291 ms |
| STRAC_FULL | 2,096,540 | 2,042,758 | 12,677–12,678 | 294–298 ms |

FULL 相比 LEGACY 部署注册参数仅增加17,091，约0.84%；相比 REFINE 增加12,336。但训练峰值 allocated 比 LEGACY 高约33%，步时约为1.6–1.8倍。新增参数少并不代表推理开销小。当前未见训练后 batch1 实测延迟与完整计算量。

## 3. 模型结构与科研设计审核

### 3.1 整体数据流：保留

```text
A,B: [B,3,256,256]
  ├─ shared MobileNetV2
  │    ├─ S_A/S_B: [B,16,128,128] → 双向 BiTemporalSpatialRep → T0: 32@128²
  │    ├─ F1_A/F1_B: 24@64² ─┬─ K1 与 V1 的局部原型
  │    ├─ F2_A/F2_B: 32@32² ─┼─ K2 与 V2 的全局原型
  │    └─ F1..F4 → cg TAR → DCR d1..d4, 64ch@64/32/16/8²
  │                       ├─ TAR difference → DiffGuide → G1/G2（压缩分配）
  │                       └─ shared P_sem(d1,d2) → S1/S2, U=up(S1)
  ├─ |A-B| → PixelUnshuffle(2) → 12@128² → PW12→16 → R
  └─ Q_A/Q_B = LN(P_Q(LN(stem), U, coord)) → 32@128²（不压缩 Q）
         Q_A → K_B / V_AB；Q_B → K_A / V_BA
         每窗 8 local + 32 global KV，4 heads×8 dims
         平均两个方向 → P_O → C: 32@128²
  SSR: Concat(U32,T0_32,R16,C32) → PW112→32 + BN + SiLU
       → RepLocalBlock(32) → PW32→4 → PixelShuffle(2) → logits256²
  d2/d3/d4 → 共享辅助预测头 → 上采样为三个辅助预测
```

REFINE 删除 C 的32个输入列和注意力参数；LEGACY 恢复旧 FineRefine 的粗预测残差；FIXED 与 FULL 仅分配策略不同；PLAIN 与 FULL 仅 V 的源时空块训练分支不同。五臂具备基本的归因条件。注意：PLAIN 仍有同样的双向 concat 时相建模、空间深度卷积、identity 残差，T0、TAR、DCR、SSR mixer 也仍使用重参数化；不能说它完全去除了重参数化或双时相建模。

### 3.2 SSR：这是本次最重要的改进

旧结构 `up(coarse_logit)+fine_residual` 容许细节路径被忽略；Run13 的固定权重消融已显示这种风险。新结构直接在 128² 特征上生成4个相位 logits，PixelShuffle 后以原图标签监督。取消旧直通与零初始化末端，从结构上消除了旧粗 logits 的独立绕行路径；这比将 HRA 换成另一个末端残差更合理。

`R` 使用 `PixelUnshuffle₂(|A-B|)`，原始3通道差分以12通道保留每个2×2子像素的相位，不依赖额外全分辨率卷积。它提供了浅层 stride2 之外的原图证据，尤其适合 1–16 px 目标。输入是标准化 RGB，差值仍按通道标准差缩放；它不具备光照、配准不变性，不能直接等同于真实变化。后续 12→16、112→32 和空间混合都可能丢掉这些相位信息。PixelShuffle 是排列而非自动边缘恢复，因此当前尚不能确认小目标和边缘效果。

**结构决定：保留 SSR 主体，不添加边缘专用 loss、额外全分辨率 CNN 或额外门控。** 必须补相位与任务贡献验证：用独立1/2/4/16 px 合成变化（四种奇偶相位）测试 unshuffle 的顺序和 R 到最终主损失的梯度；真实 val 上按原图组件面积、边缘及近邻背景统计 `no_R`、`no_T0`、`no_U`、`no_C` 的差别；记录四个输出通道各自的梯度与 phase-specific FP/FN，以及预测在 2×2 网格边界上是否出现周期性伪影。只验证 PixelShuffle 与 PixelUnshuffle 互逆不足以证明完整 SSR 保相位。

SSR 虽取消粗 logits 旁路，但 U 本身仍可经融合头承担全部任务；因此仍可能忽略 T0/R/C。禁止用“没有旁路”作为各分支一定有效的结论。应使用训练后的 best/last 反事实及配对训练对照验证。若 REFINE 不能比 LEGACY 改善小目标和 BF1，应先处理细节路径，不把 STRAC 的复杂注意力作为补救。

### 3.3 STRAC 的 Q/K/V：主体正确

- Q：完整双日期128²位置，每方向16,384 token；共享投影，输入 stem + U + 坐标，通道 LN。
- K：各日期单独的浅层外观与坐标投影，两个尺度独立 K 投影，压缩后 LN。
- V：每级共享的 `TemporalRep1x1 → SiLU → RepDW3 → SiLU` 在两个日期方向构造配对变化表征，再与该级 DCR 语义拼接投影。V 与 K 使用同一原型分配。时空重参数化真正参与注意力值表示，不是独立无关组件。
- `to_cells`、`local_windows`、`q_windows`、`undo_q_windows` 的布局和映射正确；64² 的 4×4 cell 与 128² 的16×16 query 窗对应2×2 cell，32² 的8×8 cell 全局可访问。
- `scaled_dot_product_attention` 的默认缩放是 1/sqrt(8)，代码没有重复缩放。两方向 cat 到 batch 维的顺序一致；平均方向不等于整网 A/B 交换不变，因为 cg TAR 及其 DCR/guide 的条件可能顺序相关。

**不需要改变 Q/K/V 主体，不需要把 SDPA、softmax、LayerNorm 或动态压缩强行折叠成卷积。** 对称的是在固定相同 U、S、G 条件下的双向 STRAC 以及 T0；整网交换一致性应在真实训练后单独测量。相同输入 A=A 时 R 确为0，但 T0、V、TAR 的内容支可非零；二值分割预测不必在随机权重下为0，训练后应关注同图假变化率和置信度。

### 3.4 压缩分配：机制成立，但不能把原型直接称为真实变化/背景

`compress_kv.py:32–52`：每个 cell 内 guide 减均值、除带下限的局部尺度、截断 ±3，分别 softmax(z) 和 softmax(-z)。两个原型使用共享位置权重。常量 guide 产生两个完全相同的均匀原型，这是定义所致而非数值 bug。相对高/低变化证据在全变化或全背景 cell 内同样被强制产生两个原型，绝对变化强度已被减均值消除。细小物体如果 guide 在64²/32²没有定位到它，注意力不能凭空恢复；依赖完整 Q、T0 和原图 R 保底。

现有随机诊断 entropy 约0.845/0.896、分配 L1 separation 约1.37/1.35，仅说明权重不同，不表示两个 K/V 向量不同，更不表示它们对 GT 变化有判别性。`fixed_assignment` 初始 logit 差约 3.9e-6 也不能直接证明压缩失效。初始化时投影、guide、语义均未训练。

**保留现有两原型压缩，不加新的温度、top-k 或硬阈值。** 正式训练前补梯度、合成稀疏变化和实际 guide 目标口径检查，正式训练后用 GT 面积占比仅做分析：分别统计全背景/混合/全变化 cell 的 w+ 与 w− 加权 GT 占比（delta）、加权特征距离、质心位置、分配熵、participation、K/V 原型距离和余弦相似度，并报告两个尺度。需要比较正确分配、固定棋盘、均匀、随机打乱分配的配对预测。若训练后 w+ 与 w− 没有形成任务相关区分，或者 FULL 与 FIXED 无稳定差异，则不能声称变化感知压缩有独立收益。

### 3.5 局部与全局的竞争：实际设计风险，不能忽略

`strac.py:159–179` 把8个 local token 与32个 global token 拼接后共同 softmax。若各 score 相等，则全局 attention mass=32/40=80%，局部仅20%。这一先验来自 token 数量而非图像内容。若最终全局长期占主导，STRAC 可能仅重复 U/S 提供的粗语义，不能支持局部细节。固定局部窗口无相邻窗口 halo，窗口边界的细节可能不连续。

本次不建议仅凭这个解析例子修改主体或强制人为设置50/50权重；数量不均不代表训练后实际权重必然不均。应补**真正的 attention mass** 诊断：固定验证样本上复算 `softmax(QK^T/sqrt(8))`，按头、方向、尺度、原型类型、GT 小目标/边缘/背景汇总，不在正常训练显式 materialize 全注意力矩阵。与 `local_only/global_only`、固定分配及窗口边缘/内部差值结合判断。若真实 checkpoint 显示局部证据持续被压制且局部反事实有贡献，下一轮只比较预注册的一个改动：在 joint softmax 对 global logits 加 `-log(32/8)` 常量，抵消等分数下 token 数量先验；用相同 token 数和同臂实测 SDPA 后端/延迟。此为后续假设，不是本轮必改架构，也不预先声称提升。

### 3.6 时空结构重参数化：折叠公式通过，训练收益待证明

既有 `TemporalRep1x1` 对 concat、sum、signed-diff 的线性分支在 eval 中可组合：

```
W_A = W_c,A + W_s - W_d; W_B = W_c,B + W_s + W_d
b = b_c + b_s + b_d
K_DW = K_3 + pad(K_1x3) + pad(K_3x1) + alpha*I
```

BN 折叠使用 FP64 合成后 cast，SiLU 在每个可折叠组之外。两个方向同批计算，共享 BN，顺序合理。FULL 与 PLAIN 的部署注册参数相同是预期结果，训练参数差4,480；能否因训练期多分支取得增益，由两者正式对照检验，而不是由折叠证明推出。若 FULL 未超过 PLAIN，应优先保留更简洁的训练方式。注意旧 LEGACY 的 FineRefine BN 继续保留，这是历史数值问题的明确兼容措施，不等于整网所有 BN 已折叠。

### 3.7 设计感、复杂度及可投稿性

当前贡献宜表述为两项：① 保留相位的多源语义细化解码 SSR；② 时空重参数化构造 V 的变化感知双向跨层压缩 KV 注意力 STRAC。两者分别解决高分辨率读出失效和上下文证据选择问题，有合理分工。不要再把普通 PixelShuffle、QKV、结构重参数化本身包装成首次提出，也不要把五臂实验解释成已经证明所有内部子机制。

注意力理论核心开销（单张双日期、4头×8维）为 `2 × 32768 × 40 × 32 = 83,886,080 MAC`（QK 与 AV 两次矩阵乘，约0.1678 GFLOPs，按 2 FLOPs/MAC）。尚不含 Q/K/V/Out 投影、池化、坐标、归一化、softmax、其他网络。独立全展开注意力权重为 `32768×40×4=5,242,880` 个元素/图（FP32约20 MiB）；B32约640 MiB，chunk/融合内核能改变实际峰值，但不改变公式的乘加数。实际需用真实部署图测量，不得把低参数等同于极轻量计算。

## 4. 需要修改的代码（不分级，所有明确问题均修复）

以下按依赖关系列出，不做 P0/P1/P2 分档。仅给出代码修改意见，不直接提交仓库。

### 4.1 正式训练接口缺失：GuideContext.geometry

位置：[diff_guide.py:35–67](https://github.com/YuqiWang-code/CASA-CD/blob/8eb8c34a974394ad71ba174fab28c96f2e190025/models/model/layers/diff_guide.py#L35-L67)；[train_CASA.py:425–531](https://github.com/YuqiWang-code/CASA-CD/blob/8eb8c34a974394ad71ba174fab28c96f2e190025/models/train_CASA.py#L425-L531)，另见593行。

`DiffGuide.geometry` 是内部 guide 的属性，不是 `GuideContext.geometry`。`CASANet(module='legacy'/'refine')` 持有 GuideContext，正式入口无条件读取 `model.context.geometry` 写 manifest/arch，必然触发 AttributeError。已有预检没有走该代码。

最小修改：

```python
class GuideContext(nn.Module):
    mode = 'guide'
    geometry = 'none'
    ...
```

同步修正结构描述：`STRACContext.geometry` 应记 `euclidean`（或统一用 `none` 表示无特殊几何，另有 `mode='strac'`）；不要将 `compressed_kv_cross_attention` 当作几何类型。`GuideContext.axis_report` 用 `geometry=self.geometry`，`STRAC.axis_report` 补 `kv_tokens=544`（每方向每图唯一 KV 数）、`prototypes_per_cell=2`、`positions_per_cell=[16,64]`、`grid_sizes=[16,4]`；`tokens_per_cell=[16,64]` 语义错误。训练日志以 `model.module == 'strac'` 或 context mode 决定是否输出注意力诊断，不再以非 none 几何判断。`reliability_prior` 只在 change KV 时标为 guide，fixed 必须写 fixed checkerboard；guide 文档不得再称所有臂都训练专用，FULL/PLAIN 的 predict 需要 G1/G2。注意普通臂 guide 仍有辅助监督。

验收：真实生产参数构建五臂并完整执行 manifest/arch/evaluation manifest 创建；断言各臂结构字段和 CLI 一致；不接受仅实例化模型通过。

### 4.2 预检没有运行生产训练协议，导致已通过报告不能证明训练入口正确

位置：`train_scripts/CASA-STRAC/Run1/prepare.py:130–205,235–300`，`validate.py:230–263`，`config.py:166–177`，`run_one.py:24–36`。

直接问题：`prepare.preflight` 自建 Adam(lr=5e-4)，未用正式 `make_optimizer` 的参数分组、betas/eps、weight decay 和 warmup/poly；workers=2 而正式=1；只设 torch seed，没有一致的 Python/NumPy/CUDA/loader seed 和 TF32 配置；`context_kwargs` 未传 context_seed，默认2333，而正式 CLI 是各自2334/2335。报告中的20步 F1 不是训练协议的可比结果，显存/步时也需要按同协议复测。生产 val 与短训完成时均有 full val，但预检未测试保存、恢复、正式 manifest 等路径。

修改：

```python
# config.context_kwargs
options = dict(module=spec['module'], tar_variant='cg',
               decoder_variant='reparam', context_seed=seed_for(arm))
# prepare.preflight 使用生产相同初始化/seed、训练 loader、make_optimizer、
# scheduled_base_lr、training_losses 和 dtype/TF32 配置。
```

具体要求：将正式训练入口的初始化、训练单步和 epoch 保存拆为可直接复用的小函数（不另建兼容训练器）；`prepare` 调用同一函数。20步使用完整40K的 schedule 分母，不能把学习率周期压缩成20步；每个臂用对应 pretrained 权重、真实 train batch32、正式种子与 workers1，真实 val 全量。预检目录独立；短训权重绝不进入正式训练。增加一次真实 CLI 路径的集成 smoke：使用隔离的 train/val 小数据 fixture 验证完整 epoch、manifest、best/last、加载恢复、val、日志生成；只使用合成 test fixture 或只走 val 模式，不读真实 test。不要通过把正式协议的 `max_steps` 偷改成20并保存到训练目录来实现。

`prepare` 的通过条件必须检查完整20项、步骤数、有限 logits/loss/grad、同协议配置、已训练折叠、峰值显存与真实 val 数量；现在 `passed=True` 基本只因没有抛异常且 allocated 未超预留，覆盖不够。旧 readiness 作废，用新版本的真实预检产物替换，冻结 runtime 后使用项目现有 manifest 一致性检查（不另造哈希体系）。若重跑失败不得继续使用旧 readiness；`pipeline` 必须验证新版本协议、全量 jobs 和非 skipped 的预检记录，且使用实际对应的冻结树，不只检查 passed 字段。`run_one.py` 若既有 log/last 又未获准 resume，应拒绝而非先以 w 打开日志；恢复需严格匹配当前协议，缺 last 的失败任务保留旧日志，不自动重跑覆盖。

### 4.3 梯度验证把 logits 当成 probability

`validate.py:251–257`：`model(..., return_aux=True)` 返回 logits，但当前执行 `F.binary_cross_entropy(outputs[0].clamp(1e-6,1-1e-6), target)`，负 logits 与大于1的 logits 被截断，产生人为零梯度。`test_strac.py:431–466` 的 `binary_cross_entropy_with_logits` 才是正确形式。该错误使 validate 的梯度量级不可信，但并不表示正式 `training_losses` 有相同错误。

替换为生产损失，并额外拆 primary-only 与 guide-only 两次反向（独立 forward、清零梯度）：

```python
logits, auxiliary = model(a, b, return_aux=True)
loss, main, aux = training_losses(logits, auxiliary, target)
# 对独立 forward 的主预测直接使用 BCEWithLogits + Dice；不加 guide loss。
primary_bce = F.binary_cross_entropy_with_logits(logits[0], target)
```

检查不能只要求任意参数最大梯度>0。需分别记录 `fine.sem/local/raw/fuse` 的 U/T0/R/C 列、`fine.mix/out` 的四相位、`q_proj`、`k_proj1/2`、`v_rep1/2` temporal concat/sum/diff 与 spatial 3/1×3/3×1、`v_proj/out`、guide 的主任务梯度及辅助梯度。按参数 RMS 与更新比报告；零初始化的辅助分支允许第一步为0但在少步内应有合理任务梯度。FIXED guide 的主任务梯度预期为0（没有分配通路），change FULL/PLAIN 需在非退化 guide cell 上证实梯度可达；不要把 guide BCE 的非零梯度当成压缩分配有效。为每个核心投影单独做 no-op/扰动检查，而非同时扰动多个投影和 SSR（当前 `check_no_op_guard` 的整体差不能证明每条路径可达）。对同 seed 的 FULL/FIXED/PLAIN 检查共享参数与训练首批样本一致。

### 4.4 修复正常训练和部署的诊断副作用

`strac.py:222–226` 每次 forward 都 `prototype_summary`，内部对 GPU 张量 `.item()` 三次/尺度。这会同步 CUDA、影响训练步时、干扰 batch1 延迟，且 `last_diag` 只保存最后一个 batch；`GuideContext.begin/finish_diagnostics` 是 no-op，`set_diagnostics` 并未实现所谓整 val 汇总。

改为显式诊断启停：默认 `collect_diag=False`；仅诊断开启时更新 detached FP32 GPU 标量和 count，最后一次性转 CPU；`begin` 清空、`finish` 生成缓存，`diagnostics()` 返回已完成缓存。不要在普通 predict/forward 构造统计字典或同步。按 cell 数/样本数加权而非按 batch 平均；记录实际覆盖，允许预先固定的 val 子集做较重注意力统计。`prototype_summary` 增加两原型分别熵和 participation（当前只算 w+ entropy）。单测在普通 `predict()` 中 monkeypatch `prototype_summary` 为报错函数，应仍正常预测；诊断开关不能改变 logits。`token_probe` 的统计同样按这套口径复用，避免重复实现。

### 4.5 修正部署检查、显存和效率测量

`prepare.fold_on_device` 用未训练随机模型，仅查首级概率；正式 `verify_deployment` 需用 `strict_fold_precision()`，明确所有尺度最大差和首级 XOR，按项目≤2e-4 阈值；预检已训练20步的模型也必须折叠，不能只折随机模型（过去 FineRefine 的 BN 病态是训练后出现的）。对 best/last 至少固定真实样本集检查 `forward` 与 `predict`、折叠前后、重复 switch 的幂等性；如新 SSR 折叠有差异，应定位 BN 方差和算子边界，不放宽阈值掩盖。

`benchmark.py` 当前随机权重、TF32 未强制、`with_flops=True` 可能漏融合 SDPA。改成：无干扰 RTX5090，单图双日期256²、batch1、eval/inference_mode/predict、固定 FP32/明确 TF32 开关，使用 best 训练权重折叠；报告热身100、计时300、均值/p50/p95/FPS、allocated 与 reserved、GPU 型号和后端。单独记录解析 QK/AV 开销，不与 profiler 已统计的部分重复；明确漏计的逐元素/归一化/池化/softmax。去掉不再适用的 hyperbolic coverage 说明。报告注册参数与实际 predict 使用参数，guide 在固定/普通臂不执行但仍注册，变化臂必须保留。无需为了几十/几百参数强删辅助 head 后破坏 forward；可单独导出推理图，清楚标明计数范围。

预检显存现取 `max_memory_allocated`，不等于 nvidia-smi 进程占用或 `reserved`。重测真实协议下峰值 allocated/reserved 和实际进程使用量，查两条 STRAC 同卡是否有充分空余，再决定 placement。不得用两倍 allocated 就断言双槽一定成立。当前13,800 MiB 是预检后暂定值，不是最终保证。LEVIR 训练批数为 floor(7120/32)=222，181 epoch=40182步；报告/配置 forecast 注释的223应改正。

### 4.6 修正反事实诊断的时相配对、覆盖和定义

位置：`tools/CASA-STRAC/Run1/branch_probe.py:30–53,73–122,133–166`、`common.py`。

STRAC 正常 forward 的 batch 为 `[A0..A(B-1), B0..B(B-1)]`，不是日期交错排列。当前 `swap(tensor)=cat(tensor[1::2],tensor[0::2])` 在 B>1 时会交换其他图像的 K/V，产生跨样本污染；B=1 时才偶然正确。改为：

```python
def swap_direction(tensor):
    ab, ba = tensor.chunk(2, dim=0)
    return torch.cat((ba, ab), dim=0)
```

该模式应命名 `self_date_pair` 或 `swap_kv_direction`，表示固定 Q 与 U/S/G，将 K/V 方向对换；不等价于整体输入交换。额外增加 `model.predict(b,a)` 的真实整网交换检查。以 B=2/3、逐样本常数 ID 标记 K/V 证明未跨图，正常 `attend_variant(native)` 必须与原 attend 相同。`no_U` 目前仅在 SSR 融合处置零，C 仍依赖 U、S1/S2；明确命名 `no_U_direct`，增加 `no_sem_condition`（在 C 构造处分别去 U 或 S）才可区分语义泄漏/重复。`only_U` 与 `only_detail` 保持在最终融合输入处定义。`no_C` 是清零 C 张量而不是重训无注意力网络，两者不能等价。

LEGACY 不拥有 `.raw/.local` 且 forward 签名不同，通用 branch variants 会在 LEGACY 报错；按 arm 仅运行有效变体，LEGACY 使用原来的 coarse_only/no_fine，REFINE 仅 U/T0/R 对照，无注意力的固定分配/局部/全局变体标 N/A，不输出伪结果。`--limit` 现在 branch/baseline 未执行且 token/discrimination 按 batch 计数，与 help 的 images 不一致；统一精确图像数，最后一个 batch 截断，full val 明确记录。`mean_logit_delta` 目前仅来自第一批，不是全 val；在每个 variant 的同一验证图像上累计绝对差、RMS、XOR、逐区域 logit 差，以及 BF1@1/@2、四面积组件/像素 recall、FP；各变体保存 per-image TP/FP/FN，不只 full。不要在日志中将一批输出当作全库结论。随机 dry-run 标识不能遗漏，不用于正式结论。

`common.checkpoint_state` 目前默认 `prefer_best=True`，传 last.pth 也会读取其 best_state_dict。增加明确 `--checkpoint-kind best|last` 并验证实际来源（last 必须读取 state_dict）；默认输出名包含协议、arm、seed、dataset、checkpoint-kind（防止覆盖），manifest 对照检查 arm/seed/split/结构设置和 frozen runtime。dry-run 需固定全部 RNG 并记录。校验输入 list 中的文件名及顺序，评估不允许使用 test；全部工具明确使用该轮冻结 runtime 的 models 而非无意中导入后续工作树。

### 4.7 原型统计的部分指标没有意义，应改为真实机制验证

`token_probe.py:14–31,57–75`：softmax 权重的 sum 恒为1，两个原型的 mass_mean 恒1、mass_imbalance 恒0、dominant_fraction 通常因平局 argmax 为1；`guide_following` 只取某两个位置的权重差均值（`scores[...,0]-scores[...,1]` 是位置索引，不是原型轴），不是对 guide 的跟随程度。

删除这些恒等式指标，采用 §3.4 所列方法；`w+ GT fraction - w− GT fraction` 可直接使用原图面积池化到该尺度后 `sum(w * area)`，GT 仅作诊断，绝不进入分配。统计对 guide 的加权均值差是内部公式验证，不能单独当语义证据。原型使用率应以实际 attention weight 按 local/global 与 +/- 汇总，分配有效位置数与 attention 使用的 token 数明确分开。当前 `images=batches` 改为累计真实张数；不要将全量 val 的所有 weights 保存在内存，在线聚合或固定样本直方图即可。

### 4.8 判别性诊断尚未实现文档声称的小目标/边缘能力验证

`discrimination.py:1–92` 只实际统计 raw/context 两信号，非 STRAC 把 `model.fine` 的输出当 context（这不是同种特征）；per_image 只取每个 batch 最后一张，`images=len(per_image)` 实为批次数；未实现 tiny/edge/纹理/SSR fused 等诊断。`max_pool2d` 保留小目标存在性优于 Run13 的 stride 抽样，但无法从128²判断具体子像素，尤其不适合直接评价1px 边缘。全量像素拼接再 Python 逐值 rank 循环也会造成 CPU/内存压力。

必须补：

- capture `U,T0,R,C,fused,mix,primary logits`；每个信号含义一致，nonexistent=C 标 N/A；特征标量 RMS、必要时各通道线性 probe（在 train 拟合、val 评估，禁止 test）。分别用总体变化/远背景、原图 tiny/邻近背景、真实边界/纹理背景、误检/真负区域评估 ROC-AUC 和 AP，给出正负样本数与采样口径；不能仅凭通道 RMS 低 AUC 宣称无信息。
- 256² GT 八连通面积 bins 1–16/17–64/65–256/>256；原图构造边缘带及邻域。对128²信号采用明确的2×2面积/any映射或回映到原图，标注其空间分辨率限制；原图输出直接算 component recall、pixel recall 和 BF1；R 的四相位及最终 logits 需原图位置对齐。tiny 近背景 vs 纹理背景分开报告，不混用。组件覆盖≥0.5，不用预测后处理改阈值。
- 全图逐图循环记录所有图，按固定 list index 对齐；负样本固定随机种子分层采样或流式直方图，对每个信号用同一像素索引。记录图像数、组件数、空类处理，AP 比较时注明负采样比例。JSON 中缺失用 null，不用 NaN 或0伪装。

SYSU train 只有217个极小组件、val 98个（Run13 诊断）；一个组件对应 val 约1.02pp。预检合成小目标只验证数据流；真实小目标性能需完整验证集与绝对命中个数。

### 4.9 对照置信区间与报告的统计口径

`baseline_probe.py` 当前 bootstrap 的是逐图 F1 差的均值，对空图 denominator=0 记1。这与正式全库 pooled F1 不同，尤其 LEVIR 空图比例高。应以每图 TP/FP/FN 为观测，按同一图像索引配对重采样，对每个 bootstrap 重算双方 `2ΣTP/(2ΣTP+ΣFP+ΣFN)` 再取差；逐图 macro F1 可另报并说明空图规则，不要混称正式 F1 CI。跨 seed 分开报告，不能将图像级 CI 当随机种子稳定性。只比较同 seed 同 dataset 对照；跨 seed 表可作为描述。检查 list index/文件名完全匹配而非仅 table.shape；bootstrap 以百分点输出，null 缺失；report.py 读取同一 checkpoint 和范围，区分 dry-run/训练后，不混合不同模式、seed 或重复记录。

### 4.10 正式裁决代码与预注册协议冲突

位置：`train_scripts/CASA-STRAC/Run1/{PROTOCOL.md,config.py,compare.py}`。

协议写 REFINE−LEGACY 在 SYSU 两 seed 各≥+0.36pp、LEVIR 各≥−0.36pp；三个 STRAC 独立对照在两库各 seed≥+0.36pp；最终 FULL−LEGACY SYSU 各≥+0.59pp、LEVIR 各≥−0.36pp。但 compare `verdict/contrast_verdict` 使用均值达标+双 seed 正向，LEVIR 仅均值下限。配置 `EDGE_GATE.floor=0` 与协议 BF1@1 不低于−0.36pp 不同；edge_verdict 只检查 SYSU BF1@1 floor，最终 gate 根本未联合 edge 与全部机制 gate。小目标保护也用双 seed 平均，可能掩盖某一 seed 严重退化。`read_validation` 只检查 selection_split，未严验实际 protocol/seed/arm/步骤数与完整 best 结果。`read_test` 从 log 取 F1、从 JSON 取其余指标且缺失默认0，与项目正式指标口径冲突。

**统一成协议写明的逐 seed 裁决**（此处明确选择当前 PROTOCOL §4 的更严格口径，不在看到 TEST 后调门限；若研究者要改成均值门，必须在任何正式训练前另行明确，不能静默改）。定义每个 contrast 的每库逐 seed 阈值：

```python
# delta 已为百分点，不用提前 round 再判断
limits = {'SSR': (0.36, -0.36), 'attention': (0.36, 0.36),
          'guide_prototypes': (0.36, 0.36),
          'reparameterized_values': (0.36, 0.36),
          'final': (0.59, -0.36)}
passed = all(delta[dataset][seed] >= threshold[dataset]
             for dataset in DATASETS for seed in SEEDS)
```

保护门：两库逐 seed 对 LEGACY，tiny component/pixel recall 不下降超过1.00pp、背景 FP 增幅不超0.05pp。tiny 组件很少，必须同时列 detected/total 与分层 CI，不把1pp当精确统计显著性。边界统一在 SYSU BF1@2 ≥+0.36pp、LEVIR BF1@2 ≥−0.36pp、两库 BF1@1 ≥−0.36pp（这是为消除协议与代码冲突而明确的跨库设计取舍；协议里需写清，SYSU 持平不算边界提升）。最终 FULL pass 必须同时满足 SSR、attention、guide、rep、final 及 tiny/edge 保护门；任何项缺失 pending，不允许边界 fail 后仍写 overall pass。另报 REFINE 的独立价值，不将失败 FULL 的中间臂自动晋级。门限是工程预注册阈值，不是统计显著性；历史 0.39pp 噪声估计不应描述为精确本轮方差。

正式 TEST 六指标从同一最后完整 `=== TEST RESULTS ===` 至 `=== END TEST RESULTS ===` 中解析同一行，参数从同块的 `[TOTAL-PARAMS]`/`[TRAINABLE-PARAMS]`（前者在当前日志实际是 deploy 注册参数），不使用默认0或不同 JSON 混搭；JSON 用于验证诊断和辅助信息，交叉核对日志，保留全精度；不完整则 pending。比较器使用 manifest 与 best_epoch、实际步数、协议、seed、kv_mode/source_rep 校验。VAL best F1 与折叠后重评 spatial 必须对应同一 checkpoint，记录 fold 前后 F1；不能把阈值扫描得到的 TEST 校准结果用于正式裁决。统一报告 Recall/Precision/OA/F1/IoU/Kappa、训练/部署参数、FLOPs 范围、延迟和显存。

### 4.11 代码文档、边界及清理

`STRAC.__init__` 对 `chunk_windows` 增加正整数约束（1–64，本轮固定8）；guide level shape 校验 B/1/64² 或32²；pool shape 的原型数必须2；保证 head split 的维度，明确固定256输入。不引入通用动态分辨率框架。`SubpixelSemanticRefine` 的 COMMON_COLUMNS=80 和 dim/stem 可配置接口实际上固定32/16，直接约束这两值或从真实通道计算，避免 silent mismatch。本轮只用固定配置，保持简单。

修正 `PROTOCOL.md` 中“96/32级”应为 32² 源级、“U16→32”应为64→32后上采样、“双向值被平均”应区分 T0 局部平均与 V_AB/V_BA 分别检索后平均。K 是压缩后 LN，不能同时描述成投影前/后额外归一化。`predict` 文档说明 change 臂计算2级 guide；修正“全部 Kaiming 均匀 bias0”这种与 nn.Conv2d 默认 bias、复用 Rep 初始化不完全一致的表述。`fine.fuse` 公共80列固定专用 seed 与 context seed 不同，记录事实而非声称 SSR 全在 fork_rng 中。原型布局、head budget、guide usage 写入模型 README/SOURCES/PROTOCOL/manifest 一致，更新 `.codex/STATE.md` 标明本次审查使旧 readiness 作废。保持历史 Run13 源码快照、日志和指标，不以现模型解释旧训练结果；不向 Git 提交数据、权重或 outputs。若有实际正式进程，先查状态，不覆盖 runtime。

## 5. 修改后的验证与验收方案

### 5.1 静态与合成测试（CPU + CUDA）

| 项目 | 实际断言 |
|---|---|
| 正式接口 | 五臂 manifest/arch/evaluate/restore 真实 CLI 路径无异常，GuideContext/STRAC 字段正确 |
| QKV | 每日期完整16384Q；level1/2 唯一 KV512/32，40/query，4×8；双向 B>1 配对 ID 无串图 |
| 压缩 | 常量 guide 两均匀原型；稀疏正/负点权重方向正确；所有 cell 权重归一；固定分配不依赖 G；有主损失到 G 的梯度 |
| 亚像素 | 四相位 unshuffle/shuffle 顺序、直接256²、各相位输出梯度、输入/标签几何变换同步 |
| 梯度 | primary-only 与 guide-only 分离；核心 Q/K/V/Out、两级 temporal/spatial、SSR 各输入列独立检查；预期无梯度不报错 |
| 时相 | 条件固定时 STRAC/T0 A/B 交换等价；整网交换差异实测，不硬称不变；同图 R=0、无 NaN |
| 折叠 | 真实短训后、全四输出、strict FP32、首级差≤2e-4且二值差0；重复折叠、predict 与 forward 一致 |
| 诊断 | 开关前后 logits 不变；正常推理无统计同步；全量/限制图像数、B>1 配对、best/last 分别加载、缺失不伪造 |
| 裁决 | 合成 CSV/JSON/log fixtures：均值达标但单seed未达、edge fail、tiny fail、缺seed、错协议、缺TEST块均不得误通过 |

上述新增测试覆盖现有33项未充分检查的内容，原有测试继续保留。优先复用现有 helpers，不新增无关依赖。

### 5.2 真数据预检（服务器，非正式训练）

从新版本冻结 runtime 开始，按20项矩阵全部运行真实 batch32、20步、完整 val；使用真实正式构造、种子、优化器、scheduler、workers、TF32；对每个 arm 至少一组真实 batch 保存关键梯度、分支更新、cell 分配及 phase 指标；在短训模型上折叠。验证小样本 CLI 完整 epoch 与恢复；记录实际 peak allocated/reserved、nvidia-smi 进程占用与每步耗时，SDPA 后端实际选择（enabled 不等于实际调用）。若使用 profiler 或强制后端测试，只对固定样本执行。峰值和完整性全部通过才能写新 readiness。

预检仅证明能正确训练、评估和部署，不用20步 F1 设淘汰门；随机权重 AUC/entropy/反事实差异仅用于诊断工具正确性。短训产物不可被正式队列复用。预检前查 GPU 及活动进程，用户未批准正式训练前不得执行 pipeline 正式调度。

### 5.3 正式训练及过程诊断（待用户批准）

保留原五臂、两库、双 seed、20项矩阵，不加入第六臂。保持 MobileNetV2 预训练重新初始化、Adam 5e-4、global warmup200、poly0.9、现有损失四级权重1/.5/.25/.125与 guide 0.1，阈值0.5，val best（并列更新）。不在本轮擅自调整 loss 或参数 WD；新 SSR 的 BN scale/running_var、激活通道及权重更新监控用于判断是否再次衰减；若出现退化，用后续独立受控实验区分优化与结构原因，不能直接认定 weight decay 是根因。

建议在 epoch1、5、10、20、40 与 best/last 记录轻量、固定诊断样本的 U/T0/R/C 特征 RMS、融合后梯度、四相位、guide 梯度、原型区分、注意力 local/global/head mass、窗口边缘/内部表现。注意完整 val 的 F1、BF1、小目标、背景 FP 保持统一口径。诊断可离线读取已保存 best/last；不要修改训练模型。重的全量反事实、分层 AUC 和配对 bootstrap 在训练完成后做；若某轮明确失败而停训，保留 last 与当前 best、完整日志，仅根据已有数据作阶段结论。

### 5.4 训练后最终验收

| 要回答的问题 | 直接证据 | 决策 |
|---|---|---|
| SSR 是否解决旧细节路径 | REFINE−LEGACY + no_R/no_T0/no_U + phase/BF1/tiny | 满足预注册门及局部指标才支持 |
| STRAC 是否提供额外上下文 | FULL−REFINE + no_C + local/global counterfactual | 未达标不称独立贡献 |
| 变化感知压缩是否优于固定 | FULL−FIXED + 训练后 guide/GT 原型 separation + assignment 反事实 | 仅熵高/低不算证据 |
| 时空 rep 是否有益 | FULL−PLAIN、相同部署图预算、源分支梯度及折叠 | 未达标不保留其训练复杂度作为创新 |
| 小目标/边缘是否真实改善 | 原图各面积 component/pixel recall、BF1@1/@2、背景 FP、代表性错例 | 不用整体 F1 掩盖局部退化 |
| 轻量化是否成立 | trained predict 参数、完整范围 FLOPs、batch1 延迟/FPS/显存 | 不能仅依据2.04M称更快 |

只有通过 VAL 的完整机制门与保护门才确定候选。TEST 用固定0.5最终描述，不用来修门限或挑结构。随后才能在 WHU、CDD 进行预先确定方案的评价；Run1 的 SYSU/LEVIR 不能自动外推四库表现。

## 6. 最终执行清单

- [ ] 修正 `GuideContext.geometry` 与所有结构 manifest/guide 语义；真正走生产训练 CLI 的集成测试。
- [ ] 修正 context seed、短训 optimizer/schedule/loader/precision、readiness 准入及旧日志保护。
- [ ] 修正 validate logits BCE，分离主任务/辅助梯度，逐模块 no-op 与两尺度、相位检查。
- [ ] 关闭常规 forward 的原型统计同步，实现真实全量/固定子集诊断统计。
- [ ] 修正分支配对、语义消融定义、LEGACY/REFINE variants、limit、best/last、seed 文件名和数据对齐。
- [ ] 补真实原型内容/GT/attention mass、细粒度分层判别性和 pooled 配对 bootstrap。
- [ ] 统一比较器与协议的逐 seed 门限、最终 edge/tiny/机制联合裁决及完整 TEST 日志解析。
- [ ] 新版真实短训折叠与显存/效率重测，更新配置及文档，冻结源码，重新生成 readiness。
- [ ] 仅在用户明确批准后启动20项正式训练。

**最终意见：不要推倒当前 SSR 与 STRAC 重来。** 新结构有合理的研究逻辑和轻量参数预算，已解决旧 FineRefine 直接绕行的结构性问题；尚未证明的地方是原图差分的判别性、压缩原型是否有用、局部与全局是否合理分工，以及细节路径是否真正影响训练后的预测。把这些问题通过诊断和同轮对照验证，而不是继续引入新算子。先修复明确代码错误、评价漏洞及统计问题，再进入正式训练。

## 附：源码与证据入口

- [最新提交](https://github.com/YuqiWang-code/CASA-CD/commit/8eb8c34a974394ad71ba174fab28c96f2e190025)
- [模型源码](https://github.com/YuqiWang-code/CASA-CD/tree/8eb8c34a974394ad71ba174fab28c96f2e190025/models/model)
- [训练入口](https://github.com/YuqiWang-code/CASA-CD/blob/8eb8c34a974394ad71ba174fab28c96f2e190025/models/train_CASA.py)
- [单元测试](https://github.com/YuqiWang-code/CASA-CD/blob/8eb8c34a974394ad71ba174fab28c96f2e190025/models/test_strac.py)
- [Run1 训练套件](https://github.com/YuqiWang-code/CASA-CD/tree/8eb8c34a974394ad71ba174fab28c96f2e190025/train_scripts/CASA-STRAC/Run1)
- [Run1 诊断工具](https://github.com/YuqiWang-code/CASA-CD/tree/8eb8c34a974394ad71ba174fab28c96f2e190025/tools/CASA-STRAC/Run1)
- [预检报告](https://github.com/YuqiWang-code/CASA-CD/blob/8eb8c34a974394ad71ba174fab28c96f2e190025/docs/temporary/CASA-STRAC_Run1_preflight_report.md)
- [状态记录](https://github.com/YuqiWang-code/CASA-CD/blob/8eb8c34a974394ad71ba174fab28c96f2e190025/.codex/STATE.md)
- [Run13 前置诊断](https://github.com/YuqiWang-code/CASA-CD/blob/a8875c6d73e29369f2bceb6bda0234edff1aba90/docs/temporary/CASA-MinorGoal_Run13_preRun14_diagnostics.md)

审查边界：本文件是针对锁定 GitHub 版本的源码审核、解析计算及预检报告复核，不是独立服务器测试或训练结果。未修改仓库、冻结 runtime 或训练状态。局部/全局 bias 的改动仅为有条件的后续假设；本轮采用原 joint softmax。统一逐 seed 门限和跨库边界保护是为修正现协议冲突所作的明确设计决定，须在正式训练前写入协议并验收。
