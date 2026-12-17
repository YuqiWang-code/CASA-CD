# models_RepH —— 重参数化探索线（RepH 线）

本目录是与主线 `models/`（Run7 树）隔离的探索工作区：将经典重参数化结构改造到洛伦兹切空间形态并做对照验证。运行中的主线源码不放在这里；本线模型/脚本的完整历史以 git 为准。

## 目录

- `Code/`：`models/` 的拷贝（Run7 树 + TAR-Run1 回退），含 LRepOpt 改造（见下）。本地测试入口：`Code/test_lrepopt.py`。
- `Simulation/`：数学仿真（v1 洛伦兹结构重参数化设计/验证；v2 三任务：分支消融、切空间卷积、LRepOpt toy）。见 `Simulation/README.md`。
- `docs/`：`LRepVGG_洛伦兹结构重参数化_设计与验证.md`（v1）、`LRepVGG_v2_三任务改进与对比分析.md`（v2）、`参考文献/`（13 篇 PDF + README）、`RepVGG_参考代码说明.md`。
- `RepVGG/`：RepVGG 官方仓库克隆（外部代码，仅作参考，不入库）。
- 结构图：见「LRepExpand 结构图（训练展开态 / 推理合并态）」一节。

## LRepOpt（洛伦兹切空间 Grad Mult 形态）

- 设计：多分支 + BN 的训练图折叠为单分支，等价性由 Grad Mult 尺度重排实现（γ² 权重尺度、γ 偏置尺度），见 `Code/model/str_lrepopt.py` 头注释；所有被替换层（DW/PW/时序/SPP/融合 1×1）在洛伦兹切空间（log→Euclidean→exp）中定义，故保持流形约束。
- 关键性质：训练参数 == 部署参数；部署折叠误差为 0（构造性）；训练期无多余 BN 的显存/时间开销。
- 诚实性注记：Grad Mult 与 Adam 的 ε、耦合 weight decay 交互下为近似等价（非严格），效率主张以参数/显存/时间为准。

## 最新要求（2026-12-10，LRepExpand 线）

1. **双曲空间内完成重参数化**：必须使用双曲空间自身的特性、公式与数学原理（洛伦兹模型/切空间/超平面/boost 等），而不是把欧氏重参数化直接套壳。
2. **训练参数量 = 部署参数量的 1~5 倍**：训练态必须比推理态"重"（展开），比例落在 [1,5]。
3. **部署与训练数学上几乎完全等价**：折叠误差达到机器精度量级（验证门槛 ≤2e-4，目标 ≤1e-12 量级）。
4. **训练多分支、部署单分支**：训练图必须是多分支并联；推理/部署图必须折叠为单路。
5. **训练展开必须提取到至少两点更强的信息**：例如层次化特征、更丰富的知识、小目标/边缘纹理、更高感受野等，至少两点在数学与实验上可归因。
6. **探索双曲空间中"什么能合并、什么能展开"**：给出可合并算子清单（数学上严格可加/可折叠）与可展开算子清单（展开时提取新知识、合并时严格等价），并在仿真中验证。

主线任务（2026-12-10 起）：在 `Simulation/` 完成上述探索与仿真 → 确定训练/推理结构 → 把 `Code/` 里的双曲重参数化（`model/str_lrepopt.py` 及 `str_reparam.py` 对应实现）替换为新结构 → 优化 HRA（双曲关系聚合，`model/layers/manifold_context.py` 等）→ 在 SYSU / LEVIR 上做消融。

## LRepExpand 结构图（训练展开态 / 推理合并态）

实现：`Code/model/str_lrepopt.py`；接入 `Code/model/str_tar.py`（TAR 局部块、SPP 阶段）与 `Code/model/str_dcr.py`（DCR 融合）；开关 `--reparam-mode lrep_expand`。训练图与部署图共用**同一个洛伦兹锚**，因此"多支 → 单路"是代数恒等式而不是拟合近似。

折叠只用到三类线性运算，锚不参与折叠：

- 卷积+BN：`W̄ = γ/σ·W`，`b̄ = β − γμ/σ`
- 并联求和：`Σᵢ(Wᵢx + bᵢ) = (ΣᵢWᵢ)x + Σᵢbᵢ`
- 1×1 的附加支（低秩 `γ_lr·UVᵀ`、法向 `γ_fan·e eᵀ`、对角 + boost）是同一矩阵的加性分解，直接相加；时序/融合块的 `[P, Q]` 与 `Q − P` 拼接折叠为左半 `−W_d`、右半 `+W_d`

三个特有折叠规则：boost 恒等支对 3×3 DW 折叠为核中心元素 `W[:, :, k//2, k//2] += γ`，对 1×1 折叠为对角项；多尺度 DW 支按中心零填充嵌入最大核；两级 SPP 各折叠一次、两个锚原样保留。

### 一、统一模板

```mermaid
flowchart TB
    accTitle: LRepExpand Unified Template
    accDescr: Training fans the input into several convolution branches and sums them; deployment folds every branch into a single kernel. Both paths feed the identical Lorentz anchor.

    x_in([输入 x])

    subgraph train_graph ["训练态 · 多分支并联"]
        direction TB
        main_br["主支 conv + BN"]
        aux_br["辅支 conv + BN<br/>零初始化"]
        boost_br["恒等支 boost·x"]
        sum_v["求和 v"]
        main_br --> sum_v
        aux_br --> sum_v
        boost_br --> sum_v
    end

    subgraph deploy_graph ["推理态 · 单路折叠"]
        direction TB
        fold_conv["单核 conv(W̄, b̄)"]
    end

    anchor["共享洛伦兹锚<br/>y = sinhc(a)·s·v"]
    y_out([输出 y])

    x_in --> main_br
    x_in --> aux_br
    x_in --> boost_br
    x_in --> fold_conv
    sum_v --> anchor
    fold_conv --> anchor
    anchor --> y_out

    train_graph -.->|"折叠"| deploy_graph
```

### 二、洛伦兹锚：训练与部署共用同一个非线性

```mermaid
flowchart LR
    accTitle: Lorentz Anchor Geometry
    accDescr: The tangent vector maps onto the hyperboloid through the Lorentz exponential map. Only the spatial part is forwarded, the time part is fixed by the hyperboloid constraint, so the anchor never needs folding.

    u_vec["切空间 T_o<br/>u = s·v"]
    exp_map{{exp_o 指数映射<br/>a = ‖u‖ ≤ 4}}
    point["双曲点<br/>y₀ = cosh a<br/>y_s = sinhc(a)·u"]
    y_spatial["块输出<br/>y_s = sinhc(a)·s·v"]
    y_time["时间维<br/>y₀² − ‖y_s‖² = 1"]

    u_vec --> exp_map
    exp_map --> point
    point --> y_spatial
    point --> y_time

    classDef flow_cls fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#1e3a5f
    classDef map_cls fill:#ede9fe,stroke:#7c3aed,stroke-width:2px,color:#3b0764
    classDef out_cls fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d

    class u_vec flow_cls
    class exp_map map_cls
    class point,y_spatial,y_time out_cls
```

其中 `sinhc(a) = sinh(a)/a`（`a → 0` 时取 1）。`y_s` 与 `y₀` 都由 `a = ‖s·v‖` 唯一决定；只要两图的 `v` 相同，输出就相同 —— 这正是"折叠不改变函数"的来源。`s` 是每块一个可学标量（初值 0.1），训练与部署共用同一值，因此锚本身不需要、也不允许折叠。

### 三、五类块的展开分支与折叠算子

| 块 | 训练态（多分支） | 部署态（单算子） | 64 通道参数 训练 → 部署 |
| --- | --- | --- | --- |
| `LRepDW3` | `3×3 / 1×3 / 3×1 / 1×1` 四支 DW + BN，另加 `boost·x` | 单个 3×3 DW（1×1 核中心嵌入，boost 进中心元素） | 1,794 → 641（2.80×） |
| `LRepPW1×1` | 主 1×1 + BN、法向 `γ_fan·e eᵀ`、低秩 `γ_lr·UVᵀ`、对角 + boost | 单个 1×1（各加性支相加） | 8,516 → 4,161（2.05×） |
| `LRepTemporal1×1` | `[P, Q]` 拼接卷积 + `Q − P` 差分卷积 + 低秩 + `cosh ξ·Wb + sinh ξ` boost | 单个 1×1：左半 `−W_d`、右半 `+W_d`，再叠加其余支 | 3,137 – 41,025（随输入通道，3.06 – 3.73×） |
| `LRepPairFuse1×1` | 融合形态：`P` = 左图特征，`Q` = 右图特征，其余同时序块 | 同左（`±W_d` 折叠） | 27,074 → 8,257（3.28×） |
| `LRepSPPBlock` | 多尺度 DW（1/3/5/7 + 膨胀 3×3 rate=2，各带 BN）+ boost → 锚₁ → 点卷积七支（主/零/低秩×2/法向×2/对角/boost）→ 锚₂ → `+x` | 7×7 DW → 锚₁ → 1×1 PW → 锚₂ → `+x`（两级各折叠一次） | 23,878 → 7,362（3.24×） |

`LRepLocalBlock = LRepDW3 → SiLU → LRepPW1×1 → SiLU`，展开后 10,310 → 4,802（2.15×）。

训练态每支都带 BN —— 这是训练期"同一输入走不同尺度、不同归一化统计"的来源；部署态 BN 全部折进核与偏置、逐支消失，非线性只由块后的锚提供（锚在训练与部署中完全相同）。

### 四、SPP 块：两级级联的展开与折叠

```mermaid
flowchart TB
    accTitle: SPP Block Two Stage Expansion
    accDescr: Training expands the block into a depthwise stage and a pointwise stage separated by two anchors; deployment folds each stage into one kernel and keeps both anchors.

    subgraph spp_train ["训练态 · 两级展开"]
        direction TB
        t_dw["DW 支路：1×1 + 3×3 + 5×5 + 7×7<br/>+ 膨胀 3×3(rate=2)"]
        t_anchor1["锚₁"]
        t_pw["PW 支路：主 + 零初始化 + 低秩×2<br/>+ 法向 e eᵀ×2 + 对角 + boost"]
        t_anchor2["锚₂"]
        t_add["残差 +x"]
        t_dw --> t_anchor1 --> t_pw --> t_anchor2 --> t_add
    end

    subgraph spp_deploy ["推理态 · 单路两级"]
        direction TB
        d_dw["7×7 DW 折叠核"]
        d_anchor1["锚₁"]
        d_pw["1×1 PW 折叠核"]
        d_anchor2["锚₂"]
        d_add["残差 +x"]
        d_dw --> d_anchor1 --> d_pw --> d_anchor2 --> d_add
    end

    classDef train_cls fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#1e3a5f
    classDef deploy_cls fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d
    classDef anchor_cls fill:#fef9c3,stroke:#ca8a04,stroke-width:2px,color:#713f12

    class t_dw,t_pw,t_add train_cls
    class d_dw,d_pw,d_add deploy_cls
    class t_anchor1,t_anchor2,d_anchor1,d_anchor2 anchor_cls
```

两级都满足"求和 → 同一锚"，所以折叠是逐级的；`1×1` 支与 `3×3` 支按中心嵌入 7×7 核，膨胀支按其有效核半径展开后叠加。

### 五、在网络中的落点

```mermaid
flowchart TB
    accTitle: Expanded Blocks in the Network
    accDescr: Input frames pass a shared stem and four TAR stages whose local blocks are expanded; four scales feed the DCR decoder whose fusion and local blocks are expanded, then upsampling yields the change map.

    img_in([输入图像对]) --> stem["共享 stem 卷积"]
    stem --> stage1["尺度 1：TAR + HRA"]
    stage1 --> stage2["尺度 2：TAR + HRA"]
    stage2 --> stage3["尺度 3：TAR + HRA"]
    stage3 --> stage4["尺度 4：TAR + HRA"]
    stage4 --> dcr["DCR 解码<br/>PairFuse + LocalBlock"]
    stage1 -.-> dcr
    stage2 -.-> dcr
    stage3 -.-> dcr
    dcr --> head["上采样 + τ=0.5 阈值"]
    head --> mask_out([变化图])

    classDef expand_cls fill:#ede9fe,stroke:#7c3aed,stroke-width:2px,color:#3b0764
    classDef plain_cls fill:#f3f4f6,stroke:#6b7280,stroke-width:2px,color:#1f2937

    class stage1,stage2,stage3,stage4,dcr expand_cls
    class stem,head plain_cls
```

紫色节点里被展开的只有两类算子：8 个 `LRepDW3 + LRepPW1×1`（四个尺度的 TAR 局部块）与 3 个 `LRepPairFuse1×1`（DCR 融合）；主干卷积与 HRA 未展开。

### 六、参数账本与等价性

| 展开块 | 网络中个数 | 训练参数 | 部署参数 | 比 |
| --- | ---: | ---: | ---: | ---: |
| `LRepDW3`（64ch） | 8 | 14,352 | 5,128 | 2.80× |
| `LRepPW1×1`（64ch） | 8 | 68,128 | 33,288 | 2.05× |
| `LRepPairFuse1×1`（64ch） | 3 | 81,222 | 24,771 | 3.28× |
| 合计（展开块） | 19 | 163,702 | 63,187 | 2.59× |
| 整网 `LREPEXPAND` | — | 2,162,198 | 2,061,683 | 1.049× |

诚实注记：块级比例 2.05 – 3.73× 落在要求的 [1, 5] 内，但整网只有 1.049×，因为展开只覆盖 19 个块、它们的部署形态占整网 3.1%（额外 +100,515 参数，+4.88%）。要让整网也接近 2×，需把主干 DW/PW 一并展开，这属于下一步可选动作，不在本轮消融里。

| 等价性检查 | 结果 |
| --- | --- |
| 逐模块 fp32 折叠差（`Code/test_lrepopt.py`） | DW3 1.19e-7、PW 1.79e-7、Temporal 1.79e-7、PairFuse 2.09e-7、SPP 2.38e-7、LocalBlock 1.12e-8 |
| 二值预测翻转 | 全部为 0 |
| no-op 守卫（展开前后输出必须有差异） | 全部非零，判别力未退化 |
| 被替换层梯度 | 无 dead gradient |
| 训练后整网实测 | 同批 REPARAM 臂（Grad Mult 折叠）4.77e-7 ≪ 2e-4；LRepExpand 臂训练结束后逐 run 写 `deploy_check.json` |

> `validate.py` 在**初始态**打印的整网 fold 差为 0.0，是输出头初始饱和造成的假象（把 5 个 DW 核置零后输出只变 5.96e-8 可佐证）；真实量级以逐模块 fp32 误差与训练后的 `deploy_check.json` 为准。

## 训练记录

### CASA-LRepOpt / Run1（2026-12-10，协议 `casa_lrepopt_run1_v1`）

- 脚本：`train_scripts/CASA-LRepOpt/Run1/`；输出：`outputs/CASA-LRepOpt/Run1/`（本地）与服务器同路径。
- 配置：GPU 卡 1 双槽；seed {2334, 2335} × {SYSU, LEVIR} × {CTRL, LREPOPT} 共 8 任务；val 选模，test τ=0.5。
- CTRL = Run7 TAR_HRA 同配置（reparam_mode=reparam）本轮重跑；LREPOPT = reparam_mode=lrepopt。

| 数据集 | CTRL（平均 test F1） | LREPOPT（平均 test F1） | Δ | gate |
|---|---|---|---|---|
| SYSU | 0.826646（82.981/82.348） | 0.822798（82.537/82.022） | −0.385 pp | PASS（±0.39 pp 带内） |
| LEVIR | 0.910261（91.009/91.043） | 0.908327（90.769/90.897） | −0.193 pp | PASS |

- 效率：训练参数 2,061,664 == 部署参数 2,061,664（CTRL 训练 2,111,283）；部署折叠 maxdiff = 0（CTRL 4.8e-7~1.6e-5）；训练峰值显存 −0.87 GiB（−8%）；训练墙钟 SYSU −1.3% / LEVIR −3.7%。
- 详细对照（含 per-image TP/FP/FN）见 `models_RepH/docs/temporary/analysis_CASA-LRepOpt_Run1.md`；本线指标见 `models_RepH/docs/metrics_CASA-LRepOpt.xlsx`（8 行，Run1 全量），快照 `models_RepH/docs/temporary/models_and_metrics_CASA-LRepOpt_Run1.txt`。

## RepH v2–v5 研究线（2026-12，结论均入库）

- **v2（H-TAR）**：修正 TAR 的 ID 坍缩/参数账本，引入 H-TAR（H 中点+切向变化 boost+逐点 gate）与 LGR-Rep；服务器 P1-A/B 24 个 8K 任务显示 Rep/MatchedStep/RMS 无 >0.5 pp 稳定增益。结论：`docs/temporary/RepH/RepH_v2_结论.md`。
- **v3（LA-LGR）**：李代数侧分解重参数化（Ω/t 侧分解、指数映射返回、部署折叠）；P1 8K 七臂无一致增益，机制上"侧分解=核空间旋转+尺度"。结论：`docs/temporary/RepH/RepH_v3_LA-LGR_结论.md`。
- **v4（LA-LGR-Corrected）**：修正 v3 的"线性近似只改振幅"——切空间平移 + 严格 2 层闭式；P1 8K 无增益（v3 学到的 u/v 在推理态为零，见 R0）。结论：`docs/temporary/RepH/RepH_v4_LA-LGR_结论.md`。
- **v5（Lorentz Strain）**：对角/对称 Strain 严格折叠（训练=部署参数）、D1 真实 checkpoint 诊断；**V4-F 30 任务 40K 配对矩阵三种子完成**：H-Rep−H-Plain +0.108±0.118（LEVIR，数据依赖）/ −0.192±0.295（SYSU）pp，E-Rep−E-Plain −0.042±0.017 / −0.459±0.843 pp；E-Plain 是唯一两库均不低于 CTRL 的臂。结论：**不支持"双曲重参数化稳定精度收益"**（折叠机制成立，精度无证据）。`docs/temporary/RepH/RepH_v5_结论.md`。
- **v6（CTH-Rep，跨时相双曲度量）**：在 TAR 两级并联一个跨时相双曲度量头（32²@32ch / 16²@96ch，零和核 + 现场支 + 低秩支），部署严格折叠为 `μ` + 每级 32 槽系数（+1744 参数、+0.047% MAC，训练 1600/1728/2144 三档）；C1–C6 共 133 项验收全过（FP32 整网折叠 5.96e-8，关闭 CTH 与 v5 逐位一致）。P1（14 个 8K 任务、seed 2333、val-only）：7 臂相对 CTRL 差 −0.19…+0.81 pp，无跨库一致 >0.3 pp 的增益，rep−plain / fixed−plain 两个直接对照在两库方向都不一致；唯一两库同号的是 `e-metric-rep`（+0.19/+0.53 pp，LEVIR 在噪声内）。判定 **NO-GO**，CTH-Rep 停在 P1，不进 P2/S12。结论：`docs/temporary/RepH/RepH_v6_CTH-Rep_结论.md`。
- **v7（MCS-Rep，双曲中点形变结构重参数化）**：新增中点形变算子（每级 4/12 组 8 维、E/H 两族、fixed 零几何 / plain 36 参数每组 / rep 低秩展开），零头残差接入 T；M1–M6（实现口径：几何恒等、导数、中点消融、折叠、数值包络、整网集成）170 项 + 129 行扫描 + `tests/test_mcs.py` 8 项全过（FP32 折叠 2.5e-7、FP64 2.8e-14）；部署资产 fixed 1026 / plain 2050 / rep 2050。服务器 Run7 的 P1 18 个 8K 任务（seed 2333、val-only）：SYSU 上可学习度量臂 +0.82…+0.89 pp（MCS E-plain 0.8157 vs CTRL 0.8068，+0.89 pp；MCS E-fixed ≈0），LEVIR 全部 +0.06…+0.22 pp；H−E = −0.04 pp、rep−plain = −0.07 pp（H-rep −0.44 pp）→ 双曲与重参数化门均不通过，增益归因于可学习相对位移度量 W（576 几何参数），SYSU +0.89 pp 为单种子 8K 待确认发现；P2（40K×3 seeds，SYSU/LEVIR 各 4 臂，24/24 完成，2026-12-16 06:58）未复现：SYSU Δ MCS-E/H-plain +0.15/+0.18 pp（std 0.42/0.38）、CTH-v6-H +0.12 pp，LEVIR −0.04/+0.00/−0.01 pp；部署 24/24 max|Δp| ≤3.2e-6、二值翻转 0 → 确认 NO-GO，不进 test。结论：`docs/temporary/RepH/RepH_v7_MCS-Rep_结论.md`。
- **v8（Midpoint-TAR，中点切向场结构重参数化）**：第二尺度（32²@32ch）改为双曲中点+切向半差+邻域平行移动加权（5 个变体：`cg_mid_e/h/o_plain/rep`），三支核（自由/对向/环形）部署解析折叠；第二层训练 22326 / plain 22306 / 部署 19296，整网 cg 2093461→rep 2093321（部署 2043842→2043682）。`--mid-scale-file`、协议 `rep_h_v8_midtar_v1`、`mid_arm/mid_layer/mid_scale` 写入 manifest，`tar.stage2.pt.*` 入无衰减组；新增 `tools/calibrate_midtar.py`、`tools/diagnose_midtar.py`、`tools/deploy_check_midtar.py`（独立 S0）、`tests/test_midpoint_tar.py`（15 项，全仓 118 项通过）。本地 CPU 仿真 S1–S5 全过（S2 42 行、S3 591 行、S4 76 行、S5 16 行，失败 0），与方案 §6.3/附录 A/B 自报读数逐项一致（FP64 核折叠 ≤4.4e-16、FP32 整层 ≤1.9e-6、整网 prob 差 ≤2.7e-7 且翻转 0、FP32 正交残差 3.6e-7、附录 B 表完全复现）；共享生成元一阶不可见（1e-10）而对称扰动可见（27）。2026-12-16 按结论 §5 完成本地修复：校准合并 Q95、协议/精度字段、诊断与 S0、按种子配对汇表、Run8 的 staging/清单/续训/重试/非零退出与本地测试（7 项通过）。服务器侧（仅 GPU1）已上传冻结 runtime `v8-midtar-d23fb23a10fa`、完成两库真实尺度校准（LEVIR 0.133779、SYSU 0.138383）、真实批次 cg/H-Rep 试跑与完整 val S0 验收（四级最大概率差 1.85e-6，H-Rep 局部 FP64 折叠 3.33e-16，翻转 1–2 个均过）、GPU 单步耗时/显存测量。**D0 未通过放行判据**（SYSU 加入 B 后 AP 仅 +0.0001，H/H-O/E 三路径均无增量，LEVIR 略降），因此**未按 §5.5 自动启动 P1/P2**。随后按用户指令在 GPU1 完成 P1S 缩小探索（seed 2333，5 臂 × 2 库 × 8K，10/10，val-only，冻结 runtime `v8-midtar-7f9c626956c8`）：val probe F1（LEVIR/SYSU）CG 0.907567/0.817832，E-Rep 0.909328/0.812138，H-Plain 0.906765/0.814466，**H-Rep 0.908548/0.819165**（Δ vs CG +0.098/+0.133 pp，两库均优于 H-Plain、O-Rep），O-Rep 0.907088/0.815183；10/10 部署检查通过（maxdiff ≤1.31e-6）。H-Rep 是唯一两库均正的单种子弱信号，误差桶变化在两库方向相反，尚不能称稳定优于 CG，建议先补种子 2334 确认再决定是否进 P1 全量/P2；test 未评估。详见结论 §7。结论：`docs/temporary/RepH/RepH_v8_MidpointTAR_结论.md`。
- **v9（曲率可学 T/S/H 三支 + 流形判决，探索性仿真完成，Code 未动）**：`Simulation/CurvedRepV9/` 完成 `CurvedTriOp`（T=双曲中点切向差 $L$；S=平行移动邻域差 $L-\bar L$；H=有序循环闭路和乐 $(\Omega_+-I)L$；逐组可学习曲率 $s_g=\exp(\log s_g)$、`mat=full`、uniform 邻域）与共曲率判决头 `HypPlaneHead`/`HypProtoHead`，8 个合成套件（main/curvature/heads/roles/jorth/ablation/attn/final）共 350 runs 与 `verify_rep`/`verify_fold` 完成。最终推荐 `full_cyclic_uniform + HypPlaneHead`，主套件 J/J2 AUC 0.9737/0.9518，最终组合 0.9809/0.9575（euc 0.9196/0.9018；旧 v9 折叠式固定 s 0.8208/0.7911）；异质曲率下可学曲率 0.9671/0.9523 vs 固定 0.9285/0.9168（oracle 0.9709/0.9501）；验证 FP32 分支合并差 ≤3.58e-7、FP64 ≤6.7e-16、各支梯度非零。仅在合成任务上证明几何可学与曲率自适应。2026-12-17 曾按设计接入主线 `models/`（提交 `b462694`）并在服务器 GPU1 启动 CurvedTriOp / Run1，但仅完成 `ALL/SYSU-CD-256` 单臂即按用户决定停训，`models/` 已回退到 Run7（`0752b0f`）；未完成配对消融，真实数据增量未验证，实现只存于 git 历史与 `train_scripts/CASA-CurvedTriOp/Run1/`。设计/结果/接入计划与限制：`docs/temporary/RepH/RepH_v9_双曲闭路平行移动与结构重参数化.md`；状态补记见 `Simulation/CurvedRepV9/README.md`。
- 共同结论（五轮）：折叠/部署层可做到严格等价与零参数膨胀；精度瓶颈不在折叠，而在"几何算子对变化检测没有可学到的额外信号"；可复现收益来自普通线性 LA 通道，而非几何或重参数化。
