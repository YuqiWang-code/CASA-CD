# CASA-CD 工作模型源码

共享 MobileNetV2 四尺度特征（24/32/96/320 通道，64²/32²/16²/8²）→ 四级 TAR（64 通道）→ 跨尺度检索/上下文 → DCR → 共享 1×1 预测头。检索始终保留**完整 Q（5,440 个位置）**，只把 KV 压缩成**224 个类条件原型**（128/32/32/32）。

**本树对应 CASA-MinorGoal / Run7 的口径**（协议 `casa_minor_run7_manifold_pooling_v1`）：TAR 用 `--tar-variant cg` 的门控融合，检索用 `--module manifold`，原型池化轴为 `--prototype-pooling {euclidean,lorentz}`。更早的 `spp` / `difference`（Run1–Run3）、H/E 几何对照（CASA-Pyramid Run12–Run16）与 `qkv` 遗留臂都还在这棵树里、可复现。Run8 的尺寸无损分解（CD²-TAR）、Run9 的换骨干、Run10 的双曲层次原型**已从本树移除**，只在 `docs/`、`train_scripts/` 与 git 历史里留档。

另在这棵树上增加了可选的 RepH-v9 探索变体：`--tar-variant cg_curved`（协议 `rep_h_v9_curved_tri_v1`）只把第二尺度（32²）的 `ChangeGateTARStage` 前向换成 `CurvedTARStage`（T/S/H 双曲三支可折叠几何重参数化/前向融合，逐组曲率 `s_g` 可学）；`--tar-variant cg_curved_all`（协议 `rep_h_v9_curved_parallel_all_v1`）是**并行曲率前端**：保留四个尺度的 `ChangeGateTARStage`，并在每个尺度并行添加 `CurvedTARStage` 前端（每尺度组数 `C_s/8` = 3/4/12/40，共享该尺度唯一的 `RepLocalBlock`，每尺度一个可学习标量 sigmoid gate，初值 `sigmoid(-4)≈0.018`，同时融合 `fused_pre` 与 `delta`；两套前端推理时都在运行，不是 RepVGG 式零成本替换）。`cg_curved_all` 还可通过 `--head {plane,proto}` 在四个曲率 stage 的 `(L,u)` parts 上接入训练期辅助双曲头（UPerNet 欧氏 decoder 主头保持不变，`--head-weight` 控制深监督权重，输出 `[B,1,h,w]` logits 做深监督，部署时移除）；欧氏头仍是主预测头。`--curvature {learn,fixed}`、`--curv-branches {TSH,TS,TH,SH,T,S,H}`（默认 `TSH`，关闭某支做消融）与 `--curv-gate-init`（并行门控 logit 初值，默认 −4.0）用于归因；`calibrate_curved.py` 在冻结 CG 特征上按 stage/group 的 Q95 给出每库初始 `s_g`，`--curv-calibration` 注入并记入 manifest，`probe_curved_d0.py` 做 D0 冻结特征几何筛查（T/S/H/raw 线性探针 AP/AUROC）。其余 decoder、context、初始化随机流不变；现有 `cg_curved` 保留为仅第二尺度的对照。**均尚未上机训练**，设计来源见 `models_RepH/docs/temporary/RepH/RepH_v9_双曲闭路平行移动与结构重参数化.md`。

## 组件与开关

### TAR：时相融合与通道投影（`model/str_tar.py`）

| `--tar-variant` | 每尺度结构 | 训练/部署参数* | 用途 |
|---|---|---|---|
| `reparam`（默认） | `TemporalRep1x1`（concat / P+Q / Q−P 三支 1×1+BN，可折叠）→ SiLU → `RepLocalBlock` | 2.047125 / 1.935810 M | 主线基线 |
| `plain` | 单 1×1+BN → SiLU → `PlainLocalBlock` | 1.974157 / 1.935810 M | 去可折叠冗余的对照 |
| `diff` | `(P−Q).abs()` → 1×1+BN → SiLU → `PlainLocalBlock` | 1.943949 / 1.905602 M | 去掉学习式时相混合 |
| `spp` | 融合支 + `\|P−Q\|`→1×1→`RepSPPBlock`（1/3/5/7 DW 并行，可折叠成单个 7×7 DW + 1×1）→ 相加 → `RepLocalBlock` | 2.118293 / 1.995714 M | 多尺度差分池化 |
| `spp1` | 同上，但 SPP 只有 1×1 窗口 | 2.095509 / 1.983426 M | 分离"多尺度窗口"本身 |
| `cg` | `ChangeGateTARStage`：内容支 `SiLU(1×1[P,Q])`；差分支先把两期各除以 7×7 局部均值模长（曝光漂移抵消），再 `1×1[d⁺,d⁻]`；`σ` 门乘性调制内容、差分以单位权重相加（无 β 标量）→ `RepLocalBlock` | 2.093461 / 2.043842 M | Run4–Run7 主线 |
| `cg_curved` | 仅 stage2 换为 `CurvedTARStage`：7×7 局部归一化（replicate pad，无边界零偏置）→ `CurvedTriOp`（T=`L` 中点切向差分；S=`L−L̄` 邻域平行移动均值；H=`(Ω₊−I)L` 有序循环和乐；`s_g=clamp(e^{log s_g},1e-3,4)` 逐组可学，fixed/learn 同样限幅）→ `1×1[L,u,L⊙u]`+SiLU + `1×1 L` 差分 → `RepLocalBlock`；其余三尺度仍是 `ChangeGateTARStage` | 2.088025 / 2.038278 M | RepH-v9 探索；只替换第二尺度核心算子 |
| `cg_curved_all` | 四个尺度均保留 `ChangeGateTARStage` 与并行 `CurvedTARStage` 前端；每尺度共享唯一的 `RepLocalBlock`（挂在 ChangeGate 上，curved 前端 `with_block=False`）；每尺度一个可学习标量 sigmoid gate（logit 初值 −4.0，`sigmoid≈0.018`）同时融合 `fused_pre` 与 `delta`，现有粗到细差分传播不变 | 2.226708 / 2.176577 M | RepH-v9 探索；四尺度并行曲率前端、归因对照 |

\* 指 `--module none` + `--decoder-variant reparam` 时的整网参数。`spp`/`spp1` 额外输出每尺度差分特征 `D_s`，供 `--module difference` 使用；`diff` 在 `return_difference=True` 时也直接给出 `D_s`。

`cg_curved` 选项：`--curvature {learn,fixed}`（默认 `learn`；fixed 与 learn 的 `s_g` 都限幅到 `[1e-3,4]`）、`--curv-attn {uniform,hyp,euc}`（默认 `uniform`，仿真最优；`hyp` 为双曲距离注意力，`euc` 为距离对照）、`--curv-h-mode {cyclic,reverse,commutator,both}`（默认 `cyclic`）、`--curv-scale`（初始 `s_0`，默认 0.25，未校准时为标量）、`--curv-calibration`（`calibrate_curved.py` 输出的逐库逐 stage/group 初始 `s_g`）、`--curv-branches`（默认 `TSH`，如 `SH` 关掉 T 支做归因消融）、`--curv-gate-init`（仅 `cg_curved_all` 的并行门控 logit 初值，默认 −4.0，`sigmoid≈0.018`；`cg` 基线才是严格 no-op 对照）。部署只折叠三支的线性通道混合（`folded_weights`），几何量 `L̄/h` 仍在推理时计算，**不声称等价为普通卷积**或零成本分支折叠；这是可折叠几何重参数化/前向融合。`model/layers/curved_tar.py` 里的 `HypPlaneHead`/`HypProtoHead` 与仿真判决头数值一致（sim parity 测试），在 `cg_curved_all` 上可通过 `--head {plane,proto}` 作为辅助头作用在四个曲率 stage 的 `(L,u)` parts 上，输出 `[B,1,h,w]` logits 做深监督（`--head-weight`，默认 0.1）；主预测仍是共享欧氏 decoder 1×1 头，辅助头只在训练期参与损失，部署时从参数预算移除。`cg_curved` 本身只允许 `--head euc`（无曲率 stage2 的并行门控，辅助头只接在 `cg_curved_all` 的四个曲率 parts 上）。

`cg_curved_all` 沿用相同的曲率选项；每尺度额外有 `raw_gate_fuse`（1 个标量，logit 初值 −4.0，`sigmoid(-4)≈0.01799`，接近 cg 基线同时保留梯度），`stage.raw_gate_fuse` 同时控制 `pre = (1−α)·pre_cg + α·pre_curved` 与 `delta = (1−α)·delta_cg + α·delta_curved`；共享一只门控使 w/o HRA 臂（不消费 delta 流）也没有死参数，随后仍按 `d3+=up(d4), d2+=up(d3), d1+=up(d2)` 传播；`RepLocalBlock` 每尺度仍只有一个。`log_s` 与并行门控参数单列在 `curvature_no_decay` 优化器组（weight decay 0）；每轮训练日志打印 `[CURVED-DIAG]`（各 stage `s_g` 与门控值），训练结束把最终 `curvature`/门控/分支 RMS 写入 `curved_diagnostics.json`、`result.json` 和更新后的 `run_manifest.json`（`curvature_initial` 记录初始化值）。curved 构造位于 `torch.random.fork_rng()` 内，因此 baseline `cg` 的前端权重、edge head、decoder/context 随机流与 `cg` 完全一致（测试 `test_parallel_all_structure_and_shared_block` 校验）。

### 上下文：检索与写回（`model/layers/`）

| `--module` | 类 | 几何 | KV 来源 | context 参数 |
|---|---|---|---|---|
| `none` | `AuxiliaryContext` | — | 无检索，只出 guide | 193 |
| `hyperbolic` | `HyperbolicContext` | 曲率 −1 Lorentz 测地平方距离 | `T_s` 的类池化原型 | 11,477 |
| `matched` | `MatchedEuclideanContext` | 同一空间坐标的欧氏平方距离 | 同 H（逐位同构） | 11,477 |
| `difference` | `DifferenceContext` | 同 H | `\|P−Q\|` 的类池化原型（多一层 `LayerNorm(D_s)`） | 11,605 |
| `manifold` | `ManifoldContext` | 同 H，聚合轴可切 `--aggregate {lorentz,euclidean}` | 网格原型，KV 内容跟随 TAR 变体（`cg`/`diff` 时是 `D_s`），另有独立 support 头与 level 通路 | 见速查表（整网） |
| `qkv` | `EuclideanContext` | 欧氏 | Run5 遗留：压缩方式、读出、门控都不同 | 11,477 |

共同实现（`pyramid_context.py` / `hyperbolic_context.py`）：`X=LN(T_s)`，`p=σ(guide(X))`；按 `p`、`1−p` 分别归一化池化得到 `P⁺/P⁻`；`K=L(W_qk P/√d)`、`V=W_v P`（K、V 共用同一内容统计，`V` 留在欧氏空间），`Q=L(W_qk X/√d)`。打分 `−d²/(2τ²)+log(support)+scale_bias−log(M)`，τ 可学习（初值 0.5）。读出 `U=W_out[gate·(AV−mean_hw(AV))]`，残差 `T'_s=T_s+γ_s·U_s+local_s`（`local` 只在最细两层）。`γ` 零初始化，因此**推理时模块与 CTRL 等价**；训练开始后自行打开。

- `--support {mass,cell,pixel,none}`：类先验 `log(support)` 的来源；`cell` 是 `mass` 的别名。
- `--kv-hierarchy {flat,nested}`：`flat` 为 8/4/4/4（224 KV）；`nested` 为 8/4/2/1 并做父子 2×2 聚合（170 KV）。
- `--freeze-tau`：把 τ 冻结在实测中位数 0.4696。
- `--prototype-pooling {euclidean,lorentz}`（默认 `euclidean`）：`lorentz` 先把每个像素特征 lift 到双曲面再做类条件加权重心（Klein 重心），原型严格落在双曲面上、零参数增量。Run7 单因子实测 `lorentz` 比切空间均值低 **0.387 pp**（SYSU 82.824 vs 83.212），故默认仍是欧氏池化。
- `--aggregate {lorentz,euclidean}`（默认 `lorentz`）：`ManifoldContext` 的加权读出在哪个空间做；`euclidean` 只改聚合，打分仍在流形上。
- `--edge-weight` / `--edge-dilate` / `--edge-detach {none,retrieval}`：GT Sobel 边缘监督的权重、膨胀半径与梯度落点。`retrieval`（**默认**）让检索回写的边缘头输入先 `detach()`，边缘梯度只经 TAR 的 `D_s` 回传；Run6 在 SYSU 上实测 `none` 82.01 → `retrieval` 83.09（+1.09 pp，噪声 0.32），因此默认切断。
- `--context-heads {1,2,4}`：1 头 32 维（默认）；多头时 `head_dim=16`。

### 解码器与预测头（`model/str_dcr.py`、`model/casa_net.py`）

| `--decoder-variant` | 结构 | 部署参数增量 |
|---|---|---|
| `reparam`（默认） | 三级 `RepPairFuse1x1`（concat/sum/diff，可折叠）+ `RepLocalBlock`，再 `refine` | 基线 |
| `plain` | 融合换单 1×1+BN，局部块换普通 DW3+PW1 | −0.037 M |
| `none` | `SingleLevelDecoder`：只在最粗尺度上采样，细尺度只做残差相加 | −0.072 M |

预测头为 1×1（64→1），四级各算 BCE+Dice 深监督。**128² 细节头**（`--detail-head`）：两时相 128² 特征拼接 → 1×1(64) → DW3×3(replicate) → SiLU → 1×1(1，零初始化)，与上采样的 coarse 相加，新增 2,689 参数；`--detail-target {area,nearest-exact}` 决定 GT 下采样方式。guide 头只在训练期提供 0.1 系数（默认）的面积 BCE。

## 参数速查（训练 / 部署，M）

| module | tar | decoder | train / deploy |
|---|---|---|---:|
| none | reparam | reparam | 2.047125 / 1.935810 |
| none | spp | reparam | 2.118293 / 1.995714 |
| none | spp1 | reparam | 2.095509 / 1.983426 |
| none | diff | reparam | 1.943949 / 1.905602 |
| none | reparam | none | 1.974730 / 1.900802 |
| hyperbolic / matched | reparam | reparam | 2.058409 / 1.947094 |
| hyperbolic | spp | reparam | 2.129577 / 2.006998 |
| difference | spp | reparam | 2.129705 / 2.007126 |
| difference | diff | reparam | 1.955361 / 1.917014 |
| none | cg | reparam | 2.093461 / 2.043842 |
| manifold | diff | reparam | 1.961771 / 1.923424 |
| manifold | cg | reparam | 2.111283 / 2.061664 |
| none | cg_curved | reparam | 2.088025 / 2.038278 |
| manifold | cg_curved | reparam | 2.105847 / 2.056100 |
| none | cg_curved_all | reparam | 2.226708 / 2.176577 |
| manifold | cg_curved_all | reparam | 2.244530 / 2.194399 |
| none | cg_curved_all + `--head plane` | reparam | 2.351635 / 2.176577 |
| none | cg_curved_all + `--head proto` | reparam | 2.353051 / 2.176577 |

`--prototype-pooling`、`--aggregate`、`--support`、`--kv-hierarchy` 都是纯几何/统计选择，不改参数。

所有组合的部署折叠 `max|Δlogit| ≤ 5.96e-8`（CPU）/ `1.19e-7`（GPU），二值预测零像素差。

### RepH-v9 校准与 D0 探针

- `calibrate_curved.py --dataset-root <..> --dataset <name> --pretrained <encoder.pth> --limit 1024 --out curv_calibration.json`：冻结当前模型 encoder，在 train split 上收集每个 stage 的局部归一化双时相特征，按 stage/group 取 `Q95`，输出初始曲率 `s_g=clamp(1/(Q95+1e-8),1e-3,4)`（stage1–4 分别为 3/4/12/40 组）和 `pairs` 数；`--curv-calibration` 读取该 JSON 并在 manifest 记 `curv_scales` / `curv_calibration` 与 `curvature_initial`。未提供时训练入口会打印 `[CURV-WARNING]` 并在 manifest 标 `curv_calibration_status=default_uncalibrated`。
- `probe_curved_d0.py --run-dir <cg run> --dataset-root <..> [--curv-calibration curv_calibration.json] --out d0.json`：在冻结 CG encoder 的 stage2 (32×32) 特征上，用固定曲率算子构造 `T=||L||_g`、`S=||L−L̄||_g`、`H=||hvec||_g` 与 `raw=||z_A−z_B||_g` 四种特征，在 train 像素拟合标准化 logistic 探针并在 val 像素报告 AP/AUROC（`raw` 作为欧氏基线）。输出协议 `rep_h_v9_curved_d0_probe_v1`，这是上机训练前的 D0 筛查，不是检测模型指标。
- 诊断级别：D0 用上面的 `probe_curved_d0.py`；S0 用 `--curvature fixed --curv-calibration ...` 训练固定曲率对照；P1 用 `--curvature learn` 训练学习曲率。任何结果都保留 `cg` 严格对照，并记录 `--curv-branches` / `--curv-gate-init` 与选模口径。

## 训练协议（`train_CASA.py`）

`--module`、`--tar-variant`、`--decoder-variant` 之外，还有 `--selection-split {test,val}`、`--curvature`、`--curv-attn`、`--curv-h-mode`、`--curv-scale`、`--curv-calibration`、`--curv-branches`、`--curv-gate-init`、`--head {euc,plane,proto}`、`--head-weight`、`--detail-head`、`--detail-target`、`--support`、`--kv-hierarchy`、`--freeze-tau`、`--edge-weight`、`--edge-dilate`、`--edge-detach`、`--per-image-metrics`、`--interior-positive-weight`、`--guide-weight`、`--retrieval-weight`、`--encoder-lr-mult`、`--context-heads`、`--resume`。`cg_curved` 协议为 `rep_h_v9_curved_tri_v1`，`cg_curved_all` 协议为 `rep_h_v9_curved_parallel_all_v1`；当 `--head plane/proto` 时协议为 `rep_h_v9_curved_parallel_all_auxhead_v1`（只允许 `cg_curved_all`）。相关 manifest 记 `curvature`/`curv_attn`/`curv_h_mode`/`curv_scale`/`curv_scales`/`curv_calibration`/`curv_calibration_status`/`curv_branches`/`curv_gate_init`、`curv_gate=sigmoid_<init>_scalar_per_scale_fused_pre_and_delta`、`curvature_initial`、`curvature_no_decay_parameters` 以及 `head`/`head_weight`/`curved_head_scope`；其余变体仍用原协议 `PROTOCOL`。`--resume` 会同时校验协议、TAR 变体、head/head_weight、这些曲率/校准/分支/门控字段；并行变体带 edge supervision 时 edge source 记为 `tar_curved_parallel_change_evidence`。

- 每 epoch 在 `select_loader`（test 或 val，由 `--selection-split` 决定）上按阈值 0.5 的 F1 选权重，tie 时更新；manifest 记 `selection_split` / `independent_test`，val 选模才可称独立。
- 训练结束后在 val 上做 121 点阈值校准（`operating_point.py`），再在 test 上复测主阈值 0.5 与校准阈值。
- `--per-image-metrics` 在 test 时写 `per_image_cm.npz`（`index/tp/fp/fn` + `dataset/split/batch_size/threshold/list_sha256/protocol/seed/selection_split`），供图像级 bootstrap；`.dup-*` 中断目录没有 TEST 块，汇表时会被跳过。
- `strict_fp32_fold_v1`：关 TF32/开最高精度的上下文里做部署折叠对比，写 `deploy_check.json`；`verify_deployment` 首级容差 2e-4。
- forward 返回四级概率；`return_aux=True` 时返回 logits 与辅助量；`predict` 只出第一级；`diagnostics()` 给出半径、熵、尺度路由、门控与局部残差比例。

## 文件

- `model/casa_net.py`：整网、module/变体装配、128² 细节分支与部署折叠。
- `model/str_tar.py`：`TemporalRep1x1`、`DifferenceTemporal1x1`、`RepSPPBlock`、`SPPTARStage`、`MultiScaleTAR`。
- `model/str_dcr.py`：`RepPairFuse1x1`、`RepLocalBlock`、`PlainFuse1x1`、`PlainLocalBlock`、`SingleLevelDecoder`、`build_decoder`。
- `model/str_reparam.py`：DW3/PW1x1/PairFuse 的 FP64 折叠实现。
- `model/layers/pyramid_context.py`：池化、先验、尺度偏置、局部高通、诊断；`hyperbolic_context.py`：Lorentz 检索与门控写回；`difference_context.py`：差分 KV；`manifold_context.py`：独立 support 头、level 通路与流形聚合；`lorentz_ops.py`：提升与距离；`class_pooling.py`：一阶类池化。
- `model/layers/curved_tar.py`：RepH-v9 双曲几何（lift/中点/测地 log/平行移动/闭路和乐/`exp_map`）、`CurvedTriOp`、`CurvedTARStage`、`ParallelCurvedTARStage`（四尺度并行曲率前端，共享 ChangeGate 的 `RepLocalBlock`）及可作辅助头的 `HypPlaneHead`/`HypProtoHead`；`cg_curved` 只替换 stage2 且不替换 `RepLocalBlock`。`calibrate_curved.py` 为逐 stage/group 曲率校准，`probe_curved_d0.py` 为 D0 冻结特征探针。
- `dataset/`：列表读取、BGR→RGB、同步增广、ImageNet 归一化；`model/metric_tool.py`：混淆矩阵与指标。
- `train_CASA.py` / `operating_point.py` / `profile_CASA.py`：训练、阈值校准、显存与吞吐测量。
- 测试：`test_CASA.py`、`test_curved_tar.py`（21 项，含几何/头 sim parity、门控/部署折叠、辅助头接线与训练损失/梯度、边界局部归一化、曲率 no-weight-decay、校准收集与加载、分支/门控消融、D0 探针几何与 AP/AUROC 辅助函数；服务器只打包 `models/` 时 sim parity 自动 skip）、`test_ablation_variants.py`、`test_attribution.py`、`test_centered_readout.py`、`test_context_geometry.py`、`test_direct_geometry.py`、`test_hyperbolic_context.py`、`test_minor_goal.py`、`test_run4_modules.py`、`test_run7_modules.py`、`test_pyramid_context.py`、`test_interior_loss.py`、`test_data_pipeline.py`、`test_CASA_resume.py`（直接 `python <file>.py` 运行，全部通过；`check_run3_switches.py`、`check_per_image_metrics.py` 为在线检查脚本）。
- 诊断脚本：`analyze_hyperbolic.py`（冻结干预）、`analyze_arm_diagnostics.py`、`analyze_geometry_degeneracy.py`、`analyze_selectivity_ablation.py`、`analyze_evidence_postproc.py`（后两个依赖 scipy）。

实验矩阵与结论见根目录 [README.md](../README.md)、[SOURCES.md](SOURCES.md)、[HYPERBOLIC_DESIGN.md](HYPERBOLIC_DESIGN.md)，以及 `train_scripts/CASA-MinorGoal/Run{1,2,3,4,5,6,7}/` 与 `train_scripts/CASA-Pyramid/Run13–Run16/`。
