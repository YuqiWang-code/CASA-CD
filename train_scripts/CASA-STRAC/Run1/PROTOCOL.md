# Run1 — CASA-STRAC：变化感知的压缩 KV 双时相交叉注意力

本文件是 Run1 的预注册协议。臂、门限、选模口径与训练设置在首个任务启动前写入；
事后不得调低门限，也不得用 TEST 反推结构。

## 1. 本轮要回答的问题

Run13 的 HRA-LSD 把双曲/欧氏局部变化分解写回 FineRefine，但 CONTEXT_WEIGHT 系数的收益
没有跨过噪声；复盘给出的判断是：**问题不在"再换一个差异表示"，而在 128² 主预测阶段
缺少跨时相、跨尺度的选择性证据**。Run13 的 128² 特征只有 stem 差值与 DCR 最细层的
语义上采样，时间是单向的（A−B 取绝对值），空间是局部的（3×3）。

Run1 因此把主预测头拆成两部分：

- **SSR（Subpixel Semantic Refine）**：把 128² 的四个来源（语义 U、时相 T0、原始差分 R、
  注意力 C）拼成 112 通道，经 1×1 融合 + RepLocalBlock + PixelShuffle 直接输出 256² logits。
  不再有 coarse logits 残差，也不再有零初始化 γ。
- **STRAC（Change-Aware Spatio-Temporal Reparameterized Asymmetric Cross-Attention）**：
  在 128² 上做**完整 Q、压缩 KV** 的跨时相交叉注意力。Q 覆盖全部 16384 位置；
  K/V 由 G1/G2 引导的两个软原型池化到 512/32 个 token；每个 query 只看 8 个局部
  token + 32 个全局 token（40 个 KV），4 头 × 8 维。

要回答的问题与对应臂：

1. SSR 本身（相对旧 FineRefine）是否更好（REFINE vs LEGACY，0.36 pp）；
2. 加入 STRAC 是否更好（STRAC_FULL vs REFINE，0.36 pp）；
3. 变化引导的原型分配是否有用（STRAC_FULL vs STRAC_FIXED，0.36 pp）；
4. 可重参数化的双向时相值是否有用（STRAC_FULL vs STRAC_PLAIN，0.36 pp）；
5. 整体是否跨过 LEGACY（STRAC_FULL vs LEGACY，SYSU 0.59 pp / LEVIR −0.36 pp）。

任一门不成立即停在该层，不在同一条线上继续调参。

## 2. 结构

共同底座（全部从 MobileNetV2 预训练权重重新初始化，不续任何 Run13 权重）：

```
A,B 256² → 共享 MobileNetV2 → stem 16ch@128², F1 24ch@64², F2 32ch@32²,
                               F3 96ch@16², F4 320ch@8²
        → MultiScaleTAR(cg) → T1..T4 + D1..D4（64ch）
        → DiffGuide(D1..D4) → G1..G4（训练专用 1ch 面积监督）
        → DCR → d1 64ch@64² .. d4 64ch@8²
        → S_s = SiLU(P_sem(d_s))，P_sem 为共享 64→32 1×1（bias 有）
        → U = bilinear(S1, 128²)                      d1 64ch@64² → S1 32ch@64² → 128²
        → T0 = (T_AB + T_BA)/2                        BiTemporalSpatialRep(16→32) @128²
        → R  = SiLU(Conv1×1(12→16, PixelUnshuffle₂(|A−B|)))   @128²
        → C  = STRAC(S_A, S_B, F1/F2, U, G1/G2)       32ch @128²
        → SSR: Concat(U,T0,R,C)=112 → 1×1→32 + BN → SiLU
               → RepLocalBlock(32) → 1×1 32→4 → PixelShuffle₂ → 主 logits 256²
        → 其余三级 head(1ch) 上采样到 256² 作深监督
```

- `BiTemporalSpatialRep(cin, 32)`：`TemporalRep1x1(cin,32)`（可重参数化的
  `cat`/`sum`/`diff` 三分支）→ SiLU → `RepDW3(32)`（可重参数化的 3×3 深度卷积）；
  A→B 与 B→A 两个方向在同一 batch 内成对计算；这里的“取平均”只发生在
  `BiTemporalSpatialRep` 内部（T0 与时相值），STRAC 的两个方向输出是各自检索后再平均。
- `STRAC`（`model/layers/strac.py`）：
  - Q：`LN32(P_Q([LN16(S_t), U, coord128]))`，`P_Q: 50→32`，两日期共享；
  - K：`LN32(P_K^s([LN(F_s,t), coord_s]))`，`P_K^1: 26→32`、`P_K^2: 34→32`，两日期共享，
    压缩后再 LN；V：`P_V([BiTSR(F_s,A,F_s,B), S_s])`，`P_V: 64→32`，两尺度两方向共享；
  - 压缩：`z_i = clip((g_i − ḡ)/max(sqrt(mean((g−ḡ)²)+1e-6), 0.25), −3, 3)`，
    `w⁺ = softmax(z)`、`w⁻ = softmax(−z)`，同组权重同时用于两个日期的 K 和两个方向的 V；
  - 窗口：128² 切成 8×8 个 16×16 query 窗口；64² 的对应 8×8 区域 = 2×2 个 4×4 cell
    → 8 个局部 token；32² 级（F2/d2）给 32 个全局 token（4×4 cell × 2 原型），所有窗口共享；
  - 方向：Q_A→K_B/V_AB 与 Q_B→K_A/V_BA，合并后取平均，`P_O: 32→32`，回写 128²；
  - `F.scaled_dot_product_attention`，dropout 0，缩放只有 1/√8，chunk_windows=8；
  - `--kv-mode fixed` 用棋盘格 `z_ij=(−1)^(i+j)` 替代变化引导，其余逐位相同；
  - `--source-rep plain` 关闭 V 的双向时相重参数化分支，其余逐位相同。
- SSR：`P_fuse` 为 1×1 无 bias + BN；`P_out` 为 1×1 32→4；主 logits 直接由
  PixelShuffle 产生，不做双线性上采样、不加 coarse 残差、没有零初始化门。
  新增 conv 用 PyTorch 默认 bias、Kaiming 主路初始化；重参数化辅助分支沿用
  `skip_init` 零初始化。`P_fuse` 的前 80 列由专用生成器（种子 0x5F0）生成，
  新增 32 列用种子 0x5F1 并缩放到公共列标准差的 0.25 倍。
- REFINE 臂构建 SSR 时不建 C 列（80 输入）也不建任何 STRAC 参数。
- LEGACY 臂保留 Run13 的 FineRefine（coarse logits + `1×1(1+32 stem)→BN→SiLU→
  DW3×3→BN→SiLU→1×1(零初始化)`），作为同协议对照。
- guide：`DiffGuide` 对四级 `D_s` 做 `LayerNorm + 1×1→1`，面积 BCE，系数 0.1；
  训练时四级都算；`predict()` 只在 change 臂计算 G1/G2（两级），用于压缩分配。

## 3. 臂

| 臂 | `--module` | `--kv-mode` | `--source-rep` | 作用 |
|---|---|---|---|---|
| LEGACY | `legacy` | — | — | Run13 FineRefine，同协议对照 |
| REFINE | `refine` | — | — | 只换 SSR，无注意力 |
| STRAC_FIXED | `strac` | `fixed` | `rep` | 固定棋盘分配，控制"变化引导" |
| STRAC_PLAIN | `strac` | `change` | `plain` | 关掉双向时相重参数化值 |
| STRAC_FULL | `strac` | `change` | `rep` | 完整模型 |

- 数据集：SYSU-CD-256、LEVIR-CD-256。
- 种子：2334、2335（每个臂 × 数据集 × 种子各一个任务，共 20 个）。
- 训练步数 40000（向上取整到 epoch：SYSU 40125、LEVIR 40182），batch 32，workers 1，
  FP32 + 现有 TF32 设置；`--module` 必填，`--tar-variant cg`、`--decoder-variant reparam` 固定。
- 优化器与 Run13 完全一致：Adam lr 5e−4，(0.9,0.99)，eps 1e−8；encoder/主干耦合
  L2 1e−4；`context.*` 的 conv/linear 解耦 L2 1e−4，其余 0；多项式 0.9 + 200 步 warmup。
- 损失不变：四级 BCE+Dice 加权 (1, .5, .25, .125) + 0.1 × guide 面积 BCE。
- 选模口径 `--selection-split val`（默认），TEST 只作报告；`independent_test` 记 True。
- 初始化公平性：同种子下 5 个臂的 encoder/tar/DCR/head/guide 初值逐位相同；
  STRAC 在独立 `fork_rng(context_seed)` 中构建；SSR 的 `P_fuse` 用 `skip_init` 加
  固定种子（0x5F0/0x5F1）生成，因此不消耗 context 的 RNG；`P_fuse` 前 80 列在 80 输入与 112 输入之间
  逐位相同，新增 32 列标准差取公共列的 0.25 倍；`plain` 与 `rep` 的主路初始化相同。

## 4. 门限（只用 VAL，配对种子）

| 对照 | 数据集 | 门限 |
|---|---|---|
| REFINE − LEGACY | SYSU | 两个种子都 ≥ +0.36 pp |
| REFINE − LEGACY | LEVIR | 两个种子都 ≥ −0.36 pp |
| STRAC_FULL − REFINE | 两库 | 两个种子都 ≥ +0.36 pp |
| STRAC_FULL − STRAC_FIXED | 两库 | 两个种子都 ≥ +0.36 pp |
| STRAC_FULL − STRAC_PLAIN | 两库 | 两个种子都 ≥ +0.36 pp |
| STRAC_FULL − LEGACY | SYSU | 两个种子都 ≥ +0.59 pp |
| STRAC_FULL − LEGACY | LEVIR | 两个种子都 ≥ −0.36 pp |

保护门（防止用整体指标换局部质量）：

- 1–16 px 小目标：component / pixel recall 下降不超过 1.00 pp，背景 FP 上升不超过 0.05 pp；
- 边界：BF1@2 相对 LEGACY ≥ +0.36 pp，BF1@1 不低于 −0.36 pp（SYSU 允许持平即止步）。

## 5. 静态检查（`models/test_strac.py`，S01–S12）

S01 五臂形状与参数预算；S02 Q 每方向 16384、64 个 16×16 窗口；S03 KV 512/32、
40/query；S04 cell 顺序；S05 窗口往返；S06 两日期 K 与两方向 V 共享权重；
S07 权重非负/归一/常数引导退化为均匀/有限；S08 方向正确性；S09 两尺度都参与；
S10 4 头 × 8 维、FP64 参考、只缩放一次；S11 PixelUnshuffle/Shuffle 往返、
主 logits 256² 无插值；S12 label/mask 不改变推理 logits。另有逐臂部署折叠
（≤2e−4、二值不一致 0）、梯度可达性与 no-op 守卫。

## 6. 预检（服务器，不训练）

1. `bootstrap.py` 冻结 runtime，写逐文件 SHA-256 与 `source_manifest.json`；
2. `validate.py` 在 staging 树上重跑静态审计；
3. `prepare.py` 跑单测、逐臂 smoke、设备上折叠，然后对 **5 臂 × 2 数据集**
   各跑 batch 32 的 20 步真实训练 + 全量 val：记录 step 时间、峰值显存、val F1、
   SDPA 后端，写入 `analysis/preflight/`；
4. 峰值显存必须低于该臂预留；任一失败不写 `readiness.json`。

## 7. 复现

```bash
# 本地（CPU）
cd train_scripts/CASA-STRAC/Run1
STRAC_LOCAL_IO=1 STRAC_SOURCE_MODELS=../../../models \
    python prepare.py --skip-preflight --fold-device cpu

# 服务器
python bootstrap.py
cd /home/yqwang/outputs/CASA-CD/CASA-STRAC/Run1
source environment.sh && python prepare.py
python pipeline.py --dry-run
python pipeline.py            # 正式训练，需用户批准
```
