# CASA-STRAC 工作模型源码（Run1）

本树只保留一条线：**CASA-STRAC**（Change-Aware Spatio-Temporal Reparameterized
Asymmetric Cross-Attention）。协议 `casa_strac_run1_v1`。更早的 Run13 HRA-LSD /
双曲实现已从本树删除，需要时从 git 历史取回。

三条 head 共用同一 MobileNetV2、同一 `cg` TAR、同一 DCR 与同一训练协议：

| `--module` | 说明 |
|---|---|
| `legacy` | Run13 guide 模式 FineRefine 原样冻结，作为同轮对照（含两个部署期保留的 BN） |
| `refine` | 新的 SSR：多通道语义 + 双向时序对 + 子像素证据，**不建 STRAC 参数** |
| `strac` | SSR + 跨日期/跨尺度压缩 KV 注意力写回 |

## 数据流

```
A,B (256², RGB)
  └─ shared MobileNetV2 ── 128²(16) / 64²(24) / 32²(32) / 16²(96) / 8²(320)
       ├─ 四级 (24/32/96/320) ─→ cg TAR ─→ DCR ─→ d1 (64ch,64²) … d4
       │        └─ 各尺度差分量 D_s ─→ DiffGuide ─→ G_s（面积 BCE，0.1）
       └─ stem (16ch,128²) ─┬─→ T0 = (T_AB+T_BA)/2        （双向时序对）
                            └─→ Q_t（128²，供 STRAC 的 query）
  U = bilinear(SiLU(1×1(64→32)(d1)))                32ch,128²
  R = SiLU(1×1(12→16)(PixelUnshuffle₂(|A−B|)))     16ch,128²
  C = STRAC(Q_A→K_B/V_AB, Q_B→K_A/V_BA)            32ch,128²  （仅 strac）
  P0 = PixelShuffle₂(1×1(32→4)(RepLocalBlock(32)(
         SiLU(BN(1×1([U, T0, R, C]))))))           → 256² 主 logits
  → sigmoid（辅助输出：四级深监督 1/.5/.25/.125）
```

- **TAR / DCR**：与 Run13 完全一致（`str_tar.py` 的 `cg` 竞争门、`str_dcr.py` 的可折叠
  `reparam` 解码器）。TAR 输出的四级差分量同时供 guide 监督。
- **SSR**（`model/fine_refine.py`）：`P_fuse` 为 112→32（`refine` 臂 80→32）1×1 无 bias +
  BN，`out` 为 32→4；主输出直接由 128² 的 4 通道子像素拼成 256²，**没有** coarse-logit
  旁路、没有零初始化 γ、也不再对主输出做一次 bilinear。新增 conv 用 PyTorch 默认 bias，
  `P_fuse` 前 80 列由专用生成器（0x5F0）生成、新增 32 列用 0x5F1 并缩放到公共列标准差的
  0.25 倍，因此 80 列与 112 列两条路径的前 80 列逐位相同。
- **STRAC**（`model/layers/strac.py`）：Q 在 128² 全网格（16,384 个 query/方向，16×16
  窗口 ×64）；K 取 64²/32² 两级、两日期共享投影；V 取双向 `BiTemporalSpatialRep` 与
  对应尺度语义。两级 K/V 都按 **两个软原型** 压缩：`z=clip((g−ḡ)/max(σ,0.25),−3,3)`，
  `w⁺=softmax(z)`、`w⁻=softmax(−z)`，同一 assign 同时服务两日期 K 与两方向 V；每个
  query 读 8 个局部 token + 32 个全局 token = 40 个 KV；每方向 512+32=544 个唯一 token。
  4 头 × 8 维，`F.scaled_dot_product_attention`，单次 `1/√8`。
  `--kv-mode fixed` 用棋盘格 `(−1)^(i+j)` 取代 guide 打分（消融）。
  `axis_report()` 的 `geometry` 在 guide/refine 臂为 `"none"`、STRAC 为 `"euclidean"`，
  `kv_tokens=544`、`positions_per_cell=[16,64]`、`grid_sizes=[16,4]`。
- **guide**：`DiffGuide` 对四级 `D_s` 各做 `LayerNorm + 1×1→1`，面积 BCE 权重 0.1；
  `change` 模式下同一份 G 还驱动 KV 原型，`G` 不 detach。

## 五臂（Run1）

| 臂 | `--module` | `--kv-mode` | `--source-rep` | 说明 |
|---|---|---|---|---|
| LEGACY | `legacy` | — | — | Run13 FineRefine 冻结对照 |
| REFINE | `refine` | — | — | SSR，无注意力 |
| STRAC_FIXED | `strac` | `fixed` | `rep` | 固定棋盘格原型（消融） |
| STRAC_PLAIN | `strac` | `change` | `plain` | V 源为普通 1×1（消融） |
| STRAC_FULL | `strac` | `change` | `rep` | 完整模型 |

## 开关

| 开关 | 含义 |
|---|---|
| `--module {legacy,refine,strac}` | 三条 head |
| `--kv-mode {fixed,change}` | 仅 `strac`：原型打分来自棋盘格或 change guide |
| `--source-rep {plain,rep}` | 仅 `strac`：V 的时序对来源用普通 1×1 还是可折叠 Rep 块 |
| `--chunk-windows 8` | 注意力按窗口分块，显存旋钮（所有 attention 臂必须一致） |
| `--attention-checkpoint` | 只对纯注意力块做 activation checkpoint；预检决定后各臂一致 |
| `--tar-variant cg` / `--decoder-variant reparam` | 本轮固定，不再暴露其他变体 |
| `--selection-split {val,test}` | 默认 `val`；test 选模必须注明"test 参与选模" |

## 优化器与训练

Adam `lr 5e-4, betas(0.9,0.99), eps 1e-8`；poly `(1−step/total)^0.9` + 200 步 warmup；
encoder/body 耦合 L2 `1e-4`，`context.*` 的 Conv/Linear 解耦 `1e-4`，其余 0。四级
BCE+Dice 加权 `1/.5/.25/.125`，guide 项 0.1。`max_steps` 40k（按 epoch 向上取整），
bs 32，256²。val F1@0.5 选 best（同分更新），test 阈值 0.5；`last.pth` 保存
`select_loader` 的生成器状态（修掉 Run13 存 test、恢复 val 的隐患）。

## 参数速查（训练 / 部署，M）

| module | 训练 | 部署 |
|---|---:|---:|
| `legacy` | 2.072276 | 2.025667 |
| `refine` | 2.079594 | 2.030422 |
| `strac`（`change/rep`、`fixed/rep`） | 2.096540 | 2.042758 |
| `strac`（`change/plain`） | 2.092060 | 2.042758 |

新增注意力（相对 REFINE 的训练参数）约 6,946；SSR 相对 LEGACY 约 +7,318（legacy 头
3,009 参数被替换）。部署侧 STRAC 全臂一致，因为 `plain` 只去掉训练期辅助分支。

## 文件

```
models/
  train_CASA.py            训练/评估/部署校验入口（protocol casa_strac_run1_v1）
  operating_point.py       阈值工作点
  dataset/                数据读取与同步几何增广
  test_strac.py            Run1 检查（S01–S12 + 折叠/初始化/梯度/no-op）
  model/
    casa_net.py            CASANet、STRACContext、_features/_primary
    mobilenet_v2.py        共享编码器
    str_tar.py             cg TAR（ChangeGateTARStage / MultiScaleTAR）
    str_dcr.py             可折叠 DCR 解码器
    str_reparam.py         重参数化卷积块
    fine_refine.py         SubpixelSemanticRefine（SSR）+ LegacyFineRefine
    edge_supervision.py    （本轮 edge 权重恒 0，保留供历史协议）
    metric_tool.py         混淆矩阵与连通域指标
    layers/
      diff_guide.py        DiffGuide / GuideContext
      temporal_spatial_rep.py  BiTemporalSpatialRep（双向时序对）
      compress_kv.py       细胞划分/原型权重/窗口 gather
      strac.py             STRAC 注意力
```

## 验证

```bash
cd models && python train_CASA.py --help
python -m pytest models/test_strac.py -q     # 33 项：形状、16484 query、40 KV、折叠、
                                             # 初始化公平、梯度、no-op
cd train_scripts/CASA-STRAC/Run1 && python validate.py
```

门限、预检与判定规则见 `../train_scripts/CASA-STRAC/Run1/PROTOCOL.md`。
