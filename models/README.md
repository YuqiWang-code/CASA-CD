# CASA-CD 工作模型源码（CASA-MinorGoal / Run13）

本轮只剩一条线：**HRA-LSD**（语义约束的局部变化分解）。协议 `casa_minor_run13_lsd_v1`。
更早的 Run10/Run11/Run12/Run12R 实现已从本树删除，需要时从 git 历史取回。

## 数据流

```
A,B (256², RGB)
  └─ shared MobileNetV2 ── 128²(16) / 64²(24) / 32²(32) / 16²(96) / 8²(320)
       ├─ stem (16ch,128²) ─→ HRA-LSD ─→ ΔF (16ch → 64ch)
       └─ 四级 (24/32/96/320) ─→ cg TAR ─→ DCR ─→ d1 (64ch,64²)
                                                  ├─ 1×1(64→1) ─→ base128
                                                  ├─ 64→16 ─→ bilinear S (16ch,128²)  ← 语义条件
                                                  └─ FineRefine(hidden 64ch,128²)
                                                        hidden' = hidden + γ⊙ΔF
                                                        out(1×1, 零初始化) + base128
  → bilinear 256² → sigmoid（辅助输出：四级深监督）
```

- **TAR**（`model/str_tar.py`，`cg`）：内容支 `SiLU(1×1[P,Q])` 与竞争门差分支并列。差分支先把两期各除以局部均值模长（曝光漂移抵消），再做 `1×1[d⁺,d⁻]`；`g=σ(1×1(pos−neg))` 零初始化（开局 0.5/0.5），`fused=block(g·n(content)+(1−g)·n(delta))`。
- **DCR + FineRefine**（`model/str_dcr.py`、`model/casa_net.py`）：可折叠 `reparam` 解码器；主输出在 128² 用编码器 stem 融合（`fuse→BN→SiLU→DW3×3→BN→SiLU→out(1×1)`，out 零初始化 ⇒ 开局 `logits=base128`），再 ×2。四级深监督权重 `1/.5/.25/.125`。
- **HRA-LSD**（`model/layers/hra_lsd.py`）：不压缩空间位置、无全局 QK、无原型。
  1. 两个时相的 16ch stem 共用 `LayerNorm + 1×1(16→16)` 投影（除 `√16`）；
  2. 两日期各做 **同一 3×3 中心加权质心**（`(1,2,1;2,4,2;1,2,1)/16`、replicate padding、stride 1）：欧氏直接平均；Lorentz 先 lift 到 `[√(1+‖z‖²), z]`，归一化加权 Minkowski 和落回单位双曲面；
  3. 以两质心的中点为共同锚：`U_L = Log_M(C_B) − Log_M(C_A)`（区域变化）、`U_C = Log_M(Y) − Log_M(X)`、`U_H = U_C − U_L`（局部细节）；
  4. 两分量各自平行移动到原点切空间，取 `|L|,|H|` 拼成 16 通道证据；
  5. `SiLU(1×1(16→16)) → SiLU(DW3×3,groups=16) → G⊙h → 1×1(16→64) → γ⊙` 写回 **FineRefine 的 64ch 特征，且在其 `DW3×3→BN→SiLU` 之前**（不是 1ch logits，也不是只能被线性头吸收的末端隐层）；`G=0.25+0.75·σ(1×1[S,h])`，S 是 DCR `d1` 经 `1×1(64→16)` 上采样得到的语义条件。门零初始化 ⇒ 开局 `G=0.625`；γ 零初始化 ⇒ 开局分支恒等。
- **guide**（训练专用）：`DiffGuide` 对四级 `D_s` 各做 `LayerNorm + 1×1→1`，面积 BCE 权重 0.1。`CTRL` 只有这个 guide，主通路恒等。

## 四个臂（Run13）

| `--module` | 几何 | detail | 说明 |
|---|---|---|---|
| `guide` | — | — | CTRL：单层 LN 差分 guide，主通路恒等 |
| `lsd --lsd-geometry euclidean --no-lsd-detail` | 欧氏 | 否 | E_LOW：只保留区域低通变化（H 的 8 列恒零） |
| `lsd --lsd-geometry euclidean` | 欧氏 | 是 | E_FULL：低通 + 局部细节 |
| `lsd --lsd-geometry lorentz` | Lorentz | 是 | H_FULL：质心/共同 Log + 平行移动 + 测地关系 |

三臂参数完全一致（+3,584：LN 32、16→16 投影 256、32→16 mix 512、DW3×3 144、64→16 语义 1,024、32→16 gate 528、16→64 输出 1,024、γ 64）。`detail=False` 仍走同一条参数路径，只是把 H 置零，不是更便宜的实现。

## 开关

| 开关 | 含义 |
|---|---|
| `--module {guide,lsd}` | 本轮只有这两个；`lsd` 建立 HRA-LSD 分支 |
| `--lsd-geometry {euclidean,lorentz}` | 局部质心、共同锚 Log、平行移动的几何（曲率固定 −1） |
| `--lsd-detail / --no-lsd-detail` | 是否保留局部细节分量 H |
| `--lsd-dim 8` | 逐位置嵌入维度 d |
| `--tar-variant cg` / `--decoder-variant reparam` | 本轮固定，不再暴露其他变体 |
| `--selection-split {val,test}` | 默认 `val`；test 选模必须注明"test 参与选模" |

## 优化器与训练

Adam `lr 5e-4, betas(0.9,0.99), eps 1e-8`；poly `(1−step/total)^0.9` + 200 步 warmup；encoder/body 耦合 L2 `1e-4`，`context.*` 的 Conv/Linear 解耦 `1e-4`，其余 0。四级 BCE+Dice 加权 `1/.5/.25/.125`，guide 项 0.1。`max_steps` 40k（按 epoch 向上取整），bs 32，256²。val F1@0.5 选 best（同分更新），test 阈值 0.5，benchmark 只在训练结束后用 `predict()`。

## 参数速查（训练 / 部署，M）

| module | 参数 |
|---|---:|
| `guide`（CTRL） | 2.072276 / 2.025667 |
| `lsd`（E_LOW / E_FULL / H_FULL） | 2.075476 / 2.028867 |

部署保留 `FineRefine` 的两个 BN（折叠会把死通道的放大带进 FP32）。guide 的训练参数计入训练参数；部署图保留但不执行。

## 文件

```
models/
  train_CASA.py            训练/评估/部署校验入口
  operating_point.py       阈值工作点
  dataset/                 数据读取与同步几何增广
  model/
    casa_net.py            CASANet、FineRefine（head_in/head_out 分离）、_primary
    mobilenet_v2.py        共享编码器
    str_tar.py             cg TAR（ChangeGateTARStage / MultiScaleTAR）
    str_dcr.py             可折叠 DCR 解码器
    str_reparam.py         重参数化卷积块
    edge_supervision.py    （本轮 edge 权重恒 0，保留供历史协议）
    metric_tool.py         混淆矩阵指标
    layers/
      hra_lsd.py           DiffGuide / HRALocalDecomposition / HRALSDContext
      lorentz_ops.py       NCHW lift / centroid / Log / PT / spatial_change_split
```

## 验证

```bash
cd models && python train_CASA.py --help
python models/test_hra_lsd.py          # 几何闭式、对称性、零初始化、梯度、折叠
cd train_scripts/CASA-MinorGoal/Run13 && python validate.py
```

几何细节与门限见 `../train_scripts/CASA-MinorGoal/Run13/PROTOCOL.md`。
