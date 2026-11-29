# Run12 — 局部时相关系差分（HRA-R）

本文件是 Run12 的预注册协议。Run12 的臂、门限、选模口径与训练设置在首个任务启动前
写入；事后不得调低门限，也不得用 test 反推结构。

## 1. 本轮要回答的问题

Run11 在 Run10 的全局原型检索上给出三条可独立开关的几何轴（成员池化 / 距离 / V 聚合），
24/24 项完成后，三条轴都没有可重复的精度收益，彼此也不可分，32 KV 与 224 KV 在 0.14 pp
内打平。结论不是"某个轴选错了"，而是**位置错了**：几何建在融合后的 `T_s` 上，每个区域
被压成两个类原型，目标身份与空间对应在检索之前就丢了。

Run12 把 HRA 的职责重新定义为：**在融合之前，逐位置比较两个时相的原生细尺度特征，
把局部关系变化证据在解码后按位置写回**。主方案不使用原型压缩，不构造全局 QK。

Run12 回答四个问题：

| 问题 | 对比 | 含义 |
|---|---|---|
| 直接的双时相细节通路是否有用 | `POINT − CTRL` | 融合前取 s0、按位置写回 d1 |
| 四邻域关系项是否额外有用 | `E_REL − POINT` | 单轴：关系列 |
| 局部距离用 Lorentz 是否更好 | `H_REL − E_REL` | 单轴：中心与关系的距离同时替换 |
| 最终候选是否优于对照 | `候选 − CTRL` | 功能门槛 |

`H_REL − E_REL` 打成稳定平手时选择欧氏臂，并结束"双曲带来精度"这条线；这不等于测量失败。

## 2. 结构

共同底座（与 Run10/Run11 完全一致，全部重新初始化）：

```
A,B 256² → 共享 MobileNetV2 → s0 24ch 64², s1 32ch 32², s2 96ch 16², s3 320ch 8²
        → MultiScaleTAR(cg) → T_s, D_s (64ch each)
        → DCR 由粗到细 → d1 64ch 64² → head(1ch) → FineRefine 128² → 256²
```

Run12 的模块 `model.layers.relational_change`：

```
F_A, F_B = s0 (24ch, 64²)
z^t = W · LN(F^t) / sqrt(d),  W: 24→16 无 bias, LN 为共享逐位置归一化
a_i = |z_i^A − z_i^B|                              (16 维)
m_i = log1p(d²(z_i^A, z_i^B))                      (1 维)
r_{i,δ} = |log1p(d²(z_i^A, z_{i+δ}^A)) − log1p(d²(z_i^B, z_{i+δ}^B))|   (δ ∈ {↑,↓,←,→}, 4 维)
R_i = [a_i, m_i, r_{i,↑}, r_{i,↓}, r_{i,←}, r_{i,→}] ∈ R^21
d̃1 = d1 + γ ⊙ W_o R,   W_o: 21→64 无 bias 普通初始化, γ 64 维零初始化
```

- 距离：欧氏 `d² = ||x−y||²`；Lorentz 曲率 −1，`L(z)=(sqrt(1+||z||²), z)`，
  `d² = acosh²(⟨L(x),L(y)⟩_L)`，用稳定式 `ξ = 0.5(||x−y||² − (t_x−t_y)²)` 与
  `acosh1p_squared(max(ξ,0))`，不构造 `(B,HW,HW)` 全 pairwise。
- 边界 replicate padding；不使用 roll。
- 证据分支对 A/B 交换严格对称；A=B 时 `R=0`。
- guide：四臂共用**单层 LayerNorm + 1×1** 的 `DiffGuide`，读 TAR 的 `D_s`，只用于训练期
  guide 监督。Run11 的对照经过两层 LN，与臂不完全同图，因此本轮 CTRL 必须重训。
- 部署：`gamma` 是普通参数，残差通路保留在部署图里；训练专用 guide 不参与部署，
  但其参数仍计入训练预算。

## 3. 臂

| 臂 | module | 中心证据 | 关系 4 列 | 距离 | 预算 |
|---|---|---|---|---|---|
| CTRL | `guide` | 无主通路（恒等） | — | — | 单层 LN guide |
| POINT | `rel` | `|zA−zB|` + `d_E²` | 精确 0 | Euclidean | s0 64² |
| E_REL | `rel` | 同上 | 四项 | Euclidean | s0 64² |
| H_REL | `rel` | 同上 | 四项 | Lorentz | s0 64² |

- 四臂同为 `--tar-variant cg`、`reparam` 解码、`detail_head=False`、`edge_weight=0`、
  `--selection-split val`。
- POINT 与 E_REL/H_REL 参数完全相同（关系列是精确零输入，输出投影仍为 21 通道），
  因此 `E_REL − POINT` 只回答"关系项是否额外有用"。
- 初始 `gamma=0`：四臂在同 seed 下主输出逐位相同（no-op 公平性）；预检会打开 gamma
  再验证分支确实不同。

已实测（本地 CPU，seed 2334，128²）：CTRL train/deploy = 2,072,276 / 2,025,667；
POINT/E_REL/H_REL = 2,074,116 / 2,027,507（+1,840）；折叠 max abs ≤ 4.2e-7，二值差 0。

## 4. 训练协议（冻结）

- 数据：`SYSU-CD-256` 先，`LEVIR-CD-256` 后；256²，bs 32，`num_workers=1`，
  `--per-image-metrics`，max_steps 40000，seed ∈ {2334, 2335}，`context_seed=2333`。
- 优化器：Adam lr 5e-4，betas (0.9, 0.99)，eps 1e-8；poly (1−step/total)^0.9，
  200 步 warmup；encoder/body wd 1e-4，context 投影解耦 wd 1e-4，其余 context no decay。
- 损失：四级 BCE + Dice 权重 (1, 0.5, 0.25, 0.125)，guide BCE 系数 0.1，
  geometric retrieval 0，edge 0，`detail_head=False`。
- 选模：val F1 @ 0.5，ties update；test 阈值固定 0.5。结果标注"val 参与选模"。
- 初始化：全部从 ImageNet MobileNetV2 预训练重新开始，不续 Run11/短训权重。
- GPU：只用物理 GPU0，两槽（`MINOR_GPUS=0 MINOR_SLOTS=2`）。

## 5. 预注册门限（val，两 seed 同号）

Run11 的 trunk 噪声 σ = 0.39 pp，实用门 = max(0.36, 1.5σ) = 0.59 pp。

| 对比 | 门限 |
|---|---|
| POINT − CTRL | 均值 ≥ +0.59 pp |
| E_REL − POINT | 均值 ≥ +0.36 pp |
| H_REL − E_REL | 均值 ≥ +0.36 pp，且另一库不显著退化 |
| 最终候选 − CTRL | 均值 ≥ +0.59 pp，且两库不同时变差 |

两 seed 反向或落在噪声内 → 补第三 seed 2336（CTRL + E_REL + H_REL 同时补）；仍不稳选欧氏。
LEVIR 是细长小目标库，SYSU 是主要功效库；报告两库分别给出，不合并。

## 6. 预检与验收

`prepare.py` 必须全部通过才建队列：

- `validate.py`：4 臂 × 2 seed 矩阵、CLI、参数、折叠（≤2e-4、二值差 0）、
  guide 参数跨臂一致、POINT 关系列为零、E/H 距离不同、A/B 对称、γ 打开后分支有效、
  carrier 梯度非零（head/fine/tar.stage1/context.guide/context.residual）。
- `prepare.py --fold-device cuda`：先打开 `context.residual.gamma` 再折叠，
  保证残差通路真的被折进部署图。
- 记录每臂参数、折叠差、二值差、峰值显存；一步真实梯度的 smoke loss 有限。

## 7. 产物与运行

- 运行目录：`/home/yqwang/outputs/CASA-CD/CASA-MinorGoal/Run12/<arm>/<dataset>/`
- 权重：`/share_datasets/yqwang/checkpoints/CASA-CD/CASA-MinorGoal/Run12/<arm>/<dataset>/`
- 冻结 runtime：`.../Run12/runtime`（`bootstrap.py` 写入逐文件 SHA-256）
- 顺序：
  ```bash
  python train_scripts/CASA-MinorGoal/Run12/bootstrap.py
  python .codex/ssh.py "cd .../Run12 && bash -lc 'source environment.sh && python prepare.py --fold-device cuda'"
  python outputs/remote_cmds/launch_remote.py "cd .../Run12 && source environment.sh && MINOR_GPUS=0 MINOR_SLOTS=2 python pipeline.py" outputs/CASA-CD/CASA-MinorGoal/Run12/pipeline.log
  ```
- 收集：`collect_results.py` → `compare.py`（门限裁决）→ `docs/experiment_metrics.xlsx`
  与 `docs/temporary/` TXT 快照。

## 8. 不做的事

- 不再训练 Run11 的三轴臂，不把 Run11 数字与本轮混门限；Run11 只作历史参考。
- 不做锚点/双曲卷积/原型压缩/粗层全局臂（留作 Wave B/C 的条件项）。
- 不通过 loss、阈值或挑 seed 制造优势；不在 test 上选结构。
- 不覆盖 Run11 的冻结 runtime 与权重。
