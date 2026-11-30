# Run12R — 高分辨率局部时相关系差分（HRA-R2）

本文件是 Run12R 的预注册协议。臂、门限、选模口径与训练设置在首个任务启动前写入；
事后不得调低门限，也不得用 test 反推结构。

## 1. 本轮要回答的问题

Run12（已停训）把证据放在 TAR 之前的 `s0`（24ch，64²），并用 4 邻域关系写回 DCR 的
`d1`。停训前只完成了 SYSU 的 CTRL 对，无法回答任何结构问题。复盘给出的三条改动是
一起生效的，Run12R 只把它们作为一个新模块（HRA-R2）与旧 CTRL 比较，不拆分归因：

1. 中心位移不再用 `|z_A − z_B|` 直接当"位置"，而用双曲中点 `M` 处的 `Log` 再平行
   移动到原点，得到切空间位移 `v`；欧氏臂的 `v = z_B − z_A`。
2. 证据位置从 `s0`（64²）上移到编码器 stem（16ch，128²），并在 FineRefine 产出
   128² 主 logits 之后按位置回写，不再经过 64² 的 DCR 再上采样。
3. 邻域从 4 邻域扩到 8 邻域，并在写回前加一层 PW→DW3×3→PW 的局部混合。

主方案仍然不使用原型压缩、不构造全局 QK；全局检索在 Run11 已被证明没有可重复收益。

## 2. 结构

共同底座（与 Run10/Run11/Run12 完全一致，全部重新初始化）：

```
A,B 256² → 共享 MobileNetV2 → stem 16ch 128², s0 24ch 64², s1 32ch 32²,
                              s2 96ch 16², s3 320ch 8²
        → MultiScaleTAR(cg) → T_s, D_s (64ch each)
        → DCR 由粗到细 → d1 64ch 64² → head(1ch) → FineRefine 128²
        → L_base 128² →（rel 臂）L_new = L_base + ΔL → 256²
```

Run12R 的模块 `model.layers.relational_change`：

```
F_A, F_B = stem (16ch, 128²)
z^t = W · LN(F^t) / sqrt(d),  W: 16→16 无 bias, LN 为共享逐位置归一化, d = 16
a_i = |v_i|                                          (16 维，中心位移)
m_i = log1p(d²(z_i^A, z_i^B))                        (1 维，中心距离)
r_{i,δ} = |log1p(d²(z_i^A, z_{i+δ}^A)) − log1p(d²(z_i^B, z_{i+δ}^B))|,  δ ∈ N8  (8 维)
R_i = [a_i, m_i, r_1..r_8] ∈ R^25
h = SiLU(mix(R)),  mix: 25→16 1×1
h = SiLU(local(h)), local: 16→16 DW3×3, groups=16, replicate padding
ΔL = out(h ⊙ γ),  out: 16→1 1×1 无 bias, γ ∈ R^16 零初始化
```

- 通道顺序固定：`0:16` = 中心位移，`16:17` = 中心距离，`17:25` = 八方向关系。
- 距离：欧氏 `d² = ||x−y||²`；Lorentz 曲率 −1，`L(z) = (sqrt(1+||z||²), z)`，
  `d² = acosh²(⟨L(x),L(y)⟩_L)`（`⟨X,Y⟩_L = t_x t_y − x·y`）。稳定式
  `ξ = 0.5(||x−y||² − (t_x−t_y)²)`、`d² = acosh1p_squared(max(ξ,0))`；不构造
  `(B,HW,HW)` 全 pairwise。
- 双曲中点位移闭式（`c = t_A t_B − z_A·z_B`，`xi = c − 1`）：
  `v = factor · [dz − (t_B−t_A)(z_A+z_B)/(sqrt(2+2c)+t_A+t_B)]`，
  `factor = d/sqrt(2(c−1))`；`xi` 近零时 `factor → 1 − xi/12 + 3xi²/160`。
  性质：`||v||² = d²`、交换 A/B 反号、A=B 时 `v = 0`。
- 边界 replicate padding；不使用 roll；逐方向计算，不做 unfold 大张量。
- 证据分支对 A/B 交换严格对称；A=B 时 `R = 0`。
- 每位置权重共享（`mix/local/out` 是 1×1 与 DW3×3），不做每区域参数化。
- 参数：LN 32 + project 256 + mix 400 + local 144 + gamma 16 + out 16 = 864。
- 初始化：`out` 普通初始化，`gamma` 零初始化；因为 `out` 非零，γ 打开后任务梯度
  能立刻进入 `mix/local`，不会出现双零门控。
- guide：四臂共用**单层 LayerNorm + 1×1** 的 `DiffGuide`，读 TAR 的 `D_s`，只用于
  训练期 guide 监督；推理（`predict`）不执行 guide。
- 部署：`gamma` 是普通参数，残差通路保留在部署图里；训练专用 guide 不参与部署，
  但其参数仍计入训练预算。

## 3. 臂

| 臂 | module | 中心 | 关系 8 列 | 距离 | 证据位置 | 写回 |
|---|---|---|---|---|---|---|
| CTRL | `guide` | 无主通路（恒等） | — | — | — | — |
| POINT | `rel` | `|v|` + `d²` | 精确 0 | Euclidean | stem 16ch 128² | FineRefine 后 128² |
| E_REL | `rel` | 同上 | 八方向 | Euclidean | stem 16ch 128² | FineRefine 后 128² |
| H_REL | `rel` | 同上（中点 Log/PT） | 八方向 | Lorentz | stem 16ch 128² | FineRefine 后 128² |

- 四臂同为 `--tar-variant cg`、`reparam` 解码、`detail_head=False`、`edge_weight=0`、
  `--selection-split val`。
- POINT 与 E_REL/H_REL 参数完全相同（关系列是精确零输入，`mix` 仍为 25 通道），
  因此 `E_REL − POINT` 只回答"八邻域关系是否额外有用"。
- 初始 `gamma=0`：四臂在同 seed 下主输出逐位相同（no-op 公平性）；预检会打开 gamma
  再验证分支确实不同。

已实测（本地 CPU，256²）：CTRL train/deploy = 2,072,276 / 2,025,667；
POINT/E_REL/H_REL = 2,073,140 / 2,026,531（+864）；折叠 max abs ≤ 1.8e-7，二值差 0。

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
- 复用：SYSU CTRL 对来自 Run12（同一模型代码、同一协议，已完成），只读引用；
  LEVIR CTRL 对在本轮补训。结构决策仍以 val 为准。

## 5. 预注册门限（val，两 seed 同号）

Run11 的 trunk 噪声 σ = 0.39 pp，实用门 = max(0.36, 1.5σ) = 0.59 pp。
裁决基准是每项 `result.json` 的 `best_selection_f1`（val），TEST 只描述。

| 对比 | 门限 |
|---|---|
| POINT − CTRL | 均值 ≥ +0.59 pp，两 seed 同正 |
| E_REL − POINT | 均值 ≥ +0.36 pp，两 seed 同正 |
| H_REL − E_REL | 均值 ≥ +0.36 pp，两 seed 同正，另一库无明确退化 |
| 最终候选 − CTRL | 均值 ≥ +0.59 pp，主库两 seed 同正，另一库不低于 −0.36 |

两 seed 反向或落在噪声内 → 补第三 seed 2336（几何争议补 CTRL + E_REL + H_REL；
关系争议补 POINT）；仍不稳选欧氏。不用 TEST 触发补 seed。SYSU 是主要功效库，
LEVIR 是细长小目标库，报告两库分别给出，不合并。

## 6. 预检与验收

`prepare.py` 必须全部通过才建队列：

- `validate.py`：4 臂 × 2 seed 矩阵、CLI、参数、折叠（≤2e-4、二值差 0）、
  guide 参数跨臂一致、POINT 关系列为零且 `mix` 对应列任务梯度为 0、E/H 证据不同、
  A/B 对称、γ 打开后分支有效、`predict` 不调用 guide、carrier 梯度非零
  （head/fine/tar.stage1/context.guide/context.residual）。
- `prepare.py --fold-device cuda`：先打开 `context.residual.gamma` 再折叠，
  保证残差通路真的被折进部署图；折叠二值差断言 0。
- 记录每臂参数、折叠差、二值差、峰值显存；一步真实梯度的 smoke loss 有限。
- 健康检查：FP64 参考（显式 lift/内积/中点 Log/PT）、近零与大半径稳定性、
  真实任务损失下 γ 初始梯度非零、E/H 真实短训各一次。

## 7. 产物与运行

- 运行目录：`/home/yqwang/outputs/CASA-CD/CASA-MinorGoal/Run12R/<arm>/<dataset>/`
- 权重：`/share_datasets/yqwang/checkpoints/CASA-CD/CASA-MinorGoal/Run12R/<arm>/<dataset>/`
- 冻结 runtime：`.../Run12R/runtime`（`bootstrap.py` 写入逐文件 SHA-256）
- 顺序：
  ```bash
  python train_scripts/CASA-MinorGoal/Run12R/bootstrap.py
  python .codex/ssh.py "cd .../Run12R && bash -lc 'source environment.sh && python prepare.py --fold-device cuda'"
  python outputs/remote_cmds/launch_remote.py "cd .../Run12R && source environment.sh && MINOR_GPUS=0 MINOR_SLOTS=2 python pipeline.py" outputs/CASA-CD/CASA-MinorGoal/Run12R/pipeline.log
  ```
- 收集：`collect_results.py` → `compare.py`（val 门限裁决）→ `docs/experiment_metrics.xlsx`
  与 `docs/temporary/` TXT 快照。

## 8. 不做的事

- 不拆分归因三项改动：本轮只回答 HRA-R2 整体是否优于 CTRL；三项的单独贡献留作
  Wave B 消融。
- 不做锚点/双曲卷积/原型压缩/粗层全局臂（留作 Wave B/C 的条件项）。
- 不通过 loss、阈值或挑 seed 制造优势；不在 test 上选结构。
- 不覆盖 Run11/Run12 的冻结 runtime 与权重。

## 9. 阶段结果（2026-11-30 10:00，SYSU 四臂完成）

| SYSU | val F1 (%) | 对 CTRL | 对 POINT | verdict |
|---|---:|---:|---:|---|
| CTRL（Run12 复用） | 81.5757 | — | — | reference |
| POINT | 80.9563 | −0.6194 | — | worse（两 seed 同负，越过 −0.59） |
| E_REL | 81.5481 | −0.0276 | +0.5918 | 对 POINT pass；对 CTRL 打平（噪声内） |
| H_REL | 81.4727 | −0.1030 | — | 对 E_REL inside noise（−0.396 / +0.245） |

- TEST（仅描述，两 seed 均值）：CTRL 82.6008、POINT 81.8857、E_REL 82.2511、H_REL 81.9562。
- POINT 的 best epoch 只有 8/10（CTRL 22/34）：高分辨率中心位移单独回写会让训练更早过拟合。
- E_REL 把 POINT 的损失修回（关系项有效），但净收益为零；H_REL 与 E_REL 不可分，按预注册选欧氏。
- 功能门（任意候选−CTRL ≥ +0.59 且两 seed 同正）在 SYSU 未过；LEVIR 完成后给最终裁决。

详细表与逐 seed 数值：[阶段结果](../../../docs/temporary/CASA-MinorGoal_Run12R_partial_results.md)；日志：[run12r_logs](../../../docs/temporary/run12r_logs/)。
