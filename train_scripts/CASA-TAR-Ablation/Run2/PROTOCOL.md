# CASA-TAR-Ablation / Run2 协议

协议名 `casa_tar_ablation_run2_v1`。背景：Run1 拆解了**旧** change-gate TAR，
在 SYSU 上发现四个机制门全部失败、注意力贡献约等于零；据此 `models/` 已按
`SymCGStage` 重构（严格对称的 change/content 双流 + 只读 change 证据的门 +
闭式 coarse→fine 传播）。本轮是精简消融，证明**重构后的 TAR** 有效，并把增益
归因到具体机制。不引入新模块、不改 SSR/上下文/训练配方，只跑 GPU0。

## 1. 结构与四个臂

`SymCGStage`（`--tar-variant cg`）每个尺度：

- **change 流**：`δ = SiLU(BN(Conv1x1(|P - Q|)))`（C→64），严格的 A↔B 对称；
- **content 流**：`SiLU(BN(Conv1x1(P + Q)))`（C→64），同样严格对称、不带符号；
- **门**：`sigmoid(Conv1x1(δ))`（64→64），只读 change 证据；
- **融合**：`fused = RepLocalBlock(δ + gate ⊙ content)`；
- **闭式传播**：stage4(8×8) 先算 δ4；stage3 用
  `δ3' = δ3 + α·σ(δ3) ⊙ Up(δ4)`（α 初始 0.25），stage2/stage1 同理。

| 臂 | `--tar-variant` | 说明 | 训练参数 | 部署参数 |
|---|---|---|---|---|
| SYMCG | `cg` | 重构 TAR（候选，全机制） | 2,021,047 | 1,970,916 |
| DIFF | `diff` | 最小 TAR：`|P-Q|` 单 1x1 + 3x3 DW 局部块，无门/无 content/无传播 | 1,973,683 | 1,923,808 |
| SYMCG_NOGATE | `cg_nogate` | 门冻结在 `sigmoid(0)=0.5`（四个门张量置零，部署态丢弃） | 2,021,047 | 1,954,276 |
| SYMCG_NOPROP | `cg_noprop` | 关闭闭式 coarse→fine 传播（α=0） | 2,021,047 | 1,970,916 |

其余开关全部固定：`--module manifold --decoder-variant reparam
--support mass --prototype-pooling lorentz --aggregate lorentz
--context-heads 1 --selection-split val`。

## 2. 三个对照与判据

判据全部按 seed、按数据集，均值不决定闸门：

| 对照 | 候选 − 参照 | SYSU 阈值 (pp) | LEVIR 阈值 (pp) |
|---|---|---|---|
| content_context（主） | SYMCG − DIFF | ≥ +0.36 | ≥ −0.36 |
| learned_gate | SYMCG − SYMCG_NOGATE | ≥ +0.36 | ≥ −0.36 |
| propagation | SYMCG − SYMCG_NOPROP | ≥ +0.36 | ≥ −0.36 |

- **content_context（主）**：重构 TAR 是否好于最小固定差分 TAR（content 流 +
  门 + 传播整体增益）。
- **learned_gate**：学习门相对常量 0.5 混合的增益。
- **propagation**：闭式 coarse→fine 传播的增益。

**TAR 有效性判定**（`compare.py` 的 roll-up）：

1. 主对照 `content_context` 在 **SYSU 两个 seed 都通过**；
2. 两个机制隔离 `learned_gate`、`propagation` **都通过**（增益可归因，不是
   靠多参数）；
3. 小目标保护通过（相对 `DIFF`：1–16 px 分量/像素召回下降 ≤1.00 pp，
   背景 FP 上升 ≤0.05 pp）；
4. 边界保护通过（`SYMCG` 相对 `DIFF`：SYSU BF1@2 ≥ +0.36 pp、
   LEVIR BF1@2 ≥ −0.36 pp、两个库 BF1@1 均 ≥ −0.36 pp）。

任一项缺失 = `pending`，任一项失败 = 不宣称重构 TAR 有效。阈值是工程预注册，
不是统计显著性（0.39 pp 是历史噪声量级，不是本轮方差）。

## 3. 任务矩阵

- 4 臂 × 2 seed（2334、2335）× 2 数据集（`SYSU-CD-256`、`LEVIR-CD-256`）
  = 16 个任务，`MAX_STEPS=40000`（SYSU 40125 / LEVIR 40182 步），
  batch 32，workers 1，FP32 + TF32。
- 顺序：SYSU 全部四臂两 seed，然后 LEVIR；同 seed 同库的对照相邻排队。
- 只在服务器 GPU0 上跑（`TARAB_GPUS=0`），`SLOTS=2`；GPU1 不使用。
- 并发预算：`DEFAULT_RESERVATIONS = {SYMCG/NOGATE/NOPROP 12800, DIFF 12400} MiB`
  （预检实测后以 `scheduling.json` 为准）。

## 4. 训练与初始化公平性

- 优化器/调度/损失/增强/选模全部沿用 Run7 `train_CASA.py`：Adam lr 5e-4、
  （0.9,0.99）、eps 1e-8，encoder/body 耦合 L2 1e-4、context 解耦 1e-4，
  poly 0.9 + 200 步 warmup，40000 步按 epoch 取整。
- 同一 seed 下 `SYMCG` 与 `SYMCG_NOPROP` 初始权重逐位相同；`SYMCG_NOGATE`
  只多四个置零的门张量（`Conv2d(64→64)`，每尺度一个）；`DIFF` 因参数更少，
  共享前缀（encoder/decoder/context）之后 RNG 流不同。`context_seed = seed`。
- 部署折叠：`SymCGStage` 把 change/content 的 BN 折进 1x1 conv，
  `RepDW3` 折成 3x3 + αI，`RepLocalBlock` 串行折叠；`cg_nogate` 额外丢弃
  门参数（从部署账本消失）；所有臂 `switch_to_deploy()` 幂等。

## 5. 本地/服务器验证

本地（CPU 即可）：

```bash
python models/test_symcg_tar.py -q                       # Sym-CG 模块回归
python train_scripts/CASA-TAR-Ablation/Run2/validate.py --skip-cli
TARAB_LOCAL_IO=1 python train_scripts/CASA-TAR-Ablation/Run2/validate.py
python train_scripts/CASA-TAR-Ablation/Run2/test_pipeline.py
TARAB_LOCAL_IO=1 python train_scripts/CASA-TAR-Ablation/Run2/prepare.py --skip-preflight --fold-device cpu
```

`validate.py` 检查：矩阵/闸门表、真实 trainer CLI、四臂参数与折叠
（≤2e-4 且二值一致）、同 seed 初始化公平性（NOPROP 逐位相同、NOGATE 仅门置零）、
机制开关确实改变输出（NOGATE 改 logit、NOPROP 改差分流、γ=1 时传播到 logit）、
逐模块梯度、单参数 no-op 守卫、以及真实 CLI 的 manifest/arch/result/evaluate
落盘与 resume。

服务器（预检，不训练）：先 `bootstrap.py` 冻结 runtime，再
`prepare.py --fold-device cuda:0 --preflight-device cuda:0`。20 步真实 batch-32
训练 + 全量 val + 已训练模型折叠，任一臂峰值超过 `reservation`、梯度非有限、
真实 val 为空则拒绝写 READY。

正式排队：`python pipeline.py`（PID 锁、预留显存、`--resume` 只在 `last.pth`
存在时附加；有日志无 checkpoint 直接拒绝覆盖）。

## 6. 结果口径

- 选模：`selection_split=val`，只报 val 选出的 epoch；TEST 只作描述性表格，
  不参与任何闸门。
- 每轮 `result.json` 记录 `validation_spatial_diagnostics`（BF1@0..3、
  1–16 px 分量/像素召回、背景 FP）与 `per_image_cm.npz`。
- 汇总：`collect_results.py` → `compare.py`；缺块一律 `pending`，
  不从 JSON 补数、不用 TEST 反向选模。
