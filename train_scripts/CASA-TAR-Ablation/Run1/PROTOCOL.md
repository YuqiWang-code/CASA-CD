# CASA-TAR-Ablation / Run1 协议

协议名 `casa_tar_ablation_run1_v1`。目的：在当前 `models/`（Run7 主线：
`--module manifold` + Lorentz 原型聚合 + 原型池化）上，验证 TAR
（Temporal Aggregation / Reparameterized change-gate TAR）本身的有效性，
即证明 `--tar-variant cg` 不是无效模块，并拆开它的四个机制。

本协议只做消融验证，不引入新模块、不改 SSR/上下文/训练配方。

## 1. 问题与判据

七个臂覆盖三类对照：

- **主对照（change gate）**：`TAR_CG - TAR_DIFF`
  - `cg` 是当前 TAR：`sigmoid(1x1[delta, pos+neg])` 学习的竞争门 +
    `LocalContrast(7)` 局部对比归一 + 由粗到细的差分传播。
  - `diff` 是最小 TAR：`|P-Q|` 单 1x1 + 3x3 DW 局部块，没有任何门、没有
    多尺度竞合、没有传播。它作为“非平凡但最简单”的参照，避免拿
    “无 TAR”当对照造成的不公平比较。
- **机制隔离**（每个只关闭一个机制，其余与 `cg` 完全一致、参数同初始化流）：
  - `TAR_CG - TAR_NOCONTRAST`：去掉 `LocalContrast(7)`，改喂原始 `P,Q`
    给内容/差分 1x1。
  - `TAR_CG - TAR_NOGATE`：门改为常量 `0.5`（同参数、同初始化流，
    部署态丢弃门参数），检验“学习门”相对“固定 0.5 混合”的增益。
  - `TAR_CG - TAR_NOPROP`：关闭 coarse→fine 差分传播
    （`d3+=d4`、`d2+=d3`、`d1+=d2`），检验多尺度差分传播。
- **替代结构**：
  - `TAR_SPP - TAR_SPP1`：Run1 时代的 SPP 多尺度差分池化（核 3/5/7）
    相对单核 1x1 的增益，用于说明“多尺度”本身的价值。
  - `TAR_SPP - TAR_DIFF`：学习式时间融合 + SPP 相对最小 TAR 的增益。
  - `TAR_CG - TAR_SPP`（守卫）：当前 TAR 不弱于历史 TAR 结构。

判据（全部按 seed、按数据集判，均值不决定闸门）：

| 对照 | SYSU 阈值 (pp) | LEVIR 阈值 (pp) |
|---|---|---|
| change_gate（主） | ≥ +0.36 | ≥ −0.36 |
| contrast_norm | ≥ +0.36 | ≥ −0.36 |
| learned_gate | ≥ +0.36 | ≥ −0.36 |
| propagation | ≥ +0.36 | ≥ −0.36 |
| pooling_window | ≥ +0.36 | ≥ −0.36 |
| learned_temporal | ≥ +0.36 | ≥ −0.36 |
| full_vs_spp（守卫） | ≥ +0.36 | ≥ −0.36 |

**TAR 有效性判定**（`compare.py` 的 roll-up）：

1. 主对照 `change_gate` 在 **SYSU 两个 seed 都通过**；
2. 三个机制隔离中 **至少 2 个通过**；
3. 守卫 `full_vs_spp` 通过；
4. 小目标保护通过（相对 `TAR_DIFF`，1–16 px 分量/像素召回下降 ≤1.00 pp，
   背景 FP 上升 ≤0.05 pp）；
5. 边界保护通过（`TAR_CG` 相对 `TAR_DIFF`：SYSU BF1@2 ≥ +0.36 pp、
   LEVIR BF1@2 ≥ −0.36 pp、两个库 BF1@1 均 ≥ −0.36 pp）。

任一项缺失 = `pending`，任一项失败 = 不宣称 TAR 有效。阈值是工程预注册，
不是统计显著性（0.39 pp 是历史噪声量级，不是本轮方差）。

## 2. 七个臂

| 臂 | `--tar-variant` | 说明 | 训练参数 | 部署参数 |
|---|---|---|---|---|
| TAR_CG | `cg` | 当前 TAR（对照组基准候选） | 2,111,283 | 2,061,664 |
| TAR_DIFF | `diff` | 最小 TAR（参照） | 1,961,771 | 1,923,424 |
| TAR_SPP | `spp` | Run1 时代 SPP TAR | 2,136,115 | 2,013,536 |
| TAR_SPP1 | `spp1` | SPP 单核 1x1 版 | 2,113,331 | 2,001,248 |
| TAR_NOCONTRAST | `cg_nocontrast` | 去局部对比归一 | 2,111,283 | 2,061,664 |
| TAR_NOGATE | `cg_nogate` | 门固定 0.5 | 2,111,283 | 2,014,816 |
| TAR_NOPROP | `cg_noprop` | 关差分传播 | 2,111,283 | 2,061,664 |

其余开关全部固定：`--module manifold --decoder-variant reparam
--support mass --prototype-pooling lorentz --aggregate lorentz
--context-heads 1 --selection-split val`。

## 3. 任务矩阵

- 7 臂 × 2 seed（2334、2335）× 2 数据集（`SYSU-CD-256`、`LEVIR-CD-256`）
  = 28 个任务，`MAX_STEPS=40000`（SYSU 40125 / LEVIR 40182 步），
  batch 32，workers 1，FP32 + TF32。
- 顺序：SYSU 全部七臂两 seed，然后 LEVIR；同 seed 同库的对照相邻排队。
- 只在服务器 GPU0 上跑（`TARAB_GPUS=0`），`SLOTS=2`，单卡最多两个任务，
  另一个槽是否可用由实测显存决定；GPU1 不使用。
- 并发预算：`DEFAULT_RESERVATIONS = {TAR_CG 12800, TAR_DIFF 12400,
  TAR_SPP 13000, TAR_SPP1 12800, TAR_NOCONTRAST/NOGATE/NOPROP 12800} MiB`
  （预检实测后以 `scheduling.json` 为准）。

## 4. 训练与初始化公平性

- 优化器/调度/损失/增强/选模全部沿用 Run7 `train_CASA.py`，无任何改动：
  Adam lr 5e-4、（0.9,0.99）、eps 1e-8，encoder/body 耦合 L2 1e-4、
  context 解耦 1e-4，poly 0.9 + 200 步 warmup，40000 步按 epoch 取整。
- 同一 seed 下所有臂共享 encoder/TAR 1x1/decoder/context 的初始化顺序：
  `TAR_CG`、`TAR_NOCONTRAST`、`TAR_NOPROP` 的初始权重逐位相同；
  `TAR_NOGATE` 只多四个置零的门张量；`TAR_SPP/SPP1` 因核结构不同，
  共享前缀（encoder）相同。`context_seed = seed`。
- 部署折叠：`cg` 族把 `TemporalRep1x1`（concat/sum/diff）折成
  `cat(P,Q)` 上单个 1x1，`RepDW3` 折成 3x3 + αI，`RepLocalBlock` 串行折叠；
  `cg_nogate` 额外丢弃未使用的门（参数从部署账本消失）；
  `spp/spp1` 折叠各自分支。所有臂 `switch_to_deploy()` 幂等。

## 5. 本地/服务器验证

本地（CPU 即可）：

```bash
python models/test_run7_modules.py -q                 # Run7 模块回归
python train_scripts/CASA-TAR-Ablation/Run1/validate.py --skip-cli
TARAB_LOCAL_IO=1 python train_scripts/CASA-TAR-Ablation/Run1/validate.py
python train_scripts/CASA-TAR-Ablation/Run1/test_pipeline.py
TARAB_LOCAL_IO=1 python train_scripts/CASA-TAR-Ablation/Run1/prepare.py --skip-preflight --fold-device cpu
```

`validate.py` 检查：矩阵/闸门表、真实 trainer CLI、七臂参数与折叠
（≤2e-4 且二值一致）、同 seed 初始化公平性、机制开关确实改变输出、
逐模块梯度、单参数 no-op 守卫、以及真实 CLI 的 manifest/arch/result/
evaluate 落盘与 resume。

服务器（预检，不训练）：先 `bootstrap.py` 冻结 runtime，再
`prepare.py --fold-device cuda:0 --preflight-device cuda:0`。20 步真实
batch-32 训练 + 全量 val + 已训练模型折叠，任一臂峰值超过
`reservation`、梯度非有限、真实 val 为空则拒绝写 READY。

正式排队：`python pipeline.py`（PID 锁、预留显存、`--resume` 只在
`last.pth` 存在时附加；有日志无 checkpoint 直接拒绝覆盖）。

## 6. 结果口径

- 选模：`selection_split=val`，只报 val 选出的 epoch；TEST 只作描述性
  表格，不参与任何闸门。
- 每轮 `result.json` 记录 `validation_spatial_diagnostics`（BF1@0..3、
  1–16 px 分量/像素召回、背景 FP）与 `per_image_cm.npz`。
- 汇总：`collect_results.py` → `compare.py`；缺块一律 `pending`，
  不从 JSON 补数、不用 TEST 反向选模。
