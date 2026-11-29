# CASA-MinorGoal / Run11：把 HRA 拆成三个可归因的几何轴（`casa_minor_run11_hra_v1`）

## 这一轮要回答什么

Run7 的 HRA 是"整块双曲"：成员池化、查询—原型距离、V 聚合三处同时用 Lorentz 几何，
一次消融只能说明"这套几何组合有/没有收益"，不能说明收益来自哪一处；Run7 的
`POOL_EUCLID 83.212 vs POOL_LORENTZ 82.824`（SYSU）又提示三个轴未必同向。
Run11 在 Run10 的 `ManifoldContext` 上做最小改造：数据流、`T` 查询、`D` 变化证据 K/V、
guide、类条件压缩、learned-share 先验、gamma 残差回写、DCR/FineRefine 全部不动，
只把三个几何开关拆开：

| 轴 | 取值 | 含义 |
|---|---|---|
| `member_pool` | `euclidean` / `lorentz` | 每格每类的逐像素投影如何聚成原型（K/V） |
| `distance` | `euclidean` / `lorentz` | 查询与原型如何比较（注意力 logits 里的距离项） |
| `value_aggregate` | `euclidean` / `lorentz` | softmax 权重如何聚合 V（`aggregate` 分支） |

坐标约定与 Run10 一致：`z = qk 投影 / sqrt(d)`（d=32）；Lorentz 曲率 −1，
`L(z) = (sqrt(1+||z||²), z)`；成员池化用 `spatial(S/sqrt(⟨S,S⟩_L))`，距离用
`lorentz_ops.pairwise_squared_distance`，V 聚合用 `ManifoldContext.aggregate`。
三轴全 `lorentz` 时与 Run10 `R_FULL`（224 原型、`FLAT_GRIDS`）逐 logit 一致
（本地冒烟 `max|HRA224 − R_FULL| = 0.000e+00`），因此 32 原型臂有 224 参照。

## 臂、对照与门限

| 臂 | TAR | HRA 轴（pool/dist/value） | 原型 | 说明 |
|---|---|---|---|---|
| `CTRL` | cg | 无（guide 在 D 上） | — | 无 HRA 的匹配对照 |
| `LOCAL` | cg | 无（只有局部细节支路） | — | 隔离 TAR+guide+局部残差 |
| `H32` | cg | H / H / H | 32 | Run10 几何放到 32 预算 |
| `E32` | cg | E / E / E | 32 | 参数/数据流完全匹配的 E-HRA |
| `E32_HV` | cg | E / E / H | 32 | 只换 V 聚合一个轴 |
| `H224` | cg | H / H / H | 224 | 高预算参照（`(8,4,4,4)`） |

* `CTRL` 与 `LOCAL` 的 guide 都从 `D` 上算（`--guide-source diff`），与 HRA 臂的 guide
  监督一致；Run10 的 `D_CG` 用的是 `T` 上的 guide，因此 **Run10 数字只作方向参考**，
  同轮结论只用 `CTRL`/`LOCAL`/`H32`/`E32` 配对比较。
* 32 原型 = `(2,2,2,2)`，224 = `(8,4,4,4)`；四级查询尺度全部保留，`retrieval_scales=0,1,2,3`。
* support 固定 learned share（`mass`）；Run10 的 `confidence`（`|2p−1|`）在 `p=0.5`
  梯度阻断，本轮不再使用。2026-11-27 的修正版复算确认：`R_COMPACT-*` 训练 40k 步后
  仍是 `share≡0.5`、`support≡1e-6`、`support_head` 梯度 0 —— 旧 `confidence` 臂实际是
  常数先验，不是可学习的可靠性先验（见 `docs/simulation/hyperbolic_v6/final_addendum/`）。
* 种子 2334 / 2335，`--selection-split val`，主阈值 0.5，bs 32，40k step，
  SYSU 先、LEVIR 后；只使用物理 GPU0，两槽（`MINOR_GPUS=0 MINOR_SLOTS=2`）。
* 门限（预登记，跑前写死）：`LOCAL vs CTRL`、`H32 vs LOCAL`、`E32 vs LOCAL` 用
  `max(0.36, 1.5σ) = 0.59 pp`；`E32_HV vs E32` 用一个噪声单位 `0.36 pp`；
  `H224 vs H32` 用 `−0.36 pp`（32 预算不得比 224 掉超过一个噪声单位）。
* 归因问题 `H32 vs E32` 不作为门限：打平也是结论（三个轴不等价于一块几何），
  不因此补跑或改口径。

## 预检与折叠

`prepare.py` 逐臂做 CPU 审计 + 一步 smoke，并在设备上折叠：

* 每臂 4 个 `(1,1,128,128)` 输出、有限、与 `module none/reparam` 控制不同（no-op 守卫）；
* 折叠 `strict_fp32_fold_v1` 首级 `max abs diff ≤ 2e-4`、二值差 0；
* 打开写回（`gamma_context = level_scale = 0.5`）后 `H32`/`E32`/`E32_HV` 输出两两不同，
  证明三个轴真的在起作用；
* 梯度非零：`tar.stage1.*`、`context.qk/v/out/gate`、`mean_gate`、`support_head`、
  `level.0`、`head`、`fine.out`；
* HRA 全 lorentz 与 `ManifoldContext` 同权重同输入 logits 一致（本地冒烟已过，
  服务器预检会重跑参数/折叠项）。

## 产物

* `outputs/CASA-CD/CASA-MinorGoal/Run11/<arm>/<dataset>/train_log.txt`（含
  `=== TEST RESULTS ===`）
* `params.json`（smoke 回填的 trainable/deploy 与 HRA 轴报告）、`comparison.md/json`
* 收尾：`docs/experiment_metrics.xlsx`、`docs/temporary/models_and_metrics_CASA-MinorGoal_Run11/`

## 运行

```bash
# 本地打包并上传（会拒绝覆盖已有 readiness.json）
python train_scripts/CASA-MinorGoal/Run11/bootstrap.py

# 服务器预检（GPU 折叠）
cd /home/yqwang/outputs/CASA-CD/CASA-MinorGoal/Run11/runtime/train_scripts/CASA-MinorGoal/Run11
source environment.sh && python prepare.py --fold-device cuda

# 队列（只 GPU0）
MINOR_GPUS=0 python pipeline.py
```

环境见 `.codex/SERVER.md`；连接只走 `.codex/ssh.py`，凭据不出现在输出里。

## 结果（2026-11-29，24/24 完成）

队列 2026-11-27 约 13:10 起跑（GPU0 两槽），2026-11-29 15:05 收尾。`H32-2334/SYSU`
在 epoch 96 遇 `CUDA_ERROR_LAUNCH_TIMEOUT`（驱动/抢占层瞬时错误，同配置另一 seed
正常），从 `last.pth` 续训到 107 epoch 后补出 TEST；其 val 最优仍是中断前的 epoch 25。

### 逐项 TEST（val 选模，阈值 0.5，两 seed）

**SYSU-CD-256**

| 臂 | F1-2334 | F1-2335 | 均值 | Recall | Precision | best epoch | 峰值显存 |
|---|---:|---:|---:|---:|---:|---|---:|
| CTRL | 82.2096 | 83.0125 | 82.6111 | 79.22 | 86.32 | 45/34 | 9,850 MiB |
| LOCAL | 82.3558 | 82.4180 | 82.3869 | 78.88 | 86.22 | 33/40 | 10,096 |
| H32 | 81.9459 | 82.4082 | 82.1771 | 78.41 | 86.34 | 25/20 | 10,727 |
| E32 | 82.5605 | 81.9721 | 82.2663 | 78.13 | 86.89 | 6/50 | 10,465 |
| E32_HV | 82.2317 | 83.5686 | 82.9001 | 80.12 | 85.91 | 25/13 | 10,487 |
| H224 | 82.1960 | 82.8406 | 82.5183 | 80.15 | 85.03 | 33/13 | 12,160 |

**LEVIR-CD-256**

| 臂 | F1-2334 | F1-2335 | 均值 | Recall | Precision | best epoch | 峰值显存 |
|---|---:|---:|---:|---:|---:|---|---:|
| CTRL | 90.9837 | 90.9636 | 90.9736 | 90.18 | 91.78 | 179/172 | 9,852 MiB |
| LOCAL | 91.0824 | 90.9858 | 91.0341 | 90.02 | 92.08 | 170/146 | 10,097 |
| H32 | 90.7570 | 91.1338 | 90.9454 | 90.19 | 91.72 | 125/180 | 10,713 |
| E32 | 91.0605 | 90.6895 | 90.8750 | 90.21 | 91.55 | 176/134 | 10,461 |
| E32_HV | 91.1184 | 90.8912 | 91.0048 | 90.36 | 91.66 | 169/171 | 10,487 |
| H224 | 90.9508 | 90.9689 | 90.9598 | 90.19 | 91.74 | 160/167 | 12,160 |

训练/部署参数：CTRL 2.072404 / 2.025795 M；LOCAL 2.077204 / 2.030595 M；
四个 hra 臂 2.090099 / 2.043490 M。折叠 `maxdiff` 2.98e-07–2.17e-05，二值差 0；
prepare 的 no-op 守卫（对 `module none` 控制）0.166–0.60，被替换层梯度检查全过。

### 门限裁决（pooled F1 差，pp）

| 对比 | 门限 | SYSU | LEVIR | 裁决 |
|---|---|---:|---:|---|
| LOCAL − CTRL | ≥ +0.59 | −0.224 | +0.061 | 不成立（noise 内） |
| H32 − LOCAL | ≥ +0.59 | −0.210 | −0.089 | 不成立 |
| E32 − LOCAL | ≥ +0.59 | −0.121 | −0.159 | 不成立 |
| E32_HV − E32 | ≥ +0.36 | +0.634 | +0.130 | SYSU 过数值线但 seed 反向（−0.329/+1.597），LEVIR noise 内；不作稳健结论 |
| H224 − H32 | ≥ −0.36 | +0.341 | +0.014 | 成立（32 预算不劣于 224） |
| H32 − E32（归因） | 记方向 | −0.089 | +0.070 | 打平 |

图像级配对 bootstrap（重采样 test 图像、pooled F1，2000–5000 次）：LOCAL−CTRL
SYSU [−0.52, +0.08]、LEVIR [−0.04, +0.17]；H32−LOCAL SYSU [−0.50, +0.08]、
LEVIR [−0.25, +0.08]；E32−LOCAL SYSU [−0.41, +0.16]、LEVIR [−0.29, −0.04]；
E32_HV−E32 SYSU [+0.35, +0.91]、LEVIR [+0.01, +0.27]；H32−E32 SYSU [−0.37, +0.18]、
LEVIR [−0.10, +0.26]。注意该区间只覆盖固定 checkpoint 内的图像抽样，
不覆盖训练 seed；seed 差（±0.3–1.6 pp）才是这些对比的主要不确定性。

### 结论

1. **在这条主干上，任何检索几何都不优于 LOCAL，也不优于 CTRL。** 四个 hra 臂与
   CTRL/LOCAL 的均值差全部落在 −0.22~+0.63 pp，两库符号不一致；三轴门限
   （+0.59）无一通过。
2. **三轴不可分。** H32 与 E32 打平（−0.09/+0.07），说明在 40K、两库条件下，
   成员池化/距离/值聚合的几何选择没有可测贡献；E32_HV 的 SYSU 高值由 seed 2335
   单点造成。
3. **32 KV 预算够用。** H224 只比 H32 高 0.34（SYSU，两 seed 同号）/0.01（LEVIR），
   却多 1.7 GB 显存；与 V6 冻结权重的"224→32 曲线平坦"一致，但这里是重新训练口径。
4. **模块开销是纯成本。** HRA 比 CTRL 多 17.7K 训练参数、~0.9 GB 峰值显存，
   却没有可重复的 F1 收益；这与 Run10 R_FULL/D_CG 的方向相反（那轮 D_CTRL 用
   reparam TAR，本轮 CTRL 用 cg + diff-guide，控制臂本身更强）。

### 产物

`outputs/CASA-MinorGoal/Run11/{<arm>/<dataset>/{train_log.txt,result.json,per_image_cm.npz},
comparison.md, comparison.json, params.json}`；指标表 `docs/experiment_metrics.xlsx`
（CASA-MinorGoal/Run11 24 行）；冻结快照
`docs/temporary/models_and_metrics_CASA-MinorGoal_Run11.txt`。
