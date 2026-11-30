# CASA-MinorGoal / Run12R 阶段结果（SYSU 四臂完成，LEVIR 进行中）

- 生成时间：2026-11-30 10:00（Asia/Shanghai）
- 协议：`casa_minor_run12r_highres_rel_v1`，`selection_split=val`，test 阈值 0.5
- 口径：结构裁决只用 **val `result.json.best_selection_f1`**（两 seed 配对）；TEST 只描述已冻结的 checkpoint，不参与选结构
- 数据：SYSU `CTRL` 复用 Run12 已完成两 seed（同一模型代码/协议，只读引用）；`POINT` / `E_REL` / `H_REL` 为本轮新训
- LEVIR 8 项仍在跑（2026-11-30 10:00 起 CTRL 对），本文只含 SYSU

## 1. 逐 seed TEST（SYSU-CD-256，仅描述）

| arm | seed | Recall | Precision | OA | F1 | IoU | Kappa | best epoch | 峰值 MiB | 折叠 maxdiff | 二值差 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| CTRL | 2334 | 78.50 | 86.59 | 92.06 | 82.35 | 69.99 | 77.24 | 22 | 9804 | 3.576e-07 | 0 |
| CTRL | 2335 | 79.79 | 86.17 | 92.21 | 82.86 | 70.73 | 77.83 | 34 | 9806 | 5.364e-07 | 0 |
| POINT | 2334 | 77.99 | 86.85 | 92.02 | 82.18 | 69.75 | 77.06 | 8 | — | — | 0 |
| POINT | 2335 | 76.78 | 87.04 | 91.83 | 81.59 | 68.91 | 76.37 | 10 | — | — | 0 |
| E_REL | 2334 | 80.57 | 84.64 | 91.97 | 82.56 | 70.29 | 77.34 | 25 | — | — | 0 |
| E_REL | 2335 | 77.53 | 86.89 | 91.94 | 81.95 | 69.41 | 76.78 | 34 | — | — | 0 |
| H_REL | 2334 | 79.06 | 85.08 | 91.79 | 81.96 | 69.43 | 76.65 | 4 | 11061 | 2.384e-07 | 0 |
| H_REL | 2335 | 79.32 | 85.73 | 92.01 | 82.40 | 70.07 | 77.24 | — | — | — | 0 |

两 seed 均值 TEST F1：CTRL 82.6008、POINT 81.8857、E_REL 82.2511、H_REL 81.9562。

## 2. 预注册裁决（SYSU，val）

| arm | val F1 (%) | 对比 | 逐 seed Δ（pp） | 均值 Δ（pp） | verdict |
|---|---:|---|---:|---:|---|
| CTRL | 81.5757 | — | — | — | reference |
| POINT | 80.9563 | CTRL | 2334 −0.646 / 2335 −0.592 | **−0.6194** | worse（均值 ≤ −0.59，两 seed 同负） |
| E_REL | 81.5481 | POINT | 2334 +0.897 / 2335 +0.286 | **+0.5918** | pass（≥ +0.36，两 seed 同正） |
| H_REL | 81.4727 | E_REL | 2334 −0.396 / 2335 +0.245 | **−0.0755** | inside noise（\|Δ\| ≤ 0.39，两 seed 反向） |

派生对照（同表数值直接相减）：`E_REL−CTRL = −0.0276`、`H_REL−CTRL = −0.1030`，均在 0.39 噪声内。

## 3. 结论

1. **stem 中心位移单独回写是有害的。** `POINT−CTRL = −0.62 pp`，两 seed 同负且越过 −0.59；best epoch 只有 8/10（CTRL 为 22/34），说明 γ 打开后训练更早进入过拟合/扰动区间。这条“高分辨率中心位移直连”通路不能作为净增益。
2. **八邻域关系项是唯一被证实的有效组件。** `E_REL−POINT = +0.59 pp`，两 seed 同正，过 0.36 门限；它把 POINT 的损失修回，但净效果只是与 CTRL 打平（−0.03）。
3. **双曲中点 Log + 平行移动没有独立贡献。** `H_REL−E_REL = −0.08 pp`，落噪声内且两 seed 方向相反。按预注册规则，几何平手选择欧氏，双曲作为“精度创新”的线在本轮结构上结束；若要保留双曲叙事，只能作为等价实现，不能宣称精度收益。
4. **契约结论：HRA-R2 整体没有超过 CTRL。** 两库裁决待 LEVIR 完成后给出，但 SYSU 主功效库上最优候选（E_REL）与 CTRL 的差是 −0.03 pp，不满足“任意候选−CTRL ≥ +0.59 且两 seed 同正”的功能门。

## 4. 复现与产物

- 训练日志（SYSU 已完成 6 项）：`docs/temporary/run12r_logs/<arm>-<seed>/train_log.txt`
- 快照（源码 + 指标表）：`docs/temporary/models_and_metrics_CASA-MinorGoal_Run12R.txt`
- 指标表：`docs/experiment_metrics.xlsx`（`Run=Run12R`，6 条 SYSU 记录；LEVIR 完成后补齐）
- 协议与门限：[PROTOCOL.md](../../train_scripts/CASA-MinorGoal/Run12R/PROTOCOL.md)
- 服务器产物：`/home/yqwang/outputs/CASA-CD/CASA-MinorGoal/Run12R/<arm>/<dataset>/`
