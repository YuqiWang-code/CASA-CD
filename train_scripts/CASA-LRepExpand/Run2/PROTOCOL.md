# CASA-LRepExpand / Run2 协议（开跑前登记，2026-12-10）

## 是什么

把 CASA-CD 的**双曲空间结构重参数化**从 Run1 的 LRepOpt 换成 LRepExpand
（训练多支路、部署折叠单路、折叠数学等价得到显式保证），并叠加 `hra_opt`
（Lorentz 流形读出残差）优化 HRA。回答三个预登记问题：

1. **重参数化等价性**：LRepExpand 的部署图 maxdiff 是否严格为 0（REPARAM 为 ≤2e-4）？
2. **效率**：训练参数是否显著高于部署（训练/部署参数比 1.05×），模块级展开 2.09–3.31×；
   LRepExpand 与 REPARAM 的部署参数差是否只有 19（每块一个锚标量）？
3. **准确率**：LRepExpand 相对 REPARAM 是否守门；在此基础上 HRA_OPT 是否带来不一致收益？

## 臂与预登记门（seed 2334/2335，protocol `casa_lrepexpand_run2_v1`）

| 臂 | module | 重参数化 | HRA | 训练参数 | 部署参数 |
|---|---|---|---|---|---|
| `REPARAM-<seed>` | manifold | 原 RepDW3/RepPW1x1（BN 折叠） | 原读出 | 2,111,283 | 2,061,664 |
| `LREPEXPAND-<seed>` | manifold | LRepExpand（双曲锚折叠） | 原读出 | 2,162,198 | 2,061,683 |
| `LREPEXPAND_HRA-<seed>` | manifold | LRepExpand | +hra_opt | 2,164,311 | 2,063,796 |

主对比（`ACCURACY_GATE`，配对同 seed 同数据集，noise=0.39pp）：

| delta | 裁决 |
|---|---|
| `−0.39 ≤ F1(LREPEXPAND) − F1(REPARAM) ≤ +0.39` | PASS（LRepExpand 守门） |
| `> +0.39` | EFFICIENCY-ONLY（同时有收益） |
| `< −0.39` | FAIL |

HRA 对比（`HRA_GATE`，门槛 ±0.39）：

| delta | 裁决 |
|---|---|
| `−0.39 ≤ F1(LREPEXPAND_HRA) − F1(LREPEXPAND) ≤ +0.39` | PASS |
| `> +0.39` | HRA-ONLY（HRA 带来收益） |
| `< −0.39` | FAIL |

效率门（`EFFICIENCY_GATE`）：train_params_saved = 49,619（2,111,283 − 2,061,664 的部署差
由 LRepExpand 结构补回）；deploy_params_delta = 19（锚标量）。训练/部署参数比 1.049。

`PRIMARY_CONTRAST = ("LREPEXPAND","REPARAM")`。

## 训练口径（全部来自 `models_RepH/Code/train_CASA.py`）

- Adam（`GradMultAdam` 外壳；LRepExpand 块无 grad_mult 缓冲 ⇒ 等价于普通 Adam），
  betas 0.9/0.99，lr 5e-4·(1−step/total)^0.9，warmup 200 步，≥95% 步数在恒定 lr 平台。
- 每 job `batch 32 × 40,000 步`、num_workers 1；每 epoch 做 val 评估 + `verify_deployment`。
- 选模 `--selection-split val`；test 只在 val 选定后跑一次，`independent_test=True`。
- BCE(primary+aux) + guide 0.1 + interior_positive_weight 2.0/4.0 + edge supervision；
  `edge-detach` 无展开轨迹，默认 `retrieval`。
- 初始化：MobileNetV2 ImageNet 预训练权重 `f416b355...pth`（不是历史 run 的权重）；
  `--context-seed` 与 `--seed` 分开。

## 硬件

`cuda:0`（物理 GPU 0；`CUDA_VISIBLE_DEVICES` 由 run_one 注入）。GPU 0 上宿主外已有
`bqwang` 的评分脚本（~1.7GB）与 `sywang` 的训练（~16.7GB），本 run 只申请两槽
（reserved 12,000 MiB/槽，≤16,837 MiB/进程实测需求），不抢卡、不动他人进程。

## 调度

`pipeline.py`：两槽 fits-first（显存逐槽预留）+ SYSU 优先于 LEVIR；每 job 一个 detached 会话。
`nohup setsid -f` 后台运行；log 落 Run2 根目录 `pipeline.log`。

## 证据链（每个 job 必留）

- `result.json`（metrics / best_epoch / selection_split / independent_test /
  deploy_max_diff / deploy_binary_disagreement / total_params_m / deploy_params_m）。
- `train_log.txt` 的 `=== TEST RESULTS ===` 块（汇总只取该块）。
- `per_image_cm.npz`（test 侧每图 TP/FP/FN + sha256 + protocol）。
- `deploy_check.json`（fold maxdiff、binary disagreement）。
- 每 epoch 的 val F1 + 每 100 步 TRAIN 行（证据、梯度、loss）。

## 与 Run1（LRepOpt，已归档 2026-12-10）的关系

Run1 是**低秩展开梯度等价训练**的负结果（更慢收敛、严重数据集依赖），文档在
`models_RepH/docs/temporary/LRepOpt_优劣势与机制图.md`。Run2 改用 LRepExpand：
训练期每类卷积 = 一个保时间分量的折叠核 + 4 个**精确空间核**（核差、核分量、
低秩、多基 fan）+ BN + 梯度；部署 = 同一个折叠核。`REPARAM` 臂 = Run1 的 CTRL。
Run2 不再作为 LRepOpt 的验证；LRepOpt 归档保留。
