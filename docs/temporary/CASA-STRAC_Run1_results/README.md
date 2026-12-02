# CASA-STRAC / Run1 结果快照（2026-12-02 13:20 停训）

用户于 2026-12-02 13:20 决定停训，`pipeline.py` 与两个在训任务被停止，GPU0 释放（166 MiB）；GPU1 仍是他人任务（29.6 GiB），未触碰。

本目录保存的是停训时刻的**可读结果快照**：每个已跑过的任务一个 TXT（配置、逐 epoch 验证轨迹、逐 epoch 空间诊断、训练步采样、`TEST RESULTS` 原文），加上服务器上运行的 `compare.py` 输出（`compare.txt`）。原始日志、检查点、`per_image_cm.npz` 仍在服务器 `/home/yqwang/outputs/CASA-CD/CASA-STRAC/Run1/`，按仓库约定不入库。

## 一、停训时的完成度：9 / 20

| 状态 | 任务 |
|---|---|
| 完成（9） | SYSU：LEGACY-2334/2335、REFINE-2335、STRAC_FIXED-2334/2335、STRAC_PLAIN-2335、STRAC_FULL-2334/2335；LEVIR：LEGACY-2334 |
| 中断（2） | `LEGACY-2335/LEVIR`（epoch 92/181，val F1 0.9121）、`REFINE-2334/LEVIR`（epoch 51/181，val F1 0.9074）；两者都有 `last.pth`，日志完整 |
| 失败（2） | `REFINE-2334/SYSU`、`STRAC_PLAIN-2334/SYSU`（邻居任务涨显存 OOM，无 `result.json`） |
| 未开始（7） | LEVIR 其余 7 项 |

## 二、SYSU 结果（协议 `casa_strac_run1_v1`，val 选模，test 阈值 0.5）

| 臂 | val 2334 | val 2335 | TEST 2334 | TEST 2335 | 部署参数 |
|---|---|---|---|---|---|
| LEGACY | 80.92 | 81.12 | 81.60 | 81.17 | 2,025,667 |
| REFINE | — | 81.34 | — | 82.22 | 2,030,422 |
| STRAC_FIXED | 81.48 | 81.57 | 81.70 | 83.03 | 2,042,758 |
| STRAC_PLAIN | — | 81.69 | — | 82.51 | 2,042,758 |
| STRAC_FULL | 81.65 | 81.32 | 82.57 | 83.31 | 2,042,758 |

SYSU 各臂训练耗时 3.1–3.5 h、峰值显存 9.8 / 11.3 / 12.6 GiB，训练后四尺度部署折叠 maxdiff 5.4e−07–6.6e−07、`deploy_binary_disagreement = 0`。

LEVIR 只有 `LEGACY-2334` 完整：val 91.57 / test 91.10（best epoch 170/181），单任务 10,255.9 s、峰值 9,804 MiB。

## 三、预注册对照（SYSU，pp）

| 对照 | 2334 | 2335 | 门槛 | 判定 |
|---|---|---|---|---|
| SSR：REFINE−LEGACY | — | +0.23 | ≥ +0.36 | 未达（2334 缺） |
| attention：FULL−REFINE | — | −0.02 | ≥ +0.36 | ≈ 0 |
| guide：FULL−FIXED | +0.17 | −0.25 | ≥ +0.36 | 符号不一致 |
| rep：FULL−PLAIN | — | −0.36 | ≥ +0.36 | 反向 |
| final：FULL−LEGACY | +0.73 | +0.21 | ≥ +0.59 | 2335 失败 |

保护门（FULL vs LEGACY）：BF1@2 **−1.55 / −1.98 pp**、BF1@1 **−1.18 / −1.71 pp**；1–16 px 组件召回 −4.08 / +9.18、像素召回 −3.68 / +2.72、背景 FP −0.46 / **+1.38**（2335 超过 +0.05 上限）。

## 四、结论（仅 SYSU 可判，LEVIR 不足以判定）

1. **SYSU 上没有任何机制门通过**；`STRAC_FULL` 相对 LEGACY 的 val 增益 +0.73 / +0.21，双 seed 严格门槛 +0.59 未过。
2. **注意力本身贡献 ≈ 0**（FULL−REFINE −0.02 pp）；`STRAC_FIXED`（棋盘格，不看 guide）与 FULL 同水平，变化引导的原型分配没有可测收益。
3. **双向往返重参数化值在 SYSU 上反向**（FULL−PLAIN −0.36 pp）。
4. **TEST 增益来自更松的预测**：FULL 的 TEST F1 更高（82.57 / 83.31 vs 81.60 / 81.17），但边界 F1、小目标召回退化、背景 FP 上升，不符合预注册的保护门。
5. 部署折叠全部通过；20 步预检、真实 CLI 集成检查、40 项单测都已通过，工程侧没有发现问题，问题在机制收益本身。

## 五、产物

- 本目录：`<arm>-<dataset>.txt`（逐任务快照，含 TEST 原文）、`compare.txt`（服务器 `compare.py` 全量输出）。
- 服务器：`/home/yqwang/outputs/CASA-CD/CASA-STRAC/Run1/`（日志、`result.json`、`per_image_cm.npz`、`analysis/preflight/`），检查点在 `/share_datasets/yqwang/checkpoints/CASA-CD/CASA-STRAC/Run1/`。
- 复现对照表：在服务器 `runtime/train_scripts/CASA-STRAC/Run1/` 下执行 `python compare.py`。
