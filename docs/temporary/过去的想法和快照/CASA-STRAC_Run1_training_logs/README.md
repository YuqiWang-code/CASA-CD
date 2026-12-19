# CASA-STRAC / Run1 训练日志快照

- 快照时间：2026-12-02 08:51（Asia/Shanghai）
- 协议：`casa_strac_run1_v1`；冻结 runtime 36 个文件（逐文件 SHA-256 见 `outputs/CASA-STRAC/Run1/runtime_manifest.json`，不入库）。
- 队列：`pipeline.py` 在 GPU0 上运行，最多 2 槽；GPU1 有他人任务，未使用。
- 本目录只放**可读快照**：每个已完成/在训任务一个 TXT，包含运行配置、逐 epoch 验证轨迹、逐 epoch 空间诊断（边界 0–3 px、1–16 px 小目标、背景 FP）、每 500 步训练采样和 `TEST RESULTS` 区块原文。原始 `train_log.txt`、检查点、`per_image_cm.npz` 都在服务器 `/home/yqwang/outputs/CASA-CD/CASA-STRAC/Run1/`，按仓库约定不入库。

## 队列状态

| 状态 | 任务 |
|---|---|
| 完成（6） | `LEGACY-2334/SYSU`、`LEGACY-2335/SYSU`、`REFINE-2335/SYSU`、`STRAC_FIXED-2334/SYSU`、`STRAC_FIXED-2335/SYSU`、`STRAC_PLAIN-2335/SYSU` |
| 在训（2） | `STRAC_FULL-2334/SYSU`（30400/40125）、`STRAC_FULL-2335/SYSU`（刚开始） |
| 失败（2） | `REFINE-2334/SYSU`、`STRAC_PLAIN-2334/SYSU`：邻居任务在调度判定后涨显存导致 OOM，无 checkpoint，队列结束后清目录重跑 |
| 待跑（10） | LEVIR 五臂 × 两 seed |

## 已完成任务的验证/测试结果（%）

| 臂 | seed | SYSU val F1（选模） | SYSU TEST F1 | best epoch | 部署参数 |
|---|---|---|---|---|---|
| LEGACY | 2334 | 80.92 | 81.60 | 33 | 2,025,667 |
| LEGACY | 2335 | 81.12 | 81.17 | 26 | 2,025,667 |
| REFINE | 2335 | 81.34 | 82.22 | 10 | 2,030,422 |
| STRAC_FIXED | 2334 | 81.48 | 81.70 | 23 | 2,042,758 |
| STRAC_FIXED | 2335 | 81.57 | 83.03 | 13 | 2,042,758 |
| STRAC_PLAIN | 2335 | 81.69 | 82.51 | 25 | 2,042,758 |

- 训练后部署折叠：四尺度 maxdiff 5.4e−07–6.6e−07，`deploy_binary_disagreement = 0`。
- 预注册门限目前**全部 pending**：SSR（REFINE−LEGACY）在 seed 2335 上 +0.23 pp（要求 ≥ +0.36），STRAC 相关三组对照要等 `STRAC_FULL` 出数。
- 每项训练耗时约 3.1–3.4 h（两任务并行、每卡 0.29–0.45 s/step）。

## 时间预估

`STRAC_FULL-2334` 约 1.3 h 后完成，`STRAC_FULL-2335` 约 5.5 h；随后 LEVIR 10 项按两槽并行约 15–18 h。两个重跑任务再 +6–7 h。
