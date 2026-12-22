# CASA-DualStream / Run6 实验脚本

本目录对应 `casa_dualstream_run6_v1`，是 Run6 的本地预检、调度与后续结果收集入口；模型源码在仓库根 `models/`（当前为 Run6 工作树；五臂、参数量与模块说明见 [models/README.md](../../../models/README.md)）。方案文档见 [Run6 方案](../../../docs/temporary/CASA-DualStream/Run6/DualStream_Run6_GHPA优化与两库训练方案.md)（§1–§7 为设计/约束，§8 为参考与归档入口），上一轮正式实验为 [Run5 归档](../../../docs/temporary/CASA-DualStream/Run5/DualStream_Run5_GHPA与两库训练方案.md)。

> **当前状态（2026-12-22，含审核修订）**：Run6 的 `models/` 与 11 个脚本/README 已按审核意见修正，并通过本地 `models/test_CASA.py`、`models/test_data_pipeline.py`、`validate.py` 与 `prepare.py --fold-device cpu --allow-synthetic-data`（5 arms、10 jobs、GPU1；staged runtime 28 文件；合成数据仅用于本地接线检查，`real_data_checked=false`，不是服务器可上传 readiness）。**尚未上传服务器 runtime、未做 GPU 预检、未启动训练**，无 Run6 正式指标与实测 GFLOPs。Run5 已完成并归档（不要修改/覆盖其服务器冻结 runtime）；Run6 正式训练结束后再按项目约定收集结果、测 GFLOPs、更新根 README/xlsx/TXT 快照与 Run6 方案 §8。

## 五臂与 10 任务矩阵

Run6 五臂均保留 MCCD-GP 与 DCR；旧 `BASE`/`EncoderFusion`、`WO_MCCD`、`R4_SUP`/`TIED`/`WO_MCCD` 等旧臂不在本树。

| 臂 | 注意力 | 训练参数 | 部署参数 | 角色 |
|---|---|---:|---:|---|
| `WO_ATTN` | 关闭（无 guide、无 evidence） | 1,988,943 | 1,951,364 | 同轮基线 |
| `R6_QNORM` | 归一化查询 + 有界半径（β=1,b=0,w=1/4） | 1,993,112 | 1,955,468 | 整条 GHPA+guide 相对 `WO_ATTN` 的净效应（含查询归一化/半径，不是 QNORM 单因子） |
| `R6_MATCH` | + 每尺度可学习 β/b（w=1/4） | 1,993,120 | 1,955,476 | 相对 `R6_QNORM` 的条件增量（β/b 匹配校准） |
| `R6_SCALE` | + 每尺度证据权重 w（无 L_ev） | 1,993,124 | 1,955,480 | 主要结构候选；相对 `R6_MATCH` 的条件增量（尺度证据权重） |
| `ALL` | `R6_SCALE` 参数 + 训练期 L_ev 0.1 | 1,993,124 | 1,955,480 | 预先指定的辅助监督对照（与 `R6_SCALE` 参数相同） |

- 10 个任务 = `LEVIR-CD-256` / `SYSU-CD-256` × 五臂；展示顺序与 `PLAN_JOB_IDS`：`WO_ATTN/R6_QNORM/R6_MATCH/R6_SCALE/ALL`（LEVIR 01–05，SYSU 06–10）；配置 `ARM_ORDER=("WO_ATTN","R6_QNORM","R6_MATCH","R6_SCALE","ALL")`，调度 `JOBS` 按 `ALL→R6_SCALE→R6_MATCH→R6_QNORM→WO_ATTN` × `LEVIR→SYSU`；训练 seed 与 attention seed 均为 2334。
- 仅使用获授权的物理 GPU1；`DUAL_SLOTS=3`、`DUAL_GPUS=1`、`HEADROOM=1024` MiB；显存预留 `WO_ATTN 10000`、`R6_QNORM`/`R6_MATCH`/`R6_SCALE`/`ALL` 各 10500 MiB。
- `L_ev` 只在 `ALL` 启用（默认 `evidence_weight=0.1`），其余四臂 0；`--evidence-weight` 省略时按臂解析，显式值记录在 manifest 中，`WO_ATTN` 非零拒绝。`ALL` 与 `R6_SCALE` 参数完全相同，只差训练损失；`L_ev` 对 `scale_logits` 梯度为 0。`--guide-weight 0.1` 只在四个注意力臂使用。

## 训练、EMA 与选模（沿用 Run5 配方）

- 全量官方 train：SYSU 12,000 张、LEVIR 7,120 张；batch 32、`drop_last=True`、请求 40,000 步并按整轮上限执行（SYSU 375 批/轮 → 40,125 步；LEVIR 222 批/轮 → 40,182 步）。
- AdamW `(β1,β2,ε)=(0.9,0.99,1e-8)`，主体基础 lr `5e-4`，200 步线性 warmup 后按 `(1-step/total)^0.9` 多项式衰减；编码器倍率默认 SYSU 0.25、LEVIR 1.0；权重衰减 0.01（encoder/body/attention Conv、Linear 权重），其余注意力参数（含新增的半径/β/b/尺度权重标量）权重衰减 0。
- 深监督权重默认 SYSU `[1,1,1,1]`、LEVIR `[1.5,1,1,0.5]`（四项非负且和为 4）。注意力臂最高分辨率权重拆分 0.8/0.2 到融合 `z1`/原始 `z0`，`WO_ATTN` 保持四尺度全权重；每级 `BCE+(1-soft Dice)`。四个注意力臂另加 `--guide-weight 0.1` 的四尺度面积 BCE；`ALL` 再加 `--evidence-weight 0.1` 的四尺度证据 BCE（不增加推理参数/分支，无校准路径）。
- EMA 两库默认开启（`--use-ema/--no-use-ema` 可覆盖），`--ema-decay 0.997`，step 200 后更新；每轮在选模集同时评估 online 与 EMA，F1 较高者入选（同分 online 优先、同类同分后一轮覆盖）；`track_bests` 保留两轨各自最佳 epoch/val F1，并写入 `last.pth`、`operating_point.json`、`evaluation_manifest.json`、`result.json`，续训时校验其与全局 `best_kind/best_epoch/best_f1` 一致；只部署选中一份权重。
- `--selection-split` 默认 `val`，`independent_test=(selection_split=="val")`；主阈值固定 0.5，test 只跑一次前向；训练后额外在 val 写出 0.10–0.70（步长 0.005，121 点）工作点曲线 `operating_point.json`。正式指标只取完整 `TEST RESULTS` 区块。
- 增强配置单源（`augmentation_version="run5_v1"`，数据配方沿用 Run5）：SYSU 前景点裁剪 0.25 / zoom 0.40（scale 0.80–1.00）/ 原图 0.35；LEVIR 目标物体裁剪 0.25（窗 192–224、面积 256–1023 的 8 连通域均匀抽样）/ zoom 0.30（scale 0.90–1.00）/ 原图 0.45；光度共享 0.50 / 独立 0.30 / 无 0.20。`BranchTrackedDataset` 返回分支标签，`train_CASA` 累计计数、写 `augmentation_report.json`，并随 checkpoint 保存/恢复 `augmentation_counts` 与累计 `elapsed_seconds`；续训时若已有累计报告则与 checkpoint 计数逐项核对，不一致报错。
- 诊断：`module_diagnostics.jsonl` 在固定 val 批上以同一次前向收集并标注 online/EMA（不混用批次/模型历史），记录注意力熵、条件熵、中性 `P0`、正负/内容质量、半径、β/b/w、分尺度证据、`evidence_mean`、`prototype_geometry`（双曲距离与方向余弦）、`paired_evidence_statistics`（z0/融合 z/分尺度、按标签分组的 TP/FP/FN/TN、翻转计数/率与 CE 差）及 `L_ev/L_guide/L_seg` 分项；只作机制监控，不参与选模或 test 调参。

## 脚本

| 文件 | 作用 |
|---|---|
| `config.py` | 唯一配置源：协议 `casa_dualstream_run6_v1`、Run6 根/数据/权重/checkpoint 路径、五臂与 10 jobs（含 `PLAN_JOB_IDS` 01–10 映射）、seed 2334、仅 GPU1、`DUAL_SLOTS=3`、`HEADROOM=1024`、参数预算与调度排序。 |
| `run_one.py <ARM> <DATASET> --gpu 1 [--resume]` | 校验臂/数据集/授权 GPU，设置日志与 `CUDA_VISIBLE_DEVICES`，exec `models/train_CASA.py`；无 `--resume` 但已有 `last.pth` 时显式报错；`--resume` 缺 checkpoint 也报错；追加 `--max-steps 40000 --batch-size 32 --num-workers 1 --selection-split val` 等（`ALL` 加 `--evidence-weight 0.1`）。 |
| `validate.py` | CPU 审计：协议/10-job 矩阵与编号映射、新 CLI 且无旧 flag/旧模块、五臂参数、MCCD-GP 62,851、DCR 折叠 ≤2e-4、MCCD/注意力/S4 能量守卫、AdamW 四组与权重衰减、Run6 监督/guide/evidence 损失、替换层非零梯度、EMA/双轨选模、增强应用、恢复/计数/协议回归、Run6 公式与回归检查（含 `evidence_mean` 诊断） |
| `prepare.py [--fold-device cpu\|cuda] [--allow-synthetic-data]` | 本地/服务器预检：未 staged 时复制当前 models + Run6 脚本并写逐文件 SHA-256 manifest；已有 staged runtime 时重算指纹并与 `runtime_manifest.json` 核对（协议/数量/缺失/多余/变化任一不符报错，不覆盖已冻结 runtime）；调用 `validate.py` 与两个模型测试；逐 job/五臂/两库做一步训练 smoke（`ALL` 用 evidence_weight 0.1，检查有限值/EMA/逐图评价产物）；调用训练同源的严格 FP32 `verify_deployment`；写 `scheduling.json`、`readiness.json`（`independent_test=(SELECTION=="val")`）。服务器 CUDA 预检要求真实数据根；`--allow-synthetic-data` 仅用于本地 CPU 接线验证，写 `real_data_checked=false`，pipeline 拒绝据此启动。 |
| `pipeline.py [--dry-run] [--resume]` | GPU1 队列：要求 `readiness.json` passed、真实数据预检（`real_data_checked=true`）与授权 GPU；按槽位/显存预算调度，优先 `ALL`；写 `pipeline_status.json` 与每任务 `placement.json`；通过 `/proc` 检查 exec 成 `train_CASA.py` 后的存活 Run6 子进程，避免重复启动；完整判定同时检查 `result.json` 的协议/臂/数据集、部署与评估 manifest、`per_image_cm.npz` 及训练日志最后一个完整 TEST 块（不再仅凭日志判断），支持续训/失败重试与 SIGTERM 清理。 |
| `bootstrap.py` | 打包当前 `models/` 与 Run6 脚本为 `runtime/`/`runtime_bundle.tar.gz`，写逐文件 SHA-256 的 `runtime_manifest.json`/`source_manifest.json` 并上传；远端已有 `readiness.json` 时拒绝覆盖冻结 runtime；执行环境探查与配置自检。**当前尚未执行 upload**。 |
| `environment.sh` | 激活服务器 `casacd` 环境，设置 `PYTHONPATH`/`LD_LIBRARY_PATH`/`PYTHONUNBUFFERED`，清除外部 `CUDA_VISIBLE_DEVICES`（由启动器固定授权物理卡）。 |
| `environment_probe.py` | 探测 Python/torch/CUDA 与授权 GPU，写 `environment.json`。 |
| `compare.py [--root ...]` | 从 10 任务 `train_log.txt` 最后一个完整 `TEST RESULTS` 块与 `result.json` 生成 `comparison.json`/`comparison.md`（含逐级配对差值：`R6_QNORM−WO_ATTN`、`R6_MATCH−R6_QNORM`、`R6_SCALE−R6_MATCH`、`ALL−R6_SCALE`、`ALL−WO_ATTN` 等）。 |
| `collect_results.py` | 下载 Run6 产物（含 `.jsonl`、`.npz` 等）→ `compare.py` → 更新 `docs/experiment_metrics.xlsx` → 生成 Run6 TXT 快照；支持 `--skip-download/--skip-excel/--skip-snapshot`。整表重建现在保留旧工作簿同记录的 FLOPs 并保留缺日志历史行；新增 Run6 行的实测 `FLOPs(G)` 仍需按独立 GFLOPs JSON 回填后核对快照。 |
| `README.md` | 本文件；记录口径、命令、状态，未实测项不填数值。 |

## 本地验证命令与 2026-12-22 结果（不需要服务器）

```powershell
python models/test_CASA.py
python models/test_data_pipeline.py
python train_scripts/CASA-DualStream/Run6/validate.py
$env:DUAL_ROOT = (Join-Path $PWD 'outputs/CASA-DualStream/Run6')
python train_scripts/CASA-DualStream/Run6/prepare.py --fold-device cpu --allow-synthetic-data
```

- 模型/数据测试通过：`CASA-DualStream Run6 model tests PASS`、`CASA-DualStream Run6 data pipeline tests PASS`。
- `validate.py` 通过：`[VALIDATE] CASA-DualStream Run6 audit passed`；五臂训练/部署参数见上表，四臂注意力训练/部署参数分别为 `R6_QNORM` 4,169/4,104、`R6_MATCH` 4,177/4,112、`R6_SCALE`/`ALL` 4,181/4,116；折叠最大差均为 `2.384e-7`（≤2e-4）、二值差 0；no-op 守卫与梯度全部非零；覆盖 Run6 单位范数初始化、诊断同批/同模型标签、证据权重默认解析、R6_MATCH 元数据、L_ev 梯度与恢复 N→N+1 报告校验。
- `prepare.py --fold-device cpu --allow-synthetic-data` 通过：`[READY-LOCAL-ONLY(synthetic fixture)] CASA-DualStream Run6 preflight passed: 10 jobs (5 arms x 2 datasets), real_data_checked=False, GPUs (1,)`；本地写出 `outputs/CASA-DualStream/Run6/runtime`（28 文件、`runtime_manifest.json`）、`readiness.json`、`scheduling.json`；五臂 × 两库一步 CPU smoke 损失（LEVIR/SYSU）：`WO_ATTN 6.6083/6.5363`、`R6_QNORM/R6_MATCH/R6_SCALE 6.9152/6.8390`、`ALL 6.9853/6.9090`（ALL 的 `ev=0.7008/0.7005`）；预检折叠最大差 `WO_ATTN 2.682e-7`、其余四臂 `2.384e-7`，二值差 0。该本地 readiness 仅作 CPU 停机接线验证，服务器启动前必须用真实数据 CUDA 预检重新生成。
- 注意：在本地运行 `prepare.py` 时要设置 `DUAL_ROOT` 指向工作区 `outputs/CASA-DualStream/Run6`，否则 `config.py` 的服务器默认路径会在本地根目录产生额外目录；不要直接改 staged runtime，源码改动后重跑预检。

## 服务器路径（待上传，Run5 归档保持冻结）

- 规划输出根：`/home/yqwang/outputs/CASA-CD/CASA-DualStream/Run6`
- 规划 runtime：`/home/yqwang/outputs/CASA-CD/CASA-DualStream/Run6/runtime`
- 规划 checkpoint：`/share_datasets/yqwang/checkpoints/CASA-CD/CASA-DualStream/Run6/<ARM>/<DATASET>`
- 数据：`/share_datasets/CD/{LEVIR-CD-256,SYSU-CD-256}`
- 预训练：`/home/yqwang/projects/CASA-CD/pretrained_weight/mobilenet_v2-b0353104.pth`

**尚未执行** `bootstrap.py` 上传或服务器预检/训练；如后续获授权上机，须先确认 Run5 已完成的 `runtime`/`readiness.json` 保持不动，再执行 `bootstrap.py` 打包上传 Run6 并只在物理 GPU1 上预检/调度（候选 `DUAL_SLOTS=3`），不得触碰 GPU0 或无关外部任务。Run6 正式训练结束后再按项目约定收集 `TEST RESULTS`、测部署 GFLOPs、更新根 README/xlsx/TXT 快照与 Run6 方案 §8。
