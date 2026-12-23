# CASA-DualStream / Run6 实验脚本

本目录对应 `casa_dualstream_run6_v1`，是 Run6 的本地预检、调度与结果收集入口；模型源码在仓库根 `models/`（当前为 Run6 工作树；五臂、参数量与模块说明见 [models/README.md](../../../models/README.md)）。方案文档见 [Run6 方案](../../../docs/temporary/CASA-DualStream/Run6/DualStream_Run6_GHPA优化与两库训练方案.md)（§1–§7 为设计/约束，§8 含正式结果、GFLOPs 与归档入口），上一轮正式实验为 [Run5 归档](../../../docs/temporary/CASA-DualStream/Run5/DualStream_Run5_GHPA与两库训练方案.md)。

> **当前状态（2026-12-23，正式 10 组完成并归档）**：Run6 的 `models/` 与脚本已按 [首轮审核意见](../../../docs/temporary/CASA-DualStream/Run6/Run6_方案与代码审核意见.txt) 与 [复审意见](../../../docs/temporary/CASA-DualStream/Run6/Run6_方案与代码复审意见.txt) 修正，并通过本地 `models/test_CASA.py`、`models/test_data_pipeline.py`、`tools/tests`（18 项）、`validate.py` 与独立目录 `.tmp/run6_preflight_20261223` 下的 `prepare.py --fold-device cpu --allow-synthetic-data`（合成数据仅用于本地接线检查，`real_data_checked=false`、`server_ready=false`）。Run6 runtime（base commit `e185190`，28 文件，bundle 221,781 bytes）于 02:31 上传，`wait_and_start.sh` 等待 xymao 外部 GPU1 实验结束后，于 05:13:50（UTC+8）通过真实数据 CUDA 预检（`readiness.json`: `passed=true`、`real_data_checked=true`、`server_ready=true`、`fold_device=cuda`、10 jobs；LEVIR train/val/test 7,120/1,024/2,048，SYSU 12,000/4,000/4,000）并启动 `pipeline.py`（3 槽、仅物理 GPU1）；10/10 正式任务于 21:04:24 完成（墙钟 15h50m34s），每任务日志恰有 1 个完整 `TEST RESULTS` 块、`exit_code=0`，逐图 `per_image_cm.npz`、`evaluation_manifest.json`、`run_manifest.json`、`deploy_check.json`、`result.json` 齐全。远端旧 runtime `e185190` 的 compare 曾因顶层 `protocol` 校验 bug 把 10 个成功任务记进 `pipeline_status.json` 的 failed；当前工作树 compare 已修复协议校验与百分点显示，下载产物复核 `complete=true`、`issues=[]`。正式 test F1（LEVIR/SYSU）：`WO_ATTN` 90.79/81.75%、`R6_QNORM` 90.79/81.69%、`R6_MATCH` 90.99/81.69%、`R6_SCALE` 90.90/81.70%、`ALL` 90.78/81.53%；单 seed、val 选模，两库同轮极差约 0.208/0.226 pp，SYSU 注意力结构臂均未超过 `WO_ATTN`。部署 GFLOPs 已实测（`WO_ATTN` 0.9423，其余 0.9566；`unsupported_count` 17/21/22/23/23）。结果、指标表与快照见根 [README.md](../../../README.md)、[Run6 方案 §8](../../../docs/temporary/CASA-DualStream/Run6/DualStream_Run6_GHPA优化与两库训练方案.md)、[Run6 TXT 快照](../../../docs/temporary/CASA-DualStream/Run6/models_and_metrics_CASA-DualStream_Run6.txt) 与 [指标表](../../../docs/experiment_metrics.xlsx)；Run5 归档与 runtime 保持冻结。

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
- 深监督权重默认 SYSU `[1,1,1,1]`、LEVIR `[1.5,1,1,0.5]`（四项非负且和为 4）。注意力臂在最高空间分辨率（首个解码尺度，对应 `z1` 与 `z0`）拆分 0.8/0.2，其余尺度各取对应权重，`WO_ATTN` 保持四尺度全权重；每级 `BCE+(1-soft Dice)`。四个注意力臂另加 `--guide-weight 0.1` 的四尺度面积 BCE；`ALL` 再加 `--evidence-weight 0.1` 的四尺度证据 BCE（不增加推理参数/分支，无校准路径）。默认 evidence 权重由 `config.evidence_weight(arm)` 解析（ALL=0.1，其余=0），显式 0 覆盖；模块元数据按实际权重生成文案。
- EMA 两库默认开启（`--use-ema/--no-use-ema` 可覆盖），`--ema-decay 0.997`，step 200 后更新；每轮在选模集同时评估 online 与 EMA，F1 较高者入选（同分 online 优先、同类同分后一轮覆盖）；`track_bests` 与 `last_epoch_val_f1` 写入 `last.pth`、`operating_point.json`、`evaluation_manifest.json`、`result.json`，续训时校验 `track_bests` 与全局 `best_kind/best_epoch/best_f1` 一致；只部署选中一份权重。
- `--selection-split` 默认 `val`，`independent_test=(selection_split=="val")`；选 `test` 时日志、manifest 与结果记录“test 参与选模”，不得称独立盲测；主阈值固定 0.5，test 只跑一次前向；训练后额外在 val 写出 0.10–0.70（步长 0.005，121 点）工作点曲线 `operating_point.json`。正式指标只取完整 `TEST RESULTS` 区块。每个任务测试时写 `per_image_cm.npz`（逐图 TP/FP/FN 等）与 `evaluation_manifest.json`。
- 增强配置单源（`augmentation_version="run5_v1"`，数据配方沿用 Run5）：SYSU 前景点裁剪 0.25 / zoom 0.40（scale 0.80–1.00）/ 原图 0.35；LEVIR 目标物体裁剪 0.25（窗 192–224、面积 256–1023 的 8 连通域均匀抽样）/ zoom 0.30（scale 0.90–1.00）/ 原图 0.45；光度共享 0.50 / 独立 0.30 / 无 0.20。`BranchTrackedDataset` 返回分支标签，`train_CASA` 累计计数、写 `augmentation_report.json`，并随 checkpoint 保存/恢复 `augmentation_counts` 与累计 `elapsed_seconds`；续训从 `last.pth` 重建累计报告（恢复中断在验证阶段时不会沿用领先一轮的旧报告），诊断 JSONL 截断未完成 epoch 尾部并去重。
- 诊断：`module_diagnostics.jsonl` 在固定 val 批上以同一次前向收集并标注 `model_kind=online/ema`（不混用批次/模型历史），记录注意力熵、条件熵、中性 `P0`、正负/内容质量（`content_balance=mean(P+−P−)=mean(e_s)/4` 含中性质量）、半径、β/b/w、分尺度证据、`evidence_mean`、`prototype_geometry`（双曲距离与方向余弦）、`paired_evidence_statistics`（`z0_counts`/`fused_counts` 各含 TP/FP/FN/TN、`image_mean_counts` 逐图均值、`flips` 四类翻转像素数、`means` 证据/编码均值相关诊断）及训练 loss（online epoch 均值与固定验证批来源分开）分项；`L_ev/L_guide/L_seg` 为训练分项。只作机制监控，不参与选模或 test 调参，不把诊断值当作独立收益证明。

## 脚本

| 文件 | 作用 |
|---|---|
| `config.py` | 唯一配置源：协议 `casa_dualstream_run6_v1`、Run6 根/数据/权重/checkpoint 路径、五臂与 10 jobs（含 `PLAN_JOB_IDS` 01–10 映射）、seed 2334、仅 GPU1、`DUAL_SLOTS=3`、`HEADROOM=1024`、参数预算与调度排序。 |
| `run_one.py <ARM> <DATASET> --gpu 1 [--resume]` | 校验臂/数据集/授权 GPU，设置日志与 `CUDA_VISIBLE_DEVICES`，exec `models/train_CASA.py`；无 `--resume` 但已有 `last.pth` 时显式报错；`--resume` 缺 checkpoint 也报错；追加 `--max-steps 40000 --batch-size 32 --num-workers 1 --selection-split val` 等（`ALL` 加 `--evidence-weight 0.1`）。 |
| `validate.py` | CPU 审计：协议/10-job 矩阵与编号映射、新 CLI 且无旧 flag/旧模块、五臂参数、MCCD-GP 62,851、DCR 折叠 ≤2e-4、MCCD/注意力/S4 能量守卫、AdamW 四组与权重衰减、Run6 监督/guide/evidence 损失、替换层非零梯度、EMA/双轨选模、增强应用、恢复/计数/协议回归、Run6 公式与回归检查（含 `evidence_mean`、恢复/诊断/元数据/逐图保存） |
| `prepare.py [--fold-device cpu\|cuda] [--allow-synthetic-data]` | 本地/服务器预检：未 staged 时复制当前 models + Run6 脚本并写逐文件 SHA-256 manifest；已有 staged runtime 时重算指纹并与 `runtime_manifest.json` 核对（协议/数量/缺失/多余/变化任一不符报错，不覆盖已冻结 runtime）；调用 `validate.py` 与两个模型测试；逐 job/五臂/两库做真实数据/CUDA（或 `--allow-synthetic-data` 本地合成）一步训练 smoke，加载正式 `C.PRETRAINED` 或随机合成权重、按正式学习率调度、复用训练保存流程写/读逐图 `per_image_cm.npz` 与 `evaluation_manifest.json`（固定 val 首批做数值/折叠，test 查入口与三类计数）；调用训练同源的严格 FP32 `verify_deployment`；写 `scheduling.json`、`readiness.json`（`independent_test` 与 selection 注记）。服务器 `SERVER-READY` 要求真实数据根 + smoke/fold 均为 CUDA；`--allow-synthetic-data` 仅用于本地 CPU 接线验证，写 `real_data_checked=false`、`server_ready=false`，pipeline 拒绝据此启动；`DUAL_ROOT` 仅影响本地预检根目录，不进入上传/服务器路径。 |
| `pipeline.py [--dry-run] [--resume]` | GPU1 队列：要求 `readiness.json` 为 `SERVER-READY`（真实数据 + CUDA smoke/fold）、授权 GPU 与协议一致；按槽位/显存预算调度，优先 `ALL`；写 `pipeline_status.json` 与每任务 `placement.json`；通过 `/proc` 检查 exec 成 `train_CASA.py` 后的存活 Run6 子进程，避免重复启动；完整判定同时检查 `result.json`、`run_manifest.json`、部署/评估 manifest、`per_image_cm.npz`（并复算 TP/FP/FN 与指标）及训练日志完整 TEST 块（六指标与 result.json 一致），支持续训/失败重试与 SIGTERM 清理。 |
| `bootstrap.py` | 打包当前 `models/` 与 Run6 脚本为 `runtime/`/`runtime_bundle.tar.gz`，写逐文件 SHA-256 的 `runtime_manifest.json`/`source_manifest.json` 并上传；服务器根固定为 `REMOTE_ROOT=/home/yqwang/outputs/CASA-CD/CASA-DualStream/Run6`（不读取本地 `DUAL_ROOT` 环境变量泄漏）；远端已有 `readiness.json` 时拒绝覆盖冻结 runtime；执行环境探查与配置自检。**已于 2026-12-23 02:31 执行 upload**（base commit `e185190`，bundle 221,781 bytes，28 文件）；服务器 `wait_and_start.sh` 05:13:50 通过真实数据 CUDA 预检并启动 `pipeline.py`，10/10 任务 21:04:24 完成；之后 runtime 保持冻结、不重跑/不覆盖。 |
| `environment.sh` | 激活服务器 `casacd` 环境，设置 `PYTHONPATH`/`LD_LIBRARY_PATH`/`PYTHONUNBUFFERED`，清除外部 `CUDA_VISIBLE_DEVICES`（由启动器固定授权物理卡）。 |
| `environment_probe.py` | 探测 Python/torch/CUDA 与授权 GPU，写 `environment.json`。 |
| `compare.py [--root ...]` | 从 10 任务 `train_log.txt` 最后一个完整 `TEST RESULTS` 块与 `result.json`/manifest 生成 `comparison.json`/`comparison.md`；缺失任务/artifact/元数据会记录 issue，不再被 `or {}` 静默掩盖。核对 result.json 与日志六指标、独立 test/协议/seed/选模与 0.5 主阈值、`run_manifest.json` 内 `config` 的协议/种子、`evaluation_manifest`、按逐图 npz 复算 TP/FP/FN 与六指标，以及多 TEST 块取最后完整块；差值按原始 F1 乘 100 得百分点（三位小数），主表 F1 两位小数直接由原始 F1 四舍五入，不先截三位再显示。已在 10 组正式产物上复核通过（`complete=true`、`issues=[]`）。差值含逐级配对与 `r6_scale_vs_wo_attn`、`all_vs_r6_scale`、`r6_qnorm_vs_wo_attn` 等七组。 |
| `collect_results.py` | 下载 Run6 产物（含 `.jsonl`、`.npz` 等）→ `compare.py` → 确认 10 组完整且验证通过 → 更新 `docs/experiment_metrics.xlsx` → 用本轮 `source_code.tar.gz` 解出的源码目录经 `models_to_txt.py --models-dir` 生成 Run6 TXT 快照；支持 `--skip-download/--skip-excel/--skip-snapshot`。十组不完整时停止，不写半成品 Excel/TXT；整表重建保留旧工作簿同记录的 FLOPs 并保留缺日志历史行；Run6 的 10 行 `FLOPs(G)` 已按独立 GFLOPs JSON 回填并核对快照（全表 590 条数据记录、137 行含 FLOPs），以后重跑 extractor 仍需重新核对/回填。 |
| `README.md` | 本文件；记录口径、命令、状态，未实测项不填数值。 |

## 本地验证与正式运行结果（2026-12-23）

```powershell
python models/test_CASA.py
python models/test_data_pipeline.py
python train_scripts/CASA-DualStream/Run6/validate.py
python -m unittest discover -s tools/tests -p 'test_*.py'
$env:DUAL_ROOT = (Join-Path $PWD '.tmp/run6_preflight_local')
try { python train_scripts/CASA-DualStream/Run6/prepare.py --fold-device cpu --allow-synthetic-data }
finally { Remove-Item Env:DUAL_ROOT -ErrorAction SilentlyContinue }
```

- 模型/数据/工具测试通过：`CASA-DualStream Run6 model tests PASS`、`CASA-DualStream Run6 data pipeline tests PASS`、`tools/tests` 18 项 OK（其中 FLOPs/Excel 保留用例 3 项）。
- `validate.py` 通过：`[VALIDATE] CASA-DualStream Run6 audit passed`；五臂训练/部署参数见上表，四臂注意力训练/部署参数分别为 `R6_QNORM` 4,169/4,104、`R6_MATCH` 4,177/4,112、`R6_SCALE`/`ALL` 4,181/4,116；折叠最大差均为 `2.384e-7`（≤2e-4）、二值差 0；no-op 守卫与梯度全部非零；覆盖 Run6 单位范数初始化、诊断同批/同模型标签、证据权重默认解析、R6_MATCH 元数据、L_ev 梯度、配对证据 TN 与证据相位交换、恢复报告重建/诊断去重/逐图保存校验。
- `prepare.py --fold-device cpu --allow-synthetic-data` 通过：`[READY-LOCAL-ONLY(requires real data + CUDA smoke/fold)] CASA-DualStream Run6 preflight passed: 10 jobs (5 arms x 2 datasets), real_data_checked=False, GPUs (1,)`；指定独立 `DUAL_ROOT=.tmp/run6_preflight_20261223` 时写出该目录下 `runtime/`（28 文件、`runtime_manifest.json`）、`readiness.json`、`scheduling.json` 与 `preflight_artifacts/<dataset>/`（逐图 `per_image_cm.npz`、`evaluation_manifest.json`）；五臂 × 两库一步 CPU smoke 损失（LEVIR/SYSU）：`WO_ATTN 6.6083/6.5363`、`R6_QNORM/R6_MATCH/R6_SCALE 6.9152/6.8390`、`ALL 6.9853/6.9090`（ALL 的 `ev=0.7008/0.7005`）；预检折叠最大差 `WO_ATTN 2.682e-7`、其余四臂 `2.384e-7`，二值差 0；`server_ready=false`。该本地 readiness 仅作 CPU 接线验证，服务器启动前必须用真实数据 CUDA 预检重新生成 `SERVER-READY`。
- 注意：本地运行 `prepare.py` 时用独立临时 `DUAL_ROOT`（如 `.tmp/run6_preflight_local`），并在完成后不保留该环境变量；旧 `outputs/.../Run6/runtime` 是先前冻结的快照，不应覆盖；源码改动后用新目录重跑预检，不直接改 staged runtime。上传脚本固定服务器根，不受本地 `DUAL_ROOT` 影响。

## 正式运行与归档产物

- 服务器时间线（UTC+8）：2026-12-23 02:31 runtime 上传完成；02:34:09 `wait_and_start.sh` 等待 GPU1；05:13:50 `readiness.json` 通过（10 jobs、real_data_checked=true、server_ready=true、fold_device=cuda）并启动 pipeline；21:04:24 全部任务结束（10/10、exit_code=0，每任务 1 个完整 TEST RESULTS 块）。`WO_ATTN`/其余四臂部署折叠最大差 3.58e-7–1.13e-6、二值差 0。
- 正式 test F1（seed 2334、`selection_split=val`、`independent_test=true`、test 主阈值 0.5）：LEVIR `R6_MATCH` 90.99%、`R6_SCALE` 90.90%、`WO_ATTN`/`R6_QNORM` 90.79%、`ALL` 90.78%；SYSU `WO_ATTN` 81.75%、`R6_SCALE` 81.70%、`R6_MATCH`/`R6_QNORM` 81.69%、`ALL` 81.53%。同轮极差 0.208/0.226 pp；单 seed、val 选模，SYSU 注意力结构臂均未超过 `WO_ATTN`，两库均未达阶段目标（91%/83%），不能作显著性或机制收益证明。
- 实测部署 GFLOPs：`WO_ATTN` 0.9423，其余四臂 0.9566（`fvcore 0.1.5.post20221221` 支持算子口径；`unsupported_count` 17/21/22/23/23）。GFLOPs JSON 在服务器与本地 `outputs/CASA-DualStream/Run6/analysis/flops/run6_deploy_flops.json`。
- 归档：`outputs/CASA-DualStream/Run6/`（10 组结果、逐图 TP/FP/FN、`comparison.json/.md`、`analysis/flops/`）；`docs/temporary/CASA-DualStream/Run6/models_and_metrics_CASA-DualStream_Run6.txt`（14 个源码文件 + 590 条指标行）；`docs/experiment_metrics.xlsx`（590 条数据行、137 行含 FLOPs；Run6 10 行）；根 `README.md` 的 Run6 结果小节、`models/README.md` 与 Run6 方案 §8 已同步。Run6 runtime（`e185190`）与 Run5 runtime 均冻结，不覆盖/不重复启动。


## 服务器路径（已完成并归档，Run6 / Run5 runtime 冻结）

- 规划输出根：`/home/yqwang/outputs/CASA-CD/CASA-DualStream/Run6`
- 规划 runtime：`/home/yqwang/outputs/CASA-CD/CASA-DualStream/Run6/runtime`
- 规划 checkpoint：`/share_datasets/yqwang/checkpoints/CASA-CD/CASA-DualStream/Run6/<ARM>/<DATASET>`
- 数据：`/share_datasets/CD/{LEVIR-CD-256,SYSU-CD-256}`
- 预训练：`/home/yqwang/projects/CASA-CD/pretrained_weight/mobilenet_v2-b0353104.pth`

**完成状态（2026-12-23 21:04）**：`bootstrap.py` 上传并解包 Run6 runtime；`wait_and_start.sh` 等待 xymao 外部 GPU1 占用结束后，于 05:13:50（UTC+8）执行真实数据 CUDA 预检通过并 `exec python pipeline.py`（`DUAL_SLOTS=3`、仅物理 GPU1）。10/10 于 21:04:24 完成（墙钟 15h50m34s）；实际 `result.json`、完整 `TEST RESULTS`、逐图产物齐全，`exit_code=0`。远端旧 runtime 的 `compare.py` 顶层 protocol 校验 bug 令 `pipeline_status.json` 显示 failed（10 项），现工作树已修复并用下载产物重新校验为 complete=true / issues=[]；未修改冻结 runtime、未重跑队列。Run6 正式 test F1、参数与实测 GFLOPs 见根 [README.md](../../../README.md) Run6 小节、[Run6 方案 §8](../../../docs/temporary/CASA-DualStream/Run6/DualStream_Run6_GHPA优化与两库训练方案.md) 与 [Run6 TXT 快照](../../../docs/temporary/CASA-DualStream/Run6/models_and_metrics_CASA-DualStream_Run6.txt)；Run5 runtime 保持冻结，GPU0 或无关进程未触碰。
