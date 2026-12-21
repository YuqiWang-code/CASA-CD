# CASA-DualStream / Run5 实验脚本

本目录对应 `casa_dualstream_run5_v1`，是 Run5 的本地预检、调度与结果归档入口；模型源码在仓库根 `models/`（当前为 Run5 工作树；协议、四臂、参数量与模块说明见 [models/README.md](../../../models/README.md)）。方案文档见 [Run5 方案](../../../docs/temporary/CASA-DualStream/Run5/DualStream_Run5_GHPA与两库训练方案.md)，最近已完成的正式实验为 [Run4 归档](../../../docs/temporary/CASA-DualStream/Run4/DualStream_Run4_四库分析与重构方案.md)。

> **当前状态（2026-12-21 18:20）**：Run5 模型与 11 个脚本已实现；按方案复核后补齐严格 FP32 预检折叠、staged runtime 哈希核对、方案编号映射、online/EMA 各自最佳记录与续训校验，本地 `models/test_CASA.py`、`models/test_data_pipeline.py`、本目录 `validate.py` 和 `prepare.py --fold-device cpu` 全部通过。已执行 `bootstrap.py` 上传服务器（runtime base commit `94a7cc2`，28 文件指纹）并通过远端环境探测；输出根 `wait_and_start.sh`（等待 GPU1 空闲且无计算进程）已启动（等待器 PID 295273，日志 `wait_start.log`），当前 GPU1 被 xymao 的 `workspace/DMRF-UNet_v2_aug.py` 占用，等待其结束后自动执行服务器 `prepare.py --fold-device cuda`，通过后启动 `pipeline.py`（`DUAL_SLOTS=3`，仅物理 GPU1，能并行则并行）。**截至该时间尚未 GPU 预检、尚未启动正式训练，Run5 尚无正式指标或 GFLOPs**；不要把 Run4 结果写成 Run5 结果，也不要重复启动 Run4 或已在运行的等待器。

## 四臂与 8 任务矩阵

Run5 四臂均保留 MCCD-GP 与 DCR；旧 `BASE`/`EncoderFusion` 和 Run4 `WO_MCCD` 不在本树。

| 臂 | 注意力 | 训练参数 | 部署参数 | 角色 |
|---|---|---:|---:|---|
| `WO_ATTN` | 关（无 guide） | 1,988,943 | 1,951,364 | 关闭整条注意力及监督 |
| `R4_SUP` | Run4 GHPA-R4 | 1,993,124 | 1,955,480 | 旧成对检索 + Run5 新监督 |
| `TIED` | 17 路联合，正负共享每对半径 | 1,993,144 | 1,955,500 | 检验正负原型独立半径增量 |
| `ALL` | 17 路联合，每原型自由坐标 | 1,993,112 | 1,955,468 | 完整联合注意力 |

- 8 个任务 = `LEVIR-CD-256`、`SYSU-CD-256` × 四臂；配置顺序 `ARM_ORDER=("WO_ATTN","R4_SUP","TIED","ALL")`，调度任务 `JOBS` 按 `ALL → R4_SUP → TIED → WO_ATTN`、每臂 `LEVIR → SYSU`；方案 §6 展示编号对应的 `PLAN_JOB_IDS` 为 SYSU 01–04 = `WO_ATTN/R4_SUP/TIED/ALL`、LEVIR 05–08 同序；训练 seed 与 attention seed 均为 2334。
- 仅使用获授权的物理 GPU1；默认 `DUAL_SLOTS=3`、`DUAL_GPUS=1`、`HEADROOM=1024` MiB；显存预留 `WO_ATTN 10000`、`R4_SUP 10500`、`TIED 10500`、`ALL 10500 MiB`（沿用 Run3/Run4 三槽预算，首次上机仍以 `nvidia-smi` 实测为准）。
- GFLOPs 尚未实测；将来在服务器 `casacd` 环境按与 Run3/Run4 相同口径（`switch_to_deploy()`、FP32、batch 1、两期各 `1×3×256²`、`fvcore` 支持算子）测量后回填 README/方案/快照。

## 训练、EMA 与选模

- 全量官方 train：SYSU 12,000 张、LEVIR 7,120 张；batch 32、`drop_last=True`、请求 40,000 步并按整轮上限执行（SYSU 375 批/轮 → 40,125 步；LEVIR 222 批/轮 → 40,182 步）。
- AdamW `(β1,β2,ε)=(0.9,0.99,1e-8)`，主体基础 lr `5e-4`，200 步线性 warmup 后按 `(1-step/total)^0.9` 多项式衰减；编码器倍率默认 SYSU 0.25、LEVIR 1.0；权重衰减 0.01（encoder/body/attention Conv、Linear 权重），其余 attention 参数权重衰减 0。
- 深监督权重默认 SYSU `[1,1,1,1]`、LEVIR `[1.5,1,1,0.5]`（四项非负且和为 4）。注意力臂最高分辨率权重拆分 0.8/0.2 到融合 `z1`/原始 `z0`，`WO_ATTN` 保持四尺度全权重；每级 `BCE+(1-soft Dice)`。注意力臂另加 `--guide-weight 0.1` 的四尺度面积 BCE；无独立 evidence 分类损失与外部校准路径。
- EMA 两库默认开启（`--use-ema/--no-use-ema` 可覆盖），`--ema-decay 0.997`，step 200 后更新；每轮在选模集同时评估 online 与 EMA，F1 较高者入选（同分 online 优先、同类同分后一轮覆盖）；`track_bests` 保留两轨各自最佳 epoch/val F1，并写入 `last.pth`、`operating_point.json`、`evaluation_manifest.json`、`result.json`，续训时校验其与全局 `best_kind/best_epoch/best_f1` 一致；只部署选中一份权重。
- `--selection-split` 默认 `val`，`independent_test = (selection_split=="val")`；主阈值固定 0.5，test 只跑一次前向；训练后额外在 val 写出 0.10–0.70（步长 0.005，121 点）工作点曲线 `operating_point.json`。正式指标只取完整 `TEST RESULTS` 区块。
- 增强配置单源（`augmentation_version="run5_v1"`）：SYSU 前景点裁剪 0.25 / zoom 0.40（scale 0.80–1.00）/ 原图 0.35；LEVIR 目标物体裁剪 0.25（窗 192–224、面积 256–1023 的 8 连通域均匀抽样）/ zoom 0.30（scale 0.90–1.00）/ 原图 0.45；光度共享 0.50 / 独立 0.30 / 无 0.20。`BranchTrackedDataset` 返回分支标签，`train_CASA` 累计计数、写 `augmentation_report.json`，并随 checkpoint 保存/恢复 `augmentation_counts` 与累计 `elapsed_seconds`；续训时若已有累计报告则与 checkpoint 计数逐项核对，不一致报错。

## 脚本

| 文件 | 作用 |
|---|---|
| `config.py` | 唯一配置源：协议 `casa_dualstream_run5_v1`、Run5 根/数据/权重路径、四臂（分解/注意力/联合/绑定半径/保留显存）与 8 jobs、seed 2334、仅 GPU1、`DUAL_SLOTS=3`、`HEADROOM=1024`、参数预算和调度排序。 |
| `run_one.py <ARM> <DATASET> --gpu 1 [--resume]` | 校验臂/数据集/授权 GPU，设置日志与 `CUDA_VISIBLE_DEVICES`，exec `models/train_CASA.py`；无 `--resume` 但已有 `last.pth` 时显式报错；`--resume` 缺 checkpoint 也报错；追加 `--max-steps 40000 --batch-size 32 --num-workers 1 --selection-split val` 等。 |
| `validate.py` | CPU 审计：协议/8-job 矩阵与 `PLAN_JOB_IDS` 编号映射、新 CLI 且无旧 flag/旧模块、四臂参数、MCCD-GP 62,851 与初始门控、DCR 折叠 ≤2e-4、MCCD/注意力/S4 能量 no-op 守卫、AdamW 四组与权重衰减、Run5 监督损失/guide、替换层非零梯度、EMA/双轨选模、增强应用、恢复/计数/协议回归与 exec 后子进程识别。 |
| `prepare.py [--fold-device cpu\|cuda]` | 本地/服务器预检：未 staged 时复制当前 models + Run5 脚本并写逐文件 SHA-256 manifest；已有 staged runtime 时重算指纹并与 `runtime_manifest.json` 逐文件核对（协议/数量/缺失/多余/变化任一不符报错，不覆盖已冻结 runtime）；调用 `validate.py` 与两个模型测试；四臂真实一步训练 smoke（含 EMA 一步/有限检查）；调用训练同源的严格 FP32 `verify_deployment` 检查部署折叠；写 `scheduling.json`、`readiness.json`（`independent_test=(SELECTION=="val")`）；将可见 GPU 钉到授权列表。 |
| `pipeline.py [--dry-run] [--resume]` | GPU1 队列：要求 `readiness.json` passed；按槽位/显存预算调度，优先 `ALL`；写 `pipeline_status.json` 与每任务 `placement.json`；通过 `/proc` 检查 exec 成 `train_CASA.py` 后的存活 Run5 子进程，避免重复启动；按训练日志完整 TEST 块判完成、支持续训/失败重试与 SIGTERM 清理。 |
| `bootstrap.py` | 打包当前 `models/` 与 Run5 脚本为 `runtime/`/`runtime_bundle.tar.gz`，写逐文件 SHA-256 的 `runtime_manifest.json`/`source_manifest.json` 并上传；远端已有 `readiness.json` 时拒绝覆盖冻结 runtime；执行环境探查与配置自检。尚未执行。 |
| `environment.sh` | 激活服务器 `casacd` 环境，设置 `PYTHONPATH`/`LD_LIBRARY_PATH`/`PYTHONUNBUFFERED`，清除外部 `CUDA_VISIBLE_DEVICES`（由启动器固定授权物理卡）。 |
| `environment_probe.py` | 探测 Python/torch/CUDA 与授权 GPU，写 `environment.json`。 |
| `compare.py [--root ...]` | 从 8 任务 `train_log.txt` 最后一个完整 `TEST RESULTS` 块与 `result.json` 生成 `comparison.json`/`comparison.md`，含四臂配对差（`ALL−WO_ATTN`、`ALL−R4_SUP`、`ALL−TIED`、`TIED−R4_SUP`、`R4_SUP−WO_ATTN`）。 |
| `collect_results.py` | 下载 Run5 产物 → `compare.py` → 更新 `docs/experiment_metrics.xlsx` → 生成 Run5 TXT 快照；支持 `--skip-download/--skip-excel/--skip-snapshot`。全量重建 xlsx 会清空 `FLOPs(G)`，需按服务器 GFLOPs JSON 回填并恢复历史行，再核对快照。 |
| `README.md` | 本文件；记录口径、命令、状态，未实测项不填数值。 |

## 本地验证命令（不需要服务器）

```powershell
python models/test_CASA.py
python models/test_data_pipeline.py
python train_scripts/CASA-DualStream/Run5/validate.py
$env:DUAL_ROOT = (Join-Path $PWD 'outputs/CASA-DualStream/Run5')
python train_scripts/CASA-DualStream/Run5/prepare.py --fold-device cpu
```

2026-12-21 本地结果：四臂训练/部署参数见上表；部署折叠最大差 2.38e-7–2.98e-7（≤2e-4）、二值差 0；no-op 守卫与梯度全部非零；一步 smoke/EMA 通过；双轨 best、checkpoint 续训校验与增强报告/checkpoint 一致性测试通过；staged runtime 28 文件重算校验通过，篡改文件/多余文件/错误协议均按预期拒绝；`prepare.py` 在本地 `outputs/CASA-DualStream/Run5/` 重新生成 `runtime/`（28 文件）、manifest 与 `readiness.json`（passed=true，8 jobs，GPU1，slots=3）。本地 runtime 内包含当前 `models/` 与 11 个 Run5 文件；**不要**在未重跑预检的情况下修改 staged runtime。

## 服务器路径（已上传，GPU1 排队中）

- 输出根：`/home/yqwang/outputs/CASA-CD/CASA-DualStream/Run5`
- 冻结 runtime：`/home/yqwang/outputs/CASA-CD/CASA-DualStream/Run5/runtime`
- checkpoint：`/share_datasets/yqwang/checkpoints/CASA-CD/CASA-DualStream/Run5/<ARM>/<DATASET>`
- 数据：`/share_datasets/CD/{LEVIR-CD-256,SYSU-CD-256}`
- 预训练：`/home/yqwang/projects/CASA-CD/pretrained_weight/mobilenet_v2-b0353104.pth`

已执行：`bootstrap.py`（上传 runtime 并完成远端环境探测，runtime base commit `94a7cc2`，28 文件）；在输出根写入并启动 `wait_and_start.sh`，以 `launch_remote.py` 后台运行、日志为 `wait_start.log`。等待器每 30 秒检查 `nvidia-smi -i 1`：仅当 GPU1 无计算进程且空闲显存 ≥30,000 MiB 时，自动运行 `CUDA_VISIBLE_DEVICES=1 python prepare.py --fold-device cuda`，成功后 `exec python pipeline.py`；任何一方异常均保留日志供排查。不得使用 GPU0，不得 kill xymao 外部任务，也不要重复启动等待器/`pipeline.py`；若需重新排队，先确认 `wait_and_start.sh`/`pipeline.py` 不在运行并检查 `wait_start.log`、`pipeline_status.json`。
