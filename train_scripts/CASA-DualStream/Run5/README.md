# CASA-DualStream / Run5 实验脚本

本目录对应 `casa_dualstream_run5_v1`，是 Run5 的本地预检、调度与结果归档入口；模型源码在仓库根 `models/`（当前为 Run5 工作树；协议、四臂、参数量与模块说明见 [models/README.md](../../../models/README.md)）。方案文档见 [Run5 方案](../../../docs/temporary/CASA-DualStream/Run5/DualStream_Run5_GHPA与两库训练方案.md)（§8 为正式结果与结论），正式指标快照见 [Run5 TXT 快照](../../../docs/temporary/CASA-DualStream/Run5/models_and_metrics_CASA-DualStream_Run5.txt)，上一轮正式实验为 [Run4 归档](../../../docs/temporary/CASA-DualStream/Run4/DualStream_Run4_四库分析与重构方案.md)。

> **当前状态（2026-12-22 08:30）**：Run5 8 个任务已在服务器物理 GPU1 **全部完成并归档**（2026-12-21 20:37:15 预检通过并启动 → 2026-12-22 08:30:41 结束，约 11h53m；`pipeline_status.json` 为 `complete`、`failed=[]`）。正式 test F1（seed 2334，`selection_split=val`、`independent_test=true`、主阈值 0.5）：LEVIR `ALL` 90.98%、`R4_SUP` 90.92%、`TIED` 90.81%、`WO_ATTN` 90.76%；SYSU `WO_ATTN` 82.38%、`ALL` 81.93%、`TIED` 81.56%、`R4_SUP` 81.53%。部署折叠最大差 4.77e-7–1.37e-6（≤2e-4）、二值差均为 0；每任务日志恰有 1 个完整 `TEST RESULTS` 块。结果已下载并写入 `outputs/CASA-DualStream/Run5/`、`comparison.md/json`、`docs/experiment_metrics.xlsx`（580 条数据行）与 Run5 TXT 快照；本地/服务器预检与训练已完成，**不要重复启动已完成队列**。

## 四臂与 8 任务矩阵

Run5 四臂均保留 MCCD-GP 与 DCR；旧 `BASE`/`EncoderFusion` 和 Run4 `WO_MCCD` 不在本树。

| 臂 | 注意力 | 训练参数 | 部署参数 | 角色 |
|---|---|---:|---:|---|
| `WO_ATTN` | 关（无 guide） | 1,988,943 | 1,951,364 | 关闭整条注意力及监督 |
| `R4_SUP` | Run4 GHPA-R4 | 1,993,124 | 1,955,480 | 旧成对检索 + Run5 新监督 |
| `TIED` | 17 路联合，正负共享每对半径 | 1,993,144 | 1,955,500 | 检验正负原型独立半径增量 |
| `ALL` | 17 路联合，每原型自由坐标 | 1,993,112 | 1,955,468 | 完整联合注意力 |

- 8 个任务 = `LEVIR-CD-256`、`SYSU-CD-256` × 四臂；配置顺序 `ARM_ORDER=("WO_ATTN","R4_SUP","TIED","ALL")`，调度任务 `JOBS` 按 `ALL → R4_SUP → TIED → WO_ATTN`、每臂 `LEVIR → SYSU`；方案 §6 展示编号对应的 `PLAN_JOB_IDS` 为 SYSU 01–04 = `WO_ATTN/R4_SUP/TIED/ALL`、LEVIR 05–08 同序；训练 seed 与 attention seed 均为 2334。
- 仅使用获授权的物理 GPU1；`DUAL_SLOTS=3`、`DUAL_GPUS=1`、`HEADROOM=1024` MiB；显存预留 `WO_ATTN 10000`、`R4_SUP 10500`、`TIED 10500`、`ALL 10500 MiB`（实际执行即此配置，三槽并行完成）。
- GFLOPs 已按 Run3/Run4 同口径在服务器 `casacd` 环境实测（`switch_to_deploy()`、CPU、FP32、batch 1、两期各 `1×3×256²`、`fvcore 0.1.5.post20221221` 支持算子，1 MAC = 1 FLOP）：`ALL`/`TIED`/`R4_SUP` 均为 0.9566、`WO_ATTN` 0.9423；`unsupported_count` 分别为 21/22/25/17，记录于服务器与本地 `Run5/analysis/flops/run5_deploy_flops.json`。同值不代表支持算子集合相同或延迟相同。

正式 test 指标（seed 2334，`selection_split=val`，`independent_test=true`，主阈值 0.5；完整表见 [Run5 方案 §8.2](../../../docs/temporary/CASA-DualStream/Run5/DualStream_Run5_GHPA与两库训练方案.md)）：

| 臂 | LEVIR Recall / Precision | LEVIR F1 | LEVIR IoU / Kappa | SYSU Recall / Precision | SYSU F1 | SYSU IoU / Kappa |
|---|---:|---:|---:|---:|---:|---:|
| `ALL` | 90.19 / 91.79 | **90.98** | 83.46 / 90.50 | 80.97 / 82.91 | 81.93 | 69.39 / 76.44 |
| `R4_SUP` | 90.28 / 91.57 | 90.92 | 83.36 / 90.44 | 79.62 / 83.54 | 81.53 | 68.83 / 76.01 |
| `TIED` | 90.49 / 91.13 | 90.81 | 83.17 / 90.32 | 79.82 / 83.38 | 81.56 | 68.87 / 76.03 |
| `WO_ATTN` | 89.69 / 91.85 | 90.76 | 83.08 / 90.27 | 79.90 / 85.02 | **82.38** | 70.03 / 77.16 |

配对 F1 差值（pp）：LEVIR `ALL−WO_ATTN +0.225`、`ALL−R4_SUP +0.061`、`ALL−TIED +0.174`、`TIED−R4_SUP −0.113`、`R4_SUP−WO_ATTN +0.165`；SYSU `ALL−WO_ATTN −0.446`、`ALL−R4_SUP +0.396`、`ALL−TIED +0.368`、`TIED−R4_SUP +0.028`、`R4_SUP−WO_ATTN −0.842`。选模来源/epoch：LEVIR `ALL` EMA(132)、`R4_SUP` EMA(105)、`TIED` online(150)、`WO_ATTN` EMA(142)；SYSU 均为 online：`ALL`(7)、`R4_SUP`(8)、`TIED`(8)、`WO_ATTN`(12)。单 seed、无多 seed 显著性检验；WHU/CDD 未做 Run5 端到端训练；结论见方案 §8.3。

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
| `bootstrap.py` | 打包当前 `models/` 与 Run5 脚本为 `runtime/`/`runtime_bundle.tar.gz`，写逐文件 SHA-256 的 `runtime_manifest.json`/`source_manifest.json` 并上传；远端已有 `readiness.json` 时拒绝覆盖冻结 runtime；执行环境探查与配置自检。2026-12-21 18:14 已执行：runtime base commit `94a7cc2`、28 文件、bundle 165,869 bytes，远端环境探测 `torch 2.14.0+cu132`。 |
| `environment.sh` | 激活服务器 `casacd` 环境，设置 `PYTHONPATH`/`LD_LIBRARY_PATH`/`PYTHONUNBUFFERED`，清除外部 `CUDA_VISIBLE_DEVICES`（由启动器固定授权物理卡）。 |
| `environment_probe.py` | 探测 Python/torch/CUDA 与授权 GPU，写 `environment.json`。 |
| `compare.py [--root ...]` | 从 8 任务 `train_log.txt` 最后一个完整 `TEST RESULTS` 块与 `result.json` 生成 `comparison.json`/`comparison.md`，含四臂配对差（`ALL−WO_ATTN`、`ALL−R4_SUP`、`ALL−TIED`、`TIED−R4_SUP`、`R4_SUP−WO_ATTN`）。 |
| `collect_results.py` | 下载 Run5 产物 → `compare.py` → 更新 `docs/experiment_metrics.xlsx` → 生成 Run5 TXT 快照；支持 `--skip-download/--skip-excel/--skip-snapshot`。全量重建 xlsx 会清空 `FLOPs(G)`，需按服务器 GFLOPs JSON 回填并恢复历史行，再核对快照。2026-12-22 实际归档：下载 84 个产物；`compare.py --root outputs/CASA-DualStream/Run5`；xlsx 重建为 580 数据行并回填 127 行 FLOPs；快照 14 源码 + 580 指标行并回填 128 行 FLOPs。 |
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

2026-12-21 20:37–2026-12-22 08:30 服务器执行结果：`wait_start.log` 记录 18:18 开始等待外部 xymao 的 GPU1 任务；20:37:15 服务器 `prepare.py --fold-device cuda` 通过（四臂 smoke/EMA、折叠最大差 ≤2.98e-7、二值差 0）并立即启动 `pipeline.py`；8/8 完成、`failed=[]`，总墙钟约 11h53m；实际任务耗时约 12,618–15,456 s。`pipeline_status.json` 与 `wait_start.log` 保存在 `outputs/CASA-DualStream/Run5/`。

## 服务器路径（已训练完成并归档）

- 输出根：`/home/yqwang/outputs/CASA-CD/CASA-DualStream/Run5`
- 冻结 runtime：`/home/yqwang/outputs/CASA-CD/CASA-DualStream/Run5/runtime`
- checkpoint：`/share_datasets/yqwang/checkpoints/CASA-CD/CASA-DualStream/Run5/<ARM>/<DATASET>`
- 数据：`/share_datasets/CD/{LEVIR-CD-256,SYSU-CD-256}`
- 预训练：`/home/yqwang/projects/CASA-CD/pretrained_weight/mobilenet_v2-b0353104.pth`

已执行完毕：`bootstrap.py` 上传 runtime（base commit `94a7cc2`，28 文件）并完成远端环境探测；在输出根写入并启动 `wait_and_start.sh`（`wait_start.log`，等待器 PID 295273）。等待器等到 GPU1 空闲后自动执行 `CUDA_VISIBLE_DEVICES=1 python prepare.py --fold-device cuda`（2026-12-21 20:37:15 通过）并 `exec python pipeline.py`（`DUAL_SLOTS=3` 仅物理 GPU1）；2026-12-22 08:30:41 队列 `complete`、8 完成 0 失败。Run5 已完成归档，**不要重复启动等待器/`pipeline.py`**；如将来换代重排，先确认旧进程不在并检查 `wait_start.log`、`pipeline_status.json`。不得使用 GPU0，不触碰无关外部任务。
