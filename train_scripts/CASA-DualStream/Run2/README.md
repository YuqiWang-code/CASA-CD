# CASA-DualStream / Run2 实验脚本

本目录是 `casa_dualstream_run2_v1` 的实验与调度入口；模型源码只在 `models/`。本轮目标是在 LEVIR-CD-256、SYSU-CD-256 上先完成服务器 CPU/GPU 预检，再用物理 GPU1 运行 8 个任务（两库 × 四臂）。正式结果只从完整 `TEST RESULTS` 区块汇总；预检输出、探针与 smoke loss 不是指标。

## 四臂与作业矩阵

| 臂 | 分解 | 双曲注意力 | 融合 | DCR | 训练 / 部署参数 |
|---|---|---|---:|---:|---:|
| `ALL` | MCCD（S2/S3；S1/S4 均值差分） | 开 | `DualStreamFusion` | 开 | 1,991,181 / 1,953,537 |
| `WO_ATTN` | MCCD | 关 | `DualStreamFusion` | 开 | 1,987,020 / 1,949,441 |
| `WO_MCCD` | 普通均值/差分（关闭 MCCD） | 开 | `DualStreamFusion` | 开 | 1,991,181 / 1,953,537 |
| `BASE` | 无（编码器 + `EncoderFusion`） | 关 | 无 | 开 | 1,953,740 / 1,916,161 |

- 8 个任务：`ALL/LEVIR`、`ALL/SYSU`、`WO_ATTN/LEVIR`、`WO_ATTN/SYSU`、`WO_MCCD/LEVIR`、`WO_MCCD/SYSU`、`BASE/LEVIR`、`BASE/SYSU`。
- `pipeline.py` 按 `ARMS` 顺序先排 `ALL` 两个任务，再排其余臂；只使用物理 GPU1。默认 `DUAL_SLOTS=2`（本卡最多并行 2 个进程），按 `config.py` 的预留显存与 `HEADROOM_MIB=1024` 补位；显存不够时自动串行，不能把训练移到 GPU0。用户要求“能并行就并行，不能就串行”。
- 训练口径固定：seed 2334、`attention_seed=2334`、`selection_split=val`（默认；test 不参与选模）、主阈值 0.5、40,000 steps、batch 32。每臂使用 fresh MobileNetV2 预训练权重；每个任务在自己的 checkpoint 目录从 `last.pth` 恢复（仅 `--resume` 且文件存在时）。

## 脚本

| 文件 | 作用 |
|---|---|
| `config.py` | 远端根目录、runtime、数据/权重/checkpoint 路径、四臂与 8 作业、参数计数、seed/预算；可用 `DUAL_ROOT` 等环境变量覆盖。 |
| `bootstrap.py` | 本地上传：打包 `models/` + 本目录为 `runtime_bundle.tar.gz`，写 `runtime_manifest.json`/`source_manifest.json`（逐文件 sha256），SFTP 到远端新 runtime 并运行环境探针；若远端已有 `readiness.json` 会拒绝覆盖冻结 runtime。 |
| `environment.sh` | `conda activate casacd`、设置与服务器一致的 `PYTHONPATH`/`LD_LIBRARY_PATH`，清除进入进程前的 `CUDA_VISIBLE_DEVICES`。 |
| `environment_probe.py` | 记录远端 Python/PyTorch/CUDA/GPU 名到 `environment.json`。 |
| `validate.py` | 本地/远端单测入口：`models/test_CASA.py`、`models/test_data_pipeline.py` 加参数计数与四臂折叠/no-op/梯度检查。 |
| `prepare.py [--fold-device cuda]` | 服务器预检：runtime 指纹、validate、CPU/GPU smoke 一步训练、四臂部署折叠（要求最大差 ≤2e-4 且二值差 0）与 GPU1 容量预算，最后才写 `readiness.json`。 |
| `pipeline.py [--dry-run] [--resume]` | 唯一训练调度器；要求 `readiness.json.passed=true`；写 `pipeline_status.json`、`placement.json`，启动 `run_one.py`，支持 SIGTERM 清理子进程和 `--resume`。`--dry-run` 只校验作业表不启动训练。 |
| `run_one.py <ARM> <DATASET> --gpu 1 [--resume]` | 单独跑一个任务；固定 `--device cuda`、`--selection-split val` 等，把 `CUDA_VISIBLE_DEVICES` 钉到指定物理卡后 `exec` `models/train_CASA.py`，stdout/stderr 到任务 `train_log.txt`。 |
| `collect_results.py` | 远端结果下载到 `outputs/CASA-DualStream/Run2/`，运行 `compare.py`、`tools/extract_metrics_to_excel.py`、`tools/models_to_txt.py`，归档每臂比较、xlsx 与 TXT 快照。 |
| `compare.py` | 读取已下载的 Run2 结果并输出四臂/两库对照，仅使用完整 TEST RESULTS 口径。 |

## 服务器路径与流程

| 用途 | 路径 |
|---|---|
| 服务器项目 | `/home/yqwang/projects/CASA-CD` |
| Run2 输出/工作根 | `/home/yqwang/outputs/CASA-CD/CASA-DualStream/Run2` |
| runtime（冻结） | `/home/yqwang/outputs/CASA-CD/CASA-DualStream/Run2/runtime` |
| 数据 | `/share_datasets/CD/{LEVIR-CD-256,SYSU-CD-256}` |
| checkpoint | `/share_datasets/yqwang/checkpoints/CASA-CD/CASA-DualStream/Run2/<ARM>/<DATASET>` |
| MobileNetV2 预训练 | `/home/yqwang/projects/CASA-CD/pretrained_weight/mobilenet_v2-b0353104.pth` |
| 本地 staging | `outputs/CASA-DualStream/Run2/{source_code.tar.gz,runtime_bundle.tar.gz,source_manifest.json,runtime_manifest.json}` |

操作顺序（`F:\Code_Repositories_2\CursorCode\CASA-CD` 为本地工作区）：

1. **本地检查**（CPU，不启动训练）：
   ```powershell
   python models/test_CASA.py
   python models/test_data_pipeline.py
   python train_scripts/CASA-DualStream/Run2/validate.py
   python train_scripts/CASA-DualStream/Run2/prepare.py --fold-device cpu
   ```
2. **staging**：先确认没有未授权修改的 `models/` 或脚本，再用 `python train_scripts/CASA-DualStream/Run2/bootstrap.py` 打 runtime 包上传至远端新 runtime。已冻结 runtime 不覆盖；需要重建时先确认没有执行中的本轮任务，并保留旧产物。
3. **服务器预检**（通过 `.codex/ssh.py` 只发单条命令；不要在本机直接执行远端路径）：
   ```powershell
   python .codex/ssh.py "cd /home/yqwang/outputs/CASA-CD/CASA-DualStream/Run2/runtime/train_scripts/CASA-DualStream/Run2 && bash -lc 'source environment.sh && CUDA_VISIBLE_DEVICES=1 python prepare.py --fold-device cuda'"
   ```
   预检会写 `runtime_manifest.json`、`readiness.json`、`scheduling.json` 与四臂 smoke/折叠报告。只有 `readiness.passed=true`、四个臂全部通过且 GPU1 空闲时才启动训练。
4. **启动调度**（长任务，通过 `outputs/remote_cmds/launch_remote.py` 后台启动并保存日志）：
   ```powershell
   python outputs/remote_cmds/launch_remote.py "cd /home/yqwang/outputs/CASA-CD/CASA-DualStream/Run2/runtime/train_scripts/CASA-DualStream/Run2 && bash -lc 'source environment.sh && python pipeline.py'" /home/yqwang/outputs/CASA-CD/CASA-DualStream/Run2/pipeline_stdout.log
   ```
   启动前确认无重复本轮 `pipeline.py`/`train_CASA.py`；查看 `pipeline_status.json`、`pipeline_stdout.log` 与各任务 `placement.json`/`train_log.txt`。不要停止无关的 GPU0 进程。
5. **收集与归档**：8 个任务全部有完整 `TEST RESULTS`/`END TEST RESULTS` 后运行 `python train_scripts/CASA-DualStream/Run2/collect_results.py`；把最终四臂数字、对照结论、xlsx 行和 TXT 快照同步到根 `README.md`、`docs/temporary/CASA-DualStream/Run2/` 与本目录说明。`outputs/`、权重、凭据和临时文件不提交。

## 当前状态（已完成，2026-12-19）

- 本地 `models/test_CASA.py`、`models/test_data_pipeline.py`、`validate.py`、`prepare.py --fold-device cpu` 已通过；本地 smoke/折叠、梯度、no-op 与指标测试通过。
- 2026-12-19 01:42：`bootstrap.py` 已上传并固化 Run2 runtime；服务器 GPU1 上 `prepare.py --fold-device cuda` 通过（四臂单步 smoke，折叠最大差 ALL/WO_ATTN/WO_MCCD 2.98e-7、BASE 5.96e-8，二值差均 0，GPU1 显存预算 31,583 MiB，`SLOTS=2`）。
- 2026-12-19 01:42:38 通过 `launch_remote.py` 启动 `pipeline.py`：先并行 `ALL/LEVIR-CD-256`、`ALL/SYSU-CD-256`，随后按 `WO_ATTN → WO_MCCD → BASE` 与槽位自动续排；全程仅使用物理 GPU1。2026-12-19 12:25:52 8/8 任务全部完成（`pipeline_status.json` `status=complete`，`failed=[]`），每个 `train_log.txt` 均含唯一完整 `TEST RESULTS`/`END TEST RESULTS` 区块，GPU1 已释放，未触碰 GPU0 无关进程。各任务训练/测试正式文件保存在服务器与本地 `outputs/CASA-DualStream/Run2/<ARM>/<DATASET>/`（含 `result.json`、`train_log.txt`、`evaluation_manifest.json`、`per_image_cm.npz`）。
- **正式结果已归档（2026-12-19）**：8 行六指标与参数量/GFLOPs 已写入 [docs/experiment_metrics.xlsx](../../../docs/experiment_metrics.xlsx)（共 556 条数据行），模型代码+556 行指标快照在 [Run2 TXT 快照](../../../docs/temporary/CASA-DualStream/Run2/models_and_metrics_CASA-DualStream_Run2.txt)，结论与完整六指标/配对差表见 [根 README](../../../README.md) 的 Run2 结果节，设计与实现边界见 [Run2 方案](../../../docs/temporary/CASA-DualStream/Run2/DualStream_Run2_四库分析与重构方案.md)。
- **结果摘要**：SYSU 上 `ALL` 最优（F1 81.55%，WO_ATTN 80.84%、WO_MCCD 80.35%、BASE 79.72%；ALL−BASE +1.824 pp）；LEVIR 四臂 F1 90.26–90.62%，WO_ATTN 最高 90.62%、ALL 90.59%，差异小，单 seed 下不足以区分结构。四臂部署 GFLOPs 为 ALL 0.9535、WO_ATTN 0.9392、WO_MCCD 0.9609、BASE 0.8781（部署折叠图，fvcore，1 MAC=1 FLOP，仅计支持算子；口径见根 README）。需注意 Run2 `BASE` 与 Run1 `WO_DUALSTREAM` 名义结构与参数量相同但两库 F1 分别为 79.72/90.26 与 82.16/90.52，跨轮只作参考，不作绝对提升结论；暂未做多 seed 重复与显著性检验。
