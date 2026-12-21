# CASA-DualStream / Run4 实验脚本

本目录对应 `casa_dualstream_run4_v1`，是 Run4 的本地调度与归档入口；模型源码只在仓库根 `models/`（当前 Run4 工作树；协议、四臂、参数量与模块说明见 [models/README.md](../../../models/README.md)）。Run4 方案见 [Run4 方案](../../../docs/temporary/CASA-DualStream/Run4/DualStream_Run4_四库分析与重构方案.md)。

> **当前状态**：Run4 已完成。2026-12-20 22:21 打包上传 runtime 并在物理 GPU1 启动三槽 8 任务训练，2026-12-21 09:46（UTC+8）全部结束（`pipeline_status.json` 为 `complete`、`failed=[]`，实际墙钟约 11h25m）。正式指标、部署 GFLOPs、Excel 行与 Run4 TXT 快照均已归档；结果摘要见下文与 [Run4 方案 §10](../../../docs/temporary/CASA-DualStream/Run4/DualStream_Run4_四库分析与重构方案.md)，不要重复启动训练。

## 相对 Run3 的改动

- **MCCD-GP**：按能量半径归一化局部差异流，并采用归一化前、带 3×3 depthwise 对齐（identity 初始化）的门控残差传播；S2/S3 保留 MCCD，S4 增加能量半径差分缩放，S1 为普通流。MCCD 关闭（`WO_MCCD`）时全尺度普通均值/差分 + 普通传播，注意力半径恒为 1；分解/传播总参数两模式相同（62,851）。
- **GHPA-R4**：内容注意力改用稳定 `G(H)=0.5·acosh(H)²` 地测地距离分数；双曲证据按局部差异能量半径 `r_att` 展开为正/负能量项的对称形式，四尺度证据直接残差相加；`ALL` 在 val 上选择证据校准系数并把决定写入同数据集 `ALL/calibration_decision.json`，`WO_MCCD` 继承该决定（不再做空间中心化，也不自行选择校准）；`WO_ATTN`/`BASE` 关闭注意力及证据损失。训练和主评估默认不计算辅助对照，仅 `ALL` 的 `evaluate_variants` 显式计算 `control/control_075/net`。注意力参数 4,181 可训练 / 4,116 部署（guide 头部署删除）。
- **训练配方（按数据集解析并写入 manifest）**：
  - AdamW `(0.9,0.99,eps=1e-8)`，基础 lr 5e-4，200 步线性 warmup 后 `(1-step/total)^0.9` 多项式衰减（不是余弦）；40,000 steps、batch 32；encoder/body/attention 卷积线性权重 decay 0.01，其余 attention 参数 0。
  - `encoder_lr_mult` 默认 SYSU 0.25、LEVIR 1.0；四尺度主损失权重默认 SYSU `[1,1,1,1]`、LEVIR `[1.5,1,1,0.5]`（必须和为 4）；主损失为加权四尺度 `BCE + (1−Dice)`；`--guide-weight 0.1`、`--evidence-weight 0.1`（只对含注意力的臂生效）。
  - EMA 仅 SYSU 默认开启：decay 0.997、从 step 200 开始，每个 epoch 同时评估 online 与 EMA 权重，F1 更高者选模，平局优先 online、同类后一 epoch 覆盖；`--use-ema/--no-use-ema` 可覆盖，`--ema-decay` 可设。模型/优化器/EMA/RNG/loader 状态按 checkpoint 保存并以 `--resume` 严格校验。
  - `--selection-split` 默认 `val`，`independent_test = (selection_split=="val")`，test 主阈值 0.5。`ALL` 训练结束后在 val 上选择证据校准系数（`primary` vs `primary_075` 严格更优才取 0.75），记录 `control/control_075/net` 变体并原子写入 `calibration_decision.json`；`WO_MCCD` 训练/评估必须继承同数据集 `ALL` 决定，不存在时显式报错。test 只跑一次前向并同时保存主/校准指标。
- **四项互斥训练增强**（`AUGMENTATION_DEFAULTS`/`DATASET_AUGMENTATION` 唯一口径，版本 `run4_v1`）：
  - 裁剪阶段三选一：`TargetObjectCrop`（LEVIR 0.25；窗 192–224、8 连通域面积 256–1023；按面积均匀抽样，无小目标 1/area 权重/回退；空 mask/无候选按原图并计数） / `ZoomRandomCrop`（LEVIR 0.30、scale 0.90–1.00；SYSU 0.35、scale 0.85–1.00） / 原图（LEVIR 0.45、SYSU 0.65）。SYSU 的 target 分支关闭。
  - 光度阶段三选一：SharedPhotometric 0.50（两期共享参数，亮度±0.20、对比度±0.20、饱和度±0.15、gamma [0.80,1.20]） / IndependentPhotometric 0.30（每期独立，亮度±0.10、对比度±0.10、gamma [0.90,1.10]，无饱和度） / 无光度 0.20。变换顺序 gamma→brightness→contrast→saturation，float[0,1] 逐步裁剪。
  - 完整训练顺序 `Scale → CropBranch → RandomFlipH → RandomFlipV → RandomRotate90 → RandomExchange → PhotoBranch → Normalize → ToTensor`；val/test 仅 `Scale → Normalize → ToTensor`。`BranchTrackedDataset` 每样本返回 crop/photo 标签及裁剪前后前景数，训练循环累计并在每 epoch 打印 `[AUG-BRANCH]`；`augmentation_report.json` 在训练结束后写出（schema 校验；`crop` 统计 `hit/empty/no_candidate/zoom/original`、`photo` 统计 `shared/independent/none`）。断点续训从 checkpoint 的 `augmentation_counts` 恢复累计计数、用 checkpoint 的 `elapsed_seconds` 累加耗时，报告 JSON 不是续训前置条件。

## 四臂与作业矩阵

| 臂 | MCCD-GP | GHPA-R4 | 融合 | 训练 / 部署参数 | 部署 GFLOPs |
|---|---|---:|---|---:|---:|
| `ALL` | 开 | 开 | `DualStreamFusion` | 1,993,124 / 1,955,480 | 0.9566 |
| `WO_ATTN` | 开 | 关 | `DualStreamFusion` | 1,988,943 / 1,951,364 | 0.9423 |
| `WO_MCCD` | 关（普通分解 + 普通传播，半径=1） | 开 | `DualStreamFusion` | 1,993,124 / 1,955,480 | 0.9640 |
| `BASE` | 关 | 关 | `EncoderFusion` | 1,953,740 / 1,916,161 | 0.8781 |

8 个任务 = `LEVIR-CD-256`、`SYSU-CD-256` × 四臂，`ARM_ORDER=("ALL","WO_ATTN","WO_MCCD","BASE")`，arm-major 排序，`ALL` 两个任务先启动。只允许物理 GPU1，默认 `DUAL_SLOTS=3`、`DUAL_GPUS=1`、`HEADROOM=1024` MiB，预留显存 `ALL 10500 / WO_ATTN 10000 / WO_MCCD 10500 / BASE 9500 MiB`；该预算基于 Run2 峰值实测，预检已按该预算通过，正式运行期间继续观察 GPU1 显存。

GFLOPs 由 `switch_to_deploy()` 折叠后的模型在服务器 `casacd` 环境以 CPU 执行 `fvcore 0.1.5.post20221221` `flop_count` 实测（FP32、batch 1、两期各 `1×3×256²`，1 MAC=1 FLOP，仅支持算子；`unsupported_count` 25/17/23/4 对应 ALL/WO_ATTN/WO_MCCD/BASE；JSON 在服务器 `analysis/flops/run4_deploy_flops.json` 与本地 `outputs/CASA-DualStream/Run4/analysis/flops/`）。数值与 Run3 同名臂一致，`WO_MCCD` 高于 `ALL` 是支持算子集合不同所致。

## 正式结果摘要（seed 2334，`selection_split=val`、`independent_test=true`，test 主阈值 0.5）

| 臂 | LEVIR F1 (%) | SYSU F1 (%) | 最佳 epoch（LEVIR / SYSU） |
|---|---:|---:|---|
| `ALL` | **90.82** | 80.51 | 141 在线 / 13 EMA |
| `WO_ATTN` | 90.73 | **81.29** | 174 在线 / 6 EMA |
| `WO_MCCD` | 90.75 | 80.46 | 144 在线 / 14 在线 |
| `BASE` | 90.66 | 81.12 | 175 在线 / 7 在线 |

- 同轮配对 F1 差值（ALL−对比，pp）：LEVIR `ALL−WO_ATTN +0.095`、`ALL−WO_MCCD +0.069`、`ALL−BASE +0.163`（四臂极差 0.16 pp，不能区分结构）；SYSU `ALL−WO_ATTN −0.777`、`ALL−WO_MCCD +0.052`、`ALL−BASE −0.613`（不支持本轮结构在 SYSU 有正收益）。
- val 校准：`ALL` LEVIR `primary` 0.912662 vs `primary_075` 0.912559 → `external_scale=1.0`；SYSU `primary` 0.805118 vs `primary_075` 0.808957 → 选 `0.75`，test 校准 F1 80.82%（仍低于 `WO_ATTN` 81.29% 与 `BASE` 81.12%）。`WO_MCCD` 继承同库 `ALL` 决策，test 校准 F1 为 90.75% / 80.65%；`WO_ATTN`/`BASE` 不做校准。
- 每任务日志各含 1 个完整 `TEST RESULTS` 块；部署折叠最大差 4.77e-7–1.13e-6（≤2e-4），二值预测差均为 0；逐图 TP/FP/FN 在 `per_image_cm.npz`。完整指标、参数、GFLOPs、配对表与限制见根 `README.md` 的 Run4 节及方案 §10。相对 Run3 同名臂：LEVIR 四臂 +0.32–+0.50 pp，SYSU ALL −1.79、WO_ATTN −0.97、WO_MCCD −0.02、BASE −0.04 pp；两轮均为单 seed，且本轮结构与配方同改，不能单组件归因。

## 脚本

| 文件 | 作用 |
|---|---|
| `config.py` | 唯一配置源：ROOT/DATA/WEIGHTS/环境路径、协议 `casa_dualstream_run4_v1`、四臂/8 jobs、seed 2334/attention_seed 2334、仅 GPU1、`DUAL_SLOTS=3`、显存预留、参数预算、Run4 快照路径。 |
| `run_one.py <ARM> <DATASET> --gpu 1 [--resume]` | 单任务启动器：设置 `CUDA_VISIBLE_DEVICES` 后 exec `models/train_CASA.py`，追加 `--evidence-weight 0.1`；无 `--resume` 但已有 `last.pth` 时显式报错；`WO_MCCD` 依赖同数据集 `ALL/calibration_decision.json`。 |
| `validate.py` | CPU 审计：8-job 矩阵/协议、CLI 新选项、无旧接口、四臂参数量、MCCD-GP 62,851 与门控初值、DCR 折叠、no-op 守卫（MCCD/注意力/S4 能量）、AdamW 四组与权重衰减、`training_losses` 组合、受检层非零梯度、EMA 更新；并核对部署 `max_diff` 汇总、默认关闭/显式开启证据对照、resume 累计计数/elapsed、ALL→WO_MCCD 校准决策继承、`pipeline` 自检与 exec 后进程检测。 |
| `prepare.py [--fold-device cpu]` | 预检入口：保留 staged runtime manifest 不覆盖；validate + 两个测试 + 四臂真实一步训练 smoke（含 EMA 一步/有限检查）+ 折叠 + 输出/逐图评估；写 `readiness.json`/`scheduling.json`；将 GPU 可见性钉到授权的 C.GPUS。 |
| `pipeline.py [--dry-run] [--resume]` | GPU1 调度：要求 readiness 通过；按 slot/显存预算并行、优先 ALL；`--resume` 通过 `/proc` 检测 `run_one.py` 被 exec 成 `train_CASA.py` 后的存活子进程，避免重复启动；`WO_MCCD` 等待并校验同数据集 `ALL/calibration_decision.json`；checkpoint 续跑、失败重启、SIGTERM 清理；写 `pipeline_status.json`/`placement.json`。 |
| `bootstrap.py` | 打包 `models/` + Run4 脚本为 `runtime/`、`runtime_bundle.tar.gz`，写逐文件 SHA-256 manifest 并上传；远端已有 readiness 时拒绝覆盖冻结 runtime。 |
| `environment.sh` | 激活服务器 `casacd` 并设置 `PYTHONPATH`/`LD_LIBRARY_PATH`/`PYTHONUNBUFFERED`；清除调用方 `CUDA_VISIBLE_DEVICES`，执行时由启动器指定 GPU。 |
| `environment_probe.py` | 写 `environment.json`（Python/torch/CUDA/GPU 信息）。 |
| `collect_results.py` | 下载 Run4 结果 → `compare.py` → xlsx → 快照；支持分步跳过。注意全量重建 xlsx/TXT 会清空 `FLOPs(G)`，需按 `Run4/analysis/flops/run4_deploy_flops.json` 回填 Run4 8 行并恢复历史快照 FLOPs 后再提交。 |
| `compare.py` | 由 Run4 `result.json` 生成四臂配对对比 `comparison.md/json`。 |

## 本地验证命令（不会上传服务器）

```powershell
python models/test_CASA.py
python models/test_data_pipeline.py
python train_scripts/CASA-DualStream/Run4/validate.py
$env:DUAL_ROOT = (Join-Path $PWD 'outputs/CASA-DualStream/Run4')
python train_scripts/CASA-DualStream/Run4/prepare.py --fold-device cpu
```

`prepare.py` 本地运行会写 `outputs/CASA-DualStream/Run4/` 下的 runtime 指纹与预检报告。2026-12-20 已完成服务器 `bootstrap.py`（base_commit `1d64a27`，runtime 28 文件）与 `runtime/` 内 `source environment.sh && CUDA_VISIBLE_DEVICES=1 python prepare.py --fold-device cuda` 预检（四臂 smoke、折叠 ≤3.3e-7、逐图评估均通过；冻结 runtime 不直接改动），并于 22:21 在 GPU1 启动 `pipeline.py` 三槽训练。2026-12-21 09:46 训练完成；结果通过 `pipeline_status.json`、`pipeline_stdout.log`、各任务 `train_log.txt` 与 `result.json` 归档；只使用了 GPU1。

## 服务器路径（已上传并启动训练）

- 输出根：`/home/yqwang/outputs/CASA-CD/CASA-DualStream/Run4`
- 冻结 runtime：`/home/yqwang/outputs/CASA-CD/CASA-DualStream/Run4/runtime`
- checkpoint：`/share_datasets/yqwang/checkpoints/CASA-CD/CASA-DualStream/Run4/<ARM>/<DATASET>`
- 数据：`/share_datasets/CD/{LEVIR-CD-256,SYSU-CD-256}`
- 预训练：`/home/yqwang/projects/CASA-CD/pretrained_weight/mobilenet_v2-b0353104.pth`
