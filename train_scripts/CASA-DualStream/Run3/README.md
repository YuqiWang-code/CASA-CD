# CASA-DualStream / Run3 实验脚本

本目录对应 `casa_dualstream_run3_v1`，是 Run3 的本地调度与归档入口；模型源码只在 `models/`。本轮按 `docs/temporary/CASA-DualStream/Run3/DualStream_Run3_四库分析与重构方案.md` 修改了 MCCD-GP 传播、GHPA-R3 原型注意力、直接证据融合、训练目标、AdamW 和 4 个互斥训练增强分支。**预检、训练与归档均已完成：2026-12-20 09:45:41 全部 8/8 完成（`failed=[]`），正式结果与快照见 [Run3 TXT 快照](../../../docs/temporary/CASA-DualStream/Run3/models_and_metrics_CASA-DualStream_Run3.txt)、根 `README.md`、`docs/experiment_metrics.xlsx` 和 `outputs/CASA-DualStream/Run3/comparison.md`。**

## 四臂与作业矩阵

| 臂 | MCCD-GP | GHPA-R3 | 融合 | 训练 / 部署参数 | 部署 GFLOPs |
|---|---|---:|---|---:|---:|
| `ALL` | 开 | 开 | `DualStreamFusion` | 1,993,124 / 1,955,480 | 0.9566 |
| `WO_ATTN` | 开 | 关 | `DualStreamFusion` | 1,988,943 / 1,951,364 | 0.9423 |
| `WO_MCCD` | 关（普通均值/差分，但保留传播参数） | 开 | `DualStreamFusion` | 1,993,124 / 1,955,480 | 0.9640 |
| `BASE` | 关 | 关 | `EncoderFusion` | 1,953,740 / 1,916,161 | 0.8781 |

8 个任务为 `LEVIR-CD-256`、`SYSU-CD-256` × 上述四臂，按 `ARM_ORDER=("ALL","WO_ATTN","WO_MCCD","BASE")`、arm-major 排序；`ALL` 两个任务先启动。只使用物理 GPU1，默认 `DUAL_SLOTS=3`、`DUAL_GPUS=1`、预保留 1 GiB。预留显存为 `ALL 10500 / WO_ATTN 10000 / WO_MCCD 10500 / BASE 9500 MiB`，依据 Run2 实测单任务峰值（8252 / 7817 / 8204 / 7548 MiB）留出 >2 GiB 余量，三任务最多预留 31500 MiB，落在 GPU1 的 32607−1024=31583 MiB 预算内。

## 训练口径（Run3）

- 协议 `casa_dualstream_run3_v1`；seed 2334、attention_seed 2334、`selection_split=val`、`independent_test=true`、test 主阈值 0.5、40,000 steps、batch 32。
- 优化器改为 `AdamW(betas=(0.9,0.99), eps=1e-8)`，基础学习率 5e-4、200 步线性 warmup，之后按 `(1 - step/total)^0.9` 多项式衰减（`train_CASA.learning_rate`；不是余弦调度）；权重衰减：encoder/body 与 attention 的卷积/线性投影为 1e-2，其余 attention 参数为 0。
- 主损失仍为四尺度 BCE + 1−Dice；训练时额外叠加 guide 面积 BCE（`--guide-weight 0.1`）和四尺度 evidence BCE + soft Dice（`--evidence-weight 0.1`），只对带注意力的臂生效。证据融合为 `z = z0 + mean_s Up(e_s)`，不再做空间加权中心化。
- 训练数据增强流水线：`Scale → CropBranch → RandomFlipH → RandomFlipV → RandomRotate90 → RandomExchange → PhotoBranch → Normalize → ToTensor`；val/test 仅 `Scale → Normalize → ToTensor`。

### 四项训练增强（两个阶段内各自互斥）

1. **SmallObjectCenterCrop（Aug-4，裁剪分支 p=0.25）**：窗口边长 128–192，8 连通域，优先面积 1–32 px 的小变化目标（按 1/area 加权随机），无小目标时回退任意变化目标；窗口按目标质心居中并夹紧，确保目标保留。空变化 mask 不裁切。
2. **ZoomRandomCrop（Aug-3，裁剪分支 p=0.45）**：先按 `scale∈[0.80,1.00]` 随机裁切并缩放回 256；两张图双线性、标签最近邻。
3. **SharedPhotometric（Aug-1，光度分支 p=0.50）**：两期共享同一组随机 gamma→brightness→contrast→saturation 参数：brightness±0.20、contrast±0.20、saturation±0.15、gamma[0.80,1.20]。
4. **IndependentPhotometric（Aug-2，光度分支 p=0.30）**：两期独立采样 brightness±0.10、contrast±0.10、gamma[0.90,1.10]，无饱和度。

裁剪阶段三选一（Aug-4 0.25 / Aug-3 0.45 / 不裁剪 0.30），光度阶段三选一（Aug-1 0.50 / Aug-2 0.30 / 不做光度 0.20）；两个阶段各自内部互斥、阶段之间可先后组合。所有光度变换在 [0,1] 上按 gamma→brightness→contrast→saturation 顺序进行并逐步裁剪。默认值只在 `casa_transforms.AUGMENTATION_DEFAULTS` 定义，`train_CASA.DATA_PROTOCOL` 合并该字典作为唯一口径。训练时 `BranchTrackedDataset` 把每样本实际分支标签返回训练循环，逐 epoch 打印 `[AUG-BRANCH]` 并在输出目录写 `augmentation_report.json`（`scope="cumulative"`、`configured`、计数与实际比例；`write_augmentation_report` 校验 `crop`/`photo` 各自计数合计等于 `counted_samples`；也会并入 `result.json` 的 `augmentation` 字段）。裁剪统计按实际结果区分 `small / fallback / empty / zoom / none`：Aug-4 内部的小目标裁剪、无小目标回退、空 mask 不裁切分别计数，不再把 `empty/fallback` 归入 `small`；光度统计为 `shared / independent / none`。`--resume` 缺少 checkpoint 或报告、或旧报告计数不一致时会显式报错。

## 脚本

| 文件 | 作用 |
|---|---|
| `config.py` | Run3 协议、路径、四臂/8 jobs、参数量、证据权重、GPU1 与预算配置；支持 `DUAL_ROOT`/`DUAL_GPUS`/`DUAL_SLOTS` 等环境变量覆盖。 |
| `run_one.py <ARM> <DATASET> --gpu 1 [--resume]` | 启动单个任务，追加 `--evidence-weight 0.1`，将 `CUDA_VISIBLE_DEVICES` 钉到授权物理卡后 `exec` `models/train_CASA.py`，输出写任务 `train_log.txt`；`--resume` 缺 checkpoint 或未加 `--resume` 却已有 checkpoint 时显式报错。 |
| `validate.py` | 本地/远端 CPU 审计：8 job 矩阵、四臂参数与 MCCD-GP 62,851、CLI、无旧文件、折叠≤2e-4、no-op 守卫、D3 identity 初始化/传播门初值、AdamW 四组与权重衰减、loss 组合一致性、替换层非零梯度（含 `anchor_log_radius`、投影尺度与证据校准参数）；更细的对称/数值/单元性质由 `models/test_CASA.py` 覆盖。 |
| `prepare.py [--fold-device cpu]` | 预检入口：runtime 指纹（若 runtime 已 staged 则保留 bootstrap 写入的 `runtime_manifest.json` 不覆盖；若无 staged runtime，本地 fallback 会复制 `models/` 与本目录脚本并写与 bootstrap 同 schema 的 `protocol/base_commit/files/count` 完整 SHA-256 清单）、validate、两个模型测试、四臂一步 smoke（guide+evidence）、折叠检查、显存预算并写 readiness/scheduling。 |
| `pipeline.py [--dry-run] [--resume]` | GPU1 训练队列；要求 readiness 通过；优先 ALL；SLOTS/显存预算并行；写 `pipeline_status.json` 与任务 `placement.json`；SIGTERM 清理；`--resume` 只给已有 `last.pth` 的任务追加 `--resume`。 |
| `bootstrap.py` | 在用户确认后打包 `models/` + 本目录为 runtime bundle，写逐文件 SHA-256 清单并上传；远端已有 readiness 时拒绝覆盖冻结 runtime。 |
| `environment.sh` | 激活服务器 `casacd` 环境并设置 PYTHONPATH/LD_LIBRARY_PATH，清除调用方传入的 `CUDA_VISIBLE_DEVICES`。 |
| `environment_probe.py` | 写 `environment.json`（Python/torch/CUDA/GPU 名称和驱动）。 |
| `collect_results.py` | 下载 8 组结果、运行 compare、更新 xlsx 与 Run3 TXT 快照；可跳过各步。 |
| `compare.py` | 读取本地完整 TEST RESULTS/result.json，生成四臂对比与配对差（Run3 文案）。 |

## 本地验证命令（不会上传服务器）

```powershell
python models/test_CASA.py
python models/test_data_pipeline.py
python train_scripts/CASA-DualStream/Run3/validate.py
$env:DUAL_ROOT = (Join-Path $PWD 'outputs/CASA-DualStream/Run3')
python train_scripts/CASA-DualStream/Run3/prepare.py --fold-device cpu
```

`prepare.py` 在本地 CPU 上会写 `outputs/CASA-DualStream/Run3/` 下的 runtime 指纹与预检报告（本地可设 `DUAL_ROOT` 覆盖默认远程路径；`DUAL_SOURCE_MODELS` 可覆盖自动回退的 `models/` 源目录）。服务器正式流程先用 `bootstrap.py` 打包并上传（`runtime_manifest.json` 记录 `models/` 与本目录所有文件完整 SHA-256），再在 `runtime/` 内执行 `prepare.py --fold-device cuda`；已有 readiness 的 frozen runtime 不能直接覆盖，需先归档旧预检产物并在 `.codex/STATE.md` 记录原因。预检结果见 `readiness.json` 与 `outputs/CASA-DualStream/Run3/`。

## 服务器路径（已执行）

- 输出根：`/home/yqwang/outputs/CASA-CD/CASA-DualStream/Run3`
- 冻结 runtime：`/home/yqwang/outputs/CASA-CD/CASA-DualStream/Run3/runtime`
- checkpoint：`/share_datasets/yqwang/checkpoints/CASA-CD/CASA-DualStream/Run3/<ARM>/<DATASET>`
- 数据：`/share_datasets/CD/{LEVIR-CD-256,SYSU-CD-256}`
- 预训练：`/home/yqwang/projects/CASA-CD/pretrained_weight/mobilenet_v2-b0353104.pth`

## 当前状态

Run3 代码、脚本、预检与 8 组训练均完成并归档：2026-12-19 22:50:38 在 GPU1 以三槽启动，2026-12-20 09:45:41 全部完成（10h55m；`failed=[]`），8 个任务均各含一个完整 `TEST RESULTS` 块；服务器/本地产物分别在 `/home/yqwang/outputs/CASA-CD/CASA-DualStream/Run3/` 与 `outputs/CASA-DualStream/Run3/`。正式指标以 `docs/temporary/CASA-DualStream/Run3/models_and_metrics_CASA-DualStream_Run3.txt`、`docs/experiment_metrics.xlsx` 和根 `README.md` 的 Run3 结果节为准；GFLOPs 实测报告在 `outputs/CASA-DualStream/Run3/analysis/flops/run3_deploy_flops.json`。Run2 的 8 组结果与归档仍保存在 `docs/temporary/CASA-DualStream/Run2/`、`docs/experiment_metrics.xlsx` 和根 `README.md`，作为历史结果保留。
