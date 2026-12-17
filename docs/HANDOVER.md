# CASA-CD 交接文档

> 更新于 2026-12-17，对应当前主线回退到 CASA-MinorGoal / Run7、CurvedTriOp Run1 停训后的状态。
> `models/` 当前是提交 `0752b0f` 的 46 文件 Run7 树（42 个代码文件与 Run7 TXT 快照逐文件一致）；远端 `origin/main` 以 `git log -1` 为准。
> 更细的流水账在 `.codex/STATE.md`，对外叙述在 `README.md`；本文只讲「东西在哪、是干什么的、现在是什么状态、怎么用」。

---

## 0. 一页速览

- **做什么**：普通 RGB、全监督的遥感二值变化检测，四个库（LEVIR / SYSU / WHU / CDD），目标 SYSU 84 / LEVIR 92 / WHU 95 / CDD 97.5（项目研究目标，非同协议 SOTA）。
- **当前代码口径**：`models/` 是 **CASA-MinorGoal / Run7** 的 46 文件树（协议 `casa_minor_run7_manifold_pooling_v1`）：共享 MobileNetV2 四尺度特征（24/32/96/320 通道，64²/32²/16²/8²）→ 四级 TAR（`cg` = `ChangeGateTARStage`）→ `manifold` 上下文（完整 Q 5,440 位置 + 224 个类条件 KV 原型，Lorentz 打分）→ DCR（`reparam`）→ 1×1 预测头；128² 细节头是可选项。Run7 的 `TAR_HRA` 臂使用 `--prototype-pooling lorentz`；**默认仍是 `euclidean`**（单因子实测 lorentz 低 0.387 pp）。
- **当前训练状态**：CurvedTriOp / Run1 已按用户决定于 2026-12-17 16:35 停训；服务器上本项目已无训练、调度或 watcher 进程（仅保留日志与权重，未动他人进程）。`models/` 已从 `b462694` 回退到 `0752b0f`（Run7）。
- **当前结论边界**：Run7 的 SYSU 三条增益均过预登记门（TAR_ONLY +0.603、HRA_ONLY +1.141、TAR_HRA +1.625 pp），但两模块不可加；LEVIR 三条均在噪声内。TAR 消融 Run1/Run2 均 **fail**，TAR 重新定性为「不劣化 + 边界更稳」，不能写成 F1 精度来源。CurvedTriOp Run1 只完成 ALL/SYSU 一个臂（test F1 0.827691），缺配对对照，真实数据增量未验证。
- **当前最好成绩**（Run7 同协议口径，val 选模、TEST τ=0.5）：四臂正式对照中 `TAR_HRA` SYSU **83.016** / LEVIR **90.713**；池化补跑 `POOL_EUCLID` SYSU 83.212（仅 SYSU 单项补跑，不能当主线配置）。更早的 Run11 `CTRL` SYSU 82.611 / LEVIR 90.974 与 Run7 不同协议，只作历史参考。
- **入库范围**：源码、说明、指标表、源码快照进 git；数据集、权重、日志、`outputs/` 不进。

---

## 1. 根目录逐项

| 路径 | 作用 |
|---|---|
| `README.md` | 对外主文档：任务定义、四库协议、Run7 主线、TAR 消融、STRAC、Pyramid 历史与已知限制。 |
| `AGENTS.md` | 工作约定（项目规则）。改模型前先确认当前轮次、不覆盖在跑的源码、数据/权重/`outputs/` 不提交等。新接手先读这份。 |
| `models/` | 当前主线代码树（见 §2）。训练、测试、推理的唯一来源。 |
| `models_RepH/` | RepH 独立探索线：`Code/`（Run7 树 + LRepOpt/LRepExpand 等变体）、`Simulation/`（v2–v9 仿真）、`docs/`（设计与结论）、README。与 `models/` 分离，不直接混用。 |
| `models_v1/` | 早期（CASA / CASA-TViM 时代）代码树，只作历史参考。 |
| `train_scripts/` | 逐轮实验套件（见 §3）。每一轮的 `pipeline.py` 只是那一轮的调度器，不是全局服务。 |
| `tools/` | 通用分析工具（见 §4）：下载日志、写指标表、源码快照、诊断套件、仿真与测试。 |
| `docs/` | 文档、指标表、PPT、快照、文献（见 §6）。交接文档在 `docs/HANDOVER.md`。 |
| `outputs/` | **不进 git**：本地日志镜像、分析产物、图片、远程命令脚本（见 §5）。 |
| `.codex/` | 项目工具与上下文：SSH 连接、状态查询、服务器说明、逐轮流水账（见 §7.1）。 |
| `.vscode/sftp.json` | **服务器凭据（host/port/user/password），已在 `.gitignore` 里，永不提交。** |
| `.tmp/`、`.deps/`、`.agent-teams/`、`.dsh-matlab-runner/` | 本地临时物，全部被忽略。 |
| `.gitattributes` / `.gitignore` | 行尾归一（LF）与忽略规则（`*.pth`、`outputs/`、`.vscode/`、`.tmp/` 等）。 |
| `README_MoE.md` | MoE 探索线的独立说明（`train_scripts/CASA-MoE/`），与当前主线无关。 |

---

## 2. `models/` —— 当前代码树（Run7，46 文件）

```
models/
  train_CASA.py            训练/验证/测试入口（唯一 main）
  operating_point.py       阈值/工作点选择（val 校准）
  profile_CASA.py          显存与吞吐测量
  README.md                本树口径、开关表、参数速查表、文件说明
  SOURCES.md               每个文件的来源与演进
  HYPERBOLIC_DESIGN.md     双曲检索设计说明
  requirements.txt         依赖（torch、openpyxl 等；服务器用 conda env casacd）
  check_run3_switches.py / check_per_image_metrics.py   在线检查脚本
  analyze_hyperbolic.py / analyze_arm_diagnostics.py / analyze_geometry_degeneracy.py
  analyze_selectivity_ablation.py / analyze_evidence_postproc.py   分析脚本
  dataset/
    dataset.py             CD 数据集：A/B/label 读取、同步裁剪翻转旋转、时相交换
    casa_transforms.py     光度增强（默认关闭）
  model/
    casa_net.py            CASANet：编码器 → TAR → 上下文/检索 → DCR → 头；switch_to_deploy
    mobilenet_v2.py        主干（ImageNet 预训练，四尺度 24/32/96/320）
    str_tar.py             TemporalRep1x1、DifferenceTemporal1x1、RepSPPBlock、ChangeGateTARStage(cg)、MultiScaleTAR
    str_dcr.py             DCR 由粗到细解码（reparam / plain / none），四级输出
    str_reparam.py         可折叠重参数块（1×1/3×3 分支折叠成单卷积）
    edge_supervision.py    Sobel 边缘图 + 边缘头
    metric_tool.py         F1/IoU/Kappa/OA + 8 连通组件召回（ComponentRecall）
    layers/
      __init__.py
      pyramid_context.py       共享检索实现：池化、先验、尺度偏置、局部高通、诊断
      hyperbolic_context.py    Lorentz 检索与门控写回
      difference_context.py    差分 KV 上下文
      euclidean_context.py     欧氏检索（含 Run5 `qkv` 遗留）
      manifold_context.py      独立 support 头、level 通路与流形聚合
      lorentz_ops.py           提升、距离、指数/对数映射与原型池化算子
      class_pooling.py         一阶类池化
  test_*.py (15 个)       模型/数据/几何/变体单测（直接运行，含 `__main__`）
```

**当前开关**（以 `python models/train_CASA.py --help` 为准）：
- TAR：`--tar-variant reparam|plain|diff|spp|spp1|cg`（默认 `reparam`；Run7 主线用 `cg`，`cg` 在 TAR 消融 Run2 fail 后仍保留 `ChangeGateTARStage`）。
- 上下文：`--module none|hyperbolic|matched|difference|manifold|qkv`（Run7 主线用 `manifold`）。
- 池化/聚合：`--prototype-pooling {euclidean,lorentz}`（默认 `euclidean`）；`--aggregate {lorentz,euclidean}`（默认 `lorentz`）。
- 其他：`--support {mass,cell,pixel,none}`、`--kv-hierarchy {flat,nested}`、`--freeze-tau`、`--edge-weight`、`--edge-dilate`、`--edge-detach {none,retrieval}`（默认 `retrieval`）、`--context-heads {1,2,4}`。
- 解码/头：`--decoder-variant reparam|plain|none`、`--detail-head`、`--detail-target {area,nearest-exact}`、`--guide-weight`、`--retrieval-weight`、`--interior-positive-weight`。
- 训练/评测：`--selection-split {val,test}`、`--per-image-metrics`、`--resume`。

**结构要点**：
- 检索保留**完整 Q（5,440 个位置）**，只压缩 KV 为 **224 个类条件原型**（flat 为 8/4/4/4；nested 为 8/4/2/1 = 170 KV）；`Q=L(W_qk X/√d)`，`K=L(W_qk P/√d)`，`V=W_v P`（V 留欧氏空间）。打分 `−d²/(2τ²)+log(support)+scale_bias−log(M)`，读出 `U=W_out[gate·(AV−mean_hw(AV))]`，残差 `T'_s=T_s+γ_s·U_s+local_s`。`γ` 零初始化，推理时模块与 CTRL 等价。
- `cg` 的差分支先做 7×7 局部均值模长归一化，再 `1×1[d⁺,d⁻]`，`σ` 门调制内容、差分以单位权重相加，无 `β` 标量。
- 四个数据集共用同一套 128² 细节头（开启后新增约 2.7k 参数）；部署折叠 `max|Δlogit| ≤ 5.96e-8`（CPU）/ `1.19e-7`（GPU），二值差 0（见 `models/README.md`）。
- Run8 的 CD²-TAR、Run9 换骨干、Run10 双曲层次原型、Run13 HRA-LSD、STRAC 与 CurvedTriOp 实现都已不在当前树中，只在 `train_scripts/`、`docs/` 和 git 历史留档。

**参数（训练 / 部署，M）**：
| module | tar | decoder | train / deploy |
|---|---|---|---:|
| none | reparam | reparam | 2.047125 / 1.935810 |
| none | cg | reparam | 2.093461 / 2.043842 |
| manifold | diff | reparam | 1.961771 / 1.923424 |
| manifold | cg | reparam | 2.111283 / 2.061664 |

`--prototype-pooling`、`--aggregate`、`--support`、`--kv-hierarchy` 是纯几何/统计选择，不改参数。

**Run7 四臂结果**（协议 `casa_minor_run7_manifold_pooling_v1`，seed 2334，val 选模，TEST τ=0.5）：

| arm | module | TAR | 池化 | SYSU F1 | Δ | LEVIR F1 | Δ | 训练 / 部署参数（M） |
|---|---|---|---|---|---:|---:|---:|---:|---|
| `CTRL` | none | reparam | euclid | 81.392 | — | 90.885 | — | 2.0471 / 1.9358 |
| `TAR_ONLY` | none | cg | euclid | 81.995 | +0.603 | 91.095 | +0.209 | 2.0935 / 2.0438 |
| `HRA_ONLY` | manifold | diff | lorentz | 82.533 | +1.141 | 90.851 | −0.035 | 1.9618 / 1.9234 |
| `TAR_HRA` | manifold | cg | lorentz | **83.016** | **+1.625** | 90.713 | −0.172 | 2.1113 / 2.0617 |

池化轴补跑（固定 `manifold + cg + lorentz`，只切 `--prototype-pooling`，SYSU seed 2334）：`POOL_EUCLID` 83.212 vs `POOL_LORENTZ` 82.824（−0.387，参数逐位相同）。

**测试**：`models/test_*.py` 共 15 个文件（`test_CASA.py`、`test_run7_modules.py`、`test_minor_goal.py`、`test_context_geometry.py`、`test_direct_geometry.py`、`test_data_pipeline.py` 等），直接 `python models/test_<name>.py` 运行；2026-12-17 回退后本地复核全部通过。`check_run3_switches.py`、`check_per_image_metrics.py` 为在线检查脚本。

---

## 3. `train_scripts/` —— 逐轮实验套件

```
train_scripts/
  CASA-MinorGoal/      Run1 … Run13（当前主线 Run7；Run8–Run13 为已归档实验，含 Run12R）
  CASA-Pyramid/        Run1 … Run16（早期双曲 H / 差分检索 / DCR 路线）
  CASA-TAR-Ablation/   Run1, Run2（TAR 消融；fail；Run2 的 SymCGStage 只在归档与 git）
  CASA-CurvedTriOp/    Run1（CurvedRepV9 接入线；2026-12-17 停训并回退 models/，归档）
  CASA-STRAC/          Run1（STRAC 对照线；2026-12-02 停训，归档）
  CASA-RepH/           Run2 … Run8（RepH 独立探索线，配 models_RepH/）
  CASA-LRepOpt/        LRepOpt 实验套件
  CASA-LRepExpand/     LRepExpand 实验套件
  CASA/                Run6, Run7（更早主线）
  CASA-MoE/            Run1 … Run3（MoE 探索，独立线）
```

一个标准轮次目录的文件（以 `train_scripts/CASA-MinorGoal/Run7/` 为例）：

| 文件 | 职责 |
|---|---|
| `config.py` | **单一事实来源**：协议名、臂定义、seed、数据集顺序、步数、bs、显存预留、门限、`model_options(arm)` 拼的 CLI |
| `PROTOCOL.md` / `README.md` | 人读的协议与本轮说明（注意：Run7 的 `README.md` 标题/正文仍是 Run5 的 edge-supervision 文本，属历史复制残留；实际协议以 `config.py` 为准） |
| `validate.py` | 静态审计：矩阵形状、CLI 开关、模型构造、折叠一致性、γ=0 恒等、梯度可达性 |
| `prepare.py` | 上机前检查：单测 → `validate.py` → smoke（前向/折叠/参数计数）→ 写 `params.json`、`scheduling.json`、`readiness.json` |
| `bootstrap.py` | 把 `models/` + 本轮 `train_scripts/.../RunN/` 打包上传到服务器 `runtime/`（本机改动后必须重冻；远端已有 `readiness.json` 时会拒跑） |
| `pipeline.py` | 调度器：读 `scheduling.json`，按显存预留把任务派到 GPU 槽，写 `pipeline_status.json`，支持 `--resume`、`--dry-run` |
| `run_one.py` | 单个 (arm, dataset) 的实际启动：拼 `train_CASA.py` 命令行 |
| `collect_results.py` | 轮次级汇总（拉 TEST 区块 → 表格） |
| `compare.py` | 臂间对比 + 预登记裁决（Run7 起用 val `result.json.best_selection_f1` 配对，TEST 仅描述） |
| `benchmark.py` | 延迟/显存基准（deploy 形态、bs1、p50/p95、GPU 型号、FLOPs） |
| `environment.sh` / `environment_probe.py` | 服务器环境激活与自检 |

**归档线状态**：
- **TAR 消融**：Run1/Run2 均 fail；`models/` 的 TAR 已回退到 Run1 的 `ChangeGateTARStage`（`c96db41`），`SymCGStage` 只在 `train_scripts/CASA-TAR-Ablation/Run2/`、Run2 快照与 git `034c985` 中。
- **STRAC**：2026-12-02 停训；模型需从 git `392f2db` 取回，`train_scripts/CASA-STRAC/Run1/` 不能对当前 `models/` 直接运行。
- **CurvedTriOp**：2026-12-17 停训；模型实现需从 git `b462694` 取回，`train_scripts/CASA-CurvedTriOp/Run1/` 不能对当前 `models/` 直接运行。

---

## 4. `tools/`

| 文件 | 用途 |
|---|---|
| `download_training_results.py` | `--tag --run` 递归下载服务器日志/JSON 到 `outputs/<tag>/<run>/` |
| `extract_metrics_to_excel.py` | 扫 `outputs/**/train_log.txt` 的**最后一个完整** TEST 区块 → 重建 `docs/experiment_metrics.xlsx`；run 正则已支持 `Run12R` 这类后缀 |
| `models_to_txt.py` | 生成「源码 + 指标」txt 快照 |
| `param_breakdown.py` / `benchmark_casa.py` | 参数量/FLOPs 分解、端到端延迟基准 |
| `analyze_context_modules.py` / `export_training_records.py` | 上下文诊断与训练记录导出 |
| `CASA-MinorGoal/Run13_diagnostics/` | pre-Run14 诊断套件（`common/branch_probe/discrimination/geometry_probe/baseline_probe/figures/report/inventory/test_diagnostics` + 若干 `.sh`），只用 train/val |
| `CASA-STRAC/Run1/` | STRAC 对照线归档工具 |
| `simulation/` | 双曲几何仿真修正版：`s9a_fix.py`、`s8b_fix.py`、`s13_fix.py`、`finalize_fix.py`、`run_finalclosure.sh` |
| `tvim_*` / `vit_pretrain_audit.py` | CASA-TViM 时代的诊断与权重审计，现只读档 |
| `tests/` | 通用工具单测（`python -m unittest discover -s tools/tests`） |
| `archive/` | 按轮次命名的旧脚本，多半跑不通，只备查 |

---

## 5. `outputs/`（不进 git）

```
outputs/
  CASA-MinorGoal/Run1 … Run13/   本地日志镜像：<arm>/<dataset>/{train_log.txt, result.json, per_image_cm.npz…}
                                   Run7 还含 analysis/、comparison.json、comparison.md、runtime/ 等
  CASA-MinorGoal/Run13_diagnostics/  pre-Run14 诊断的本地副本
  CASA-MinorGoal/Run13_logs/      训练日志快照拉回目录
  CASA-CurvedTriOp/Run1/          停训轮的本地副本（远程完整日志/权重在服务器，见快照与 STATE）
  CASA-TAR-Ablation/、CASA-STRAC/、CASA-Pyramid/、CASA-RepH/、CASA-LRepOpt/、CASA-LRepExpand/、CASA-MoE/ …
  remote_cmds/                    远程脚本：launch_remote.py、push_file.py、pull_tree.py、run.py、*_probe.py…
  pptx/                           PPT 构建脚本 + 渲染 PNG
  tooling_archive/, tooling_migration/  旧工具归档
  tmp_*.py, *.log                 历史临时脚本与日志（可忽略）
```

> `outputs/` 里的 `tmp_*`、`*_watch.log` 都是当轮次的一次性产物，接手时**不要**把它们当 API。

---

## 6. `docs/`

| 路径 | 作用 |
|---|---|
| `experiment_metrics.xlsx` | **正式指标总表**（sheet `metrics`，当前 540 行数据 × 14 列）。一行 = 一个 (tag, run, arm, dataset, seed) 的正式 TEST。跨轮比较只看同轮配对。**当前有 6 行 `Run=None` 残留，且未收录 CurvedTriOp Run1（单臂未完成，无配对结论）；需要时用 `extract_metrics_to_excel.py` 重建并核对。** |
| `CASA_总体模型结构.pptx` | 顶层结构图（历史遗留，仍写 MobileNetV2）。 |
| `HANDOVER.md` | 本文件：目录结构、当前状态、服务器/GitHub 用法、踩坑与未结事项。 |
| `temporary/` | 逐轮交付快照：Run7 快照（42 个代码文件 + 指标 + 结构图，与当前 `models/` 一致）、`models_and_metrics_CASA-CurvedTriOp_Run1/`（目前仅结构 pptx，工作树未跟踪）、`models_and_metrics_CASA-TAR-Ablation_Run2.txt` / `CASA-TAR-Ablation_Run2/`、`CASA-STRAC_Run1_results/`、`CASA-STRAC_Run1_training_logs/`、`RepH/`（v3–v9 设计/结论与汇总）、`run12r_logs/`、`run13_logs/`、`run13_diagnostics/` 等。 |
| `temporary/过去的想法/` | 更早的设计草稿与交接文本（工作树中多为未跟踪文件；不要顺手提交）。 |
| `simulation/hyperbolic_v6/` | 双曲仿真的原始结果与 `final_addendum/`（2026-11-27 修正版结论、撤回清单）。 |
| `experiments/` | 按 tag 的实验记录（CASA-Pyramid / CASA-MoE 等），含曲线与阶段结论。 |
| `参考文献/` | 文献 PDF 与索引（体积大，未全部入库）。 |
| `20261202汇报整理/` | 汇报材料。 |
| `RSML-3_服务器环境与变化检测数据统一说明.md` | 服务器环境与四库数据格式的长文说明。 |

RepH 线的设计/结论/指标在 `models_RepH/docs/`（`temporary/RepH/RepH_v3…v9`、`RepH_v7/v8/v9` 结论文档、`metrics_CASA-LRepOpt.xlsx`）。其中 v9 仿真 README 在 `models_RepH/Simulation/CurvedRepV9/README.md`，2026-12-17 已补记「接入主线 → 停训 → 回退」状态。

---

## 7. 服务器与 GitHub

### 7.1 服务器（RSML-3）

| 用途 | 路径 |
|---|---|
| 项目根 | `/home/yqwang/projects/CASA-CD` |
| 数据集 | `/share_datasets/CD/<dataset>/{A,B,label,list}/`（LEVIR/SYSU/WHU/CDD 的 `*-CD-256`） |
| 运行输出 | `/home/yqwang/outputs/CASA-CD/<tag>/<Run>/<arm>/<dataset>/` |
| checkpoint | `/share_datasets/yqwang/checkpoints/CASA-CD/<tag>/<Run>/` |
| 预训练权重 | `/home/yqwang/projects/CASA-CD/pretrained_weight/mobilenet_v2-b0353104.pth` |
| 冻结 runtime | `/home/yqwang/outputs/CASA-CD/<tag>/<Run>/runtime/`（`bootstrap.py` 上传，训练实际跑这份） |

**连接**：`python .codex/ssh.py "<命令>" [超时]`。凭据只从 `.vscode/sftp.json` 读（**不提交、不要贴进文档/日志**）。

**环境**：非登录 shell 里**没有** `python`（只有 `/usr/bin/python3`，无 torch）。任何远程 Python 都要先激活当轮 runtime 的环境，例如 Run7：

```bash
source /home/yqwang/outputs/CASA-CD/CASA-MinorGoal/Run7/runtime/train_scripts/CASA-MinorGoal/Run7/environment.sh
```

（内含 `conda activate casacd`、`PYTHONPATH=.../envs/mamba_base/...`、`LD_LIBRARY_PATH=...`。）

**GPU 约定**：两张 RTX 5090（各 32 GB）。**先 `nvidia-smi` 再决定**；不要抢卡，也不要按 GPU 一刀切杀进程。2026-12-17 16:35 停训后本项目在服务器上没有进程，当时 GPU0 为 `bqwang`（PID 932165，约 31.3 GB）、GPU1 为 `sywang`（PID 3061191，约 8.1 GB），均为他人任务，勿动。CurvedTriOp 的日志/权重仍保留在 `/home/yqwang/outputs/CASA-CD/CASA-CurvedTriOp/Run1/`，只有 `ALL/SYSU-CD-256` 完成、`ALL/LEVIR-CD-256` 在 16:35 被停止并记入 `pipeline_status.json` 的 `stopped`。

**已知损坏/绕行**：
- 2026-11-24 起 **sftp 子系统坏**。传文件用 `REMOTE_TARGET=<完整文件路径> python outputs/remote_cmds/push_file.py <本地文件>`；目标目录不存在会静默失败（先 `mkdir -p`）。取目录用 `REMOTE_DIR=<目录> python outputs/remote_cmds/pull_tree.py <本地目录>`。
- 目标路径**必须**用环境变量传——MSYS 会把命令行里的 `/home/...` 改写成 `C:/...`；`launch_remote.py` 的日志名同理，用相对 home 的路径。
- 在 Windows/PowerShell 里生成远端 shell 脚本时**不要用带 BOM 的 UTF-8**（见 §9）。

### 7.2 GitHub

| 项 | 值 |
|---|---|
| remote | `https://github.com/YuqiWang-code/CASA-CD.git`（`origin`） |
| 分支 | `main`（无 PR 流程，直接提交推送） |
| 当前 HEAD | 以 `git log -1` 为准；本次回退/文档更新提交在 `b462694` 之后 |
| 凭据 | 必须显式指定 helper，否则弹 GUI 卡死：`GIT_TERMINAL_PROMPT=0 git -c credential.helper='!"/c/Program Files/Git/mingw64/bin/git-credential-manager.exe"' push origin main`（PowerShell 下先 `$env:GIT_TERMINAL_PROMPT='0'`） |
| 入库 | 源码、`README`/`AGENTS`、`docs/experiment_metrics.xlsx`、`docs/temporary/**` 快照、说明文档 |
| 不入库 | `*.pth`/`*.pt`、`outputs/`、`.vscode/`、`.tmp/`、`__pycache__/`、数据集 |
| 提交粒度 | 一次改动一笔提交（源码 + 指标表 + 快照 + 文档）；指标与源码同笔提交，便于回溯 |

> 工作树里长期存在未提交的历史改动：`README_MoE.md`、`docs/temporary/` 旧文件删除与 `过去的想法/` 未跟踪、`others/` 删除、部分老 `train_scripts` 的 `pipeline.py` 修改等。提交时只 `git add` 本次明确文件，**不要 `git add -A`**。

---

## 8. 常用操作清单

```bash
# 1) 模型单测（当前 Run7；直接运行，每个文件自带 __main__）
python models/test_run7_modules.py
python models/test_CASA.py
# 或逐个跑全部 test_*.py（2026-12-17 回退后复核通过）

# 2) 重冻 runtime（改了 models/ 就必须做；远端已有 readiness.json 时会被拒跑，先按要求清理）
python train_scripts/CASA-MinorGoal/Run7/bootstrap.py

# 3) 上机前体检（单测 + validate + smoke + 折叠 + 写 scheduling.json）
python outputs/remote_cmds/launch_remote.py "cd /home/yqwang/outputs/CASA-CD/CASA-MinorGoal/Run7/runtime/train_scripts/CASA-MinorGoal/Run7 && source environment.sh && python validate.py && python prepare.py --fold-device cuda" run7_prepare.log

# 4) 起队列 / 续跑（GPU 由 MINOR_GPUS 决定；槽数默认 2，由 MINOR_SLOTS）
python outputs/remote_cmds/launch_remote.py "cd /home/yqwang/outputs/CASA-CD/CASA-MinorGoal/Run7/runtime/train_scripts/CASA-MinorGoal/Run7 && source environment.sh && MINOR_GPUS=1 MINOR_SLOTS=2 python pipeline.py --resume" run7_queue.log

# 5) 收结果 → 指标表 → 快照
python tools/download_training_results.py --tag CASA-MinorGoal --run Run7
python tools/extract_metrics_to_excel.py
python tools/models_to_txt.py --tag CASA-MinorGoal --run Run7 --out docs/temporary/models_and_metrics_CASA-MinorGoal_Run7.txt
python train_scripts/CASA-MinorGoal/Run7/compare.py --root outputs/CASA-MinorGoal/Run7

# 6) 停本项目自己的进程（先核对 PID/PGID 与 cmd；不要动他人进程）
#    远程脚本用 ASCII / 无 BOM 写到本地文件，再 python .codex/ssh.py <file>。
ps -u yqwang -o pid,pgid,cmd | grep -E 'pipeline[.]py|train_CASA[.]py|watch_loop' | grep -v grep
kill -TERM <pipeline_pid>              # pipeline 捕获 SIGTERM 后写 pipeline_status.json: stopped
kill -TERM <watcher_pid> <sleep_pid>   # 如存在 watch_loop 及其 sleep 子进程
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
```

---

## 9. 踩过的坑

1. **改了 `models/` 没重冻 runtime** → 远端跑的还是旧代码。改完必须 `bootstrap.py`；远端 `readiness.json` 存在时它会拒跑，先按要求清理后再重冻/prepare。
2. **归档套件不能直接跑当前树**：`CASA-STRAC/Run1` 需 git `392f2db`、`CASA-CurvedTriOp/Run1` 需 git `b462694`、TAR Ablation Run2 的 `SymCGStage` 需 git `034c985`；当前 `models/` 是 Run7（`0752b0f`）。
3. **停止本项目进程**：优先向 `pipeline.py` 的 PID 发 `SIGTERM`（会捕获并写 `stopped`，保留状态）；`watch_loop.sh` 的 `sleep` 子进程需单独 kill；用 `pgrep -f 'pipeline[.]py'` 这类带方括号的写法，避免 `pkill -f` 误杀执行命令的 shell 或他人进程。**不要按 GPU 一刀切杀进程。**
4. **PowerShell `Set-Content -Encoding UTF8` 写 BOM / CRLF** → 远端 `/bin/sh` 首行命令可能变成 `﻿kill ...` 并因 `2>/dev/null` 静默失败；`source environment.sh` 也会报 `conda.sh\r`。远端脚本用 `-Encoding ASCII` 或去 BOM、CRLF→LF；写完先 `head -1` 检查。
5. **MSYS 改写以 `/` 开头的参数** → `/tmp/x` 变 `C:\Users\...`。远程目标用 `REMOTE_TARGET`/`REMOTE_DIR`，日志名给相对名。
6. **零初始化门控与折叠检查**：当前 `manifold` 的 `γ` 零初始化；Run13 的 HRA `γ` 与 `FineRefine.out` 双零初始化也是设计（第 0 步分支无任务梯度，主通路先学）。折叠检查若在历史 Run13 上做，必须打开两个门并给非零初始化，否则差值恒为 0；当前 `test_CASA.py` / `test_ablation_variants.py` 已覆盖。
7. **组件指标不要把概率当 bool**：`ComponentRecall.update` 旧写法 `astype(bool)` 会把 0.3 当正样本；现在统一 `prob > 0.5`（`FastComponentRecall` 也有防御）。
8. **BatchNorm 折叠不是「随便折」**：Run13 的 `FineRefine` 在 128² 有死通道（`running_var` 到 1e-45），折 BN 会把 FP32 舍入放大成 4.8e-2 概率差，因此保留两个 BN；当前 Run7 折叠检查以 `strict_fp32_fold_v1` 为准（容差 2e-4）。
9. **`python -m unittest` 对 script 风格测试会报 NO TESTS RAN** → 直接 `python <file>.py`；`models/test_*.py` 都带 `__main__`。
10. **`python -m pytest` 在服务器 casacd 里不存在** → 各轮 `prepare` 的 `unit_tests()` 先试 pytest，`No module named pytest` 时回退直接跑文件。
11. **Run7 的 README 是历史残留**：`train_scripts/CASA-MinorGoal/Run7/README.md` 标题/正文还是 Run5 的 edge-supervision 文本；Run7 实际协议/臂/门限只认 `config.py`（`PROTOCOL = "casa_minor_run7_manifold_pooling_v1"`）。
12. **`scheduling.json` 是 runtime 冻出来的** → 改 reservation/槽数后必须删 `readiness.json` → 重冻 → 重新 `prepare.py`。
13. **测试选模与口径**：`--selection-split test` 的结果必须写明「test 参与选模」；只有 val 选模才可称独立测试。正式指标只取完整 `TEST RESULTS` 区块，中断留下的 `.dup-*` 目录没有 TEST 块，不要手工补行。

---

## 10. 未结事项（接手后的第一件事）

1. **CurvedTriOp / Run1（已停训）**：只完成 `ALL/SYSU-CD-256`（test F1 0.827691，best epoch 10，部署折叠 4.17e−7、二值差 0），`ALL/LEVIR-CD-256` 停在约 26.2k/40,182 步，`NO_CURVED`/`NO_HRA`/`NO_BOTH` 6 项未启动；缺配对对照，**不能下真实数据增量结论**。服务器日志/权重保留；`train_scripts/CASA-CurvedTriOp/Run1/` 已归档。若恢复，需要从 git `b462694` 取回模型并重冻 runtime；若不恢复，后续可决定是否保留 `docs/temporary/models_and_metrics_CASA-CurvedTriOp_Run1/` 的单臂记录（当前只有结构 pptx，未跟踪）。
2. **RepH 独立线未定**：v8 Midpoint-TAR 只有单 seed 2333 的弱正信号（P1S：H-Rep 两库 +0.098/+0.133 pp），结论建议先补 seed 2334 再决定是否进 P1/P2；v9 `CurvedTriOp` 仿真结论仍在合成任务层，真实数据接入已经停训回退；v7 MCS-Rep 已 NO-GO。相关材料都在 `models_RepH/`。
3. **指标表与快照**：`docs/experiment_metrics.xlsx` 有 6 行 `Run=None` 残留且不含 CurvedTriOp Run1（单臂，非正式配对行）；`docs/temporary/models_and_metrics_CASA-CurvedTriOp_Run1/` 未跟踪且只有 PPT。需要时重跑 `extract_metrics_to_excel.py` 并核对，不要手工改单元格。
4. **根 README 与归档同步**：根 README 当前主线、TAR 消融、STRAC 均已同步；CurvedTriOp 停训只在 HANDOVER/STATE 与 `CurvedRepV9` README 记录，根 README 未单列该停训线，后续可按需补一节历史说明。
5. **WHU / CDD 未扩展**：当前 Run7 口径只做了 SYSU/LEVIR；四库同口径仍需补训。
6. **工作树历史遗留**：`docs/temporary/` 若干旧文件删除与 `过去的想法/` 未跟踪、`README_MoE.md` 修改、`others/` 删除等长期未提交，属于历史整理；不要混入本轮提交，是否需要专门整理由维护者决定。
7. **服务器当前空闲（本项目）**：启动下一轮前先确认 GPU 空闲；他人占用时排队等，不抢卡。
8. **下一轮改进**：用户计划在当前 Run7 树上继续做新改进。按 `AGENTS.md`，每个新臂必须同时给出训练/部署参数、部署折叠一致性（≤2e-4）、no-op 守卫、被替换层梯度非零，以及 test 侧 per-image TP/FP/FN；缺一项不算跑过。
