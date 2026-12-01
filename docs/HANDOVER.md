# CASA-CD 交接文档

> 更新于 2026-12-01，对应 Run13 停训后的状态（`origin/main` 已同步；HEAD 以 `git log -1` 为准）。
> Run13（HRA-LSD）已跑完 14/16 项并停训，pre-Run14 诊断已完成；下一轮（Run14）方案尚未给出。
> 更细的流水账在 `.codex/STATE.md`，对外叙述在 `README.md`；本文只讲「东西在哪、是干什么的、现在是什么状态、怎么用」。

---

## 0. 一页速览

- **做什么**：普通 RGB、全监督的遥感二值变化检测，四个库（LEVIR / SYSU / WHU / CDD），目标 SYSU 84 / LEVIR 92 / WHU 95 / CDD 98（项目目标，非同协议 SOTA）。
- **当前代码口径**：`models/` 是 **CASA-MinorGoal / Run13** 的最简树（协议 `casa_minor_run13_lsd_v1`）：共享 MobileNetV2（native 五级）→ 竞争式 TAR（`cg`）→ 重参数化 DCR（`reparam`）→ 128² FineRefine；HRA-LSD 只用 `guide`（CTRL）和 `lsd`（E_LOW/E_FULL/H_FULL）两种模块。旧的双曲检索 `hyperbolic/matched/difference/manifold`、旧 `rel`、Run10 的 HRA 三轴实现都已经删除（git 历史里仍有）。
- **当前训练状态**：Run13 完成 14/16（SYSU 8 项、LEVIR 6 项），缺 `H_FULL-2334/LEVIR`、`H_FULL-2335/LEVIR`；用户于 12-01 停训。
- **当前结论边界**：Run13 的四臂在 val 上没有过任何预登记门（功能门、关系项门、几何门），TEST 只作描述；pre-Run14 诊断进一步显示当前读出的 HRA 与原 FineRefine 细节通路都**没有可测的任务贡献**，E↔H 同权重互换不改变预测。
- **当前最好成绩**（同协议口径，TEST，两 seed 均值）：Run11 `CTRL` SYSU **82.611**、LEVIR **90.974**；Run12 `CTRL` SYSU 82.601；Run13 `CTRL` SYSU 81.361、LEVIR 91.026（低于 Run11/Run12 的 CTRL）。
- **入库范围**：源码、说明、指标表、源码快照进 git；数据集、权重、日志、`outputs/` 不进。

---

## 1. 根目录逐项

| 路径 | 作用 |
|---|---|
| `README.md` | 对外主文档：任务定义、四库协议、各轮结论、`docs/experiment_metrics.xlsx` 的读法。**「当前主线」一节跟着最新轮次改。** |
| `AGENTS.md` | 工作约定（项目规则）。改模型前先确认当前轮次、不覆盖在跑的源码、数据/权重/`outputs/` 不提交等。新接手先读这份。 |
| `models/` | 当前代码树（见 §2）。训练、测试、推理的唯一来源。 |
| `models_v1/` | 早期（CASA / CASA-TViM 时代）的代码树，只作历史参考，不再训练。 |
| `train_scripts/` | 逐轮实验套件（见 §3）。**每一轮的 `pipeline.py` 就是那一轮的调度器**，不是全局服务。 |
| `tools/` | 通用分析工具（见 §4）：下载日志、写指标表、源码快照、Run13 诊断套件、双曲仿真修正版。 |
| `docs/` | 文档、指标表、PPT、快照、文献（见 §6）。交接文档在 `docs/HANDOVER.md`。 |
| `outputs/` | **不进 git**：本地日志镜像、分析产物、图片、远程命令脚本（见 §5）。 |
| `.codex/` | 项目工具与上下文：SSH 连接、状态查询、服务器说明、逐轮流水账（见 §7.1）。 |
| `.vscode/sftp.json` | **服务器凭据（host/port/user/password），已在 `.gitignore` 里，永不提交。** |
| `.tmp/`、`.deps/`、`.agent-teams/`、`.dsh-matlab-runner/` | 本地临时物，全部被忽略。 |
| `.gitattributes` / `.gitignore` | 行尾归一（LF）与忽略规则（`*.pth`、`outputs/`、`.vscode/`、`.tmp/` 等）。 |
| `README_MoE.md` | MoE 探索线的独立说明（`train_scripts/CASA-MoE/`），与当前主线无关。 |

---

## 2. `models/` —— 当前代码树（Run13 最简版）

```
models/
  train_CASA.py            训练/验证/测试入口（唯一 main）
  requirements.txt         依赖（torch、openpyxl…；服务器用 conda env casacd）
  README.md                本树口径、开关表、参数速查表
  SOURCES.md               每个文件的来源与演进
  operating_point.py       阈值/工作点选择（val 校准）
  dataset/
    dataset.py             CD 数据集：A/B/label 读取、同步裁剪翻转旋转、时相交换
    casa_transforms.py     光度增强（默认关闭）
  model/
    casa_net.py            CASANet：编码器 → TAR → DCR → 头；FineRefine（128² 主输出）；switch_to_deploy
    mobilenet_v2.py        主干（ImageNet 预训练，native 五级 16/24/32/96/320）
    str_tar.py             TAR：RepLocalBlock、MultiScaleTAR、ChangeGateTARStage(cg)
    str_dcr.py             DCR 由粗到细解码（reparam / plain 两种融合），四级输出
    str_reparam.py         可折叠重参数块（1×1/3×3 分支折叠成单卷积）
    edge_supervision.py    Sobel 边缘图 + 边缘头（Run13 不启用，保留接口）
    metric_tool.py         F1/IoU/Kappa/OA + 8 连通组件召回（ComponentRecall）
    layers/
      __init__.py
      hra_lsd.py           HRA-LSD：DiffGuide、HRALocalDecomposition（质心/Log/平行移动 + 语义门）、HRALSDContext
      lorentz_ops.py       NCHW 的 lift/centroid/avg3/log_map/pt_origin_space 与 spatial_change_split；旧距离算子只留档
  test_hra_lsd.py           HRA-LSD 单测（19 项，含 __main__ 运行器）
```

**当前开关**（`train_CASA.py --help` 为准）：
`--module guide|lsd`、`--tar-variant cg`、`--decoder-variant reparam`、
`--lsd-geometry euclidean|lorentz`、`--lsd-dim 8|16`、`--lsd-detail/--no-lsd-detail`、
`--ds-weights 1,.5,.25,.125`、`--guide-weight 0.1`、`--selection-split val|test`、`--per-image-metrics`。

**参数（Run13 口径，train/deploy）**：`CTRL` 2,072,276 / 2,025,667；`E_LOW/E_FULL/H_FULL` 2,075,860 / 2,029,251（+3,584）。

**结构要点**：`FineRefine` 拆成 `head_in`（fuse→BN→SiLU）与 `head_out`（DW3×3→BN→SiLU→1×1）；HRA 的 `γ·ΔF` 在两者之间回写，所以更新会先经过空间卷积与非线性再进线性头，不再退化成 logits 残差。`switch_to_deploy` 折叠 TAR/DCR、保留 FineRefine 的两个 BN（128² 有死通道，折 BN 会放大成 4.8e-2 概率差），guide 参数保留但不执行。

---

## 3. `train_scripts/` —— 逐轮实验套件

```
train_scripts/
  CASA-Pyramid/     Run1 … Run16   （早期「双曲 H / 差分检索 / DCR」路线）
  CASA-MinorGoal/   Run1 … Run13   （当前路线：SPP → 差分 KV → 边缘 → 流形 → cd2 → 换骨干 → HRA → HRA-Rel → HRA-R2 → HRA-LSD）
  CASA/             Run6, Run7     （更早的 CASA 主线）
  CASA-MoE/         Run1 … Run3    （MoE 探索，独立线）
  CASA-STRAC/                      （STRAC 对照线）
```

一个轮次目录里固定是这些文件（以 `train_scripts/CASA-MinorGoal/Run13/` 为例）：

| 文件 | 职责 |
|---|---|
| `config.py` | **单一事实来源**：协议名、臂定义、seed、数据集顺序、步数、bs、显存预留、门限（`GATES`/`GEOMETRY_GATE`/`FINAL_GATE`/`SMALL_OBJECT_GATE`）、`model_options(arm)` 拼的 CLI |
| `PROTOCOL.md` | 人读的协议：本轮的假设、臂、门限、预登记判据、已知设计取舍 |
| `validate.py` | 静态审计：矩阵形状、CLI 开关、模型构造、折叠一致性、γ=0 恒等、梯度可达性 |
| `prepare.py` | 上机前检查：单测 → `validate.py` → 8 臂 smoke（前向/折叠/参数计数）→ 写 `params.json`、`scheduling.json`、`readiness.json` |
| `bootstrap.py` | 把 `models/` + `train_scripts/.../RunN/` 打包上传到服务器 `runtime/`（**本机改动后必须重冻**） |
| `pipeline.py` | 调度器：读 `scheduling.json`，按显存预留把任务派到 GPU 槽，写 `pipeline_status.json`，支持 `--resume`；`--dry-run` 可在本地看计划 |
| `run_one.py` | 单个 (arm, dataset) 的实际启动：拼 `train_CASA.py` 命令行 |
| `collect_results.py` | 轮次级汇总（拉 TEST 区块 → 表格） |
| `compare.py` | 臂间对比 + 预登记裁决：Run13 起只用 val `result.json.best_selection_f1` 配对，TEST 仅描述 |
| `benchmark.py` | 延迟/显存基准（deploy 形态、bs1、p50/p95、GPU 型号、FLOPs） |
| `environment.sh` / `environment_probe.py` | 服务器环境激活与自检 |

Run12R 起，`compare.py` 支持读旧轮（`--previous-root`）复用已完成的 CTRL；Run13 为了四臂同 RNG 初始化，**不复用**旧 CTRL，16 项全部重训。

---

## 4. `tools/`

| 文件 | 用途 |
|---|---|
| `download_training_results.py` | `--tag --run` 递归下载服务器日志/JSON 到 `outputs/<tag>/<run>/` |
| `extract_metrics_to_excel.py` | 扫 `outputs/**/train_log.txt` 的**最后一个完整** TEST 区块 → 重建 `docs/experiment_metrics.xlsx`；run 正则已支持 `Run12R` 这类后缀 |
| `models_to_txt.py` | 生成「源码 + 指标」txt 快照 |
| `param_breakdown.py` / `benchmark_casa.py` | 参数量/FLOPs 分解、端到端延迟基准 |
| `CASA-MinorGoal/Run13_diagnostics/` | pre-Run14 诊断套件（`common/branch_probe/discrimination/geometry_probe/baseline_probe/figures/report/inventory/test_diagnostics` + 若干 `.sh`），只用 train/val |
| `simulation/` | 双曲几何仿真修正版：`s9a_fix.py`、`s8b_fix.py`、`s13_fix.py`、`finalize_fix.py`、`run_finalclosure.sh` |
| `tvim_*` / `vit_pretrain_audit.py` | CASA-TViM 时代的诊断与权重审计，现只读档 |
| `tests/` | 通用工具单测（`python -m unittest discover -s tools/tests`） |
| `archive/` | 按轮次命名的旧脚本，多半跑不通，只备查 |

---

## 5. `outputs/`（不进 git）

```
outputs/
  CASA-MinorGoal/Run1 … Run13/   本地日志镜像：<arm>/<dataset>/{train_log.txt, result.json, per_image_cm.npz…}
  CASA-MinorGoal/Run13_diagnostics/  pre-Run14 诊断的本地副本（summary.md、branch/discrimination/geometry/baseline/figures）
  CASA-MinorGoal/Run13_logs/      训练日志快照拉回目录
  CASA-Pyramid/, CASA/, CASA-MoE/ 同上，按 tag 分
  remote_cmds/                   远程脚本：launch_remote.py、push_file.py、pull_tree.py、run.py、*_probe.py…
  pptx/                           PPT 构建脚本 + 渲染 PNG
  tooling_archive/, tooling_migration/  旧工具归档
  tmp_*.py, *.log                历史临时脚本与日志（可忽略）
```

> `outputs/` 里的 `tmp_*`、`*_watch.log` 都是当轮次的一次性产物，接手时**不要**把它们当 API。

---

## 6. `docs/`

| 路径 | 作用 |
|---|---|
| `experiment_metrics.xlsx` | **正式指标总表**（sheet `metrics`，475 行）。一行 = 一个 (tag, run, arm, dataset, seed) 的正式 TEST。跨轮比较只看这里。**注意 Run13 只有 6 行入库（14 项已完成），Run10 仍有 6 行 `Run=None` 的残留，需要重生成。** |
| `CASA_总体模型结构.pptx` | 顶层结构图（历史遗留，仍写 MobileNetV2）。 |
| `HANDOVER.md` | 本文件：目录结构、当前状态、服务器/GitHub 用法、踩坑与未结事项。 |
| `temporary/` | 逐轮交付快照：`models_and_metrics_<tag>_<Run>/`、`run13_logs/`（压缩训练日志）、`run13_diagnostics/`（紧凑 CSV/JSON）、`CASA-MinorGoal_Run13_preRun14_diagnostics.md`（诊断报告全文）。 |
| `temporary/过去的想法/` | 更早的设计草稿与交接文本。 |
| `simulation/hyperbolic_v6/` | 双曲仿真的原始结果与 `final_addendum/`（2026-11-27 修正版结论、撤回清单）。 |
| `experiments/` | 按 tag 的实验记录（CASA-Pyramid / CASA-MoE），含曲线与阶段结论。 |
| `参考文献/` | 文献 PDF 与索引（体积大，未全部入库）。 |
| `RSML-3_服务器环境与变化检测数据统一说明.md` | 服务器环境与四库数据格式的长文说明。 |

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

**环境**：非登录 shell 里**没有** `python`（只有 `/usr/bin/python3`，无 torch）。任何远程 Python 都要先：

```bash
source /home/yqwang/outputs/CASA-CD/CASA-MinorGoal/Run13/runtime/train_scripts/CASA-MinorGoal/Run13/environment.sh
```

（内含 `conda activate casacd`、`PYTHONPATH=.../envs/mamba_base/...`、`LD_LIBRARY_PATH=...`。）

**GPU 约定**：两张 RTX 5090（各 32 GB）。**先 `nvidia-smi` 再决定**：GPU0/GPU1 都可能有他人的大任务（例如 2026-11-30 的 `sywang` ChangeGCC 占 GPU0 23.5 GB、`train_sdf.py` 占 GPU1 32 GB）。本项目按 `MINOR_GPUS`/`MINOR_SLOTS` 选卡与槽数；不要抢卡，也不要按 GPU 一刀切杀进程。

**已知损坏/绕行**：

- 2026-11-24 起 **sftp 子系统坏**。传文件用 `REMOTE_TARGET=<完整文件路径> python outputs/remote_cmds/push_file.py <本地文件>`；目标目录不存在会静默失败（先 `mkdir -p`）。取目录用 `REMOTE_DIR=<目录> python outputs/remote_cmds/pull_tree.py <本地目录>`。
- 目标路径**必须**用环境变量传——MSYS 会把命令行里的 `/home/...` 改写成 `C:/...`；`launch_remote.py` 的日志名同理，用相对 home 的路径。

### 7.2 GitHub

| 项 | 值 |
|---|---|
| remote | `https://github.com/YuqiWang-code/CASA-CD.git`（`origin`） |
| 分支 | `main`（无 PR 流程，直接提交推送） |
| 当前 HEAD | 以 `git log -1` 为准（写文档时为 `a8875c6`） |
| 凭据 | 必须显式指定 helper，否则弹 GUI 卡死：`GIT_TERMINAL_PROMPT=0 git -c credential.helper='!"/c/Program Files/Git/mingw64/bin/git-credential-manager.exe"' push` |
| 入库 | 源码、`README`/`AGENTS`、`docs/experiment_metrics.xlsx`、`docs/temporary/**` 快照 |
| 不入库 | `*.pth`/`*.pt`、`outputs/`、`.vscode/`、`.tmp/`、`__pycache__/`、数据集 |
| 提交粒度 | 一轮一提交（源码 + 指标表 + 快照 + 文档）；指标与源码同笔提交，便于回溯 |

> 工作树里 `docs/temporary/` 有若干旧文件被删除、`README_MoE.md` 等有未提交改动，属历史遗留；提交时只 `git add` 本轮文件，不要 `git add -A`。

---

## 8. 常用操作清单

```bash
# 1) 模型单测（Run13）
python models/test_hra_lsd.py                     # 19 项，含 __main__
python tools/CASA-MinorGoal/Run13_diagnostics/test_diagnostics.py   # 15 项，诊断套件

# 2) 重冻 runtime（改了 models/ 就必须做；先删远端 readiness.json）
python train_scripts/CASA-MinorGoal/Run13/bootstrap.py

# 3) 上机前体检（单测 + validate + 8 臂 smoke + 折叠 + 写 scheduling.json）
python outputs/remote_cmds/launch_remote.py "cd /home/yqwang/outputs/CASA-CD/CASA-MinorGoal/Run13/runtime/train_scripts/CASA-MinorGoal/Run13 && source environment.sh && python prepare.py --fold-device cuda" run13_prepare.log

# 4) 起队列 / 续跑（GPU 由 MINOR_GPUS 决定；槽数由 MINOR_SLOTS）
python outputs/remote_cmds/launch_remote.py "cd .../Run13 && source environment.sh && MINOR_GPUS=1 MINOR_SLOTS=2 python pipeline.py --resume" run13_queue.log

# 5) 收结果 → 指标表 → 快照
python tools/download_training_results.py --tag CASA-MinorGoal --run Run13
python tools/extract_metrics_to_excel.py
python tools/models_to_txt.py --tag CASA-MinorGoal --run Run13 --out docs/temporary/models_and_metrics_CASA-MinorGoal_Run13.txt
python train_scripts/CASA-MinorGoal/Run13/compare.py --root outputs/CASA-MinorGoal/Run13

# 6) pre-Run14 诊断（只读 train/val；脚本在 tools/CASA-MinorGoal/Run13_diagnostics）
python outputs/remote_cmds/launch_remote.py "cd .../analysis/pre_run14/scripts && source .../environment.sh && CUDA_VISIBLE_DEVICES=1 python report.py --output-dir .../analysis/pre_run14" diag_report.log
```

---

## 9. 踩过的坑（按被坑次数排序）

1. **改了 `models/` 没重冻 runtime** → 远端跑的还是旧代码。改完必须 `bootstrap.py`；`readiness.json` 存在时它会拒跑，先删。
2. **MSYS 改写以 `/` 开头的参数** → `/tmp/x` 变 `C:\Users\...`。日志名给相对名，远程目标用 `REMOTE_TARGET`/`REMOTE_DIR`。
3. **双零初始化**（Run13）：`FineRefine.out` 与 HRA `γ` 都零初始化 → 第 0 步 HRA 分支没有任务梯度，主通路先学、γ 随后打开。这是设计，不要手工开 γ 代替真实训练路径；检查梯度要看 5–20 步。
4. **折叠检查必须把两个门都打开**：prepare 折叠前要 `gamma.fill_(0.5)` 且给 `fine.out` 非零初始化，否则 HRA 写回被零初始化完全遮住，折叠差恒为 0。
5. **`pkill` 模式匹配到自己的 shell** → 用 `pgrep -f 'pipeline[.]py'`、`'[.]sh'` 这种带方括号的写法；`pkill -f run_sysu_best.sh` 会把执行命令的 ssh 自身杀掉。
6. **`scheduling.json` 是 runtime 冻出来的** → 改 reservation/槽数后必须删 `readiness.json` → 重冻 → 重新 `prepare.py`。
7. **组件指标不要把概率当 bool**：`ComponentRecall.update` 旧写法 `astype(bool)` 会把 0.3 当正样本，导致 tiny 召回 100%、背景 FP 100%；现在统一 `prob > 0.5`（`FastComponentRecall` 也做了防御）。
8. **BatchNorm 折叠不是"随便折"**：128² 有死通道（`running_var` 到 1e-45），折 BN 会把 FP32 舍入放大成 4.8e-2 概率差。`FineRefine` 因此保留两个 BN。
9. **`python -m unittest` 对 script 风格测试会报 NO TESTS RAN** → 直接 `python <file>.py`；Run13 的文件都带 `__main__`。
10. **PowerShell `Set-Content -Encoding utf8` 写 BOM / CRLF** → 远端 `source environment.sh` 报 `conda.sh\r`；打包前去掉 BOM、CRLF→LF（`bootstrap.py` 已做 `.sh` 归一）。
11. **`python -m pytest` 在服务器 casacd 里不存在** → prepare 的 `unit_tests()` 先试 pytest，`No module named pytest` 时回退直接跑文件。

---

## 10. 未结事项（接手后的第一件事）

1. **Run13 缺两项**：`H_FULL-2334/LEVIR`、`H_FULL-2335/LEVIR` 无 checkpoint；若需要 LEVIR 的几何对比，要补训（两 seed，约 7 h/条，按当时 GPU 情况）。其余 14 项 TEST 已齐。
2. **指标表与快照回填**：`docs/experiment_metrics.xlsx` 只有 Run13 的 6 行（14 项已完成），还有 6 行 `Run=None` 残留；需重跑 `extract_metrics_to_excel.py` 并核对（`models_to_txt.py` 的 Run13 快照也未出）。
3. **Run13 结论未写进根 README**：目前根 README 的 Run13 小节停在起跑前，需要按「门限全未过 + 诊断结论」重写。
4. **Run14 未定**：诊断报告（`docs/temporary/CASA-MinorGoal_Run13_preRun14_diagnostics.md`）只给数据约束——先把共同底座的细节读出做到 val 有正贡献，再评估任何局部差分/几何模块；不要在这套读出上继续扩窗口/通道/几何算子；小目标需要单独的对象级评价与训练信号。具体结构由用户审阅后给出。
5. **WHU/CDD 未扩展**：Run13 只做了 SYSU/LEVIR；四库同口径需要再 8–16 项训练。
6. **诊断未覆盖 SYSU last / LEVIR**：已跑的是 SYSU best（四臂×两 seed）+ baseline；报告第 1 节已注明，不要把 SYSU best 的结论外推到 LEVIR 或 last 权重。
7. **confidence 先验（Run10 遗留）**：`--support confidence` 在 `p=0.5` 处梯度为零 + `clamp_min` 截断 → 实际是常数先验；Run13 已不用，但历史 Run10 的 R_COMPACT/R_LEAN 读数要按此解释。
