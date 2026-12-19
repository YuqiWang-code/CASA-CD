# CASA-STRAC / Run1 审核修复与生产协议预检报告

- 审核对象：commit `8eb8c34`（首轮重构 + 首轮预检）；审核文件 `docs/temporary/CASA-STRAC_Run1_源码与模型设计审核意见.md`。
- 本轮结论：审核提出的 §4.1–§4.11 已在代码里落实，模型与统计口径重新通过本地审计和服务器生产协议预检；**20 条正式训练仍未启动**，需要用户另行批准。
- 运行环境：RSML-3，2×RTX 5090 32 GB（预检全程只用 GPU0；GPU0 上同时有他人 15.5 GiB 任务，GPU1 已满），torch 2.14.0+cu132 / CUDA 13.2 / driver 595.80，conda `casacd`。

## 1. 代码修复对照

| 审核条目 | 修复 |
|---|---|
| §4.1 structure/manifest | `GuideContext` 补 `mode="guide"`、`geometry="none"`；`STRACContext.geometry="euclidean"`；`axis_report()` 统一 `kv_tokens=544`、`prototypes_per_cell=2`、`positions_per_cell=[16,64]`、`grid_sizes=[16,4]`，删除语义错误的 `tokens_per_cell`；`reliability_prior` 区分 `fixed_checkerboard` / `area_bce_change_guide` / `not_used`；`validate.py` 新增**真实 CLI 五臂**集成检查（manifest/arch/evaluation/resume） |
| §4.2 preflight≈production | `prepare.py` 用生产构造器与 `context_seed`、`make_optimizer`、完整 40000 步学习率曲线（20 步只截断执行、不截断调度）、`training_losses`、`workers=1`、真实 batch-32 与全量 val；readiness 逐项校验 20 个 preflight；`pipeline.py` 校验协议/哈希/`train_script` 并按 checkpoint 决定 `--resume`；`run_one.py` 拒绝覆盖已有日志或权重 |
| §4.3 gradients | `validate.py` 改用 `BCEWithLogits`；primary-only 与 guide-only 分开反传；逐模块 grad/update-ratio；FIXED 的 guide 主任务梯度 0.00e+00、FULL/PLAIN 3.78e-03（分配路径可达）；no-op 改为逐投影扰动 |
| §4.4 diagnostics | 默认 `collect_diag=False`；`begin/note/finish_diagnostics` 累积 GPU 标量、窗口结束一次性取回；`prototype_stats` 同时报告两原型熵/参与率/分离度；单测证明诊断开启前后 logits 逐位相同 |
| §4.5 deployment/benchmark | `verify_deployment` 报告四尺度 maxdiff、一级 XOR、`predict` vs `forward`、二次折叠幂等；预检对**训练后**模型折叠并记录翻转像素 margin；`benchmark.py` 改训练权重、显式 TF32、mean/p50/p95/FPS、allocated+reserved、SDPA 后端、解析 MAC 与 profiler 盲区 |
| §4.6 branch_probe | 变体按臂可选（`no_U_direct/no_T0/no_R/only_U/only_detail/no_C/no_sem_condition/local_only/global_only/swap_kv_direction/fixed_assignment/uniform_assignment`）；方向交换改按 batch `chunk(2)`，避免 B>1 串样本；补 BF1@1/2、1–16 px 组件/像素召回、背景 FP、逐图 TP/FP/FN；`--limit` 精确截断 |
| §4.7 token_probe | 删除 softmax 恒等式类指标，改报两原型 entropy/participation/separation/degenerate + GT 质量差（GT 仅诊断） |
| §4.8 discrimination | 钩子采集 `U/T0/R/C/fused/mix/logits`；按 change/far-bg/tiny（cv2 8 连通 1–16 px，无 cv2 时退化为 cell 代理）/boundary-bg/texture-bg/FP/TN 报 AUC 与 AP，并注明 2 px 分辨率限制 |
| §4.9 baseline_probe | 逐图 TP/FP/FN 配对，bootstrap 内重算 pooled F1；只比较同数据集同种子；macro F1 另列并说明空图规则；单位统一为百分点 |
| §4.10 comparator | `config.py` 改 `LIMITS`/`EDGE_GATE` 逐种子逐库阈值；`compare.py` 逐种子判定、边界门、小目标门、终局门；TEST 只取最后一个完整区块、六指标与参数同块解析；`test_compare.py` 6 个 fixture（均值过但单 seed 失败、边界失败、小目标失败、缺 run、缺 TEST 区块）全部不误判 |
| §4.11 constraints/docs | `chunk_windows` 1–64、guide 形状、`SubpixelSemanticRefine` 固定 32/16；PROTOCOL 修正 U 通道、32² 全局 token、K 压缩后 LN、两处平均的语义、`predict` 的 change 两级 guide、`P_fuse` 固定种子 0x5F0/0x5F1；`models/README.md` 同步 |

## 2. 本地验证

- `models/test_strac.py`：40 项通过（pytest 与无 pytest 的 `STRAC_TEST_RUNNER=1` 路径一致）。
- `train_scripts/CASA-STRAC/Run1/validate.py`：9 项全过（矩阵/CLI/参数/公平性/真实 CLI/预测/竞争门/梯度/no-op），五臂 2 步 CLI 产物参数精确、resume 可重入、折叠 5.96e−08。
- `train_scripts/CASA-STRAC/Run1/test_compare.py`：6 个判定 fixture 全过。
- 四个诊断工具均以 `--synthetic --dry-run` 在本机跑通：token / branch / discrimination / baseline（含同 seed 配对与跨 seed 跳过逻辑）。

## 3. 服务器生产协议预检（GPU0）

- `bootstrap.py` 重新冻结 35 个文件（`models/**` + Run1 脚本），逐文件 SHA-256 存 `runtime_manifest.json`；`validate.py` 在 runtime 内复跑通过。
- `prepare.py --fold-device cuda:0 --preflight-device cuda:0`：20 项（5 臂 × 2 seed × 2 库），每项真实 batch-32 20 步 + 全量 val + 训练后四尺度折叠；`readiness.json` 20/20 通过、`preflight_skipped=false`。
- 实测（每步 / allocated 峰值 / nvidia-smi 进程 / 全量 val；同一时刻 GPU0 有他人 15.5 GiB 任务，步时被拖慢）：

| 臂 | SYSU 步时 | SYSU 峰值 | SYSU 进程 | SYSU val | LEVIR 步时 | LEVIR 峰值 | LEVIR val |
|---|---|---|---|---|---|---|---|
| LEGACY | 0.50 s | 9.8 GiB | 10.7 GiB | 25.5 s | 0.29 s | 9.5 GiB | 6.6 s |
| REFINE | 0.35 s | 11.3 GiB | 12.4 GiB | 25.1 s | 0.34 s | 11.1 GiB | 6.8 s |
| STRAC_FIXED | 0.47 s | 12.6 GiB | 13.8 GiB | 24.9 s | 0.45 s | 12.6 GiB | 6.5 s |
| STRAC_PLAIN | 0.62 s | 12.6 GiB | 13.7 GiB | 25.1 s | 0.39 s | 12.5 GiB | 6.2 s |
| STRAC_FULL | 0.41 s | 12.7 GiB | 13.8 GiB | 23.7 s | 0.41 s | 12.7 GiB | 6.2 s |

- 训练后折叠：四尺度 maxdiff 2.38e−07–3.87e−07；个别任务有 0–2 个像素在 0.5 判决上翻转，翻转像素的 `|p−0.5|` 均 ≤2e−4（容差内数值并列，不是折叠误差），逐项记录在 `analysis/preflight/*.json` 的 `fold.xor_margin`。
- 20 步训练的 val F1（0.07–0.28）只说明管线能跑通，不构成任何选模证据，也没有用于任何门限。
- `scheduling.json` 记录实测 peak/reserved/process 与步时；GPU0 预算 31,583 MiB、每卡 2 槽。注意：两个 STRAC 进程约 27.6 GiB，只有在 GPU 空闲时才可能同卡并行；有外部任务时调度器按剩余显存排队。

## 4. 过程中修掉的问题

1. 首轮预检要求 trained-fold 的 XOR 严格为 0，实测在 2.4e−07 容差下仍有 1–2 个边界像素翻转 → 改为"翻转像素必须位于 0.5 边界 2e−4 以内"，并记录 `xor_pixels`/`xor_margin`。
2. `prepare.py` 增加了 `--only`/`--skip-audit`，只重跑失败项并复用其余 18 项产物，避免每次改动都重跑 20 项。
3. 诊断工具初版有 `image[:, 6:]`（应为 `[:, 3:]`）、bool 取反、`ComponentRecall` 期望 2D mask、`[B,Gh,Gw]` 与 GT 网格错位等问题，均已修正并在 synthetic 上复跑通过。

## 5. 仍未做

- 20 条正式训练（等用户批准）；训练期间按 §5.3 在 epoch 1/5/10/20/40 与 best/last 采样轻量诊断。
- 训练后才能做的对照（SSR/attention/guide/rep/终局门）与小目标/边界保护门。
- `analysis/preflight/*.json`、`readiness.json`、`scheduling.json` 已在 `outputs/CASA-STRAC/Run1/`（不入库）。
