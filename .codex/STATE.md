## 2026-12-19 14:35 · CASA-DualStream / Run2 8/8 完成、指标归档与工作区整理

- 服务器训练（仅 GPU1，seed 2334，val 选模，`independent_test=true`，test 阈值 0.5）于 01:42:38 启动、12:25:52 全部完成，耗时约 10 小时 43 分钟；8/8 任务均有完整 `TEST RESULTS` 区块、`result.json` 与逐图 TP/FP/FN，`failed=[]`。部署折叠最大差 1.10e-6（≤2e-4），二值差 0；GPU0 当时由他人任务占用，未触碰，完成后 GPU1 空闲。
- 正式测试 F1（LEVIR/SYSU）：ALL 90.589/81.549，WO_ATTN 90.617/80.836，WO_MCCD 90.490/80.350，BASE 90.258/79.725；ALL−WO_ATTN = −0.029/+0.713 pp，ALL−WO_MCCD = +0.099/+1.199 pp，ALL−BASE = +0.331/+1.824 pp。结论：SYSU 上两模块组合相对单模块/编码器基线有正边际，LEVIR 四臂同水平不足以区分；单 seed 无方差/显著性，跨轮比较仅作参考。参数与 GFLOPs：ALL/WO_MCCD 训练 1.991181 M、部署 1.953537 M、部署 0.9535/0.9609 GFLOPs；WO_ATTN 1.987020/1.949441 M、0.9392 GFLOPs；BASE 1.953740/1.916161 M、0.8781 GFLOPs。完整六指标、配对差与结论见根 `README.md`、`models/README.md`、Run2 设计文档及 TXT 快照。
- 归档与提交：`docs/experiment_metrics.xlsx` 更新至 556 行（含 Run2 8 行与 FLOPs）；`docs/temporary/CASA-DualStream/Run2/models_and_metrics_CASA-DualStream_Run2.txt` 新建（14 个源码文件 + 556 行指标）；根 README、`models/README.md`、`train_scripts/CASA-DualStream/Run2/README.md`、Run2 设计文档同步；提交 `1f0e299` 已推送 GitHub。`AGENTS.md` 已更新到 Run2 最新主线；命令 `git add` 范围外的既有工作区无关删除/修改与未跟踪归档材料按用户要求另行提交并推送。

## 2026-12-18 22:15 · CASA-DualStream / Run1 8/8 完成、指标归档与结果说明

- 服务器检查：远端 8 个任务目录均有完整 `result.json`/`train_log.txt`；`pipeline_status.json` 仍显示旧 scheduler PID（已死），实际 `pgrep` 无本项目训练或调度进程；GPU1 空闲，GPU0 仅他人任务占用。未动任何他人进程。
- Run1 结果（seed 2334，val 选模，`independent_test=true`，test 阈值 0.5，8/8 完成）：
  - SYSU-CD-256 F1/R/P：FULL 80.174 (78.30/82.15，best ep 32)；WO_DUALSTREAM 82.161 (80.09/84.34，ep 7)；WO_DCR 75.832 (73.31/78.54，ep 33)；BASE 73.007 (68.15/78.61，ep 17)。
  - LEVIR-CD-256 F1/R/P：FULL 90.589 (89.83/91.36，ep 166)；WO_DUALSTREAM 90.525 (89.49/91.58，ep 148)；WO_DCR 89.400 (88.26/90.57，ep 162)；BASE 88.251 (86.49/90.09，ep 152)。
  - 配对差（SYSU/LEVIR，pp）：DCR at encoder +9.154/+2.274；DCR at DualStream +4.342/+1.189；DualStream at plain +2.825/+1.149；DualStream at DCR −1.987/+0.064。结论：DCR 为主要增益来源；DualStream 未显示与 DCR 叠加的独立有效贡献；本轮未达研究目标，且低于 Run7 参考（跨轮仅参考）。8 任务部署折叠 maxdiff ≤1.04e−6、二值差 0，train/deploy 参数与 README 表一致。
- 本地归档：`docs/experiment_metrics.xlsx` 已重建（548 行，含 8 行 CASA-DualStream）；`docs/temporary/CASA-DualStream/Run1/models_and_metrics_CASA-DualStream_Run1.txt` 已生成（14 个模型文件 + 548 行指标）；根 `README.md` 增补 Run1 结果/配对差/结论，`models/README.md` 与设计文档路径同步到实际快照，`collect_results.py` 快照输出改为上述路径；`outputs/CASA-DualStream/Run1/comparison.{md,json}` 已重建。
- 提交范围：仅纳入 `README.md`、`models/README.md`、设计文档、TXT 快照、指标表、`train_scripts/CASA-DualStream/Run1/{README.md,collect_results.py}`、`.codex/STATE.md` 并推送 GitHub；不带无关脏改动。

## 2026-12-18 18:55 · CASA-DualStream / Run1 剩余 3 任务改为 GPU0/GPU1 并行起跑

- 用户要求将其余 3 个待跑任务 `BASE/SYSU-CD-256`、`FULL/LEVIR-CD-256`、`BASE/LEVIR-CD-256` 立即全部上服务器启动，利用 GPU0/GPU1 当前显存余量。当时 GPU0 仅用 166 MiB、GPU1 由 `WO_DCR/SYSU-CD-256` 占用 12.2 GiB。
- 为避免原单槽 scheduler 在 `WO_DCR/SYSU` 结束后重复拉起这些任务，仅对 scheduler `pipeline.py`（PID `4012787`）发送 `SIGKILL`，未向活动训练进程发送信号；活动子进程 `WO_DCR/SYSU-CD-256`（PID `2849126`）保持运行。原状态备份为 `pipeline_status.before_parallel_20261218.json`，旧 `placement.json` 备份为各目录下 `placement.oom_20261218.json`；未修改任何源码或冻结 runtime。
- 使用 runtime `run_one.py` 并行启动：`FULL/LEVIR-CD-256`（GPU0，PID `3658438`，实测 13334 MiB）、`BASE/SYSU-CD-256`（GPU0，PID `3658440`，7516 MiB）、`BASE/LEVIR-CD-256`（GPU1，PID `3658441`，7516 MiB）；加上仍在 GPU1 的 `WO_DCR/SYSU-CD-256`（PID `2849126`，12206 MiB）。启动后 GPU0 使用 21029/32607 MiB（free 11074，util 95%），GPU1 使用 19751/32607 MiB（free 12361，util 71%）；3 个新任务日志均出现训练 step 输出。
- `pipeline_status.json` 已更新为 `running`、active 为上述 4 个 PID 对应任务、completed 仍为 4 个已完成任务、`failed=[]`，无剩余 pending 任务；旧 scheduler 已停止，无自动队列。待办：监控这 4 个 PID/输出，完成后 `collect_results.py`/`compare.py` 并更新根 README、指标表与 TXT 快照。

## 2026-12-18 12:18 · CASA-DualStream / Run1 夜间部分任务 OOM，已单槽 resume 剩余 6 任务

- 2026-12-18 12:12 检查 `outputs/CASA-CD/CASA-DualStream/Run1/pipeline_status.json`：`completed` 为 `WO_DUALSTREAM/LEVIR-CD-256`（test F1 0.905249，val 选模，`independent_test=true`，best epoch 148）与 `WO_DCR/LEVIR-CD-256`（test F1 0.893999，best epoch 162）；其余 6 个任务失败，均为夜间 GPU1 被其他用户任务占用导致 `torch.OutOfMemoryError`（非代码/数据问题）。失败日志已保留为各任务目录下 `train_log.oom_20261218.txt`，旧 `pipeline.log` 复制为 `pipeline.oom_20261218.log`；未停止或改动任何他人进程。
- 按用户“需要。继续”授权，使用 `pipeline.py --resume` 恢复未完成任务；启动时用环境变量 `DUAL_SLOTS=1` 将 GPU1 改为单槽串行，避免与他人任务并发争抢显存（未修改冻结 runtime 源码）。启动命令在 `runtime/train_scripts/CASA-DualStream/Run1` 下执行，pipeline PID `4012787`，启动时间 2026-12-18 12:16:59；当前 `status=running`，`slots_per_gpu=1`，`completed` 保留上述 2 任务，`active={"4012790": "FULL/SYSU-CD-256"}`，`failed=[]`，GPU1 已用约 13.3 GiB。失败任务无 `last.pth`，run_one 会按 `--resume` 逻辑重新写入其训练日志并继续排队。
- 待办：监控 `pipeline_status.json`；剩余 6 任务跑完后执行 `collect_results.py`/`compare.py`，按约定更新根 `README.md`、指标表与 TXT 快照。

## 2026-12-17 19:48 · CASA-DualStream / Run1 干净实现、预检通过并启动服务器 GPU1 队列

- 用户要求：把 `models/` 清理成只保留 CASA-DualStream 的干净简洁版本（删除旧 Run7/STRAC 代码与无用开关），补测试并在本地/服务器预检，之后在服务器 GPU1 启动 4 臂 × 2 数据集（SYSU-CD-256、LEVIR-CD-256）共 8 个任务，更新根 README 并推送 GitHub。
- 代码与提交：`8269647`（`Clean models to CASA-DualStream Run1 with training scripts`）；`models/` 现仅保留 DualStream 模型、训练/测试与数据脚本。协议 `casa_dualstream_run1_v1`，`--module {dualstream,encoder}`、`--decoder {dcr,plain}`、`--selection-split` 默认 `val`。四臂 train/deploy 参数（M）：FULL 2.004731/1.967152、WO_DUALSTREAM 1.953740/1.916161、WO_DCR 1.923184/1.923184、BASE 1.872193/1.872193。
- 文档：新增 `docs/temporary/CASA-DualStream_Run1_models改造设计.md`（§13 记录最终实现与四臂）；重写 `models/README.md`、`models/SOURCES.md`；根 `README.md` 已增加当前主线与四臂表，原 Run7 小节改为上一轮历史基线。
- 本地预检：`models/test_CASA.py`、`models/test_data_pipeline.py` 均 PASS；四臂 deploy fold maxdiff ≤2.98e−7、binary=0；训练器 synthetic 1-step 冒烟通过并生成 `TEST RESULTS`/`per_image_cm.npz`/`deploy_check.json`。
- 服务器：runtime 已由 `bootstrap.py` 打包到 `/home/yqwang/outputs/CASA-CD/CASA-DualStream/Run1/runtime`（28 文件 SHA-256 清单，base commit `8269647`）；远端 `prepare.py --fold-device cpu` 通过（validate、双测试、四臂 smoke、fold maxdiff ≤2.38e−7、binary=0，写入 readiness）。
- 启动：pipeline PID `2108766`（脚本目录 `/home/yqwang/outputs/CASA-CD/CASA-DualStream/Run1/runtime/train_scripts/CASA-DualStream/Run1`，日志 `.../pipeline.log`，状态 `.../pipeline_status.json`，协议 `casa_dualstream_run1_v1`，8 个任务：SYSU 四臂后 LEVIR 四臂，GPU1）。启动时 GPU1 被他人任务占用（约 25.2 GiB/32.6 GiB，剩余显存不足以容纳最小 10000 MiB 预留）；pipeline 处于 running 排队状态，待显存释放后自动开跑；active={}、completed=[]、failed=[]。未动任何他人进程。
- 待办：监控 `pipeline_status.json`；跑完后在 `outputs/CASA-DualStream/Run1/` 下执行 `collect_results.py`/`compare.py` 并按约定更新根 README、指标表与 TXT 快照；本地临时预检目录与纳入提交前的无关工作区改动需保持不动。

## 2026-12-17 16:35 · CurvedTriOp Run1 停训、models/ 回退 Run7 与服务器清理

- 用户决定：停掉服务器上本项目进程（不动他人），`models/` 回退到 CASA-MinorGoal / Run7（`0752b0f`，46 文件），CurvedTriOp 该轮停训归档。
- 停训：`kill -TERM 1877721`（pipeline）与 `kill -TERM 515627`（Run2 watcher 残留的 sleep 子进程）；pipeline 捕获中断后写入 `pipeline_status.json`：status=stopped、completed=`ALL/SYSU-CD-256`、stopped=`ALL/LEVIR-CD-256`、active={}、failed=[]（updated 2026-12-17 16:35:00）。watcher 主进程 2105513/2105511 已退出；服务器 yqwang 下无本项目 pipeline/train/watch 进程；GPU 上仅剩他人任务 bqwang 932165（31282 MiB）与 sywang 3061191（8144 MiB），未动他人进程。日志与权重保留。
- 已完成 `ALL/SYSU-CD-256`：服务器 `ALL/SYSU-CD-256/result.json`：test F1 0.827691（best epoch 10，val 选模，`independent_test=true`），train/deploy 参数 2.244530/2.194399 M，部署折叠 maxdiff 4.17e−7、二值差 0；calibrated（threshold 0.32）test F1 0.829127；`ALL/LEVIR-CD-256` 停止于约 26.2k/40,182 步（未出 TEST）；其余 6 个任务未启动。
- 代码：`git checkout 0752b0f -- models` 后工作树与提交 `0752b0f` 逐文件一致（`git diff 0752b0f -- models` 为空）；本地 `models/test_*.py` 全部直接运行通过；curved 文件已删除。
- 文档：更新 `docs/HANDOVER.md`（2026-12-17 版）、`models_RepH/Simulation/CurvedRepV9/README.md`（接入/停训/回退状态）与 `models_RepH/README.md` v9 条目；随后只提交 models 回退与上述文档并 push。

## 2026-12-17 11:25 · CASA-CurvedTriOp / Run1 起跑（GPU1，8 任务；ALL-first 单并发 + 后续两槽）

- 用户要求：按 `train_scripts/CASA-MinorGoal/Run7/` 写法在 `train_scripts/CASA-CurvedTriOp/Run1/` 起 2 库 × 4 臂（ALL：四尺度并行 CurvedTriOp + 共享 RepLocalBlock + manifold HRA；NO_CURVED：cg + HRA；NO_HRA：cg_curved_all 无 HRA；NO_BOTH：cg 无 HRA），仅 GPU1，连续跑完并维护 GPU 占用数据。
- 模型/脚本（提交见本轮）：`models/model/layers/curved_tar.py`（T/S/H 三支、逐组曲率 log_s、部署折叠线性混合，几何前向仍执行）、`models/calibrate_curved.py`（train-split Q95 逐 stage/group 初始化 s_g）、`models/probe_curved_d0.py`（D0 几何线性探针）、`models/test_curved_tar.py`（21 项全过）；`cg_curved_all` 每尺度单一 `raw_gate_fuse` 同时混合 pre/delta（避免 NO_HRA 死门参数）。参数（M，训练/部署）：ALL 2.244530/2.194399、NO_CURVED 2.111283/2.061664、NO_HRA 2.226708/2.176577、NO_BOTH 2.093461/2.043842。`--curv-branches` 默认 TSH；D0 probe 与校准 split 均为 train。
- 预检：`validate.py` 四臂折叠 maxdiff 2.68e−07–8.35e−07、二值翻转 0、no-op 守卫、四臂梯度均过；远端 prepare 全过（runtime 46 py，单测 21 pass，scales SYSU/LEVIR 1024 对校准，fold ALL/NO_CURVED/NO_HRA/NO_BOTH ≤5.96e−07，readiness passed）。
- 首次启动（11:18）ALL 两任务 15500 MiB 同时上 GPU1 → ALL/LEVIR 在前向 OOM（`torch.OutOfMemoryError`，进程占用约 15.3–16.0 GiB；GPU1 32607 MiB）。保留现场并归档至 `/home/yqwang/outputs/CASA-CD/CASA-CurvedTriOp/_failed_oom_20261217/`（pipeline.log/status/readiness、outputs_ALL、checkpoints_ALL）；实测 batch 32×256² 训练峰值 PyTorch reserved：ALL 15760、NO_CURVED 12198、NO_HRA 12870、NO_BOTH 9244 MiB（另约 0.6 GiB CUDA context）。因此将 reservations 改为 ALL 17000 / NO_CURVED 13500 / NO_HRA 14000 / NO_BOTH 10500（2×ALL 无法同卡，故 ALL-first barrier 阶段单任务顺序跑；ALL 跑完后剩余 6 任务每卡两并发），删除远端 readiness/scales/partial 输出后重新 bootstrap/prepare（冻结 runtime 变更原因=修正 OOM 预留；`source_manifest.calibration_split` 同步改 train）。
- 重新启动（11:23，pipeline PID 1877721）：ALL/SYSU-CD-256 运行中（GPU1 16438 MiB used，reserved=17000 MiB），ALL/LEVIR 排在 ALL/SYSU 之后；`pipeline_status.json` 记录 completed/active/failed、variant_reserved、gpu_budget 31583 MiB。预计 ALL 两任务顺序完成后其余 6 任务两两并行。
- 待办：监控 `pipeline_status.json`；完成后 `collect_results.py` → `compare.py`（协议 `casa_curved_triop_run1_v1`、ALL-first、预注册 contrasts），按项目规则更新根 README/指标表/TXT 快照。

## 2026-12-17 00:45 · RepH v9 曲率可学三分支探索性仿真完成并更新设计文档（未动 Code，未用服务器）

- 用户要求重设计 v9（三分支各自表达不同范畴、真正使用双曲/流形特性与学习曲率、可学习且能提升、可检验曲率作用等）。在 `models_RepH/Simulation/CurvedRepV9/` 新建仿真：`hyperbolic.py`（lift 含逐组可学 `scales`、midpoint_half、feature_change、transport_feature、boosted_spatial、holonomy_terms/action、exp_map、local_norm）、`operators.py`（`CurvedTriOp` T/S/H 与 `folded_weights`、`OldV9Op`、`EuclideanOp`）、`decision.py`（`HypPlaneHead`/`HypProtoHead`）、`tasks.py`（合成几何任务 T/S/H/Hcomm/J/J2/Jorth）、`bench.py`、`suite_runner.py`、`analyze_results.py`、`make_figures.py`、`verify_rep.py`、`verify_fold.py`；共 8 个 sweep（350 runs 结果 JSON，另 24 runs 历史 tune 已删）与图 4 张。
- 结果：最终推荐 `full_cyclic_uniform + HypPlaneHead`（主套件 J/J2 AUC .9737/.9518；final 组合 .9809/.9575），首备选 HypProto；旧 v9 折叠式 .8208/.7911（learn .8930/.8619），euc .9196/.9018；异质曲率 learn .9671/.9523 vs fixed .9285/.9168 vs oracle .9709/.9501；roles 中 T/S/H 各自任务最好；commutator H 弱（.5389/.6937）；attention uniform 优于 hyp/euc；验证 holo action FP32 3.58e-7、cyclic product FP32 5.96e-7/FP64 1.33e-15、fold final_uniform FP32 2.38e-7、梯度全非零（97+ 项检查失败 0）。
- 文档：覆盖更新 `models_RepH/docs/temporary/RepH/RepH_v9_双曲闭路平行移动与结构重参数化.md`（§0 结论、§2 几何、§3 T/S/H、§4 流形头、§5 仿真全表、§6 推荐架构、§7 Code 接入清单/风险：仿真中折叠仅合并通道线性混合，非线性几何特征仍需计算，不声称零开销卷积折叠；未验证真实检测收益）；更新 `models_RepH/README.md` v9 条目；仿真 README 已写。未改 `models_RepH/Code/`、`train_scripts/`、服务器或训练任务。

## 2026-12-16 20:10 · RepH v8 P1S 缩小探索完成（种子 2333，5 臂 × 2 库，GPU1）

- 提交前的冻结 runtime：`runtime/v8-midtar-7f9c626956c8`（提交 `904b917`，100 文件，清单 sha `284dae56…`），仅用 GPU1 两槽；`pipeline.py --stage P1S` 17:22 → 20:00 完成 10/10、0 失败。产物在 `Run8/outputs/P1S/` 与 `Run8/checkpoints/P1S/`，汇总 `Run8/outputs/P1S/p1s_summary.csv`（本地 `outputs/CASA-RepH/Run8/analysis/p1s/`）。
- val probe F1（LEVIR / SYSU，best epoch）：`cg` 0.907567 / 0.817832；`cg_mid_e_rep` 0.909328（Δ +0.176 pp）/ 0.812138（−0.569）；`cg_mid_h_plain` 0.906765（−0.080）/ 0.814466（−0.337）；`cg_mid_h_rep` 0.908548（+0.098）/ 0.819165（+0.133）；`cg_mid_o_rep` 0.907088（−0.048）/ 0.815183（−0.265）。10/10 部署检查通过（maxdiff ≤1.31e-6、logit ≤9.54e-6、二值翻转 0），`cudnn_tf32=false`、`matmul_tf32=false`；`selection_split=val`，`test_evaluated=false`。
- 全量 val 诊断（H-Rep 相对 CG）：LEVIR 净 FP +8,280（增多）、净 FN −11,941（减少），增益来自 boundary_inner 漏检回收、代价为 boundary_outer 误检增加（−14,217）；SYSU 净 FP −761,197（减少）、净 FN +402,240（增多），增益来自 background/boundary_outer 误检压低、代价为 interior/boundary_inner/small 漏检增加。两库误差桶方向相反，不是一致的目标错误桶改善。
- 判断：H-Rep 是唯一两库相对 CG 均为正且两库均优于 H-Plain/H-O-Rep 的臂，`rep` 在 H 族两库都为正；但增益仅约 0.10–0.13 pp、单种子，且此前的 D0 仍否，不能称稳定优于 CG。下一步建议先补种子 2334 同口径确认（10 任务，GPU1 两槽，约 2.5–3 小时），过 P1 门后再补 E-Plain 与评估 P2；目前未启动额外任务，未做 test 评估。
- 文档已同步：`models_RepH/docs/temporary/RepH/RepH_v8_MidpointTAR_结论.md` 更新 §0 并新增 §7（P1S 结果、误差桶诊断、判断与下一步）。

## 2026-12-16 17:00 · RepH v8 MidpointTAR 服务器校准 / D0 / S0 完成，D0 未过 → 未启动 P1

- 提交：`01509c9`（本地 §5 修复）、`acff67a`（D0 探针 + deploy_check 修复）、`d6c5a57`（upload.py 生成文件 LF）。Run8 冻结 runtime：`/home/yqwang/outputs/CASA-CD/CASA-RepH/Run8/runtime/v8-midtar-d23fb23a10fa`（99 文件，清单 sha 6e971077…），仅用 GPU1。
- 真实尺度校准（`tools/calibrate_midtar.py`，train 1024 对）：LEVIR scale 0.13377898931503296（Q95 7.475015），SYSU scale 0.13838310539722443（Q95 7.2263155），产物 `Run8/scales/<ds>.json`。
- D0（Run7 `none`/`tar_variant=reparam` 冻结特征，固定核 k=16/256）：SYSU 基线 logit AP 0.8718 → +A_h 0.8719 → +A+B_h 0.8719（AP +0.0001，bootstrap 95% CI [−0.0008,+0.0007]，同召回 FP/img 72.61→72.89）；LEVIR 0.9613→0.9599→0.9592；H/H-O/E 三路径均无增量。**放行判据（SYSU AP +≥0.2pp 且同召回 FP 下降）未通过**，按 §5.5 不启动 P1/P2。报告 `Run8/analysis/d0/<ds>/report.json`。
- S0 工程验收通过：Run7 none 全量 val 折叠一致（LEVIR 最大概率差 3.16e-6/翻转1；SYSU 2.44e-6/翻转19，均阈值边界）；LEVIR 真实批次试跑 cg（222 steps 1 epoch，F1 0.81795，`[MODE] rep_h_v8_midtar_v1_cg`）与 cg_mid_h_rep（F1 0.80700，`[MODE] rep_h_v8_midtar_v1_cg_mid_h_rep`）产物跑独立 `deploy_check_midtar.py`：四级最大概率差 1.85e-6、H-Rep 局部 FP64 折叠 3.33e-16（容差 1e-12）、folded vs reloaded 0、翻转 1–2 个，passed=true；报告 `Run8/analysis/s0_trial/LEVIR-CD-256/<arm>/deploy_check.json`。
- GPU 实测（`measure_gpu.py`，H-Rep batch 32）：0.0636–0.1045 s/step，峰值 allocated ≈8.7 GiB / reserved ≈9.1 GiB（RTX 5090 32GB，torch 2.14.0+cu132），`Run8/gpu_measurement.json`。
- 文档已同步：`models_RepH/docs/temporary/RepH/RepH_v8_MidpointTAR_结论.md` 新增 §6 服务器执行记录并更新 §0/§4/§5 边界；`models_RepH/README.md` v8 条目更新。下一步若继续：定位 D0 无增量的原因（错位/权重过小/B 被门控削弱）后再决定是否开 P1。

## 2026-12-14 07:40 · RepH v5 Lorentz Strain 完成：V4-F 40K 配对矩阵三种子（30 任务）

- 依据 `models_RepH/docs/temporary/RepH_v5_LA-LGR.md`：R0 修复（部署检查 logits 直比、冒烟 raw logits、E 路径冗余、协议/collector/续训/参数账本）、S0–S3、Lorentz Strain 实现（`models_RepH/Code/model/layers/lorentz_strain.py`，W̃=W(I+A)、A=f gᵀJ−g fᵀJ，闭合式收回，训练=部署参数 1.924M）、D1 真实诊断、V4-F。
- V4-F：GPU0 两槽、40K、val-only、seeds 2333/2334/2335 × 5 臂（CTRL/E-Plain/E-Rep/H-Plain/H-Rep）× LEVIR/SYSU = 30 任务，2026-12-13 03:57 → 12-14 07:36。服务器产物 `/home/yqwang/outputs/CASA-CD/CASA-RepH/Run5/`。
- 最终读数（val probe F1，%）：LEVIR 91.447/91.482/91.441/91.404/91.511；SYSU 80.902/81.111/80.652/80.804/80.612。配对差：LEVIR H-Rep−H-Plain +0.108±0.118、E-Rep−E-Plain −0.042±0.017、交互 +0.149±0.117 pp；SYSU −0.192±0.295、−0.459±0.843、+0.267±1.118 pp。
- 判定：**不支持"双曲重参数化稳定精度收益"**（数据依赖/不稳定；E-Plain 是唯一两库均不低于 CTRL 的臂 +0.035/+0.209 pp）；折叠机制成立（maxdiff ≤2.3e-6、binary 0、参数零膨胀）。
- 文档：`models_RepH/docs/temporary/RepH/RepH_v5_结论.md`（已完成版，含 §4 全表/§5 判定）；CSV 与配对分析：`train_scripts/CASA-RepH/Run5_LorentzStrain/results/`；图：`models_RepH/Simulation/Lorentz_Strain/figures/v4f_f1.png`。
- 未执行：V5-S/V5-F、I1 尺度矩阵、test 评价（`eval_locked.py` 按协议锁定后一次跑）。跨轮结论已汇总到 `models_RepH/README.md` 的 v2–v5 节。

## 2026-12-10 15:58 · CASA-LRepExpand / Run2 起跑（GPU0，12 任务）：双曲多支重参数化 + HRA 优化

- 依据用户要求（已写入 `models_RepH/README.md`）：重参数化整体在双曲空间内做；训练/部署参数 1~5×；部署严格等价；训练多支→部署单路；展开至少两点更强知识；探索可合并/可展开算子。
- 模型层（提交 `2760019`）：`models_RepH/Code/model/str_lrepopt.py` 重写为 LRepExpand（锚 `y=sinhc(s|v|)·s·v`，训练 4 精确空间支路[核差/核分量/低秩/多基 fan]+BN+梯度，部署=同一折叠核；锚钳制 `_A_MAX=4.0`、s 初值 0.1——s=0.35 时 dw 输出 2868 溢出 inf 已修）；`str_tar.py`/`str_dcr.py`/`casa_net.py` 支持 `reparam_mode ∈ {reparam,lrepopt,lrep_expand}`；`manifold_context.py` 增 `hra_opt`（γ_context 零初始化残差 + 可学对比拉伸 `discrepancy_scale`；删除死门 `residual_gate`；init 严格 no-op，残差梯度 3.6e-4@γ=0.1）；`train_CASA.py` 增 `--hra-opt`、manifest/resume/arch 记 `hra_opt`、PROTOCOL 改 `casa_lrepexpand_run2_v1`。
- 参数（256²）：REPARAM 2,111,283/2,061,664；LREPEXPAND 2,162,198/2,061,683；LREPEXPAND_HRA 2,164,311/2,063,796；模块级展开 2.09–3.31×（DW3 2.80×、PW1x1 2.09×、Temporal 3.31×、PairFuse 3.31×、SPP 2.95×）。部署折叠 maxdiff：LRepExpand 0.000e+00（构造性），REPARAM ≤5.96e-7。
- 套件 `train_scripts/CASA-LRepExpand/Run2/`（config/PROTOCOL/bootstrap/environment/run_one/prepare/validate/pipeline/compare/collect_results）：3 臂（REPARAM/LREPEXPAND/LREPEXPAND_HRA）× seeds 2334/2335 × SYSU/LEVIR = 12 jobs；预注册门 ACCURACY_GATE ±0.39 pp（LREPEXPAND vs REPARAM）、HRA_GATE ±0.39（HRA vs LREPEXPAND）、EFFICIENCY_GATE（训练多 50,915 参数、部署 +19 锚标量）。
- 本地 CPU 预检全绿（参数精确、REPARAM 折叠 4.17e-7 vs LRepExpand 0、部署层序列 154 层同构、梯度进 dw/pw/context.residual_proj）；服务器预检全绿（单测 ALL LREPOPT TESTS PASSED、smoke 6 臂参数精确、fold REPARAM ≤5.96e-7、LRepExpand 0、二值 0、readiness passed）。
- 队列 15:57 起跑（GPU0 两槽，预留 12,000 MiB/任务；pipeline PID 以 `pipeline_status.json` 为准）。GPU0 有外部 bqwang 评分任务 ~2.1 GiB、GPU1 有 sywang 训练 ~16.7 GiB，不抢卡。预估 makespan 17.4h（SYSU ~2.8h/job、LEVIR ~3.0h/job）。
- 2026-12-10 20:20 状态核查：`pipeline_status.json` 把 REPARAM-2334/2335 · SYSU 记为 failed（exit 0），但两者产物实际完整有效（`REPARAM-2334/SYSU-CD-256/` 有 result.json test F1 0.8361、deploy_check max_diff 4.77e-7 binary 0、per_image_cm.npz、唯一 TEST 块、`[BEST-EPOCH] 56`、19:28:06 结束；远端复跑 `complete()` 正则返回 True）→ 判定误判，产物可用；`collect_results.py` 走 `download_training_results.py` 扫目录，不受 failed 列表影响。后续若重启 pipeline 需先确认已完成 run 不重跑。
- 待办：跑完 `collect_results.py` → `compare.py` 出三臂对照与效率门；写 Run2 报告（消融表 + 机制解释）并更新 README；提交推送。

## 2026-12-10 11:31 · CASA-LRepOpt / Run1 完成：8/8 全过，LRepOpt 等精度 + 效率优势成立

- 队列 11:26 全部完成（pipeline: complete，0 失败）。逐任务 TEST RESULTS（test τ=0.5，val 选模）：SYSU CTRL 82.981/82.348、LREPOPT 82.537/82.022；LEVIR CTRL 91.009/91.043、LREPOPT 90.769/90.897。
- 预注册门（逐 seed 配对，±0.39 pp）：SYSU −0.44/−0.33、LEVIR −0.24/−0.15 → 4/4 PASS（非劣成立）。4/4 全负的弱趋势已如实记入报告（符号检验 p=0.0625，不显著）。
- 效率：LREPOPT 训练参数 == 部署参数（2,061,664 == 2,061,664；CTRL 训练 2,111,283，省 49,619 = 2.35%）；部署折叠 maxdiff = 0.000e+00 ×4（构造性严格；CTRL 4.8e-7~1.6e-5）；训练峰值显存 10211–10213 vs 11102–11104 MiB（−0.87 GiB，−8%）；墙钟 SYSU −1.3% / LEVIR −3.7%。
- 复现：CTRL-2334 SYSU 82.981 vs Run7 TAR_HRA 83.016（−0.035 pp）；LEVIR 91.009 vs 90.713（+0.296 pp）→ 同树复现良好。
- 产物：本地 `outputs/CASA-LRepOpt/Run1/`（84 工件 + 8 个 per_image_cm.npz 单独 sftp 拉回）；`models_RepH/docs/metrics_CASA-LRepOpt.xlsx`（本线指标，8 行）；`models_RepH/docs/temporary/models_and_metrics_CASA-LRepOpt_Run1.txt`（42 代码文件快照）；`models_RepH/docs/temporary/analysis_CASA-LRepOpt_Run1.md`（完整对照 + per-image TP/FP/FN）；`models_RepH/docs/temporary/LRepOpt_优劣势与机制图.md`；`models_RepH/README.md`（RepH 线索引 + Run1 表）。
- 工具修复：`train_scripts/CASA-LRepOpt/Run1/compare.py` 两处——`load()` 的 PurePosixPath→Path(str())（Windows 本地跑）、`arm_stats` 的 metrics 键 `F1`（原写小写 f1 致 NaN）；`download_training_results.py` 不含 per_image_cm.npz（用 .codex/ssh.py sftp 手动拉回 8 个）。
- 下一步（用户未指定）：如需延续，可试 Grad-Mult 初始 γ 配平学习率稀释 / decoupled wd 严格化；跨轮比较只与 Run7 同口径（test 参与 val 选模）对照。

## 2026-12-10 00:05 · CASA-LRepOpt / Run1 起跑（GPU1，8 任务）：LRepOpt 单卷积 Grad-Mult 对多分支重参数化

- 任务：把 `models/` 复制到 `models_RepH/Code/`，将其中可折叠的结构重参数化块改造成 LRepOpt（RepOptimizer 式 Grad-Mult 单卷积），在 LEVIR/SYSU 上与多分支基线对照；用户指定 GPU1 并行。
- 模型层（`models_RepH/Code/`，提交 `0767dd8`）：新增 `model/str_lrepopt.py`（LRepDW3/LRepPW1x1/LRepTemporal1x1/LRepPairFuse1x1/LRepSPPBlock/LRepLocalBlock；Kaiming+I 折叠等价初始化；Grad-Mult 缓冲 grad_mult_w/b，G 值 DW3 4/3、PW 2/2、Temporal 3/3、PairFuse 3/3、SPP dw 4/4 pw 1/1）；`str_tar.py`/`str_dcr.py`/`casa_net.py` 增加 `reparam_mode ∈ {reparam,lrepopt}`；`train_CASA.py` 增加 `--reparam-mode`、`GradMultAdam`（构造时 id(param)→buffer 映射，step 前乘梯度）、manifest/resume/arch 记 `reparam_mode`、PROTOCOL 改 `casa_lrepopt_run1_v1`；新增 `test_lrepopt.py`（初始化等价/参数预算/no-op 部署/Grad-Mult 生效/梯度/双臂 50 步发散 2.7e-1 等 9 项）。
- 参数实测（256²）：CTRL（reparam, module=manifold, tar=cg）训练 2,111,283 / 部署 2,061,664；LREPOPT 2,061,664 / 2,061,664（训练图省 49,619 参数且无 BN）；两臂部署层序列逐位同构（154 层）。
- 套件 `train_scripts/CASA-LRepOpt/Run1/`：config/PROTOCOL/bootstrap/environment/environment_probe/run_one/prepare/validate/pipeline/compare/collect_results。预注册门：LREPOPT 对 CTRL 非劣（逐 seed 配对 |Δ|≤0.39 pp 两个数据集；0.39 = Run11 主干噪声 σ），效率门 = 训练参数少 49,619 且部署参数差 0。
- 本地 CPU 预检全绿（validate.py 五项 + pipeline dry-run 8 任务 makespan 11.6h）。服务器预检（GPU1）：单测/validate/smoke 4/4（参数精确）/fold CTRL 4.8e-7–6.0e-7、LREPOPT 0、二值 0，readiness passed。
- 服务器坑：GPU0 被外部任务占满（31.9 GiB），torch 2.14 Adam 的 accelerator 检查会 retain 默认设备主上下文 → CPU 阶段的单测/smoke 也 OOM；修法 = prepare.py 全程只暴露物理 GPU1（`CUDA_VISIBLE_DEVICES=1`，fold 用 cuda）。注：prepare.py 修复版在 bootstrap 之后用 sftp 单独覆盖，与冻结 manifest 的该文件 SHA 有偏差（模型树与 train_CASA.py 等训练代码不变；运行期间不重冻 runtime），下一轮冻结时自然消除。
- 队列 00:04 起跑（pipeline PID 2562829，`pipeline_status.json` 为准）：CTRL-2334/2335 × SYSU 两槽并发（GPU1 25.4 GiB，预留 12,000 MiB/任务），epoch 0 loss 2.6→1.8。预计 makespan 11.6h（SYSU ~2.8h/任务、LEVIR ~3.0h/任务）。
- 待办：跑完后 `collect_results.py` → `compare.py` 出预注册对照与效率门，写 README/报告并提交推送。

## 2026-12-09 23:00 · TAR 回退到 Run1（models/），Run2 代码留档

- 依据用户决定：Run2 的对称门控 TAR 判定 fail，`models/` 的 TAR 回退到 Run1 状态（提交 `c96db41`）。回退文件：`model/str_tar.py`（`SymCGStage` → `ChangeGateTARStage`，变体表恢复 `cg_nocontrast`）、`model/layers/manifold_context.py`（`norm_diff` 逐尺度 ModuleList → 共享 LayerNorm）、`test_run4_modules.py`、`test_run7_modules.py`、`test_minor_goal.py`、`README.md`、`SOURCES.md`；删除 `test_symcg_tar.py`。`model/casa_net.py` 与 `train_CASA.py` 自 `c96db41` 起未变，无需回退。
- 验证：4 个 `cg` 系变体整网参数 2,093,461（=2.093461 M，与 Run1 README 一致）；折叠一致性 3.73e−07/5.96e−08/5.66e−07/4.47e−07（≤2e−4）；no-op 守卫 `cg_nocontrast`/`cg_nogate`/`cg_noprop` 对 `cg` 的输出差 1.36e−02/4.51e−03/9.68e−03，全部非零。
- 本地测试（torch 2.9.0+cpu）：`test_run7_modules.py`、`test_run4_modules.py`、`test_minor_goal.py` 共 31 项，30 通过、1 失败；失败项 `test_minor_goal.py:246 test_nested_aggregation_matches_the_2x2_parent_mean` **在回退前的 HEAD 版本上同样失败**，与本次回退无关（本地数值容差问题）。
- 文档：`models/README.md` 顶部加「TAR 回退」说明块（表格恢复 Run1 的 `cg` 行）；`models/SOURCES.md` 补一句 TAR 归属与 Run2 回退；根 `README.md` TAR 小节末尾加「代码状态（2026-12-09）」。Run2 的 `SymCGStage`、协议与结论仍保留在 `train_scripts/CASA-TAR-Ablation/Run2/`、`docs/temporary/CASA-TAR-Ablation_Run2/` 与 git `034c985`。

## 2026-12-09 18:30 · CASA-TAR-Ablation / Run2 收尾：判定 fail，补小目标诊断，出报告

- 队列 2026-12-09 13:44 全部跑完：16/16 任务完成、0 失败、0 中断；GPU0 双槽总墙钟约 24 h（预估 28 h），GPU1 未使用。单任务 SYSU 10,125–11,663 s / LEVIR 10,126–10,286 s，峰值 10,605–11,008 MiB（process 12.2–12.6 GiB）；训练后折叠 4.77e−07–2.31e−05、`deploy_binary_disagreement=0`（16/16，满足 ≤2e−4）。
- val 选模 F1（%）：SYSU 2334/2335 — SYMCG 81.69/81.67、DIFF 82.05/81.50、NOGATE 81.97/81.82、NOPROP 81.67/81.94；LEVIR — SYMCG 91.49/91.55、DIFF 91.45/91.33、NOGATE 91.67/91.41、NOPROP 91.58/91.54。SYSU 最优 epoch 13–46、LEVIR 150–173。
- 预注册对照（pp）：`content_context`（SYMCG−DIFF）SYSU −0.37/+0.17、LEVIR +0.04/+0.22 → fail；`learned_gate`（−NOGATE）SYSU −0.29/−0.15、LEVIR −0.18/+0.13 → fail；`propagation`（−NOPROP）SYSU +0.01/−0.27、LEVIR −0.09/+0.01 → fail。机制隔离 0/2。**overall TAR validity = fail**。唯一 pass 的是边界保护：BF1@2 SYSU +1.61/+1.95、LEVIR +0.37/+0.47；BF1@1 SYSU +1.28/+1.64、LEVIR +1.07/+0.79。
- 新增 `train_scripts/CASA-TAR-Ablation/Run2/diagnose_small_objects.py`（纯推理读 `best_model.pth`，val 上按 8 邻接 GT 连通域分层 1/2–4/5–16/1–16 px，算组件召回/像素召回/背景 FP/逐图 TP-FP-FN，写聚合 JSON + 每 run `small_object.json`）。服务器执行坑：`python` 不在 PATH，`bash -lc` 不读 `.bashrc`，默认 `tools` env 无 torch → 用 `/home/yqwang/miniforge3/envs/casacd/bin/python` + `PYTHONPATH=<ROOT>/runtime/models`。
- 小目标诊断（val，阈值 0.5，SYMCG−DIFF，pp）：组件召回 SYSU +3.06/**−2.04**、LEVIR +2.78/+1.85；像素召回 SYSU +1.09/**−2.18**、LEVIR +4.18/+3.41；背景 FP SYSU −0.23/−0.68、LEVIR −0.04/+0.03。SYSU 2335 同时击穿 −1.00 pp 下限 → **tiny-object protection = fail**。绝对水平：1–16 px 组件召回 SYSU 14–18%、LEVIR 6–9%（两 TAR 相同），是主干能力边界。
- 修 `compare.py` 的 `small_object()` 方向 bug：`recall_floor=-1.0` 原按"越大越失败"判，改成分指标方向（recall 用 floor、background_fp 用 ceiling）。本地重生成 `outputs/CASA-TAR-Ablation/Run2/compare.txt`（exit 0，16/16 validation cells）。
- TEST（描述性、val 选模、无判定权）：SYSU SYMCG 82.52/82.97 vs DIFF 81.94/82.30；LEVIR 91.15/91.21 vs 90.88/90.77，与 Run1 同形态（test 正差、val 判不死），不得称为独立盲测通过。参数：SYMCG 2.021047/1.970916 M、DIFF 1.973683/1.923808 M（+47,364 训练 / +47,108 部署）。
- 文档：`README.md` 的 TAR 小节改写为「Run1 → Run2」全量结论（含两张表 + TEST + 产物链接）；`models/README.md` TAR 表注加 Run2 判定段；`docs/temporary/CASA-TAR-Ablation_Run2/` 新增 README + 16 个逐任务 TXT 快照；`docs/temporary/models_and_metrics_CASA-TAR-Ablation_Run2.txt` 重新生成（43 代码文件、532 指标行）。
- 判断：Run1（旧门控）与 Run2（对称门控）两轮都说明 TAR 的 F1 增益不存在；可辩护表述是"与最小 |P−Q| 不可区分 + 边界 F1 稳定提升 0.4–2.0 pp + 不劣化"。继续这条线的方向应是换判据（边界/小目标加权）或数据侧放大 1–16 px 组件，而不是再加门控参数。

## 2026-12-08 17:20 · TAR 对称重构 + CASA-TAR-Ablation / Run2 起跑（GPU0，16 任务）

- 依据：`docs/temporary/models_and_metrics_CASA-MinorGoal_Run7/TAR-CG_消融诊断与结构改进分析.md`（Run1 消融判定旧 change-gate TAR 在 SYSU 未过门、注意力贡献≈0）。本轮把 `models/` 的 TAR 重建为严格对称的 change-gated 结构（`SymCGStage`），并新建精简消融 Run2 证明新 TAR 有效。
- 模型层（提交 `034c985`）：`str_tar.py` 删除 `LocalContrast` 与旧 `ChangeGateTARStage`，新增 `SymCGStage`——差分流 `|P-Q|`（C→64 + BN + SiLU，严格 A↔B 对称）、内容流 `P+Q`（C→64，门只读差分流）、`fused = block(δ + G⊙content)`、gated 精化 `D_s = δ_s + α·(σ(δ_s)⊙Up(D_{s+1}))`（α 初值 0.25）、coarse→fine 闭环（stage4→stage1）；`DifferenceTARStage` 的 `PlainLocalBlock`→`RepLocalBlock`；`manifold_context.py` 的 `norm_diff` 改逐尺度 `ModuleList`；`CHANGE_GATE_VARIANTS=("cg","cg_nogate","cg_noprop")`（去掉 `cg_nocontrast`）。参数（256²，module=manifold）：SYMCG 2,021,047/1,970,916，DIFF 1,973,683/1,923,808，NOGATE 2,021,047/1,954,276（部署丢 4×16,640 门参数），NOPROP 2,021,047/1,970,916。折叠 5.96e-08、二值 0。
- 单测 `models/test_symcg_tar.py` 6 项 + `test_run7_modules`/`test_run4_modules` 全过（对称性、门只读差分流、传播沿差分流、折叠、参数精确）。
- 套件 `train_scripts/CASA-TAR-Ablation/Run2/`：4 臂 × 2 seed × 2 库 = 16 任务，协议 `casa_tar_ablation_run2_v1`，REFERENCE=DIFF，3 预注册对照（content_context 主 / learned_gate / propagation，各 0.36/−0.36 pp），小目标保护 + 边界 BF1@1/2 门。本地 `validate.py` 全绿（矩阵/真实 CLI/公平性——NOPROP 与 SYMCG 逐位相同、NOGATE 只差 4 个门张量/门机制确实改变输出、逐模块梯度、no-op 守卫），`test_pipeline.py` 5 项过，`prepare.py --skip-preflight` 演练通过。
- 服务器（GPU0，RTX 5090，torch 2.14.0+cu132）：`bootstrap.py` 冻结 61 文件（base `034c985`）；`prepare.py --fold-device cuda:0 --preflight-device cuda:0` 16/16 生产预检通过（`preflight_skipped=false`，readiness.json 278 KB）。实测步时 SYSU 190–535 ms / LEVIR 202–239 ms；峰值 SYMCG 11,004 / DIFF 10,603 / NOGATE 10,874 / NOPROP 10,837 MiB（reserved 11,426–11,834 / process 12,188–12,596）；SYSU 全量 val 20–24 s、LEVIR 5.3–6.4 s；训练后折叠 3.87e-07–7.45e-07、二值 0。
- 队列 17:19 起跑（pipeline PID 3429537）：`[QUEUE] readiness verified for 16 jobs, 43 frozen files unchanged`，`SYMCG-2334/2335/SYSU` 两槽同时开跑（各 12,800 MiB 预留，GPU0 25.3 GiB / 97%），GPU1 空闲未碰。epoch 0 val F1 0.7855（2334）、119 s/epoch；按此 SYSU 单任务 ~3.5 h、LEVIR ~3.0 h，16 任务双槽约 28 h。
- 待办：跑完后 `collect_results.py` → `compare.py` 出三对照 + 小目标/边界门与 roll-up，写 README/报告并提交推送。

## 2026-12-08 12:30 · TAR 消融中期结果（26/28 完成）

- 队列：SYSU 14 项全完成，LEVIR 12/14 完成，仅 `TAR_NOPROP-2334/2335/LEVIR` 在跑（GPU0 25.3 GiB，GPU1 空闲，全程未用）。单任务 2.87–3.21 h（SYSU 3.19 h，LEVIR 2.89 h），失败 0，折叠 3.0e−07–1.4e−04、二值 0。
- 解析修复：`compare.py` 原按套件协议名核对 manifest，但 Run7 trainer 只写自己的 `casa_pyramid_40k_testselect_heads_detail_v12r3`；新增 `config.TRAINER_PROTOCOL` 并在 `read_validation/read_test` 接受该协议；空间诊断键回退到 trainer 的 `spatial_diagnostics`；1–16 px 分层与背景 FP 需离线 `diagnose_small_objects.py`（trainer 不产出 components），仍 pending。
- val 选模 F1：SYSU 2334/2335 — CG 81.92/82.14、DIFF 81.72/81.91、SPP 81.50/81.47、SPP1 80.92/81.43、NOC 82.03/81.94、NOG 82.03/81.81、NOPROP 81.39/82.10；LEVIR 2334/2335 — CG 91.63/91.53、DIFF 91.28/91.33、SPP 91.64/91.60、SPP1 91.62/91.65、NOC 91.41/91.62、NOG 91.47/91.37。
- 门（pp）：change_gate SYSU +0.20/+0.24 **fail**（<+0.36）、LEVIR +0.35/+0.20 pass；contrast_norm SYSU −0.11/+0.21 fail；learned_gate SYSU −0.11/+0.33 fail；propagation SYSU +0.52/+0.04（2335 fail）、LEVIR pending；pooling_window SYSU +0.58/+0.04 fail；learned_temporal SYSU −0.21/−0.44 fail；full_vs_spp SYSU +0.42/+0.67、LEVIR −0.01/−0.07 pass。边界 BF1@2：SYSU +0.28/+2.58、LEVIR +0.35/+0.24（2334 SYSU +0.28 触线 fail）；BF1@1 全正。
- 描述性 TEST（校准）F1：SYSU CG 82.58/82.91 反而低于 DIFF 83.03/83.16（−0.45/−0.25）；LEVIR CG 91.12/90.93 高于 DIFF 90.79/90.82（+0.33/+0.11）。参数：CG 2.1113/2.0617 M vs DIFF 1.9618/1.9234 M（+0.1495 M 训练、+0.1382 M 部署，+7.2%）。
- 判断：预注册主对照在 SYSU 两 seed 均未过门，机制隔离 0/3，边界保护 1 单元触线 → **TAR 有效性按本轮标准为 fail**，与 tiny-object 门是否通过无关。可辩护结论是“不劣化、边界不掉、与 SPP 持平”，不是“显著更好”。待两项 LEVIR 完成 + 离线小目标诊断后出最终 compare.txt 与报告。

## 2026-12-06 18:40 · 新任务：TAR 消融 CASA-TAR-Ablation / Run1

- 用户要求验证 `models/` 里 TAR 的有效性：新建 `train_scripts/CASA-TAR-Ablation/`（+`outputs/CASA-TAR-Ablation/`），做完整消融，只在服务器 GPU0 跑。
- 模型层最小改动：`ChangeGateTARStage` 增加 `contrast`/`gate_mode` 开关（常量门 sigmoid(0)=0.5、同参数同初始化流、部署丢弃门参数）；`MultiScaleTAR` 新增 `cg_nocontrast`/`cg_nogate`/`cg_noprop` 三个变体（传播关闭用 `self.propagate`）；`casa_net`/`train_CASA` 的 `tar_variant` 允许列表与 `arch.json`/manifest 同步；`train_CASA` 补 `--device`（CPU 冒烟用）与 CUDA 统计守卫。默认 `cg` 初始化哈希与回滚前一致（718 张量 `cc5100ef…`），默认路径未变。
- 套件：7 臂 × 2 seed × 2 数据集 = 28 任务，协议 `casa_tar_ablation_run1_v1`；`validate.py` 本地全绿（矩阵/真实 CLI/七臂折叠 ≤2e-4 二值 0/同 seed 初始化公平/机制开关确实改变输出/逐模块梯度/no-op 守卫）；`test_pipeline.py` 5 用例通过；`prepare.py --skip-preflight` 内存冒烟通过（只写 refusal readiness）。关键事实：`cg_nocontrast` 与 `cg_noprop` 在初始权重下与 `cg` 逐位相同，`no_gate` 只差四个零门张量；`noprop` 的差分流改变 1.158 但 logits 不变，因为 `ManifoldContext.gamma_context` 零初始化，把 gamma 置 1 后差异 3.14e-04（证明开关不是死代码）。
- 服务器：`bootstrap.py` 冻结 59 个文件（bundle 287,277 B，`[STAGED] … from 4618faa`），随后在 GPU0 跑 `validate.py` + `prepare.py` 生产预检（只预检不训练）。GPU0 空闲、GPU1 有他人 10.5 GiB，未触碰。
- 已提交 `c96db41 "Add TAR variant switches and the CASA-TAR-Ablation suite"`。待预检通过后写 READY、启动 28 任务队列。
- 服务器生产预检（GPU0，19:13）：`[READY] Run1 audit and production preflight passed: 14 arms, 28 jobs on GPUs (0,)`，28/28 `checks=ok`、`preflight_steps=20`、`preflight_skipped=false`，`readiness.json` 491,163 B。实测 step 241–251 ms（比 STRAC 快约 2 倍），峰值 10,466 MiB（TAR_DIFF）–11,166 MiB（TAR_SPP），进程显存 12.0–12.7 GiB；SYSU 全量 val 25.4 s、LEVIR 6.7 s；折叠 2.98e−07–1.07e−06、二值一致。20 步 val F1 0.00–0.35，仅作管线证明，不作选模。
- 队列启动（19:15，pipeline PID 182968）：`[QUEUE] readiness verified for 28 jobs, 42 frozen files unchanged`，两个 SYSU 任务同时在 GPU0 起跑（`TAR_CG-2334`、`TAR_CG-2335`，各 12,800 MiB 预留；GPU0 25,559/32,607 MiB），GPU1 仍是他人 10.7 GiB、未触碰。epoch 1 val F1 0.7954（2334）/ 0.7907（2335），92–108 s/epoch（双任务并发）；按此估计 SYSU 单任务 ~2.7 h、LEVIR ~4.5 h，28 任务双槽约 50 h。
- 已提交 `c96db41`（代码/套件）与文档提交（README TAR 小节 + 本条 STATE）。剩余：跑完后 `collect_results.py` → `compare.py` 出七对照与 roll-up，再写 README/报告并提交。

## 2026-12-02 13:20 · 停训、Run1 结果快照、`models/` 回滚到 Run7

- 按用户决定停训：`kill -TERM/-KILL` 掉 pipeline 2525876、在训 PID 3276093/3295187 及 worker，GPU0 释放到 166 MiB；GPU1 他人 29.6 GiB 未触碰。完成 9/20，中断 2（`LEGACY-2335/LEVIR` 到 epoch 92/181 val 0.9121、`REFINE-2334/LEVIR` 到 51/181 val 0.9074，均有 `last.pth` 与完整日志），OOM 失败 2（`REFINE-2334/SYSU`、`STRAC_PLAIN-2334/SYSU`），未开始 7。
- 结果快照：`docs/temporary/CASA-STRAC_Run1_results/`（README + 12 个逐任务 TXT + 服务器 `compare.py` 输出 `compare.txt`）。结论：SYSU 上没有任何机制门通过；attention（FULL−REFINE）−0.02 pp；guide（FULL−FIXED）+0.17/−0.25；rep（FULL−PLAIN）−0.36；final +0.73/+0.21（seed 2335 未过 +0.59）；边界 BF1@2 −1.55/−1.98 pp、背景 FP +1.38 pp（2335 超上限）。LEVIR 只有 `LEGACY-2334` 完整（val 91.57 / test 91.10）。
- `models/` 回滚：`rm -rf models && git checkout a3e839d -- models`（Run7 最终树，46 个文件）。删除 STRAC 专有文件（`fine_refine.py`、`layers/{diff_guide,compress_kv,strac,temporal_spatial_rep}.py`、`test_strac.py`），恢复 `layers/{hyperbolic,manifold,pyramid,difference,euclidean}_context.py`、`lorentz_ops.py` 及 Run7 的测试/分析脚本。验证：CTRL 2,047,125 / 1,935,810；TAR_ONLY 2,093,461 / 2,043,842；HRA_ONLY 1,961,771 / 1,923,424；TAR_HRA 2,111,283 / 2,061,664，与 Run7 RESULTS 的 2.0471/1.9358、2.0935/2.0438、1.9618/1.9234、2.1113/2.0617 M 逐位一致；四臂前向均输出 4×256²。
- `README.md` 首段与 Run1 小节、`AGENTS.md` 主线条目已改为“已回滚到 Run7、Run1 已停训”。`train_scripts/CASA-STRAC/Run1/`、`tools/CASA-STRAC/Run1/` 保留为归档，但依赖 STRAC 模型，当前不可直接运行（需要时 `git checkout 392f2db -- models`）。
- 待办：若要重跑 Run7 线，需要重新冻结 runtime 并重跑对应 Run7 预检；Run1 的 LEVIR 十项与两个 OOM 重跑不再进行，除非用户改判。


## 2026-12-01 19:47 · Run1 正式训练启动（GPU0，20 任务排队）

- 用户批准在 GPU0 排训练并尽量并行。首次启动时 20 个任务里 6 个立即 OOM：调度器在子进程还没真正分配显存时又启动了第二个任务，两张“空头”预留叠加超卖。
- 修复 `pipeline.py`：新增 `STARTUP_GRACE=240 s`、`warming(active)`（未在 `nvidia-smi` 显示 ≥80% 预留的进程按整份预留计入占用）、`process_memory(pid)`；新增 `test_pipeline.py` 5 个用例（槽位上限/外部占用/启动竞态/宽限期过期），本地全过。
- 失败尝试的日志保存在 `ROOT/attempt-1/`、`ROOT/attempt-2/`（未产出 checkpoint）。清空 readiness 后重新 `bootstrap.py` 冻结 **36** 个文件，重跑 `prepare.py` 20 项生产预检：20/20 通过（`readiness.json` 19:47，132,904 B），随后 `pipeline.py` 启动队列。
- 当前状态：`[QUEUE] readiness verified for 20 jobs`、`[START] LEGACY-2334/SYSU-CD-256`（pipeline PID 2525876）。GPU0 上还有他人 15.5 GiB 任务、GPU1 已满，因此**当前只有 1 个槽**可跑；等外部任务释放后调度器会自动加第二个（`fit()` 每次循环复查）。
- 首个任务进展：epoch 1/107，val F1 0.7935（LEGACY，SYSU），105 s/epoch，step 800/40125；`[SPATIAL-DIAG]`/`[LOSS-DIAG]` 每轮自动落日志。
- 12 小时后（12-02 08:50）进度：SYSU 完成 6 项（LEGACY-2334/2335、REFINE-2335、STRAC_FIXED-2334/2335、STRAC_PLAIN-2335），`STRAC_FULL-2334` 跑到 30400/40125、`STRAC_FULL-2335` 刚开始；LEVIR 10 项排队。REFINE-2334/SYSU 与 STRAC_PLAIN-2334/SYSU 两项在第 12 小时前后 OOM 失败（邻居任务在调度判定后又涨显存，`Process 2635846 10.35 GiB` + 外部 `9.94 GiB` 占满），日志在各自目录、无 checkpoint，待队列结束后清目录重跑。
- 现有 SYSU val F1（选模轮）：LEGACY 80.92/81.12，REFINE 81.34(2335)，STRAC_FIXED 81.48/81.57，STRAC_PLAIN 81.69(2335)；TEST F1：LEGACY 81.60/81.17，REFINE 82.22，STRAC_FIXED 81.70/83.03，STRAC_PLAIN 82.51。REFINE−LEGACY 仅 +0.23 pp（低于 +0.36 门），FIXED−REFINE +0.23 pp，PLAIN−FIXED +0.12 pp；FULL 尚未出数，所有机制门仍 pending。
- 部署折叠：训练后四尺度 maxdiff 5.4e−07–6.6e−07，`deploy_binary_disagreement=0`。best epoch 落在 10–33/107，后段 val 回落到 ~0.80。
- 待办：FULL 两项 SYSU 出数后看 attention/guide/rep 门；队列结束后重跑两个 OOM 任务；再给 pipeline 加外部显存余量与失败自动重排队（不要在运行中改 runtime）。
- 12-02 13:10 复核：完成 9/20（SYSU 七项含 FULL 两 seed + `LEGACY-2334/LEVIR`），在训 `LEGACY-2335/LEVIR`、`REFINE-2334/LEVIR`，仍失败 REFINE-2334/SYSU、STRAC_PLAIN-2334/SYSU；GPU0 两槽（23.1 GiB），GPU1 仍是他人 29.6 GiB。
- SYSU val F1：LEGACY 80.92/81.12、REFINE 81.34(2335)、FIXED 81.48/81.57、PLAIN 81.69(2335)、**FULL 81.65/81.32**。对照（pp）：SSR +0.23；attention（FULL−REFINE）−0.02；guide（FULL−FIXED）+0.17/−0.25；rep（FULL−PLAIN）−0.36；final（FULL−LEGACY）+0.73/+0.21 —— **SYSU 上没有任何机制门通过，final 门在 seed 2335 上失败**。
- SYSU TEST F1（描述性）：LEGACY 81.60/81.17、REFINE 82.22、FIXED 81.70/83.03、PLAIN 82.51、FULL 82.57/83.31；LEVIR LEGACY-2334 test 91.10 / val 91.57。
- 保护门（FULL vs LEGACY，SYSU）：BF1@2 −1.55/−1.98 pp、BF1@1 −1.18/−1.71 pp（都变差）；1–16 px 组件召回 −4.08/+9.18、像素召回 −3.68/+2.72、背景 FP −0.46/+1.38（2335 超 +0.05 上限）。即 FULL 的 TEST 增益主要来自更高召回（predict 更松），边界与小目标保护未通过。
- 部署折叠：训练后 maxdiff 5.4e−07–6.6e−07、`deploy_binary_disagreement=0`；LEGACY/LEVIR-2334 单任务 10255.9 s、峰值 9804 MiB。
- 结论待 LEVIR 十项与两个重跑补齐；当前判断：SSR 与 STRAC 在 SYSU 上只有 +0.2–0.7 pp 的弱增益且方向不稳定，注意力本身相对 REFINE ≈ 0，guide 引导分配没有体现优势。
# 2026-12-01 · CASA-STRAC / Run1：按审核意见修复代码与统计口径（仍未训练）

- 依据：`docs/temporary/CASA-STRAC_Run1_源码与模型设计审核意见.md`（对象 `8eb8c34`）。结论是设计方向保留、代码/统计需先修；本轮不改 SSR/STRAC 机制、不恢复 HRA/双曲、不加新损失或分支。
- 模型层：`GuideContext` 补 `geometry="none"`（`STRACContext` 用 `"euclidean"`），修掉 legacy/refine 写 manifest 时的 AttributeError；`axis_report()` 统一为 `kv_tokens=544`、`prototypes_per_cell=2`、`positions_per_cell=[16,64]`、`grid_sizes=[16,4]`，去掉语义错误的 `tokens_per_cell`；诊断改为显式开关（`begin/note/finish_diagnostics`，默认 `collect_diag=False`），前向不再逐尺度 `.item()` 同步；`prototype_stats` 同时报告两个原型的熵/参与率/分离度；`SubpixelSemanticRefine` 固定 `dim=32/stem=16`；SSR 与 STRAC 增加默认关闭的 `drop=` 分支开关供诊断复算，训练路径逐位不变；`verify_deployment` 增加四尺度 maxdiff、一级 XOR、`predict` vs `forward`、二次折叠幂等。
- 训练入口：新增 `--device`（CPU 主机给出明确报错）；`[MODULE-DIAG]` 改按 `module=="strac"` 触发；`evaluate(return_diagnostics=True)` 负责 start/finish 诊断窗口；`reliability_prior` 区分 `fixed_checkerboard` / `area_bce_change_guide` / `not_used`；`tests` 增至 40 项（pytest 与无 pytest 的 `STRAC_TEST_RUNNER=1` 均为 40 passed）。
- Run1 套件：`validate.py` 重写为 9 项（矩阵/CLI/参数/公平性/**真实 CLI 五臂 manifest+arch+evaluation+resume**/predict 跳过 guide/竞争门/生产 `training_losses` 梯度/逐投影 no-op）；`prepare.py` 重写为生产协议预检（生产构造器与 `context_seed`、`make_optimizer`、完整 40K 学习率曲线、`training_losses`、workers=1、真实 batch-32、全量 val、**20 步训练后模型**的四尺度折叠、allocated/reserved/进程显存、SDPA 后端），readiness 需全部 checks 通过；`pipeline.py` 校验 readiness 的协议/20 项/哈希与 `train_script`，按 checkpoint 是否存在决定 `--resume`；`run_one.py` 拒绝覆盖已有日志/权重；`config.py` 门限改为逐种子逐库 `LIMITS`/`EDGE_GATE`；`compare.py` 重写为逐种子判定 + 预注册对照 + 边界/小目标/终局门；新增 `test_compare.py`（6 个伪产物场景）。
- 诊断工具：`common.py` 加 `--checkpoint-kind best|last`、精确 `--limit`、产物名含协议/臂/种子/库/kind、来源校验；`branch_probe.py` 改为按臂可用分支（`no_U_direct/no_T0/no_R/only_U/only_detail/no_C/no_sem_condition/local_only/global_only/swap_kv_direction/fixed_assignment/uniform_assignment`），修正 B>1 时按 `chunk(2)` 交换方向，补齐 BF1@1/2、小目标、背景 FP、逐图 TP/FP/FN；`token_probe.py` 删除 softmax 恒等式类指标，改报两原型统计与 GT 质量差（GT 仅诊断）；`discrimination.py` 改为钩子采集 U/T0/R/C/fused/mix/logits，按 change/far-bg/tiny/boundary/texture/FP/TN 报 AUC/AP；`baseline_probe.py` 改为逐图 TP/FP/FN 配对、重算 pooled F1 的 bootstrap，只比较同种子同库；`benchmark.py` 改为训练后权重、显式 TF32、mean/p50/p95/FPS、allocated+reserved、解析 MAC 与 profiler 盲区。
- 本地：`test_strac.py` 40 项、`validate.py` 9 项（含真实 CLI 五臂 manifest/arch/evaluation/resume）、`test_compare.py` 6 个判定 fixture 全过；四个诊断工具在 synthetic 上跑通。
- 服务器（2026-12-01，GPU0，他人 15.5 GiB 任务同时在跑）：`bootstrap.py` 重冻 35 个文件；`validate.py` 在 runtime 内通过；`prepare.py --fold-device cuda:0 --preflight-device cuda:0` 完成 20 项生产协议预检，`readiness.json` 20/20 通过、`preflight_skipped=false`。实测步时 LEGACY 0.29–0.50 s、REFINE 0.34–0.35 s、STRAC 0.39–0.62 s；allocated 峰值 9.5–9.8 / 11.1–11.3 / 12.5–12.7 GiB；nvidia-smi 进程 10.7 / 12.4 / 13.7–13.8 GiB；SYSU 全量 val 23.7–25.5 s、LEVIR 6.2–6.8 s。训练后四尺度折叠 maxdiff 2.38e−07–3.87e−07；个别 0–2 个边界像素在 0.5 翻转，`|p−0.5|` 均 ≤2e−4（属容差内并列），`fold.xor_margin` 逐项记录。20 步 val F1 仅证明管线，不参与任何门限。
- 首轮预检的 XOR==0 判据过严（2.4e−07 折叠下仍有 1–2 个边界像素翻转），已改为“翻转像素必须在边界 2e−4 内”，并给 `prepare.py` 加 `--only/--skip-audit` 支持只重跑失败项；报告见 `docs/temporary/CASA-STRAC_Run1_post_review_report.md`。
- 两个 STRAC 进程约 27.6 GiB，只有 GPU 空闲时才可能同卡两槽；有外部任务时调度器按剩余显存排队。20 条正式训练仍未启动，等用户批准。

# 2026-12-01 · CASA-STRAC / Run1：模型重构 + Run1 套件 + 本地预检（尚未训练）

- 模型树重写：`models/` 只保留 STRAC 线。新增 `layers/diff_guide.py`（guide 从 hra_lsd 抽出、语义不变）、`layers/temporal_spatial_rep.py`（`BiTemporalSpatialRep`）、`layers/compress_kv.py`（cell/权重/池化/窗口）、`layers/strac.py`（完整 Q + 两级压缩 KV 双向交叉注意力）、`fine_refine.py`（SSR + 保留 Run13 `LegacyFineRefine`）；`casa_net.py` 改为 `--module {legacy,refine,strac}`；删除 `layers/hra_lsd.py`、`layers/lorentz_ops.py`、`test_hra_lsd.py`（仅归档的 `tools/simulation/s8b_fix.py` 等在函数内引用旧符号，不在活跃路径上）。
- 参数（eval）：`LEGACY` 2,072,276 / 2,025,667（与 Run13 CTRL 逐位一致）；`REFINE` 2,079,594 / 2,030,422；`STRAC_FIXED/FULL` 2,096,540 / 2,042,758，`STRAC_PLAIN` 2,092,060 / 2,042,758。折叠 maxdiff 5.96e−08..2.086e−07、二值差 0（CPU）。
- 单元测试：`models/test_strac.py` 33 项全过（审核修复轮后为 40 项）（CPU，torch 2.9.0+cpu）；`train_CASA.py` 协议改为 `casa_strac_run1_v1`，manifest 去掉 `lsd_*`、加 `kv_mode/source_rep/attention/chunk_windows/attention_checkpoint` 等；`last.pth` 的 `loader_rng_state` 改为 `{train,select}` 并修复 Run13 恢复时用 test 生成器状态覆盖 val 生成器的 bug。
- Run1 套件（`train_scripts/CASA-STRAC/Run1/`）：`config.py`（20 job、5 臂、门限/对照/边界/小目标门）、`PROTOCOL.md`、`validate.py`（8 项静态审计，本地全过：矩阵/CLI/参数/公平性/predict 跳过 guide/竞争门/4 步梯度/no-op 守卫）、`prepare.py`（单测→validate→逐臂 smoke→设备折叠→真实 batch32 20 步 + 全量 val 预检）、`bootstrap.py`（sftp 改走 `push_file.py` 执行通道）、`pipeline.py`（拒绝 `preflight_skipped` 的 readiness）、`run_one.py`、`compare.py`（预注册对照 + 边界门）、`collect_results.py`、`benchmark.py`、`environment.sh`、`environment_probe.py`。
- 本地 CPU 演练：`prepare.py --skip-preflight --fold-device cpu` 10 个 arm-instance smoke 全部参数精确匹配、折叠通过，`[READY]` 写入 `.tmp/STRAC_Run1`（故意只做 rehearsal，pipeline 会拒绝调度）。
- 诊断工具（`tools/CASA-STRAC/Run1/`）：`common.py`、`branch_probe.py`（12 种反事实分支 + |Δlogit|）、`token_probe.py`（原型熵/分离度/有效 token）、`discrimination.py`（128² AUC）、`baseline_probe.py`（同 val 配对 + bootstrap）、`report.py`（汇总 markdown）。全部 `--dry-run --synthetic` 冒烟通过。
- 服务器预检（2026-12-01，RTX 5090，torch 2.14.0+cu132 / CUDA 13.2 / driver 595.80）：`bootstrap.py` 冻结 34 个文件（base commit `ec09254`）到 `/home/yqwang/outputs/CASA-CD/CASA-STRAC/Run1/runtime`；服务器直接跑 `validate.py` 8 项、单测 33 项全过（无 pytest，`test_strac.py` 走内置 runner）；`prepare.py --fold-device cuda:0 --preflight-device cuda:0` 完成 5 臂 × 2 库 × 20 步 + 全量 val，`readiness.json` `passed=true`、`preflight_skipped=false`。
- 实测（batch-32 每步 / 峰值 / 全量 val）：`LEGACY` 0.17 s / 9.5 GiB / 16–17 s（SYSU）、4.4 s（LEVIR）；`REFINE` 0.22 s / 11.1 GiB / 17.6 s、4.6 s；`STRAC_*` 0.27–0.30 s / 12.5–12.7 GiB / 20–22 s、5.6–5.9 s。SDPA flash/mem_efficient/math 三个后端均可用。折叠（cuda）maxdiff 1.19e−07–2.09e−07、二值差 0。按实测把 reservation 改为 10,600 / 12,200 / 13,800 MiB，`FORECAST_HOURS` 按 epoch 数与实测步时重估（SYSU 2.8/3.7/4.7 h，LEVIR 2.4/3.3/4.2 h）。
- 诊断工具在服务器真实数据上冒烟（随机权重、`--limit 2`、GPU0）：`token_probe` 两级原型 entropy 0.845/0.896、separation 1.37/1.35、participation 8.0/27.7（`1/Σw²`，旧口径 "effective tokens" 实为活跃子像素数，已改）；`branch_probe` 12 种反事实 |Δlogit| 3.9e−06–1.4e−02（`no_R` 最大、`fixed/uniform` 最小）；`discrimination` 128² raw AUC 0.535 / context 0.467（随机初始化、仅作管道验证）。产物：`ROOT/analysis/preflight/*.json`、`ROOT/analysis/diagnostics/{REPORT.md,branch,token,discrimination}`，本地拉回到 `outputs/CASA-STRAC/Run1/analysis/`。
- 预检报告：`docs/temporary/CASA-STRAC_Run1_preflight_report.md`。仍未训练；正式训练需用户另行批准。

# 2026-12-01 · Run13 停训与 pre-Run14 诊断（四项测试，SYSU best 为主）

- 停训：Run13 `pipeline.py` 与两条训练进程已 `kill -TERM`，GPU0 上他人任务未动；已完成 14 项 TEST 区块保留（缺 `H_FULL-2334/LEVIR`、`H_FULL-2335/LEVIR`）。
- 诊断工作区：`/home/yqwang/outputs/CASA-CD/CASA-MinorGoal/Run13/analysis/pre_run14/`（脚本 `scripts/`，结果 `branch/ discrimination/ geometry/ baseline/ figures/ inventory/`），源码用冻结 runtime（Run13 `911b740`、Run12R 对照），不在训练目录写任何文件；只用 train/val、阈值固定 0.5、未折叠。
- 覆盖：SYSU best 四臂×两 seed（branch 8、discrimination 6、geometry 4）、baseline（Run13 vs Run12R CTRL 初始化/曲线/通道/激活/数据分布）、figures 27 张；SYSU last 与 LEVIR 诊断未跑（用户未要求，报告已注明）。
- 关键结果（SYSU val 4000 图，best）：
  - 分支贡献：HRA 条件贡献 `full−no_hra` 均值 **+0.034 pp**、最大 +0.114 pp（H_FULL-2334），两 seed 不同向；FineRefine 原特征 `full−no_fine` 均值 **−0.006 pp**；`coarse_only` 常略高于 full。反事实关闭 HRA / 门控（H_off、L_off、gate 常数/空间关闭/semantic off）对 F1 影响 ≤0.0009 pp。
  - 判别性：prob_native change AUC 0.96；L 0.67、H 0.51；tiny slice 上 L 0.41、H 0.30、prob_native 0.27（128² 邻域口径，相邻背景更易被判变化）；edge 上 L 0.65、H 0.51。
  - 几何：同权重 E↔H 互换 F1 差 ≤0.0001 pp（小目标/背景 FP 同），但 E/H 的 low/high 相对差 0.07–0.18、余弦 0.996–0.9995；半径 p50 0.60–0.78、负 xi 0。
  - 基线：Run13 与 Run12R CTRL 同 seed 初始化 state_dict 指纹逐位相同、初始 logits 差 0；manifest 仅 3 键不同（protocol、auxiliary_weights.geometric_retrieval、context_axis）；SYSU val best F1 Run13 0.8135/0.8133 vs 旧 0.8148/0.8168（−0.13/−0.35 pp），LEVIR 相当。
  - 几何数值：冻结 FP64 split 与独立参考（显式质心/Log/PT）相对误差 1.6e−8（参考近零级数阈值差异），FP32 与 FP64 距离最大相对差 0；质心流形偏差 6.7e−16；重构误差 7.6e−8。
- 结论：当前读出下 Run13 HRA 没有可测任务贡献，双曲几何没有独立价值；细节读出（HRA 与原 FineRefine）在 val 上均无正贡献，属共同底座问题；SYSU CTRL 下降不能归因于构造/RNG，量级与训练噪声兼容但需更多 seed 确认。不据 TEST 选结构。
- 产物：`docs/temporary/CASA-MinorGoal_Run13_preRun14_diagnostics.md`（报告全文）、`docs/temporary/run13_diagnostics/`（紧凑 CSV/JSON 快照）、`tools/CASA-MinorGoal/Run13_diagnostics/`（可复跑脚本含 `test_diagnostics.py` 15 项单测）。
- 未做：Run14 方案与训练；SYSU last / LEVIR 全量诊断；GPU0 他人任务未干扰。

# 2026-12-01 · Run13 训练进行中（13/16）与阶段性结果快照

- 队列在 GPU1 双槽运行；16 项完成 13 项、0 失败。剩余 `E_FULL-2335/LEVIR`、`H_FULL-2334/LEVIR`、`H_FULL-2335/LEVIR`，预计 12 月 1 日 18:00–19:00 收尾。
- 已完成：SYSU 8 项全部；LEVIR 的 CTRL×2、E_LOW×2、E_FULL-2334。
- 关键观察（val 选模口径）：SYSU CTRL 81.340、E_LOW 81.355（+0.02 pp）、E_FULL 81.050、H_FULL 81.450；LEVIR CTRL 91.580、E_LOW 91.640（+0.06 pp）、E_FULL 91.560。功能门 `E_LOW−CTRL ≥ +0.59` 在 val 上未通过。
- TEST（描述性）：SYSU CTRL 81.36、E_LOW 82.33（+0.97 pp）、E_FULL 82.31、H_FULL 82.54；LEVIR CTRL 91.03、E_LOW 90.99、E_FULL-2334 91.19。val 与 TEST 差距说明不能用 TEST 差值代替选模优势。
- 小目标：1–16 px 组件召回在 E_LOW-2335（SYSU TEST 7.2% vs CTRL 8.7–10.1%）、E_FULL-2334（LEVIR val 4.6% vs CTRL 7.4–9.3%）下降，小目标门未过。
- 产物：`docs/temporary/CASA-MinorGoal_Run13_partial_results.md`、`docs/temporary/run13_logs/<arm>/<dataset>/train_log.txt.gz`（15 份日志，1.3 MB）。
- 部署折叠：各已完成项 `maxdiff ≤ 9.6e-07`、二值差 0。

# 2026-11-30 · Run13 训练 OOM、并发收缩与 GPU0 排队等待（进行中）

- 15:25 `E_LOW-2334/SYSU` 因 CUDA OOM 失败：GPU0 上外部进程占 8,178 MiB，我们两条 LSD 各约 12.3 GiB，合计 31.2/31.35 GiB，`dw_norm` 的 BN 再要 128 MiB 即崩（不是代码或数据问题）。
- 16:38 外部又在 GPU0 起了 15,336 MiB 的任务（`sywang` ChangeGCC），外部合计 23.5 GiB，空闲仅约 8.5 GiB，连一条 LSD（约 11–15 GiB）都放不下。
- 处置：用户确认改用 GPU1（当时空闲 15 MiB）。队列以 `MINOR_GPUS=1 MINOR_SLOTS=2` + `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 重启，`pipeline.py --resume`；GPU0 上他人任务不动。预检的 `scheduling.json` 只写 GPU0 预算，已补 `gpu_budget_mib["1"]=31583`（生成物，非源码）。
- GPU1 两槽实测：两条 LSD 各 11,034 MiB，合计 22,068/32,607 MiB，余量约 10 GB。已完成 CTRL SYSU 两项保留，`E_LOW-2334/2335` 从 `last.pth` 续训，其余按序接续。
- SYSU CTRL 已完成结果：`CTRL-2334` TEST F1 0.816688（best 6）、`CTRL-2335` 0.810525（best 36）。

# 2026-11-30 · CASA-MinorGoal / Run13 v2 起跑（写回前移 + d=16 + 中心加权质心）

- 用户 m03135 审阅通过：上服务器重跑 Run13。`bootstrap.py` 冻结 runtime `911b740`（30 文件，149 KB），远端旧局部产物已归档并清空。
- 服务器预检（`prepare.py --fold-device cuda`）：单测 21 项 + `[VALIDATE] Run13 audit passed`；8 臂 smoke（CTRL loss 0.7371/0.7695）；`[PREPARE] fold ... maxdiff=1.192e-07...2.086e-07 binary=0`；`[READY] Run13 audit and smoke tests passed: 8 arms, 16 jobs on GPUs (0,)`；参数 CTRL 2,072,276/2,025,667、E_LOW/E_FULL/H_FULL 2,075,860/2,029,251。
- 队列 12:12 起跑（GPU0，`MINOR_GPUS=0 MINOR_SLOTS=2`，日志 `outputs/CASA-CD/CASA-MinorGoal/Run13/pipeline.log`）：`[START] CTRL-2334/SYSU`、`CTRL-2335/SYSU`；GPU0 29,576 MiB / 88%，GPU1 外部 `train_sdf.py` 32 GB 未碰。顺序 SYSU 4 臂 → LEVIR 4 臂，共 16 项。
- 口径：val 选模、TEST 只描述；最终裁决 = F1 门 + 小目标门；不手动开 γ、不中途改协议；三处结构改动按 bundle 归因。

# 2026-11-30 · CASA-MinorGoal / Run13 停训与 v2 结构修订（写回位置/d=16/中心加权质心）

- 用户 m02981：先停训；指出三处结构不足——(1) 写回位置仍偏晚：`ΔF` 加在 FineRefine 最后一个 SiLU 之后，其后只有线性 `1×1→1`，故 `W(F+ΔF)+b = WF+b+WΔF`，实际等价于 logits 残差；(2) 小目标识别不足：128² 浅层语义弱、均匀 3×3 质心稀释孤立目标、16→8 压缩丢信息、单一尺度；(3) `H` 是局部残差而非定向边缘算子，可能同时放大背景纹理，语义门能否抑制要在 Run13 验证。
- 停训：`kill -TERM 1186962`（pipeline）、`1186983/1187132`（CTRL-2334/2335 SYSU 训练，epoch≈5）；GPU0 回到 8,318 MiB（只剩他人小任务），GPU1 外部 `train_sdf.py` 32 GB 未碰。旧 runtime/权重/日志保留在 `Run13/`（部分 CTRL 训练目录，协议已不同，重启前归档清理）。
- v2 修订（三处，同时改动，汇报须按 bundle 归因）：① 写回从 FineRefine 末端隐特征移到 `DW3×3 → BN → SiLU` **之前**：`FineRefine` 拆为 `head_in`(fuse→BN→SiLU) 与 `head_out`(DW→BN→SiLU→out)，`_primary` 在两者之间调用 `context.refine`；更新先经空间卷积+非线性再进线性头，新增参数 0。② `d` 由 8 提到 16，取消 16→8 压缩；`embed_dim=16`、证据 32 通道（`|L|,|H|`）。③ 局部质心从均匀 1/9 改为固定中心加权核 `(1,2,1;2,4,2;1,2,1)/16`（中心权重 0.25 vs 0.111），仍为对称非负凸组合，E/H 共用；无新增参数。
- 参数：CTRL 2,072,276 / 2,025,667；E_LOW/E_FULL/H_FULL 2,075,860 / 2,029,251（+3,584：LN 32、16→16 投影 256、32→16 mix 512、DW 144、64→16 语义 1,024、32→16 gate 528、16→64 输出 1,024、γ 64）。折叠 maxdiff 1.49e-07、逐像素二值差 0。
- 不随本轮同改：多尺度窗口（会同时改尺度与容量，留作后续消融；`d1` 语义路径已提供 64² 粗尺度条件）；边缘定向算子；背景纹理抑制的结论只能由 `gate_background_mean`、分面积组件召回与背景 FP 率验证，不能由 H 的数学形式直接断言。
- 验证：`models/test_hra_lsd.py` 21 项全过（新增中心加权核单点保留、写回非线性检验 `test_update_is_not_a_linear_logit_residual`）；`validate.py` 全过（16 项矩阵、四臂参数/折叠/γ=0 恒等、logit 空间 no-op 守卫、E/H 证据差异、predict 跳过 guide、4 步真实梯度）；`py_compile` 全过；docs（PROTOCOL/README/models/README）同步。
- 待办：提交推送 → 归档清理远端 Run13 部分产物 → `bootstrap.py` 冻结新 runtime → `prepare.py --fold-device cuda` → `MINOR_GPUS=0 MINOR_SLOTS=2 python pipeline.py`（16 项；两项设计取舍不变：双零初始化梯度延迟、语义门下限 0.25）。

# 2026-11-30 · CASA-MinorGoal / Run13 起跑（HRA-LSD，GPU0 两槽）

- 代码与预检：提交 `a2eeb2c`（小目标账本/全 val 诊断/小目标门）、`f5718bd`（组件召回改走一次 CPU 拷贝、补 gamma_rms/gamma_max），`bootstrap` 冻结 runtime `f5718bd`（30 文件，146 KB）。
- 服务器预检（`prepare.py --fold-device cuda`）：单测 17 项 + `[VALIDATE] Run13 audit passed`；8 臂 smoke；`[PREPARE] fold ... maxdiff=1.192e-07...2.384e-07 binary=0`；`[READY] Run13 audit and smoke tests passed: 8 arms, 16 jobs on GPUs (0,)`；参数 CTRL 2,072,276/2,025,667、三臂 2,075,476/2,028,867。
- GPU 状态：GPU0 有他人的 8.3 GB 小任务（0% 利用率），GPU1 被外部 `train_sdf.py` 占 32 GB（不碰）；两槽各 reservation 10,000/11,200 MiB，启动后 GPU0 约 29.6 GB / 63%。
- 队列 2026-11-30 11:55 起跑（GPU0，`MINOR_GPUS=0 MINOR_SLOTS=2`）：`[START] CTRL-2334/SYSU`、`CTRL-2335/SYSU`；日志 `/home/yqwang/outputs/CASA-CD/CASA-MinorGoal/Run13/pipeline.log`。顺序：SYSU 4 臂 → LEVIR 4 臂，共 16 项。
- 早期健康度：step 600–700 正常；epoch 0 val F1 CTRL-2334 0.7818、CTRL-2335 0.7739，epoch 时间 124–128 s（GPU 共享，比 Run12R 的 ~107 s 慢）。
- ETA：按当前速度 SYSU 约 3.8 h/条、LEVIR 约 7 h/条，8 个两槽波次合计约 40–44 h（外部任务结束时可能加快）。
- 口径不变：val 选模、TEST 只描述；最终裁决用 val `best_selection_f1` + 小目标门；不手动开 γ、不中途改协议。

# 2026-11-30 · CASA-MinorGoal / Run13 准备（HRA-LSD，语义约束的局部变化分解）

- 用户 m02258：停 Run12R，按 `docs/temporary/CASA-CD_MinorGoal_Run13_HRA语义约束双曲局部差分与训练执行方案.md` 把 `models/` 收敛为 Run13 最简树、新建 `train_scripts/CASA-MinorGoal/Run13/` 并推送 GitHub；本轮仅在本地改码与预检，**训练尚未启动**。
- 停训：`kill -TERM 980567`（Run12R pipeline）后杀 1111989/1112162/1131368/1131514；Run12R 最终 completed 6（SYSU 六项），LEVIR CTRL 跑到 epoch 178/181 被停、无 TEST，LEVIR 其余未开始；GPU0 回 166 MiB，GPU1 外部任务 32 GB 未碰。
- 结构：HRA-LSD 用共享 128² stem（16ch）→ LN+PW 到 d=8 → 3×3 局部 Lorentz 质心（欧氏臂为空间均值）→ 共同切空间 Log 分解为区域变化 L 与局部细节 H（`U_H=U_C−U_L`）→ PT 回原点 → `|L|,|H|` 16ch → PW/DW 混合 → 以 DCR d1（64ch）的语义投影为门 `G=0.25+0.75σ` → `ΔF` 写回 FineRefine 的 64ch 隐特征（`γ` 零初始化，`out` 普通初始化）。
- 闭式：`xi=c−1`、`a=acosh(1+xi)/√(xi(xi+2))`（近零 `1−xi/3+2xi²/15`）、`PT(M→O)(u).space=u_space−u_time·m_space/(1+t_M)`；FP64 显式参考误差 ≤8.9e-16，`L+H` 重构 2.2e-16，A/B 反号、同日为零。
- 四臂：`CTRL`(guide，无写回)、`E_LOW`(欧氏低通，H 8 列零)、`E_FULL`(欧氏低通+细节)、`H_FULL`(Lorentz 质心/Log/PT)；16 项 = 4 臂×2 库×2 seed，不复用旧 CTRL（代码树/协议/RNG 构造顺序不同）。
- 参数（实测 256²）：CTRL 2,072,276 / 2,025,667；三臂 2,075,476 / 2,028,867（+3,200）；γ=0 四臂主输出与 guide 逐位相同，折叠 maxdiff 1.19e-07–1.49e-07、逐像素二值差 0。
- 门限（val，两 seed 配对）：E_LOW−CTRL ≥+0.59、E_FULL−E_LOW ≥+0.36、H_FULL−E_FULL ≥+0.36（另一库 ≥−0.36）、候选−CTRL 主库 ≥+0.59（另一库 ≥−0.36）；小目标保护门：1–16 px 组件/像素召回相对 CTRL ≥−1.00 pp、背景 FP 率 ≤+0.05 pp，两库都要成立。TEST 只描述。
- 审阅修复（提交 `2e66072`、`6ad11fc`）：折叠改逐像素不一致统计；最终门加两 seed 同正；几何门加跨库 −0.36 检查；`diagnostics()` 不再因开关关闭而清空；补小目标组件召回；单测补 `__main__` 运行器与 prepare 单测步骤；benchmark 补 GPU 型号/峰值显存/FLOPs。
- 本轮修复：`metric_tool.component_stats` 删除错误 `i = k`（8 连通 union-find 在跨行多段时错误拆分），SciPy 300 组随机掩码面积对照 0 不一致；`ComponentRecall` 增像素召回与背景 FP；`train_CASA` 全 val 累积 `validation_spatial_diagnostics` 与 HRA `validation_diagnostics`（low/high/evidence/update/fine RMS、gate 变化/背景均值、update/fine 比）；`compare.py` 增「Small-object gate (val)」，F1 门过但小目标门不过记 blocked。
- 预检：`test_hra_lsd.py` 17 项、`validate.py` 全过（参数/折叠/γ=0 等价/POINT 关系零列/E-H 差异/predict 跳过 guide/4 步真实梯度）；`prepare.py` 会先跑单测再 validate。
- 待办：用户审阅后上服务器 bootstrap → `prepare.py --fold-device cuda` → `MINOR_GPUS=0 python pipeline.py`（16 项，约 22–26 h）；WHU/CDD 待主库过门后再议。

# 2026-11-29 · CASA-MinorGoal / Run12R 起跑（高分辨率局部关系差分，HRA-R2）

- 进度 2026-11-30 10:00（SYSU 四臂完成，LEVIR 进行中）：val 裁决 POINT−CTRL **−0.6194**（两 seed 同负，worse）、E_REL−POINT **+0.5918**（两 seed 同正，pass）、H_REL−E_REL **−0.0755**（噪声内）；E_REL−CTRL −0.0276、H_REL−CTRL −0.1030。TEST 两 seed 均值 CTRL 82.6008 / POINT 81.8857 / E_REL 82.2511 / H_REL 81.9562。
- 结论：stem 中心位移单独回写有害（best epoch 8/10）；八邻域关系项有效但只把精度修回 CTRL 水平；双曲中点 Log/PT 无独立贡献（两 seed 反向），按预注册选欧氏。功能门在 SYSU 未过，待 LEVIR 四臂完成给最终裁决。
- 已推送：`docs/experiment_metrics.xlsx`（`Run=Run12R` 6 条）、`docs/temporary/models_and_metrics_CASA-MinorGoal_Run12R.txt`、`docs/temporary/run12r_logs/`（SYSU 6 份 train_log）、阶段结果 md、PROTOCOL §9；另修 `tools/extract_metrics_to_excel.py` 的 run 正则以识别 `Run12R` 这类无下划线后缀。



- 用户 m01821：停训 Run12，按 `docs/temporary/CASA-CD_Run12R_HRA重构与停训后重训执行方案.md` 改代码，重跑除已完成 CTRL 外的全部 Run12 训练，并推送 GitHub。
- 停训：`kill -TERM 932326`（Run12 pipeline）后再 `kill -TERM 966254 967170`（POINT-2334/2335）。Run12 最终 completed 2/16（仅 SYSU CTRL 对），POINT 中断于 ~epoch 15，LEVIR 全未开始；旧权重/日志/runtime 原样保留。
- 三处结构调整合成一个模块 HRA-R2（不拆分归因）：① 证据从 `s0`(24ch,64²) 上移到编码器 stem(16ch,128²)；② 中心位移改为真实双曲中点 Log + 平行移到原点（欧氏臂 `zB−zA`）；③ 邻域从 4 扩到 8（轴+对角），写回前加 PW→DW3×3→PW。
- 证据 `R=[|v|(16), log1p(d²)(1), 八邻域 |log1p(d²A)−log1p(d²B)|(8)]∈R²⁵`；写回 `FineRefine` 之后的 128² 主 logits：`1×1(25→16)→SiLU→DW3×3→SiLU→γ⊙→1×1(16→1)`，γ 零初始化、out 普通初始化（864 参数，开局恒等但非死支路）。无原型、无全局 QK、无 support/温度/level/gate。
- 双曲闭式：`c=t_A t_B−z_A·z_B`、`xi=c−1`、`v=factor[dz−(t_B−t_A)(z_A+z_B)/(√(2+2c)+t_A+t_B)]`、`factor=d/√(2(c−1))`（近零 `1−xi/12+3xi²/160`）；`‖v‖²=d²`、A/B 反号。FP64 显式 lift/内积/中点 Log/PT 校验误差 8.9e-16。
- 代码（提交 `71396c6`）：`lorentz_ops.point_displacement_and_sq_distance`、`relational_change.py` 重写（`HighResolutionRelationalResidual` / `RelationalContext` / `DiffGuide` / `DiffGuideContext`，旧 64² 算子保留为 `LegacyRelationalChangeResidual`）、`casa_net` 在 `_primary` 之后回写并让 forward/predict 共用、guide 只在 training/return_aux 计算、`train_CASA` manifest 记录 stem/16ch/128²/25ch/八邻域/864，删旧 `context_gamma_shape=[4,64]` 等误导字段；单测 `models/test_relational_change.py` 10 项全过（FP64 参考、八邻域 replicate、POINT 零列、γ=0 恒等、predict 不跑 guide、真实损失梯度、折叠一致）。
- 臂：`CTRL`(guide，主通路恒等)、`POINT`(中心证据，关系 8 列精确 0)、`E_REL`(中心+八关系，欧氏)、`H_REL`(同 E_REL，Lorentz)；SYSU CTRL 复用 Run12 已完成两 seed（只读，`REFERENCE` 记录 82.3457/82.8560），其余 12 项 + LEVIR CTRL 2 项 = **14 项**。
- 参数（实测 256²）：CTRL 2,072,276/2,025,667；三臂 2,073,140/2,026,531（+864）；折叠 maxdiff ≤2.086e-07、二值差 0；γ=0 四臂初始主输出逐位相同。
- 门限（val `result.json.best_selection_f1`，TEST 只描述）：`POINT−CTRL ≥+0.59`、`E_REL−POINT ≥+0.36`、`H_REL−E_REL ≥+0.36`，均两 seed 同号；两 seed 反向/临界补 seed 2336；稳定平手选欧氏并结束双曲精度线。
- 预检（服务器 runtime `71396c6`）：`[VALIDATE] Run12R audit passed`、`[PREPARE] fold ... maxdiff=1.490e-07...2.086e-07 binary=0`、`[READY] Run12R audit and smoke tests passed: 8 arms, 14 jobs on GPUs (0,)`。
- 队列 2026-11-29 21:45 起跑于 GPU0（GPU1 仍被外部 `train_sdf.py` 占用，不碰）：`[START] POINT-2334/SYSU` 与 `POINT-2335/SYSU` 两槽，GPU0 21,823 MiB / 55%；日志 `outputs/CASA-CD/CASA-MinorGoal/Run12R/pipeline.log`；SYSU 6 项 → LEVIR 8 项，预计约 20–22 h。
- 口径：`selection_split=val`，test 只评估一次（阈值 0.5），不是独立盲测；Run12 已完成 CTRL 作只读复用，不与 Run11 混门限。

# 2026-11-29 · CASA-MinorGoal / Run12 起跑（局部时相关系差分，HRA-R）

- 用户 m01432：按 `docs/temporary/CASA-CD_Run11结果复盘_HRA局部几何重构与Run12执行方案.md` 开始 Run12；Run11 的结论是旧全局原型检索的三条几何轴都没有可重复收益，本轮不再给旧 HRA 加算子，改为**融合前**取双时相原生 `s0`（24ch，64²）做逐位置关系差分，解码后按位置写回 DCR 最细层 `d1`。
- 代码（提交 `498cdfd` + `f1aa258`）：`models/model/layers/relational_change.py`（`DiffGuide` / `RelationalChangeResidual` / `RelationalContext` / `DiffGuideContext`）、`lorentz_ops.point_sq_distance`（逐点稳定式，不做 N×N pairwise）、`casa_net` 新增 `--module rel|guide` 与 `rel_width/rel_geometry/rel_relations`、`train_CASA` 新增 `--rel-width/--rel-geometry/--rel-center-only`、manifest 与 `evaluate_auxiliary` 适配；单测 `models/test_relational_change.py` 7 项全过。
- 证据 `R=[|zA−zB|(16), log1p(d²(zA,zB))(1), 四邻域 |log1p(d²A)−log1p(d²B)|(4)]∈R²¹`；`d1←d1+γ⊙W_o R`，`W_o:21→64` 普通初始化、`γ` 零初始化（开局恒等、非死支路）。Lorentz 与欧氏只换距离，参数逐键相同。四臂共用**单层 LN** 的 `DiffGuide`（Run11 的 CTRL 经两层 LN，故本轮 CTRL 必须重训）。
- 臂：`CTRL`(guide)、`POINT`(中心证据，关系四列恒零)、`E_REL`(中心+关系，欧氏)、`H_REL`(中心+关系，Lorentz) × seed 2334/2335 × SYSU/LEVIR = 16 项；bs32、40k step、val 选模、test 0.5；仅 GPU0 两槽（reservation CTRL 9,800 / rel 10,400 MiB）。
- 门限（Run11 trunk noise 0.39）：`POINT−CTRL` 0.59；`E_REL−POINT` 0.36；`H_REL−E_REL` 0.36；两 seed 反向或临界补 seed 2336，仍不稳选欧氏并结束双曲精度线。
- 参数（实测）：CTRL 2,072,276 / 2,025,667；POINT/E_REL/H_REL 2,074,116 / 2,027,507（+1,840）；折叠 maxdiff ≤2.086e-07、二值差 0；四臂同 seed 初始主输出逐位相同（γ=0），打开 γ 后各轴均改变输出。
- 首次 staging（`498cdfd`）在真机短跑暴露 `train_CASA` manifest 的 `context_values` 缺 `rel/guide` 键，16 项全部瞬间失败（无 checkpoint、无权重）；已补键（`f1aa258`）、归档日志到 `Run12/failed_498cdfd_logs.tar.gz`、删除旧 runtime 与 readiness 后**重新冻结**并重跑预检（原因记此）。
- 预检（服务器，runtime `f1aa258`）：`[READY] Run12 audit and smoke tests passed: 8 arms, 16 jobs on GPUs (0,)`；`CTRL` 与 `H_REL` 各做一次真机短跑（375 步 / 1 epoch）通过：manifest 正常、`[MODULE-DIAG]` 显示 γ 已离开 0（γ_rms 2.6e-3）、`[DEPLOY-CHECK]` 1.788e-07、二值差 0。
- 队列 2026-11-29 17:31 起跑于 GPU0（GPU1 仍被外部任务占用，不碰）；日志 `outputs/CASA-CD/CASA-MinorGoal/Run12/pipeline.log`；SYSU 8 项后 LEVIR 8 项，预计约 17 h（两槽）。
- 口径：`selection_split=val`，test 只在最后评估一次（阈值 0.5），不是独立盲测；不与 Run11 混门限（Run11 仅历史参考）。
- 进度 2026-11-29 21:00：SYSU `CTRL` 对完成并接续 `POINT`。`CTRL-2334` test F1 **82.3457**（R 78.50 / P 86.59，best 22，11,370.6 s）；`CTRL-2335` **82.8560**（79.79 / 86.17，best 34，11,610.3 s）；均值 **82.6009**；fold 3.576e-07 / 5.364e-07，二值差 0，峰值 9,804 / 9,806 MiB。与 Run11 CTRL 均值 82.6111 只差 −0.010 pp，说明新单层 LN guide 与重训流程在同一噪声内复现了旧 CTRL（Run11 CTRL 经两层 LN，仅作方向参考）。

# 2026-11-27 · V6 仿真纠错与最终附录（S9a / S8b / S13 修正版）

- 用户 m00500 逐条点名 8 个仿真脚本缺陷；处理方式为**新写修正脚本**（`tools/simulation/{s9a_fix.py,s8b_fix.py,s13_fix.py,finalize_fix.py}` + `run_finalclosure.sh`），历史脚本/CSV/报告全部保留，旧报告顶部加 "Addendum 2026-11-27" 横幅。
- 修正：① S9a 先验拆成 `log_support / learned / count` 三项，`SCALE-OFF` 只去学习偏置、保留 `-log N`；② `GUIDE` 原型改 `(region, class)` 交替；③ `UNIFORM` 在 `make_logits` 内生成全零并进注意力记录；④ S8b `⟨L(z),L(c)⟩_L = t_z t_c − z·c`、`hyp2=acosh(⟨L,L⟩)²`、方向余弦改原点切向（纯空间）；⑤ greedy/DP/objective 统一 `Σ_{R,c} J(R,c)/M_{s,c}`；⑥ S8b 采样按实际分层等配额+余数+top-up，SYSU 实得 12 张（旧 9 张）并记名单 SHA-256；⑦ S13 各臂共享 base logits（记 SHA-256）；⑧ `LOGSHARE = logsigmoid(mean logit)`，一步 SGD 同时更新 weight 与 bias。
- 重跑（服务器 CPU，`…/Run10/analysis/simulation/FinalClosure/`，14:22–14:30 完成）：S9a 4 组（R_FULL-2334/2335 × SYSU/LEVIR）fit+16 臂+4 档预算；S8b 4 组 10 臂（DP 违规 0，greedy 违规 118–177 只报告）；S13 合成 + 真实反向。
- 关键修正值：`SCALE-OFF`/`COUNT-OFF` 不再相同（LEVIR +0.013 / −0.037；SYSU −0.229 / +0.265）；NOCTX LEVIR −5.32 pp [−8.77,−2.57]、SYSU −9.78 [−14.02,−5.90]；AGG/DEAGG 跨库符号相反；224→32 预算仍平坦（最大差 0.14 pp）；S8b FIX `K_hyp2` 1.3306→0.4345、`K_cos` 0.4836→0.8429，DP-K-E/DP-V-H `J_rel` 0.91/0.90（ADA 1.03–1.05）。
- **新发现（重要）**：Run10 的 `confidence` 先验在零初始化下被 `abs(2s-1)` 的 kink + `clamp_min(1e-6)` 锁死；训练 40k 步的 `R_COMPACT-2334` 仍 `share≡0.5`、`support≡1e-6`、`support_head` 梯度 0 ⇒ 实际是常数先验，`R_COMPACT`/`R_LEAN` 与 `R_FULL` 的差异不能归因于该先验（Run11 因此固定 `support=mass`）。
- 是否重训：仿真纠错本身**不需要重训**（冻结权重反事实，同权重同数据流只换算子）；但冻结权重结论不能代替重训结果，Run11 即重训矩阵，仍在 GPU0 跑。
- 产物：`docs/simulation/hyperbolic_v6/final_addendum/{CLOSURE_SUMMARY.md,table_*_fix.csv}`（含 `## 2.5 被撤回的旧结论` 表）。

# 2026-11-27 · CASA-MinorGoal / Run11 起跑（HRA 三轴：成员池化 / 距离 / V 聚合）

- 用户 m00002 要求用 Run10 的 TAR、按 §6 改造 HRA、只上 GPU0 训练；协议 `casa_minor_run11_hra_v1`，`train_scripts/CASA-MinorGoal/Run11/`，提交 `9a73ed9`。
- 代码：`HRAContext(ManifoldContext)` 把几何拆成 `--hra-pool`/`--hra-distance`/`--hra-value` 三轴（默认全 `lorentz`），数据流/guide/learned-share 先验/gamma 回写/DCR 不变；全 `lorentz` + `8,4,4,4` 与 Run10 `R_FULL` 逐 logit 一致（本地 `max|Δ|=0.000e+00`）。新增 `--module local`（`LocalContext`：guide + 最细两层 DW 残差、无检索）与 `--guide-source diff`（`CTRL` 的 guide 改读 `D_s`）。
- 臂：`CTRL`(none+cg+guide_diff)、`LOCAL`、`H32`(全 H, `2,2,2,2`)、`E32`(全 E)、`E32_HV`(E/E/H)、`H224`(全 H, `8,4,4,4`) × seed 2334/2335 × SYSU/LEVIR = 24 项；bs32、40k step、val 选模、test 0.5、仅 GPU0 两槽（reservation CTRL/LOCAL 9,800、hra 10,200、H224 13,600 MiB）。
- 门限：`LOCAL vs CTRL`、`H32 vs LOCAL`、`E32 vs LOCAL` 用 0.59；`E32_HV vs E32` 用 0.36；`H224 vs H32` 用 −0.36（noise 0.39）。`H32 vs E32` 只记录、不作门限。
- 预检（服务器）：`[READY] Run11 audit and smoke tests passed: 12 arms, 24 jobs on GPUs (0,)`；折叠 maxdiff ≤2.682e-07、二值差 0；参数 CTRL 2,072,404/2,025,795、LOCAL 2,077,204/2,030,595、四个 hra 臂 2,090,099/2,043,490。
- 队列 2026-11-27 13:15 起跑于 GPU0（GPU1 被外部 `/home/bqwang/.../train_sdf.py` 占满，不碰）；日志 `outputs/CASA-CD/CASA-MinorGoal/Run11/pipeline.log`；实测 ≈106 s/epoch（375 步 + val）⇒ 约 3.2 h/条，24 项两槽约 40–46 h。
- 进度 2026-11-27 16:34：首个 SYSU 对完成并开始 `LOCAL`。`CTRL-2334` SYSU test F1 **82.2096**（Recall 78.05 / Precision 86.83，best epoch 45，11,590 s）；`CTRL-2335` **83.0125**（80.39 / 85.81，epoch 34，11,731.5 s）；fold maxdiff 2.980e-07 / 4.768e-07、二值差 0；GPU0 峰值 9,850 / 9,848 MiB。
- 口径：`selection_split=val`，test 只在最后评估一次（阈值 0.5），不是独立盲测；与 Run10 `D_CTRL`（同为 cg、val 选模，但 guide 读 `T_s`）只能作方向参考。
- 进度 2026-11-27 19:41：`LOCAL` 对完成并接续 `H32`。`LOCAL-2334` SYSU test F1 **82.3558**（78.74 / 86.32，best 33，10,761.5 s）；`LOCAL-2335` **82.4180**（79.02 / 86.12，best 40，11,309.3 s）；fold 4.172e-07 / 3.576e-07，二值差 0，GPU0 峰值 10,094 / 10,096 MiB。
- `LOCAL vs CTRL`（seed 配对）：+0.146 / −0.595 pp，均值 **−0.224 pp**，落在 noise（0.39）内、未过 +0.59 门 ⇒ 局部细节残差+guide 源变化在 SYSU 上没有可测收益。
- 进度 2026-11-27 22:52：`H32-2335` SYSU test F1 **82.4082**（best 20）；`H32-2334` 在 epoch 96 / step 36300 崩于 **`torch.AcceleratorError: CUDA error: the launch timed out and was terminated`（CUDA_ERROR_LAUNCH_TIMEOUT）**，不是代码/数据问题（同配置的 2335 正常收尾；LOCAL/H32 其余任务同机正常）。`last.pth` 已存（epoch≈96），日志 96 个 epoch 段、363 个 step 段；failed 记入 `pipeline_status.json`，`best_model.pth`/`last.pth` 均保留。
- 处置：不在当前 2 槽满载（GPU0 已用 23.1 GB / 32.6 GB，H32 峰值需 ~10.1 GB）时硬挤第三个进程；等队列跑完（24 项，约 2026-11-29 05:00）后用 `run_one.py H32-2334 SYSU-CD-256 --gpu 0 --resume` 从 `last.pth` 续训到 107 epoch 并补 TEST，协议不变，届时在 STATE 注明“中断后续训”。
- 进度 2026-11-27 22:52：`E32-2334/2335` 已接续（epoch 17 / 0，val F1 0.807 / 0.781）。
- 进度 2026-11-28 02:03：`E32` 对完成。`E32-2334` SYSU test F1 **82.5605**（best 6）；`E32-2335` **81.9721**（best 50）；均值 82.266；与 `LOCAL` 的 seed 配对差 +0.205 / −0.446 → **−0.121 pp**，落 noise 内、未过 +0.59 门 ⇒ 纯欧氏三轴在 SYSU 上相对仅局部残差没有可测收益。
- 当前：`E32_HV-2334/2335` 已接续（epoch 20 / 3，val F1 0.801 / 0.807）；`H32-2335` 82.4082 对 `E32-2335` 81.9721 为 +0.436 pp（单 seed，within noise）。
- 进度 2026-11-28 07:16：`E32_HV` 对完成。`E32_HV-2334` SYSU test F1 **82.2317**（best 25）；`E32_HV-2335` **83.5686**（best 13）；均值 **82.900**。与 `E32` 的 seed 配对差 −0.329 / +1.597 → 均值 **+0.634 pp**，但两 seed 方向相反、单 seed 差距（1.60 pp）远大于门限，属 seed 方差主导，须等 LEVIR 与 per-image bootstrap 再裁；不过均值已过 +0.36 单轴门的数值线。
- 当前：`H224-2334/2335` 已接续（epoch 86 / 70，val F1 0.799 / 0.801），SYSU 阶段临近收尾，随后进入 LEVIR 12 项。
- 进度 2026-11-28 08:32：SYSU 阶段 11/12 完成（`H32-2334` 待续训）。`H224-2334` SYSU test F1 **82.1960**（best 33）；`H224-2335` **82.8406**（best 13）；均值 **82.518**。`H224 vs H32` 只有 seed 2335 可比：82.8406 vs 82.4082 = **+0.432 pp**（单 seed，within noise；32 预算不劣于 224 的 −0.36 门按方向已满足）。
- 当前：队列已进入 LEVIR 12 项，`CTRL-2334/2335` 到 epoch 45 / 16（181 epoch/条，val F1 0.910 / 0.898）。
- 进度 2026-11-29 14:35：队列于 11-29 00:39 自行结束（status failed，completed 23/24，唯一失败 `H32-2334/SYSU`）。LEVIR 12 项全部完成，test F1：CTRL 90.9837/90.9636（均值 90.974）、LOCAL 91.0824/90.9858（91.034）、H32 90.7570/91.1338（90.945）、E32 91.0605/90.6895（90.875）、E32_HV 91.1184/90.8912（91.005）、H224 90.9508/90.9689（90.960）。
- 门限初判（pooled F1，两库）：LOCAL−CTRL 为 −0.22 / +0.06；H32−LOCAL 为 −0.01（仅 2335）/ −0.09；E32−LOCAL 为 −0.12 / −0.16；E32_HV−E32 为 +0.63 / +0.13；H224−H32 为 +0.43（仅 2335）/ +0.01；H32−E32（归因对照）为 +0.44（仅 2335）/ +0.07。除 SYSU 的 E32_HV 外全部落在 ±0.39 噪声内，且 E32_HV 的 SYSU 优势由单个 seed（+1.60）造成、另一 seed 为 −0.33，故不作稳健结论。
- 2026-11-29 14:38：GPU0 空闲（GPU1 仍被外部任务占 24 GB），已用 `pipeline.py --resume` 从 `last.pth`（epoch 96 / step 36300）续训 `H32-2334/SYSU` 补 TEST；日志 `Run11/pipeline_resume.log`，预计约 25 min。
- 2026-11-29 15:05：`H32-2334/SYSU` 续训补齐，TEST F1 **81.9459**（best 25，deploy maxdiff 5.364e-07，峰值 10,727 MiB），队列 `[QUEUE-END] 24 complete, 0 failed`。Run11 全部完成，指标表新增 24 行，冻结快照 `docs/temporary/models_and_metrics_CASA-MinorGoal_Run11.txt`。
- Run11 最终裁决（pooled F1，SYSU / LEVIR）：LOCAL−CTRL −0.224 / +0.061；H32−LOCAL −0.210 / −0.089；E32−LOCAL −0.121 / −0.159；E32_HV−E32 +0.634 / +0.130（SYSU 由 seed 2335 单点 +1.60 撑起，另一 seed −0.33）；H224−H32 +0.341 / +0.014；H32−E32 −0.089 / +0.070。结论：三轴均无可重复精度收益，三轴彼此不可分，32 KV 预算够用，HRA 的开销是纯成本；实现与 Run10 `ManifoldContext` 同权重逐位一致（max|d|=0）。

# 2026-11-24 · CASA-MinorGoal / Run10 起跑（精简主干：128² 主输出 + 竞争门 + 三档检索减法）

- 用户 m10638 逐条批准 TAR/HRA/DCR 三组改动后重建 Run10（旧 Run10 全部删除），协议 `casa_minor_run10_lean_v1`，`train_scripts/CASA-MinorGoal/Run10/`。
- 主干改动：主输出 64²→**128²**（`casa_net.FineRefine` 用编码器 stem 32ch 融合，末层零初始化 ⇒ 开局恒等，部署折两个 BN，实测 maxdiff 2.1e-7/二值差 0），删 `DCRDecoder.refine`；深监督 `1/.5/.25/.125`。TAR `cg` 改竞争门（门零初始化、两路逐像素归一、核 `(3,5,7,7)`）。HRA 加 `mean_gate`/`--retrieval-scales`/`--compact-prototypes`/`--support confidence`。
- 参数：`D_CTRL` 2,042,324/1,933,891；`D_CG` 2,072,276/2,025,539；检索臂 2,090,099/2,043,362（四个检索臂同参数，开关只改 buffer 与打分形状）。
- 矩阵：`D_CTRL`/`D_CG`/`R_FULL`/`R_RES`/`R_COMPACT`/`R_LEAN` × seed 2334-2335 × SYSU/LEVIR = 24 项，bs32、40k step、val 选模、仅 GPU1 三槽（reservation 9,800 MiB），门限 `max(0.36,1.5σ)=0.59` 与 `−0.36`（noise 0.39）。
- 预检：`[READY] Run10 audit and smoke tests passed: 12 arms, 24 jobs on GPUs (1,)`，12 臂折叠 ≤2.09e-7、二值差 0；`models/` 九个测试 PASS。队列 `~/run10_queue.log`，先 SYSU 后 LEVIR，单条约 2.4 h / 3.3 h。
- 提交 `ad9e766`（models 11 文件 + Run10 套件）已推送；`models/README.md`、`models/SOURCES.md`、`README.md` 同步到 Run10 口径。

# 2026-11-23 · CASA-MinorGoal / Run9 完成（换骨干：VMamba-Tiny 与 ViT-B/16 四层）

- 协议 `casa_minor_run9_backbone_v1`：2 骨干（`vmamba_tiny` 29.94 M / `vit_base4` 前向 ≈30.9 M）× 冻结/解冻 × 四臂（`CTRL`/`TAR_ONLY`(cd2)/`HRA_ONLY`(manifold)/`TAR_HRA`）× SYSU/LEVIR = 32 项，bs16、20k step、seed 2334、val 选模、test 阈 0.5，两张 5090 各两槽，`[QUEUE-END] 32 complete, 0 failed`。
- 块内 Δ vs 同块 `CTRL`（门限 0.36/0.36/0.47，噪声 0.32）：SYSU VM/F 79.03 / −0.38 / **−4.24** / −0.11；VM/T 81.00 / +0.21 / **+1.31** / −0.43；VIT/F **82.52** / −0.62 / −3.12 / −0.04；VIT/T 78.37 / +0.52 / −0.66 / +0.35。LEVIR VM/F 81.43 / +0.20 / **−18.25** / +0.23；VM/T **90.70** / −0.71 / −0.27 / −0.03；VIT/F 85.44 / +0.53 / −10.38 / +0.77；VIT/T 86.04 / +0.60 / +0.17 / **+0.79**。
- 结论：①检索模块不能冻结骨干用（四个冻结块全塌，SYSU −3.12/−4.24、LEVIR −10.38/−18.25），解冻的 VMamba 上唯一过门 +1.31；②冻结本身代价更大：同 `CTRL` VMamba SYSU 79.03→81.00、LEVIR 81.43→90.70（+9.27）；③ViT-B 全参微调在 SYSU 掉 4.15 pp（8 对训练数据），LEVIR 反而 +0.60，两库最优骨干不同；④cd2 在 16 个单元最大 +0.60，未因换骨干变成主因。
- 参数：冻结臂只训 0.212–0.581 M（桥+解码器+头），总参数 30.15–30.88 M；折叠容差按骨干分档（MobileNet 2e-4 / ViT 2e-3 / VMamba 2e-2），16 臂 maxdiff ≤1.094e-02、二值差 ≤58 px。
- 排障：`evaluate_auxiliary` 的 `encoder(...)[1:]` 把 `(stem, features)` 切成 list，16 臂跑完 20k step 后全崩在收尾（改 `[1]`）；slots=3 造成真 OOM（cd2+manifold ≈15 GiB），定 2 槽/卡。
- 产物：`outputs/CASA-MinorGoal/Run9/{comparison.md, comparison.json, arm_params.txt}`、`docs/temporary/models_and_metrics_CASA-MinorGoal_Run9.txt`、`docs/experiment_metrics.xlsx`（428 行）；`README.md` 新增 Run9 节。

# 2026-11-21 · CASA-MinorGoal / Run7 完成（流形压缩 + 2×2 模块消融）

- 协议 `casa_minor_run7_manifold_pooling_v1`，GPU1 两槽，8 项（SYSU→LEVIR × 四臂），seed 2334、val 选模、test τ=0.5，约 10.8 h。
- 代码：`--prototype-pooling {euclidean,lorentz}`（加权 Klein 重心直接在流形上池化 K/V，零参数增量）；删掉 TAR 的 `β`（差分以单位权重进融合）。
- SYSU：`CTRL` 81.392 / `TAR_ONLY` 81.995（+0.603）/ `HRA_ONLY` 82.533（+1.141）/ `TAR_HRA` **83.016**（+1.625）；门限 0.36/0.36/0.47，三条全过，但 0.603+1.141 > 1.625 说明两者不可加（TAR 纯精度、HRA 纯召回）。
- LEVIR：90.885 / 91.095 / 90.851 / 90.713，三条 Δ 全在 0.32 噪声内 —— 有效域仍只有 SYSU。
- 补跑（同属本 run，wave 2）：`POOL_EUCLID` 83.212 vs `POOL_LORENTZ` 82.824，Δ **−0.387**，裁决 worse —— 压缩位置不是杠杆；两臂参数逐位相同，差异只能来自几何。
- 口径提醒：本轮 `CTRL` 比 Run2 同 seed 低 0.70 pp，`83.016` 不可与历史 83.37 直接比。
- 产物：`outputs/CASA-MinorGoal/Run7/`（102 artifacts，10 个 arm-dataset）、`docs/experiment_metrics.xlsx` 388 行（Run7 10 行）、`docs/temporary/models_and_metrics_CASA-MinorGoal_Run7/`（快照 txt + RESULTS.md + 结构图）。

# 2026-11-20 · CASA-MinorGoal / Run6 完成

- 协议 `casa_minor_run6_edge_tap_v1`，GPU1 两槽，SYSU 两项：`EDGE_FULL`（edge 0.1，detach none）82.01 vs `EDGE_TAP_CUT`（同权重，detach retrieval）**83.09**，Δ **+1.085 pp**（门限 0.36、噪声 0.32）。
- 结论：边缘梯度回传到检索回写 `U_s` 有害；`models/` 默认改为 `edge_detach="retrieval"`，TAR 侧边缘监督照旧。
- 产物：`outputs/CASA-MinorGoal/Run6/`（29 artifacts）、`docs/experiment_metrics.xlsx` 374 行、`docs/temporary/models_and_metrics_CASA-MinorGoal_Run6.txt`。

# 当前状态

更新：2026-11-19。

## 2026-11-22 · CASA-MinorGoal / Run8（CD²-TAR）已完成并收集

- 协议 `casa_minor_run8_cd2_v1`，四臂（`CTRL` / `TAR_ONLY`(cd2) / `HRA_ONLY`(manifold+diff+lorentz) / `TAR_HRA`(manifold+cd2)），SYSU → LEVIR，seed 2334，val 选模、test 阈 0.5，GPU1 两槽，8/8 完成。
- 结果：SYSU 81.41 / 82.06 (+0.64) / 81.85 (+0.44) / 82.15 (+0.74)；LEVIR 90.84 / 91.02 / 90.73 / 91.04（三条 LEVIR 差都在 0.32 噪声内）。
- 小目标分层（GT 变化面积 <1k px）：SYSU F1 0.332 → 0.389（精度 0.29→0.39、召回不动）；LEVIR 召回 0.574 → 0.610。两库机制不同。
- 排障：`models/train_CASA.py:426` 的 manifold 守卫漏了 `cd2`，导致两条 `TAR_HRA` 首启 exit=1；已修并 PUT 到 runtime 后 `--resume` 完成。
- 产物：`docs/experiment_metrics.xlsx` 396 行（MinorGoal 59，Run8 8 行）、`docs/temporary/models_and_metrics_CASA-MinorGoal_Run8/`（pptx + txt 快照）、`outputs/CASA-MinorGoal/Run8/{comparison.md,area_strata.json}`；`README.md` 新增 Run8 小节。

## CASA-MinorGoal / Run3 归因跑 已完成并收集

2026-11-18 22:5x 完成 4/4（`status=complete`、`failed=[]`），运行根 `/home/yqwang/outputs/CASA-CD/CASA-MinorGoal/Run3`，协议 `casa_minor_run3_attribution_v1`，仅物理 GPU1 两槽，四项全部验证集选模（`selection_split=val`、`independent_test=true`）、阈值 0.5。

结果与裁决（同 seed 同配置基线；门限 `config.GATES`）：

| 臂 | 库 | F1（%） | Δ vs 基线（pp） | 裁决 |
|---|---|---|---|---|
| `ARM_C` | WHU | 93.5646 | −0.289（vs Run2 SPP 93.8540） | 未达 +0.36，方向为负 |
| `ARM_C` | SYSU | 83.3700 | +1.101（vs Run2 SPP 82.2689） | ≥ +0.47，effect confirmed |
| `SUPP_PIX` | SYSU | 82.4219 | −0.948（vs `ARM_C`） | effect reversed |
| `DETAIL` | LEVIR | 91.2611 | +0.408（vs Run1 DIFF 90.8535） | 总门通过，边界门未通过 |

`DETAIL` 四道门：总 F1 91.2611 ≥ 91.2135 通过；内部 F1 96.7172 ≥ 96.1690 通过；≤0 px 边界 F1 60.6399 < 62.4860 未通过（边界占正类 31.41%）。

三条判读：①context 模块只在 SYSU 有量级（对 SPP +1.10、对 CTRL +1.28），WHU 上 −0.29/−0.08，符号随库翻转；`ARM_C` 只有 seed 2334，作结论需补 2333/2335。②`--support pixel` 比 mass 差 0.95 pp 且 Recall/Precision 双降（79.96/85.04 vs 81.16/85.71），support 的第二杠杆不是换度量。③细节头仍未解决边界（差 1.85 pp），与 Run12/Run1 同向，可判该 128² 支路在当前实现下对边界无效。

启动期修的两个真 bug：`train_CASA.py` 的 `main()` 里重复 `import numpy as np` 造成 `UnboundLocalError`；冻结 runtime 与新 `train_CASA.py` 不同代（`kv_hierarchy` 参数不存在）→ 整体重冻（54 文件 SHA-256）并把 `bootstrap.py` 的 `.sh` 改 LF、`prepare.py` 的 `build_runtime()` 改成「已 staging 只做指纹」。提交 `990f7a3`。

产物：`docs/temporary/models_and_metrics_CASA-MinorGoal_Run3/`（txt 快照 374,816 B + 6 页结构图 `CASA-MinorGoal_Run3_总体模型结构.pptx`）、`docs/experiment_metrics.xlsx` 368 行（MinorGoal 31 行）、`outputs/CASA-MinorGoal/Run3/attribution.{md,json}` 与各臂 `per_image_cm.npz`。

## CASA-MinorGoal / Run2 复现 seed 与解耦臂 正在训练

2026-11-17 08:3x 启动，18 项（9 臂 × WHU/SYSU），仅物理 GPU1 两槽，运行根 `/home/yqwang/outputs/CASA-CD/CASA-MinorGoal/Run2`，协议 `casa_minor_spp_diff_seeds_v2`，全部验证集选模、阈值 0.5。

九臂分两类：①复现 `CTRL/SPP/DIFF` 在 seed 2334、2335 下各一遍（seed 2333 直接复用 Run1），用于给出配对差的均值±sd；②解耦臂——`SPP1`（`--tar-variant spp1`，SPP 阶段只保留 1×1 窗口）、`DIFF_SPP1`（差分检索 + 1×1 池化）、`DIFF_NOSPP`（`--tar-variant diff`，无 SPP 阶段），回答"多尺度窗口本身贡献多少"与"差分 KV 是否依赖多尺度池化"。参数：SPP1 2.095509/1.983426 M、DIFF_SPP1 2.106921/1.994838 M、DIFF_NOSPP 1.955361/1.917014 M，折叠 `max_diff ≤ 1.19e-7`。

代码改动：`--tar-variant` 增加 `spp1`（`SPPTARStage(kernels=(1,))`），`DifferenceTARStage` 支持 `--tar-variant diff` 直出差分流，`casa_net.py` 的 difference 硬依赖从 `spp` 放宽到 `spp|spp1|diff`；`prepare.py` 的 `fold_on_accelerator` 改为 `copy.deepcopy(model).switch_to_deploy()`（原先把训练权重载入新建 deploy 模型会缺键）。

结果：待收（预计 2026-11-18 07:30 前后）。收集后 `collect_results.py` → `compare.py` 输出同 seed 控制对照与跨种子小节。

## CASA-MinorGoal / Run1 多尺度差分池化与差分条件检索 已完成并收集

2026-11-16 12:22 启动、当日完成 9/9 项（`CTRL`/`SPP`/`DIFF` × WHU/SYSU/LEVIR），仅用物理 GPU1 两槽；`SPP` 三臂在训练结束后崩于部署折叠的 GPU 设备不一致（`torch.zeros` 未继承 `device`），修好后用 `--resume` 只重做评测（24–108 s/项），权重取自 `last.pth` 的 `best_state_dict`。协议 `casa_minor_spp_diff_v1`，全部**验证集选模**、阈值 0.5、seed 2333。

改动：①`--tar-variant spp` 在时相融合之外并行 `|P−Q|` 支路，1×1 升维后接 `RepSPPBlock`（1/3/5/7 并行 DW，宽支 BN γ/β 从 0 开始），部署折叠成单个 7×7 DW + 1×1（`max_diff 1.19e-7`）；②新增 `DifferenceContext`（`HyperbolicContext` + `LN(D_s)`），Q 仍是 `T_s` 全位置 5,440，KV 换成 `|P−Q|` 的 224 个类条件原型。

结果（F1%，Δ 对同轮 CTRL）：CTRL 93.6234 / 81.7290 / 90.8488（2.047125 M 训练、1.935810 M 部署）；SPP 93.6925(+0.069) / **82.7915(+1.062)** / 91.0612(+0.212)（2.118293/1.995714）；DIFF **94.3468(+0.723)** / 82.6630(+0.934) / 90.8535(+0.005)（2.129705/2.007126）。延迟 5.880 / 5.987 / 8.883 ms（同会话 benchmark，batch1 256² FP32 deploy 形态）。

结论：①多尺度空间池化有效且增益在精度侧（SYSU P 83.46→85.56，R 不动），是本项目首次单库拉开控制臂 1 pp 以上；②双曲不缺几何、缺的是 KV 内容——KV 换成差分原型后 WHU +0.723 pp（P 94.10→95.57），此前"双曲无收益"测的其实是"检索内容没有差分"；③两处改动不叠加（DIFF−SPP：WHU +0.654、SYSU −0.129、LEVIR −0.208），SPP 单独性价比更好，DIFF 的 51% 延迟只换 WHU 的 0.65 pp；④单 seed，SYSU/WHU 的 +0.7~+1.1 pp 超出噪声（WHU 0.18、SYSU 0.32），SPP/WHU +0.07、DIFF/LEVIR +0.005 不能当信号；SPP/WHU 的 val 峰值 94.709 对应 test 93.693（−1.02 pp），是按 val 选模踩在噪声点上的典型。

数据：`docs/experiment_metrics.xlsx` 346 行（其中 Run1 9 行，身份为 `CASA-MinorGoal` + `Run1` + `CTRL/SPP/DIFF`）；TXT 快照 docs/temporary/models_and_metrics_CASA-MinorGoal_Run1.txt；对照表 outputs/CASA-MinorGoal/Run1/comparison.{json,md}；延迟 outputs/CASA-MinorGoal/Run1/inference_benchmark.json；训练记录 docs/experiments/CASA-MinorGoal/Run1/（本地产物，未入库）。

## CASA-Pyramid / Run16 模块去留（TAR/DCR × 三个历史版本）已完成并收集

2026-11-15 15:12 启动、2026-11-15 23:56 CST 完成 12/12 项，无失败，双卡各两槽，运行根 /home/yqwang/outputs/CASA-CD/CASA-Pyramid/Run16。协议 `casa_pyramid_40k_valselect_module_removal_v1`，全部验证集选模，控制值复用 Run15 同版本 `none`。两条臂只换单阶段内容：`TAR_DIFF` 把学习式时相混合换成固定 `|P−Q|`+1×1（训练 1.943949 M、部署 1.905602 M），`DCR_SINGLE` 把多级解码换成单层上采样（1.974730 M / 1.900802 M）。

结果（Δ 对同版本控制）：Run1 TAR +0.126/+0.410、DCR −0.337/−1.034；Run4 TAR +0.807/−0.379、DCR +0.596/−3.159；Run10 TAR −0.005/+1.468、DCR −0.547/+0.347。

结论：①TAR 的学习式时相混合不承载精度——六项平均 +0.405 pp，无一掉出 0.18–0.32 pp 噪声，叠加 Run14（−0.297/+0.181/−0.242）仍为正，换固定绝对差还能省 103,176 个训练参数、30,208 个部署参数且延迟不变。②DCR 是唯一平均为正贡献的模块——六项平均 −0.689 pp，四负两正，最差 Run4/SYSU −3.159，最好 Run4/WHU +0.596；连同 Run14（WHU −0.212/SYSU −0.611/LEVIR −0.876），多级解码在小目标密、边界碎的 SYSU 上最不能少，结论应写成"平均有效、逐库逐基线报告"。③两模块符号均随库翻转（TAR：WHU +0.126/+0.807/−0.005、SYSU +0.410/−0.379/+1.468），跨版本只能比版本内 Δ。

数据：`docs/experiment_metrics.xlsx` 337 行（其中 Run16 12 行，身份为 `Run16` + `Run1/TAR_DIFF` 三级目录）；TXT 快照 docs/temporary/models_and_metrics_CASA-Pyramid_Run16.txt；对照表 outputs/CASA-Pyramid/Run16/comparison.{json,md}；训练记录 docs/experiments/CASA-Pyramid/Run16/（本地产物，未入库）。三个版本树已加 `--tar-variant/--decoder-variant` 超集开关（默认 reparam 与原行为一致）。

## CASA-Pyramid / Run15 历史版本统一口径消融已完成并收集

2026-11-14 21:09 启动、2026-11-15 13:59 CST 完成 20/20 项，无失败（中途 `Run4/hyperbolic` 首次前向 OOM，把该臂预留从 12500 提到 18500 MiB 后重跑成功），两卡各两槽，运行根 /home/yqwang/outputs/CASA-CD/CASA-Pyramid/Run15。三个历史版本源码树已落到仓库根 `models_Run1/`、`models_Run4/`、`models_Run10/`（含 SOURCE.md 记 sha256 与补丁说明）。Run1 为 Poincaré 早期实现且归一化均值为 BGR 顺序，只在本轮内部可比；Run4/Run10 仅新增 `--selection-split {test,val}`（默认 test 保持原行为）。

结果（val 选模、阈值 0.5，WHU/SYSU）：Run1 控制 93.6175/81.7839、hyperbolic 94.1792(+0.562)/83.1153(+1.331)、qkv 94.4367(+0.819)/81.6452(−0.139)；Run4 控制 93.3574/83.0623、hyperbolic 93.9368(+0.579)/83.1173(+0.055)、qkv 94.1704(+0.813)/81.9697(−1.093)；Run10 控制 94.0877/81.0951、hyperbolic 93.9819(−0.106)/82.6912(+1.596)、matched 93.6482(−0.440)/82.7001(+1.605)、qkv 94.0871(−0.001)/82.6776(+1.583)。

结论：①几何本身无收益——Run10 的 `matched` 与 `hyperbolic` 逐位同构，仅换距离，差 +0.334/−0.009 pp；连同 Run14 12 对均值 −0.167、Run12 +0.118/+0.330，三个独立实现的配对差全部跨零且在 0.18–0.32 pp 噪声内。②Run10 在 SYSU 的三条臂（含欧氏双胞胎）同为 +1.58~1.61 pp，收益来自"加 context 模块"而非双曲，且其控制臂 81.0951 是三个版本里最弱。③WHU 上 qkv 臂三版本均不低于控制（+0.819/+0.813/−0.001），hyperbolic 在 Run1/Run4 为正、Run10 为负，两库排序不稳定。④跨版本比较必须用版本内 Δ：三个控制臂本身相差 0.73 pp（WHU）与 1.97 pp（SYSU）。

数据：`docs/experiment_metrics.xlsx` 325 行（其中 Run15 20 行，身份为 `Run15` + `Run1/none` 三级目录）；TXT 快照 docs/temporary/models_and_metrics_CASA-Pyramid_Run15.txt；对照表 outputs/CASA-Pyramid/Run15/comparison.{json,md} 与 version_table.md；训练记录 docs/experiments/CASA-Pyramid/Run15/（本地产物，未入库）。

## CASA-Pyramid / Run14 配对 seed 与去模块消融已完成并收集

2026-11-14 14:32 CST 完成 30/30 项，无失败、无停止，墙钟约 37.6 h，仅物理 GPU1 两槽（GPU0 全程被他人进程占用）。协议沿用 v12r3 训练配置；Part A 的 H/E 配对臂改为 val 选模（`--selection-split val`，test 仅末次复测，`independent_test=true`），Part B 的 TAR_DIFF/DCR_SINGLE 仍为 test 选模，用于与 Run13 构成 full→plain→removed 阶梯。

配对结论：WHU/SYSU/LEVIR/CDD 四库 H−E 配对差为 −0.692/+0.057/−0.023/−0.009 pp，12 对均值 −0.167 pp（sd 0.64，se 0.19，t=−0.90），双曲几何在读模口径下无精度收益。去模块（相对同库 test 选模控制臂）：TAR 换固定 |P−Q| 后 WHU −0.297、SYSU +0.181、LEVIR −0.242 pp；DCR 换单层解码后 WHU −0.212、SYSU −0.611、LEVIR −0.876 pp，是唯一在两库以上稳定为负的移除。val 选模下 H/E 的 WHU 93.19/93.88 比 Run12 test 选模的 94.6–94.8 低 1.4–1.5 pp，跨轮不可直接比。

## CASA-Pyramid / Run13 结构消融已完成并收集

2026-11-12 22:00 CST 完成 6/6 项，队列无失败，两张 RTX 5090 各并发 2 路。协议沿用 casa_pyramid_40k_testselect_heads_detail_v12r3，臂为 `TAR_PLAIN`（TAR 的 concat/P+Q/Q−P 换单支 1×1+BN、RepLocalBlock 换普通 DW3×3+PW1×1）与 `DCR_PLAIN`（RepPairFuse1x1 换单支 1×1+BN），各跑 WHU/SYSU/LEVIR，控制值复用 Run12 同配置结果。

结果：WHU TAR/DCR 94.7843/94.7339（控制 94.6403，噪声 0.177pp）；SYSU 82.3698/82.3239（控制 82.5512，噪声 0.319pp）；LEVIR 91.0016/91.1427（控制 91.0455，单次）。全部差值在复跑跨度内，部署参数三臂同为 1,935,810，延迟 3.678/3.680/3.672 ms。结论：可折叠多分支不承载可测精度收益，只能作为实现选择表述；H/E 与细节头对照仍取 Run12。

运行根 /home/yqwang/outputs/CASA-CD/CASA-Pyramid/Run13，checkpoint 根 /share_datasets/yqwang/checkpoints/CASA-CD/CASA-Pyramid/Run13，冻结源码见运行目录 source_code.tar.gz。6 条完整 TEST 已入表，共 305 条；TXT 快照 docs/temporary/models_and_metrics_CASA-Pyramid_Run13.txt，消融表 outputs/CASA-Pyramid/Run13/ablation_table.{json,md}。

## CASA-Pyramid / Run12 test 选模 GPU1 正式训练中

2026-11-10 12:46:57 CST 从预训练骨干重新启动 26 项，唯一 supervisor 177805。仅物理 GPU1，首发 A_H/WHU PID178183、CTRL_ANCHOR/WHU PID178319，实时以 pipeline_status.json 为准。WHU 18、SYSU 6、LEVIR 2，模型、seed 2333/2334、batch32、40K 和显存调度沿用上一尝试。

协议 casa_pyramid_40k_testselect_heads_detail_v12r3。每轮在 test 按阈值 0.5 的 F1 选权重，最终在同一 test 复测。阈值在 val 的 0.10–0.70 网格校准，作为次指标。沿用同结构 GPU 资源和探针结果，test 选模、val 校准及 checkpoint 恢复专项通过。

此前 val 选模尝试按用户要求停止，完成 0 项。日志和权重归档为 CASA-Pyramid/archive/Run12_valselect_20261110_124522。运行根为 /home/yqwang/outputs/CASA-CD/CASA-Pyramid/Run12，checkpoint 根为 /share_datasets/yqwang/checkpoints/CASA-CD/CASA-Pyramid/Run12。实际训练源码见运行目录 source_code.tar.gz。正式收集仅使用本协议完整 TEST 区块。

## CASA-Pyramid / Run11 已完成并收集

2026-11-10 10:36:14 CST 完成 24/24 项，队列无失败。24 项部署折叠通过，最大绝对差 3.994e-6，首级二值差均为 0。仅 GPU1，协议 casa_pyramid_40k_linearpool_interior_v11，模型与训练源码基线 832d17d。每 epoch test F1 选模，同集复测。

2026-11-09 12:13:36 CST 恢复队列，SYSU E_SIMPLE/E_INTERIOR 分别从 23,250/19,500 步接续，恢复优化器与随机状态。恢复前记录见服务器 Run11/archive/resume_20261109_121333。日志与源码根为 /home/yqwang/outputs/CASA-CD/CASA-Pyramid/Run11，权重根为 /share_datasets/yqwang/checkpoints/CASA-CD/CASA-Pyramid/Run11。

24 条完整 TEST 已入表，共 299 条，原 275 条历史单元格保留。冻结 TXT 来自 source_code.tar.gz，current TXT 来自工作源码。完整日志、逐轮 CSV、诊断、曲线、续训和结果分析见 docs/experiments/CASA-Pyramid/Run11。

SYSU H-simple 相对 CTRL 提高 0.4971pp，主要来自误报减少。SYSU 三种结构的内部正像素加权均降低内部召回，后期评估回落仍在。WHU E-simple 的 1px 边界 F1 提高 0.6226pp，H-simple 下降 0.8986pp。

## CASA-Pyramid / Run10 已完成并收集

2026-11-01 03:44:17 CST完成12/12项，无失败、无活动子进程，supervisor已退出。源码8e8e559，协议casa_pyramid_40k_supervisedposterior_v10，仅GPU1。Run9停止产物保留，不恢复旧队列。

2026-11-02下载334项产物；12条完整TEST结果已入Excel，共275条，原263条逐单元格保留。冻结TXT来自实际source_code.tar.gz，current TXT同步更新；完整日志/逐轮CSV/诊断/曲线/结果在docs/experiments/CASA-Pyramid/Run10，分析见RESULT_ANALYSIS.md。本轮H/E四库平均同轮F1净增益−0.2199/−0.0291pp，WHU H−0.6195pp，SYSU后期泛化问题仍在；数值和折叠检查正常。保留Run4正向基线，未启动新训练，无监控自动化。后续新方案和训练按用户指令。

## CASA-MoE / Run3 GPU0串行训练中

用户于2026-10-31授权审查优化MoE后改用GPU0单路串行。协议casa_moe_40k_candidate_evidence_v3，源码提交734940a。动态router增加LN(TAR)输入，共4096参数；H/E加权attention合并一次AV/out，保留诊断分支；W及共同训练协议不变。六项：LEVIR DYNAMIC/TAR/STATIC→SYSU DYNAMIC/TAR/STATIC，最多一个活动实验，固定物理GPU0并保留至少1GiB显存，不停止GPU0无关任务，不操作GPU1主线。

实际运行副本/home/yqwang/outputs/CASA-CD/CASA-MoE/Run3/runtime/20261031_125233，source_code.tar.gz已下载。本轮代码已冻结，运行时不覆盖。CPU输出/梯度等价、各分支任务梯度和部署折叠通过，动态部署2.112676M；batch32实测进程13156MiB。六项三轮train/val探针全部通过，动态版LEVIR/SYSU主损失2.140→1.083及2.344→1.524，新增TAR输入各层梯度非零。2026-10-31 13:21:47 CST正式启动，唯一supervisor PID3230536，当前LEVIR M_D_DYNAMIC PID3230540，GPU0预算16012MiB，动态/TAR/静态预留13156/9164/12966MiB。正式从预训练骨干全新初始化，前三轮健康记录写入initial_health.json；不得重复启动探针或队列。失败保留产物并读原因，不自动重试。

日志/home/yqwang/outputs/CASA-CD/CASA-MoE/Run3；checkpoint/share_datasets/yqwang/checkpoints/CASA-CD/CASA-MoE/Run3。正式epoch0–3主损失2.145→1.193→1.075→1.030，test选模F1为80.20%→83.78%→85.90%→83.79%，早期有波动，梯度有限且各分支有效，未见NaN/OOM，继续训练。初期健康、探针、日志和冻结TXT已下载并记录到docs/experiments/CASA-MoE/Run3。每epoch test F1选模，非独立盲测。现有正式指标263条，无本轮新TEST结果。收集使用Run3/collect_results.py及export_records.py，更新README_MoE.md，保留历史记录。当前无MoE定时自动化。

## CASA-MoE / Run2 已完成并收集

2026-10-31 10:27:23 CST，GPU1接续六项正式实验完成，无失败，无活动子进程。TAR/static/dynamic在LEVIR及SYSU各一项。协议casa_moe_40k_candidates_v2；实际runtime=/home/yqwang/outputs/CASA-CD/CASA-MoE/Run2/runtime/20261030_203501。源码以冻结归档和TXT为准，工作源码models_v1与主线models独立。全部日志/JSON、Excel及冻结TXT已收集，实际记录见docs/experiments/CASA-MoE/Run2。不得重复启动接续或队列。

## CASA-Pyramid / Run8 首阶段已完成并收集

2026-10-30 19:06:54 CST启动，2026-10-31 01:03:56 CST完成，历时5小时57分02秒。仅GPU1，SYSU/WHU各H_CLASS/H_NONE共4项正式40K实验，全部TEST完整，无失败。协议casa_pyramid_40k_attribution_v8，源码基线dea8421；run/context seed2333，β=0，guide固定0.1，仅retrieval系数0.1/0不同。逐epoch test选模，结果非独立盲测。

SYSU F1为82.7738/82.6149%，WHU为94.3619/94.5690%；H_CLASS相对H_NONE分别+0.1589/−0.2072pp。全部折叠通过，最大误差1.3709e−6，二值差0。完整日志、曲线、auxiliary_validation、分析与冻结TXT见docs/experiments/CASA-Pyramid/Run8。后续共同监督、匹配欧氏与β1精炼对照尚未启动，不自动扩展或恢复已完成队列。

日志/home/yqwang/outputs/CASA-CD/CASA-Pyramid/Run8，checkpoint/share_datasets/yqwang/checkpoints/CASA-CD/CASA-Pyramid/Run8；实际source_code.tar.gz和下载产物在outputs/CASA-Pyramid/Run8。当前指标263条（253历史＋Run8四项＋MoE Run2六项），历史单元格均保留。2026-10-31 12:08探查GPU1空闲，GPU0有无关训练，不操作。

## CASA-Pyramid / Run7 已完成

Run7于2026-10-28 16:00:08 CST启动，2026-10-29 00:38:32 CST完成，历时8小时38分24秒。8/8项正式训练与测试完成，无失败，GPU0队列已退出。全部部署折叠检查通过，最大绝对差3.397e-06，二值差均为0。

| 数据集 | CTRL F1 (%) | 双曲 F1 (%) | 双曲相对CTRL (pp) |
|---|---:|---:|---:|
| LEVIR | 91.1058 | 91.1316 | +0.026 |
| SYSU | 82.7919 | 82.8851 | +0.093 |
| WHU | 94.7471 | 94.5274 | -0.220 |
| CDD | 96.9528 | 96.9054 | -0.047 |

双曲相对同轮CTRL在LEVIR、SYSU提高0.026、0.093个百分点，WHU、CDD降低0.220、0.047个百分点；四库等权平均差值为-0.037个百分点。SYSU精确率提高、召回降低，WHU的1px边界F1降低约0.370个百分点。当前尚未形成四库一致的净收益。

协议`casa_pyramid_40k_retrieval_v7`，实际训练源码基线`8a54fa2`。224KV、1×32直接Lorentz投影、同P K/V、独立内容门控；双曲辅助0.1guide+0.1类别检索，CTRL为0.2guide。仅GPU0；每epoch test F1选模，结果非独立盲测。普通QKV保持Run5结构。

全部日志与JSON已下载至outputs/CASA-Pyramid/Run7。指标表229条，221条历史单元格全部保留。Run7冻结TXT使用实际source_code.tar.gz；完整训练曲线、逐轮CSV、best_epoch、模块诊断及结果分析见docs/experiments/CASA-Pyramid/Run7。16项LEVIR/SYSU配对短训保存在该目录selection，非正式指标。

服务器日志/home/yqwang/outputs/CASA-CD/CASA-Pyramid/Run7，checkpoint/share_datasets/yqwang/checkpoints/CASA-CD/CASA-Pyramid/Run7。队列和子进程已结束，不恢复已完成训练。2026-10-29探查GPU0为166MiB/0%，GPU1仍有独立CASA-MoE任务，不操作该任务。

Run6于2026-10-28 12:46 CST停止，0/8完整结果，源码、日志及checkpoint保留，不恢复。当前无本轮自动化。

## CASA-Pyramid / Run5 已完成

Run5于2026-10-27 12:54:33 CST启动，2026-10-27 22:10:22 CST完成，历时9小时15分49秒。12/12项正式训练及测试完成，无失败；调度器已退出，两张GPU空闲。全部部署折叠检查通过，最大绝对差3.457e-06，二值差均为0。

源码基线`b2ebe9c`，协议`casa_pyramid_40k_selective_selfref_v5`。平方类别选择、二阶支持度、自身候选和224原型联合softmax，回写`ΣA(Vj−Vi)`；共同协议保持Run4。每epoch test F1选模，非独立盲测。

| 数据集 | CTRL F1 (%) | 双曲 F1 (%) | 普通 F1 (%) | 双曲/普通相对CTRL (pp) |
|---|---:|---:|---:|---:|
| LEVIR | 91.0562 | 91.0931 | 91.2324 | +0.037 / +0.176 |
| SYSU | 82.6402 | 82.3319 | 82.9401 | -0.308 / +0.300 |
| WHU | 94.3515 | 94.4315 | 94.4922 | +0.080 / +0.141 |
| CDD | 96.9524 | 96.9051 | 96.8727 | -0.047 / -0.080 |

普通版在LEVIR、SYSU、WHU相对同轮CTRL提高0.176、0.300、0.141个百分点，CDD降低0.080个百分点；双曲版在LEVIR、WHU提高0.037、0.080个百分点，在SYSU、CDD降低0.308、0.047个百分点。普通版四库均高于双曲版。相对Run4，普通版LEVIR/SYSU绝对F1略升、WHU/CDD下降；双曲版四库均降低，同轮净收益也减弱。Run5数值稳定，但尚未证明平方选择与自身竞争优于Run4的组合。Run4继续保留为正向基线。

117份日志与JSON已下载至`outputs/CASA-Pyramid/Run5`；指标表共221条正式记录，原209条历史单元格完整保留。Run5冻结TXT来自该轮`source_code.tar.gz`内实际运行源码，current TXT来自工作源码。完整日志、逐轮CSV、曲线、实际best_epoch及模块诊断见`docs/experiments/CASA-Pyramid/Run5`。

服务器日志`/home/yqwang/outputs/CASA-CD/CASA-Pyramid/Run5`；权重`/share_datasets/yqwang/checkpoints/CASA-CD/CASA-Pyramid/Run5`。本轮已结束，不重复启动；当前无本轮自动化。

## CASA-Pyramid / Run4 已完成

Run4于2026-10-26 13:40:12 CST启动，2026-10-26 22:40:40 CST完成，历时9小时00分28秒。12/12项正式训练及测试完成，无失败；调度器已退出。全部部署折叠检查通过，最大绝对差3.815e-06，二值差均为0。

源码基线`eb3babe`，协议`casa_pyramid_40k_relative_adamwctx_v4`。共享TAR Q/K、可靠性压缩、相对回写和细层高通，双曲直接Lorentz坐标；context权重解耦衰减。全网lr5e-4、main+0.2guide、40K，test逐epoch选模。

| 数据集 | CTRL F1 (%) | 双曲 F1 (%) | 普通 F1 (%) | 双曲/普通相对CTRL (pp) |
|---|---:|---:|---:|---:|
| LEVIR | 90.9482 | 91.1166 | 91.1429 | +0.168 / +0.195 |
| SYSU | 82.3165 | 82.7753 | 82.8930 | +0.459 / +0.576 |
| WHU | 94.1891 | 94.6085 | 94.7247 | +0.419 / +0.536 |
| CDD | 96.9150 | 96.9384 | 96.8998 | +0.023 / -0.015 |

相对同轮CTRL，双曲/普通模块在LEVIR提高0.168/0.195个百分点，SYSU提高0.459/0.576个百分点，WHU提高0.419/0.536个百分点；CDD为+0.023/−0.015个百分点。两个模块在前三库均有收益，CDD基本持平；普通版在前三库略高于双曲版。SYSU普通版最佳epoch仍为3，后期泛化仍是薄弱项。本轮恢复共同学习率和损失设置，跨轮提升不能全部归因于模块；单seed及test参与选模的限制保持明确。

125份日志与JSON已下载至`outputs/CASA-Pyramid/Run4`；指标表共209条正式记录，原197条历史记录逐单元格保留。Run4冻结TXT使用实际`source_code.tar.gz`中的源码，current TXT使用当前工作源码。完整日志、逐轮CSV、曲线及模块诊断已发布至`docs/experiments/CASA-Pyramid/Run4`。

日志`/home/yqwang/outputs/CASA-CD/CASA-Pyramid/Run4`，权重`/share_datasets/yqwang/checkpoints/CASA-CD/CASA-Pyramid/Run4`。本轮队列已完成，本次核查两卡无活动训练进程；不重复启动。当前无本轮自动化。

## CASA-Pyramid / Run3 已完成

Run3于2026-10-26 02:57:17 CST启动，11:53:44 CST完成，历时8小时56分27秒。12/12项正式训练及测试完成，无失败；调度器已退出，两张GPU空闲。全部部署折叠检查通过，最大绝对差5.513e-6，二值差均为0。

源码基线`0f714f5`，协议`casa_pyramid_40k_pairbanks_contrastwd0_v3`。普通均值/对比双库、双曲中点/差异配对检索、224KV、细两层边界细节；普通对比K/V权重WD0，骨干LR倍率0.1。每epoch test F1选模并复测，非独立盲测。

| 数据集 | CTRL F1 (%) | 双曲 F1 (%) | 普通 F1 (%) | 双曲/普通相对CTRL (pp) |
|---|---:|---:|---:|---:|
| LEVIR | 90.5037 | 90.4977 | 90.5365 | -0.006 / +0.033 |
| SYSU | 81.9320 | 82.2920 | 82.1898 | +0.360 / +0.258 |
| WHU | 94.6343 | 94.3497 | 94.3585 | -0.285 / -0.276 |
| CDD | 95.3094 | 95.4613 | 95.5150 | +0.152 / +0.206 |

相对同轮CTRL，双曲/普通模块在SYSU的F1提高0.360/0.258个百分点，CDD提高0.152/0.206个百分点；LEVIR为−0.006/+0.033个百分点，WHU为−0.285/−0.276个百分点。两个模块相对Run2在四库均降低，CTRL在LEVIR、SYSU、CDD也降低；共同训练设置与模块变化需要分别归因。

SYSU出现明确的后期泛化不足：CTRL与普通版最佳epoch为3、双曲为33，训练损失继续下降而test选模损失上升。普通对比K/V保持有效幅度和随query变化的检索，未复现归零；双曲最粗层在LEVIR/WHU的最佳checkpoint诊断中约75%输入对触发裁剪，但半径差异和检索仍有效。该层约99%注意力留在本尺度，跨尺度利用有限。CDD三组最佳均为最后一轮，当前40K预算尚不能证明已达到平台。

日志与JSON已下载至`outputs/CASA-Pyramid/Run3`；指标表197条正式记录，原185条历史单元格保留。Run3冻结TXT使用`source_code.tar.gz`内实际模型源码，current TXT使用当前工作源码。完整日志、逐轮表格、曲线、最佳epoch、模块诊断及环境已导出至`docs/experiments/CASA-Pyramid/Run3`。

服务器日志`/home/yqwang/outputs/CASA-CD/CASA-Pyramid/Run3`，权重`/share_datasets/yqwang/checkpoints/CASA-CD/CASA-Pyramid/Run3`。未完成记录保存在日志与checkpoint根的`archive/20261026_024558`，不作为正式指标。当前无活动训练及本轮自动化，不重启已完成队列。

## CASA-Pyramid / Run2 已完成

Run2于2026-10-25 13:58:47 CST启动，21:35:15 CST完成，历时7小时36分28秒；源码基线`9f515ef`。12/12项正式训练及测试完成，无失败，调度器已退出。2026-10-26核查两张GPU空闲。全部部署折叠检查通过，最大绝对差3.934e-6，二值差均为0。

协议`casa_pyramid_40k_reliableqk_testselect_v2`；224-token、共享Q/K、类别支持度先验、双曲Q/K+欧式V。每epoch使用test F1选模，非独立测试。本轮已归档，不恢复已完成队列。

| 数据集 | CTRL F1 (%) | 双曲 F1 (%) | 普通 F1 (%) |
|---|---:|---:|---:|
| LEVIR | 90.9779 | 91.1631 | 91.1259 |
| SYSU | 83.3667 | 82.8377 | 82.5352 |
| WHU | 94.3527 | 94.5648 | 94.6981 |
| CDD | 96.9090 | 96.9303 | 96.8654 |

相对同轮CTRL，双曲/普通模块在LEVIR的F1分别提高0.185/0.148个百分点，WHU提高0.212/0.345个百分点；SYSU分别降低0.529/0.832个百分点；CDD双曲提高0.021个百分点、普通降低0.044个百分点。本轮呈现数据集相关的收益，SYSU是共同薄弱项；单seed微小差异不作为稳定提升证据。所有结果均为test参与选模后的复测。

日志与JSON已下载至`outputs/CASA-Pyramid/Run2`。指标表185条，原173条历史单元格保留；Run2冻结TXT来自source_code.tar.gz，current TXT来自工作源码。完整训练日志、逐轮曲线、实际best_epoch与诊断见`docs/experiments/CASA-Pyramid/Run2`。旧Run2_val两项完整结果保留，历史冻结TXT保持对应源码。

服务器日志`/home/yqwang/outputs/CASA-CD/CASA-Pyramid/Run2`；checkpoint`/share_datasets/yqwang/checkpoints/CASA-CD/CASA-Pyramid/Run2`。

## CASA-Pyramid / Run1 已完成

协议`casa_pyramid_40k_guide02_v1`，模型与训练源码基线`5730d13`。2026-10-24 15:03:59 CST启动，22:30:52 CST完成，12/12正式测试齐全，无失败。最后核查两GPU均空闲，队列与子进程结束。

原生MobileNetV2四尺度经TAR后做联合跨尺度QKV，不含HFEA。每尺度32个KV、联合128个、四头16维；三组有相同评分辅助监督。QKV训练2.063581M/部署1.952266M，CTRL训练2.047125M/部署1.935810M。

全部日志与JSON已下载至`outputs/CASA-Pyramid/Run1`。指标表171条，原159条历史记录逐单元格保留；本轮冻结TXT使用source_code.tar.gz内实际模型源码，current TXT使用当前工作区。旧CASA/Run6和Run7冻结快照保持原轮次。

本轮相对CTRL，双曲/普通模块在LEVIR分别提高0.031/0.191个百分点，在SYSU提高0.359/0.714个百分点；WHU分别降低0.114/0.297个百分点，CDD降低0.052/0.045个百分点。普通版在LEVIR与SYSU高于双曲版，本轮尚未证明双曲几何具有稳定精度优势。两个模块部署参数均为1.952266M，精度与开销需共同评价。

全部部署折叠检查通过，首级最大绝对差不超过3.25e-6，二值差异均为0。Run1已归档，当前活动轮次见Run3；不恢复历史队列。连接与操作见SERVER.md。

## 产物

- 日志：`/home/yqwang/outputs/CASA-CD/CASA-Pyramid/Run1`
- 权重：`/share_datasets/yqwang/checkpoints/CASA-CD/CASA-Pyramid/Run1`
- 本地结果：`outputs/CASA-Pyramid/Run1`
- 当前/冻结TXT：`docs/temporary/models_and_metrics_CASA-Pyramid_current.txt`、`models_and_metrics_CASA-Pyramid_Run1.txt`
- 旧CASA/Run7服务器模型归档：`/home/yqwang/outputs/CASA-CD/CASA/Run7/archive/server_models_before_Pyramid_Run1`

## GitHub公开训练记录

docs/experiments/CASA-Pyramid/Run1保存12项完整日志、逐轮CSV、实际最佳epoch、完整训练/验证曲线、逐轮模块诊断CSV/JSONL、成功探针及环境。导出入口tools/export_training_records.py。模块诊断是每轮验证首个batch的实际测量值，epoch从0开始。



## 2026-12-10 ILSR 仿真（本地，MATLAB R2022a）

按 `models_RepH/docs/temporary/ILSR/ILSR_研究设计与MATLAB仿真方案.md` 在 `models_RepH/Simulation/ILSR/` 完成 S1–S8（未改 `models_RepH/Code/`）：S1 等价 150/150（FP64 最差 1.5e-14）、S2 稳定性（FP32 首破 ρ=3–4，误差≈1.5·eps32·κ·|Y|，R²=0.977）、S3 负控制（N1/N5/N6/N7 通过，N2/N3 未过）、S4/S4b（严格收缩定理 450 万点对零违反）、S5 训练 130 组（同初值下展开≡折叠，线性叠加族无收益）、S6 检索（双曲等距≈欧氏无收益）、S7 卷积折叠原型（FP64 2.2e-16，FP32 2.4e-7，4 路共享 6.31×）、S8 成本（6.17M MAC = 投影 53.2% / 一次 QK^T 15.8%）。结论：`models_RepH/docs/temporary/ILSR/ILSR_仿真结论.md`（验收 A/B/C 过、D 不过、E 有条件、F 未做）；运行 `models_RepH/Simulation/ILSR/run_all.m`。

## 2026-12-12 RepH v2（服务器，CASA-RepH/Run2）

按 `models_RepH/docs/temporary/RepH/RepH_v2.md`（设计文档）实现 H-TAR v2 + LGR-Rep v2 + RMS/MatchedStep/DC，修复 B1–B10；单测/验收 R1–R6、T1–T3 通过（`models_RepH/Code/tests`，34/34）。仿真验证见 `models_RepH/Simulation/LGR_HyperTAR/`（S1–S4、P1 相关）。

P1-A 已完（单种子 2333、8K 步、val-only，val probe F1）：SYSU legacy 0.8109 / e-tar 0.8087 / h-tar 0.8055 / e-lgr-plain 0.8113 / h-lgr-plain 0.8085；LEVIR legacy 0.9070 / e-tar 0.9094 / h-tar 0.9097 / e-lgr-plain 0.9089 / h-lgr-plain 0.9081。Δ 在 ±0.3cp，未过预注册有效门；deploy maxdiff ≤1.3e-6、binary 0。

P1-B（Rep/MatchedStep/RMS/Frozen-RMS × 双库 14 作业，2 槽）运行中，产物 `/home/yqwang/outputs/CASA-CD/CASA-RepH/Run2`（`outputs/<库>/<臂>`、`logs/`、`jobs_p1b.txt`、`collect_p1b.py`）。结论文档 `models_RepH/docs/temporary/RepH/RepH_v2_结论.md`。未改 `models/` 与 `train_scripts/CASA-MinorGoal`。

## 2026-12-12 RepH v3（服务器，CASA-RepH/Run3，LA-LGR）

按 `models_RepH/docs/temporary/RepH/RepH_v3_LA-LGR_洛伦兹李代数重参数化_完整研究与迭代方案.md` 实现训练态李代数混合 + 部署单核折叠：新增 `models_RepH/Code/model/layers/la_lgr.py`（6 臂：e-la-plain/h-la-plain/h-la-rep/h-la-channel/h-la-diag；`--la-arm`），`casa_net.py`/`train_CASA.py` 接入（`--la-arm`、`--val-only`、val-only 探针、resume/manifest），单测 `tests/test_la_lgr.py` 19 项 + 全套 53 通过；数学验收 `models_RepH/Simulation/LA_LGR/la_verify.py`（LA1–LA4 全过，折叠 fp64<7e-14、网络 deploy ≤1.4e-5、binary 0）。

P1（GPU1 单槽，16 作业，15:54–21:12，8K 步/seed 2333/val-only）val probe F1：SYSU legacy 0.8103、e-lgr-v2 0.8024、h-lgr-v2 0.8016、e-la-plain 0.8078、h-la-plain 0.8043、h-la-rep 0.8109、h-la-channel 0.8097、h-la-diag 0.8087；LEVIR legacy 0.9090、e-lgr-v2 0.9095、h-lgr-v2 0.9087、e-la-plain 0.9069、h-la-plain 0.9073、h-la-rep 0.9074、h-la-channel 0.9086、h-la-diag 0.9068。Δ_E(SYSU −0.35/LEVIR +0.04cp)、Δ_Rep(+0.66/0.00cp)，全部在噪声带且方向不一致；部署 maxdiff ≤2.3e-6、binary 0。判定：LA-LGR 不进入真实训练主线，保留方法学结果。结论文档 `docs/temporary/RepH/RepH_v3_LA-LGR_结论.md`，原始 CSV `models_RepH/Simulation/LA_LGR/results/p1_results.csv`；未改 `models/`。

## 2026-12-13 RepH v4（服务器，CASA-RepH/Run4，LA-LGR-Corrected）

按 `models_RepH/docs/temporary/RepH/RepH_v4_LA-LGR.md` 实现 corrected 版：新增 `models_RepH/Code/model/layers/la_lgr_corrected.py`（统一局部回缩 `corrected_h/e`、低秩 `f≠0,g=0`、`--la-arm` 七臂 C0–C6），`casa_net.py` 合并 v3/v4 arm 表，`train_CASA.py` 放行；`tools/smoke_la_corrected.py` 12 项、`tests/test_la_lgr_corrected.py` 10 项、全套 63 测试通过；`Simulation/LA_LGR_Corrected/la_verify.py` LA1–LA5 通过（稠密/折叠 3.6e-16–2.7e-10，gradcheck 7.4e-10）；部署预算 C0 1,967,362 vs LA 1,968,082（+720 浮点）。R0 确认 Run3 `h-la-rep` 的 `u=v=0`（低秩支从未训练）；Corrected 的 A_aux 在 P1 中 0.19–0.73（已非失活）。

P1（GPU0 两槽，14 作业，23:38–02:17，8K 步/seed 2333/val-only）val probe F1：LEVIR C0 0.9065、C1 0.9089、C2 0.9084、C3 0.9076、C4 0.9066、C5 0.9087、C6 0.9061；SYSU C0 0.8084、C1 0.8066、C2 0.8054、C3 0.8089、C4 0.8088、C5 0.8101、C6 0.8044。配对差：Δtotal +0.22/+0.17 pp、Δchannel −0.24/+0.22、Δspatial +0.05/+0.44、Δgeo −0.18/+0.34、Δrep,H +0.21/+0.13、Δrep,E −0.08/+0.35、Δint +0.29/−0.22；无跨库一致 ≥0.3 pp 增益，只有空间支与同族 Rep 弱正向。部署 14/14 `maxdiff ≤1.68e-8`、binary 0。判定：P1 不进入 40K 正式确认；P2-F 留给用户决策。结论文档 `docs/temporary/RepH/RepH_v4_LA-LGR_结论.md`，原始 CSV/val probe 副本 `models_RepH/Simulation/LA_LGR_Corrected/results/server_p1/`；未改 `models/`。

## 2026-12-14 RepH v6（服务器，CASA-RepH/Run6，CTH-Rep 跨时相双曲度量）

按 `models_RepH/docs/temporary/RepH/RepH_v6_CTH-Rep_跨时相双曲度量结构重参数化_完整研究与执行方案.md` 实现并在 TAR 两级并联 CTH（32²@32ch / 16²@96ch）：新增 `models_RepH/Code/model/layers/cth_rep.py`、`cth_geometry.py`，`casa_net.py`/`train_CASA.py` 接入 `--cth-arm {e,h}-metric-{fixed,plain,rep}`、`--cth-scale-file`、init-equivalence/no-op 守卫；部署级 `CTHDeployLevel` 严格折叠为 `μ` + 每级 32 槽系数 + 1×1 evidence。仿真 `models_RepH/Simulation/CTH_Rep/`（`run_all.py`）：C1 10/10、C2 43/43（整网 FP32 fold 5.96e-8）、C3 20/20（零和 ≤1.2e-7）、C4 7/7（几何梯度非零、有限差分 1.0e-7）、C5 5/5、C6 48/48（train 1600/1728/2144，deploy +1744，compact 720，init 0、no-op 3.5e-4）；单测 `tests/test_cth.py` 15 项、全套 95 通过；S14 成本 train 2,047,125→2,048,725/2,048,853/2,049,269，deploy 1,936,834（+0.047% MAC）；P4 与 v5 逐位一致（maxdiff 0）。标定（train split）：LEVIR s1=0.7892/s2=0.5140、SYSU 0.6588/0.4120。P1（14 个 8K 任务，2 槽并发，16:24–18:56，seed 2333，val-only）val probe F1：LEVIR CTRL 0.9073、E-fixed 0.9091、E-plain 0.9086、E-rep 0.9092、H-fixed 0.9089、H-plain 0.9080、H-rep 0.9089；SYSU CTRL 0.8089、E-fixed 0.8080、E-plain 0.8119、E-rep 0.8142、H-fixed 0.8081、H-plain 0.8170、H-rep 0.8070。Δ −0.19…+0.81 pp，无跨库一致 >0.3 pp 增益；rep−plain / fixed−plain 两库方向不一致；部署 14/14 maxdiff ≤2.0e-6、binary 0；几何梯度 2.5e-4…1.2e-1（非零）。判定 NO-GO，停在 P1，不进 P2/S12。结论文档 `models_RepH/docs/temporary/RepH/RepH_v6_CTH-Rep_结论.md`，原始 CSV `models_RepH/Simulation/CTH_Rep/results/p1/`；未改 `models/`、未动主线训练。

## 2026-12-14/15 RepH v7（服务器，CASA-RepH/Run7，MCS-Rep 多尺度跨时相度量形变）

按 models_RepH/docs/temporary/RepH/RepH_v7_MCS-Rep_..._完整研究与执行方案.md 实现「共享度量空间 + 中点位移 + 单核\"加性\"折叠」：新增 models_RepH/Code/model/layers/mcs_geometry.py、mcs_rep.py（e/h × fixed/plain/rep 六臂 + 两个读出对照；部署为单核 W 乘同一 v）；casa_net.py/	rain_CASA.py 接入 --mcs-arm/--mcs-scale-file、TF32 关闭、无权重衰减分组、manifest；	ools/ 增加 calibrate_mcs.py、diagnose_cth_v7.py、profile_mcs.py；单测 	ests/test_mcs.py 8 项、全套 103 通过；仿真 Simulation/MCS_Rep/ M1–M6：170 项断言 + 129 行数值包络全过（fold fp32 2.5e-7、fp64 2.8e-14，gradcheck 等），文件 MCS_Rep/results/；scripts 在 	rain_scripts/CASA-RepH/Run7_MCSRep/。

P1（18 个 8K 任务，2 槽并发，20:27–23:42，seed 2333，val-only）：val probe F1 LEVIR CTRL 0.9070、CTH-v6 E/H 0.9081/0.9084、MCS E/H-fixed 0.9076/0.9078、MCS E/H-plain 0.9088/0.9084、MCS E/H-rep 0.9092/0.9082；SYSU CTRL 0.8068、CTH-v6 E/H 0.8112/0.8147、MCS E/H-fixed 0.8068/0.8070、MCS E/H-plain 0.8157/0.8153、MCS E/H-rep 0.8150/0.8109。部署 18/18 maxdiff ≤3.2e-6、binary 0。H>E 门与 Rep>Plain 门均不通过；仅 SYSU MCS E/H-plain +0.89/+0.86 pp（单种子 8K，LEVIR +0.17/+0.14），归因于可学习度量 W 而非双曲/rep/evidence，判为待确认发现，不进 test；结论文档 docs/temporary/RepH/RepH_v7_MCS-Rep_结论.md，CSV 副本 Simulation/MCS_Rep/results/P1_cloud/p1_summary.csv，提交 2db465e。

P2 最小确认（2026-12-15 11:05 启动，按用户指令仅用 GPU 1；12:05 起按用户要求 `SLOTS=3` 并行，pipeline 支持从 `pipeline_P2_status.json` 的 active pid 接管已在跑的任务）：24 任务 = SYSU 先（CTRL、MCS-E-plain、MCS-H-plain、CTH-v6-H-plain × seeds 2333/2334/2335）+ LEVIR 同 4 臂 × 3 seeds；40K 步从 ImageNet 预训练起、val-only；STAGE=P2 GPU=1 SLOTS=1 pipeline.py（jobs_P2.json、collect_p2.py、plot_p2.py）；状态 pipeline_P2_status.json，完成标记 P2_DONE，预计 21–22 h；提交 9df3fbe。P2 于 2026-12-16 06:58 完成（24/24，0 失败，P2_DONE）；val F1 均值：SYSU CTRL 0.80881、MCS-E-plain 0.81029(+0.15±0.42)、MCS-H-plain 0.81064(+0.18±0.38)、CTH-v6-H-plain 0.81000(+0.12±0.21)；LEVIR CTRL 0.91495、−0.04/+0.00/−0.01 pp；部署 24/24 max|Δp|≤3.2e-6、binary 0 → P2 确认门不通过，NO-GO，不进 test。汇总 results/P2_cloud/p2_{summary,means}.csv、图 Simulation/MCS_Rep/figures/p2_val_f1.png。未改 models/、未动主线训练。

## 2026-12-16 RepH v8 MidpointTAR 本地修复与验证（未上服务器）

- 按 `models_RepH/docs/temporary/RepH/RepH_v8_MidpointTAR_结论.md` §5 修复本地代码/仿真/训练脚本（见该文档 §5.6）：校准合并 Q95（`tools/calibrate_midtar.py`，每库 train 前 1024 对），`train_CASA.py` 尺度字段校验/`--protocol` 统一 v8 协议/精度实际后端/互斥前移，`tools/diagnose_midtar.py` 重建与错误分桶/梯度拆分/全量模式，新增 `tools/deploy_check_midtar.py` 独立 S0，仿真 S2–S5 判据与失败退出，Run8 目录 staging 清单/续训重试/非零退出/按种子配对汇表绘图（`run_one.sh` LF、`upload.py` 内容寻址 runtime、`pipeline.py`、`collect_p1/p2.py`、`make_table.py`、`plot_p1/p2.py`、`measure_gpu.py`、`run8_common.py`、`test_run8_scripts.py`）。
- 本地验证：`pytest models_RepH/Code/tests -q` 118 passed；`run_all.py` S1–S5 全过（S2 42/S3 591/S4 76/S5 16 行，failed=0）；Run8 unittest 7 项通过。未连接服务器、未改主线 `models/`、未启动 D0/S0/P1/P2；真实尺度与 F1 结论仍待服务器侧放行后执行。

## 2026-12-19 Run3 首次预检后的 runtime 重建（bootstrap 原因）
- 20:28 首次 bootstrap/preflight 后继续修正：models/model/layers/hyperbolic_attention.py 锚点半径改为 log 参数化；models/test_CASA.py/models/test_data_pipeline.py、Run3 validate.py/prepare.py/
un_one.py/pipeline.py/README 等修正；casa_transforms.py 增强报告区分 small/fallback/empty；train_CASA.py 补齐增强报告与 --resume 显式报错。同时发现旧远端 runtime 的 README/版本与当前源树不一致，且 prepare.py 旧逻辑会覆盖 bootstrap 的 manifest。
- 已修正 prepare.py：对已 staged runtime 重算清单并保留 bootstrap 写入的 runtime_manifest.json，不再覆盖；本地 fallback 复制 models+Run3 脚本并使用与 bootstrap 相同的 protocol/base_commit/files/count schema。
- 2026-12-19 20:50 本地重跑 models/test_CASA.py、models/test_data_pipeline.py、Run3 validate.py、prepare.py --fold-device cpu 全部通过；并发按 Run2 实测峰值配置为 DUAL_SLOTS=3（预留 ALL 10500 / WO_ATTN 10000 / WO_MCCD 10500 / BASE 9500 MiB，GPU1 预算 31583 MiB）。
- 因此归档远端 Run3 旧预检（20:28）到 Run3/archive/preflight_20261219_2028/ 并重新 bootstrap/preflight；仅使用 GPU1，不触碰 GPU0 外部任务。
## 2026-12-19 Run3 重新预检并启动 GPU1 三槽训练
- 20:50 本地重跑通过：models/test_CASA.py、models/test_data_pipeline.py、Run3 validate.py、prepare.py --fold-device cpu；部署折叠一致性 ALL/WO_ATTN/WO_MCCD/BASE 最大差 2.384e-7/2.980e-7/2.831e-7/5.960e-8；本地 fallback manifest 与 bootstrap 同 schema（protocol/base_commit/files/count，28 文件完整 SHA-256）。
- 20:51 旧远端 Run3 预检产物归档到 /home/yqwang/outputs/CASA-CD/CASA-DualStream/Run3/archive/preflight_20261219_2028/；重新 bootstrap.py：runtime 28 文件、bundle 122083 bytes、base_commit 31a7df5；20:52 远端 prepare.py --fold-device cuda 通过（仅 GPU1；readiness passed=true；slots=3；预留 ALL 10500 / WO_ATTN 10000 / WO_MCCD 10500 / BASE 9500 MiB；预检折叠最大差 4.172e-7、二值差 0；smoke 四臂通过）。
- 20:52:55 在 GPU1 启动 pipeline.py（3 槽）；当前 active：ALL/LEVIR-CD-256、ALL/SYSU-CD-256、WO_ATTN/LEVIR-CD-256；GPU1 实测进程显存约 9.00–9.64 GiB/任务，GPU1 总占用约 28.3/32.6 GiB、利用率有负载；step/loss 正常推进，AUG-BRANCH 报告已按实际分支记录（small/fallback/empty/zoom/none）。仅使用 GPU1，GPU0 的无关外部进程未触碰。Run3 尚无正式 TEST RESULTS/指标，结束后按项目流程归档。

## 2026-12-20 Run3 8/8 完成、GFLOPs 实测与归档
- 服务器训练 2026-12-19 22:50:38 启动 → 2026-12-20 09:45:41 完成，GPU1 三槽并行，8/8 成功 failed=[]，总 10h55m；每任务仅 1 个完整 TEST RESULTS 块，部署折叠最大差 1.311e-6、二值差 0；`selection_split=val`、`independent_test=true`、test 主阈值 0.5。
- 正式 F1（LEVIR / SYSU）：ALL 90.35 / 82.30，WO_ATTN 90.25 / 82.26，WO_MCCD 90.43 / 80.48，BASE 90.16 / 81.16。SYSU ALL 最高，ALL−WO_ATTN +0.039、ALL−WO_MCCD +1.821、ALL−BASE +1.145 pp；LEVIR ALL 90.35 低于 Run2 ALL 90.59，未过预设门槛；单 seed 无显著性与 WHU/CDD 端到端结果。
- 部署 GFLOPs（fvcore 支持算子口径、1 MAC=1 FLOP、服务器 GPU1）：ALL 0.9566、WO_ATTN 0.9423、WO_MCCD 0.9640、BASE 0.8781。训练/部署参数：ALL 与 WO_MCCD 1.993124/1.955480、WO_ATTN 1.988943/1.951364、BASE 1.953740/1.916161。
- 归档：xlsx 565 行（564 条正式数据，含 Run3 8 行与 FLOPs 回填）；Run3 TXT 快照（14 个源码文件 + 564 行指标）已更新；根 README、models/README、train_scripts/CASA-DualStream/Run3/README、Run3 方案 §7/§8、AGENTS.md §0 已同步；本轮代码/文档/快照提交并推送 GitHub。

## 2026-12-20 Run4 审核修复、服务器预检与 GPU1 启动
- 按用户评审意见修复 Run4：`train_CASA.py` 修正部署 `max_diff` 汇总与 `elapsed_seconds` 续训累计；增强计数与 elapsed 从 checkpoint 恢复；`module_config`/README 的 MCCD 公式改为 S2/S3 两个独立 32 通道 RMSNorm 组再乘 `r_d`/`r_p`、S4 使用联合半径；`WO_MCCD` 继承同数据集 `ALL/calibration_decision.json`；`pipeline.py --resume` 识别 exec 后的 `train_CASA.py` 子进程；默认训练前向不再计算 evidence 对照，仅 `evaluate_variants` 显式开启。
- 本地 `models/test_CASA.py`、`models/test_data_pipeline.py`、Run4 `validate.py`、`prepare.py --fold-device cpu` 全部通过；四臂折叠最大差均 ≤3.0e-7（≤2e-4）。
- 服务器 `bootstrap.py` 上传 Run4 runtime（base_commit `1d64a27`，28 文件，bundle 159650 bytes）；仅在物理 GPU1 执行 `prepare.py --fold-device cuda` 预检通过（四臂 smoke、折叠 ≤3.3e-7、逐图评估、readiness passed=true）。
- 2026-12-20 22:21 在 GPU1 启动 `pipeline.py` 三槽训练（预留 ALL 10500 / WO_ATTN 10000 / WO_MCCD 10500 / BASE 9500 MiB）；当前 active：ALL/LEVIR-CD-256、ALL/SYSU-CD-256、WO_ATTN/LEVIR-CD-256；GPU1 约 28.6/32.6 GiB，GPU0 外部任务未触碰；三日志已推进到 step=100 且 loss 正常下降。尚无正式 Run4 指标；训练结束后再按流程收集、测 GFLOPs 与归档。

## 2026-12-21 Run4 8/8 完成、部署 GFLOPs 实测与正式归档
- 服务器 Run4 于 2026-12-20 22:21 → 2026-12-21 09:46（约 11h25m）在 GPU1 三槽并行完成 8/8（`failed=[]`），所有正式训练日志各含 1 个完整 TEST RESULTS 块；`selection_split=val`、`independent_test=true`、test 主阈值 0.5。GPU0 外部任务全程未触碰。
- 正式 F1（LEVIR / SYSU）：ALL 90.82 / 80.51，WO_ATTN 90.73 / 81.29，WO_MCCD 90.75 / 80.46，BASE 90.66 / 81.12。SYSU WO_ATTN 最高；ALL 较 WO_ATTN −0.777 pp、较 BASE −0.613 pp、较 WO_MCCD +0.052 pp，本轮不支持 Run4 结构在 SYSU 有正收益。ALL 外部证据校准：LEVIR val 0.912662 vs 0.912559→选择系数 1.0（test 90.82 不变）；SYSU val 0.805118 vs 0.808957→选择 0.75（test ALL 80.82、WO_MCCD 继承后 80.65）。相对 Run3 同名臂 LEVIR +0.32～+0.50 pp，SYSU ALL −1.79、WO_ATTN −0.97 pp；单 seed、跨轮配方混杂，不能单组件归因；WHU/CDD 未做 Run4 端到端训练。
- 训练/部署参数：ALL 与 WO_MCCD 1.993124M/1.955480M，WO_ATTN 1.988943M/1.951364M，BASE 1.953740M/1.916161M。服务器 `Run4/analysis/flops/run4_deploy_flops.json`（fvcore 0.1.5.post20221221、switch_to_deploy、FP32、batch=1、两期 1x3x256x256、1 MAC=1 FLOP、仅支持算子）部署 GFLOPs：ALL 0.9566、WO_ATTN 0.9423、WO_MCCD 0.9640、BASE 0.8781，与 Run3 同名臂一致；unsupported_count 25/17/23/4。
- 已下载 8 组结果与评估产物并生成 `comparison.md/json`（85 个产物）；`experiment_metrics.xlsx` 572 条数据行（Run4 8 行，含 Params/Trainable/FLOPs），非空 FLOPs 119 行（Run2 8 行按 0.9535/0.9392/0.9609/0.8781 回填，Run3 与 Run4 各 8 行）；Run4 TXT 快照 14 源码 + 572 指标行、119 非空 FLOPs 与 xlsx 对齐。
- 已同步根 README（Run3 改上一轮主线 + 新增 Run4 节）、Run4 方案 §10、`models/README.md`、`train_scripts/CASA-DualStream/Run4/README.md`、`AGENTS.md` §0（Run4 当前主线；14 源码快照）和本 STATE；最终提交并推送 GitHub 后工作区保持 clean。Run4 已完成，不重复启动。

## 2026-12-21 Run5 GHPA/两库方案实现、本地预检与文档同步（尚未上机）
- 按 [Run5 方案](docs/temporary/CASA-DualStream/Run5/DualStream_Run5_GHPA与两库训练方案.md) 将 `models/` 工作树更新为 Run5（协议 `casa_dualstream_run5_v1`）：`hyperbolic_attention.py` 保留 Run4 成对注意力对照，并新增 Run5 联合 17 路（8 正原型 + 8 负原型 + 零值中性项）检索，提供 `joint_tied`（正负共享空间坐标）与 `joint_free`（正负独立坐标）两变体；`casa_net.py` 四臂切换到 `WO_ATTN / R4_SUP / TIED / ALL`，四臂均保留 MCCD-GP 与 DCR；`train_CASA.py` 改为 Run5 主损失（注意力臂 z1/z0 = 0.8/0.2 + 其余尺度 + guide 0.1；WO_ATTN 仅四尺度）、两库 EMA（decay .997, step 200 起，按 val F1@0.5 与 online 选优，平局保留 online）、不设独立 evidence 监督/校准；`casa_transforms.py` 加入 SYSU 前景点裁剪与 LEVIR 目标裁剪并保留互斥增强配置。
- 四臂实测参数：`WO_ATTN` 1,988,943 / 部署 1,951,364；`R4_SUP` 1,993,124 / 1,955,480；`TIED` 1,993,144 / 1,955,500；`ALL` 1,993,112 / 1,955,468。部署折叠最大差 2.384e-7～2.980e-7（≤2e-4，二值差 0）；MCCD/注意力/S4 能量守卫均输出不同，替换层梯度非零。
- 已填充 `train_scripts/CASA-DualStream/Run5/` 11 个脚本/README：8 job = 四臂 × LEVIR/SYSU，seed 2334，val 选模，`DUAL_SLOTS=3` 与 Run3/Run4 三槽显存预算（ALL/R4_SUP/TIED 10500 MiB、WO_ATTN 10000 MiB、HEADROOM 1024 MiB，仅物理 GPU1）；`validate.py` 覆盖四臂参数/折叠/no-op/梯度/EMA/增强计数往返/嵌套 runtime 路径/旧接口清理，CPU `prepare.py --fold-device cpu` 生成本地 `outputs/CASA-DualStream/Run5/runtime` 并写逐文件 SHA-256 manifest（28 文件与当前源一致）。
- 本地检查全部通过：`models/test_CASA.py`、`models/test_data_pipeline.py`、`train_scripts/CASA-DualStream/Run5/validate.py`、`train_scripts/CASA-DualStream/Run5/prepare.py --fold-device cpu`；`validate.py` 四臂守卫 loss：WO_ATTN 6.1013、R4_SUP 6.1434、TIED 6.5583、ALL 6.3069。HTTP/服务器未上传、Run5 尚未做 GPU 预检/训练、无正式指标与 GFLOPs。
- 文档已同步：根 `README.md` 顶部说明当前 `models/` 工作树为 Run5 待上机、最近完成主线仍为 Run4；`models/README.md` 与 `models/SOURCES.md` 已改为 Run5 结构/参数/开关与来源；`train_scripts/CASA-DualStream/Run5/README.md` 更新四臂与预检状态；Run5 方案顶部与 §7 增补实现/参数/本地检查状态（正式结果/GFLOPs/服务器预检仍待上机后回填）；`AGENTS.md` §0/工作约定/历史索引已标明 Run5 为当前工作树、Run4 为最近完成主线。

## 2026-12-21 Run5 方案复核修补（本地验证完成，未上机）

- 对照 Run5 方案补齐六项：`prepare.py` 现有 staged runtime 重算逐文件 SHA-256 并与 `runtime_manifest.json` 的协议/数量/文件集核对（缺/多/改动/协议不符 `SystemExit`），未 staged 才复制并写 manifest；`fold_on_device` 复用训练同源严格 FP32 `verify_deployment` 并输出 `per_scale_max_diff`/二值差；`readiness.json` 的 `independent_test=(SELECTION=="val")`；`config.PLAN_JOB_IDS` 记录方案 §6 的 01–08 映射并在 `validate.py` 断言；`train_CASA.py` 新增 `track_bests` 保留 online/EMA 各自最佳 epoch/val F1 并写入 checkpoint/`operating_point.json`/`evaluation_manifest.json`/`result.json`，续训 `restore_track_bests` 校验与全局 best 一致；续训 `restore_resume_augmentation_counts` 对已有 `augmentation_report.json` 与 checkpoint 累计计数交叉核对。
- 新增/更新测试：`models/test_CASA.py` 的 `test_track_best_selection_and_resume_report_validation`（同轨/跨轨 best、同分更晚 epoch、旧格式恢复、坏数据、winner 不一致、报告匹配/不匹配）；`models/test_data_pipeline.py` 已有报告 writer/reader 回归；`validate.py` 增加编号映射断言。`models/test_CASA.py`、`models/test_data_pipeline.py`、`Run5/validate.py` 全部通过；四臂折叠最大差 `WO_ATTN/R4_SUP/TIED` 2.384e-7、`ALL` 2.980e-7，二值差 0；guard/gradient/EMA 全部通过。
- 重建本地 `outputs/CASA-DualStream/Run5/runtime` 并重跑 `prepare.py --fold-device cpu` 通过（28 文件、四臂 smoke、fold 2.384e-7–2.980e-7）。另以临时副本测试 staged runtime：正常核对通过，篡改文件/额外文件/协议错误均被拒绝。
- 文档已同步：`train_scripts/CASA-DualStream/Run5/README.md`、`models/README.md`、Run5 方案 §6/§7.1、根 `README.md` 顶部与 `AGENTS.md` §0；仍**未上传服务器、未 GPU 预检、未启动 Run5 训练**，无 Run5 正式指标/GFLOPs。

## 2026-12-21 Run5 上传服务器与 GPU1 排队等待 xymao

- 本地 `git status` clean 后执行 `python train_scripts/CASA-DualStream/Run5/bootstrap.py`：远端探测 `torch 2.14.0+cu132`、CUDA 13.2、RTX 5090；打包上传 runtime（base commit `94a7cc2`，28 文件，bundle 165,869 bytes），远端配置自查 `8 jobs`、`GPUS=(1,)`、`ARM_ORDER=(WO_ATTN,R4_SUP,TIED,ALL)`；输出根 `/home/yqwang/outputs/CASA-CD/CASA-DualStream/Run5`，checkpoint 目录 `/share_datasets/yqwang/checkpoints/CASA-CD/CASA-DualStream/Run5`。上传时远端尚无 `readiness.json`。
- 服务器当前 $18:14–18:20$ GPU0 为 bqwang 外部任务（PID 3365163，约 25.5GB，不动）；GPU1 为 xymao 外部实验 `python3 -u workspace/DMRF-UNet_v2_aug.py`（PID 1878242，已运行约 15,500 秒，占用约 30.4GB / 32.6GB，仅剩约 1.6–2.1GB），不触碰其进程。
- 已上传输出根脚本 `/home/yqwang/outputs/CASA-CD/CASA-DualStream/Run5/wait_and_start.sh`（本地副本 `outputs/CASA-DualStream/Run5/wait_and_start.sh`，git 忽略），由 `launch_remote.py` 后台启动，等待器 PID `295273`，日志 `wait_start.log`：每 30 秒检查 GPU1；仅当 GPU1 无计算进程且 `memory.free >= 30000 MiB` 时执行 `CUDA_VISIBLE_DEVICES=1 python prepare.py --fold-device cuda`，成功后 `exec python pipeline.py`（`DUAL_SLOTS=3`，仅物理 GPU1，调度器按显存预算尽量并行）。截至 18:20 日志反复显示 `gpu1_free=1648MiB busy=1878242`，等待中；尚未生成远端 `readiness.json`，Run5 训练未开始。
- 待等待器触发后先查 `wait_start.log`、`readiness.json`、`scheduling.json` 与 `pipeline_status.json`，确认服务器 GPU 预检通过且实际并行符合预期；如预检失败先保留日志定位，不重复启动。

## 2026-12-22 Run5 服务器预检、8 组训练完成与归档

- 排队等待器（PID 295273）于 2026-12-21 20:37:15 触发：GPU1 外部实验结束后，`prepare.py --fold-device cuda` 预检通过（四臂 smoke、guide/EMA、折叠最大差 2.68e-7–2.98e-7、二值差 0），随即 `pipeline.py` 启动（`DUAL_SLOTS=3`，仅物理 GPU1；显存预留 `WO_ATTN` 10,000、`R4_SUP`/`TIED`/`ALL` 各 10,500 MiB，`HEADROOM=1024`）。2026-12-22 08:30:41 8 组全部完成（`pipeline_status.json` status=`complete`、`failed=[]`，墙钟约 11h53m；LEVIR 40,182 步、SYSU 40,125 步）；每任务 1 个完整 `TEST RESULTS` 块，正式 test 折叠最大差 4.77e-7–1.37e-6、二值差 0，逐图 TP/FP/FN 在 `per_image_cm.npz`。
- 正式 test F1（LEVIR / SYSU）：`ALL` 90.98 / 81.93，`R4_SUP` 90.92 / 81.53，`TIED` 90.81 / 81.56，`WO_ATTN` 90.76 / 82.38（`selection_split=val`、`independent_test=true`、主阈值 0.5）。LEVIR 四臂极差 0.225 pp；SYSU `WO_ATTN` 最高，`ALL−WO_ATTN −0.446`、`R4_SUP−WO_ATTN −0.842`、`ALL−R4_SUP +0.396`、`ALL−TIED +0.368`、`TIED−R4_SUP +0.028`（pp）。单 seed 下本轮不支持联合双曲注意力/自由原型有可辩护净收益；两库均未达本轮阶段目标（LEVIR 91%、SYSU 83%）。相对 Run4 同名 `ALL`：LEVIR 90.82→90.98（+0.162 pp）、SYSU 80.51→81.93（+1.422 pp），跨轮且配方混杂，仅作参考。
- 选模来源/最佳 epoch：LEVIR `ALL` EMA(132)、`R4_SUP` EMA(105)、`TIED` online(150)、`WO_ATTN` EMA(142)；SYSU 四臂均为 online：`ALL`(7)、`R4_SUP`(8)、`TIED`(8)、`WO_ATTN`(12)。部署 GFLOPs（服务器 CPU fvcore 支持算子口径，`1 MAC=1 FLOP`）：`ALL`/`TIED`/`R4_SUP` 0.9566、`WO_ATTN` 0.9423；`unsupported_count` ALL/R4_SUP/TIED/WO_ATTN = 21/25/22/17。
- 归档：`tools/download_training_results.py --tag CASA-DualStream --run Run5` 下载 84 个产物；`comparison.md/json` 生成 8 组配对差；`run5_deploy_flops.json` 下载到本地 `outputs/CASA-DualStream/Run5/analysis/flops/`；`experiment_metrics.xlsx` 重建并回填 Run5 8 行 FLOPs（580 条数据行、127 行非空 FLOPs）；TXT 快照 `docs/temporary/CASA-DualStream/Run5/models_and_metrics_CASA-DualStream_Run5.txt` 为 14 源码 + 580 指标行、127 行非空 FLOPs。已同步根 `README.md`、`models/README.md`、`train_scripts/CASA-DualStream/Run5/README.md`、Run5 方案（§8 正式结果与结论）、`AGENTS.md` 与本节 STATE。Run5 已完成，不重复启动。

## 2026-12-22 Run6 GHPA 局部优化与两库训练方案实现、本地预检与文档同步（尚未上机）
- 按 [Run6 方案](docs/temporary/CASA-DualStream/Run6/DualStream_Run6_GHPA优化与两库训练方案.md) 将 `models/` 工作树更新为 Run6（协议 `casa_dualstream_run6_v1`）：MobileNetV2 四尺度 → MCCD-GP（五臂均保留）→ 可关闭的 GHPA-R6（`WO_ATTN` 关闭整条注意力/guide；`R6_QNORM` 归一化查询方向 `unit(W_M Mhat)`/`unit(|W_D Dhat|)` 后乘有界可学习半径（初值 1.0、clamp ±1.5、差异流再乘能量半径 `r_s`）；`R6_MATCH` 加每尺度逆温度 β（初值 1、clamp exp(±ln4)）与中性先验 b=2·tanh(raw/2)（初值 0）；`R6_SCALE` 加每尺度证据权重 `w=softmax(scale_logits)`（初值 1/4）；`ALL` 与 `R6_SCALE` 同参数、仅训练损失加 `0.1 L_ev`（四尺度证据 BCE 上采样，无新增推理参数/分支）；17 项联合 softmax 读出不变）→ DualStreamFusion → DCR。训练配方沿用 Run5：AdamW、两库 EMA（decay .997、step 200 起、online/EMA 各自最佳）、val 选模、深监督权重/编码器倍率、互斥增强、无旧外部证据校准链。
- 五臂实测参数（训练/部署）：`WO_ATTN` 1,988,943 / 1,951,364；`R6_QNORM` 1,993,112 / 1,955,468；`R6_MATCH` 1,993,120 / 1,955,476；`R6_SCALE`、`ALL` 1,993,124 / 1,955,480。`validate.py` 部署折叠最大差五臂均 2.384e-7，`prepare.py` CPU 预检 `WO_ATTN` 2.980e-7、其余四臂 2.682e-7（均 ≤2e-4，二值差 0）；MCCD/注意力/尺度能量等 no-op 守卫输出不同，替换层梯度非零。诊断含每尺度 `evidence_mean` 与双曲原型距离/方向。
- 已填充 `train_scripts/CASA-DualStream/Run6/` 11 脚本/README：10 job（5 臂 × LEVIR/SYSU，`PLAN_JOB_IDS` 01–10），seed 2334，`DUAL_SLOTS=3`，仅物理 GPU1，显存预算 `WO_ATTN` 10,000 MiB、其余 10,500 MiB、`HEADROOM=1024`；`validate.py` 覆盖 Run6 CLI/参数/损失/守卫/折叠/EMA/增强/公式回归；`prepare.py` 支持 staged runtime 逐文件 SHA-256 核对、严格 FP32 fold、smoke 与 readiness；README 明确尚未上传/GPU 预检/训练。
- 本地验证全部通过（2026-12-22）：`models/test_CASA.py` → `CASA-DualStream Run6 model tests PASS`；`models/test_data_pipeline.py` PASS；`Run6/validate.py` → `[VALIDATE] CASA-DualStream Run6 audit passed`；`Run6/prepare.py --fold-device cpu` → `[READY] ... 5 arms, 10 jobs on GPUs (1,)`，本地 runtime 28 文件；smoke loss `WO_ATTN` 6.4867、`R6_QNORM`/`R6_MATCH`/`R6_SCALE` 6.7916、`ALL` 6.8620。运行本地 prepare 时设置 `DUAL_ROOT` 指向工作区 `outputs/CASA-DualStream/Run6`，避免默认服务器路径写入盘符根目录。
- 文档已同步：根 `README.md`（顶部当前树=Run6 待上机、最近完成主线=Run5；新增 Run6 当前工作树小节）、`models/README.md`、`models/SOURCES.md`、`train_scripts/CASA-DualStream/Run6/README.md`、Run6 方案顶部与 §6/§8、`AGENTS.md` 顶部/§0/§1/§2/§3/§9/§10/§11。**尚未上传服务器、未做 GPU 预检/正式训练，无 Run6 正式指标与实测 GFLOPs**；Run5 归档 runtime 保持冻结不动。

## 2026-12-22 Run6 审核意见修订：代码/方案/测试清单同步与本地预检（仅本地，未上传/训练）

- 按用户审核意见 `docs/temporary/CASA-DualStream/Run6/Run6_方案与代码审核意见.txt` 修订 Run6（未动服务器、Run5 冻结 runtime 未动、未上传/未训练）：
  - `models/model/layers/hyperbolic_attention.py`：查询方向 `unit(W_M∩Mhat)`/`unit(|W_D∩Dhat|)` 按通道归一化（替代按图幅宽度归一化）；原型初始化恢复 Run5 语义（`N(0,1/16)` 抽样后逐原型归一到单位长度，前向不归一化）；诊断增加内容平衡、条件熵/P0/正负质量与同次前向配对；证据权重/`L_ev` 对 `scale_logits` 无梯度、保留 `R6_MATCH` 的 β/b 校准、17 路联合 softmax 与 MCCD-GP/DCR 不变。
  - `models/train_CASA.py`：固定 val 批与同一 online/EMA 模型前向收集诊断（不再混批/混模型）；证据权重默认来源与 `DEFAULT_EVIDENCE_WEIGHT/requested/active` 元数据；`R6_MATCH` 元数据补全；`last_epoch_val_f1` 保存/恢复；`restore_resume_augmentation_counts` 从 checkpoint 重建报告并校验；训练循环减少每步 GPU 同步；`reconcile_module_diagnostics` 保留已完成轮并去重；`build_module_config` 记录 `evidence_weight_source` 与每臂描述。
  - `models/test_CASA.py`：新增/扩展原型单位范数初始化、Tied/LoRA? 17 项联合 softmax/units、条件熵/P0/正负质量/配对 TP-FP-FN-TN/内容平衡、非均匀实际训练目标、L_ev 梯度、run6 元数据、恢复/诊断 schema 等回归，全部通过。
  - `train_scripts/CASA-DualStream/Run6/{prepare,validate,pipeline,compare,collect_results,README}.py/.md`、`tools/{download_training_results,extract_metrics_to_excel}.py`：准备支持真实两库与 `--allow-synthetic-data` CPU 接线；`validate` 覆盖 Run6 回归；`prepare` 记录 smoke/fold/real_data_checked 且本地合成明确标记；`pipeline` 完成校验扩展到 Run6 结果/manifest/per_image_cm/evaluation 覆盖；下载后缀补齐、Excel 重建保留历史/已有 FLOPs；新增 `tools/tests/test_extract_metrics_flops.py`。
  - 文档同步：根 `README.md`（顶部/工作树节）、Run6 方案、`models/README.md`、Run6 README、AGENTS §0/§10/§11；按审核意见撤回“归一化必然降低归一化前固定方向冗余”的错误外推，明确证据幅度非 F1 因果量，主候选为 `R6_SCALE`，`ALL` 作为 L_ev 辅助监督三角对照。
- 2026-12-22 本地验证全部通过：`models/test_CASA.py`、`models/test_data_pipeline.py`、`Run6/validate.py`、`tools/tests/test_extract_metrics_flops.py`；`prepare.py --fold-device cpu --allow-synthetic-data`：5 arms × 2 datasets=10 jobs、runtime 28 文件、smoke `WO_ATTN 6.6083/6.5363`、`R6_QNORM/R6_MATCH/R6_SCALE 6.9152/6.8390`、`ALL 6.9853/6.9090`（L_ev 0.7008/0.7005）、fold maxdiff `WO_ATTN 2.682e-7`、其余 `2.384e-7`、二值差 0，`readiness.passed=true` 但 `real_data_checked=false`（仅本地合成夹具，不是服务器真实数据/CUDA 预检）。
- 尚未上传 runtime、未做服务器 GPU 预检、未启动 Run6 正式训练，无 Run6 正式指标/实测 GFLOPs；本地验证与文档同步完成后提交并推送（以 `git log -1` 为准）。Run5 8/8 归档不受影响。

## 2026-12-23 Run6 复审意见修订、验证、提交上传与 GPU1 等待

- 按用户指令（m11801：按复审意见修改好后，把 Run6 10 组在 GPU1 排队；等 xymao 实验结束后上，能并行就并行）与 `docs/temporary/CASA-DualStream/Run6/Run6_方案与代码复审意见.txt` 完成第二轮本地修订：
  - `models/train_CASA.py`：`fused_counts` 改为 `removeprefix("fused_")` 保留 `cm_` 键；真实数据 smoke 走 `C.PRETRAINED` 与正式首步学习率；逐图结果写读 `per_image_cm.npz`/`evaluation_manifest.json` 用正式逻辑（val 校验，test 仅检查入口）；`paired_evidence_statistics` z0/fused TN + 图像均值；训练诊断 loss 标 online 轮均值；`last_epoch_val_f1` 续训恢复；`reconcile_module_diagnostics`；`selection_split=test` 注记；`guide_objective/evidence_objective` 按实际权重（含显式 0）；`config.py` 默认证据权重引用 `EVIDENCE_WEIGHT`。
  - `train_scripts/CASA-DualStream/Run6/{bootstrap,collect_results,compare,pipeline,prepare,config,run_one}.py`：bootstrap 固定服务器 `REMOTE_ROOT`，不继承本地 `DUAL_ROOT`；compare 缺失/未开始保留并报错，不把缺失掩盖为 {}；只接受完整 10 组，F1 用 result.json 全精度、六指标 JSON↔日志一致、解析最后完整 TEST 块；主对比增加 `r6_scale_vs_wo_attn`；collect 用本轮 source archive 解出的模型调 `models_to_txt.py`、只在完整后生成 Excel/TXT；prepare 逐图写读与 `server_ready`（real_data+cuda 且无 smoke 失败），pipeline 同口径完整性检查；`tools/extract_metrics_to_excel.py` 保留历史 FLOPs、`tools/tests/test_extract_metrics_flops.py` 加入测试。
  - `models/test_CASA.py`、`models/test_data_pipeline.py` 与 `tools/tests` 等本地全部通过（`models/test_CASA.py`、`models/test_data_pipeline.py`、`Run6/validate.py`、18 项工具测试）；以独立运行时副本在 `.tmp/run6_preflight_20261223` 跑 `prepare.py --fold-device cpu --allow-synthetic-data` 通过：5 arms、10 jobs、runtime 28 文件、fold maxdiff `WO_ATTN 2.682e-7`、其余 `2.384e-7`、二值差 0，`real_data_checked=false`、`server_ready=false`。
  - 文档同步：根 `README.md`、`models/README.md`、Run6 方案（§1–§8 更正、`--allow-synthetic-data` 本地限制、上传/队列状态）、Run6 README、AGENTS；数学/统计表述按复审收窄（单 seed 非显著性、SYSU 目标保住 recall 前提下减误报、`b=2·tanh`/β 公式、0.8/0.2 为最高尺度拆分、5 尺度 GHPA、不作为准确率/因果证据等）。
- 本地提交并推送 `e185190`（Fix Run6 review findings and align docs/validation；含 15 文件：README、Run6 方案、复审 TXT、models README/test/train、tools extract、Run6 的 README/bootstrap/collect/compare/config/pipeline/prepare/run_one）。`git diff --check` 通过。
- 执行 `python train_scripts/CASA-DualStream/Run6/bootstrap.py`：远端 `torch 2.14.0+cu132`/CUDA 13.2/RTX 5090；上传 Run6 runtime 成功（base commit `e185190`、28 文件、bundle 221,781 bytes，输出根 `/home/yqwang/outputs/CASA-CD/CASA-DualStream/Run6`）；上传时远端无 `readiness.json`，Run5 runtime 保持冻结未覆盖。
- 本地生成并上传 `outputs/CASA-DualStream/Run6/wait_and_start.sh` 到远端 Run6 根，通过 `outputs/remote_cmds/launch_remote.py` 启动；远端日志 `wait_start.log` 2026-12-23 02:34:09 显示 `[ARMED ...] pid=4015025`、`[WAIT] gpu1_free=1648MiB busy=980226`（xymao 外部 GPU1 任务占用约 30.4GB，不触碰；GPU0 bqwang 外部任务亦不动）。等待器每 30s 检查，GPU1 空闲（无计算进程且 free≥30000 MiB）后执行 `CUDA_VISIBLE_DEVICES=1 python prepare.py --fold-device cuda`（真实数据+CUDA 预检），通过才 `exec python pipeline.py`（`DUAL_SLOTS=3`、仅物理 GPU1，按显存预算尽量并行）；失败保留日志退出不重复排队。
- 当前状态：Run6 已上传并等待 GPU1；**尚未生成远端 `readiness.json`、尚未完成 GPU 预检、尚未启动正式训练**，无 Run6 正式 TEST/GFLOPs。文档与 STATE 更新将追加提交推送；等待器触发后先查 `wait_start.log`、`readiness.json`、`pipeline_status.json`、`scheduling.json`，确认通过/并行后再收集结果并归档。

## 2026-12-23 Run6 正式 10 组完成、结果收集修正与归档

- 等待器在 GPU1 外部任务结束后触发：2026-12-23 05:13:50（UTC+8）真实数据 CUDA 预检通过（`readiness.json`: `passed=true`、`real_data_checked=true`、`server_ready=true`、`fold_device=cuda`、10 jobs；LEVIR train/val/test 7,120/1,024/2,048，SYSU 12,000/4,000/4,000），随即启动 `pipeline.py`（`DUAL_SLOTS=3`、仅物理 GPU1）。10/10 于 21:04:24 完成（05:13:50–21:04:24，墙钟 15h50m34s），每任务恰好 1 个完整 `TEST RESULTS` 块、`exit_code=0`；逐图 `per_image_cm.npz`、`evaluation_manifest.json`、`run_manifest.json`、`result.json`、`deploy_check.json` 齐全；部署折叠最大差 3.58e-7–1.13e-6、二值差 0（≤2e-4）。训练与等待期间未触碰 GPU0 / xymao 外部进程。
- 发现并修复收集链路问题：远端 runtime `e185190` 的旧 `compare.py` 因 `validate_job` 顶层取 `manifest.get("protocol")`，而实际 `run_manifest.json` 协议在 `manifest["config"]`，把 10 个 `exit_code=0` 任务记入 `pipeline_status.json` 的 failed（`failed=[]` 不可据此判断本轮失败）；当前工作树已修复协议校验（兼容实际 `config.protocol` 并核对 result 一致性）及 F1 百分点显示（由原始 F1 一次四舍五入到两位，避免先截三位再显示导致 R6_MATCH 90.98→90.99 的错误）。不修改冻结 runtime、不重跑队列；下载产物用当前工作树 `compare.py` 复核：`complete=true`、`issues=[]`。`pipeline_status.json` 历史 bug 记录仍保留在冻结远端产物中。
- 正式 test 指标（`selection_split=val`、`independent_test=true`、test 主阈值 0.5；完整 TEST RESULTS 块；LEVIR/SYSU）：`WO_ATTN` F1 90.79184/81.75478、`R6_QNORM` 90.78831/81.68573、`R6_MATCH` 90.98510/81.69294、`R6_SCALE` 90.90172/81.70443、`ALL` 90.77723/81.52847。显示两位：LEVIR `WO_ATTN` 90.79、`R6_QNORM` 90.79、`R6_MATCH` 90.99、`R6_SCALE` 90.90、`ALL` 90.78；SYSU `WO_ATTN` 81.75、`R6_QNORM` 81.69、`R6_MATCH` 81.69、`R6_SCALE` 81.70、`ALL` 81.53。同轮配对差（LEVIR/SYSU，pp）：`ALL−WO_ATTN` −0.015/−0.226；`ALL−R6_SCALE` −0.124/−0.176；`ALL−R6_QNORM` −0.011/−0.157；`R6_SCALE−WO_ATTN` +0.110/−0.050；`R6_SCALE−R6_MATCH` −0.083/+0.011；`R6_MATCH−R6_QNORM` +0.197/+0.007；`R6_QNORM−WO_ATTN` −0.004/−0.069。两库极差约 0.208/0.226 pp；SYSU 各注意力结构臂均未超过 `WO_ATTN`；LEVIR `R6_MATCH` 最高但单 seed 小差异不作显著结论；`ALL` 证据辅助未超过 `R6_SCALE`；仅 LEVIR/SYSU、单 seed 2334，两库均未达阶段目标（91%/83%），不作机制因果/显著性结论。
- 最佳轮/选模来源：LEVIR `WO_ATTN` ema@114（val F1 .91323）、`R6_QNORM` online@156（.91380）、`R6_MATCH` ema@136（.91188）、`R6_SCALE` ema@107（.91270）、`ALL` online@112（.91366）；SYSU `WO_ATTN` ema@12（.81284），`R6_QNORM`/`ALL` online@7（.81312/.81361），`R6_MATCH`/`R6_SCALE` online@8（.81367/.81170）。
- 实测部署 GFLOPs（服务器 `casacd`、`fvcore==0.1.5.post20221221`、`switch_to_deploy()`、FP32、batch=1、两期 1×3×256×256、1 MAC=1 FLOP、fvcore 支持算子口径）：`WO_ATTN` 0.942338，`R6_QNORM`/`R6_MATCH`/`R6_SCALE`/`ALL` 0.956617；`unsupported_count` 17/21/22/23/23。`run6_deploy_flops.json` 已同步本地 `outputs/CASA-DualStream/Run6/analysis/flops/`。训练/部署参数：WO 1,988,943/1,951,364；QNORM 1,993,112/1,955,468；MATCH 1,993,120/1,955,476；SCALE/ALL 1,993,124/1,955,480。输出/权重保留在服务器和本地 outputs，不入 git。
- 结果收集与归档：`download_training_results.py` 下载 10 组共 125 个产物；工作树修复后 `compare.py` 生成 `comparison.json/.md`（10/10 complete、issues=[]、七组配对差）；`experiment_metrics.xlsx` 已写 590 条数据行、137 行含 FLOPs（Run6 10 行完整指标/参数/GFLOPs）；Run6 TXT 快照 `docs/temporary/CASA-DualStream/Run6/models_and_metrics_CASA-DualStream_Run6.txt` 为 14 个源码文件 + 590 指标行（且快照标题/FLOPs 非空）；根 `README.md`、`models/README.md`、Run6 `README.md`、Run6 方案 §8.1（正式结果/表格/GFLOPs/限制/归档）、`AGENTS.md` §0/§1/§3/§9/§10/§11 已同步，状态均改为 Run6 10/10 完成并归档。未覆盖 Run5/Run6 runtime，Run6 runtime `e185190` 冻结。
- 本地复验与提交：改动完成后复跑 `models/test_CASA.py`、`models/test_data_pipeline.py`、`tools/tests`（18 项）、`Run6/validate.py` 并同步最终状态；提交前核对 git diff/status，仅提交源码、脚本、说明文档、指标表与 Run6 快照，不提交 outputs/权重；提交并推送后工作区 clean，最终提交以 `git log -1` 为准。后续不要重复启动本轮队列；若重跑/复测使用新 runtime 并重新预检。

## 2026-12-24 Run7 固定阈值 F1 优化与两库训练方案：本地实现与验证（未上机）

- 按 Run7 方案完成当前 `models/` 工作树：四臂 B/L/E/H，共享 MobileNetV2 四尺度编码器、MCCD-GP（Run3 式 4 层、gated difference propagation，移除 Run6 GHPA/Run5 联合检索/能量半径模块）、`DualStreamFusion`、DCR；每臂可选 S2/S3 `TemporalInteraction`（L 局部双时相残差；E 加欧氏 8x8 池化压缩 KV 分组检索；H 用同一权重做三步 κ=1 Lorentz 负曲率平行移动；E/H 无独立 Q/K/V 投影，w_loc/w_ctx 零初值）。`--rank-weight 0.05` 为 *_R 任务的训练期排序损失（8x8 块难例排序，不增模型参数）。数据/训练入口已切 Run7 协议 `casa_dualstream_run7_v1`，覆盖四库数据配置、四臂 CLI、深监督权重、encoder lr mult、EMA/val 选模、逐图/manifest/部署折叠检查；旧 `models/model/layers/hyperbolic_attention.py` 及 `layers/__init__.py` 已从当前工作树删除（Run6 归档保留 git 历史）。
- 四臂训练/部署参数（本地实测）：B 1,988,943/1,951,364；L 2,052,687/2,014,980；E/H 2,058,831/2,021,124。部署差异来自 ConvBNSiLU 的 BN 折叠；交互卷积与 w_m/w_loc/w_ctx 未删。Run7 脚本已实现为 11 文件：config/run_one/validate/prepare/pipeline/bootstrap/collect_results/compare/environment.sh/environment_probe.py/README；8 计划任务（SYSU B/B_R/E_R/H_R、LEVIR B/L/E/H），DUAL_SLOTS=3，仅物理 GPU1；显存预留 B/B_R/L 10500、E/E_R/H/H_R 11000 MiB、HEADROOM 1024，GPU1 预算 31583 MiB，因此含 E/H 的三任务超预算，最多 2 并发。
- 本地验证通过（2026-12-24）：`models/test_CASA.py` PASS；`models/test_data_pipeline.py` PASS；`tools/tests` 18 项通过；独立 DUAL_ROOT 下 `Run7/validate.py` 通过（四臂初始部署折叠最大差 1.788e-7、二值差 0、零初值 no-op/打开输出投影差异与梯度/协议/CLI/旧 Run6 token 检查）；`Run7/prepare.py --fold-device cpu --allow-synthetic-data` 通过（runtime 27 文件、8 smoke 任务；B/L/E/H × 两库合成折叠最大差 2.98e-7、二值差 0；输出 `READY-LOCAL-ONLY`、real_data_checked=false、server_ready=false）。本地合成预检只验证接线/公式/契约，**不是**真实数据/CUDA 预检。
- 文档同步：根 README 新增 Run7 工作树小节并更新顶部/导航/Run6 为最近归档；新建/重写 `models/README.md`、`models/SOURCES.md`、`train_scripts/CASA-DualStream/Run7/README.md`；AGENTS §0/交接头部/§9/§10/§11 同步 Run7 状态；未改 `docs/experiment_metrics.xlsx` 与 Run6 TXT 快照。Run6 10 组正式结果/归档不变，runtime `e185190` 未触。
- 本轮未上传服务器、未做真实数据 CUDA 预检、未启动 Run7 正式训练，无 Run7 正式指标与实测 GFLOPs；后续需用户明确授权后才能 staging/上传/预检/训练。Run7 方案文档与参考文献目录由用户/前序提供，本轮未纳入版本提交；只维护本次相关源码/脚本/模型说明与项目状态文档。

## 2026-12-25 Run7 审核意见修复与本地复验（未上机）

- 按用户审核意见（`.tmp/review_b870.txt`；模型结构设计与八组消融不变）修复：`dual_tar.py` 对齐深度卷积中心初始化为 1（真正恒等核）；`str_reparam.py`、`temporal_interaction.py` 部署折叠在源参数设备/dtype 上创建折叠卷积；`temporal_interaction.py` 保留 S2/S3 交互 Conv+BN（只折叠 DCR），避免一步更新后经下游放大至 >2e-4，`unit_last_dim` 改 `F.normalize(p=2,dim=-1,eps=1e-5)` 保证零输入安全；`casa_net.py` 交互阶段按 `interaction_seed` 加阶段偏移独立初始化并配对共享参数；`train_CASA.py` 增加 val F1/等 FP 大区域深部漏检/同图 AUC 等诊断、结果/manifest 完整性字段（max_steps_requested/batch_size/num_workers/encoder_lr_mult/deep_supervision_weights/rank_weight 等）、保存 `last.pth` 与 `best_model.pth` 后重存选定权重、`verify_deployment` 同时检查折叠最大差与二值差并先落盘报告；`config.py` 新增 `BATCH_SIZE=32`、`NUM_WORKERS=1` 与更新部署参数 B 1,988,943/1,951,364、L 2,052,687/2,015,108、E/H 2,058,831/2,021,252；`run_one.py` 显式传 batch/workers；`compare.py` 对正式 steps/batch/LR/深监督/rank/部署/逐图/诊断字段校验、加入 `H−L`（共 11 对）、val F1/ΔVal F1 输出及日志精度一致的部署差比较；`pipeline.py` fit() 从实时空闲显存扣除外部占用、本队列活动进程实际用量后的未兑现预留与 HEADROOM，主流程失败返回非零；`prepare.py` 增加一步更新后再次折叠、`phi1/phi3/w_m` 梯度、真实 bypass 差异校验与 `runtime_prepared` readiness 门槛；`bootstrap.py` 先检查远端 readiness 再写本地来源包；`collect_results.py` 先拉取并校验远端冻结源码包与 manifest 后才更新 Excel/TXT；docs 同步参数、非折叠方案、`--dataset-root`、逐图字段、组内独立注意力、测试结果。
- 最终本地复验（2026-12-25）：`python models/test_CASA.py` PASS（含 L/E/H 全部公共交互参数初始一致、meta 设备部署折叠检查；部署折叠 B/L/E/H 最大 2.98e-7/3.58e-7/3.58e-7/2.38e-7，二值差 0）；`python models/test_data_pipeline.py` PASS；`python -m unittest discover -s tools/tests` 18 项 OK；`DUAL_ROOT=.tmp/run7_review_20261225 python train_scripts/CASA-DualStream/Run7/validate.py` PASS（初始折叠均 2.384e-7，一步更新后最大 3.576e-7、二值差 0；四臂参数与 deploy 目标一致；pipeline 显存调度回归通过）；`prepare.py --fold-device cpu --allow-synthetic-data` PASS（runtime 27 文件、8 合成 smoke 全部通过、更新后折叠 2.384e-7、7 job label×两库折叠 2.831e-7、交互臂真实 bypass 差 0.5727–0.8067；`real_data_checked=false`、`server_ready=false`）。本地合成预检不是真实数据/CUDA 预检。
- 本轮本地验证与文档同步完成；2026-12-25 获用户授权上服务器训练（仅 GPU1）后，按 staging/预检/队列流程执行，记录见下一节。

## 2026-12-25 Run7 上传、真实数据 CUDA 预检与 GPU1 正式训练启动

- 用户授权（m17784）：“然后上服务器开始训练。只使用 gpu 卡 1，能并行就并行跑。开始。”
- 04:42 前运行 `train_scripts/CASA-DualStream/Run7/bootstrap.py`：打包当前提交 `a5b6e15` 的 27 个 runtime 文件，上传至 `/home/yqwang/outputs/CASA-CD/CASA-DualStream/Run7/runtime`（远端无旧 readiness，未覆盖任何 Run6/Run5 runtime）；`environment.json` 环境探测通过（`torch 2.14.0+cu132`、CUDA 13.2、RTX 5090）。
- 04:42（UTC+8）在物理 GPU1 完成真实数据 CUDA 预检：`cd .../runtime/train_scripts/CASA-DualStream/Run7 && bash -lc 'source environment.sh && CUDA_VISIBLE_DEVICES=1 python prepare.py --fold-device cuda'`，日志写远端 `Run7/preflight_server.log`；`PREFLIGHT_EXIT=0`，runtime_manifest 27 文件 SHA-256 核对通过，validate 四臂参数/公式/旧 token/显存调度回归全通过（初始折叠最大 1.788e-7、二值差 0；一步更新后折叠最大 3.576e-7、二值差 0），8 个 smoke 任务在 CUDA 上通过（更新后折叠最大 6.557e-7、二值差 0；交互臂真实 bypass 输出差 3.024e-3–5.050e-3），7 个 job label × 两库折叠最大 9.537e-7、二值差 0；`readiness.json` 落盘：`passed=true`、`real_data_checked=true`、`server_ready=true`、`fold_device=cuda`、`gpus=[1]`、`runtime_prepared=true`、8 jobs。首次通过 ssh 内联嵌套引号执行预检失败（`timeout` 参数被拆成 `'environment.sh'`），改用本地 UTF-8 命令文件 `.tmp/run7_preflight_cmd.txt` 传给 `.codex/ssh.py` 解决。
- 04:45:27（UTC+8）通过 `outputs/remote_cmds/launch_remote.py` 启动 `pipeline.py`（仅物理 GPU1，`DUAL_SLOTS=3` 上界、GPU1 显存预算 31,583 MiB、`HEADROOM=1024 MiB`；日志远端 `Run7/pipeline_stdout.log`）。04:45:49 状态：`pipeline_status.json` 为 `running`，active 两个任务均为 GPU1：`B/SYSU-CD-256`（pid 3906768，预留 10,500 MiB）与 `B_R/SYSU-CD-256`（pid 3907287，预留 10,500 MiB），GPU1 显存 18,709/32,607 MiB（58%），GPU0 166 MiB 空闲未触碰；后续 6 个任务按优先级由 pipeline 在显存预算内调度（含 E/H 的 11,000 MiB 任务最多与另一个任务并行，不能三槽同跑）。启动后未重复起队列。
- 当前待办：等待 8 个 Run7 正式任务完成；训练期间不重复启动/不覆盖冻结 runtime。完成后下载/核对 8 组 `result.json`/`evaluation_manifest.json`/`per_image_cm.npz`/完整 `TEST RESULTS` 块与部署折叠报告，再更新 `docs/experiment_metrics.xlsx`、Run7 TXT 快照、Run7 方案 §8、README/模型 README/文档状态并提交；当前无 Run7 正式指标或实测 GFLOPs。

## 2026-12-25 Run7 正式 8/8 完成、结果收集与归档

- 2026-12-25 04:45:49–19:46:08（UTC+8）在物理 GPU1 上完成全部 8/8 正式任务（`pipeline_status.json`：complete、failed=[]、stopped=[]、active={}，墙钟 15h00m19s，单任务 3.31–4.09h）；`exit_code` 全 0、每任务 1 个完整 `TEST RESULTS` 块；部署折叠最大差 4.17e-7–1.07e-6（≤2e-4）、二值差 0。104 个产物已下载，`compare.py` 复核 `complete=true`、`issues=[]`。
- 正式 test（seed 2334、val 选模、test 阈值 0.5）F1：LEVIR B/L/E/H 90.91/91.01/91.05/91.04，SYSU B/B_R/E_R/H_R 81.84/82.25/83.29/82.73；LEVIR 四臂 0.138 pp 极差未达 92%，SYSU E_R 达 83% 目标，H_R−E_R test −0.561 pp、val −0.081 pp；单 seed、两库、不能作显著性/因果结论。最佳轮：LEVIR B online@176、L online@157、E online@149、H EMA@114；SYSU B EMA@11、B_R online@7、E_R online@29、H_R online@43。
- 修复 `Run7/compare.py` 验证行渲染（`format_validation_row` 支持双值字段格式）并在 `Run7/validate.py` 增加 comparison 渲染回归；`compare.py` 生成的 `comparison.md` 已包含 11 对 Test/Val F1 差、完整性/部署/逐图与 full-val 诊断。
- GFLOPs 实测（CPU fvcore 支持算子口径，unsupported_count B/L/E/H=11/12/18/19）：B 0.942338、L 1.018950、E 1.030083、H 1.038603；JSON 已在本地 `outputs/CASA-DualStream/Run7/analysis/flops/run7_deploy_flops.json` 与远端同路径。`docs/experiment_metrics.xlsx` 已写至 598 条数据行/145 行含 FLOPs，Run7 TXT 快照 13 源码+598 指标行已生成并回填 GFLOPs；Run6 历史行/快照未改。
- 文档同步：根 README（Run7 小节/底部指标与限制）、`models/README.md`、Run7 README、Run7 方案 §8/§9、AGENTS、STATE 更新为 Run7 8/8 完成归档；Run7 runtime（27 文件、base `a5b6e15`）与 Run6 runtime `e185190` 保持冻结，未重启/修改队列。
- 后续：只提交相关源码/文档/指标表/Run7 快照（不提交用户既有 `docs/参考文献/文献索引.md`、未跟踪参考文献与 Run6 PPTX；不提交 outputs/权重/凭据）；推送后以 `git log -1` 为准。
