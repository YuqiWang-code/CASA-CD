# CASA-CD 工作约定

项目定位与研究原则见 `README.md`。当前任务和服务器状态见 `.codex/STATE.md`，服务器操作见 `.codex/SERVER.md`。完整项目结构、模块接口、运行/复核方法与踩坑见下文交接文档（原 `docs/HANDOVER.md` 已并入本文件并删除）。

- 面向普通 RGB、全监督遥感二值变化检测，在 LEVIR、SYSU、WHU、CDD 上比较准确率与推理、可学习参数开销。模块设计须对应可验证的问题，保持完整 Q、压缩 KV，优先简洁且收益可归因的结构。
- 当前 `models/` 工作树是 CASA-DualStream / Run7（协议 `casa_dualstream_run7_v1`；2026-12-24 完成本地实现与验证，2026-12-25 按审核意见修复并重新本地验证通过；2026-12-25 04:42 上传 27 文件 runtime（base commit `a5b6e15`）并通过真实数据 CUDA 预检（`server_ready=true`、`real_data_checked=true`、`fold_device=cuda`，仅物理 GPU1），04:45:49 启动正式队列，19:46:08 8/8 完成归档（`pipeline_status.json` complete、`failed=[]`，墙钟 15h00m19s）：四臂 `B/L/E/H` 共享 MobileNetV2 四尺度特征 → MCCD-GP → `DualStreamFusion` → DCR；`L` 在编码器 S2/S3 加对称局部双时相交互（`phi1`/`phi3`，`w_loc` 零初值）；`E` 再加欧氏压缩 KV 分组检索聚合，`H` 用同一注意力权重做三步单位负曲率（κ=1）Lorentz 平行移动（`w_ctx` 零初值）；`*_R` 仅训练期加 `0.05 ranking_loss`（8×8 像素块难例排序，不增推理参数）。本地 `models/test_CASA.py`、`models/test_data_pipeline.py`、`tools/tests`（18 项）、`Run7/validate.py` 与独立目录 `Run7/prepare.py --fold-device cpu --allow-synthetic-data` 均通过；部署 GFLOPs（CPU fvcore 支持算子口径）B 0.9423、L 1.0189、E 1.0301、H 1.0386。正式 test F1（LEVIR/SYSU）：B 90.91/81.84、L 91.01/—、E 91.05/—、H 91.04/—、B_R —/82.25、E_R —/83.29、H_R —/82.73；LEVIR 四臂 90.91–91.05% 未达 92% 阶段目标，SYSU 最高 E_R 83.29% 达 83% 阶段目标；单 seed、val 选模、两库，无多 seed 显著性或 WHU/CDD 端到端结论。每任务完整 TEST RESULTS、部署折叠最大差 4.17e-7–1.07e-6（二值差 0），8 组结果、GFLOPs JSON（本地/远端 `Run7/analysis/flops/run7_deploy_flops.json`）已归档；`docs/experiment_metrics.xlsx`（598 条数据行、145 行含 FLOPs；Run7 8 行）与 [Run7 TXT 快照](docs/temporary/CASA-DualStream/Run7/models_and_metrics_CASA-DualStream_Run7.txt)（13 源码 + 598 指标行）已同步，Run6 10 组结果/runtime `e185190` 保持冻结。当前文档以根 README 的 Run7 工作树节、Run7 方案与 `train_scripts/CASA-DualStream/Run7/README.md`、`models/README.md` 为准；Run7 队列已完成且 runtime 冻结，不重复启动或原地修改。
- 每个新臂必须同时给出：训练/部署参数、部署折叠一致性（≤2e-4）、no-op 守卫（改动后的输出必须与对照不同）、被替换层梯度非零，以及 test 侧的 per-image TP/FP/FN。缺任一项不算跑过。
- 选模口径由 `--selection-split {test,val}` 决定，manifest 记 `selection_split` / `independent_test`。test 选模的结果必须写明"test 参与选模"，不得称独立盲测；跨轮比较只用同一口径，不同口径只作参考。
- 使用本项目 `tools/` 处理日志下载、指标汇表和源码快照。正式指标只取完整 `TEST RESULTS` 区块；保留全部历史记录，直接比较已有单元格。中断留下的 `.dup-*` 目录没有 TEST 块，汇表时会跳过，不要手工补行。
- 服务器操作统一走 `.codex/ssh.py`（单条命令）、`outputs/remote_cmds/run.py`（把本地 py 送上远端执行）与 `outputs/remote_cmds/launch_remote.py`（后台长任务）。连接信息只从 `.vscode/sftp.json` 读取，禁止输出凭据。MSYS/bash 会把命令里的 `/home/...` 参数改写成 `C:/...`，远端路径一律放进命令字符串内部。
- 上机前先 staging：把 `models/` 与本轮脚本打包进 `runtime/`，写逐文件 SHA-256 的 `runtime_manifest.json` 和 `source_manifest.json`；已冻结的 runtime 不再改动，确需改动必须重跑预检并在 STATE 里记原因。
- 正式训练按当前用户授权使用 GPU。按实测显存安排并行，不重复启动队列，不停止无关进程。GPU 被外部任务占满时排队等（如 `wait_and_start.sh`），不抢卡；失败时保留日志和权重，先确定具体原因再重跑。
- 分析、图像和中间特征放入 `outputs/<tag>/<Run>/analysis/`；训练与验证数据用于方案设计。历史冻结 TXT 保持对应轮次的实际源码。
- Git 只提交源码、说明、文档与参考文献、指标表和规定快照；数据集、权重、凭据与 `outputs/` 不提交（`.gitignore` 已覆盖 `.tmp/`、`.deps/`、`.agent-teams/`、`.dsh-matlab-runner/`、`pip-*/`）。提交前逐项确认 `git status`，不把他人未完成的改动带进去；推送用 `GIT_TERMINAL_PROMPT=0 git push`（凭据助手已在 `.git/config` 指向 Git Credential Manager）。
- 文档与结果同步：每轮跑完更新根 `README.md` 的对应小节、`models/README.md` 的开关与参数表、`docs/experiment_metrics.xlsx` 和 `docs/temporary/` 的 TXT 快照。模型结构图由 `outputs/pptx/build_*.py` 生成（不入库），成图放 `docs/`。
- 定时任务使用桌面应用的自动化工具管理。`.codex/` 是项目工具和说明目录；项目规则由本文件承接，自动化状态以应用中的任务为准。

---

# CASA-CD 交接文档（原 `docs/HANDOVER.md`）

> 更新于 2026-12-26 00:20，§0/§1/§3/§5–§11 已同步：当前 `models/` 工作树为 CASA-DualStream / Run7（本地实现、审核修订与验证完成；2026-12-25 04:42 上传 27 文件 runtime 并通过真实数据 CUDA 预检，04:45:49 启动物理 GPU1 正式队列，19:46:08 8/8 完成并归档，`pipeline_status.json` complete、`failed=[]`，墙钟 15h00m19s），Run6 为上一轮完成并归档主线（10/10，runtime `e185190` 冻结），Run5/Run4 为更早归档。
> `models/` 是仅保留 Run7 的当前工作树（协议 `casa_dualstream_run7_v1`）；已冻结的 Run6/Run5/Run4 模型与 runtime 保存于 git 历史和归档目录。远端 `origin/main` 以 `git log -1` 为准。
> 更细的流水账在 `.codex/STATE.md`，对外叙述在 `README.md`；本文只讲「东西在哪、是干什么的、现在是什么状态、怎么用」。
> 原 `docs/HANDOVER.md` 已于 2026-12-19 全文并入本文件并删除；以下为交接文档正文。
> **归档说明**：本文 §1–§11 最初写于 2026-12-19 Run2 完成时；后续已在 §0/§1/§3/§5–§11 中同步 Run7 当前工作树、结果归档、服务器路径和操作入口。正文保留的 `Run2`/`casa_dualstream_run2_v1` 的旧接口、参数、命令和服务器路径仅作历史归档参考，不能直接驱动当前 `models/`；当前操作以 Run7 脚本/README 与以下 §7–§8 的 Run7 路径为准。当前工作树是 CASA-DualStream / Run7，以 Run7 方案、`models/README.md` 与 `train_scripts/CASA-DualStream/Run7/README.md` 为准；Run7 已于 2026-12-25 19:46:08 完成 8/8 并归档，正式结果见根 `README.md`、`models/README.md`、Run7 方案与 Run7 TXT 快照；Run6 为上一轮完成并归档主线，正式结果见 Run6 方案 §8、根 `README.md` 与 Run6 TXT 快照；Run5/Run4 为更早归档。

---

## 0. 一页速览

- **做什么**：普通 RGB、全监督的遥感二值变化检测，四个库（LEVIR / SYSU / WHU / CDD），项目研究目标 SYSU 84 / LEVIR 92 / WHU 95 / CDD 97.5（项目目标，不是同协议 SOTA）。
- **当前工作树（Run7，2026-12-24 本地实现，2026-12-25 审核修订与复验完成；2026-12-25 04:42 已上传 27 文件 runtime 并通过真实数据 CUDA 预检，04:45:49 启动物理 GPU1 正式队列，19:46:08 8/8 完成并归档）**：`CASA-DualStream / Run7`（协议 `casa_dualstream_run7_v1`）。四臂 `B/L/E/H`：MobileNetV2 四尺度编码器 → MCCD-GP（4 层、门控粗到细差异传播）→ `DualStreamFusion` → DCR；`L` 在编码器 S2/S3 后加对称局部双时相交互；`E` 加欧氏压缩 KV（8×8 池化、4 组×8 维、64 槽）分组检索；`H` 用同一权重做三步 κ=1 Lorentz 平行移动聚合；`*_R` 仅训练期加 0.05 ranking loss。训练/部署参数 B 1,988,943/1,951,364、L 2,052,687/2,015,108、E/H 2,058,831/2,021,252；部署保留 S2/S3 交互 Conv+BN（只折叠 DCR，各臂部署差额 37,579）。8 个计划任务仅 LEVIR/SYSU，`selection_split=val`、`independent_test=true`、test 主阈值 0.5，每任务 1 个完整 `TEST RESULTS` 块。正式 test F1（LEVIR/SYSU）：`B` 90.91/81.84、`L` 91.01/—、`E` 91.05/—、`H` 91.04/—、`B_R` —/82.25、`E_R` —/83.29、`H_R` —/82.73；LEVIR 四臂 90.91–91.05%（跨 0.138 pp，未达 92% 阶段目标），SYSU `E_R` 83.29% 最高（达 83% 阶段目标，较 `B_R` +1.040 pp，`H_R−E_R` −0.561 pp）。全轮单 seed、仅两库，不能宣称多 seed 显著性、WHU/CDD 端到端或机制因果结论。实测部署 GFLOPs（CPU fvcore 支持算子口径）B 0.9423、L 1.0189、E 1.0301、H 1.0386；部署折叠最大差 4.17e-7–1.07e-6、二值差 0；本地 `test_CASA.py`、`test_data_pipeline.py`、`tools/tests`（18 项）、`validate.py`、合成 `prepare.py` 已通过。结果、对比表、核心诊断与完整日志已下载校验（8/8 `complete=true`、`issues=[]`）；`docs/experiment_metrics.xlsx`（598 条数据行、145 行含 FLOPs；Run7 8 行）与 [Run7 TXT 快照](docs/temporary/CASA-DualStream/Run7/models_and_metrics_CASA-DualStream_Run7.txt)（13 源码 + 598 指标行）已同步，GFLOPs JSON 在本地与远端 `Run7/analysis/flops/run7_deploy_flops.json`。Run7 runtime 已冻结、队列完成，不重复启动或原地修改；Run6 10 组结果/runtime `e185190` 保持冻结。

- **上一轮完成并归档主线（Run6，2026-12-23，10/10 完成并归档）**：`CASA-DualStream / Run6`（协议 `casa_dualstream_run6_v1`）。该轮代码已从当前 `models/` 工作树移出（当前为 Run7；复现需从 git 历史或 Run6 冻结 runtime `e185190` 取回）；归档结构为：MobileNetV2 四尺度特征 → MCCD-GP（五臂均保留）→ 可关闭的 GHPA-R6（`WO_ATTN` 关闭整条注意力与 guide；`R6_QNORM` 按通道归一化查询方向+有界半径（初值 1.0，clamp ±1.5）；`R6_MATCH` 加每尺度 β/b；`R6_SCALE` 加每尺度 softmax 证据权重；`ALL` 与 `R6_SCALE` 参数相同，仅训练损失另加 0.1 `L_ev`）→ DualStreamFusion → DCR。原型恢复 Run5 单位范数初始化（N(0,1/16) 抽样后逐原型归一并自由学习）；诊断固定 val 批/同模型标签（online/EMA），含条件熵、中性 P0、paired TP/FP/FN/TN、尺度权重与几何等。五臂训练/部署参数：`WO_ATTN` 1,988,943/1,951,364、`R6_QNORM` 1,993,112/1,955,468、`R6_MATCH` 1,993,120/1,955,476、`R6_SCALE`/`ALL` 1,993,124/1,955,480。Run6 runtime base commit `e185190`（28 文件，221,781 bytes）于 2026-12-23 02:31 上传，05:13:50 真实数据 CUDA 预检通过（readiness passed、real_data_checked=true、server_ready=true、fold_device=cuda、10 jobs，仅物理 GPU1 三槽），10/10 于 21:04:24 完成（墙钟 15h50m34s，全部 exit_code=0、每任务 1 个完整 TEST RESULTS 块、部署折叠最大差 3.58e-7–1.13e-6/二值差 0、逐图 per_image_cm.npz 复算通过）。正式 test F1（LEVIR/SYSU）：`WO_ATTN` 90.79/81.75%、`R6_QNORM` 90.79/81.69%、`R6_MATCH` 90.99/81.69%、`R6_SCALE` 90.90/81.70%、`ALL` 90.78/81.53%；实测部署 GFLOPs 0.942338（`WO_ATTN`）/0.956617（其余四臂；fvcore 支持算子口径，unsupported_count 17/21/22/23/23）。最佳轮 LEVIR：`WO_ATTN` ema@114、`R6_QNORM` online@156、`R6_MATCH` ema@136、`R6_SCALE` ema@107、`ALL` online@112；SYSU：`WO_ATTN` ema@12、其余四臂 online@7/8。同轮 `ALL−WO_ATTN` −0.015/−0.226 pp，`R6_SCALE−WO_ATTN` +0.110/−0.050 pp；单 seed、仅 LEVIR/SYSU、val 选模，不能宣称显著性/机制因果或达到阶段目标。远端旧 runtime 的 compare 顶层 protocol 校验 bug 把 10 个成功任务记入 `pipeline_status.json` failed（均 exit_code=0）；当前工作树已修复该 bug 与百分点显示，下载复核 complete=true/issues=[]。完整指标/归档/限制见根 `README.md`、`models/README.md`、`docs/temporary/CASA-DualStream/Run6/DualStream_Run6_GHPA优化与两库训练方案.md` §8、`docs/temporary/CASA-DualStream/Run6/models_and_metrics_CASA-DualStream_Run6.txt`、`docs/experiment_metrics.xlsx`（590 条数据行/137 行 FLOPs）与 `.codex/STATE.md`。
- **上一轮完成并归档主线（Run5，8/8 完成并归档）**：`CASA-DualStream / Run5`（协议 `casa_dualstream_run5_v1`）。`models/` 曾保留该版：MobileNetV2 四尺度特征 → MCCD-GP（四臂均保留）→ 可关闭的双曲注意力（`WO_ATTN` 关闭整条注意力与 guide；`R4_SUP` 为 Run4 GHPA-R4；`TIED`/`ALL` 为 Run5 17 路联合双曲检索，`TIED` 正负原型共享每对半径、`ALL` 原型自由坐标）→ DualStreamFusion → DCR。四臂训练/部署参数 `ALL` `1,993,112/1,955,468`、`R4_SUP` `1,993,124/1,955,480`、`TIED` `1,993,144/1,955,500`、`WO_ATTN` `1,988,943/1,951,364`。2026-12-21 20:37:15 服务器预检通过并启动，2026-12-22 08:30:41 在物理 GPU1 三槽完成（4 arms × LEVIR/SYSU，约 11h53m，`failed=[]`），并已归档（详见下）；Run5 runtime 保持冻结，不要覆盖。
- **Run5 结果摘要（8/8 完成并归档）**：seed 2334 下 LEVIR/SYSU × 四臂共 **8 组**仅用服务器物理 GPU1 三槽并行，2026-12-21 20:37:15 → 2026-12-22 08:30:41（约 11h53m，`pipeline_status.json` 为 `complete`、`failed=[]`；实际步数 LEVIR 40,182、SYSU 40,125）；`selection_split=val`、`independent_test=true`、test 主阈值 0.5，每任务 1 个完整 `TEST RESULTS` 块。正式指标、参数、GFLOPs 已写入 [Run5 TXT 快照](docs/temporary/CASA-DualStream/Run5/models_and_metrics_CASA-DualStream_Run5.txt)、[docs/experiment_metrics.xlsx](docs/experiment_metrics.xlsx)（580 条数据行、127 行含 FLOPs）、[Run5 方案 §8](docs/temporary/CASA-DualStream/Run5/DualStream_Run5_GHPA与两库训练方案.md) 和 [根 README](README.md)。部署折叠最大差 4.77e-7–1.37e-6（≤2e-4），二值差 0。
- **成本口径与 Run5 实测**（训练/部署参数 / 部署 GFLOPs；部署折叠后，`fvcore 0.1.5.post20221221` CPU 支持算子口径，1 MAC=1 FLOP）：

  | 臂 | 配置要点 | 训练参数 | 部署参数 | 部署GFLOPs |
  |---|---|---:|---:|---:|
  | `ALL` | MCCD-GP + Run5 17 路联合检索（自由原型）+ DCR | 1,993,112 | 1,955,468 | 0.9566 |
  | `TIED` | MCCD-GP + Run5 联合检索（正负共享每对半径）+ DCR | 1,993,144 | 1,955,500 | 0.9566 |
  | `R4_SUP` | MCCD-GP + GHPA-R4 + DCR | 1,993,124 | 1,955,480 | 0.9566 |
  | `WO_ATTN` | MCCD-GP，关闭注意力，DCR | 1,988,943 | 1,951,364 | 0.9423 |

  `unsupported_count` 依 ALL/TIED/R4_SUP/WO_ATTN 为 21/22/25/17；JSON 见服务器与本地 `outputs/CASA-DualStream/Run5/analysis/flops/run5_deploy_flops.json`。该口径只统计 fvcore 支持算子，不可当完整算术量或实际延迟；同值 0.9566 不表示支持算子集合相同。
- **当前结论（Run5，seed 2334，val 选模、`independent_test=true`、test 主阈值 0.5）**：
  - LEVIR：四臂 F1 `ALL` 90.98%、`R4_SUP` 90.92%、`TIED` 90.81%、`WO_ATTN` 90.76%，极差 0.225 pp，无法区分结构；最高 `ALL` 仅比关闭注意力的 `WO_ATTN` 高 0.225 pp，未达本轮 91% 阶段目标。
  - SYSU：`WO_ATTN` **82.38%** 最高；`ALL` 81.93%（`ALL−WO_ATTN` −0.446 pp）、`TIED` 81.56%、`R4_SUP` 81.53%（`R4_SUP−WO_ATTN` −0.842 pp）。`ALL` 相对 `TIED` 在两库分别高 0.174/0.368 pp，`TIED−R4_SUP` 为 −0.113/+0.028 pp；但 SYSU 各注意力臂均低于关闭注意力的 `WO_ATTN`，单 seed 下本轮不支持注意力/自由原型带来可辩护净收益，未达 83% 阶段目标。
  - 选模来源/最佳 epoch：LEVIR `ALL` EMA(132)、`R4_SUP` EMA(105)、`TIED` online(150)、`WO_ATTN` EMA(142)；SYSU 四臂均 online：`ALL`(7)、`R4_SUP`(8)、`TIED`(8)、`WO_ATTN`(12)。
  - 相对 Run4（跨轮只作参考）：同名 `ALL` LEVIR 90.82→90.98（+0.162 pp）、SYSU 80.51→81.93（+1.422 pp）；Run5 同时改注意力/监督、两库 EMA、编码器学习率倍率、深监督与增强，无同配方单因子对照，不能单组件归因；两轮均单 seed，WHU/CDD 未做 Run5/Run4 端到端训练。
- **代价**：`WO_ATTN` 与 `R4_SUP` 参数量同 Run4 同名臂；`ALL` 比 `WO_ATTN` 训练多 4,169、部署多 4,104 参数，部署 GFLOPs 多 0.0143（+1.52%）；`TIED` 比 `ALL` 训练/部署多 32 参数（共享对数半径标量）。`WO_ATTN` 部署 GFLOPs 0.9423 同 Run4/Run3；ALL/TIED/R4_SUP 的 0.9566 相同受 fvcore 支持算子集合差异影响，不作真实算术量或延迟结论。
- **Run5 关键路径**：`docs/temporary/CASA-DualStream/Run5/DualStream_Run5_GHPA与两库训练方案.md`（§8 正式结果与结论）、`models_and_metrics_CASA-DualStream_Run5.txt`（14 源码 + 580 指标行快照，127 行含 FLOPs）、`outputs/CASA-DualStream/Run5/<ARM>/<DATASET>/` 与服务器 `/home/yqwang/outputs/CASA-CD/CASA-DualStream/Run5/`、`train_scripts/CASA-DualStream/Run5/`（11 文件，三槽调度，仅 GPU1）、本地/服务器 `Run5/analysis/flops/run5_deploy_flops.json`。Run5 8 组已完成，不要重复启动；本地/服务器预检与归档已冻结。
- **更早完成主线（Run4，8/8 完成并归档）**：`CASA-DualStream / Run4`（协议 `casa_dualstream_run4_v1`，2026-12-20 22:21 → 2026-12-21 09:46，约 11h25m；四臂 `ALL / WO_ATTN / WO_MCCD / BASE`；结构为能量半径归一化 MCCD-GP → GHPA-R4 → DualStreamFusion → DCR）。正式 test F1（LEVIR / SYSU）：`ALL` 90.82/80.51、`WO_ATTN` 90.73/81.29、`WO_MCCD` 90.75/80.46、`BASE` 90.66/81.12；SYSU 本轮不支持 Run4 结构有正收益，LEVIR 四臂 0.16 pp 极差无结构结论。参数量/GFLOPs（0.9566/0.9423/0.9640/0.8781）与 Run3 同名臂一致；代码在 git 历史，归档见 [Run4 TXT 快照](docs/temporary/CASA-DualStream/Run4/models_and_metrics_CASA-DualStream_Run4.txt)、[Run4 方案](docs/temporary/CASA-DualStream/Run4/DualStream_Run4_四库分析与重构方案.md)（§10）与根 README。WHU/CDD 未做 Run4 端到端训练。
- **入库范围**：源码、说明、文档与参考文献、指标表、源码快照进 git；数据集、权重、日志、`outputs/`、凭据不入库。2026-12-19 工作区清理提交（`7897012`）已把旧归档、参考文献 PDF 入库；Run4、Run5 与 Run6 的归档（含 Run6 正式 10 组结果后的根 README、Run6 方案 §8、README、AGENTS/STATE、xlsx 与 Run6 TXT 快照）均已提交推送。工作区应保持 clean。
- **历史**：Run3、Run2、Run1、历史 CASA-MinorGoal Run7（与当前 CASA-DualStream Run7 不同名不同轮）、CASA-STRAC、CurvedTriOp 已停训或归档；旧轮脚本不能直接对当前 `models/` 运行，需要对应代码时从 git 历史取回。历史 CASA-MinorGoal Run7 的模型提交是 `0752b0f`，Run1 是 `8269647`，CASA-STRAC 是 `392f2db`，CurvedTriOp 是 `b462694`，TAR Ablation Run2 的 SymCGStage 是 `034c985`。

---

## 1. 根目录逐项

```text
CASA-CD/
├─ README.md             # 主文档：当前 Run7 工作树（本地实现、审核复验与验证完成；已上传并通过真实数据 CUDA 预检，2026-12-25 19:46:08 8/8 完成并归档）+ 上一轮归档 Run6 正式结果 + Run5/Run4 归档结果 + 历史沿革
├─ AGENTS.md             # 项目工作约定 + 交接文档（2026-12-26 00:20 已同步 Run7 8/8 完成归档、指标/GFLOPs/限制与 Run6 归档；§1–§11 中的历史轮次说明已标注）
├─ models/               # 当前唯一模型树（Run7 本地实现、审核修订与验证完成，已通过预检；正式 8/8 完成并归档；Run6 及更早归档）
├─ models_MoE/           # MoE 探索线（原 models_v1 系列整理而来）
├─ models_RepH/          # RepH / Simulation / WDMF-Net 等历史模型归档
├─ train_scripts/        # 各轮训练/预检/调度/汇总脚本
├─ tools/                # 日志下载、Excel 汇表、TXT 快照、分析与通用小工具
├─ outputs/              # 运行产物/日志/分析/临时文件（git 忽略）
├─ docs/                 # 主文档之外的研究文档、指标表、快照与归档
├─ .codex/               # ssh/服务器状态/任务说明（不是运行依赖）
├─ .vscode/              # 本地连接配置（含凭据，绝对不打印/不提交）
├─ .tmp/ .agent-teams/   # 临时目录（git 忽略）
└─ .gitignore .gitattributes
```

- `models/` 只放当前 Run7 树；不要再把旧轮模型文件塞回来（Run6 从 git 历史/Run6 runtime 取回）。
- `models_MoE/`、`models_RepH/` 都是归档/探索目录，不应拿来覆盖 `models/`，运行前务必确认属于哪一条线。
- `outputs/` 和 `.tmp/` 不入 git；远程结果、权重、日志全部在服务器/本地 outputs 中。

---

## 2. `models/`（以下为 2026-12-19 Run2 归档代码说明；当前工作树是 Run7，见 §0、根 README、`models/README.md` 与 Run7 方案）

### 2.1 文件树（17 个跟踪文件）

```text
models/
├─ README.md              # Run2 结构、开关、四臂与参数/指标摘要
├─ SOURCES.md             # 代码参考来源
├─ requirements.txt
├─ train_CASA.py          # 训练/评估/部署折叠检查/结果 manifest
├─ operating_point.py     # 阈值/工作点辅助
├─ test_CASA.py           # 模型结构、对称/守卫/梯度/折叠/指标单测
├─ test_data_pipeline.py  # 数据变换与 Dataset 单测
├─ dataset/
│  ├─ casa_transforms.py
│  └─ dataset.py
└─ model/
   ├─ casa_net.py         # CASANet、EncoderFusion、DualStreamFusion
   ├─ dual_tar.py         # RMSNorm、普通均值/差分分解、MCCD 多尺度分解
   ├─ mobilenet_v2.py     # 预训练 MobileNetV2 编码器
   ├─ str_dcr.py          # DCR 解码器
   ├─ str_reparam.py      # 重参数化与部署折叠
   ├─ metric_tool.py      # 指标/阈值
   └─ layers/
      ├─ __init__.py
      └─ hyperbolic_attention.py
```

已删除的 Run1 文件（保留在 git 历史中）：`dual_stream_context.py`、`profile.py`、旧 `train_CASA.py` 的分支选项、`plain` 解码器、旧 Run7 TAR/上下文/池化文件等。当前代码中**没有**旧 Run1 的 `DualStreamContext`、检索库、旧 orth/sep 损失，也没有 Run7 的 TAR 阶段。

### 2.2 前向结构与关键设计

1. **编码器**：共享 MobileNetV2（ImageNet 预训练，权重从服务器 `pretrained_weight/mobilenet_v2-b0353104.pth` 加载），取四尺度特征：24/32/96/320 通道，空间 64²/32²/16²/8²（输入 1×3×256×256，两期 concat 6 通道送入）。
2. **MCCD 流分解（`--arm` 含 ALL/WO_ATTN）**：输出每个尺度 `M,D` 各 64 通道。
   - S1/S4：普通均值/差分流 `M=(a+b)/2`、`D=a-b`，各用无偏置 1×1 投影成 64 通道并过 RMSNorm。
   - S2/S3：对 concat 特征 C、R，以及差分/绝对差 d,p 分别投影：
     `m=(a+b)/2, d=a-b, p=|a|-|b|, C=sign(m)*ReLU(|m|-|d|/2), R=m-C`；
     `M_s = RMSNorm([W_C C ; W_R R])`、`D_s^local = RMSNorm([W_d d ; W_p p])`，四路投影各 32 通道拼接成 64。
   - `M` 不做跨尺度传播；`D` 从粗到细按双线性上采样残差传播 `D_s = D_s^local + Up(D_{s+1})`（`align_corners=False`）。
   - 关闭 MCCD（`WO_MCCD`）时退回普通均值/差分流；代码里的 `DualDecompositionStage` 与 MCCD 的参数量实测均为 **60,928**。
   - 具体张量/公式见 [models/README.md](models/README.md) 与 [Run2 方案文档](docs/temporary/CASA-DualStream/Run2/DualStream_Run2_四库分析与重构方案.md) 第 2.5 节。
3. **双曲成对原型注意力（`hyperbolic_attention.py`，可关）**：
   - 四尺度每个 64 通道流分别过上下文 RMSNorm；两路共享无偏置投影 `W_M:64→16`、`W_D:64→16`，`u = W_M(M̂)/4`、`v = |W_D(D̂)|/4`；`X = phi(v)`，`Q = phi(u)`，其中 `phi(x)=(sqrt(1+||x||²), x)`。
   - 每尺度 8 个可学习原型对，每对含 `(K, P+, P-)` 三个 16 维 Lorentz 点（每尺度 8×3=24 个点、共 96 个点；每点 16 个独立空间坐标参数，共 1536 个锚点参数），初始化为 `N(0, 1/16)`（std=0.25）。
   - 对每个位置：`alpha = softmax_j( -(<H(Q_i,K_j)-1>)/0.16 )`（`H` 为负内积，双曲余弦定义），每个原型对给出 `m_ij=(H^- - H^+)/(H^- + H^+)`，`e_i = Σ_j alpha_ij m_ij`。几何计算用 FP32，Lorentz 曲率固定。
   - e 图四尺度 `bilinear` 上采样到输入分辨率后等权平均得到 `e`。主路径 logits 记 `z0`，`p=sigmoid(z0).detach()`，空间权重 `w = p(1-p) / Σ p(1-p)`，残差中心化：`z = z0 + e - Σ_i w_i e_i`；e 的梯度回传，权重路径不回传。
   - 训练时每尺度有 1×1 面积引导头（输入归一化 D 的绝对值），辅助面积 BCE 权重默认 `--guide-weight 0.1`；它**不**构造原型、不参与检索，也不做 orth/sep；部署 `switch_to_deploy()` 时删除引导头的 65 个参数。注意力总可训练参数 **4,161**（RMSNorm 512 + 投影 2048 + 锚点 1536 + 引导头 65），部署为 **4,096**。
   - no-op 守卫由 `validate.py` 的模块旁路/注入对照检查验证“被替换/插入模块开启后的输出不同于对照”，不依赖零初始化；训练/预检已覆盖并通过。
4. **融合与 DCR**：四尺度 `[M;D]` 128 通道经 `DualStreamFusion` 的 128→64 无偏置 1×1 + RMSNorm 融合，送入 `DCRDecoder`（重参数化深度可分离分支 + 1×1），主头输出四尺度变化概率（BCE+Dice 深监督）。`BASE` 不经过 DualStream，由 `EncoderFusion`（60,416 参数）把编码器四尺度特征直接接 DCR。
5. **部署折叠**：`CASANet.switch_to_deploy()` 删除引导头并折叠 DCR 中可折叠的重参数化分支，保持严格 FP32。预检/正式验证折叠一致性均在 `≤2e-4` 内（实测预检最大差约 `2.98e-7`，正式 test 复查最大 `1.10e-6`，二值预测差为 0）。

### 2.3 `train_CASA.py` 关键选项与口径

```text
python models/train_CASA.py --help
  --dataset-root --output-dir --checkpoint-dir --pretrained   （必需）
  --arm {ALL,WO_ATTN,WO_MCCD,BASE}
  --max-steps --batch-size --num-workers --encoder-lr-mult
  --seed --attention-seed --guide-weight --selection-split {test,val}
  --device --resume
```

- Run2 实际训练配置：协议 `casa_dualstream_run2_v1`，由 `config.py` 传入 seed **2334**、attention_seed 2334（`train_CASA.py` 脚本自身默认是 2333，勿混）；`--max-steps 40000`、batch 32、基础 lr `5e-4`、warmup 200、weight decay `1e-4`（注意力无衰减组权重衰减 0）、`--guide-weight 0.1`；encoder/body/attention 分组学习率见代码/配置，`--encoder-lr-mult` 默认 1.0。
- 选模：`--selection-split` 默认 `val`；Run2 正式 8 组全部是 val 选模（manifest 记 `selection_split="val"`、`independent_test=true`），test 主阈值固定 0.5，未用 test 选模。若未来改用 test 选模，结果必须标注“test 参与选模”，不能称独立盲测。
- 输出 / manifest：每个任务目录写 `run_manifest.json`、`arch.json`、`deploy_check.json`、`module_diagnostics.jsonl` 等；评估产生 `TEST RESULTS` 完整区块、`result.json`、`operating_point.json`、`evaluation_manifest.json`、`per_image_cm.npz`（逐图 TP/FP/FN 等）。正式指标只取完整 TEST 块。
- 已执行的验证守卫（本地及服务器）：
  - `models/test_CASA.py`、`models/test_data_pipeline.py` 全部通过；
  - `train_scripts/CASA-DualStream/Run2/validate.py` 通过（四臂参数、部署折叠、no-op 输出差异守卫、替换层梯度非零、优化器分组、指标等）；
  - `prepare.py` 服务器预检通过（四臂真实一步训练 smoke、折叠检查、梯度/diag 检查、逐图评价/结果 manifest）；
  - no-op 守卫：改动后输出与对照不同；被替换层梯度非零；逐图 TP/FP/FN 已保存至 `per_image_cm.npz`。

### 2.4 开关与四臂矩阵

| 臂 | MCCD 分解 | 双曲注意力 | 编码器融合/融合层 | 解码器 |
|---|---|---|---|---|
| `ALL` | 开（`MultiScaleDualTAR`） | 开 | `DualStreamFusion` | DCR |
| `WO_ATTN` | 开 | 关 | `DualStreamFusion` | DCR |
| `WO_MCCD` | 关（普通均值/差分） | 开 | `DualStreamFusion` | DCR |
| `BASE` | 关 | 关 | `EncoderFusion` | DCR |

仓库中 `BASE` 仍需要 `EncoderFusion` 作为编码器到 DCR 的 6ch→64 通道接口，因此“仅编码器和 DCR”在代码里指没有 MCCD/注意力模块的 encoder+DCR 基线。当前四臂均不含 Run1 的 plain 解码器、旧上下文库、检索库或 Run7 的 TAR 模块。

### 2.5 部署 GFLOPs 口径与结果

- 测量配置：服务器 `casacd` 环境中 `fvcore==0.1.5.post20221221` 的 `flop_count`；模型先 `switch_to_deploy()`，FP32，batch=1，两期输入 `1×3×256×256`；`1 MAC = 1 FLOP`，返回值单位为 GFLOPs（1e9 FLOPs）。
- 仅统计 `fvcore` 支持的算子；逐元素/双曲等部分算子可能被列入 unsupported（各臂不同，记录在服务器 `Run2/analysis/flops/run2_deploy_flops.json` 的 `unsupported_ops`），因此该数值是**支持算子口径的部署图 GFLOPs**，不等同完整算术量、显存或推理延迟。不要对返回值再除以 1e9。
- 实测（部署折叠后）：`ALL` 0.9535、`WO_ATTN` 0.9392、`WO_MCCD` 0.9609、`BASE` 0.8781 GFLOPs。
- 复测/更改 `fvcore` 版本或算子集合后必须同步更新 xlsx 与快照；GFLOPs JSON 在原服务器路径 `/home/yqwang/outputs/CASA-CD/CASA-DualStream/Run2/analysis/flops/run2_deploy_flops.json`（本地 outputs 当前未镜像该 `flops/` 子目录，数值已写入 README/xlsx/快照）。

### 2.6 本地单测与预检

```powershell
python models/test_CASA.py
python models/test_data_pipeline.py
python train_scripts/CASA-DualStream/Run2/validate.py
python train_scripts/CASA-DualStream/Run2/prepare.py --fold-device cpu
```

`validate.py` 内置四臂折叠（≤2e-4）、no-op 守卫、替换层梯度非零与指标自检；`prepare.py` 在本机 CPU 上做真实一步训练 smoke。所有测试依赖仓库内模块，不读取 `outputs/`。当前均已通过；最后一次测试结果（2026-12-19）保留在训练日志/预检日志与 `.codex/STATE.md` 流水账中。

---

## 3. `train_scripts/`

当前顶层目录：

```text
train_scripts/
├─ CASA-DualStream/        # Run7 当前实现（审核复验完成，8/8 正式训练完成并归档；runtime 冻结）；Run6/Run5/Run4/Run3/Run2/Run1 归档
├─ CASA/                   # 更早基线与实验脚本（历史）
├─ CASA-CurvedTriOp/       # 已停训归档
├─ CASA-LRepExpand/        # 历史探索
├─ CASA-LRepOpt/           # 历史探索
├─ CASA-MinorGoal/         # Run7 等历史主线归档
├─ CASA-MoE/               # MoE 探索脚本
├─ CASA-Pyramid/           # 历史主线归档
├─ CASA-RepH/              # RepH 相关历史
├─ CASA-STRAC/             # 已停训归档（Run1 保留）
└─ CASA-TAR-Ablation/      # TAR 消融归档
```

- **当前 Run7 脚本（11 文件，2026-12-25 19:46:08 8/8 完成并归档）**：`train_scripts/CASA-DualStream/Run7/` 包含 `config.py`、`run_one.py`、`pipeline.py`、`validate.py`、`prepare.py`、`bootstrap.py`、`collect_results.py`、`compare.py`、`environment.sh`、`environment_probe.py` 与 `README.md`，与 `models/` 的 Run7 工作树对应。接口、预检口径、本地验证与正式结果见 Run7 README 与 §0。队列运行已完成、runtime 冻结（27 文件，base `a5b6e15`），不要重复启动或修改；正式结果收集/归档已完成，后续复跑须新 runtime、新授权并重新预检。
- 以下 3.1/3.2 为历史轮次归档说明；其中 Run1/Run2 的旧接口、路径与默认调度参数不能直接用于当前 `models/`。

### 3.1 `CASA-DualStream/Run2`（历史归档，11 个文件；不适用于当前 Run7）

| 文件 | 作用 |
|---|---|
| `config.py` | 唯一配置源：ROOT/DATA/WEIGHTS/环境路径、协议 `casa_dualstream_run2_v1`、四臂定义与顺序（`ALL` 优先）、8 个 job、seed 2334、仅 GPU1、默认 `DUAL_SLOTS=2`、`HEADROOM=1024` MiB、参数预算等 |
| `README.md` | Run2 四臂矩阵、8 组清单、环境/路径/预检/并行启动/归档完整说明（与代码同步） |
| `run_one.py` | 单任务启动器：`run_one.py <ARM> <DATASET> --gpu 1 [--resume]`，设置 `CUDA_VISIBLE_DEVICES` 后 exec `models/train_CASA.py` |
| `pipeline.py` | GPU1 队列调度：要求 readiness passed；按 slot/显存预算并行（本机实测 2 个任务并行）；写 `pipeline_status.json`/`placement.json`；处理 SIGTERM；支持 `--dry-run`、`--resume` |
| `validate.py` | 本地/远端四臂 + no-op + 梯度 + 折叠 + 参数计数校验 |
| `prepare.py` | 服务器预检：环境/GPU/显存、四臂 smoke、折叠≤2e-4、逐图评估/manifest；写 readiness/scheduling 等 |
| `bootstrap.py` | 本地打包 `runtime/`、`runtime_bundle.tar.gz`、逐文件 SHA-256 的 `runtime_manifest.json`/`source_manifest.json` 并上传；若远端已有 `readiness.json` 则拒绝覆盖冻结 runtime |
| `environment.sh` | 服务器环境：`conda activate casacd` + `PYTHONPATH`/`LD_LIBRARY_PATH`/`PYTHONUNBUFFERED`；不设置 `CUDA_VISIBLE_DEVICES`，由启动器钉死物理卡 1 |
| `environment_probe.py` | 检查 Python/torch/CUDA/GPU 环境，写 `environment.json` |
| `collect_results.py` | 下载 8 组结果 → `compare.py` → Excel 汇表 → TXT 快照；支持 `--skip-download/--skip-excel/--skip-snapshot` |
| `compare.py` | 读取本地 `result.json` 生成四臂配对对比表 `comparison.md`/`comparison.json`（同数据集内各臂与 ALL 的差） |

- **可覆盖环境变量**：`CASA_REPO`、`DUAL_ROOT`、`DUAL_GPUS`（默认 `"1"`）、`DUAL_SLOTS`（默认 2）；配置的实际路径见 `config.py`，不要硬编码改旧脚本。
- **已完成运行**：2026-12-19 `01:42:38` 启动 → `12:25:52` 完成，共 10 小时 43 分；8/8 成功、`failed=[]`；逐任务时间 2h25m–2h50m 不等，GPU1 上两两并行；仅物理 GPU1 使用。8 个训练日志均恰好有 1 个完整 `TEST RESULTS` 块。
- **结果位置**：本地 `outputs/CASA-DualStream/Run2/<ARM>/<DATASET>/`；远程 `/home/yqwang/outputs/CASA-CD/CASA-DualStream/Run2/`；权重在服务器 `/share_datasets/yqwang/checkpoints/CASA-CD/CASA-DualStream/Run2/`。两组 LEVIR/SYSU 任务目录下都有 `result.json`、`evaluation_manifest.json`、`placement.json`、`training_manifest`/`arch`/`deploy_check` 等；根目录有 `pipeline_status.json`、`pipeline_stdout.log`、`comparison.md`、`comparison.json`、`readiness.json`、`scheduling.json`、manifest 和 runtime 压缩包。
- **历史状态**：Run2 已于 2026-12-19 全部完成并归档，无需再启动；其 runtime 已冻结，不能覆盖。Run2 不是当前队列（当前 Run7 状态见 §0 与 §3 顶部说明）。

### 3.2 归档/历史脚本

- `CASA-DualStream/Run1/`：仍是完整 11 文件归档（协议 `casa_dualstream_run1_v1`）；**不能**直接用来跑当前 `models/`（旧 `--module/--decoder` 接口已改）。Run1 的结果与源码快照仍在 `docs/temporary/CASA-DualStream/Run1/`。
- 更早的历史 CASA-MinorGoal Run7、CASA-STRAC、CurvedTriOp、CASA-Pyramid、TAR-Ablation 等只作历史归档；改模型前先确认属于哪一条线。需要复现旧轮时，从 git 历史或对应的 runtime 快照取回旧 `models/`，不要覆盖当前 `models/`。

---

## 4. `tools/`

### 4.1 通用工具

| 文件/目录 | 作用 |
|---|---|
| `tools/download_training_results.py` | 从服务器下载指定 `--tag/--run` 的训练日志与评估产物到本地 `outputs/<tag>/<run>/` |
| `tools/extract_metrics_to_excel.py` | 解析完整 TEST 块并增量写入 `docs/experiment_metrics.xlsx`（保留历史行） |
| `tools/models_to_txt.py` | 把指定轮的源码文件（当前 Run7 为 13 个 `.py`；历史轮次用各自冻结源码）与 `experiment_metrics.xlsx` 指标行合成 TXT 快照 |
| `tools/param_breakdown.py`、`tools/analyze_context_modules.py` 等 | 参数/模块诊断辅助；历史 Run2 四臂汇总对比由 `train_scripts/CASA-DualStream/Run2/compare.py` 生成（当前 Run7 用 `Run7/compare.py`） |
| `tools/CASA-DualStream/Run2/` | 本轮分析/审计脚本 6 个：`audit.py`、`data.py`、`features.py`、`retrieval.py`、`stage_analysis.py`、`tables.py` |
| `tools/tests/` 等 | 工具自测/历史辅助 |

- `tools/CASA-DualStream/Run2/stage_analysis.py` 在服务器生成冻结特征探针、统计与宽度/读回分析；产物在 `outputs/CASA-DualStream/Run2/analysis/`。
- `tools/CASA-DualStream/Run2/tables.py` 用位置参数 `widths`/`readback`（重测）与 `render-widths`/`render-readback`（仅由 JSON 重渲染）负责 §2.4、§6.2–6.4 附加表；数据/特征由对应脚本产出；导出内容与口径见 [Run2 附加导出表](docs/temporary/CASA-DualStream/Run2/Run2_附加导出表.md)。注意这些是冻结特征/固定子集的离线诊断，不是端到端新模型结果。
- 旧的 `tools/CASA-MinorGoal/`（含 Run13 diagnostics）、`tools/CASA-STRAC/`、`tools/simulation/` 等均保留为历史。

---

## 5. `outputs/`（不入 git）

### 5.1 本地结构

```text
outputs/
├─ CASA-DualStream/
│  ├─ Run1/                  # Run1 历史日志与结果（归档参考）
│  └─ Run2/
│     ├─ ALL/{LEVIR-CD-256,SYSU-CD-256}/
│     ├─ WO_ATTN/{LEVIR-CD-256,SYSU-CD-256}/
│     ├─ WO_MCCD/{LEVIR-CD-256,SYSU-CD-256}/
│     ├─ BASE/{LEVIR-CD-256,SYSU-CD-256}/
│     ├─ analysis/
│     │  ├─ attention/  audit/  calibration/  data/  features/
│     │  ├─ readback/  retrieval/  stability/  widths/
│     │  └─ (flops/ 仅在服务器；GFLOPs 结果已入文档)
│     ├─ runtime/            # 本地打包的冻结运行时副本
│     ├─ comparison.md / comparison.json
│     ├─ pipeline_status.json / pipeline_stdout.log
│     ├─ readiness.json / readiness_server.json
│     ├─ preflight.log / preflight_server.log
│     ├─ scheduling.json / environment.json
│     └─ source_code.tar.gz / runtime_bundle.tar.gz / manifests
├─ remote_cmds/              # 本地-服务器传输与远控脚本
├─ ...
```

- **Run7（当前轮）本地与远端**：本地 `outputs/CASA-DualStream/Run7/` 已含 8 个正式任务产物（`<ARM>/<DATASET>/` 的日志、`result.json`、`evaluation_manifest.json`、`per_image_cm.npz`、`run_manifest.json`、`arch.json`、`deploy_check.json` 等）、`comparison.md/json`、`pipeline_status.json`、`pipeline_stdout.log`、`readiness.json`、`scheduling.json`、`analysis/flops/run7_deploy_flops.json`、`source_snapshot/` 及运行时/源码包/manifests。正式任务输出与权重也在服务器 `/home/yqwang/outputs/CASA-CD/CASA-DualStream/Run7/<JOB>/<DATASET>/` 与 `/share_datasets/yqwang/checkpoints/CASA-CD/CASA-DualStream/Run7/<JOB>/<DATASET>/`；队列 2026-12-25 19:46:08 8/8 完成，产物已下载并校验（8/8 `complete=true`、`issues=[]`）。上面的 Run1/Run2 树是历史轮次布局参考。
- 每个任务目录下：`train_log.txt`、`result.json`、`operating_point.json`、`evaluation_manifest.json`、`per_image_cm.npz`、`run_manifest.json`、`arch.json`、`deploy_check.json`、`module_diagnostics.jsonl`、`placement.json` 等。
- `analysis/` 下各子目录都有对应分析 JSON/CSV/txt 及 `runtime_manifest.json`/`source_manifest.json`/`analysis.tar.gz`；Run2 分析共约 214 个文件。`flops/run2_deploy_flops.json` 位于服务器 Run2/analysis/flops，未同步到本地（但 GFLOPs 已归档到文档）。
- `outputs/remote_cmds/` 内的 `run.py`/`launch_remote.py`/文件传输脚本是服务器操作辅助；连接配置只从 `.vscode/sftp.json` 读取，严禁把凭据内容粘到文档或终端输出里。

---

## 6. `docs/`

```text
docs/
├─ experiment_metrics.xlsx   # 跨轮指标汇总表（唯一 sheet: metrics）
├─ RSML-3_服务器环境与变化检测数据系统说明.md   # 服务器/RSML-3 背景记录
├─ 20261202汇报整理/          # 汇报材料
├─ experiments/              # 各实验记录/历史结果归档（364 个跟踪文件）
├─ simulation/               # 仿真归档（23 个跟踪文件）
├─ temporary/                # 临时方案/快照/历史想法
│  ├─ CASA-DualStream/
│  │  ├─ Run1/models_and_metrics_CASA-DualStream_Run1.txt
│  │  ├─ Run2/
│  │  │  ├─ DualStream_Run2_四库分析与重构方案.md
│  │  │  ├─ Run2_附加导出表.md
│  │  │  └─ models_and_metrics_CASA-DualStream_Run2.txt
│  │  ├─ Run6/                 # 2026-12-23 已归档方案 §8、TXT 快照与审核材料
│  │  └─ Run7/DualStream_Run7_固定阈值F1优化与两库训练方案.md  # 当前方案；2026-12-25 8/8 正式完成，结果与 TXT 快照已同步
│  └─ 过去的想法和快照/       # 大量历史设计文档与阶段快照
└─ 参考文献/                  # 文献与 PDF（2026-12-19 清理后入库）
```

- **指标表**：`docs/experiment_metrics.xlsx` 仅 `metrics` 一个 sheet，14 列依次为 `Tag, Run, Experiment, Dataset, Recall, Precision, OA, F1, IoU, Kappa, Params(M), Trainable(M), FLOPs(G), Mode`。当前共 599 行（598 条数据行，145 行含 FLOPs(G)；含 Run7 8 行完整指标/参数/GFLOPs，以及 Run2/Run6 等历史归档），其中 `Params(M)`=部署参数、`Trainable(M)`=训练参数；表中有 6 行历史 `Run=None` 残留和部分历史空 FLOPs。Run7 8 行已由 collect 流程写入并回填 GFLOPs；保留全部历史行，不要手工改数。正式指标数值以完整 TEST 块和快照为准。
- **TXT 快照（按轮冻结）**：Run2/Run6 的 `docs/temporary/CASA-DualStream/<Run>/models_and_metrics_CASA-DualStream_<Run>.txt` 分别整合当轮源码与指标行，是历史冻结快照，不随当前 `models/`（Run7）变化；Run6 快照见 `docs/temporary/CASA-DualStream/Run6/models_and_metrics_CASA-DualStream_Run6.txt`。Run7 的 TXT 快照已由 `Run7/collect_results.py` 下载并校验远端冻结 `source_code.tar.gz` 后生成（13 源码 + 598 指标行，145 行含 FLOPs），不能用当前 `models/` 回写历史快照。
- **Run2 文档**：主方案/分析为 `DualStream_Run2_四库分析与重构方案.md`（四库统计、冻结特征探针、检索/归一化/附加导出分析、最新模型结构、§7 实现/预算/四臂、§8 复现、附录导出表）；`Run2_附加导出表.md` 是 §2.4 宽度和 §6.2–6.4 读回等的完整补充表；完整训练/指标/参数/GFLOPs 归档见快照。文档中的小数据以 tables JSON 为准，若重复分析出现 1px/截断 tie 差异，以最新导出表和执行口径为准。
- **历史归档**：`docs/temporary/过去的想法和快照/` 保存历史 CASA-MinorGoal Run7、Run10、TAR 消融、CurvedTriOp、RepH 等历史文档，以及 `CASA-DualStream_Run1_models改造设计.md` 等旧方案；Run3/Run4/Run5 的方案与快照也在 `docs/temporary/CASA-DualStream/` 对应章节目录。Run1 结果另见 `docs/temporary/CASA-DualStream/Run1/`。根 README 的 Run1 设计文档链接已指向归档路径。
- **参考文献**：`docs/参考文献/` 已在 2026-12-19 清理提交中作为文档资料整体入库（包括 PDF，约 670MB、104 个文件），后续提交注意不要误带其他临时 PDF；权重/数据/输出仍不入库。

---

## 7. 服务器与 GitHub

### 7.1 服务器路径

| 内容 | 路径 |
|---|---|
| 服务器项目目录 | `/home/yqwang/projects/CASA-CD` |
| 数据根（四库） | `/share_datasets/CD`（`LEVIR-CD-256`、`SYSU-CD-256`、WHU、CDD 同根目录） |
| 预训练权重 | `/home/yqwang/projects/CASA-CD/pretrained_weight/mobilenet_v2-b0353104.pth` |
| **Run7 输出/工作根（当前）** | `/home/yqwang/outputs/CASA-CD/CASA-DualStream/Run7` |
| **Run7 冻结运行时（当前）** | `/home/yqwang/outputs/CASA-CD/CASA-DualStream/Run7/runtime`（27 文件，base `a5b6e15`；预检通过，8/8 完成并归档；冻结不得修改） |
| **Run7 训练权重（当前）** | `/share_datasets/yqwang/checkpoints/CASA-CD/CASA-DualStream/Run7/<JOB>/<DATASET>/` |
| **Run7 预检/状态日志（当前）** | `/home/yqwang/outputs/CASA-CD/CASA-DualStream/Run7/readiness.json`、`pipeline_status.json`、`pipeline_stdout.log`、`preflight_server.log` |
| Run2 输出/工作根（历史） | `/home/yqwang/outputs/CASA-CD/CASA-DualStream/Run2` |
| Run2 冻结运行时（历史） | `/home/yqwang/outputs/CASA-CD/CASA-DualStream/Run2/runtime` |
| Run2 训练权重（历史） | `/share_datasets/yqwang/checkpoints/CASA-CD/CASA-DualStream/Run2/<ARM>/<DATASET>/` |
| Run2 GFLOPs 测量（历史） | `/home/yqwang/outputs/CASA-CD/CASA-DualStream/Run2/analysis/flops/run2_deploy_flops.json` |
| Python 环境 | `/home/yqwang/miniforge3/envs/casacd`（Python 3.10；PyTorch/CUDA/fvcore 版本见服务器 `environment_probe.py` 输出与 `environment.json`） |

- 连接统一通过 `.codex/ssh.py`（单条命令）与 `outputs/remote_cmds/`（上传/下发/后台启动）完成；连接信息只从 `.vscode/sftp.json` 读取，**禁止输出凭据或把 URL/密码写入日志**。服务器上本项目还有旧 `.codex/server_status.py` 可查看运行状态。
- `environment.sh` 实际内容：`conda activate casacd`，并设置 `PYTHONPATH`（含 mamba_base 的 `/home/yqwang/miniforge3/envs/mamba_base/lib/python3.10/site-packages`）、`LD_LIBRARY_PATH`（含 torch/lib 与 env lib）、`unset CUDA_VISIBLE_DEVICES`、`PYTHONUNBUFFERED=1`。非登录 shell 直接 `python` 可能不是 casacd 环境，先 `source environment.sh`。

### 7.2 GPU 约定

- **当前（2026-12-26 00:20）**：服务器有 2× RTX 5090 32GB。Run7 队列已于 2026-12-25 19:46:08 8/8 完成，8 个任务全部 `exit_code=0`、`failed=[]`、`complete=true`；当前无 Run7 活跃任务，runtime 冻结。运行期间仅使用物理 GPU1（预算 31,583 MiB、`DUAL_SLOTS=3`、按显存最多并行 2 个任务）；GPU0 期间被外部进程占用（约 30.5 GiB、70%+），未触碰。
- 本项目运行只使用获授权的物理 GPU1；启动前先 `nvidia-smi` 与进程检查；若 GPU1 被外部任务占用，按排队脚本等待，不抢卡、不杀无关进程。`run_one.py --gpu 1` 通过 `CUDA_VISIBLE_DEVICES=1` 钉死物理 GPU，`pipeline.py` 还会写 `placement.json` 留痕。**Run7 队列已完成归档（8/8）；不要重复启动、重跑或修改其冻结 runtime。**
- 显存预算按实测安排并行：Run7 用 `DUAL_SLOTS=3` 的上限 + 显存预算/`HEADROOM=1024` MiB 约束（实际同时最多 2 个任务，预算拒绝第 3 个）；启动前检查 `pipeline_status.json`、GPU 与进程。历史：Run2 曾在 GPU1 上两 job 并行（10h43m 完成 8 个 job）。

### 7.3 GitHub

- 远端仓库 `origin`、分支 `main`、凭据助手 Git Credential Manager；此前提交已用 `GIT_TERMINAL_PROMPT=0 git push origin main` 成功推送到 GitHub。关键提交：Run7 实现 `32bf860`、审核修订 `a5b6e15`、启动状态同步 `990c8a2`；历史：Run2 结果与快照 `1f0e299`，AGENTS/STATE 更新 `897ab6a`，工作区清理 `7897012`，原交接文档更新 `5b6bb6a`；后续以 `git log -1` 为准。
- 提交前务必 `git status` 逐项确认，只暂存本次相关文件；不要把 `outputs/`、权重、凭据或无关历史脏改动带进去。当前已完成一次工作区大清理并推送，正常状态下 `git status --short` 应为空或只有本次改动。
- 网络/推送失败时保留错误信息检查；不要把 token/密码贴到日志或 issue。`main` 推送前后均以 `git log -1` 为准。

---

## 8. 常用操作清单

### 8.1 改代码/方案后本地验证

```powershell
python models/test_CASA.py
python models/test_data_pipeline.py
python -m unittest discover -s tools/tests
$env:DUAL_ROOT = (Join-Path (Get-Location) '.tmp\run7_validate')
python train_scripts/CASA-DualStream/Run7/validate.py
python train_scripts/CASA-DualStream/Run7/prepare.py --fold-device cpu --allow-synthetic-data
git status --short
```

当前 Run7 的本地复验命令与结果见 Run7 README 与 §10；`prepare.py` 的合成预检会写出 `real_data_checked=false`、`server_ready=false`，不能当作真实数据 CUDA 预检。有四臂变更时按本文件工作约定补齐：训练/部署参数、部署折叠一致性（≤2e-4）、no-op 守卫、替换层梯度非零、逐图 TP/FP/FN、完整 TEST 块；并同步对应的指标/快照文档。

### 8.2 服务器同步与预检（仅在新建/重开轮次时；Run7 已 8/8 完成并归档，禁止重跑）

```powershell
# 以下为 Run7 模板：Run7 已于 2026-12-25 04:42 上传并通过真实数据 CUDA 预检、04:45 启动；
# 当前不要执行 bootstrap.py 或重跑 prepare.py，只有新轮次/新授权时才使用。
python train_scripts/CASA-DualStream/Run7/bootstrap.py
python .codex/ssh.py "cd /home/yqwang/outputs/CASA-CD/CASA-DualStream/Run7/runtime/train_scripts/CASA-DualStream/Run7 && bash -lc 'source environment.sh && CUDA_VISIBLE_DEVICES=1 python prepare.py --fold-device cuda'"
```

- 已冻结的 runtime 不得原地修改；确需改动须新 runtime、重跑预检、更新 manifest 并在 `.codex/STATE.md` 记录原因。Run7 当前 runtime（27 文件，base `a5b6e15`）在预检通过后冻结运行（现 8/8 完成并归档），且远端已有 `readiness.json`，`bootstrap.py` 会拒绝覆盖。
- 服务器路径与环境以 Run7 `config.py`、`README.md` 和 §7.1 为准；不要照抄 Run2 历史路径。

### 8.3 启动/查询/停止队列

```powershell
# 查询当前 Run7 状态/日志（只读；Run7 已完成归档）
python .codex/ssh.py "cat /home/yqwang/outputs/CASA-CD/CASA-DualStream/Run7/pipeline_status.json"
python .codex/ssh.py "tail -n 40 /home/yqwang/outputs/CASA-CD/CASA-DualStream/Run7/pipeline_stdout.log"

# 启动模板（仅新轮次/明确授权且未运行时；Run7 已完成归档，不重复执行）
python outputs/remote_cmds/launch_remote.py "cd /home/yqwang/outputs/CASA-CD/CASA-DualStream/Run7/runtime/train_scripts/CASA-DualStream/Run7 && bash -lc 'source environment.sh && python pipeline.py'" /home/yqwang/outputs/CASA-CD/CASA-DualStream/Run7/pipeline_stdout.log
```

停止时先查 pid：

```powershell
python .codex/ssh.py "ps -u yqwang -o pid,pgid,cmd | grep -E 'pipeline[.]py|train_CASA[.]py' | grep -v grep"
```

确认后只 kill 当前 run 对应的 `pipeline.py`（`kill -TERM <pid>`；`pipeline.py` 会处理 SIGTERM 并清理子进程）。不要顺手杀 GPU0 的无关进程。**Run7 队列已完成归档，无 active 任务；除非新轮次/明确授权，不要重启。** `.codex/STATE.md` 有历史查询命令和轮次记录。

### 8.4 结果收集与归档

```powershell
python train_scripts/CASA-DualStream/Run7/collect_results.py
# 可选：--skip-download --skip-excel --skip-snapshot
```

- Run7 已于 2026-12-25 19:46:08 8/8 完成并归档：8 个任务均 `exit_code=0`、完整 `TEST RESULTS`，`comparison.json` 为 `complete=true`、`issues=[]`（17 列校验包含 `complete`/`issues`/异常安全）；下载后 compare 渲染层曾因验证行格式报错，已修复 `compare.py` 的 `format_validation_row` 并在 `validate.py` 增加渲染回归，随后 collect 已更新 Excel/TXT。历史结果保留；重新运行 collect 不会清历史行或破坏冻结快照。
- 流程：`tools/download_training_results.py --tag CASA-DualStream --run Run7` 下载产物 → `fetch_remote_source` 从远端拉取冻结 `source_code.tar.gz` 并按 `runtime_manifest.json`/`source_manifest.json` 校验 SHA-256 → `compare.py`（8 任务完整性、部署/逐图/诊断字段、11 项配对）→ 通过后 `extract_metrics_to_excel.py` → 解压冻结源码为 `source_snapshot` 并 `models_to_txt.py` 生成 Run7 TXT。Run7 正式指标与部署 GFLOPs 已按流程写入 xlsx 与 Run7 TXT；不改 Run2/Run6 历史行与快照。
- GFLOPs 复核命令思路：在服务器 `casacd` 环境加载对应的部署模型，`switch_to_deploy()`、eval、FP32，用 `fvcore.nn.flop_count` 对 `(x_a, x_b)`（各 `1×3×256×256`）计数；返回字典的 `flops` 已是 GFLOPs（1e9 FLOPs），不要再除 1e9。历史 Run2 的 GFLOPs JSON 在服务器 `Run2/analysis/flops/run2_deploy_flops.json`（回填值见 §0），不要用已停用的 `tools/benchmark_casa.py` 测 Run2 历史架构。

---

## 9. 常见坑（2026-12-26 Run7 完成归档后更新）

1. **不要把当前 `models/` 当成 Run6 或更早代码**：Run7 接口是 `--arm {B,L,E,H}` 与 `--rank-weight`；Run6 及更早脚本、README 的命令不能直接照抄。需要旧轮代码时从对应 git 提交或旧 runtime 取回（Run6 runtime `e185190` 冻结）。
2. **不要修改冻结 runtime**：Run7 当前 runtime（27 文件，base `a5b6e15`，2026-12-25 04:42 真实数据 CUDA 预检通过）在服务器 `/home/yqwang/outputs/CASA-CD/CASA-DualStream/Run7/runtime`，已 8/8 完成并归档，冻结不得原地修改；确需改动须新 runtime、新目录重跑预检并在 `.codex/STATE.md` 记录原因，且远端 `readiness.json` 会让 bootstrap 拒绝覆盖。历史 Run6（28 文件，base `e185190`）、Run5 runtime 同样冻结，本地 `outputs/CASA-DualStream/Run6/runtime/` 与服务器 runtime 不得原地改动。
3. **不要覆盖/重复启动 GPU1 队列**：Run7 队列已于 2026-12-25 19:46:08 8/8 完成并归档；不要重复启动 `pipeline.py` 或重跑任务。历史 Run2 已 8/8 完成且 GPU1 释放；若重新开跑先看 `pipeline_status.json`、GPU 与进程。
4. **服务器只准用 GPU1**：GPU0 常被他人任务占用；不能因为想要“更快”切到 GPU0。启动必须经过 `run_one.py`/`pipeline.py` 的物理卡绑定。
5. **显存/并行**：不要按旧轮预算拍脑袋并行；Run7 用 `DUAL_SLOTS=3` + 显存预算/`HEADROOM=1024` MiB，实测在预算拒绝时会保留已运行任务（当前实际 2 个并发），但不可假定可塞第 3 个；并行期间留意 OOM；失败保留日志/权重，先定位再重跑。
6. **FLOPs 两处易错**：`fvcore.flop_count` 返回的 `flops` 已经是 GFLOPs，不要再除以 1e9；日志 TEST 块没有 FLOPS 行，重建 Excel 会清零，要回填。GFLOPs 是支持算子口径，不含 unsupported 的双曲/逐元素算子。
7. **选模口径**：Run7 八个计划任务（以及历史 Run2–Run6 同口径）使用 `val` 选模，manifest 记 `selection_split="val"`、`independent_test=true`；如果改用 test 选模，必须标注“test 参与选模”，不能称独立盲测，也不能与 val 选模数字直接等同。
8. **指标来源**：正式指标只取完整 `TEST RESULTS` 块；中断的 `.dup-*` 目录没有 TEST 块会被汇表跳过，不要手填。xlsx/snapshot 四位原始值（如 BASE/SYSU F1=0.797250）与百分比两位显示（79.72）有舍入显示差异，属同一原始值，不是错误。
9. **xlsx 历史行不要乱改**：当前 598 条数据行（599 含表头），145 行有 FLOPs(G)；Run7 8 行已由 collect 写入并回填 GFLOPs，Run2（8 行）、Run6（10 行）等均已归档。历史行和 6 行 `Run=None` 残留保持不动；重建/汇表时确认保留已有单元格。
10. **按轮收集脚本**：Run7 `collect_results.py` 全量重跑会下载产物、校验远端冻结 source 后才更新 Run7 的 Excel/TXT 快照；历史 Run2 的 `collect_results.py` 重建 Excel 会清空旧 FLOPs，不可用当前 `models/` 重算/回写历史快照（旧 Run2 快照是冻结历史包）。
11. **BOM/CRLF**：PowerShell 写服务器脚本可能带 UTF-8 BOM 或 CRLF，远端 Python 有时不兼容；优先用本地 Python/模板生成 LF、UTF-8 无 BOM 的文件，并跑 `validate.py`/语法检查。
12. **MSYS/bash 路径改写**：Git Bash 会把命令里的 `/home/...` 参数改写成 `C:/...`；传服务器路径要放进命令字符串内部，或使用 `outputs/remote_cmds/` 脚本。
13. **PowerShell Select-String 语法**：在 pwsh 里使用 `Select-String -LiteralPath <file> -Pattern ...`（不要写 `-File`/`-Line`），查日志/JSON 时注意编码；大输出可保存文件再读，不要整段塞进对话。
14. **不要动无关文件和他人进程**：GPU0 外部任务、其他使用者目录、`.vscode/sftp.json` 凭据、预存无关脏文件都不能碰/提交。清理提交已完成，后续只 stage 本次改动。
15. **Git push**：`$env:GIT_TERMINAL_PROMPT='0'; git push origin main`；若用户没有要求部署/推送的明确范围，先确认只提交本次相关文件，不带 outputs 或权重。凭据助手失效时不要把密码/证书粘到日志。
16. **数据口径**：四库原始数据不在 git；Run7 本轮 8 组与历史 Run2–Run6 正式训练都只覆盖 LEVIR/SYSU，WHU/CDD 尚未端到端训练；Run2/Run4 文档中的四库分析是冻结特征/统计诊断，不是 WHU/CDD 的端到端结果。
17. **`.codex/STATE.md` 与本文关系**：STATE 记录逐日操作流水，可能有旧路径/旧数字；当前 `models/` 状态以本文 §0、根 README 工作树节、`models/README.md` 与 Run7 方案/README 为准；Run7 已完成 8/8 并归档，正式结论、参数、GFLOPs 见根 README Run7 节、Run7 TXT 快照与 xlsx。Run6 为上一轮归档（方案 §8.1、Run6 TXT 快照仍冻结）；`RUN7_TASK.md` 等历史任务单不再代表当前主线。
18. **不伪造指标**：只有 TEST 块/正式评估产物存在时才可写数字；单 seed、无方差/显著性结论必须保留不确定性表述，不得把冻结分析探针当端到端提升。

---

## 10. 未结事项与下一步

- **说明**：以下为跨轮遗留事项；Run7 已 2026-12-25 8/8 完成并归档（结果见 §0 与根 README Run7 节/TXT），Run6 为上一轮归档（§0、Run6 方案 §8.1），Run5/Run4 见 §0 及各自方案。
- **Run7 已完成正式训练并归档（2026-12-25）**：`models/`/`Run7` 脚本完成实现、审核修订与复验，04:42 上传 runtime `a5b6e15`、真实 CUDA 预检通过，04:45:49 在 GPU1 启动，19:46:08 8/8 完成（15h00m19s，`failed=[]`，完整 TEST/折叠≤1.07e-6、二值差0）；8 组正式 test F1、参数与 GFLOPs（0.9423–1.0386）、限制与归档路径见 §0/根 README/TXT。结果已校验并同步 xlsx（598 行/145 FLOPs）与 Run7 TXT；Run7 runtime 冻结，Run6 也冻结。
- **Run6 已完成正式训练并归档**：归档的 Run6 代码、`train_scripts/CASA-DualStream/Run6/`、两轮审核修订/本地验证与服务器真实数据 CUDA 预检（runtime `e185190`）已冻结；10/10 于 2026-12-23 21:04:24 完成并归档。当前 `models/` 是 Run7，Run6 复现需从 git 历史或 Run6 冻结 runtime 取回；正式 test F1 与实测 GFLOPs 见 §0 和 Run6 方案 §8.1。当前没有获授权的待跑 Run6 队列；不得覆盖冻结 runtime 或重复启动已有 10 组（重跑须新 runtime/新授权）。
- **WHU / CDD 尚未进行端到端训练评估**：Run7 本轮 8 组与历史 Run6（10 组）、Run5（8 组）等都只覆盖 LEVIR、SYSU；WHU/CDD 只在 Run2/Run4 分析阶段做了四库统计和冻结特征/检索诊断，不能写成模型效果。
- **多 seed 与统计显著性**：Run5 单 seed 下 LEVIR 四臂极差 0.225 pp、SYSU `ALL` 低于关闭注意力 `WO_ATTN` 0.446 pp，不支持注意力/自由原型有可辩护净收益；两库均未达本轮阶段目标（LEVIR 91%、SYSU 83%）。Run4 单 seed 下 SYSU 各注意力臂也均低于 `WO_ATTN`/`BASE`。若要把任何结构增益作为稳定结论，需要更多 seed（含初始化/训练方差）和同口径配对检验，并按现有泄露/口径约定报告。
- **Run7 后续复跑/新轮次**：Run7 已完成 8/8 并归档，不再重跑；若修改模型或数据协议需新 runtime、新授权并重新预检；新轮次结果按 §8.4 与文档同步流程处理。
- **GFLOPs 自动回填/复测**：Run7/Run6 部署 GFLOPs 已实测并写入 xlsx/TXT（Run7 JSON `Run7/analysis/flops/run7_deploy_flops.json`：B/L/E/H 0.9423/1.0189/1.0301/1.0386，unsupported 11/12/18/19；fvcore 支持算子口径，非完整算术量或延迟）。后续若改 fvcore 版本、分辨率或折叠配置须重测，重建 xlsx 时保留既有数字。
- **新改动同步流程**：按本文件工作约定每轮跑完更新根 README 对应小节、`models/README.md` 开关/参数表、`docs/experiment_metrics.xlsx` 与对应轮 TXT 快照（Run7 已按此完成：598 数据行/145 FLOPs、13 源码+598 指标行的 Run7 TXT，Run6 快照保持冻结）；本文档在状态/结果变化后同步。

---

## 11. 历史版本快速索引

| 版本 | 用途/状态 | 备份位置 |
|---|---|---|
| Run7 (`casa_dualstream_run7_v1`) | **当前 `models/` 工作树（2026-12-24 本地实现，2026-12-25 审核修订、真实预检与 8/8 正式训练完成并归档；19:46:08 完成、15h00m19s、failed=[]；test LEVIR/SYSU F1 B 90.91/81.84、L 91.01/—、E 91.05/—、H 91.04/—、B_R —/82.25、E_R —/83.29、H_R —/82.73；部署 GFLOPs .9423/1.0189/1.0301/1.0386）**；B/L/E/H，MCCD-GP+局部交互/E/H 检索+DCR，8 计划任务仅 LEVIR/SYSU，runtime base `a5b6e15` 冻结 | `models/`（当前树）、`train_scripts/CASA-DualStream/Run7/`、Run7 方案与 TXT 快照、`outputs/CASA-DualStream/Run7/` 及服务器 `/home/yqwang/outputs/CASA-CD/CASA-DualStream/Run7/` |
| Run6 (`casa_dualstream_run6_v1`) | **上一轮完成并归档主线**：10/10 正式完成（2026-12-23 21:04:24），本地/服务器 CUDA 预检通过，runtime `e185190` 冻结，正式 F1 与 GFLOPs 见 §0 和 Run6 方案 §8.1 | git 历史、`train_scripts/CASA-DualStream/Run6/`、`docs/temporary/CASA-DualStream/Run6/`、`outputs/CASA-DualStream/Run6/`、服务器 runtime `e185190` |
| Run5 (`casa_dualstream_run5_v1`) | **上一轮完成并归档主线**，8/8 完成并归档；代码在 git 历史 | `train_scripts/CASA-DualStream/Run5/`、`docs/temporary/CASA-DualStream/Run5/`、`outputs/CASA-DualStream/Run5/`、git 历史 |
| Run4 (`casa_dualstream_run4_v1`) | 上一轮完成主线，8/8 完成并归档；代码在 git 历史 | `train_scripts/CASA-DualStream/Run4/`、`docs/temporary/CASA-DualStream/Run4/`、`outputs/CASA-DualStream/Run4/`、git 历史含提交记录 |
| Run3 (`casa_dualstream_run3_v1`) | 上一轮主线，8/8 完成并归档 | `train_scripts/CASA-DualStream/Run3/`、`docs/temporary/CASA-DualStream/Run3/`、git 历史含提交记录 |
| Run2 (`casa_dualstream_run2_v1`) | 上一轮主线，8/8 完成；被 Run3 取代并保留归档 | `train_scripts/CASA-DualStream/Run2/`、`docs/temporary/CASA-DualStream/Run2/`、`outputs/.../Run2/` |
| Run1 (`casa_dualstream_run1_v1`) | 4 臂 × LEVIR/SYSU 已完成；被 Run2 取代，归档 | TXT 快照 `docs/temporary/CASA-DualStream/Run1/`、`outputs/.../Run1/`、git `8269647` |
| 历史 CASA-MinorGoal Run7 | 2026-12-17 前主线，已回退归档（与当前 CASA-DualStream Run7 不同轮） | git `0752b0f`、`docs/temporary/过去的想法和快照/` |
| CASA-STRAC / CurvedTriOp | 已停训/归档（CurvedTriOp 仅完成 ALL/SYSU 一臂） | git `392f2db` / `b462694`；历史文档归档 |
| TAR Ablation 等 | 历史消融归档 | `docs/temporary/`、相关 `train_scripts/`、git |
| MoE / RepH / Simulation | 独立探索/历史归档 | `models_MoE/`、`models_RepH/`、`docs/simulation/` |

> 如需旧轮命令，先从对应 `train_scripts/<...>/<Run>/README.md` 与 Git 历史确认环境与接口；不要拿旧轮指令直接驱动当前 `models/`。
