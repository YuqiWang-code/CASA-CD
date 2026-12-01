# CASA-STRAC / Run1 预检报告（2026-12-01，服务器 RSML-3）

协议 `casa_strac_run1_v1`。本轮只做**诊断与验证**：模型重构、Run1 套件、冻结 runtime、静态审计、单测、真实 batch-32 短训 + 全量 val 预检、诊断工具冒烟。**没有启动正式训练**（20 个任务仍未训练，训练需用户另行批准）。

## 1. 环境与冻结 runtime

| 项 | 值 |
|---|---|
| 机器 | RSML-3，NVIDIA GeForce RTX 5090 32 GB ×2（预检只用 GPU0） |
| python / torch / cuda / driver | 3.10.21 / 2.14.0+cu132 / 13.2 / 595.80 |
| SDPA 后端 | flash / mem_efficient / math 均可用 |
| runtime | `/home/yqwang/outputs/CASA-CD/CASA-STRAC/Run1/runtime` |
| base commit | `ec09254`（Rewrite models as CASA-STRAC and add the Run1 experiment suite） |
| 冻结文件 | 34 个（`models/**` + `train_scripts/CASA-STRAC/Run1/*`），逐文件 SHA-256 写入 `runtime_manifest.json`；`source_manifest.json` 记 20 个 job、`selection_split=val`、`initialized_from=fresh MobileNetV2 pretrained weights` |
| 传输 | sftp 子系统自 2026-11-24 不可用，bootstrap 改走 `outputs/remote_cmds/push_file.py`（exec 通道，base64） |
| 指纹一致性 | `source_manifest.base_commit` 是打包时的 HEAD（`ec09254`）；此后为预检修正了 reservation/forecast、单测无 pytest 运行器和诊断工具。本地复核 `runtime_manifest.json` 的 34 个 SHA-256 与最终提交树的 `models/**` + `train_scripts/CASA-STRAC/Run1/*` 逐文件相同（0 mismatch），因此 manifest 才是这棵 runtime 的权威指纹。诊断工具不在 runtime 内，单独推到 `ROOT/tools/`。 |

GPU 协作情况：预检开始时 GPU1 被他人任务占满（31,250 / 32,607 MiB），GPU0 已用 15,510 MiB、空闲约 17 GiB；本轮峰值 12.7 GiB 可容纳，未停止任何无关进程。

## 2. 静态审计与单测（服务器，同一冻结 runtime）

`python validate.py` 8 项全过：

| arm | trainable | deploy | fold maxdiff | 二值差 (4 级) |
|---|---:|---:|---:|---|
| LEGACY-2334 | 2,072,276 | 2,025,667 | 1.788e−07 | 0 |
| REFINE-2334 | 2,079,594 | 2,030,422 | 1.192e−07 | 0 |
| STRAC_FIXED-2334 | 2,096,540 | 2,042,758 | 1.192e−07 | 0 |
| STRAC_PLAIN-2334 | 2,092,060 | 2,042,758 | 1.192e−07 | 0 |
| STRAC_FULL-2334 | 2,096,540 | 2,042,758 | 1.192e−07 | 0 |

- 初始化开关：`PLAIN` vs `FULL` 差 0.00e+00（只差 `T_s` 的 aux 分支），`FIXED` vs `FULL` 差 5.90e−06。
- 公平性：`encoder./tar./decoder./head./context.guide.` 冻结前缀逐位相同；`refine["fine.fuse.weight"] == full["fine.fuse.weight"][:, :80]`；STRAC `axis_report` 报 query_tokens 32,768、per_query_kv 40、unique_kv_tokens [512, 32]。
- 梯度：guide 1.49e−02–1.69e−02、head 0.48–4.80、q_proj 0–2.44e−02（REFINE 无 q_proj，按设计为 0）；no-op 守卫 logit 变化 6.38e−02。
- 单测：`test_strac.py` 33 项全过。服务器环境没有 pytest，`test_strac.py` 自带 `run_all()`（`__main__` 检测不到 pytest 时逐条执行），`prepare.py` 的 `unit_tests()` 会自动走这条路径。

## 3. 预检：真实 batch-32 20 步 + 全量 val

`python prepare.py --fold-device cuda:0 --preflight-device cuda:0`。每个 arm-instance：随机初始化 → Adam 20 步（真实 train loader）→ 全量 val → 记录步时/峰值显存/val 指标/tiny-object 切片。

| arm | dataset | ms/step | peak MiB | val F1（随机权重，仅验管道） | 全量 val s |
|---|---|---:|---:|---:|---:|
| LEGACY-2334 | SYSU | 185 | 9,522.9 | 0.0192 | 17.4 |
| LEGACY-2335 | SYSU | 166 | 9,529.4 | 0.0796 | 16.4 |
| LEGACY-2334 | LEVIR | 170 | 9,522.8 | 0.0000 | 4.4 |
| LEGACY-2335 | LEVIR | 168 | 9,522.2 | 0.0000 | 4.4 |
| REFINE-2334 | SYSU | 227 | 11,092.8 | 0.2401 | 17.9 |
| REFINE-2335 | SYSU | 221 | 11,092.0 | 0.1726 | 17.6 |
| REFINE-2334 | LEVIR | 218 | 11,087.8 | 0.0786 | 4.7 |
| REFINE-2335 | LEVIR | 213 | 11,088.3 | 0.0657 | 4.5 |
| STRAC_FIXED-2334 | SYSU | 273 | 12,590.5 | 0.2275 | 20.3 |
| STRAC_FIXED-2335 | SYSU | 278 | 12,594.0 | 0.1968 | 21.0 |
| STRAC_FIXED-2334 | LEVIR | 280 | 12,593.0 | 0.0849 | 5.6 |
| STRAC_FIXED-2335 | LEVIR | 293 | 12,584.5 | 0.0654 | 5.7 |
| STRAC_PLAIN-2334 | SYSU | 290 | 12,455.2 | 0.2305 | 21.6 |
| STRAC_PLAIN-2335 | SYSU | 289 | 12,456.0 | 0.1740 | 21.7 |
| STRAC_PLAIN-2334 | LEVIR | 290 | 12,454.0 | 0.0868 | 5.6 |
| STRAC_PLAIN-2335 | LEVIR | 291 | 12,454.0 | 0.0678 | 5.9 |
| STRAC_FULL-2334 | SYSU | 296 | 12,678.0 | 0.2268 | 21.8 |
| STRAC_FULL-2335 | SYSU | 294 | 12,677.5 | 0.1949 | 22.3 |
| STRAC_FULL-2334 | LEVIR | 296 | 12,677.5 | 0.0852 | 5.7 |
| STRAC_FULL-2335 | LEVIR | 298 | 12,677.5 | 0.0657 | 5.9 |

首轮预检按临时 reservation（10,000 / 10,800 / 12,000 MiB）判定失败：REFINE 与三个 STRAC 臂峰值超限。按实测 + ≥1 GiB 余量改为 **LEGACY 10,600 / REFINE 12,200 / STRAC 13,800 MiB**，并重跑预检，20/20 通过；`readiness.json` 记 `passed=true`、`preflight_skipped=false`、`preflight_steps=20`、`fold_device=cuda:0`。两个 STRAC 任务同卡并行需 27.6 GiB < 预算 31,583 MiB，双槽仍成立。

`FORECAST_HOURS` 同时按实测重估：SYSU 375 步/epoch、107 epoch，LEVIR 223 步/epoch、181 epoch，再加 20% 余量 → SYSU 2.8 / 3.7 / 4.7 h、LEVIR 2.4 / 3.3 / 4.2 h（LEGACY / REFINE / STRAC）。

## 4. 诊断工具冒烟（随机权重，`--limit 2`，GPU0）

无训练 checkpoint，因此 `--dry-run` 只验证工具链与真实数据/显存路径；数值只说明"能出数、方向符合实现"，不能当作机制结论（真实 checkpoint 的同一套命令见 `PROTOCOL.md` §7）。

- Token/原型（STRAC_FULL / LEVIR val，level 1 / level 2）：entropy 0.845 / 0.896，separation 1.370 / 1.351，degenerate 0，participation（`1/Σw²`，范围 1..n）8.02 / 27.71。
- 分支反事实（STRAC_FULL / LEVIR val，2 batch）：`full` F1 0.0793；`no_U` −0.0019（|Δlogit| 6.51e−03）、`no_T0` +0.0002（1.39e−03）、`no_R` +0.0002（1.40e−02）、`no_C` −0.0002（2.46e−03）、`only_U` −0.0011（1.31e−02）、`only_detail` −0.0005（4.52e−03）、`fixed_assignment` 3.88e−06、`uniform_assignment` 3.87e−06、`local_only` 1.44e−04、`global_only` 5.02e−05、`swap_dates` 2.74e−05。
- 128² 判别性：raw |A−B| pooled AUC 0.5353，context |C| 0.4665（随机初始化，接近 0.5）。
- `report.py` 生成 `analysis/diagnostics/REPORT.md`（预检表 + 分支 + 原型 + 判别 + 训练结果占位表）。

## 5. 产物与结论

服务器：`/home/yqwang/outputs/CASA-CD/CASA-STRAC/Run1/` 下 `environment.json`、`scheduling.json`、`params.json`、`readiness.json`、`analysis/preflight/*.json`（20 份）、`analysis/diagnostics/{REPORT.md, token-*, branch-*, discrimination-*}`、`tools/CASA-STRAC/Run1/`。本地拉回 `outputs/CASA-STRAC/Run1/analysis/`（不入库）。

结论：

1. 五个臂在同一冻结 runtime 上通过静态审计、单测、真实短训、全量 val、设备折叠与 no-op/梯度守卫；`readiness.json` 可直接被 `pipeline.py` 接受（非 rehearsal）。
2. 显存与时序满足双槽并行；reservation 与 forecast 已按实测改定，冷启动的临时值作废。
3. 诊断工具在服务器真实数据上可运行；`branch_probe` 的 12 种反事实、`token_probe` 的原型统计、`discrimination` 的双信号 AUC、`report.py` 汇总均产出文件。
4. 预检不涉及 TEST；正式选模仍按 `--selection-split val`，TEST 只作描述性报告。
5. 剩下一件事是正式训练（20 job，需用户明确批准）；在此之前不改动已冻结的 runtime。

操作备注：启动后台预检时，`launch_remote.py` 的 log 参数曾被 MSYS 把 `/home/...` 改写成 `C:/...`；改用以相对路径传给 log 参数后正常。一次重复启动产生了两个 `prepare.py` 进程，已 `kill` 掉重复实例（未影响他人任务、未写 `readiness.json`），随后单实例重跑通过。
