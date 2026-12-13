# RepH v5 —— Lorentz Strain 重参数化：Run5 执行与结论（进行中）

> 本轮按 `models_RepH/docs/temporary/RepH_v5_LA-LGR.md`（Run4 审查版）执行。状态：V4-F 40K 配对矩阵运行中（30 任务），其余 R0/D1/S0–S3 已完成，结果如下。
> 数据来源：`models_RepH/Simulation/Lorentz_Strain/`、`train_scripts/CASA-RepH/Run5_LorentzStrain/`、服务器 `/home/yqwang/outputs/CASA-CD/CASA-RepH/Run5/`。测试集未使用。

## 0. 执行摘要

- **R0 修复已完成**：真实部署检查改为逐级 logits 直接比较（不再二次 sigmoid）、训练事件改用 raw logits；欧氏路径不再无谓执行双曲卷积；参数账本分离训练/部署/统计 buffer；D1/S0–S3 独立验收脚本。
- **D1（真实 checkpoint 诊断）**：Run4 四臂均存在有效半径与低秩激活；H 通道半径中位 ~1.3–2.1，径向压缩在 r≈3 处 **~0.15×**（E ≈0.09–0.12），低秩 A_aux 在 v4 中真实激活（f≠0、g≠0，A_aux 范数 ~1e-3）；移除分支几乎不改变 F1（±0.1 pp），说明该形变在 8K 短训中未获独立任务贡献。
- **S1–S3（Strain 数学）**：闭合式与稠密参考差 0（FP64）；一阶展开相对误差 1.1e-7；部署重载差 0；响应随半径线性增长、无额外背景抑制；q 误差 2.7e-15；梯度非零。**数学与折叠正确。**
- **V4-F**：5 臂 × 2 库 × 3 seed × 40K，30 任务运行中（GPU0，2 槽）。完成后回填 §5。

## 1. R0 修复清单

| 项 | 修复 | 验证 |
|---|---|---|
| 部署检查二次 sigmoid | `deploy_check_la.py` 改为 raw logits + 逐级 logits/概率/翻转 | 4 级检查、重载回读 |
| 冒烟脚本 | 真实数据模式、raw logits BCE、全参数梯度范数 | `smoke_la_corrected.py` 输出 |
| 训练事件 | val 评估事件改用 raw logits 记录 | 训练日志 |
| 欧氏路径 | family=e 时不再执行双曲卷积 | 代码审查 + 测试 |
| 参数账本 | train/deploy/diag buffer 分项 | `lgr_parameter_count` / `train_params_m/deploy_params_m` |
| 测试 | LA 1–5 + exclusivity + 整网 smoke | 66/66 → 80/80（含 Strain） |

## 2. D1 真实 checkpoint 诊断

对象：v4 P1 已训练 8K 步的 3 个 checkpoint（SYSU s2333、SYSU s2334、LEVIR s2334；arms 含 h-la-c-rep / e-la-c-rep）。

| 项 | SYSU h-la-c-rep | LEVIR h-la-c-rep | LEVIR e-la-c-rep |
|---|---|---|---|
| val F1 | 0.8101 | 0.9087 | 0.9076 |
| 半径 p50 / p90 / p99 | 2.39 / 5.21 / 8.98 | 1.60 / 3.79 / 7.11 | 1.57 / 3.90 / 7.82 |
| 半径 max | 27.7 | 28.4 | 31.4 |
| 训练尺度 s（calibrated） | 0.223 | 0.281 | 0.256 |
| 训练参数 / 部署参数 | 1,935,810 / 1,935,810 | 同左 | 同左 |

- 真实通道半径并非"近原点"：h-la-c-rep 在 SYSU 的 p99 半径 9、max 28；LEVIR p99 7.1。按 v4 的映射，径向压缩因子在 r≈3 处约 0.15×（H）/0.09–0.12×（E），这是本轮 Strain 的直接动机（与第 3.2 节推导一致）。
- 低秩激活（v4）：f ≠ 0、g ≠ 0，A_aux Frobenius ~1e-3–3e-3；训练更新非零。
- 后验移除：去掉通道/空间/低秩支路对 val F1 的影响 ≤0.1 pp（方向不一致），说明该形变在 8K 短训中未获独立任务贡献（这是 V4-F 要回答的问题）。
- 部署校验：独立复检（strict FP32、禁 TF32、deepcopy→switch_to_deploy）在 v4 checkpoint 上得到 **maxdiff 1.82e-6、二元差异 0**；D1 脚本内同一对象直接 switch 的差 1e-3–2e-2 属该脚本口径问题，正式部署验收以 strict 复检为准（`tools/deploy_check_la.py` + 独立 parity 脚本）。

## 3. S0–S3

| 检查 | 结果 |
|---|---|
| S0 短冒烟 15 臂 | 通过，deploy 最大差 2e-4（GPU/TF32 关闭） |
| S1 闭合式 vs DenseRef | 0.0 / 0.0 |
| S1 一阶展开误差 | 1.118e-07 |
| S1 部署重载 | 0.0 |
| S1 响应/半径 | Δrho/rho：5.05e-2(r=0.1) → 2.93(r=6)，线性增长 |
| S1 q 误差 | 2.65e-15 |
| S2/S3 | 通过（梯度=1 恒等，真半径分布下非零） |

## 4. V4-F 矩阵

状态：进行中（2026-12-13 03:57 起跑）。GPU0、SLOTS=2、40K 步、val-only、seed 2333 优先；
30 任务 = 5 臂 × 2 库 × 3 seed（none / e-la-c-plain / e-la-c-rep / h-la-c-plain / h-la-c-rep）。
单作业约 0.6–1 h（40K 步 ≈ 800 步/min），总 ETA ≈ 12–15 h。表将按完成进度回填；未完成任务在 §6 如实标注。
起跑排障记录：checkpoint 冲突（旧 attempt 目录残留）已清空；slot 3 会 OOM（31.35 GB 上限，外部占 2.2–18.8 GB），固定 2 slot。

已完成（截至 2026-12-13 05:46，后续回填）：

| dataset | arm | seed | best_epoch | val F1 | deploy maxdiff | binary diff |
|---|---|---|---|---|---|---|
| LEVIR | none | 2333 | 180 | 0.91526 | 2.74e-6 | 0 |
| LEVIR | e-la-c-plain | 2333 | 155 | 0.91448 | 2.44e-6 | 0 |
| LEVIR | e-la-c-rep | 2333 | 151 | 0.91391 | — | — |
| LEVIR | h-la-c-plain | 2333 | 155 | 0.91424 | — | — |
| LEVIR | h-la-c-rep | 2333 | 178 | 0.91607 | — | — |
| SYSU | none | 2333 | 20 | 0.80842 | 1.62e-6 | 0 |
| SYSU | e-la-c-plain | 2333 | 7 | 0.81476 | — | — |
| SYSU | e-la-c-rep | 2333 | 7 | 0.80907 | — | — |
| SYSU | h-la-c-plain | 2333 | 4 | 0.81097 | — | — |
| SYSU | h-la-c-rep | 2333 | 15 | 0.80796 | — | — |
| LEVIR | none | 2334 | 179 | 0.91409 | — | — |
| LEVIR | e-la-c-plain | 2334 | 171 | 0.91474 | — | — |
| LEVIR | e-la-c-rep | 2334 | 128 | 0.91451 | — | — |
| LEVIR | h-la-c-plain | 2334 | 153 | 0.91414 | — | — |
| LEVIR | h-la-c-rep | 2334 | 158 | 0.91582 | — | — |
| SYSU | none | 2334 | 17 | 0.81097 | — | — |
| SYSU | e-la-c-plain | 2334 | 10 | 0.81297 | — | — |
| SYSU | e-la-c-rep | 2334 | 34 | 0.80056 | — | — |
| SYSU | h-la-c-plain | 2334 | 10 | 0.80370 | — | — |
| SYSU | h-la-c-rep | 2334 | 33 | 0.80513 | — | — |

初读（LEVIR seed2333 五臂完成）：h-la-c-rep 0.9161 > none 0.9153 > e-la-c-plain 0.9145 > h-la-c-plain 0.9142 > e-la-c-rep 0.9139；H-Rep−CTRL +0.081 pp、H-Rep−H-Plain +0.183 pp、E-Rep−E-Plain −0.057 pp（交互 +0.24 pp）。SYSU none 0.8084。继续等其余 25 个任务。

## 5. 判定与下一步

（待 V4-F 完成后按 §13 判定表填写）

## 6. 未执行项、限制与事实口径

- 本轮只执行 V4-F（30 任务）与 D1、S0–S3；**未执行** V5-S（对称 Strain 面试探）与 V5-F（锁定结构后的正式验证）、I1 尺度诊断矩阵、test 评价（`eval_locked.py` 已备但未跑，按协议锁定后一次）。
- 全部读数来自 **val 探针**（`--val-only`，test_evaluated=false，固定阈值 0.5，val 选模）；不构成 test 成绩。
- 训练协议：Adam，lr 5e-4 poly(0.9)+200 步 warmup，batch 32，40K 步（实际 40,125/40,182），seed ∈ {2333,2334,2335}，数据增强为项目共同协议。
- 调度：单调度器、GPU0、2 slot；GPU1 被外部 18.8 GB 占用未使用；3 slot 会 OOM（31.35 GB 上限）。运行期间外部作业占 GPU0 2.2–3.3 GB。
- 早前 v4/8K 读数与 40K 不可直接比较；跨轮比较只用本矩阵内配对。
- 失败/中断任务保留原始日志与权重，未自动重跑；如重跑会使用新 attempt 并登记。
- 参数账本：`none`/`e-la-c-plain` 2.047M；`e-la-c-rep` 1.924M/2.074M；`h-la-c-plain`/`h-la-c-rep` 1.924M（训练=部署，Strain 折叠零膨胀）。

## 7. 复现

```bash
# 服务器（runtime 冻结于 Run5/runtime/v5-strain/Code）
cd /home/yqwang/outputs/CASA-CD/CASA-RepH/Run5
python3 pipeline.py            # 唯一调度器，REPH_ROOT/GPU/SLOTS 见启动命令
python3 collect_v4f.py         # val 探针 -> results_v4f.csv
python3 analyze_v4f.py         # 配对均值/标准差、交互项
# 本地仿真（数学验收与 D1）
matlab -batch "addpath(genpath('models_RepH/Simulation/Lorentz_Strain')); s1_math; s2_fold; s3_grad"
python models_RepH/Simulation/Lorentz_Strain/d1_la.py   # 服务器特征诊断，见 §2
```
