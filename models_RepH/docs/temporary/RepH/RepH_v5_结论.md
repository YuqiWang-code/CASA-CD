# RepH v5 —— Lorentz Strain 重参数化：Run5 执行与结论（已完成）

> 本轮按 `models_RepH/docs/temporary/RepH_v5_LA-LGR.md`（Run4 审查版）执行。状态：**R0 / D1 / S0–S3 / V4-F 全部完成**（V4-F 30 任务于 2026-12-14 07:36 结束），结论见 §5。
> 数据来源：`models_RepH/Simulation/Lorentz_Strain/`、`train_scripts/CASA-RepH/Run5_LorentzStrain/`、服务器 `/home/yqwang/outputs/CASA-CD/CASA-RepH/Run5/`。测试集未使用。

## 0. 执行摘要

- **R0 修复已完成**：真实部署检查改为逐级 logits 直接比较（不再二次 sigmoid）、训练事件改用 raw logits；欧氏路径不再无谓执行双曲卷积；参数账本分离训练/部署/统计 buffer；D1/S0–S3 独立验收脚本。
- **D1（真实 checkpoint 诊断）**：Run4 四臂均存在有效半径与低秩激活；H 通道半径中位 ~1.3–2.1，径向压缩在 r≈3 处 **~0.15×**（E ≈0.09–0.12），低秩 A_aux 在 v4 中真实激活（f≠0、g≠0，A_aux 范数 ~1e-3）；移除分支几乎不改变 F1（±0.1 pp），说明该形变在 8K 短训中未获独立任务贡献。
- **S1–S3（Strain 数学）**：闭合式与稠密参考差 0（FP64）；一阶展开相对误差 1.1e-7；部署重载差 0；响应随半径线性增长、无额外背景抑制；q 误差 2.7e-15；梯度非零。**数学与折叠正确。**
- **V4-F（40K 配对矩阵，30 任务全部完成）**：H-Rep−H-Plain = +0.108±0.118（LEVIR）/ −0.192±0.295（SYSU）pp；E-Rep−E-Plain = −0.042±0.017 / −0.459±0.843 pp；E-Plain 是唯一两库均不低于 CTRL 的臂（+0.035 / +0.209 pp）。**不支持"双曲重参数化稳定收益"**，细节见 §4/§5。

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

状态：**已完成**（2026-12-13 03:57 起跑，2026-12-14 07:36 全部结束）。GPU0、SLOTS=2、40K 步、val-only、seed 2333 优先；
30 任务 = 5 臂 × 2 库 × 3 seed（none / e-la-c-plain / e-la-c-rep / h-la-c-plain / h-la-c-rep）。
单作业约 0.6–1 h（40K 步 ≈ 800 步/min），30 任务总耗时约 27.5 h（含排障与 OOM 重跑）。全部任务完成，无失败任务。
起跑排障记录：checkpoint 冲突（旧 attempt 目录残留）已清空；slot 3 会 OOM（31.35 GB 上限，外部占 2.2–18.8 GB），固定 2 slot。

全部 30 任务逐种子读数：

| dataset | arm | seed | best_epoch | val F1 | deploy maxdiff | binary diff |
|---|---|---|---|---|---|---|
| LEVIR | none | 2333 | 180 | 0.91526 | 2.7418136596679688e-06 | — |
| LEVIR | e-la-c-plain | 2333 | 155 | 0.91448 | 1.7881393432617188e-06 | — |
| LEVIR | e-la-c-rep | 2333 | 151 | 0.91391 | 1.1324882507324219e-06 | — |
| LEVIR | h-la-c-plain | 2333 | 155 | 0.91424 | 1.6093254089355469e-06 | — |
| LEVIR | h-la-c-rep | 2333 | 178 | 0.91607 | 2.086162567138672e-06 | — |
| LEVIR | none | 2334 | 179 | 0.91409 | 1.2516975402832031e-06 | — |
| LEVIR | e-la-c-plain | 2334 | 171 | 0.91474 | 9.5367431640625e-07 | — |
| LEVIR | e-la-c-rep | 2334 | 128 | 0.91451 | 1.0132789611816406e-06 | — |
| LEVIR | h-la-c-plain | 2334 | 153 | 0.91414 | 1.2218952178955078e-06 | — |
| LEVIR | h-la-c-rep | 2334 | 158 | 0.91582 | 1.043081283569336e-06 | — |
| LEVIR | none | 2335 | 126 | 0.91406 | 1.1324882507324219e-06 | — |
| LEVIR | e-la-c-plain | 2335 | 172 | 0.91525 | 1.430511474609375e-06 | — |
| LEVIR | e-la-c-rep | 2335 | 170 | 0.91479 | 1.2218952178955078e-06 | — |
| LEVIR | h-la-c-plain | 2335 | 178 | 0.91373 | 1.4901161193847656e-06 | — |
| LEVIR | h-la-c-rep | 2335 | 126 | 0.91345 | 1.1026859283447266e-06 | — |
| SYSU | none | 2333 | 20 | 0.80842 | 5.364418029785156e-07 | — |
| SYSU | e-la-c-plain | 2333 | 7 | 0.81476 | 7.748603820800781e-07 | — |
| SYSU | e-la-c-rep | 2333 | 7 | 0.80907 | 3.5762786865234375e-07 | — |
| SYSU | h-la-c-plain | 2333 | 4 | 0.81097 | 3.5762786865234375e-07 | — |
| SYSU | h-la-c-rep | 2333 | 15 | 0.80796 | 4.172325134277344e-07 | — |
| SYSU | none | 2334 | 17 | 0.81097 | 4.172325134277344e-07 | — |
| SYSU | e-la-c-plain | 2334 | 10 | 0.81297 | 6.556510925292969e-07 | — |
| SYSU | e-la-c-rep | 2334 | 34 | 0.80056 | 8.940696716308594e-07 | — |
| SYSU | h-la-c-plain | 2334 | 10 | 0.80370 | 2.980232238769531e-07 | — |
| SYSU | h-la-c-rep | 2334 | 33 | 0.80513 | 3.8743019104003906e-07 | — |
| SYSU | none | 2335 | 7 | 0.80767 | 5.364418029785156e-07 | — |
| SYSU | e-la-c-plain | 2335 | 24 | 0.80560 | 5.364418029785156e-07 | — |
| SYSU | e-la-c-rep | 2335 | 2 | 0.80993 | 4.76837158203125e-07 | — |
| SYSU | h-la-c-plain | 2335 | 2 | 0.80945 | 5.364418029785156e-07 | — |
| SYSU | h-la-c-rep | 2335 | 36 | 0.80528 | 8.344650268554688e-07 | — |

逐种子读数如上；三种子均值与配对差见 §5。原始 CSV：`train_scripts/CASA-RepH/Run5_LorentzStrain/results/v4f_runs.csv`；配对分析：`results/analysis_v4f.md`。

## 5. 判定与下一步

**最终读数（val probe F1，%，mean±sd，seeds 2333/2334/2335，40K）**

| 数据集 | CTRL | E-Plain | E-Rep | H-Plain | H-Rep |
|---|---:|---:|---:|---:|---:|
| LEVIR | 91.447±0.069 | 91.482±0.039 | 91.441±0.045 | 91.404±0.027 | **91.511±0.145** |
| SYSU | 80.902±0.173 | **81.111±0.485** | 80.652±0.518 | 80.804±0.383 | 80.612±0.160 |

**配对差（pp，mean±sd over 3 paired seeds）**

| 对比 | LEVIR | SYSU |
|---|---:|---:|
| H-Rep − H-Plain（H 的 Rep 主效应） | **+0.108±0.118** | −0.192±0.295 |
| E-Rep − E-Plain（E 的 Rep 主效应） | −0.042±0.017 | −0.459±0.843 |
| 交互 ΔH−ΔE | +0.149±0.117 | +0.267±1.118 |
| H-Rep − CTRL | +0.064±0.118 | −0.290±0.273 |
| E-Rep − CTRL | −0.007±0.112 | −0.250±0.690 |
| H-Plain − E-Plain | −0.079±0.066 | −0.307±0.659 |

**判定（按文档 §13 判定表）**

- 命中"V4-F H-Rep 只改善一个库或少量 seed → 数据依赖/不稳定"：LEVIR 三种子 +0.183/+0.168/−0.028（均值 +0.108 pp、sd 0.118），**不满足 0.3 pp 且跨库同向的候选门槛**；SYSU 均值 −0.192 pp（三种子 −0.301/+0.143/−0.417）。
- 欧氏 Rep 主效应 LEVIR **−0.042±0.017（三种子一致为负）**、SYSU −0.459±0.843：真实任务上没有可复现收益。
- E-Plain 是唯一两库均不低于 CTRL 的臂（LEVIR +0.035、SYSU +0.209 pp），与此前 ILSR/ILSR-LC/RepH-v1 的结论一致：**可复现的收益来自"普通线性 LA 通道"，不是重参数化或双曲几何**。
- 交互项在 LEVIR 稳定为正（+0.149±0.117），SYSU 噪声大（+0.267±1.118）：只说明"H 的 Rep 相对 E 的 Rep"有微弱一致优势，不能外推为几何收益。
- 综合判定：**本轮不支持"双曲结构重参数化带来稳定精度收益"**；折叠机制成立（LGR 臂训练参数=部署参数 1.924M、maxdiff ≤2.3e-6、二值零差异），但精度上没有证据。停止在该 TAR 特征上继续堆叠几何通道，转向文档 §13.1 的任务作用点或独立部署验证。

![V4-F](models_RepH/Simulation/Lorentz_Strain/figures/v4f_f1.png)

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
