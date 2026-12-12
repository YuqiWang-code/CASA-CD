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

（填入 D1 结果：SYSU best/last、LEVIR best；半径、尺度、梯度、后验移除、分桶）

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

（待填：每库每臂 3 seed 的 val F1、配对均值/标准差、Δ 表、失败记录）

## 5. 判定与下一步

（待 V4-F 完成后按 §13 判定表填写）
