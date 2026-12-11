# ILSR-BN 仿真（models_RepH/Simulation/ILSR_BN）

ILSR-BN 方案（partial centring + foldable Lorentz branches）的 MATLAB 仿真套件。
方案文档：`models_RepH/docs/temporary/ILSR/ILSR-BN_MATLAB_研究与仿真实验方案.md`；
结论文档：`models_RepH/docs/temporary/ILSR/ILSR-BN_仿真结论.md`、`ILSR-BN_S13-v2_学习型QK检索实验.md`。

## 目录

```
core/         复用的几何/训练核心（Lorentz 提升、boost 指数、ILSR 前向/折叠/校准、导引统计）
experiments/  S9 / S10 / S10b / S11 / S13 / S14 实验脚本（MATLAB，运行于 R2022a）
s13v2/        S13-v2 学习型 Q/K 检索实验（Python，torch CPU/GPU）
results/      CSV 与 summary（s9_runs.csv … s14_cost.csv, s13v2_runs.csv）
figures/      PNG 图
audit/        代码审计记录
```

## 复现

MATLAB（任一实验）：

```bash
cd "F:/Code_Repositories_2/CursorCode/CASA-CD/models_RepH/Simulation/ILSR_BN/experiments"
"D:/matlab/R2022a/bin/matlab.exe" -batch "s9_forward"
```

Python（S13-v2）：

```bash
cd "F:/Code_Repositories_2/CursorCode/CASA-CD/models_RepH/Simulation/ILSR_BN/s13v2"
python run_grid.py            # 网格
python analyze_s13v2.py       # 汇总
python plot_s13v2.py          # 图
```

或从 `models_RepH/Simulation/run_all.m` 统一调用（含 ILSR v1 与 ILSR-BN 各实验）。

## 结果约定

- 折叠一致性阈值：FP64 严格（≤1e-10），FP32 复核观察量级；部署口径按 fp32 评估。
- 导引统计一律仅用 `F_A/F_B`（无标签）；`test_*` 指标独立于选阈值（验证集选阈）。
- 时间测量：`timeit` 中位数，再取 3 次最小值（共享主机有背景负载）。

## 结果表（S13-v2，2026-12-11）

合成变化判别（352 组主网格 + 48 组对照；median test AUPRC，48 组/臂）：

| arm | median AP | mean AP | 塌缩(<0.3) |
|---|---|---|---|
| LOGREG（逐像素对照） | 0.138 | 0.141 | 48/48 |
| LOGP-PROTO（逐像素 + 类原型） | 0.286 | 0.320 | — |
| POOL-DIFF（非学习池化） | 0.127 | 0.128 | — |
| E-Base | **0.964** | **0.953** | 0 |
| H-Base | 0.943 | 0.893 | 3 |
| H-Plain | 0.946 | 0.887 | 3 |
| H-Rep | 0.943 | 0.909 | 2 |
| H-Rep-BN | 0.932 | 0.920 | **0** |
| H-Rep-Frozen | 0.947 | 0.935 | 1 |

- 几何无系统收益（H-Rep − E-Base 配对中位 −0.004）；BN 只补稳定性（无塌缩）且在高维 d=32 变差；冻结统计 ≥ 动态批统计（+0.016）。
- 折叠：H-Rep/BN/Frozen 相对误差中位 1.7–2.0×10⁻¹⁴、legality 1.000、等距（收缩率 1.000）。
- 结论：按用户决策矩阵属「可学习投影有效、ILSR-BN 无独立额外收益 → 停止当前 ILSR-BN」。详见 `docs/temporary/ILSR/ILSR-BN_S13-v2_学习型QK检索实验.md`。
