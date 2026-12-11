# ILSR_BN —— 双曲维里-约翰逊型 BN 式重参数化：仿真目录

本目录实现 `models_RepH/docs/temporary/ILSR/ILSR-BN_MATLAB_研究与仿真实验方案.md` 的仿真部分（S9–S14）。
**只做仿真，不改 `models_RepH/Code/`，不接服务器训练。**

## 结构

```
ILSR_BN/
├── core/            # 几何原语与公共函数（22 个 .m）
│   ├── gen_lorentz_batch.m, center_boost.m, partial_center.m
│   ├── normalize_checked.m, ilsrbn_forward.m, ilsrbn_backward.m, ilsrbn_fold.m
│   ├── group_forward.m, group_backward.m, build_arm.m, finalize_stats.m
│   ├── train_arm.m, adam_init.m, adam_step.m, pack_params.m, pack_grads.m, unpack_params.m
│   └── pair_loss.m, euclid_forward.m, euclid_backward.m, cone_certify.m
├── experiments/     # s10_geometry.m, s10b_degeneracy.m, s11_ablation.m, s13_retrieval.m, s14_cost.m
├── results/         # CSV + summary（见下表）
└── audit/           # S9 审计与修正（legacy replay / DOF 匹配 / state-aware 检索复算）
```

## 结果一览

| 实验 | 文件 | 关键读数 |
|---|---|---|
| S10 几何审计（72 配置） | `results/s10_geometry.csv` / `s10_summary.txt` | 折叠相对差 ≤ **7.68e-16**；FP32 ≤ 3.67e-7；`frozen_dep≡0` |
| S10b 合成退化研究 | `results/s10b_degeneracy.csv` | shared/η=1 去中心差 **2.2e-16**；distinct/η=1 0.076–0.135 |
| S11 训练消融（72 行） | `results/s11_runs.csv` | H-Rep rel 0.711–0.718；自由矩阵 0.998 但 fold 0.31–0.41 |
| S13 检索读出 | `results/s13_retrieval.csv` | 固定投影 AUROC 0.477–0.514（随机） |
| S14 部署与统计 | `results/s14_cost.csv` / `s14_summary.txt` | 参数 1.83–1.94×、MAC 4×、耗时 3.3–4.8× |

完整结论：`models_RepH/docs/temporary/ILSR/ILSR-BN_仿真结论.md`

## 复现

```bash
cd models_RepH/Simulation/ILSR_BN/experiments
"D:/matlab/R2022a/bin/matlab.exe" -batch "s10_geometry"
"D:/matlab/R2022a/bin/matlab.exe" -batch "s10b_degeneracy"
"D:/matlab/R2022a/bin/matlab.exe" -batch "s11_ablation"
"D:/matlab/R2022a/bin/matlab.exe" -batch "s13_retrieval"
"D:/matlab/R2022a/bin/matlab.exe" -batch "s14_cost"
```

## 约定

- 合法点：`q(x)=t^2-|x_s|^2>0` 且 `t>0`；双曲面归一 `N(x)=sqrt(m)/2*N_col(x)`。
- 损失：双曲臂用 `-q(D)`（有界平方距离）；欧氏臂用坐标 MSE。
- 冻结统计：`finalize_stats` 只给 η>0 支路填 `rbar`；`fold` 要求统计已冻结。
- 只读依赖：`../ILSR/core`（`exp_map`、`lorentz_metric`、`diag_metric` 等原语）。
