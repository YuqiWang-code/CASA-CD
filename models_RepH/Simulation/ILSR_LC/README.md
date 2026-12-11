# ILSR-LC 仿真：局部对比感知的内在洛伦兹结构重参数化

本目录是 `docs/temporary/ILSR/20261211_1.md`（ILSR-LC）对应的可执行仿真。
四个分支（共同信息 / 水平对称对比 / 垂直对称对比 / 恒等）在洛伦兹切空间以非负系数给出，
训练态为四路并行，推理态折叠为单次结构化洛伦兹卷积（部署时计算与参数同时减少）。
**不改动 `models_RepH/Code/`**：本目录只用 MATLAB 复现设计与验证结论。

## 目录

```
core/         已与 ILSR 共享的洛伦兹/折叠/指标函数（本任务未改动）
experiments/  lc1_geometry.m  LC1 几何与对比响应
              lc2_fold.m      LC2 严格折叠与泛化（显式/raw/折叠三路径）
              lc3_response.m  LC3 方向选择性与质量响应
              lc4_learning.m  LC4 RepVGG 式训练（七臂）
              lc5_change_task.m LC5 双时相合成变化检测
results/      lc1_*.csv, lc2_*.csv, lc3_*.csv, lc4_*.csv, lc5_*.csv 与 *_summary.txt
figures/      lc1_angle_response.png, lc1_symmetry.png, lc3_direction_response.png, lc5_*.png
```

## 复现

```bash
cd models_RepH/Simulation/ILSR_LC/experiments
matlab -batch "lc1_geometry"
matlab -batch "lc2_fold"
matlab -batch "lc3_response"
matlab -batch "lc4_learning"
matlab -batch "lc5_change_task"
```

或从 `Simulation/` 运行 `run_all.m`（含本目录五个脚本）。

## 口径

- 折叠泛化：FP64 半径 ≤2 的解析核对 ≥1e−12；FP32 native 一致性阈值 2e−4（与主项目部署门一致）。
- LC4/LC5 的“优于”指**逐种子 5/5 或 3/3** 且跨种子均值方向一致；标准差内不宣称增益。
- 所有实验只报本目录内的相对比较，不与主项目、ILSR/ILSR-BN 的精度混合比较。
