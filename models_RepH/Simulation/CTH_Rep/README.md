# CTH_Rep —— v6 跨时相双曲度量结构重参数化仿真验收

对应代码：`models_RepH/Code/model/layers/cth_rep.py`、`cth_geometry.py`；结论见
`models_RepH/docs/temporary/RepH/RepH_v6_CTH-Rep_结论.md`。

本目录是纯 Python（torch CPU）验收套件，直接复用 `Code/` 的真实模型与初始化，
不重新实现算子。MATLAB 侧的 `Simulation/run_all.m` 不收录本目录。

## 目录

```
CTH_Rep/
├── _common.py      公共：模型构造、固定输入、CSV 写出
├── c1_geometry.py  C1：Lorentz 几何合法性、retraction、距离公理
├── c2_fold.py      C2：度量级/整网部署折叠（raw logits 逐级，≤2e-4）
├── c3_kernel.py    C3：零和核的单卷积等价与定义式误差
├── c4_grad.py      C4：折叠链一阶梯度与分支启用
├── c5_metric.py    C5：度量拓扑（三角间隙、等距、斜率、幅度单调）
├── c6_arch.py      C6：参数预算、CTRL 等价、no-op 守卫、部署拓扑
├── run_all.py      顺序运行 C1–C6
└── results/        每个实验的 CSV 与 summary txt
```

## 运行

```bash
cd models_RepH/Simulation/CTH_Rep
python run_all.py            # 全部
python run_all.py c2 c4      # 选择性复跑
```

`C6` 依赖 `Code/train_CASA.py` 的模型构造；若 `Code/` 缺失会跳过整网部分。
S14 参数/MAC 成本表由 `Code/tools/cth_cost.py` 生成（`Code/results/s14_cost.csv`）。

## 验收口径（与 v6 方案一致）

| 项 | 门槛 | 读数 |
|---|---|---|
| Lorentz 距离公理/等距 | 误差 ≤1e-10 | 见 `results/c1_summary.txt` |
| 度量级折叠 | ≤2e-4（FP32） | ≤1e-6 量级 |
| 整网部署折叠 | ≤2e-4，raw logits | ~1e-6 |
| 零和核对定义式 | ≤1e-5 | ~1e-7 |
| 折叠链一阶 | ≤5e-6 | ~1e-6 |
| 度量拓扑 | 三角间隙 <0、斜率≈2、幅度单调 | 见 C5 |
| 参数预算 | 训练 2144、部署 1744、compact 720 | 见 C6 |
| 无几何分支残差 | 无 | 见 C6 |
| no-op 守卫 | 输出必须变化 | 3.49e-4 |
