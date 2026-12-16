# RepH v8 Midpoint-TAR 仿真与验证（CPU，本地）

对应方案：`docs/temporary/RepH/RepH_v8_双曲结构重参数化复盘与中点切向场方案.md`。
结论：`docs/temporary/RepH/RepH_v8_MidpointTAR_结论.md`。

本目录只做数学与数值验证，不需要数据集、不训练、不占用服务器。所有脚本通过
`common.py` 把 `models_RepH/Code` 放进 `sys.path`，直接调用修改后的
`model.layers.midpoint_tar` 与 `CASANet`。

## 复现

```bash
cd models_RepH/Simulation/MidpointTAR
python run_all.py          # 依次运行 S1–S5，全部 CPU、约 1–2 分钟
```

单步：

| 步骤 | 脚本 | 输出 | 内容 |
|---|---|---|---|
| S1 | `s1_geometry.py` | `results/S1_geometry.csv`、`S1_summary.json`、`figures/s1_geometry.png` | 解析重建、交换、零差、$[M,V]=0$、局部增益、运输等距与权重对称、闭式距离 |
| S2 | `s2_first_order.py` | `results/S2_first_order.csv` | 共享生成元一阶不可见、真正 $\exp(\varepsilon A)$ 全阶保距、线性截断二阶项（`second_order_nonzero`）单独记录、反称扰动、V8 核三支梯度（含有限差分对照）、字段恒等式、层交换与零差异 |
| S3 | `s3_stability.py` | `results/S3_stability.csv`、`S3_summary.json`、`figures/s3_stability.png` | 稳定公式 vs 朴素公式（FP64/FP32、$\lambda\in\{0.05\ldots8\}$、$q$ 小到 $10^{-12}$）、合法性/重建/泰勒系数、同舍入输入下 FP32 vs FP64 的 $M,s,w,B,D$ 误差、异半径/近重合/单期近零/真实 train 分位水平样本、FP32/FP64 折叠，误差与有限性纳入失败判定 |
| S4 | `s4_appendix_a.py` | `results/S4_appendix_a.csv` | 方案附录 A 两段代码复现：三族 init/swap/折叠/计数/梯度、整网折叠与 manifold、负对照；恒等式和有限性带 PASS/FAIL，失败返回非零 |
| S5 | `s5_appendix_b.py` | `results/S5_appendix_b.csv` | 方案附录 B 独立运输实验复现（$\rho$、$\lambda$ 扫描，16 行）；恒等式和有限性带 PASS/FAIL，失败返回非零 |

## 口径

- 半径/提升倍率 $\lambda$ 是数值测试用的固定尺度，不是真实特征半径；S4/S5 的
  $\lambda=0.25$（S5 另含 $0.25\text{–}2$）与方案附录一致。
- S1–S5 只证明数学恒等式、数值精度、折叠一致性与灵敏度；不构成 F1 证据。
- 代码侧另有 `Code/tests/test_midpoint_tar.py`（15 项，随全仓 118 项通过）、
  `Code/tools/diagnose_midtar.py`（梯度分组 + 错误分桶，可 `--synthetic` 本地冒烟）
  和 `Code/tools/deploy_check_midtar.py`（独立 S0：原网/折叠/严格重载部署网与局部 FP64 折叠）。
- 服务器校准 `tools/calibrate_midtar.py` 与 Run8 训练脚本已准备，按用户指示**尚未**
  上服务器运行。
