# ILSR-LC v3（修复版：R0 检查 + LR6-A 真实冻结特征诊断 + LR6-B 同容量探针）

对应设计文档：`../../docs/temporary/ILSR/ILSR-LC_v3.md`；
本轮结论文档：`../../docs/temporary/ILSR/ILSR-LC_v3_修复与真实特征诊断_结论.md`。
v2（`../ILSR_LC_v2/`）原样保留，本目录是独立重写，不修改 v2。

## 目录

```
ILSR_LC_v3/
├── core/          几何基础（lorentz 距离/测地距离/提升/对数）、算子（共享核/对比分支/局部参考）与数据/训练
├── checks/        R0 自检：verify_init / verify_grad / verify_geometry / verify_deploy / run_all.py
├── experiments/   LC1 几何、LC4R/LC5R 合成任务、LR1–LR4 局部参考、LR6-A 汇总、LR6-B 探针（lr6b_cache.py / lr6b_train.py）
├── matlab/        MATLAB 版本验证（与 Python 同口径）
├── results/       R0_checks.md、lr6a/（真实冻结特征统计与可分性）
├── figures/       lr6a_radius_hist.png
└── README.md
```

## 复现

```bash
# R0 自检（全部通过才允许训练）
cd checks && python run_all.py
# LC1 几何自检（MATLAB 或 Python）
cd ../experiments && python lc1_geometry.py
# LC4R / LC5R 合成学习实验（CPU，分钟级）
python run_lc4r.py && python run_lc5r.py
# LR6-A 汇总（数据来自服务器脚本 outputs/remote_cmds/lr6a_*.py）
python lr6a_analyze.py
```

## 本轮结果一句话

R0 六类修复全部通过（初始化差 1.6e-15、梯度 4.9e-10、训练后折叠 7.2e-15）；LR6-A 在 Run7 CTRL 真实冻结特征上发现：双曲测地距离的逐像素 AP（0.318/0.117）显著低于欧氏（0.829/0.462），且背景站点特征差大于变化站点——**双曲距离在真实特征上不具判别优势**，详见 `results/lr6a/lr6a_summary.txt` 与结论文档。

LR6-B（冻结特征 S2=32×32×32，SYSU/LEVIR 各 256/128 对，六臂同 stem/head/预算，600 步 1 种子）结果见 `results/lr6b/lr6b_probe.csv`：E-Shared-Plain 的 AP 为 0.847/0.919，H-Common-Plain 0.806/0.898，H-LC-Plain 0.746/0.899——**双曲家族（LC/LR）未超过同容量欧氏，停止 LR 线，不做 LR7**。

## 口径与边界

- 本族算子为参数和折叠：训练/部署同一线性映射，部署不增加表达力；不能宣称“部署更强”。
- 不改 `models/`、`models_RepH/Code/`；不做服务器训练；真实数据实验只在 LR6-B 开展。
