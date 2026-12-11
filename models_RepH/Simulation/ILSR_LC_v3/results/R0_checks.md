# ILSR-LC v3 — R0 修复与最小验收（R0_checks.md）

日期：2026-12-11。目录 `models_RepH/Simulation/ILSR_LC_v3/`；CPU/torch 2.9、float64 默认（fp32 另行标注）。
命令：`python checks/run_all.py`。

## 1. 修复清单（v2 → v3）

| 项 | v2 | v3 |
|---|---|---|
| 欧氏容量 | 4 分支 136 参数 vs 单分支 72 | E-Shared-Plain 72 / E-Shared-Rep 136 / E-EqualBudget 132 / E-DW 64 |
| Common | 只加常规化项 | 单分支直接学 `kt=a+b, ks=a−b`（a0 含十字质量） |
| Duplicate | 未设 | `BranchSet(['J3','J3'])`，目标核两条路各分一半 |
| H-Plain 十字散射 | 只有中心 | 十字 `v` 参数 + `a0=u0+Σv`（目标核十字各 0.025） |
| E-Plain 无效参数 | 空 `ha` | 全部参数进前向 |
| 半径 | 用 `||z||` 当 rho | `rho=asinh(||z||)`，三种公式互验 |
| 合法性 | clamp 冒充 | `normalize_checked` 断言 q=1、t>0、残差阈值，非法即抛 |
| 初始化 RNG | 未对齐 | plain/rep 独立 seed 构造 target 核，rep 逆分配 |
| 部署 | 无验收 | assembly + 输出 + 二值判据 |

## 2. 检查结果（全 PASS）

- **几何**：rho vs acosh 4.4e-16；vs atanh 7.1e-15；真 Log 模长=rho 4.4e-16；空间范数≠Log（差异 1.0）；归一化残差 1.4e-14；非法点抛 GeometryError；LR 闭式 vs 显式 fp64 2.3e-14 / fp32 7.2e-6。
- **初始化**：E/H 各臂核差与输出差 ≤8.9e-16；参数 E-Plain 72、E-Rep 136、H-LC-14/13、H-Overlap 24。
- **梯度**：方向 FD 1e-9~1e-10；输入 FD abs 1.5e-11；BCE 批次累积 1.7e-18。
- **部署**：assembly 3.55e-15；训练 vs 折叠输出差 fp64 0；二值分歧 0。

## 3. 口径说明（如实记录）

本设计中多分支是**核可加**的（所有分支写进同一个经向核 `a,b`，再做一次流形算子），因此"显式分支路径"与"折叠核路径"在数学上恒等；R0 部署检查验证的是**核组装与数值**，不是两种不同数学。训练增益应来自 `BranchSet` 多路参数化（每路独立可学），而不是两次不同前向。这与 RepVGG 的"多输出相加再折叠"不同（双曲加法不可折叠）。
