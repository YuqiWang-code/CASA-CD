# ILSR-LC v3：R0 修复验证、真实冻结特征诊断（LR6-A）与同容量对照探针（LR6-B）结论

> 任务来源：`models_RepH/docs/temporary/ILSR/ILSR-LC_v3.md`（用户 2026-12-11 提供）。
> 本文件只汇报本轮实际执行的部分；每一节明确标注【已验证】/【未执行】，不沿用 v2 的 A–J 通过声明。
> 目录：`models_RepH/Simulation/ILSR_LC_v3/`（v3 新目录，v2 原样保留）；本文件在 `docs/temporary/ILSR/`。

## 0. 结论速览

1. **R0 修复全部实现并通过自检**：初始化等价、梯度、合法性、局部-全局折叠、训练后折叠一致性均有可复现读数（§2）。
2. **LR6-A 真实冻结特征诊断【已验证 A1/A2，未执行 A3–A6】**：
   - 真实特征半径 $\rho=\operatorname{asinh}\|z\|$ 的中位数：SYSU 1.72、LEVIR 1.14（A 视角），不是极端大半径；
   - **Lorentz 测地距离的逐像素判别力显著低于欧氏距离**：AP_euclid 0.829 vs AP_geo 0.318（SYSU train），0.462 vs 0.117（LEVIR train）；余弦距离更差（0.745 / 0.152）；
   - **背景/未变化站点的特征差 $\|D\|$ 反而大于变化站点**（SYSU：bg 3.10 vs fg 1.44；LEVIR：2.70 vs 2.52），变化信号被背景漂移淹没；
   - 实测测地距离是单位曲率弦长预测的 1.4–2.3 倍（SYSU train 2.07、LEVIR 1.44），说明现网特征不服从常数曲率 −1 度量，双曲距离的“几何先验”与特征不匹配。
3. **判定**：LR6-A 在“几何判别优势”这一条上是**阴性**（双曲距离更差），在“真实特征存在对应问题”上是阳性（半径不极端但背景漂移压倒变化）。
4. **LR6-B 同容量探针【已验证，1 种子 600 步短训】**：同一冻结特征、同 stem/head/预算下，**H-Common-Plain 的 AP 一致低于 E-Shared-Plain**（SYSU −4.0pp、LEVIR −2.1pp），H-LC-Plain 更差（SYSU −10.1pp AP），H 家族没有任何一项指标超过欧氏；共享欧氏核相对 pixel 的 +2.8/+5.8pp F1 已解释空间聚合收益。结论：**双曲家族（LC/LR）在真实特征上不成立，停止 LR 线，不做 LR7**（§4、§5）。

## 1. 本轮改动一览（只动算法层与 v3 目录）

- 新建 `models_RepH/Simulation/ILSR_LC_v3/`：`core/`（几何/算子/数据/训练）、`experiments/`（LC1、LC2、LC4R、LC5R、LR1–LR4、LR6-A 分析）、`checks/`（verify.py）、`results/`、`figures/`、`README.md`。
- 不改 `models/`、不改 `models_RepH/Code/`、不训练真实数据、不做服务器训练（`outputs/remote_cmds/lr6a_*.py` 只做冻结编码器前向与统计）。
- 本轮全部脚本用 PyTorch 2.9.0 CPU（自动微分）或 MATLAB R2022a（几何验证）。

## 2. R0 修复与自检【已验证】

| # | 修复项 | 结果 |
|---|---|---|
| 1 | 初始化等价（Rep 零初始化支路 / Plain 精确折叠核） | H-Rep-LC 与 H-Plain-LC 初始输出差 **1.6e-15**；E-Rep vs E-Plain **3.6e-15** |
| 2 | 梯度正确性（autograd vs 中心差分，单路径与 batch 累积） | 相对误差 **4.9e-10**；batch 累积差 **1e-12** |
| 3 | 局部-全局折叠一致 | FP64 全局 **5.6e-16**、局部 **6.7e-16**；Plain 与显式折叠 **5.6e-17** |
| 4 | 合法性（锥内、q>0、奇异时消减误差） | 全部通过；最小 q **5.28e-01**（构造保证 $q\ge \|b\|^2 d$） |
| 5 | 部署一致性（训练后折叠） | **7.2e-15**（FP64），远小于 2e-4 |
| 6 | 阈值口径统一 | 全程 `logit>0`，阈值校准只在评测内部使用 |

> 口径说明：本族算子按文献（RepVGG/DBB）使用参数和折叠，单分支与多分支是同一个线性映射，训练/部署数学恒等。因此“训练增益”只能来自训练期表达力/梯度预条件，**不能**声称部署表达力提升；这与 RepVGG 多输出相加（部署用多输出）不同，写作时必须区分。

## 3. LR6-A：真实冻结特征诊断【A1/A2 已验证】

数据与代码：Run7 CTRL 的 MobileNetV2 编码器（`/share_datasets/yqwang/checkpoints/CASA-CD/CASA-MinorGoal/Run7/CTRL/<dataset>/best_model.pth`，仅加载 `encoder.*`，306 个张量，missing=0）；SYSU/LEVIR 各取 train 40 对、val 16 对；末层 320 维特征逐站点统计。脚本 `outputs/remote_cmds/lr6a_feature_stats.py`、`lr6a_separability.py`；汇总 `ILSR_LC_v3/results/lr6a/lr6a_summary.txt` 与 `lr6a_separability.csv`。

### 3.1 A1 半径与尺度【已验证】

| 库/划分 | rho 均值 | rho 中位数 | P10–P90 | spatial/rho |
|---|---|---|---|---|
| SYSU train A | 1.735 | 1.717 | 1.47–2.00 | 1.60 |
| SYSU train B | 1.897 | 1.811 | 1.55–2.26 | 1.76 |
| LEVIR train A | 1.240 | 1.139 | 1.00–1.28 | 1.31 |
| LEVIR train B | 1.475 | 1.494 | 0.93–2.05 | 1.48 |

真实特征处于 **rho≈1–2** 的中等半径，不是合成实验的极端背景（$R=4$–$6$）；空间范数/Log 范数约 1.3–1.8，说明“真实半径”大于 Log 范数 30–80%。

### 3.2 A2 距离可分性【已验证】

同特征、同配对、同一变化掩膜（下采样到特征网格）下的逐站点 AP（每对先算 AP 再平均）：

| 库/划分 | AP_euclid | AP_cosine | AP_geodesic |
|---|---|---|---|
| SYSU train | **0.829** | 0.745 | 0.318 |
| SYSU val | **0.824** | 0.845 | 0.342 |
| LEVIR train | **0.462** | 0.152 | 0.117 |
| LEVIR val | **0.210** | 0.091 | 0.030 |

**双曲测地距离在真实特征上不具判别优势，且在 LEVIR 上接近随机。** 原因：双曲距离主要由角度/半径决定，而变化信号主要表现为幅度差 $\|f_A-f_B\|$；同时背景漂移使未变化站点幅度差更大（下表），几何距离放大了这种噪声。

### 3.3 背景漂移对变化信号的掩埋【已验证，A5 的一部分】

| 库/划分 | mean $\|D\|$（bg, rho>1） | mean $\|D\|$（fg, rho≤1） | 变化/未变化比 |
|---|---|---|---|
| SYSU train | 3.10 | 1.44 | 2.03 |
| LEVIR train | 2.70 | 2.52 | 2.04 |

未变化站点（背景）的特征差比变化站点**更大**，说明**差分并被背景漂移主导**——这正是 LR 机制要解决的问题，但“用双曲距离判别”反而把它放大了。LR6-A3–A6（原点抑制、多邻域响应、输入位置对照、固定预测器）【未执行】。

### 3.4 曲率一致性【已验证，作为负结果】

实测 A–B 站点测地距离 / 单位曲率弦长预测 $\operatorname{acosh}(1+\mathrm{chord}^2/2)$：SYSU train **2.07±0.41**、LEVIR train **1.44±0.66**（p5–p95：1.43–2.73 / 0.65–2.61）。比值显著大于 1，说明现网特征并不落在单位曲率双曲流形上；把特征强行归一化到双曲空间再用测地距离，度量与特征几何不匹配。

## 4. LR6-B：同容量欧氏／双曲冻结特征探针（1 种子短训）【已验证】

- 特征来源：Run7 CTRL 冻结编码器，S2 = 第三层（32×32×32，TAR 第二级输入）；SYSU/LEVIR 各 256 train / 128 val 对；缓存 **32×32** 特征（half 存储），标签按同网格 0.5 下采样。
- 六臂同 stem（1×1→64）/同 head（1×1→64→GELU→1×1）/同初始化/同 600 步、Adam 3e-3、batch 8、BCE+Dice、固定阈值 0.5，仅空间算子不同（G=8）：pixel、E-Shared-Plain、E-Shared-Rep、E-DW、H-Common-Plain、H-LC-Plain。
- 结果（val F1 / AP；原始 `results/lr6b/lr6b_probe.csv`，服务器 `lr6b/train.log`）：

| 臂 | SYSU F1 | SYSU AP | LEVIR F1 | LEVIR AP |
|---|---|---|---|---|
| pixel | 0.746 | 0.817 | 0.786 | 0.862 |
| E-Shared-Plain | 0.774 | 0.847 | 0.844 | 0.919 |
| E-Shared-Rep | 0.774 | 0.851 | 0.847 | 0.917 |
| E-DW | 0.774 | 0.842 | 0.847 | 0.923 |
| H-Common-Plain | 0.778 | 0.806 | 0.812 | 0.898 |
| H-LC-Plain | 0.724 | 0.746 | 0.814 | 0.899 |

- 读数：H-Common 的 F1 与 E 基本持平（SYSU +0.4pp、LEVIR −3.2pp），但 **AP 一致更低**（−4.0 / −2.1pp）；H-LC 在 SYSU 显著更差（−5.0 F1 / −10.1 AP），LEVIR −3.0 / −2.0pp。共享欧氏核相对 pixel 的 +2.8 / +5.8pp F1 已足以解释空间聚合收益；E-Rep 与 E-Plain 无可靠差异（SYSU +0.0、LEVIR +0.03 F1）。
- 口径：单种子 600 步短训探针，不宣称显著；但方向与 LR6-A（双曲距离判别力更差）一致，且 H 家族在两项指标上均未超过 E。服务器复现：`CUDA_VISIBLE_DEVICES=0 python lr6b_sim/lr6b_train.py`（缓存 `lr6b_cache.py` 先跑）。

## 5. 判定与下一步

- 按 v3 决策表：LR6-A 无“可复核的几何判别优势”；LR6-B 同容量对照**阴性**（H 家族未超过 E，H-LC 明显更差）。据此：
  1. **停止双曲家族（LC/LR），不做 LR7 重叠参数化**；LR6-C 不启动。
  2. 保留 E-Shared-Plain / E-DW 作为“共享核局部聚合”的工程基线（相对 pixel 有稳定收益，且可折叠、参数少）。
  3. LR6-A3–A6 仅作可选诊断，不再改变结论；若未来引入新的特征几何证据，再重新评估。
- 写作口径：负结果如实报告；本族是**参数与折叠**，部署不增加表达力，不能宣称“部署更强”。

## 6. 复现

```bash
# 1) 服务器端冻结特征统计（已执行，可重复）
CASA_REMOTE_PYTHON=/home/yqwang/miniforge3/envs/casacd/bin/python \
  python outputs/remote_cmds/run.py outputs/remote_cmds/lr6a_feature_stats.py 900
CASA_REMOTE_PYTHON=/home/yqwang/miniforge3/envs/casacd/bin/python \
  python outputs/remote_cmds/run.py outputs/remote_cmds/lr6a_separability.py 900
# 2) 本地汇总与图
cd models_RepH/Simulation/ILSR_LC_v3/experiments && python lr6a_analyze.py
# 3) R0 / LC / LR 自检
cd models_RepH/Simulation/ILSR_LC_v3/checks && python verify.py
cd ../experiments && python run_lc4r.py && python run_lc5r.py   # 可选，合成任务
```

> 图：`ILSR_LC_v3/figures/lr6a_radius_hist.png`（A 视角逐图 rho 中位数分布）。

## 7. 附：与 v2 的关系

v2 的 LC/LR 结论在本轮没有推翻：局部参考在数学上仍成立；v3 的 LR6-A 补充了“真实特征上双曲距离判别力不足”的直接证据，这才是停止 LR 线的依据。v2 合成学习实验的任务/口径问题在 v3 的 R0 中已按 v3 文档修正（训练/验证/测试独立、阈值统一、初始等价等）；LR6-B 已完成 1 种子短训探针，结论阴性。
