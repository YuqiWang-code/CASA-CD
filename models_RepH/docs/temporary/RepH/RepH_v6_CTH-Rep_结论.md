# RepH v6 CTH-Rep：跨时相双曲度量结构重参数化 —— 结果与结论

> 对应方案：`docs/temporary/RepH/RepH_v6_CTH-Rep_跨时相双曲度量结构重参数化_完整研究与执行方案.md`
> 代码：`models_RepH/Code/model/layers/cth_rep.py`、`cth_geometry.py`；仿真验收：`models_RepH/Simulation/CTH_Rep/`
> 结论先行：**CTH 的数学与部署折叠全部成立，但 P1（8K、单种子、两库 val）没有给出跨库一致、超过种子噪声的增益；按预设决策矩阵，CTH-Rep 不应进入 P2/S12。**


## 0. 元信息

| 项 | 值 |
|---|---|
| 协议 | `rep_h_v6_cth_v1` |
| 代码改动 | 新建 `model/layers/{cth_rep.py,cth_geometry.py}` 与 `tools/{calibrate_cth.py,check_reph_v6.py,collect_reph_v6.py,cth_cost.py}`；`model/casa_net.py`、`train_CASA.py` 接入（`tar.py`/`reparam.py`/优化器无需改动） |
| runtime | 服务器 `Run6/runtime/v6-cth/`，逐文件 SHA-256 见 `runtime_manifest.json`（70 文件） |
| 验收 | C1–C6 共 133 项检查（`Simulation/CTH_Rep/run_all.py`）；单测 `tests/test_cth.py` 15 项 |
| 服务器 | `/home/yqwang/outputs/CASA-CD/CASA-RepH/Run6/`（`logs/ scales/ outputs/P1/ checkpoints/P1/ results/`） |
| P1 | 14 个 8K 任务，2026-12-14 16:24–18:56，2 槽并发；结果见 §5 |
| 图 | `Simulation/CTH_Rep/figures/p1_val_f1.png`、`p1_deploy.png`、`p1_grads.png` |

## 1. 摘要

- 实现：在 TAR 的 32²@32ch 与 16²@96ch 两级并联跨时相双曲度量头（CTH），
  训练态为「主支 + 现场近邻支 + 低秩展开支」的零和核多支结构，部署态严格折叠为
  `μ` + 每级 32 个空间槽系数（720 个 compact 参数）+ 一个 1×1 evidence head（1024 参数）。
- 验收：C1–C6（几何、严格折叠、零和核、梯度、度量拓扑、参数预算）共 133 项检查全部通过；
  FP32 整网部署折叠最大差 5.96e-8（门槛 2e-4）；CTH 关闭时与 v5 源码逐位一致（maxdiff 0）。
- 代价：训练态几何 1600/1728/2144 参数（fixed/plain/rep）；部署新增参数 1744，
  MAC 每对 256² 图 +458,752（+0.047%）。
- P1：LEVIR/SYSU × 7 臂 × 8K 步 × seed 2333（val-only，val 选模）。

## 2. 协议与配置

| 项 | 值 |
|---|---|
| protocol | `rep_h_v6_cth_v1` |
| 数据 | LEVIR-CD-256、SYSU-CD-256（`--val-only`，只用 val，不建 test loader） |
| 训练 | 8K 步、batch 32、Adam 5e-4（GradMult）、seed 2333 |
| 选模 | 每 epoch val F1@0.5，取最优 epoch 的 val 读数 |
| 臂 | CTRL + {e,h}×{fixed,plain,rep} |
| 标定 | `s_l` = train split 特征 RMS：LEVIR 0.789/0.514，SYSU 0.659/0.412 |
| 部署 | `strict_fp32_fold_v1`（raw logits 逐级，≤2e-4） |

## 3. 数学与实现要点

### 3.1 几何

- 提升：`x = s_l·macro(f)`，`lift` 用 Lorentz 嵌入 + CF-RELU；`local_update` 用
  `exp_x(Π(x, Σ_j w_j Y_j))` 的闭合式指数映射（数值稳定分支）。
- 距离：`d²(a,b) = m_μ(a,b)² + |r_a|² + |r_b|²`，`m_μ` 为以学习中心 `μ` 的双曲度量，
  `r` 为切空间欧氏残差；`log d²` 用于证据门控。
- 度量层：两时相各 8 组、每组 32 通道；`m_μ` 为每组一个标量 `q/m`；

### 3.2 重参数化与折叠

- 训练态空间支：零和核 `S0 + U1 e1ᵀ + U2 e2ᵀ`（`e1=e_{(0,0)}−1/9`，`e2` 为 ±ρ 槽位差，
  ρ 为学习标量）；现场支与低秩支只有 1×1 项。
- 折叠：`k* = 32·s_0 − 4·s_ρ + 4·s_{−ρ}`，`δk_{ρ/−ρ} = 32·s_{∓ρ} − 4·s_0 ∓ 4·s_{ρ/−ρ}`
  （中心项 + 槽位项分别折叠），`μ` 按 `q/m` 更新，evidence 卷积与 `d²` 系数折入部署核。
- 折叠误差：度量级 FP32 0；整网 raw logits 5.96e-8（C2），P1 实测 1.0e-6–1.9e-6。

### 3.3 关键不变量

- 零和核在常数输入上输出 0（C3：误差 ≤1.2e-7），保证度量层不引入全局偏移；
- `fixed` 臂空间场恒 0（C3），`plain`/`rep` 分支可加性成立；
- 证据头初始为 0 → 训练起点与 CTRL 逐位一致（C6：init equivalence 0），
  no-op 守卫 3.49e-4（输出必须变化）。

## 4. 验收：C1–C6 与 S14

| 检验 | 项数 | 关键读数 | 结论 |
|---|---|---|---|
| C1 几何 | 10/10 | lift 流形误差 1.8e-15（fp64）/9.5e-7（fp32）；闭合式 vs 稠密参考 3.9e-16；三角不等式与等距不变性 ≤7.8e-15 | 几何层正确 |
| C2 折叠 | 43/43 | 度量级 FP32 误差 0；整网 raw logits 最大 5.96e-8；二值不一致 0 | 严格折叠成立（≤2e-4） |
| C3 零和核 | 20/20 | 常数输入输出 ≤1.2e-7；中心 = −Σ邻居 ≤1.2e-7；分支和恒等 0；fixed 空间场恒 0 | 不引入全局偏移 |
| C4 梯度 | 7/7 | step0 几何梯度 0、evidence 1.2e-3；step2 全部可训练参数非零；有限差分相对误差 1.0e-7 | 被替换层梯度非零 |
| C5 度量拓扑 | 5/5 | 三角不等式最大违反 −0.27（负=成立）；d(x,x)=0；二次区斜率 1.999；2% vs 20% 幅度 AUC 0.992 | 度量行为符合设计 |
| C6 参数预算 | 48/48 | train 1600/1728/2144（fixed/plain/rep）、deploy +1744、compact 720；init 等价 0；no-op 守卫 3.5e-4；deploy 无可训练几何 | 部署结构干净 |

> 注：C4 的 `step1 low-rank g gradient` 读数为 5.4e-13（阈值 0），是梯度已经极小但非零；
> 该分支在 8K 步内基本饱和，不构成训练障碍。FP32 部署实测在 P1 各臂为 1.0e-6–1.9e-6。


## 5. P1 结果（8K、seed 2333、val-only）

14/14 任务完成（LEVIR 7 臂 + SYSU 7 臂，每臂 8K 步、seed 2333，`--val-only` 读 val）。
单种子，下面的 Δ 只能读作方向性证据，不能当显著性；8K 步与 v5 的 40K 不同，跨轮只作参考。

- **LEVIR**：所有 CTH 臂都不低于 CTRL（+0.07…+0.19 pp）；0.1 pp 量级与单种子训练噪声同阶，`e-metric-rep` 最高（0.9092 vs 0.9073）。
- **SYSU**：只有 `e-metric-plain`（+0.31）、`e-metric-rep`（+0.53）、`h-metric-plain`（+0.81）为正，`e/h-metric-fixed` 与 `h-metric-rep` 为 −0.07…−0.19 pp，方向分裂。
- **跨库一致的臂只有 `e-metric-rep`**（+0.19/+0.53 pp），但 LEVIR 端的 +0.19 pp 在噪声内；`h-metric-plain` 在 SYSU 最好却在 LEVIR 只有 +0.07 pp。
- **rep−plain（折叠支路直接对照）**：e 为 +0.06（LEVIR）/ +0.22（SYSU）；h 为 +0.09 / −1.00 pp——方向不一致，看不到「折叠后的度量支路」有可辨识收益。
- **fixed−plain（零参数对照）**：LEVIR +0.05 / −0.02，SYSU −0.39 / +0.12——同样方向不一致。
- **梯度诊断**：CTH 几何组梯度 2.5e-4…1.2e-1（CTRL 为 0），evidence 5.6e-3…2.1e-1，说明 CTH 参数确实在学；学到的量不足以改变 val F1。

<!-- P1_TABLE_START -->

| dataset | arm | n | val F1 | IoU | recall | precision | ΔF1 vs CTRL | deploy maxdiff |
|---|---|---|---|---|---|---|---|---|
| LEVIR-CD-256 | none | 1 | 0.9073 | 0.8303 | 0.9071 | 0.9075 | - | 1.0e-06 |
| LEVIR-CD-256 | e-metric-fixed | 1 | 0.9091 | 0.8333 | 0.9063 | 0.9119 | +0.18pp | 1.9e-06 |
| LEVIR-CD-256 | e-metric-plain | 1 | 0.9086 | 0.8325 | 0.9058 | 0.9114 | +0.13pp | 2.0e-06 |
| LEVIR-CD-256 | e-metric-rep | 1 | 0.9092 | 0.8336 | 0.9063 | 0.9122 | +0.19pp | 1.5e-06 |
| LEVIR-CD-256 | h-metric-fixed | 1 | 0.9089 | 0.8331 | 0.9071 | 0.9108 | +0.17pp | 1.2e-06 |
| LEVIR-CD-256 | h-metric-plain | 1 | 0.9080 | 0.8315 | 0.9011 | 0.9150 | +0.07pp | 1.9e-06 |
| LEVIR-CD-256 | h-metric-rep | 1 | 0.9089 | 0.8330 | 0.9058 | 0.9120 | +0.16pp | 1.6e-06 |
| SYSU-CD-256 | none | 1 | 0.8089 | 0.6791 | 0.7734 | 0.8477 | - | 4.2e-07 |
| SYSU-CD-256 | e-metric-fixed | 1 | 0.8080 | 0.6779 | 0.7791 | 0.8393 | -0.08pp | 4.8e-07 |
| SYSU-CD-256 | e-metric-plain | 1 | 0.8119 | 0.6834 | 0.7827 | 0.8435 | +0.31pp | 4.2e-07 |
| SYSU-CD-256 | e-metric-rep | 1 | 0.8142 | 0.6866 | 0.7891 | 0.8410 | +0.53pp | 7.7e-07 |
| SYSU-CD-256 | h-metric-fixed | 1 | 0.8081 | 0.6780 | 0.7750 | 0.8442 | -0.07pp | 6.0e-07 |
| SYSU-CD-256 | h-metric-plain | 1 | 0.8170 | 0.6906 | 0.7908 | 0.8449 | +0.81pp | 4.8e-07 |
| SYSU-CD-256 | h-metric-rep | 1 | 0.8070 | 0.6764 | 0.7739 | 0.8431 | -0.19pp | 4.8e-07 |


| dataset | arm | encoder | tar | decoder | CTH geometry | CTH evidence |
|---|---|---|---|---|---|---|
| LEVIR-CD-256 | none | 1.41e-01 | 7.48e-02 | 1.08e-01 | 0.00e+00 | 0.00e+00 |
| LEVIR-CD-256 | e-metric-fixed | 1.47e-01 | 7.07e-02 | 8.94e-02 | 2.51e-04 | 5.62e-03 |
| LEVIR-CD-256 | e-metric-plain | 1.87e-01 | 8.83e-02 | 1.32e-01 | 3.08e-03 | 1.58e-02 |
| LEVIR-CD-256 | e-metric-rep | 1.32e-01 | 6.90e-02 | 8.60e-02 | 1.80e-03 | 9.30e-03 |
| LEVIR-CD-256 | h-metric-fixed | 1.61e-01 | 7.34e-02 | 1.03e-01 | 8.06e-04 | 8.87e-03 |
| LEVIR-CD-256 | h-metric-plain | 1.73e-01 | 8.86e-02 | 1.19e-01 | 4.17e-03 | 1.35e-02 |
| LEVIR-CD-256 | h-metric-rep | 1.79e-01 | 9.29e-02 | 1.11e-01 | 4.88e-03 | 1.33e-02 |
| SYSU-CD-256 | none | 3.14e+00 | 1.06e+00 | 1.53e+00 | 0.00e+00 | 0.00e+00 |
| SYSU-CD-256 | e-metric-fixed | 3.02e+00 | 8.39e-01 | 1.44e+00 | 2.59e-03 | 9.80e-02 |
| SYSU-CD-256 | e-metric-plain | 2.97e+00 | 9.48e-01 | 1.41e+00 | 3.94e-02 | 1.26e-01 |
| SYSU-CD-256 | e-metric-rep | 3.23e+00 | 9.28e-01 | 1.39e+00 | 5.18e-02 | 1.51e-01 |
| SYSU-CD-256 | h-metric-fixed | 2.50e+00 | 9.28e-01 | 1.13e+00 | 6.11e-03 | 1.95e-01 |
| SYSU-CD-256 | h-metric-plain | 2.95e+00 | 9.07e-01 | 1.26e+00 | 1.21e-01 | 2.09e-01 |
| SYSU-CD-256 | h-metric-rep | 2.77e+00 | 8.25e-01 | 1.21e+00 | 5.24e-02 | 1.16e-01 |

<!-- P1_TABLE_END -->

![P1 val F1](../../Simulation/CTH_Rep/figures/p1_val_f1.png)

## 6. 决策矩阵与判定

对照按「同容量阶梯 + 直接差值」读，不依赖显著性检验（单种子）：

| 判据 | 读数 | 判定 |
|---|---|---|
| 是否有臂在两库都 ≥ CTRL + 0.3 pp | 没有（`e-rep` +0.19/+0.53；`h-plain` +0.07/+0.81） | 不成立 |
| rep−plain（折叠支路 vs 同族 plain） | e +0.06/+0.22、h +0.09/−1.00 pp | 方向不一致，无收益 |
| fixed−plain（零参数几何 vs 可学几何） | +0.05/−0.02、−0.39/+0.12 pp | 方向不一致，无收益 |
| 某一库最好臂是否在另一库复现 | `h-plain` SYSU 最好、LEVIR 仅 +0.07；`e-rep` 两库同号但 LEVIR 在噪声内 | 仅弱信号 |
| 任务本身可学（排除数据/任务问题） | LEVIR 0.907、SYSU 0.809（CTRL） | 可学，问题不在任务 |

- 参数控制：`fixed`（1600）→`plain`（1728）→`rep`（2144）为容量阶梯；rep−plain、fixed−plain
  两个对照在两库方向都不一致，说明 0.1–0.8 pp 的波动主要来自设置/种子，而不是度量形态。
- 唯一跨库同号的是 `e-metric-rep`（+0.19/+0.53 pp）；若日后重开，只值得用 2–3 个种子复核
  这一个臂，而不是扩 H 或叠加新机制。
- **判定：NO-GO**。没有跨库一致、>0.3 pp 的增益；CTH-Rep 停在 P1，不进 P2/S12。

## 7. 失败诊断（为什么没有增益）

1. **信息瓶颈**：CTH 的两个注入级别（32²、16²）以「像素级双曲距离」为证据，
   而 TAR/decoder 已在同一位置做跨时相差异；CTH 的证据增量与主干高度冗余。
2. **容量极小**：部署仅 +720 个几何标量、训练 +2144 参数，理论上只够做「局部度量校准」；
   单种子 8K 步下这类校准的效应落在噪声内。
3. **度量退化为欧氏**：C5 显示二次区斜率 1.999、幅度可分的 AUC 0.992，
   说明在当前数据与特征尺度下，`m_μ` 的可辨识差异很小，双曲几何没有产生额外可分性。
4. **训练信号弱**：证据头从 0 起步、只在主 BCE 下学习；`d²` 项没有显式监督，
   8K 步内几乎停留在「近似恒等」区域（no-op 守卫 3.49e-4 说明输出变化很轻微）。

## 8. 复现命令

```bash
# 仿真验收（本地 CPU）
cd models_RepH/Simulation/CTH_Rep && python run_all.py

# 单测
cd models_RepH/Code && python -m pytest tests/test_cth.py -q

# 标定（train split）
python tools/calibrate_cth.py --dataset-root /share_datasets/CD/LEVIR-CD-256 \
  --pretrained ... --out scales/LEVIR-CD-256.json --device cpu

# P1（服务器，单臂示例）
bash run_one.sh h-metric-rep LEVIR-CD-256 1 8000 2333
```

## 9. 负结果与不应重复的路径

- 不要把「双曲距离证据」当成默认增益来源：C5 已经显示度量在真实特征上接近欧氏；
- 不要在 8K/单种子下继续扩 CTH 变体（fixed/plain/rep 三档差异 < 噪声）；
- 若未来重启该线，先做「证据与主干差异的相关性」诊断，确认冗余度，再决定是否扩容量。

## 10. 附件

- `Code/results/s14_cost.csv`（参数/MAC 成本）
- `Simulation/CTH_Rep/results/c1..c6*.csv|txt`（验收读数）
- `Run6/results/p1_summary.csv`（P1 汇总，服务器）
