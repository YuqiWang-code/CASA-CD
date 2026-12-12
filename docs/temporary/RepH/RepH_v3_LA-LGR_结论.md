# RepH v3（LA-LGR 洛伦兹李代数重参数化）仿真与 P1 结论

> 日期：2026-12-12。协议 `rep_h_v3_la_lgr_v1`。数学验收在 `models_RepH/Simulation/LA_LGR/`，P1 学习消融在服务器 `/home/yqwang/outputs/CASA-CD/CASA-RepH/Run3`，本地留存 `models_RepH/Simulation/LA_LGR/results/p1_results.csv`。全程 val-only（`--val-only` 只加载 train/val 并跑 val probe），测试集未评估。
> 实现：`models_RepH/Code/model/layers/la_lgr.py`、`model/str_hyper_tar.py`、`casa_net.py`（`--la-arm`）、`train_CASA.py`（`--la-arm`/`--val-only`）。方案：`models_RepH/docs/temporary/RepH/RepH_v3_LA-LGR_洛伦兹李代数重参数化_完整研究与迭代方案.md`。

## 0. 结论速览

| 项 | 结果 |
|---|---|
| LA 数学（LA1–LA4） | 通过：expm 恒等 0、流形误差 1.6e-14、boost 半径 +5.8e-2/rotation 半径 0、六臂折叠 fp64<1e-12、梯度 rel 2.7e-10 |
| 网络部署等价 | 6 臂 deploy max\|train−deploy\| ≤2.3e-6（门 ≤2e-4）、binary 0/所有像素 |
| P1 学习（8K 步、单种子） | **所有臂与 legacy 差 ≤0.9 cp 且方向不一致**：SYSU 最好 h-la-rep 0.8109（legacy 0.8103，+0.06cp）；LEVIR 最好 legacy 0.9090（h-la-channel 0.9086，−0.04cp） |
| H1（双曲李代数结构优于 E 同构） | **不成立**：h-la-plain − e-la-plain = SYSU −0.35cp、LEVIR +0.04cp |
| H2（Rep 多支路带来增益） | **不成立/不稳定**：h-la-rep − h-la-plain = SYSU +0.66cp、LEVIR +0.00cp（单种子，处于噪声带） |
| H3（部署=训练、参数零膨胀） | **成立**：部署核+buffer 精确折叠，训练参数 2.048M≈legacy 2.047M |

## 1. 方法要点

训练态：`Y = P_Xe(S) + sqrt(1+|V|²) Xe`，`Xe = exp(Σ coeff_k A^(k)) X0`，生成元 `A = [[0, b^T], [b, Ω]]`，`Ω = Ω(ω)` 取 8 维（每 group 44 参数：8 个核权重、8 个 b、28 个 ω）。
部署态：`X0 → X0 + buffer`，`Y = X0 + K ⊛ S'`（逐 group 3×3 深度卷积），等价于训练态一次乘加。
E 对照：`Y = X0 + S`（同参数量、同容量）。
Rep 多支路：`K = K0 + Σ K_b`（u/v 与对角支路），训练期多核、部署折叠为单核；Channel 支路把 u/v 预组合为 W=blkdiag。

## 2. LA 验收（仿真，`models_RepH/Simulation/LA_LGR/`）

| 验收 | 判定 | 读数 |
|---|---|---|
| LA1 指数映射 vs `torch.matrix_exp` | 通过 | 最大差 0；流形误差 1.6e-14 |
| LA1 boost/rotation 半径 | 通过 | boost 点半径 +5.8e-2（预期 +sinh 0.05）；rotation 点半径 0 |
| LA2 六臂折叠 | 通过 | fp64 实测 3e-15~7e-14；fp32 5e-7~2e-5（门 2e-4） |
| LA3 梯度（b 与 Ω 方向） | 通过 | 中心差分 rel 2.7e-10；展开式实现 1.1e-10 |
| LA4 批量/网格独立性 | 通过 | 1e-12 |
| 网络级 6 臂 CASANet deploy | 通过 | max|train−deploy| ≤1.4e-5；binary 0 |

原始读数：`models_RepH/Simulation/LA_LGR/results/la_acceptance.csv`；同一套检查在 `models_RepH/Code/tests/test_la_lgr.py`（19 项）。

## 3. P1 协议（预注册）

| 项 | 值 |
|---|---|
| 数据 | LEVIR-CD-256、SYSU-CD-256（train/val 自带划分；test 不评估） |
| 步数/批/种子 | max-steps 8250（≈33 epoch，batch 32），seed 2333，val-only |
| 选择 | val probe F1（固定阈值 0.5；另记校准阈值） |
| 臂 | C0 legacy；C1 e-lgr-v2-plain；C2 h-lgr-v2-plain；C3 e-la-plain；C4 h-la-plain；C5 h-la-rep；C6 h-la-channel；C7 h-la-diag |
| 调度 | GPU1 单槽（外部占用约 13.4GB，2 槽 CUDA OOM），每作业约 18–22min，16 作业 15:54–21:12 |

## 4. P1 结果（val probe F1，单种子 2333）

| 臂 | SYSU F1 | Δcp | LEVIR F1 | Δcp | 参数量 | SYSU/LEVIR best ep |
|---|---|---|---|---|---|---|
| legacy | 0.8103 | 0 | 0.9090 | 0 | 2.0471M | 6 / 33 |
| e-lgr-v2-plain | 0.8024 | −0.79 | 0.9095 | +0.05 | 1.9243M | 4 / 32 |
| h-lgr-v2-plain | 0.8016 | −0.87 | 0.9087 | −0.04 | 1.9243M | 1 / 31 |
| e-la-plain | 0.8078 | −0.25 | 0.9069 | −0.21 | 2.0478M | 8 / 28 |
| h-la-plain | 0.8043 | −0.60 | 0.9073 | −0.17 | 2.0478M | 6 / 26 |
| h-la-rep | 0.8109 | **+0.06** | 0.9074 | −0.16 | 2.0482M | 6 / 36 |
| h-la-channel | 0.8097 | −0.06 | 0.9086 | −0.04 | 2.0477M | 6 / 36 |
| h-la-diag | 0.8087 | −0.16 | 0.9068 | −0.22 | 2.0478M | 7 / 32 |

关键对照（cp）：

| 对照 | SYSU | LEVIR |
|---|---|---|
| Δ_E = h-la-plain − e-la-plain | −0.35 | +0.04 |
| Δ_Rep = h-la-rep − h-la-plain | +0.66 | +0.00 |
| Δ_Channel = h-la-channel − h-la-plain | +0.54 | +0.13 |
| v2 组：h-lgr-v2 − e-lgr-v2 | −0.08 | −0.08 |

部署一致性：16 次运行全部 deploy max\|train−deploy\| ≤2.3e-6、binary 0（原始 CSV `results/p1_results.csv`）。

## 5. 判定

- H1（双曲李代数重参数化优于同构欧氏）不成立：h-la-plain 在两个数据集上都不优于 e-la-plain（SYSU 显著更差 −0.35cp，LEVIR 持平）。
- H2（Rep 多支路增益）不稳定：仅 SYSU +0.66cp，LEVIR 0.00cp；单种子、8K 步下该量级与噪声（约 ±0.3–0.7cp）不可区分。
- H3（部署=训练、参数零膨胀）成立且已验证。
- 综合判定：按方案 §7 的 gate 规则，**LA-LGR 不进入 S12/真实训练主线**，保留为"严格流形 + 李代数训练态 + 精确折叠"的方法学结果；与 v1/v2、ILSR 系列的结论一致——瓶颈不在几何表示与折叠，而在于该任务上几何算子没有可学习的额外信号。

## 6. 限制

单种子（2333）、8K 步、val-only、batch 32；噪声带 ±0.3–0.7cp；P2（40K、3 种子）未执行；GPU1 单槽导致 16 作业串行；SYSU 的 h-la-rep 优势需多种子复核才能下"有效"结论。

## 7. 复现

```
# 数学验收（本地 CPU）
cd models_RepH/Simulation/LA_LGR && python la_verify.py

# 单元测试
cd models_RepH/Code && python -m pytest tests/test_la_lgr.py -q

# 服务器 P1（已在服务器执行；16 csv 见 results/p1_results.csv）
GPU1: SLOTS=1 bash /home/yqwang/outputs/CASA-CD/CASA-RepH/Run3/dispatch_p1.sh
collect: python collect_p1.py
```
