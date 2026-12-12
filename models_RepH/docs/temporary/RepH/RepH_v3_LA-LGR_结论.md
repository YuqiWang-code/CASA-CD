# RepH v3（LA-LGR 洛伦兹李代数重参数化）仿真与 P1 结论

> 日期：2026-12-12。协议 `rep_h_v3_la_lgr_v1`。实验在 `models_RepH/Simulation/LA_LGR/`（数学验收）与服务器 `/home/yqwang/outputs/CASA-CD/CASA-RepH/Run3`（P1 学习消融）执行；训练集/验证集/测试集全程未触碰测试集（val-only，`--val-only` 只加载 train/val 与 val probe）。
> 实现位于 `models_RepH/Code/model/layers/la_lgr.py` 与 `model/str_hyper_tar.py`、`casa_net.py`（`--la-arm`）、`train_CASA.py`（`--la-arm`）。

## 0. 结论速览

| 项 | 结果 |
|---|---|
| LA 数学（LA1–LA4） | expm 恒等 0；流形误差 1.6e-14；boost 半径 +5.8e-2、rotation 半径 0；fold 6 臂 fp64<1e-12/fp32<2e-4；梯度 rel 2.7e-10 |
| 网络部署等价 | 6 臂 deploy max ≤2e-4（实测 ≤1.4e-5）、binary 0 |
| P1 学习（待填） | — |

## 1. 方法要点

训练态：`Y = P_Xe(S) + sqrt(1+|V|²) Xe`，`Xe = exp(Σ coeff_k A^(k)) X0`；生成元 A = [[0,b^T],[b,Ω]]，Ω = A(ω)，b ∈ R^8，每 group 44 参数（plain）；E 对照 `Y = X0 + S` 同参数量。
部署态：`X0 → X0 + buffer`、`Y = X0 + K ⊛ S'`（逐 group），等价于一个 3×3 深度卷积 + 常数 buffer，二值输出逐位一致。

## 2. P1 协议（预注册）

| 项 | 值 |
|---|---|
| 数据 | LEVIR-CD-256、SYSU-CD-256（train/val 自带划分；test 不评估） |
| 步数 | max-steps 8250（batch 32），seed 2333，val-only |
| 臂 | C0 legacy；C1 e-lgr-v2-plain；C2 h-lgr-v2-plain；C3 e-la-plain；C4 h-la-plain；C5 h-la-rep；C6 h-la-channel；C7 h-la-diag |
| 选择 | val probe F1（固定阈值 0.5 与校准并列记录） |
| GPU | GPU1 单槽（外部占用约 13.4GB；2 槽 OOM） |

## 3. P1 结果（待填）

## 4. LA 验收（仿真，`models_RepH/Simulation/LA_LGR/`）

| 验收 | 判定 | 读数 |
|---|---|---|
| LA1 指数映射 vs torch.matrix_exp | 通过 | 最大差 0；流形误差 1.6e-14 |
| LA1 boost 半径 / rotation 半径 | 通过 | 被平移点半径 +5.8e-2（预期 +sinh 0.05）；被旋转点半径 0 |
| LA2 六臂折叠 vs 部署（训练态输出=部署态输出） | 通过 | fp64 <1e-12（实测 3e-15~7e-14）；fp32 ≤2e-4（实测 5e-7~2e-5） |
| LA3 梯度（b 方向与 Ω 方向） | 通过 | 中心差分 rel 2.7e-10；与展开式实现 1.1e-10 |
| LA4 批量/网格独立性 | 通过 | 1e-12 |
| 网络级：6 臂 CASANet deploy | 通过 | max|train-deploy| ≤1.4e-5；binary 0/所有像素 |

## 5. 判定

## 5. 复现
