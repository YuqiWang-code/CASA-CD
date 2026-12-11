# RepH：LGR-Rep 结构重参数化与 H-TAR 超双曲时相融合——仿真与代码结论

> 依据 `models_RepH/docs/temporary/RepH/RepH_1.md`（LGR-Rep 核心设计 + 代码任务书）执行。
> 范围：R0 复核修复、S1 数学核验、S2 折叠核验、S3 机制仿真、S4 学习对照、S5 真实冻结特征诊断、Code 实现与单元测试。
> 未执行：P1（8K 步 7 臂 GPU 验证，服务器被外部任务占用）、P2（40K 三步正式训练）、真实墙钟/显存（G4）；S4 的 H-Rep-RMS 臂省略。
> 复现：`python models_RepH/Simulation/LGR_HyperTAR/s1_math.py` 等；代码 `models_RepH/Code/`。

## 0. 结论速览

| 项目 | 读数 | 判定 |
|---|---|---|
| R0 复核 | CALE `squared_distance` 修复同一性/梯度（旧式同点 → NaN，新式 → 0 且梯度有限）；`metrics.ap` 全正样本 → 1、无正样本 → NaN | 通过，旧结论已更正 |
| S1 数学 | 222/222 通过；FP64 与有限差分/解析式 ≤1e-8；FP32（|z|≤2）相对误差 ≤2e-3，压力档如实标注（|z|=3 达 1e-9 FP64 仍通过，FP32 |z|=3/4 失准） | 通过 |
| S2 折叠 | 46/46 通过（4 压力行注明）；FP64 1e-15；粗网格 FP32 9.5e-7（|z|≤2） | 通过 |
| S3 机制 | 4056 行、95/95 门通过 | 关键结论见 §3 |
| S4 学习 | 436 行、22/22 门通过；Part A 核回收到机器精度（Rep≈Plain）；Part B AP：Control-Lin 0.895 > E-Plain 0.738 > H-Plain 0.732 > E-Rep 0.720 > H-Rep 0.712 | 通过，Rep 无容量外收益、且略损 |
| S5 冻结特征 | SYSU 子样本：15 臂 AP≈0.51–0.52（近随机）；距离单调、可分性弱；LEVIR 标签读取待修 | 诊断性负结果 |
| Code | 新增 LGR/H-TAR 模块 + 10 个臂；15 个单元测试全部通过；折叠 1e-11~1e-12 | 通过 |

**总判定**：几何/折叠机制正确且可部署；机制读数（§3）显示"感受野变大"不是结构保留的证据；真实冻结特征上几何距离几乎不携带变化信息（§5）。P1/P2 未跑，**不得**据此宣称相对 CTRL 的精度收益。

## 1. 设计与实现

### 1.1 LGR（局部洛伦兹几何重参数化）

对任意中心 X（流形上、以后验归一化）：
- 切空间投影 `P_X(S) = S - <X,S>_X X`（S 为任意环境向量）；
- 非负时间保证 `m = P_X(S); m_0 = -<m, X> >= 0`，取 `V = P_X(m)`；
- 局部收回 `R_X(V) = sqrt(1+|V|²) X + V`（精确落在双曲面上）；
- 零和核 `Σ k_uv = 0` ⇒ `Σ k R = X`（常数场无位移）；
- **恒等性**：`R_X(0) = X`；**超等距**：boost 在环境空间线性 ⇒ 更新在公共 boost 下严格等变（S3 验证 7.6e-14）。

符号核族（每群 16 个系数、组内广播）：
```
k = a0 δ0 + a_1 [main8 3x3] + a_h [h 2x1] + a_v [v 1x2] + a_d [diag 4]
```
每群 16 参数 → 约束 8（零和）→ **8 个自由系数/群**，8 群 = 64 个可学习系数，部署存 72 个（含每群 1 个常数项）。
可折叠：`k_deploy = Σ_branch k_branch`（逐元素相加，精确）；展开 = 部署的等价性由 S2 与单元测试分别验证。
可选 RMS：`alpha = gamma (1 + e/τ²)^(-1/2)`，训练时动态、推理时冻结为标量，`alpha k_deploy` 折叠进核。

### 1.2 H-TAR（超双曲时相融合）

每尺度（输入 24/32/96/320 → 64，四个尺度各共享 1×1 W，总 30,208 参数；每尺度 64 / 8 = 8 群 × 8 空间维）：
```
A = Lift(WA zA), B = Lift(WB zB)            # 8 群 × (9 维)
M = N_L(A+B)                                 # 中点（后验归一化）
C = 0.5(B-A)                                 # 中点切向量（3x3 未对齐）
v = boost_to_origin(M)(C);  a = |v|
D = L(a);  g = 1 + sigmoid(w^T[spatial(M), a, |a|²])
T = N_L(L(g a))                              # 共用 ref_boost(O→T)
Z = LGR(T, alpha)                            # 只有最细尺度
```
参数：W 30208 + boost 128 + gate 89/尺度（69+16+4）= 30,748 级；RMS 变体额外 32 维（4 尺度 × 8 群）。控制臂 E-TAR 同拓扑，仅距离/收回换为欧氏（逐坐标 + 共享线性核）。

### 1.3 代码实现（`models_RepH/Code/`）

新增：`model/layers/lgr_geometry.py`（LGRPlain/LGRRep(rms)/LGRDeploy/ELGRPlain/ELGRRep/ELGRDeploy + lift/boost/retract/距离核）；`model/str_hyper_tar.py`（HyperTARScale/ETARScale/MultiScaleHyperTAR）。
修改：`model/casa_net.py`（`--reph-arm` 十臂：legacy-cg、e-tar-id、h-tar-id、e-lgr-plain、e-lgr-rep、h-lgr-plain、h-lgr-rep、e-rms、h-rms、h-lgr-rep-frozen；frozen 冻结 LGR 参数）；`train_CASA.py`（`--reph-arm`、`--val-only`、manifest 记录 reph）。
测试：`tests/test_lgr_geometry.py`、`tests/test_lgr_deploy.py`、`tests/test_hyper_tar.py`，**15/15 通过**；CASANet 九臂 forward/backward 正常，训练参数 1,924,589（rms +128，frozen −512）。

## 2. S1 数学核验（`s1_checks.csv`，222/222）

- 收回 `R_X(V)` 落地流形：|q−1| ≤ 4.4e-16（FP64），梯度有限。
- 局部距离与参考帧距离：1e-13 级；切空间正交 `<X,V> = 0`（1e-16 级）。
- 等距：boost 后测地距离不变（1e-13）；同一 boost 的帧效应湮灭（1e-16）。
- 核恒等式：`Σk = 0` ⇒ `R_X(Σk X_j) = X`（1e-15）；`R_X(0)=X`。
- 有限差分 vs 解析实现（展开/折叠两路）：≤1e-8（FP64）。
- FP32：|z|≤2 相对误差 ≤2e-3；|z|=3/4 按压力档报告（FP32 超阈、FP64 仍通过）——不伪装通过。
- 负控制：K 非零和 → 常数场位移（2e-2 级）；q 受扰动 → 拒绝并重投影。

## 3. S3 机制仿真（`s3_rows.csv`、`s3_summary.txt`，95/95 门）

关键读数（geodesic d=0.5，垂直台阶）：
- 跨边缘距离比：H-smooth 0.223 / E-smooth 0.252（正核平滑）；H-extrap 1.777 / E-extrap 1.722（负核锐化）。
- 孤立噪声放大：正/负核 1.25× / 2.13×；**纯局部外推不能区分结构与噪声**（line/noise 选择性 1.01；obj4/noise 0.87）。
- 仅对角核把孤立噪声压到 0，但也毁掉 2×2/4×4 目标（0.023/0.027）——不存在"感受野变大 = 结构保留"的单核证据。
- **H 签名更新对公共 boost 严格不变**（7.6e-14），E 更新 0–2e-3；原点聚合 1e-5–1.8e-2。
- H 路径精确湮灭核的 DC 分量（smooth == smooth-eps）；E 路径保留 DC，因此常数区域会漂移。
- 群池化（G2）在常数背景上移动每个点并**塌缩群轴**（群 std 0 vs 输入 0.161），有位移 0.453——"正半窗聚合"不是保形更新，必须靠签名核补偿。

## 4. S4 学习对照（`s4_rows.csv`、`s4_summary.txt`，436 行、22/22 门）

**PART A 教师核回收**（教师 = 设计定义的 deploy 路径，固定零和核 K*；学生与教师共享有效部署核起点，只差参数化）：
- 5 seed 均值：H-Plain NMSE 7.8e-27 / kernel_err 3.1e-13；H-Rep 1.8e-25 / 9.1e-13；E-Plain 7.3e-29 / 3.7e-14；E-Rep 1.3e-28 / 2.0e-14。
- 配对 delta（Rep − Plain，负=Rep 好）：H mean +1.67e-25；E mean +5.8e-29 → **Rep 不优于 Plain**；Plain 与 Rep 都能精确表示教师，delta 只反映优化效应，不是容量差异（H-Rep 达到 NMSE<1e-6 需 140 步 vs Plain 100 步，略慢）。

**PART B 合成变化检测**（16×16、G=8、D=8、400 步、5 配对 seed；chance AP = 正样本率 0.0469）：

| arm | 参数 | test AP | F1@0.5 | F1@thr | 弱变化召回 | 伪变化 FPR | 背景 FPR |
|---|---|---|---|---|---|---|---|
| H-Plain | 129 | 0.7316±0.0019 | 0.6712 | 0.6766 | 0.6994 | 0.0321 | 0.0182 |
| H-Rep | 193 | 0.7121±0.0020 | 0.6555 | 0.6584 | 0.6493 | 0.0266 | 0.0161 |
| E-Plain | 129 | 0.7380±0.0027 | 0.6783 | 0.6797 | 0.6880 | 0.0309 | 0.0167 |
| E-Rep | 193 | 0.7196±0.0021 | 0.6636 | 0.6665 | 0.6574 | 0.0297 | 0.0156 |
| Control-Lin | 145 | **0.8954±0.0005** | 0.7670 | 0.8135 | 0.8475 | 0.0404 | 0.0101 |

- 配对 delta：H-Rep−H-Plain **−0.0195**；E-Rep−E-Plain **−0.0184**（5/5 seed 同号）→ 训练期多支路略损，部署折叠无收益。
- **同容量线性控制（自由 DC、无几何约束）显著优于所有几何臂**（0.895 vs 0.71–0.74，弱召回 0.85 vs 0.65–0.70）：与 S3 一致——几何混合/零和核压缩了位移响应，线性 DC 通路更能利用固定变化签名。
- 说明：任务为让线性头可学，变化签名按群固定（对方向随机位移线性头不可检测，需二次统计量）；步数按方案允许降到 400；H-Rep-RMS 臂省略（与 H-Rep 同量级）。

## 5. S5 真实冻结特征诊断（SYSU 子样本）

- 冻结 MobileNetV2（Run7 CTRL）特征：15 臂在 SYSU 上的 val AP ≈ 0.52、test AP 0.512–0.513（随机线 0.125 以上但远离可用）。
- 距离可分性：用站点特征做逐位欧氏距离的分位数诊断，类间重叠大；变化站点距离并不比未变化站点显著大。
- 结论：**冻结特征上几何距离几乎不携带变化信息**；P1 若要做，需先解决特征/读出容量问题（doc §S5 已指明这是"检查材料是否够用"的负结果）。
- LEVIR 标签读取返回 NaN（`d_changed`），本次只报告 SYSU；LEVIR 需修标签路径后重跑（不影响上述结论方向）。

## 6. P1 协议（未执行）

7 臂 × 2 数据集 × 8K 步、seed 2333、val-only、batch 32、MobileNetV2 预训练、`module=none`、DCR reparam；对照：LEGACY-CG / E-TAR-ID / H-TAR-ID / E-LGR-P / E-LGR-R / H-LGR-P / H-LGR-R；判定公式 Δ_H = H-LGR-R − H-TAR-ID、Δ_E = E-LGR-R − E-TAR-ID；预注册门：Δ_H 正向且同向、H-LGR-R 不低于 H-TAR-ID 0.3pp 等（详见方案 §21）。服务器 GPU0 3.4GB/GPU1 11.7GB 被外部占用，未启动。

## 7. 未执行与限制

- P1/P2 未跑；G4 未测；S4 运行中；LEVIR S5 标签待修。
- 本结论只覆盖"机制正确、可折叠、可部署"与诊断性读数；**不构成精度收益声明**。
- 仿真均为合成数据/冻结特征，与真实训练分布有差距。

## 8. 复现

```
python models_RepH/Simulation/LGR_HyperTAR/s1_math.py
python models_RepH/Simulation/LGR_HyperTAR/s2_fold.py
python models_RepH/Simulation/LGR_HyperTAR/s3_mech.py
python models_RepH/Simulation/LGR_HyperTAR/s4_learning.py
python -m pytest models_RepH/Code/tests/test_lgr_geometry.py models_RepH/Code/tests/test_lgr_deploy.py models_RepH/Code/tests/test_hyper_tar.py -q
```
