# CASA-CD / CASA-MinorGoal / Run13：HRA 语义约束双曲局部差分重构方案

> 2026-11-30｜依据 GitHub main `66e17490852a05aa46f22fbee7ddeab0490f7087`、Run12R 已完成 SYSU 六份原始日志、Run12 CTRL 汇总、Run11 对照及 V6 修正版附录制定。本文是待实现、待验证的执行任务书，不代表 Run13 已启动或结构已经有效。

## 0. 先确定决策

**Run12R 在 SYSU 上未通过功能门。Run13 不应继续给原来的高分辨率直接差分支路增加双曲距离、邻居数量或网络层数。应该改变 HRA 的功能：从浅层差异直接修正预测，改为有语义条件的局部空间变化分解，在预测之前增强细尺度解码特征。**

- 推荐暂定名称：HRA-LSD（Hyperbolic Relational Analysis with Local Spatial Decomposition，双曲局部空间关系差分）。HRA 是工程沿用名，不再把它解释为旧版原型注意力。
- 保留 Run10/11 的共享 MobileNetV2 原生五级输出、竞争式 cg TAR、重参数化 DCR、128² FineRefine、单层 LN 的 DiffGuide；不恢复旧 HFEA 或原型检索，不同时换骨干、TAR、损失。
- HRA 从两张图各自的 128²、16ch 浅层特征提取局部关系，在共同切空间分解区域一致的变化和局部空间细节变化。保留所有空间位置，不压缩原型，不增加全局 QK。
- 使用 DCR 最细层语义特征选择性接纳细节，在 FineRefine 的 64ch 隐特征上写回，而非直接往 1ch 预测 logits 加浅层差分。
- 用完全匹配的欧氏版本检验双曲独立价值。Run13 是新的局部几何算子假设，不是证明 Run12R 双曲路线有效的补救实验；若没有明确增益，结束这条双曲精度探索。
- 当前 Run12R 的 LEVIR 尚未取得正式 TEST，建议完成原队列，至少保留已在运行的 CTRL 和完整 LEVIR 配对结果（小目标/边界假设尤其需要它）；不根据 SYSU TEST 停训或选择结构。本文不授权自动启动新训练、停止现有任务或占用 GPU1。执行前由用户明确批准。

---

## 1. Run12R 的真实训练结果与数据纠错

### 1.1 本轮实际完成状态

仓库 2026-11-30 10:00 状态：Run12R 新训的 SYSU POINT/E_REL/H_REL 六项完成；SYSU CTRL 两项只读复用 Run12；LEVIR 八项未完成。冻结汇总显示 LEVIR 两个 CTRL 已分别记录到 39294/40182、39072/40182 步，无正式 TEST 区块。不要把这两项的验证结果或进度当成最终测试成绩。

本次逐个读取 `docs/temporary/run12r_logs/{POINT,E_REL,H_REL}-{2334,2335}/train_log.txt` 最后一个完整 TEST 区块，并重算均值。CTRL 来自仓库已有汇总与阶段表，未取得两个 CTRL 的原始 train_log，后续需补原始日志、result.json、manifest。以下百分数均为变化类指标；差值为百分点（pp）。

### 1.2 SYSU 正式测试（仅描述，不用于结构选择）

| 臂 | Seed | Recall | Precision | OA | F1 | IoU | Kappa | best epoch | 训练峰值 MiB | fold 最大差 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CTRL (Run12) | 2334 | 78.50 | 86.59 | 92.06 | 82.3457 | 69.99 | 77.24 | 22 | 9804 | 3.576e-7 |
| CTRL (Run12) | 2335 | 79.79 | 86.17 | 92.21 | 82.8560 | 70.73 | 77.83 | 34 | 9806 | 5.364e-7 |
| POINT | 2334 | 77.9871 | 86.8519 | 92.0245 | 82.1811 | 69.7521 | 77.0628 | 8 | 9964 | 4.470e-7 |
| POINT | 2335 | 76.7828 | 87.0400 | 91.8286 | 81.5903 | 68.9051 | 76.3656 | 10 | 9964 | 4.768e-7 |
| E_REL | 2334 | 80.5703 | 84.6416 | 91.9702 | 82.5558 | 70.2936 | 77.3447 | 25 | 10590 | 4.172e-7 |
| E_REL | 2335 | 77.5325 | 86.8931 | 91.9435 | 81.9464 | 69.4145 | 76.7828 | 34 | 10588 | 2.384e-7 |
| H_REL | 2334 | 79.0557 | 85.0776 | 91.7907 | 81.9562 | 69.4286 | 76.6521 | 4 | 11061 | 2.384e-7 |
| H_REL | 2335 | 79.3173 | 85.7296 | 92.0088 | 82.3989 | 70.0664 | 77.2400 | 11 | 11063 | 2.980e-7 |

六个新训臂的二值折叠差异均为0。训练/部署登记参数 CTRL=2.072276/2.025667 M，POINT/E_REL/H_REL=2.073140/2.026531 M；当前登记部署参数仍含未执行的 guide 参数，报告时区分注册参数与有效推理参数。FLOPs 与实际推理延迟尚无训练后可信实测。

| 臂 | TEST F1 两 seed 均值 | 对 CTRL | Recall 均值 | Precision 均值 | 距 SYSU 84 目标 |
|---|---:|---:|---:|---:|---:|
| CTRL | 82.60085 | 0 | 79.145 | 86.380 | 1.39915 |
| POINT | 81.88570 | −0.71515 | 77.3850 | 86.9460 | 2.11430 |
| E_REL | 82.25110 | −0.34975 | 79.0514 | 85.7674 | 1.74890 |
| H_REL | **82.17755** | −0.42330 | 79.1865 | 85.4036 | 1.82245 |

**重要纠错：** `CASA-MinorGoal_Run12R_partial_results.md`、`PROTOCOL.md` §9、`.codex/STATE.md` 把 H_REL 的 TEST 均值写成 81.9562%，那是 seed2334 单个成绩；两 seed 均值应为 `(81.9562+82.3989)/2=82.17755%`。H_REL-2335 best epoch 为11，并非缺失。补齐全部峰值显存和 fold 最大差。精度纠错不改变下面的 val 裁决。本文没有修改原仓库，执行者需更新三处及 collector 输出。

### 1.3 预注册结构裁决（验证集）

| 臂 | Val F1 均值 | 对 CTRL Δ | 关键配对 Δ（2334/2335） | 裁决 |
|---|---:|---:|---|---|
| CTRL | 81.5757 | 0 | — | 基线 |
| POINT | 80.9563 | −0.6194 | 对 CTRL −0.646/−0.592 | 两 seed 下降，未过功能门 |
| E_REL | 81.5481 | −0.0276 | 对 POINT +0.897/+0.286 | 均值 +0.5918、两 seed 同正，通过关系项门；对 CTRL 打平 |
| H_REL | 81.4727 | −0.1030 | 对 E_REL −0.396/+0.245 | 均值 −0.0755、两 seed 反向，几何优势未成立 |

准确表述：八邻域项有相对 POINT 的验证增益，但不等于其单独超过 CTRL，也不意味着所有几何关系项都会有效。H_REL 与 E_REL 的差异没有达到预登记实用门。不能把两 seed 打平称为数学等价，更不能声称任何双曲操作都无效。

### 1.4 四库目标和证据边界

| 数据集 | 目标 F1 | 现有参考 | 缺口/状态 |
|---|---:|---|---|
| SYSU | 84 | Run12 CTRL 双 seed 82.6009 | 约1.40 pp；当前新增 HRA 尚不能缩小缺口 |
| LEVIR | 92 | Run11 CTRL 90.9736（两 seed）；Run12R 正在跑 | 历史差约1.03 pp，等待本轮正式值 |
| WHU | 95 | MinorGoal Run1 DIFF 94.35、Run2 DIFF_S2334 94.42（历史不同协议） | 不能从历史结果推断 Run13 |
| CDD | 98 | 当前 MinorGoal Run12R 无本库结果；历史 CASA Run7 约97.47（不同模型/协议） | 缺同协议 CTRL 和 Run13 最终评价 |

这些是项目目标而非已经核验的当前领域 SOTA。达到目标需同数据划分、前景 F1、固定阈值、无测试集选模，并和精度/复杂度相近的公开方法公平比较。不存在保证加一个模块就达到四库目标的依据。

---

## 2. 为什么 Run12R 仍然不行？

### 2.1 原因一：模块提取的是外观变化，不是任务定义的语义变化

当前 `HighResolutionRelationalResidual.evidence()` 对两个 128² stem 做共享 LN 和投影，得到 `|v|`、`log1p(d²)`、八方向距离变化；所有证据都是非负差异量。再经 PW、DW、PW 直接改变 128² 单通道预测。

浅层特征保留大量纹理、阴影、颜色和配准偏差。不同外观不一定意味着建筑、道路或地物发生变化；真实小目标也不一定具有最大的外观差异。LN 不能保证消除空间不均匀照明、阴影、局部错位。DW3×3 增加了局部感受野，但没有引入深层语义条件。最终的1ch残差无法充分利用 DCR 的类别相关通道去解释这些细节。

证据：POINT 对 CTRL 的验证 F1 两 seed 均下降，TEST Recall 均值从约79.15降至77.39，Precision 反而上升。这不是简单的“增加假阳性”：至少该配置更偏向漏检。H_REL 的 Recall 与 CTRL 接近但 Precision 低约0.98 pp，存在不同错误方向。必须用逐图 FP/FN 和小目标统计查清，而不是只假定某一种错误。

### 2.2 原因二：训练能拟合，但没有稳定泛化

六份原始日志（107 epochs、40125步）显示：

| 臂/seed | best epoch | 最优 val F1 | 末轮 val F1 | 最优 val loss→末轮 | γ RMS（best→last） | 残差 RMS（best→last） |
|---|---:|---:|---:|---|---|---|
| POINT/2334 | 8 | 80.8292 | 79.3390 | .981→1.485 | .190→.409 | .00903→.04519 |
| POINT/2335 | 10 | 81.0834 | 79.7499 | .938→1.412 | .193→.400 | .01159→.04610 |
| E_REL/2334 | 25 | 81.7267 | 78.9738 | .977→1.479 | .288→.392 | .02694→.04653 |
| E_REL/2335 | 34 | 81.3696 | 80.0444 | 1.052→1.409 | .290→.335 | .02852→.03873 |
| H_REL/2334 | 4 | 81.3309 | 79.3323 | .911→1.464 | .032→.413 | .00020→.05436 |
| H_REL/2335 | 11 | 81.6144 | 79.8552 | .938→1.428 | .164→.384 | .00957→.05493 |

训练总 loss 从约1.295–1.299降到0.121左右，验证 loss 却上升。此现象支持训练拟合与泛化差距的判断。H_REL/2334 最优 epoch 时回写 RMS 约2e-4，说明被选中的模型在该诊断批上的直接修正极小；晚期变大不代表有效。**不能仅凭 γ 或绝对 RMS 判定整个 HRA 失活、过拟合由 HRA 导致**：`evaluate()` 的 `collect_diag` 在首批之后关闭，日志不是全验证集统计；尚无基线同阶段曲线、相对 logit/特征 RMS、关闭分支反事实等。回写变化也可能和骨干共同适应有关。Run13 不先改优化器、步数或 loss 来掩盖结构问题。

### 2.3 原因三：高分辨率不是高语义分辨率

128² stem 比64²特征保留更多空间信息，但对 256²输入仍有2倍下采样，不能承诺恢复已经丢失的一像素目标。小目标问题同时包含“像素支持不足”“与背景难区分”“边界/内部不连续”。只把分支移到128²不解决后两者。已有 E_REL 对 POINT 的相对验证增益说明局部关系值得保留，但不是需要更多邻居或更复杂注意力的充分证据。

在最优 val epoch，1px 容差 boundary F1（POINT 两 seed 23.77/25.08%，E_REL 26.01/26.61%，H_REL 22.31/25.77%）。E_REL 对 POINT 的2px 边界 F1 约+2.03 pp（33.71→35.73），但这些是各自不同 best epoch 的日志，缺同轮 CTRL 的空间统计，也没有对象级小目标召回；不能声称真正改善了小目标或超越基线。Run13 必须补对象/边界诊断。

### 2.4 原因四：双曲几何以前一直缺少独立的空间功能

Run11 的全局检索三轴（池化/距离/V聚合）总体没有稳定超过 CTRL；修正版 V6 表明冻结 R_FULL 模型对上下文回写依赖较大，但这不等价于重训有增益。224→32 原型冻结曲线近乎平坦（极差≤0.14 pp），自适应 DP 改善约8–10%目标误差但无下游证据；confidence 先验确实失活。不能回到全局原型预算、半径语义或温度的旧路线。

Run12R 用真正的中点 Log+PT 代替欧氏差向量，数学上正确，但其输出仍然是直接差异；标量距离和向量模长满足 `||v||²=d²`，存在确定性冗余。相邻关系只比较距离长度，会丢失方向变化。小半径时双曲近似欧氏是待测解释，不是已经证实的失败根因。关键是让几何参与空间局部基准构建和共同坐标下的相对变化分解，而不只是替换距离函数。

---

## 3. 双曲算子如何用，哪些不该用？

| 算子 | 正确做法 | 在本任务中的作用 | Run13 决策 |
|---|---|---|---|
| 双曲局部池化 | 归一化正权 Lorentz 质心；stride=1，保留每个中心 | 构造每时相局部空间参考，不是全局压缩 | **采用** 3×3 固定均匀权重 |
| 双曲卷积 | 可用共享正权局部质心（流形值低通卷积）；任意有符号核需要合适的切空间映射，或专门的 Lorentz 层 | 低通表示邻域一致成分；有符号空间核提取边缘 | 首版固定局部质心 + 切空间DW3×3；可学习正权质心仅条件消融 |
| 双曲残差 | 在同一个切空间做 Log 差分、同锚点 PT；若需要流形输出，用 Exp 返回，或用合法正权质心融合 | 用局部低通参考提取高频细节；保留正负相对方向 | **采用**切空间细节残差；不直接加两个双曲点 |
| 双曲激活 | 可用 `Exp_m(activation(Log_m(x)))`，或空间坐标激活后重建时间分量；不能逐分量直接激活包含时间的点 | 深层流形网络中的非线性 | 首版不采用特殊激活；回到切空间后正常 SiLU |
| 双曲时间建模 | 共享投影、共享局部窗口、共同锚点，A/B 在同一切空间比较 | 两个时相的局部结构差异 | **采用**，无时序递归/SSM |
| 小目标与边缘 | stride=1 的局部参考保留细尺度位置，提取局部残差；语义选择后学习边界交互 | 小目标的局部异常、边界附近细节变化 | **采用**，不能保证像素级信息恢复 |

需要强调：本文的“高频”指局部空间残差，不是严格傅里叶频率分解或流形谱滤波；“质心”是可闭式计算的归一化 Minkowski 均值（Lorentz extrinsic/chordal centroid），不是严格最小化平方测地距离的 Fréchet mean。主方案不是完全双曲 CNN，只有质心、Log 和 PT 是流形几何，之后的卷积、激活与 TAR/DCR 均在实值特征空间完成。

---

## 4. Run13 推荐模型：HRA-LSD

### 4.1 位置、角色、数据流

```text
A/B : [B,3,256,256]
   │ shared MobileNetV2
   ├─ stem A/B [B,16,128,128] ── shared LN+PW ── HRA 局部几何分解
   │                                          ├─ 区域变化 L [B,8,128,128]
   │                                          └─ 局部细节 H [B,8,128,128]
   └─ 64/32/16/8 四级 A/B → cg TAR → DCR → d1 [B,64,64,64]
                                           │         │
                                  shared head 1ch   PW(64→16)→上采样
                                           │         │ S [B,16,128,128]
                                    FineRefine 原隐藏特征     │
                                       Ffine [B,64,128,128]   │
                                           │      HRA 语义条件局部细节融合
                                           └───── + γ·ΔF ←───┘
                                                    │
                              原 FineRefine out → 加 base 128² logits
                                                    │
                                    bilinear 256² → sigmoid → mask
```

TAR 与 DCR 仍决定主要变化语义，HRA 不直接从浅层决定变化标签。它在最终预测前补充局部空间关系，使主预测头能够联合解释浅层细节与深层语义。仅细尺度主预测接受 HRA；其他三个辅助输出完全不变。无需另外引入边缘 head、额外 loss 或新标签。对照 CTRL 的 FineRefine 原路径保持不变。

### 4.2 共享低维嵌入

从每个日期的 stem 取得 `F_A,F_B ∈ R^(B×16×128×128)`；不读融合后的 `T_s`。每位置 LayerNorm(16)，共享无偏置 PW 16→8，除以 sqrt(8)，得到空间坐标 `z_A,z_B`。这里选择 d=8 是为了控制128²运算与显存，不是证实的最优维度；所有 E/H/LOW 对照相同。保留既有标准化，以减少不必要变量；不重新引入半径强制分离或学习曲率。

曲率固定 −1；定义 Lorentz 点 `X=(sqrt(1+||z||²), z)`，采用正时间分量约定 `[X,Y]_L=t_X t_Y−x·y`（与当前 `lorentz_ops.py` 一致）。单位双曲面满足 `[X,X]_L=1`。记 `N(P)` 为将未来指向类时向量归一化为单位 Lorentz 点。

### 4.3 局部空间基准（双曲池化/低通）

每个位置 i 对同一 3×3 窗口 Ω_i，两个日期采用完全相同的非负权重 `w_δ=1/9`。replicate padding、stride=1，不改变 H/W。

```text
X_i = Lift(z_A[i]), Y_i = Lift(z_B[i])
C_A[i] = N(Σ_δ w_δ X[i+δ])
C_B[i] = N(Σ_δ w_δ Y[i+δ])
M[i]   = N((C_A[i]+C_B[i])/2)
```

C_A、C_B 分别为各时相的局部结构基准；M 是两个局部基准的共同中点，为后续比较提供共同切空间。所有位置保留，绝不按格压成少量 token。使用一个3×3窗口，不先叠加5×5、多尺度金字塔或8邻域距离特征。平均会稀释孤立小目标，因此必须保留第4.4节局部残差，不能只池化后做差。

实现使用 `F.avg_pool2d(F.pad(point_map,(1,1,1,1),mode='replicate'),3,stride=1)`，不用 unfold/B×HW×HW。可先池化时空分量再归一化，不在每通道独立构造无效流形点。欧氏对照直接平均空间坐标。

### 4.4 共同切空间中的区域变化与局部空间细节

对每个位置的 M，定义 Log 映射 `ℓ_M(P)`。在同一个切空间计算：

```text
U_L = Log_M(C_B) − Log_M(C_A)                          # 区域/低通变化
U_C = Log_M(Y_i) − Log_M(X_i)                          # 中心总变化
U_H = (Log_M(Y_i) − Log_M(C_B))
      − (Log_M(X_i) − Log_M(C_A))                      # 局部空间关系变化
    = U_C − U_L
L = PT_(M→O)(U_L).space
H = PT_(M→O)(U_H).space
```

共同参考是 M，不是分别对两个日期在不同切空间直接做差；平行移动到原点 O 后得到8维可比较坐标。线性性保证 `L+H=PT(U_C).space`（浮点误差除外），因此低通没有丢失的局部差异可以在 H 中保留。此分解不保证强响应就是语义变化，仍需深层语义约束。

解释：L 表示局部邻域整体的变化，适用于区域一致变化、填补内部；H 表示中心相对于各自空间参考的关系变化，更敏感于局部结构、边界、细纹理及小目标。小目标中心的差异被局部平均稀释时，H 仍可能显著；均匀区域变化时 H 接近零。不同日期具有完全相同的局部结构时，差分会抵消。局部错位与变化纹理仍可能产生 H，不能保证天然鲁棒。

**保留有符号关系计算直到分解结束**，然后再取 `|L|,|H|`，使二值变化证据对 A/B 交换对称。不要先取每个 Log 的绝对值再减，也不要把原 `log1p(d²)` 再拼进来（和向量模长重复）。不把 `|L|+|H|=|U_C|` 当恒等式。

严格匹配欧氏版本：`C_A=Avg(z_A), C_B=Avg(z_B)`，`L=C_B−C_A`，`H=(z_B−C_B)−(z_A−C_A)`。在欧氏空间共同锚点 Log 与 PT 简化为差向量和恒等。相同投影、窗口、输出通道、初始化、激活、融合与训练协议，仅几何分解不同。

### 4.5 语义条件的局部融合和特征回写

设 `D=d1` 是 DCR 的64ch、64²融合特征。先生成低开销语义条件 `S=Upsample(PW_64→16(D))`，先在64²做投影，后双线性上采样到128²。S 不使用 GT、不使用 test 校准、不用 sigmoid(base_logits) 作硬掩码，避免本来漏掉的小目标被永久抑制。

```text
R = concat(abs(L), abs(H))                   # 16ch (LOW臂将H的8列置0)
h = SiLU(PW_16→16(R))                        # 16ch
h = h + SiLU(DW3×3(h))                       # 有符号可学习空间混合，保留局部支路
G = 0.25 + 0.75 * sigmoid(PW_32→16([S,h]))   # 每位置每通道的语义条件，范围(0.25,1)
ΔF = PW_16→64(G * h)                        # 64ch，无偏置
Ffine_new = Ffine + γ * ΔF                   # 64ch，γ逐通道零初始化
L128_new = base128 + FineRefine.out(Ffine_new)
```

- G 是可学习语义条件系数而不是已经校准的可靠性概率。设置非零下限，是为了保留主网络尚未发现的小目标的细节信号；不能保证抑制所有伪变化。`gate` 权重/偏置置零，初始 G=0.625。S、h 使用正常初始化；不对 gate 额外加监督。保持训练梯度可通过 S 回到 DCR，不另行 detach。
- h 的有符号 DW3×3 可以学习空间方向与边界连续性；它在原点切空间读出后的实值特征上执行，不是完全流形卷积。使用 replicate padding、stride=1、无 BN；`mix/local/out/sem` 均无偏置，gate 有偏置。A=B 时 HRA 证据严格零，h=0、ΔF=0，即使语义门非零也不会由该分支凭空制造变化；整网本身并非严格对称或零输出，TAR 有时相有序拼接。
- FineRefine 原结构：`fuse→BN→SiLU→DW→BN→SiLU→out`，原 `out` 权重和偏置零初始化。把 HRA 插在第二个 SiLU 后、原 out 前；base128 是原 d1 head 上采样。保持 CTRL 的原始加法逻辑。不要再次把 HRA 作为1ch独立预测或覆盖 base logits。
- 现有 FineRefine out 初始零且 γ 初始零，第一步 HRA 的 γ 可能无梯度，这是正常的；主通路非零隐藏特征使原 out 首先学习，随后 γ 打开，再使 HRA 投影和 gate 获得任务梯度。不得人为把两个分支都额外零初始化，也不应使用手动开 γ 的测试代替真实训练路径验证。若实际连续几步梯度一直为零，排查或改为小非零 γ 并做同协议对照，不能训练途中改。

### 4.6 参数与部署预算

| 层 | 参数 |
|---|---:|
| LayerNorm(16) | 32 |
| 共享 stem PW 16→8 | 128 |
| 证据 mix PW 16→16 | 256 |
| DW3×3,16ch | 144 |
| DCR 语义投影 PW 64→16 | 1024 |
| 语义 gate PW 32→16（含bias） | 528 |
| 输出 PW 16→64 | 1024 |
| γ 64 | 64 |
| 合计 | **3200** |

以原 CTRL 登记部署参数2,025,667计算，预计约2,028,867个参数（2.029M，尚未实测），训练约2,075,476。若导出实际移除193参数的 DiffGuide，则另报实际注册参数与有效推理参数；不能直接混用。PW/DW 的 MAC 理论增量约40.11M/双时相输入对（按256²、两次stem投影、语义投影在64²计，包含 mix/local/gate/out，不含几何、池化、上采样与逐元素运算；精确以实现复算）。Lorentz 版额外 `sqrt/log1p/除法` 和128²张量峰值必须实测。不是因为只增加3200参数就一定更快。

---

## 5. 几何运算实现规范（直接供 Codex 使用）

### 5.1 数学与数值稳定性

对任意同位置的两个 Lorentz 点 M,P（正时间分量），`c=[M,P]_L≥1`，`xi=c−1`，`d²=acosh(1+xi)²`。使用稳定的局部差式：

```text
δz = p_space − m_space
δt = (δz·(p_space+m_space)) / (t_P+t_M)
xi = max(0.5*(||δz||²−δt²),0)
Log_M(P) = a(xi) * ((P−M) − xi*M)
a(xi) = acosh(1+xi) / sqrt(xi*(xi+2))
a(xi≈0) = 1 − xi/3 + 2*xi²/15
PT_(M→O)(u).space = u_space − u_time*m_space/(1+t_M)
```

使用现有 `acosh1p_squared()`，计算 a 的 regular 分支时先 `safe=xi.clamp_min(1e-3)`，避免 `torch.where` 未选分支的0/0破坏梯度。近零用解析式。不显式对非零平方距离取裸 `sqrt(d²)` 再除以接近0的量；不对全部点设一个随意半径裁剪阈值。几何保持 FP32、测试 FP64 参考，AMP 启用时明确关闭相关 autocast（本轮训练 AMP=False）。监测负 xi 在 clamp 前的频率和相对尺度，以及质心归一化；严重异常直接报错，不靠 clamp 隐藏。`xi` 公式适用于单位 Lorentz 点。

### 5.2 PyTorch 骨架（建议新增 `models/model/layers/hra_lsd.py`）

以下是运算骨架，不是已合入可运行的整网补丁。使用 NCHW，time 和 space 沿通道拼接。保持原 `lorentz_ops.py` 已有函数不变，新方法独立新增。`torch`、`torch.nn`、`torch.nn.functional as F` 和 `math` 需导入。

```python
# lorentz_ops.py: new NCHW helpers, retain existing last-dim lift()
def lift_map(z):
    return torch.cat(((1 + z.square().sum(1, keepdim=True)).sqrt(), z), 1)


def centroid_map(p):
    # p is the normalized-weight average of valid future unit points.
    # In exact arithmetic norm2 >= 1; clamp absorbs only small roundoff.
    n2 = p[:, :1].square() - p[:, 1:].square().sum(1, keepdim=True)
    return lift_map(p[:, 1:] / n2.clamp_min(1).sqrt())


def log_map(m, p):
    dz = p[:, 1:] - m[:, 1:]
    dt = (dz * (p[:, 1:] + m[:, 1:])).sum(1, keepdim=True) / (p[:, :1] + m[:, :1])
    xi = (0.5 * (dz.square().sum(1, keepdim=True) - dt.square())).clamp_min(0)
    safe = xi.clamp_min(1e-3)
    regular = (acosh1p_squared(safe) / (safe * (safe + 2))).sqrt()
    a = torch.where(xi < 1e-3, 1 - xi/3 + 2*xi.square()/15, regular)
    return a * (torch.cat((dt, dz), 1) - xi * m)


def pt_origin_space(m, u):
    return u[:, 1:] - u[:, :1] * m[:, 1:] / (1 + m[:, :1])


def avg3(x):
    return F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode='replicate'), 3, 1)


def spatial_change_split(a, b, geometry):
    # a,b: shared projected z, shape B,d,H,W. math in float32 during training.
    if geometry == 'euclidean':
        low = avg3(b) - avg3(a)
        return low, (b - a) - low
    if geometry != 'lorentz':
        raise ValueError(geometry)
    x, y = lift_map(a), lift_map(b)
    ca, cb = centroid_map(avg3(x)), centroid_map(avg3(y))
    m = centroid_map((ca + cb) * 0.5)
    ul = log_map(m, cb) - log_map(m, ca)
    uc = log_map(m, y) - log_map(m, x)
    low = pt_origin_space(m, ul)
    high = pt_origin_space(m, uc - ul)
    return low, high
```

关于 `centroid_map()`：该 clamp_min(1) 只允许用于归一化非负权重的凸平均，不能直接用在未归一化的任意带符号核和上。FP64 参考测试应检查大幅度时的 Minkowski cancellation；真实训练若出现明显 `n2<1` 或非有限值，应报告并根据实际半径改用可靠精度路径，不默认重新引入任意 clip。

```python
class HRALocalDecomposition(nn.Module):
    def __init__(self, geometry='euclidean', detail=True, d=8):
        super().__init__()
        self.geometry, self.detail, self.d = geometry, detail, d
        self.norm = nn.LayerNorm(16)
        self.project = nn.Conv2d(16, d, 1, bias=False)
        self.mix = nn.Conv2d(2*d, 16, 1, bias=False)
        self.local = nn.Conv2d(16, 16, 3, padding=1, groups=16,
                               padding_mode='replicate', bias=False)
        self.semantic = nn.Conv2d(64, 16, 1, bias=False)
        self.gate = nn.Conv2d(32, 16, 1, bias=True)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)
        self.out = nn.Conv2d(16, 64, 1, bias=False)
        self.gamma = nn.Parameter(torch.zeros(64))
        self.collect_diag = False

    def embed(self, x):
        x = self.norm(x.movedim(1, -1)).movedim(-1, 1).contiguous()
        return self.project(x) / math.sqrt(self.d)

    def forward(self, fa, fb, d1, fine_hidden):
        assert fa.shape == fb.shape
        assert fa.shape[-2:] == fine_hidden.shape[-2:]
        a, b = self.embed(fa), self.embed(fb)
        with torch.autocast(device_type=a.device.type, enabled=False):
            # training FP32; preserve double in explicit FP64 unit tests
            dtype = torch.float64 if a.dtype == torch.float64 else torch.float32
            low, high = spatial_change_split(a.to(dtype), b.to(dtype), self.geometry)
        if not self.detail:
            high = torch.zeros_like(high)
        r = torch.cat((low.abs(), high.abs()), 1).to(self.mix.weight.dtype)
        h = F.silu(self.mix(r))
        h = h + F.silu(self.local(h))
        s = F.interpolate(self.semantic(d1), size=h.shape[-2:], mode='bilinear', align_corners=False)
        g = 0.25 + 0.75 * torch.sigmoid(self.gate(torch.cat((s,h), 1)))
        delta = self.out(g*h)
        update = self.gamma[None,:,None,None] * delta
        # optional sampled detached diagnostics, no CPU sync during ordinary forward
        return fine_hidden + update.to(fine_hidden.dtype)
```

`E_LOW` 首次对照允许先计算 high 再置零以方便共享代码，但不作为最低成本实现的效率结论。正式 benchmark 可省略与主输出无关的 high 计算，需保证输出完全相同。不得把 `detail=False` 理解为不做任何空间混合；它仍含相同 PW/DW 和语义条件，只取消局部空间细节项。

### 5.3 已进行的独立数学自检

本次在本地 NumPy float64，512组随机9邻域、8维空间向量（随机标准差0.5）上验证以上共同锚点公式：Log 稳定式对直接内积/Log 参考最大差8.47e−16；切向约束误差9.44e−16；PT 范数误差6.66e−16；A/B 反号和 A=A 零差均为0；L+H 重构误差2.22e−16；质心流形约束误差4.44e−16。单个中心变化 z=0.7 的示例，L≈0.0761、H≈0.5766、总切向变化≈0.6527；邻域均匀变化时 H=0。该结果仅验证闭式几何与分解性质，不是对训练效果、FP32梯度、CUDA效率或遥感语义的验证。不要重开大规模仿真。

---

## 6. 代码落地计划

| 文件 | 改动 |
|---|---|
| `models/model/layers/lorentz_ops.py` | 新增 NCHW 流形质心、Log、PT 辅助函数；保留历史函数不变，注明符号和坐标约定 |
| `models/model/layers/hra_lsd.py`（新） | 实现局部低通/细节分解及语义条件回写；复用 `DiffGuide`；严格约束欧氏/双曲与 detail 选项 |
| `models/model/casa_net.py` | 新 module `lsd`，保留 `rel` 历史实现；FineRefine 提供 `features(logits,stem)` 和原 `out`，统一 `_primary` 处理 HRA，forward/predict 共用；保留 CTRL 不变 |
| `models/train_CASA.py` | 新 CLI、manifest、context_values、evaluate_auxiliary、resume 约束；`context.` 优化器分组保持；避免重复 Run12 键缺失失败 |
| `models/test_hra_lsd.py`（新） | 第7节数值、空间、对称、梯度、回写、部署等测试 |
| `train_scripts/CASA-MinorGoal/Run13/` | 新 config/prepare/validate/pipeline/run_one/compare/benchmark/collector，协议独立；不使用已存在的 `CASA-Pyramid/Run13` 路径 |
| `docs/`、`.codex/STATE.md`、README | 补 Run12R 数值纠错与 Run13 协议、参考资料、队列状态及正式结果 |

`FineRefine.forward` 可保持原 API，内部复用 `features()`；新 `_primary` 仅 `lsd` 分支显式生成 fine_hidden、调用 `context.refine(stem_a,stem_b,d1,fine_hidden)`，再按原逻辑 `base128+fine.out(...)`。`detail_head=False`、`edge_weight=0`。其他历史 module 不受影响；不要把旧 `rel` 改成新模型，导致 Run12R 权重无法解释。`DiffGuide` 仍只用于训练和显式辅助评价；不在 predict 路径运行。保持语义条件投影与 HRA 都注册在 `context.`，不用无关的 optimizer 特殊配置。

若 `FineRefine.switch_to_deploy()` 继续保留 BN（当前有训练后折叠精度风险），不要强行折叠；TAR/DCR 按原策略折叠，HRA 保留推理图。`verify_deployment` 使用原 strict FP32，记录四级最大差及首级二值差，不把 HRA 的动态几何与门控折成单卷积。

### 6.1 同时修正遗留统计问题（不会改变模型预测）

1. `Run12R/compare.py`：当前 `_lookup()` 对所有臂、所有库都可回退旧 Run12；限制旧来源仅 `REFERENCE` 指定的两个 SYSU CTRL，验证完整 TEST/val、manifest、seed、split 和来源路径。不能让旧 POINT 与新 POINT 混合。`read_validation()` 必须拒绝非 val、非0.5、未完成或协议不匹配记录；允许参考轮次仅在明确等价确认后读取。
2. 添加最终候选对 CTRL 的直接门限与跨库退化检查，不仅逐级相邻门限。未完成 seed 不计算裁决；逐 seed、均值和差值清楚记录。补第三 seed 时匹配候选与全部涉及的参考组，不只补最好的模型。
3. `comparison_test.json` 目前写的是 val payload；改成真实 TEST 逐 seed 结果及真实完成数、R/P/OA/F1/IoU/Kappa/Params；当前 metrics 使用 `recall`/`precision` 小写（以实际 result keys 核实），不要读错 key 或将 val 指标作为 test。正式指标取最后完整 TEST 区块。报告自动生成，不手抄。
4. 本地 collector 显式提供已经下载的本地 Run12/Run12R 参考目录，不默认服务器绝对路径。分别保存历史结果，不覆盖。
5. `validate.py` 现有 Run12R CTRL 复用仅有参数预算证明，仍需旧冻结源码、同权重、相同输入和损失的 train/eval 主输出、guide 输出、梯度等价检查。Run13 也适用；不能只靠 gamma=0 或随机参数数目。
6. 日志诊断默认关闭；当前 epoch 只记录首批。Run13 将其明确标记 `sampled_batch`，完整诊断用独立的 val 评估采样/聚合，避免每步 GPU 同步。新几何只在真正使用的情况下记录，欧氏臂不伪造双曲半径。
7. 当前 Run12R 的文档称 `context_seed=2333`，但六份 `[CONFIG]` 实际 `context_seed=seed`（2334/2335），实际训练协议字符串为 `casa_pyramid_40k_testselect_heads_detail_v12r3`，调度协议 `casa_minor_run12r_highres_rel_v1`。更新文档区分两种协议名称。Run13 以实际配对协议为准，不能无说明换种子。
8. 若要修 Run12R 已活动目录的 collector，先在独立工作区修改，只修输出/文档；绝不原地更改运行中的模型代码。Run13 新代码与冻结 runtime 单独归档。

---

## 7. 预检：只做影响本轮判断的必要检查

### 7.1 几何与空间

- 随机、相同、近相同、常量、单点变化、条形目标、边界、非方形、1×1 输入。分别 E/H 检查有限性、形状、符号交换；A=B 时分支残差零（γ打开也成立）。
- FP64 直接 Log/标准 PT 参考对照；校验单位流形约束、切向约束、PT 等距、L+H 重构；近原点 H≈E；同一邻域均匀变化 H≈0，孤立变化 H非零。注意这是局部几何单元测试，不是任务性能证据。
- FP32/FP64 随机值、极小 xi、典型真实 stem 半径下梯度有限；gradcheck 在避开 abs 非可微点和 clamp 拐点的输入上进行；同时专测相同输入零差时无 NaN。检查 clamp 前 xi/n2 和各分支 norm，不用 FP64 通过代替 FP32 检查。
- 3×3 replicate 不环绕；输出位置不改变；语义上采样使用 `align_corners=False`，避免错位。对均匀输入、矩形、小块分别测，不能用 LN 后全部零的测试数据。
- E_LOW 的 high 输入确实全零且 mix 对应8列任务梯度为0；E_FULL/H_FULL 同参数名、形状、数值初值和共享 guide；实际有效 H/E 证据差异非零，不能只证明两个随机初始化不同。

### 7.2 训练与部署

- CTRL 和所有新臂初始主输出、辅助输出及 guide 一致（同 seed，γ=0）；单独检查旧 CTRL 等价性。真实 loss 连续5–20步，无手动打开 γ，验证 out→γ→投影/卷积/gate/语义投影的梯度逐步进入。若为0或非有限，定位原因，不启动正式队列。
- 真数据短训使用 train（每臂相同样本，先32 batch，必要时1个 epoch），只观察 loss、grad、半径和分支实际输出，不从短训权重续训，不根据 test 选择。短训后重新从 ImageNet 初始化。
- 真实 val 抽样至少包含无变化、少量变化、大变化、复杂边界，每类固定名单。以当前数据和标注确定，不从 test 选样。诊断小目标/背景误报的实际证据：对 L/H 的 RMS、类间分布、每阶段半径与 H/E 证据差异、gate 分布、ΔF/Ffine 相对 RMS、实际 Δlogit 及前后概率翻转。不单凭 γ 或半径解释模块贡献。
- 对同一权重用 γ=0 或屏蔽 low/high 作冻结反事实，仅诊断已训模型依赖性；不能代替独立重训。先在训练/验证真实数据做受控亮度变化、±1像素错位（仅诊断非数据增广改变）观察伪变化。记录同一场景/同一图像，不断言模型天然不变。
- 折叠：同一模型 `eval()`，关闭 TF32，四级输出最大差、首级 >0.5 二值差；首级 max≤2e−4，要求二值差0，异常追踪精度。新臂也测 `predict()` 对 `forward()[0]`。
- 测 GPU0 batch32 的实测峰值 allocated、reserved 与调度显存余量，128² 版本不可沿用 Run12R reservation。并发只在授权 GPU 和实际余量允许时启用；必要时单槽，不改变 batch size 来制造不公平对照。

---

## 8. Run13 正式实验矩阵与停止规则

### 8.1 核心矩阵（只做4臂，不开启新的全局几何仿真）

| 臂 | 局部低通变化 L | 局部细节 H | 语义条件/回写 | 用途 |
|---|---|---|---|---|
| CTRL | 无 | 无 | 原 FineRefine | 基线 |
| E_LOW | 欧氏局部平均/差 | 8列置零 | 相同新支路 | 检查区域变化支路是否单独有效 |
| E_FULL | 欧氏 | 欧氏共同基准残差 | 相同新支路 | 检查局部细节是否带来独立增益 |
| H_FULL | Lorentz 质心/共同 Log+PT | Lorentz 共同 Log+PT 残差 | 相同新支路 | 检查局部几何组合是否值得保留 |

E_LOW/E_FULL/H_FULL 参数匹配；H_FULL−E_FULL 比较的是局部池化+切空间分解整体几何轴，不能拆成独立的池化与 Log/PT 贡献。POINT 已在 Run12R 证明该具体无语义直连配置有害，不再作为新核心臂。首轮不加可学习曲率、原型、全局检索、额外边缘监督、特殊激活。

两库（SYSU、LEVIR）×两 seed（2334/2335）×4臂=16个逻辑任务。SYSU 旧 Run12 两个 CTRL、LEVIR Run12R 两个 CTRL 若已有完整正式结果且旧冻结源码/manifest/数据/随机性/训练计算图严格等价，可只读引用；则12个新任务；只有 SYSU 等价则14个；不等价则16个。任何 CTRL 缺失均补训，不用 Run11 替代。Run12R 还在运行时不要启动重叠队列，待其自然结束或用户明确授权停训后再安排。

### 8.2 固定训练协议

- `CASA-MinorGoal/Run13`，调度协议建议 `casa_minor_run13_lsd_v1`，训练入口 manifest 记录实际新协议与继承配置。输入256²，RGB A/B，label gray≥128，pred prob>0.5。batch32、num_workers=1（与实际 Run12R 一致时）、40k目标上取整完整 epoch；SYSU40125、LEVIR40182，WHU40145、CDD40248 以本轮实际 dataloader 核实。
- 共享 MobileNetV2 预训练 `pretrained_weight/mobilenet_v2-b0353104.pth`，各臂从同样预训练与配对随机初始化开始。seed2334/2335，`context_seed=seed` 以实际 Run12R 日志为准；数据增广/独立 loader generator 与前轮相同。
- Adam lr5e−4、betas(.9,.99)、eps1e−8、poly0.9、200全局 step warmup（当前实现 `step<200`，不同于历史 Run7）；encoder/body coupled wd1e−4，context Conv/Linear weights decoupled wd1e−4，其他 context 参数0。保持实际训练代码现行行为。四级 BCE+Dice 权重 1/.5/.25/.125；DiffGuide BCE0.1；retrieval/edge/detail loss额外项0。不要通过改 loss 调高 F1。
- val F1@0.5 选 best（同分更新）。为避免结构迭代使用测试结果，探索性 Run13 优先只在 val 作结构裁决，冻结所有选择后统一评价 test；若为了项目日志沿用每臂训练结束 TEST，则只能作为事后描述，不用于下一轮决策；继续使用相同公开 test 已非独立盲测。可把 test 延迟到统一 final_eval，但保证每个完成臂生成完整规范 TEST 区块、指标表可识别。
- GPU0 优先；GPU1 不干扰外部任务。读取实时 status、进程、显存。现有 pipeline 管理单轮唯一队列。冻结源码/配置、保留原始日志/权重；仅用户授权后启动。新失败保留，不无授权重启。

### 8.3 预先写死的裁决（val，不看 TEST）

使用历史工程噪声0.39 pp作为参考，不当成独立统计检验。每个库分别对两个 seed 配对求差，不用 pooled 跨 seed 混淆矩阵替代均值。

| 问题 | 主库 SYSU 工程门 | LEVIR 保护门 |
|---|---|---|
| 区域项 E_LOW−CTRL | +0.59、两 seed 同正 | 记录方向 |
| 局部细节 E_FULL−E_LOW | +0.36、两 seed 同正 | 记录方向与小目标/边界 |
| 双曲 H_FULL−E_FULL | +0.36、两 seed 同正 | 均值不低于−0.36，无明显小目标/边界退化 |
| 最终候选−CTRL | +0.59、两 seed 同正 | 均值不低于−0.36，并记录两 seed |

LEVIR 是小目标/建筑边界的重要验证库；若总体保护门通过但对象召回明显下降，不将该方案称为小目标改进。另设机制判据：val 小目标对象召回与 boundary F1@2px 相对同 seed CTRL 至少有稳定同向提升，且同时报告背景 FP。小目标/边界预登记实用门可设+1.0 pp（需在训练前确定，不根据结果下调）；两库分别报告，不用平均掩盖退化。不能因为只有边界提升就称为四库 F1 创新。

- 若 H_FULL 相对 E_FULL 达几何门且相对 CTRL 达功能门：进入确认性实验。只有这时才考虑 `H_POOL_E_LOG`（Lorentz 质心、输出空间坐标后欧氏分解）与 `E_POOL_H_LOG`（先欧氏平均、再 lift 质心进行共同 Log/PT），分别拆分几何来源；两个混合对照需在共同 chart 上严格定义，不能把不同切空间向量直接相减。
- 若 E_FULL 超过 CTRL 但 H_FULL 与 E_FULL 打平：采用欧氏方案，不再以双曲精度为贡献。若仍想保留双曲只能有明确额外收益（鲁棒性/效率等）和公平证据，不能凭理论包装。
- 若 E_FULL 与 H_FULL 都没有过功能门：不继续盲试几何、增加邻域或重回原型检索。定位小目标是否已在 stem 丢失、主干语义 FP/FN、错位问题；下一步应考虑骨干/细尺度语义融合或配准，而非无穷迭代 HRA。
- 临界、seed 反向或置信区间难以解释时，按预注册只补一次2336，补齐对应 CTRL、E_LOW/E_FULL/H_FULL 中涉及组；对三 seed 全部报告，不丢坏 seed。未过门不继续补 seed 找优势。
- 仅在 E_FULL/H_FULL 过功能门后追加单轴 `E_NO_SEM`（同结构，G恒为1，不执行语义门；参数登记与有效参数分开）验证语义条件的独立作用；可用胜出的几何对应 NO_SEM 臂，必须匹配同 seed。首轮不能凭借功能叙述就说语义门已证实有效。

### 8.4 四库最终验证

在 SYSU/LEVIR val 选定且预注册门通过后，冻结架构和超参；对 WHU、CDD 同协议从 ImageNet 重新训练 CTRL/胜出方案（两 seed 起步，关键结果建议第三 seed）；仅在冻结方案后评价 test。四库分别报告 Recall/Precision/OA/F1/IoU/Kappa、对象/边界统计、参数/算力/延迟/显存。历史其它协议只能作为参考，不用作等价对照。

---

## 9. 小目标与边界评价：这是 Run13 的必要证据

不能只看整图 F1。设计与评价要对齐“检测是否找到小目标”和“边界是否准确”两类问题。

1. 在原始256² mask 上，以8连通 GT 组件定义对象，面积分档 `1–16、17–64、65–256、>256 pixels`，另报 bbox 短边≤4像素的细小/细长组件；小目标阈值在所有臂跑前冻结，并报告各档对象/像素数。连通组件仅是二值mask中的区域代理，不能当成实例级建筑标注；跨切片边界目标单列。小目标对象召回建议 GT 组件被预测覆盖≥50% 记为检出，同时报告≥10%（发现性）与组件像素召回。为了避免一大片预测覆盖多个目标而虚高，伴随按组件与预测连通区域的一对一匹配 IoU≥0.25（或预登记0.5）及背景 FP。无 GT 对象的图不产生对象召回分母。全部固定阈值0.5，不在 val/test 调 mask。
2. 保持现有 `SpatialMetrics` 的形态学梯度、replicate padding、0/1/2/3 px Chebyshev 容差 BF1、边界带外 interior F1；加 GT 小对象边界单独评价。注明单位为输入像素，不能把不同容差的 F1 直接比较。
3. 计算真实 FP、FN 与空变化样本 FP 比例；识别误检是否沿稳定纹理/阴影/偏移出现。固定 val 图像与配对样本，显示 CTRL、E_LOW、E_FULL、H_FULL 同图预测及区域证据，不从 test 筛选好看的图。
4. Bootstrap 只对完整匹配的图像或原始场景分组（若场景 id 可恢复）重采样，同一个索引用于两臂；重算全局混淆矩阵 F1；独立报告 seed 差异，不用图像级置信区间假装覆盖训练随机性。小对象统计建议按图/场景成簇重采样。
5. 全图 F1 上升但小目标召回下降：不接受“小目标贡献”主张；边界提升而背景 FP 大增：不是可靠增强；低/高通图漂亮但任务指标无收益：停止机制宣传。

---

## 10. 后续可选算子，只在主方案通过后使用

### 10.1 真正的局部 Lorentz 质心卷积

如果固定3×3平均保真度不足但 H/E 有优势，考虑共享的正权 `w=softmax(θ_9)`，同样 stride=1、同权用于两日期；用 depthwise/分组权或整体共享9个标量前先做最简版。欧氏匹配使用相同权重。初始化 θ=0等于均匀池化。它是非负流形聚合核，不能表示任意带负权高通；细节仍由切空间差分提供。观察权重是否塌缩到中心（若接近单位核则 H→0）、是否降低对象召回。不得无依据把池化半径不断扩大或跨尺度混配。

### 10.2 若要完整双曲卷积/残差/激活

HCNN（ICLR 2024）使用 Lorentz 模型推广卷积、BN 等基本组件，提供合法的流形层设计；LResNet（KDD 2025）给出基于加权 Lorentz 质心的残差融合。它们支持算子可定义，并不证明适合本项目细粒度二值变化。若直接把多个 Lorentz 点拼接、任意有符号卷积后声称仍在双曲面上，通常不成立。要使用专门 Lorentz 层需明确 patch 拼接映射、time reconstruction、等价欧氏层、计算预算。切空间卷积 `Exp_M(Σ_k W_k Log_M(P_k))` 合法但逐中心每邻居 Log/Exp 成本高，且需统一锚点；在本轮不实现。用逐分量普通 ReLU/SiLU 作用于 time+space 后不重建，通常破坏约束；仅在真正需要流形值输出时使用合法激活。当前主网络是欧氏 DCR，强行 Exp 再 Log 回去没有明确任务价值。

### 10.3 小目标极限与纹理增强

若对象面积≤16px 的多数 GT 在128² stem 已无可分信号，则局部几何无法恢复它们。先在训练/验证集测下采样前后对象覆盖率与特征判别；有证据才考虑早期 256² 极窄共享空间分支或浅层 stride 调整，需同底座公平对照和 GPU 实测。这是未来独立改动，不加入 Run13。若低/高通分解通过但边界不足，可检验方向差分（水平/垂直的切向差）或语义引导的局部正权核；先做最小一轴，不追加波频、多尺度原型和额外 loss。

---

## 11. 效率与交付要求

- Run12R 的 POINT/E/H 训练峰值分别约9964/10589/11062 MiB，H 比 E 多约473 MiB；E 与 H 的两 seed平均训练总时长约11440/11571秒（同卡并发，有环境噪声），不能代替独立部署 latency。Run13 128² 点图/切向张量可能更贵，实测后安排槽位。
- 部署 benchmark 用已训练 checkpoint、严格折叠、`model.eval().predict`、同输入256² batch1 FP32、同一物理 RTX5090 空闲卡、相同 TF32 设置，预热≥100，重复≥300，GPU同步，报告 p50/p95、FPS（1/p50仅单流单批定义）、峰值显存、统计范围。额外 batch32 吞吐可另报。不用随机初始化 benchmark 代替训练后真实测量。FLOPs/ MAC 明确是否计双曲逐元素函数，列出未计项目并辅以 profiler。记录注册参数与实际执行参数（guide 不运行），不宣称每个分支可被卷积重参数化。
- 先读 `.codex/SERVER.md`、用户授权与实际 `.codex/status.py`/`.codex/ssh.py`；只从已有凭据配置连接，不输出凭据。服务器 `/home/yqwang/projects/CASA-CD`，环境 `casacd`，数据 `/share_datasets/CD`，日志 `/home/yqwang/outputs/CASA-CD/CASA-MinorGoal/Run13/`，权重 `/share_datasets/yqwang/checkpoints/CASA-CD/CASA-MinorGoal/Run13/`；实际配置以服务器文档和当轮 scripts 为准。不要用 `CASA-Pyramid/Run13` 历史路径。
- 归档源码、manifest、实际 runtime、结果和异常；指标表按最后完整 TEST 区块收集，历史行不覆盖。Git 提交源码/文档/指标表及规定快照，不提交数据、权重、outputs 或凭据。无需添加新的哈希框架。

### 11.1 执行清单

- [ ] Run12R LEVIR 完成（或用户明确授权停止），逐轮保留已完成结果，核对 H_REL 均值、best epoch、训练峰值及实际 context_seed。
- [ ] 旧 CTRL 原始日志、manifest、固定数据流、同权重输出/梯度等价性核查，确定复用数量。
- [ ] 实现 HRA-LSD 与欧氏匹配，保留 `rel`、原 TAR、DCR、FineRefine 控制路径；修复 collector/compare/manifest。
- [ ] 执行必要单测、真实样本自然梯度短训、折叠与显存预检；不使用短训权重。
- [ ] 固定协议、评价分档及预登记门限，经用户批准正式启动；先 SYSU 后 LEVIR，严格配对 seed。
- [ ] 仅根据 val 门限裁决；复核小目标、边界、背景 FP 和几何实际贡献；必要时仅补一次完整配对第三 seed。
- [ ] 若功能/几何门通过，再开展必要单轴消融和四库最终验证；若失败按停止规则，不再任意叠加双曲算子。

---

## 12. 证据来源与文献（核实范围）

### 12.1 项目直接证据

下列均固定在本次读取的 GitHub 版本：

- [最新提交](https://github.com/YuqiWang-code/CASA-CD/commit/66e17490852a05aa46f22fbee7ddeab0490f7087)
- [Run12R 阶段结果](https://github.com/YuqiWang-code/CASA-CD/blob/66e17490852a05aa46f22fbee7ddeab0490f7087/docs/temporary/CASA-MinorGoal_Run12R_partial_results.md)
- [SYSU 六份原始日志目录](https://github.com/YuqiWang-code/CASA-CD/tree/66e17490852a05aa46f22fbee7ddeab0490f7087/docs/temporary/run12r_logs)
- [Run12R 源码与指标汇总](https://github.com/YuqiWang-code/CASA-CD/blob/66e17490852a05aa46f22fbee7ddeab0490f7087/docs/temporary/models_and_metrics_CASA-MinorGoal_Run12R.txt)
- [当前局部关系模块](https://github.com/YuqiWang-code/CASA-CD/blob/66e17490852a05aa46f22fbee7ddeab0490f7087/models/model/layers/relational_change.py)、[网络接入](https://github.com/YuqiWang-code/CASA-CD/blob/66e17490852a05aa46f22fbee7ddeab0490f7087/models/model/casa_net.py)、[Lorentz 运算](https://github.com/YuqiWang-code/CASA-CD/blob/66e17490852a05aa46f22fbee7ddeab0490f7087/models/model/layers/lorentz_ops.py)
- [Run12R 协议](https://github.com/YuqiWang-code/CASA-CD/blob/66e17490852a05aa46f22fbee7ddeab0490f7087/train_scripts/CASA-MinorGoal/Run12R/PROTOCOL.md)、[Run11 结果与协议](https://github.com/YuqiWang-code/CASA-CD/blob/66e17490852a05aa46f22fbee7ddeab0490f7087/train_scripts/CASA-MinorGoal/Run11/PROTOCOL.md)
- [V6 最终纠错附录](https://github.com/YuqiWang-code/CASA-CD/blob/66e17490852a05aa46f22fbee7ddeab0490f7087/docs/simulation/hyperbolic_v6/final_addendum/CLOSURE_SUMMARY.md)

### 12.2 外部研究（已核实题名、venue 与链接）

| 文献 | 来源 | 对本方案的参考价值与限制 |
|---|---|---|
| Fully Hyperbolic Convolutional Neural Networks for Computer Vision | ICLR 2024，[官方论文](https://proceedings.iclr.cc/paper_files/paper/2024/hash/d0e83f2f6efb967577a7ec4239edefd5-Abstract-Conference.html)，[官方代码](https://github.com/kschwethelm/HyperbolicCV) | Lorentz 卷积、池化/归一化等视觉算子可以合法设计；不代表遥感局部变化必然受益。本文不直接复制 HCNN。 |
| Lorentzian Residual Neural Networks | KDD 2025，[DOI](https://doi.org/10.1145/3690624.3709292)，[官方项目](https://graph-and-geometric-learning.github.io/projects/lresnet)，[代码](https://github.com/Graph-and-Geometric-Learning/LResNet) | 加权 Lorentz 质心可用于流形残差融合；本方案需要有符号局部细节，选择共同切空间差分而不是把全部残差都改为凸融合。 |
| Hyperbolic Deep Learning in Computer Vision: A Survey | IJCV，[DOI](https://doi.org/10.1007/s11263-024-02043-5)（2024在线发表） | 双曲视觉任务与算子选择背景；不支持直接断言小目标具有双曲层次结构。 |
| A Lightweight Dual-Branch Network for Building Change Detection in Remote Sensing Images Integrating Cross-Scale Coupling and Boundary Constraint | IEEE TGRS 2024，[DOI](https://doi.org/10.1109/TGRS.2024.3441944) | 空间细节与深层语义联合建模的任务依据；未核实官方代码，不猜测链接，不复制其边界损失。 |
| EdgeRefNet: An Edge-Guided Refinement Network for Building Change Detection in Remote Sensing Images | IEEE TGRS 2026，[DOI](https://doi.org/10.1109/TGRS.2026.3689397) | 语义上下文约束边缘细化的近期依据；摘要级核实，未核实官方代码；不将其结果当作本方案效果。 |

外部研究只作为算子和任务设计依据，本次没有完整复现文献、没有进行文献 SOTA 榜单核验、没有宣称 HRA-LSD 原创性已通过查新。若进入投稿阶段，需独立查重近年流形局部滤波、双时相共同切空间和语义引导边界增强等工作；核心创新应落在“共同局部基准的双时相空间分解及语义选择性注入”，并且有公平重训证据。

## 13. 最终结论与执行边界

目前最强证据不是双曲距离能提升 F1，而是 SYSU 上局部关系项能相对直接中心差分改善精度，但整体无净增益。Run13 应解决“局部差异怎样转换成语义有效的细节证据”，而不是继续添加几何算子。固定空间位置的局部 Lorentz 质心与共同切空间残差是一条新的、可证伪的研究假设。若公平对照仍未证明双曲优势，应停止双曲精度线，优先采用有效的欧氏方法或转向主干细粒度语义能力。

本任务由网页对话完成：核查 GitHub 六份原始 SYSU 日志及项目报告，独立验证数学公式；未访问服务器实时进程、训练权重和完整 CTRL 原始日志，未执行 CUDA 测试、未修改 models/、未提交仓库、未停训或启动 Run13。所有新结构参数预算为理论计算，实际代码与训练性能须由授权后的执行者完成并验证。
