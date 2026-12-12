# RepH v4：LA-LGR-Corrected 洛伦兹李代数重参数化——实现、验收、P1 真实训练与 D1 诊断

> 任务来源：`docs/temporary/RepH/RepH_v4_LA-LGR.md`（2026-12-12）。
> 代码：`models_RepH/Code`（`model/layers/la_lgr_corrected.py`、`model/casa_net.py`、`train_CASA.py`、`tools/*`）；
> 仿真验收：`models_RepH/Simulation/LA_LGR_Corrected/`；
> 服务器产物：`/home/yqwang/outputs/CASA-CD/CASA-RepH/Run4/`（14 个 P1 训练、val probe、deploy_check、D1 诊断）。
> 数据口径：P1 只用 train/val，8K 步、batch 32、seed 2333、val-only；测试集全程未使用。

## 0. 结论速览

1. **实现与验收通过**：LA-LGR-Corrected 的闭式更新、流形保持、切空间正交、稠密等价、
   折叠（Plain/Rep/Channel 同族）、`f≠0, g=0` 低秩初始化、`state_dict` 可重建与 `.to()` 传播全部通过
   （LA1–LA5，本地 CPU/GPU；S0 冒烟 12 项全过，训练态 vs 部署态主 logits 差 5.96e-8）。
2. **R0 确认旧 LA 从未验证过低秩支**：Run3 `h-la-rep` 的 `u/v` 到训练结束仍全为 0（同层 `free.v` 正常），
   属于“低秩支失活”；Corrected 的 `A_aux` 在 P1 中实际非零（0.19–0.73），该问题已修复。
3. **P1（7 臂 × 2 库，8K 步、单种子）没有出现跨库一致且 ≥0.3 pp 的增益**：
   - 唯一跨库同号且正向的是**空间更新支**（Δspatial = +0.045 / +0.443 pp）和
     **同族 Rep−Plain**（Δrep,H = +0.209 / +0.128 pp），幅度均小于 0.5 pp；
   - `Δchannel`、`Δgeo`、`Δrep,E`、`Δint` 在两库间**符号翻转**；
   - H-Rep 相对 E-Rep：SYSU 0.8101 vs 0.8089（+0.12 pp）、LEVIR 0.9087 vs 0.9076（+0.11 pp），
     同号为正向但幅度在单种子噪声内。
4. **成本几乎不变**：LA 支只增加 +704（E-Plain/H-Plain）至 +1120（Rep）训练参数，
   部署新增 720 个浮点数（1,967,362 → 1,968,082，+0.037%），全部臂 `maxdiff ≤ 1.68e-8`、
   `binary_disagreement = 0`。
5. **判定**：按方案 §10/§11，P1 是筛选而非裁决；本结果**不足以支持**“双曲李代数重参数化带来任务收益”，
   但也不否定其机制正确性。是否进入 P2-F（40K、3 种子）见 §8 的建议——默认建议**记录负结果并收束**
   该方向，除非明确需要正式统计结论。

## 1. 数学：LA-LGR-Corrected

对每个站点参考点 $X$（未来锥内、$q(X) = -1$）、空间卷积场 $S_{sp}$ 与中心生成元
$A = \begin{bmatrix} 0 & b^\top \\ b & \Omega \end{bmatrix} \in so(1,d)$：

$$S = S_{sp} + AX,\qquad V = P_X(S) = S - \langle X, S\rangle X,\qquad
Y = R_X(V) = \sqrt{1 + |V|^2}\,X + V .$$

生产闭式（基参考点投影 + 一次共享回缩）：

$$u = \mathrm{boost}_X(S_{sp}) + u_A,\quad
u_A = \Omega z + t b - z\,\frac{z^\top b}{1+t},\quad
r = \sqrt{1 + |u|^2},\ c = z^\top u,$$

$$Y = \bigl(tr + c,\ u + z\,(r + c/(1+t))\bigr).$$

与稠密参考（对 $S$ 整体投影后再回缩）代数等价（LA1）。

## 2. 与旧 LA 的差异（修复清单）

| 缺陷（v3 LA） | Corrected |
|---|---|
| 先 $\exp$ 再投影，迭代重复编码 | 基参考点投影 $P_X$ + 一次回缩 |
| 低秩支 $u=v=0$，无梯度 | $A_{aux} = f g^\top J - g f^\top J$，$f\ne0, g=0$ 初始化 |
| 折叠写成核求和 | $k^* = \sum k_j$；$W_\delta = k_\delta I\ (\delta\ne0)$，$W_0 = k_0 I + A^*$ |
| E 支把偏置当平移 | E 用 $z' = z + S_{sp} + b + \Omega z$，H/E 同族同初始化同落点 |

## 3. R0：Run3 证据追回（u/v 失活确认）

- Run3 冻结源码 `/home/yqwang/outputs/CASA-CD/CASA-RepH/Run3/runtime/Code`（未覆盖该目录）；
  checkpoint `Run3/checkpoints/<dataset>/<arm>/best_model.pth`（裸 state_dict）。
- `SYSU-CD-256/h-la-rep`：`la.layers.1.u/.v` 与 `la.layers.2.u/.v` 的 absmax 与 norm 均为 0；
  同层 `free.v` absmax 3.69e-2 / 1.63e-2（空间支正常）。
- 因此旧低秩支属于**未实际验证**（双零初始化的双线性死梯度），不是“低秩机制失败”；
  Corrected 改为 $f\ne0, g=0$，$\partial A_{aux}/\partial g \ne 0$，P1 中 $A_{aux}$ 确实非零。

## 4. 验收（LA1–LA5，本地 CPU FP64；S0 冒烟）

| 检查 | 结果 |
|---|---|
| LA1 恒等（$u=0$） | 0 |
| LA1 与稠密参考差 / 批量一致性 | 2.22e-16 / 0 |
| LA2 流形（$q=-1$）/ boost 等距 | 1.6e-14 / 1.55e-15 |
| LA2 低秩流（$\dot u=\Omega u$，$u=0$） | 7.4e-18 |
| LA3 折叠：Plain/Rep/Channel 与稠密参考 | 0（逐元素精确） |
| LA3 折叠：训练流 vs 部署流 | 3.6e-16–2.7e-10 |
| LA4 梯度：autograd vs FD（max rel） | 7.4e-10 |
| LA5 `state_dict` 重建、`.to()`、无训练分支残留 | 0 / 通过 / 通过 |
| S0：12 项冒烟（恒等、折叠、梯度、非法臂） | 全过；训练 vs 部署主 logits 差 5.96e-8 |

部署预算（本机 CPU，随机输入，strict FP32）：C0 `none` 1,967,362；六条 LA 臂 1,968,082
（+720 浮点：每层 3×3 共享标量核 72、$b$ 64、$\Omega$ 224）；Channel 臂 1,967,938。
全部 14 个 P1 checkpoint 的 `maxdiff ≤ 1.68e-8`、`binary_disagreement = 0`。

## 5. 服务器 P1（14 个训练，8K 步、seed 2333、val-only、2 槽、GPU0）

实际步数：LEVIR 8214（37 epoch）、SYSU 8250（22 epoch），与方案预期一致。

### 5.1 主表（val F1，best epoch）

| 臂 | 训练参数 | 部署浮点 | LEVIR F1 (ep) | SYSU F1 (ep) |
|---|---:|---:|---:|---:|
| C0 `none` | 2.047125 M | 1,967,362 | 0.9065 (31) | 0.8084 (6) |
| C1 `h-lgr-c-plain` | 2.047253 M | 1,968,082 | **0.9089** (33) | 0.8066 (6) |
| C2 `e-la-c-plain` | 2.047829 M | 1,968,082 | 0.9084 (36) | 0.8054 (6) |
| C3 `e-la-c-rep` | 2.048245 M | 1,968,082 | 0.9076 (34) | 0.8089 (6) |
| C4 `h-la-c-plain` | 2.047829 M | 1,968,082 | 0.9066 (36) | 0.8088 (7) |
| C5 `h-la-c-rep` | 2.048245 M | 1,968,082 | 0.9087 (36) | **0.8101** (6) |
| C6 `h-la-c-channel` | 2.047701 M | 1,967,938 | 0.9061 (36) | 0.8044 (12) |

### 5.2 预定义配对差（pp；正 = 前者更好）

| 对比 | LEVIR | SYSU | 跨库一致 |
|---|---:|---:|---|
| Δtotal = C5−C0 | +0.219 | +0.170 | 是（均 <0.3） |
| Δchannel = C4−C1 | −0.235 | +0.217 | 否（翻转） |
| Δspatial = C4−C6 | +0.045 | +0.443 | 是 |
| Δgeo = C4−C2 | −0.180 | +0.341 | 否（翻转） |
| Δrep,H = C5−C4 | +0.209 | +0.128 | 是 |
| Δrep,E = C3−C2 | −0.080 | +0.350 | 否（翻转） |
| Δint = Δrep,H−Δrep,E | +0.290 | −0.222 | 否（翻转） |

### 5.3 解读

- **没有 ≥0.3 pp 的跨库一致增益**；唯一同号正向的空间支（+0.04/+0.44）说明“逐位置空间更新”有边际价值，
  但它不是双曲特有的（C6 去掉空间支后下降，C2/E 也同样依赖空间支）。
- 中心李代数（$b,\Omega$）带来的 `Δchannel` 与 `Δgeo` 在两库符号相反，属于短训波动级别；
  **不能据此主张双曲表示优势**，也不能据此否定。
- Rep−Plain 同号正向（+0.21/+0.13）幅度小：与前三轮 S4/ILSR 一致——展开在短训下接近“初始化等价”，
  多分支收益不足以跨过 0.3–0.5 pp 的实用阈值。
- H-Rep vs E-Rep 同号 +0.12/+0.11 pp，是 P1 中唯一“双曲 vs 欧氏、同族 Rep”的正向信号，
  但单种子单次短训不足以作为证据；若继续，应只作为 P2-F 的候选之一。

## 6. 成本

- 训练：LA 支 +704（E/H Plain）~ +1120（Rep）参数，相对 C0 的 2.047 M 为 +0.03%~+0.05%。
- 部署：+720 浮点（+0.037%）；每位置额外 MAC 约 600–1200（72 标量空间卷积 + 8 组 8×8 中心矩阵乘法），
  相对 TAR 自身可忽略；没有新增 DW/PW 卷积层。
- 与 v3 对比：v3 LA 支训练参数 1.9243 M（整网），但低秩支失活；v4 整网 2.047–2.048 M，
  差额来自 v3 的 temporal projection 收缩（本版保留 legacy TAR，仅在其输出上叠加 LA 转换）。
  **两版不是同族对照，不能直接比较 v3 的 F1 数字**。

![P1 F1](../../../Simulation/LA_LGR_Corrected/figures/p1_f1.png)

![P1 配对差](../../../Simulation/LA_LGR_Corrected/figures/p1_deltas.png)

## 7. D1：训练后的机制诊断

数据：`results/server_p1/d1_diagnostics.csv`（14 臂，参数范数 + best/last 曲线差）。

- **低秩支不再失活**：Rep 臂 $f$ 范数 2.81–3.06、$g$ 0.14–0.47、$\|A_{aux}\|$ 0.19–0.73；
  对比 v3 的 `u=v=0`，Corrected 的初始化与梯度路径有效。
- **中心生成元**：H 臂 $\|b\|$ 0.087–0.159、$\|\Omega\|$ 0.30–0.52；E 臂 $\|b\|$ 0.23–0.64、
  $\|\Omega\|$ 0.39–0.77；两者量级相近，说明 E 对照确实处在同一容量区间。
- **空间核**：H 臂 $\|k_{main}\|$ 0.054–0.449、附加支 0.09–0.41；c1（无中心）与 c4/c5 的核尺度同量级，
  说明空间支在 c1 中承担了全部作用——与 c1 的 F1 表现一致（LEVIR 最高、SYSU 最低）。
- **训练曲线**：LEVIR 多数臂 best≈last（0.906–0.909）；SYSU 多数臂 last 比 best 低 0.8–1.7 pp
  （c0 0.8084→0.7986、c5 0.8101→0.7954），属于短训后期过拟合/阈值漂移；
  best-epoch 选择在 SYSU 集中在 ep6–7（训练早期），说明 SYSU 的 8K 预算不足以支撑稳定选模。
- **瓶颈判断**：不是“低秩支死掉”（已修复），也不是“训练不更新”（参数范数正常）；
  更可能是**任务信号与几何容量不匹配**——同样的参数量与训练预算下，固定变化签名主要靠
  DC/线性通路（前序 ILSR-S4/LC-v2 已多次观察到），几何混合对其没有可学的额外信息。

## 8. 判定与建议（按方案 §10/§11）

- P1 没有给出跨库一致且 ≥0.3 pp 的增益，**不满足进入 40K 正式确认的门槛**；
  按预先定义，这属于“训练稳定但明显持续无收益、成本也无优势”一类。
- 若仍要争取一个正式结论：最小代价的 P2-F = C0、C2、C3、C4、C5 五臂 × 两库 × 3 种子（30 个 40K），
  约需 GPU0 两槽 10–12 小时；在此之前不能对“双曲重参数化有/无收益”下统计结论。
- 机制上已得到的可复用事实：
  1) 旧 LA 的低秩支从未训练（u/v 恒零），这是 v3 负结果的一部分解释；
  2) Corrected 的几何算子可精确折叠、成本可忽略，但 P1 中未带来任务信号；
  3) 短训（8K）下 SYSU 的选模不稳定（best 在 ep6–7），跨轮比较需注意该口径。
- 后续若要继续“几何表示 × 变化检测”，建议先做**通道/线性强通路**的对照实验，
  而不是继续增加李代数分支；Lorentz Strain、局部块替换等按方案 §12 的触发条件，
  在 P2 未给出正向前不启动。

## 9. 未执行项（如实）

- P2-F（40K × 3 种子 × 5 臂）未运行；本文件所有 P1 数字均为 8K/单种子/val probe。
- Strain（§12）、局部块替换（§12.4）、真实测试集评估、实际墙钟/显存 profiling 未运行。
- S1 的 GPU 端 dtype/device 复现仅在 CPU 与单次 GPU 冒烟中验证；跨机严格复现未做。

## 10. 复现

```bash
# 本地（Windows）
cd models_RepH/Code && python tools/smoke_la_corrected.py
python tests/test_la_lgr_corrected.py
cd ../Simulation/LA_LGR_Corrected && python la_verify.py

# 服务器（已完成的 P1，Run4 目录内）
cd /home/yqwang/outputs/CASA-CD/CASA-RepH/Run4/runtime/Code
/home/yqwang/miniforge3/envs/lsrep/bin/python3 tools/deploy_check_la.py \
  --run-root /home/yqwang/outputs/CASA-CD/CASA-RepH/Run4 \
  --checkpoints-root /home/yqwang/outputs/CASA-CD/CASA-RepH/Run4/checkpoints
/home/yqwang/miniforge3/envs/lsrep/bin/python3 tools/diag_la.py \
  --run-root /home/yqwang/outputs/CASA-CD/CASA-RepH/Run4
```

P1 调度与结果：`Run4/jobs_p1.json`、`Run4/logs/pipeline.outer.log`、`Run4/results/`；
本仓库副本：`models_RepH/Simulation/LA_LGR_Corrected/results/server_p1/`（p1_table、deploy_check、
d1_diagnostics、paired_deltas 与各臂 val probe）。
