# RepH v4：LA-LGR-Corrected 洛伦兹李代数重参数化——实现、验收与 P1 真实训练结论

> 任务来源：`docs/temporary/RepH/RepH_v4_LA-LGR.md`（2026-12-12）。
> 代码：`models_RepH/Code`（`model/layers/la_lgr_corrected.py`、`model/casa_net.py`、`train_CASA.py`）；
> 仿真验收：`models_RepH/Simulation/LA_LGR_Corrected/`；
> 服务器产物：`/home/yqwang/outputs/CASA-CD/CASA-RepH/Run4/`（P1 运行时、日志、结果）。

## 0. 结论速览（待 P1 完成后回填）

- （占位）LA-Corrected 在部署/训练恒等/流形保持上是否通过；
- （占位）P1 七臂在 LEVIR/SYSU 的 val probe 对照与配对差；
- （占位）判定：LA 适配器是否带来 ≥0.5 pp 的稳定增益。

## 1. 数学：LA-LGR-Corrected

对每个站点的基参考点 \(X\)（未来锥内、\(q(X)=-1\)）与空间卷积场 \(S_{sp}\)、中心生成元 \(A=[[0,b^\top],[b,\Omega]]\in so(1,d)\)：

\[
S=S_{sp}+A X,\quad V=P_X(S)=S-\langle X,S\rangle X,\quad Y=R_X(V)=\sqrt{1+|V|^2}\,X+V.
\]

生产闭式（局部切空间一次回缩）：

\[
u=\mathrm{boost}_{X}(S_{sp})+u_A,\quad u_A=\Omega z+t b-z\frac{z^\top b}{1+t},\quad
r=\sqrt{1+|u|^2},\ c=z^\top u,
\]
\[
Y=(t r+c,\ u+z(r+c/(1+t))),
\]

与稠密参考（投影+回缩）代数等价（LA1）。

## 2. 与旧 LA 的差异（修复清单）

| 缺陷（旧 LA / v3） | Corrected 修复 |
|---|---|
| \(\exp\) 后再投影，迭代重复编码 | 基参考点投影 \(P_X\)，一次共享回缩 |
| 低秩支 \(u=v=0\)，无梯度 | \(A_{aux}=fg^\top J-gf^\top J\)，\(f\ne0,g=0\) 初始化，\(\partial A/\partial g\ne0\) |
| 折折叠闭式 | \(k^*=\sum k_j\)，\(W_\delta=k_\delta I\ (\delta\ne0)\)，\(W_0=k_0 I+A^*\) |


## 2.5 R0：Run3 证据追回（u/v 失活确认）

- Run3 冻结源码位于服务器 `/home/yqwang/outputs/CASA-CD/CASA-RepH/Run3/runtime/Code`（未覆盖），
  checkpoint 位于 `Run3/checkpoints/<dataset>/<arm>/best_model.pth`（裸 state_dict）。
- 抽查 `SYSU-CD-256/h-la-rep` 的 `best_model.pth`：
  - `la.layers.1.u` / `la.layers.1.v`：absmax = 0，norm = 0；
  - `la.layers.2.u` / `la.layers.2.v`：absmax = 0，norm = 0；
  - 同层空间支正常训练（`la.layers.1.free.v` absmax 3.69e-2、`la.layers.2.free.v` 1.63e-2）。
- 结论：旧 LA 的低秩支从初始化到训练结束始终 \(u=v=0\)。由于 \(A_{aux}=uv^{\top} J-vu^{\top} J\)
  对 \(u,v\) 是双线性的，双零初始化下两条支的梯度同时为零，属于**未实际验证低秩展开**
  （而非"低秩机制失败"）。Corrected 版因此改为 \(f\neq0,g=0\) 初始化（\(\partial A/\partial g\neq0\)）。

## 3. 验收（LA1–LA4，本地 CPU FP64）

| 检查 | 结果 |
|---|---|
| LA1 恒等（\(u=0\)） | 0 |
| LA1 与稠密参考差 | 2.2e-16 |
| LA2 批独立 | 0 |
| LA3 流形 \(q+1\) | 4.4e-16 |
| LA4 \(A_{aux}\) 度规反对称 | 0 |

- 单元测试 `tests/test_la_lgr_corrected.py`：10 项（含梯度活性、deploy 差 0、DenseRef ≤1.5e-15）；
- 冒烟 `tools/smoke_la_corrected.py`：整网 train/backward 正常，deploy 主 logits 差 5.96e-8；
- LA5（CPU/GPU 可复现）：待 P1 结束后补测并记录。

## 4. P1 协议

- 7 臂 × 2 数据集：`none`（legacy reparam）、`h-lgr-c-plain`、`e-la-c-plain`、`e-la-c-rep`、`h-la-c-plain`、`h-la-c-rep`、`h-la-c-channel`（通道中心对照）、`e-lgr-c-plain`；
- 8K 步（LEVIR 8214 / SYSU 8250 实际步）、batch 32、seed 2333、`--val-only`（只用验证集选模/探针，不碰测试集）；
- 每臂：val probe F1/AP，部署等价性（strict FP32，post-hoc `tools/deploy_check_la.py`）。

## 5. P1 结果（待回填）

（占位：LEVIR / SYSU 表、部署差、参数预算）

## 6. 判定

（待回填）

## 7. 未执行项

- P2（正式 40K 步训练）、D2 投影秩诊断（\(P_X(S)\) 秩）未跑；
- 部署墙钟/显存未测（CPU 等价性已验）；
- 测试集未使用。

## 8. 复现

```bash
# 服务器
R=/home/yqwang/outputs/CASA-CD/CASA-RepH/Run4
nohup setsid python3 -u $R/pipeline.py > $R/logs/pipeline.outer.log 2>&1 &
python3 $R/collect.py
python3 $R/runtime/Code/tools/deploy_check_la.py --run-root $R --checkpoints-root $R/checkpoints
# 本地
cd models_RepH/Simulation/LA_LGR_Corrected && python la_verify.py
cd models_RepH/Code && pytest tests/test_la_lgr_corrected.py -q
```
