# models_RepH —— 重参数化探索线（RepH 线）

本目录是与主线 `models/`（Run7 树）隔离的探索工作区：将经典重参数化结构改造到洛伦兹切空间形态并做对照验证。运行中的主线源码不放在这里；本线模型/脚本的完整历史以 git 为准。

## 目录

- `Code/`：`models/` 的拷贝（Run7 树 + TAR-Run1 回退），含 LRepOpt 改造（见下）。本地测试入口：`Code/test_lrepopt.py`。
- `Simulation/`：数学仿真（v1 洛伦兹结构重参数化设计/验证；v2 三任务：分支消融、切空间卷积、LRepOpt toy）。见 `Simulation/README.md`。
- `docs/`：`LRepVGG_洛伦兹结构重参数化_设计与验证.md`（v1）、`LRepVGG_v2_三任务改进与对比分析.md`（v2）、`参考文献/`（13 篇 PDF + README）、`RepVGG_参考代码说明.md`。
- `RepVGG/`：RepVGG 官方仓库克隆（外部代码，仅作参考，不入库）。

## LRepOpt（洛伦兹切空间 Grad Mult 形态）

- 设计：多分支 + BN 的训练图折叠为单分支，等价性由 Grad Mult 尺度重排实现（γ² 权重尺度、γ 偏置尺度），见 `Code/model/str_lrepopt.py` 头注释；所有被替换层（DW/PW/时序/SPP/融合 1×1）在洛伦兹切空间（log→Euclidean→exp）中定义，故保持流形约束。
- 关键性质：训练参数 == 部署参数；部署折叠误差为 0（构造性）；训练期无多余 BN 的显存/时间开销。
- 诚实性注记：Grad Mult 与 Adam 的 ε、耦合 weight decay 交互下为近似等价（非严格），效率主张以参数/显存/时间为准。

## 训练记录

### CASA-LRepOpt / Run1（2026-12-10，协议 `casa_lrepopt_run1_v1`）

- 脚本：`train_scripts/CASA-LRepOpt/Run1/`；输出：`outputs/CASA-LRepOpt/Run1/`（本地）与服务器同路径。
- 配置：GPU 卡 1 双槽；seed {2334, 2335} × {SYSU, LEVIR} × {CTRL, LREPOPT} 共 8 任务；val 选模，test τ=0.5。
- CTRL = Run7 TAR_HRA 同配置（reparam_mode=reparam）本轮重跑；LREPOPT = reparam_mode=lrepopt。

| 数据集 | CTRL（平均 test F1） | LREPOPT（平均 test F1） | Δ | gate |
|---|---|---|---|---|
| SYSU | 0.826646（82.981/82.348） | 0.822798（82.537/82.022） | −0.385 pp | PASS（±0.39 pp 带内） |
| LEVIR | 0.910261（91.009/91.043） | 0.908327（90.769/90.897） | −0.193 pp | PASS |

- 效率：训练参数 2,061,664 == 部署参数 2,061,664（CTRL 训练 2,111,283）；部署折叠 maxdiff = 0（CTRL 4.8e-7~1.6e-5）；训练峰值显存 −0.87 GiB（−8%）；训练墙钟 SYSU −1.3% / LEVIR −3.7%。
- 详细对照（含 per-image TP/FP/FN）见 `models_RepH/docs/temporary/analysis_CASA-LRepOpt_Run1.md`；本线指标见 `models_RepH/docs/metrics_CASA-LRepOpt.xlsx`（8 行，Run1 全量），快照 `models_RepH/docs/temporary/models_and_metrics_CASA-LRepOpt_Run1.txt`。
