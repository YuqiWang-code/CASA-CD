# Run13 — HRA-LSD：语义约束的局部变化分解

本文件是 Run13 的预注册协议。臂、门限、选模口径与训练设置在首个任务启动前写入；
事后不得调低门限，也不得用 TEST 反推结构。

## 1. 本轮要回答的问题

Run12R 把直接的双时相中心差值写回 128² 主 logits，SYSU 上相对 CTRL 降 0.42–0.72 pp；
八邻域关系项对直接差分有效（E_REL−POINT +0.59 pp），但没有把精度带过 CTRL。
复盘结论：问题不在"再换一个距离/再加邻居"，而在**浅层差异没有经过语义条件就进入预测**。

Run13 因此把"差异"改成"分解"：在 128² stem 上，用**共同局部基准**把一个位置的变化拆成

- `L`：区域一致变化（低通/邻域参考的变化）；
- `H`：局部空间关系变化（该位置相对其邻域的变化，要保留的细节）。

两分量平行移动到原点切空间后取模长，作为**位置对齐**的局部证据；再由 DCR 最细层语义特征
`d1` 决定接纳多少，写回 **FineRefine 的 64ch 特征，且在该块 `DW3×3 → BN → SiLU` 之前**
（不是 1ch logits，也不是只能被线性头吸收的末端隐层）。欧氏版与 Lorentz
版使用完全相同的参数、窗口、通道、初始化、融合与协议，只替换几何。

仍需回答：

1. 区域低通变化本身是否有用（E_LOW vs CTRL，0.59 pp）；
2. 局部细节分量是否有用（E_FULL vs E_LOW，0.36 pp）；
3. 在完全匹配的欧氏对照下，双曲质心/共同 Log/平行移动是否有独立贡献
   （H_FULL vs E_FULL，0.36 pp；持平即结束双曲精度线）。

## 2. 结构

共同底座（全部重新初始化，不续任何 Run11/Run12 权重）：

```
A,B 256² → 共享 MobileNetV2 → stem 16ch@128², s0 24ch@64², s1 32ch@32²,
                              s2 96ch@16², s3 320ch@8²
        → MultiScaleTAR(cg) → T_s, D_s (64ch)
        → DCR 由粗到细 → d1 64ch@64²
        → head(1ch) → base128
        → FineRefine(base128, stem) → hidden 64ch@128²
        →（LSD 臂）hidden' = hidden + γ⊙ΔF
        → out(1ch) + base128 → bilinear 256² → sigmoid
```

HRA-LSD（`model/layers/hra_lsd.py`，`HRALocalDecomposition`）：

```
z^t_i = W·LN(F^t_i)/√d,  W: 16→16 无 bias，LN 为共享逐位置归一化，d=16
C^t_i = N(Σ_δ w_δ P^t_{i+δ}),  w = (1,2,1;2,4,2;1,2,1)/16, 3×3 replicate, stride 1   （P = Lift(z)）
M_i   = N((C^A_i + C^B_i)/2)                                      （共同锚）
U_L   = Log_M(C^B) − Log_M(C^A)                                   （区域变化）
U_C   = Log_M(Y) − Log_M(X)                                       （中心总变化）
U_H   = U_C − U_L                                                 （局部细节）
L = PT_{M→O}(U_L)_space,  H = PT_{M→O}(U_H)_space
R = concat(|L|, |H|)  ∈ R^32
h = SiLU(mix(R));  h = h + SiLU(local(h))                         （mix 32→16 1×1，local DW3×3 g=16 replicate）
S = bilinear(PW_{64→16}(d1))                                      （语义条件，先 64² 投影再上采样）
G = 0.25 + 0.75·σ(gate([S,h]))                                    （gate 权重/偏置零初始化 ⇒ G₀=0.625）
ΔF = out(G ⊙ h),  out: 16→64 1×1 无 bias
hidden' = hidden + γ ⊙ ΔF,  γ ∈ R^64 零初始化
（hidden' 随后进入 FineRefine 的 DW3×3 → BN → SiLU → 1×1）
```

- 欧氏匹配版：`C^t = Avg3(z^t)`，`U_L = C^B − C^A`，`U_H = (z^B − C^B) − (z^A − C^A)`，
  `PT = identity`；其余（LN、投影、mix、DW、语义投影、gate、out、γ）逐位相同。
- Lorentz 闭式（曲率固定 −1）：`[X,Y]_L = t_X t_Y − x·y`；
  `Log_M(P) = a(ξ)·[(P−M) − ξ·M]`，`a = acosh(1+ξ)/√(ξ(ξ+2))`，
  近零 `a = 1 − ξ/3 + 2ξ²/15`；
  `PT_{M→O}(u)_space = u_space − u_time·M_space/(1+t_M)`。
  返回的是原点切空间的空间分量，保持 16 维可比较。
- 只增强最细主输出：其他三级辅助输出、TAR/DCR、FineRefine 结构不变；没有额外 edge head、
  额外 loss 或标签。`--no-lsd-detail` 只把 `H` 置零，参数路径与 E_FULL 完全相同。
- guide：`DiffGuide` 对四级 `D_s` 做 `LayerNorm + 1×1→1`，面积 BCE，系数 0.1；训练专用，
  `predict()` 不执行。四臂共享同一 guide 与同一 `context_seed`。

## 3. 臂

| 臂 | `--module` | 几何 | detail | 作用 |
|---|---|---|---|---|
| CTRL | `guide` | — | — | 单层 LN 差分 guide，主通路恒等 |
| E_LOW | `lsd` | `euclidean` | `--no-lsd-detail` | 只保留区域低通变化 |
| E_FULL | `lsd` | `euclidean` | 是 | 低通 + 局部细节 |
| H_FULL | `lsd` | `lorentz` | 是 | 质心/共同 Log + 平行移动 |

- 4 臂 × 2 seed (2334/2335) × SYSU/LEVIR = **16 项新训练**。不复用 Run12/Run12R 的 CTRL：
  代码树与协议不同，且四臂必须由同一构造顺序、同一 RNG 初始化；复用会破坏单因子对照。
- E_LOW/E_FULL/H_FULL 参数 = 2,075,860（训练）/ 2,029,251（部署）；CTRL = 2,072,276 / 2,025,667。
  HRA-LSD 新增 3,584：LN 32、16→16 投影 256、32→16 mix 512、DW3×3 144、64→16 语义 1,024、
  32→16 gate 528、16→64 输出 1,024、γ 64。

## 4. 训练协议（冻结）

- 数据：256²，RGB A/B 同步几何增广，mask `gray ≥ 128`；val 选模，test 阈值 0.5。
- 优化：Adam `lr 5e-4, betas(0.9,0.99), eps 1e-8`；poly `(1−step/total)^0.9` + 200 步 warmup；
  encoder/body 耦合 L2 `1e-4`，`context.*` Conv/Linear 解耦 `1e-4`，其余 0。
- 损失：四级 BCE+Dice 加权 `1/.5/.25/.125`，guide 0.1；无 retrieval/edge/detail 损失。
- 步数：40k 上取整（SYSU 40,125；LEVIR 40,182），bs 32，`--num-workers 1`；
  seed 2334/2335，`context_seed=seed`。
- 选模：val F1@0.5，`>=` 更新 best；TEST 只在冻结后统一评价。
- 只使用物理 GPU0；两槽并行不超实测显存；失败保留日志/权重，先定位再续训。

## 5. 预注册门限（val，两 seed 配对）

| 对照 | 门限 | 说明 |
|---|---|---|
| E_LOW − CTRL | ≥ +0.59 pp，两 seed 同正 | 区域低通变化是否本身有用 |
| E_FULL − E_LOW | ≥ +0.36 pp，两 seed 同正 | 局部细节分量的单轴贡献 |
| H_FULL − E_FULL | ≥ +0.36 pp，两 seed 同正，LEVIR ≥ −0.36 | 双曲几何的独立贡献 |
| 候选 − CTRL | 主库 ≥ +0.59 pp，两 seed 同正，另一库 ≥ −0.36 | 最终功能门 |
| 小目标保护门（val） | 1–16 px 档组件召回与像素召回相对 CTRL 均 ≥ −1.00 pp；背景 FP 率上升 ≤ +0.05 pp；两库都要成立 | 最终功能门的前置条件 |

- 0.39 pp 是 Run11 主干噪声 σ；0.59 = max(0.36, 1.5σ) 用于模块级改动；0.36 是单轴一个噪声单位。
- 两 seed 反向/临界只补一次 seed 2336（几何争议补 CTRL/E_FULL/H_FULL；关系争议补 E_LOW），
  不得用 TEST 触发补 seed；三 seed 全报。
- H_FULL 过几何门且过功能门后，才做 `H_POOL_E_LOG` / `E_POOL_H_LOG` 混合轴消融。
- 小目标/边界：固定 0.5，按 8 连通组件面积档（1–16/17–64/65–256/>256）报组件检出
  （覆盖 ≥50%）、像素召回、边界 BF1@1–2px、内部 F1、背景 FP；F1 升但小目标召回降不接受。
  `train_CASA.py` 在 evaluate 中直接累计 `ComponentRecall`（8 连通、run-length + union-find，
  组件面积与预测覆盖），每个图还写 `component_total/component_detected` 到 `per_image_cm.npz`，
  TEST 区块打印 `[SMALL-OBJECT]`（TEST 只描述，不参与裁决）。
- **裁决用的空间统计来自 val，不来自 TEST**：训练结束后对折叠后的 deploy 模型跑一遍完整 val
  `evaluate(..., return_diagnostics=True)`，把 `validation_spatial_diagnostics`（含
  `components.overall/by_area/background`）与 `validation_diagnostics`（HRA 全 val 累积）写进
  `result.json`。`compare.py` 读前者的小目标三项（候选 − CTRL，按 seed 配对）作为最终门的
  前置条件；数据缺失记为 `pending_or_unpaired`，不伪造结论。
- **HRA 诊断覆盖整个 val**：`HRALocalDecomposition` 在 `set_diagnostics(True)` 后按 batch 累积
  `low/high/evidence/update/fine` 的平方和与 gate 统计，`finish` 时输出
  `low_rms/high_rms/evidence_rms/update_rms/fine_rms/update_to_fine_ratio/gate_mean/gate_min/
  gate_change_mean/gate_background_mean/gamma_rms/gamma_max`（变化/背景由 val 标签划分）。单批次
  `last_diag` 仍在训练日志里打印，但裁决与归档用全 val 数字。
- **CPU 传输只做一次**：`evaluate` 把 `outputs[0] > 0` 与标签各转换一次到 numpy，
  混淆矩阵、`ComponentRecall`（numpy-only）和 per-image 表复用同一份数组，避免重复 H2D/D2H。

## 6. 预检（启动队列前）

1. `python -m pytest models/test_hra_lsd.py -q`（无 pytest 时 `python models/test_hra_lsd.py` 的
   `__main__` 运行器等价）：FP64 显式 lift/内积/Log/PT 参考、单位流形、切向、等距、
   `L+H` 重构、A/B 反号、同日零、均匀邻域 H≈0、孤立变化 H≠0、replicate 边界、E_LOW 关系列零、
   γ=0 恒等、梯度进入分支、折叠一致。`prepare.py` 会先执行该单测，失败即中止预检。
2. `python train_scripts/CASA-MinorGoal/Run13/validate.py`：16 项矩阵、CLI、四臂参数、
   γ=0 四臂与 CTRL 逐位相同、开 γ+FineRefine out 后非 no-op、折叠 ≤2e-4 且二值差 0、
   几何参数逐位匹配、E/H 证据不同、predict 跳过 guide、真实 BCE 梯度。
3. `prepare.py --fold-device cuda`：单测 → validate → smoke → 折叠 → readiness；
   `assert binary_diff == 0`（逐像素比较，不比较变化像素总数）。
4. 真机短跑（可选，仅健康检查，不用于选模、不续训）。

## 6.1 已知设计取舍（不改变预注册结论）

- **双零初始化的梯度延迟**：HRA 的 `gamma` 与 FineRefine 的 `out` 都零初始化，第一步 HRA 任务梯度为 0；
  主通路先学会 `out`，`gamma` 随后打开。`validate.py` 用 4 步真实 BCE 检查 `gamma` 从第 0 步的 0 变为非零，
  `[MODULE-DIAG]` 记录 `update_rms/gamma_rms`；这不是失活，也不在训练途中手工开 `gamma`。
- **中心加权质心与孤立小目标**：v2 把均匀 3×3 改为固定中心加权核（中心权重 0.25，均匀为 0.111），
  减轻区域低通对孤立小目标的稀释，但 3×3 窗口本身仍不足以覆盖大面积目标；`H` 保留中心细节，也可能
  同时保留背景纹理。因此小目标结论必须看组件召回的分面积档与背景 FP，而不是只看总 F1；
  若 `E_LOW` 的小目标召回明显下降，按失败处理。多尺度窗口是后续消融，不与本轮同时改。
- **语义门下限**：`G = 0.25 + 0.75σ(g)` 至少保留 25%，抑制能力有限；诊断记录 `gate_mean/gate_min`、
  `gate_change_mean/gate_background_mean`，若 gate 长期贴近 0.25 或背景门控不低于变化门控，说明语义条件
  未学会，需在报告中说明而不是当作有效抑制。
- **写回位置（v2 修订）**：v1 把 `ΔF` 加到 FineRefine 最后一个 SiLU 之后，其后只有线性 `1×1→1`，因此
  `W(F+ΔF)+b = WF+b+WΔF`，等价于 logits 残差。v2 把 `ΔF` 加到 `DW3×3` 之前，更新先经过空间卷积、
  BatchNorm 与 SiLU，再进入线性头；`test_update_is_not_a_linear_logit_residual` 用同一 `ΔF` 作用于
  两个不同 `hidden` 检查输出变化不同，确认不再可被单一线性映射吸收。该检查是结构性质的单元测试，
  不等于训练后精度收益。

## 7. 产物与命令

- 输出：`/home/yqwang/outputs/CASA-CD/CASA-MinorGoal/Run13/<arm>/<dataset>/`
  （`train_log.txt`、`result.json`、`per_image_cm.npz`、`run_manifest.json`、`deploy_check.json`）。
- 权重：`/share_datasets/yqwang/checkpoints/CASA-CD/CASA-MinorGoal/Run13/<arm>/<dataset>/`。
- 代码：`<runtime>/models` 与 `<runtime>/train_scripts/CASA-MinorGoal/Run13`，逐文件 SHA-256。

```bash
python train_scripts/CASA-MinorGoal/Run13/bootstrap.py
cd <runtime>/train_scripts/CASA-MinorGoal/Run13 && source environment.sh
python prepare.py --fold-device cuda
MINOR_GPUS=0 python pipeline.py            # 或 launch_remote.py 后台
```

效率：`benchmark.py` 在部署形态（`eval().predict()`、256²、batch1、FP32）上记录 GPU 型号、
p50/p95/mean 延迟、峰值 allocated/reserved 显存与 `torch.profiler(with_flops)` 的 GFLOPs；
FLOPs 只统计 conv/matmul 类 aten 算子，逐元素与双曲闭式通常不计入，报告需注明口径。

裁决用 `compare.py`（val 配对、TEST 仅描述），汇总后用 `collect_results.py`。
