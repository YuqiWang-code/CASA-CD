# RepH v8（Midpoint-TAR）实现与数学仿真结论

2026-12-16 · 方案：[RepH_v8_双曲结构重参数化复盘与中点切向场方案](RepH_v8_双曲结构重参数化复盘与中点切向场方案.md)
· 代码目录：[Code](../../../Code/) · 仿真目录：[Simulation/MidpointTAR](../../../Simulation/MidpointTAR/)

## 0. 结论速览

1. **方案 §6.1 的本地部分全部落地**：新增 `MidpointTARStage`（中点内容 + 切空间半差 +
   邻域平行移动加权），5 个变体接入 `MultiScaleTAR` 的第二尺度；`CASANet` 透传
   `mid_scale`；`train_CASA` 新增 `--mid-scale-file` 与协议 `rep_h_v8_midtar_v1`，
   记录 `mid_arm/mid_layer/mid_scale`，把 `tar.stage2.pt.*` 放入无衰减组；新增
   `tools/calibrate_midtar.py`、`tools/diagnose_midtar.py`、`tests/test_midpoint_tar.py`。
2. **本地仿真 S1–S5 全部通过**：S1 121 项、S2 26 项、S3 325 行、S4 附录 A 复现 67 行、
   S5 附录 B 复现 16 行；代码测试 15 项（全仓 118 项）通过。**所有数值与方案 §6.3/附录 A/B
   自报的读数逐项一致**（见 §3）。
3. **数学性质成立**：中点/半差是精确分解（交换对称、零差 $D=0$、可重建）；邻域运输
   保持测地线与范数（FP32 正交残差 $\le 3.6\times10^{-7}$）；三支核可精确折叠为单核
   （FP64 $\le 4.5\times10^{-16}$，FP32 整层 $\le 2.0\times10^{-6}$，整网 prob 差
   $\le 2.7\times10^{-7}$、翻转 0）；共享生成元在恒等点一阶不可见（$10^{-10}$ 量级），
   对称度量扰动可见（27 量级），与方案第 4 节的动机一致。
4. **仿真边界**：S1–S5 是随机特征、固定 $\lambda$ 的 CPU 数值验证，不含遥感数据、
   不含训练；**不能**换算成 F1。方案 §7 的 D0、S0 与两库校准已于 2026-12-16
   在服务器完成（见 §6）：**S0 工程验收通过**（真实批次 cg/H-Rep 试跑，完整 val
   四级 FP32 最大概率差 ~1.8e−6，H-Rep 局部 FP64 折叠 3.33e−16），**D0 未通过
   放行判据**（SYSU 加入 $B$ 后 AP 仅 +0.0001，远低于 +0.2pp，三条路径均无增量；
   LEVIR 略降），因此**未按 §5.5 自动启动 P1/P2**。
5. **P1S 缩小探索（2026-12-16 晚，按用户指令在 GPU1 执行）**：固定种子 2333、
   5 臂 × 2 库共 10 个 8K val-only 任务全部完成（见 §7）。**H-Rep 是唯一相对 CG
   两库都为正的臂**（LEVIR +0.098 pp，SYSU +0.133 pp），且两库均高于 H-Plain
   （+0.178 / +0.470 pp）与 H-O-Rep（+0.146 / +0.398 pp）；E-Rep 在 LEVIR
   +0.176 pp 但 SYSU −0.569 pp。不过绝对增益很小、仅单种子，且相对 CG 的
   FP/FN 变化两库方向相反（LEVIR 换召回、SYSU 换精度），**尚不能认定 v8 优于
   CG**；仅支持用第二种子 2334 做确认。
6. **下一步**：D0 仍未通过；P1S 仅给出弱正向的单种子信号。若要继续，建议先按
   §5.5 的 P1 口径补种子 2334（同 5 臂 × 2 库），确认 H-Rep 的 SYSU F1 差是否
   在两种子都为正、LEVIR 是否 ≥ −0.3 pp 及目标错误桶是否改善；通过后再完成
   P1 六臂（补 E-Plain 与 2334）并评估是否进入 P2。正式 test 仍未执行。

## 1. 代码改动清单

| 文件 | 改动 |
|---|---|
| `model/layers/midpoint_tar.py`（新增） | `fields`（局部伸缩归一 → 提升 → 中点 $M$ + 归一化切向半差 $r$ + 邻域切向量 $R$）、`offsets`（3×3 八个偏移，`replicate` 填充）、`increments`（H 直接运输 $w_{ij}=2/(1+\langle M_i,M_j\rangle)$；via_o 经原点；E 欧氏弦长权重）、`TangentRep`（$k$ 8 偏移、$\eta$ 4 对向、$\alpha$ 环形；`switch_to_deploy` 解析折叠 $k^\star=k+\eta/\sqrt2+\alpha/\sqrt8$）、`MidpointTARStage`（`content` 1×1+BN+SiLU、`difference` 1×1、`gate` 1×1、`RepLocalBlock(64)`；`fused = block(C*G+D)`，返回 `(fused, D)`） |
| `model/str_tar.py` | `CHANGE_GATE_VARIANTS` 加入 `cg_mid_e_plain / cg_mid_e_rep / cg_mid_h_plain / cg_mid_h_rep / cg_mid_o_rep`（`MID_VARIANTS`）；`MultiScaleTAR.__init__` 新增 `mid_scale`；先按原 `cg` 构造四级、在 `torch.random.fork_rng()` 内仅替换第二尺度、部署时调用 `switch_to_deploy()`；校验 32 通道与 `reparam_mode=reparam` |
| `model/casa_net.py` | `mid_scale` 透传；`cg_mid_*` 时禁止 la/strain/cth/mcs 与 `legacy` 之外的 reph 臂；沿用 `(fused, difference)` 接口，不额外相加 |
| `train_CASA.py` | `--mid-scale-file`（读 `scales["2"]` 或 `lambda`）；`MIDTAR_PROTOCOL="rep_h_v8_midtar_v1"`；manifest 记录 `mid_arm/mid_layer/mid_scale/mid_scale_file`；resume 校验与恢复列表同步；`make_optimizer` 把 `tar.stage2.pt.` 置入无衰减组；`probe_arm` 区分 v8 变体 |
| `tools/calibrate_midtar.py`（新增） | 复用 `calibrate_mcs.py` 的 train 加载；先做与新层一致的局部归一（`avg_pool2d(|x|,7,3)≥1e-3`），再取第二尺度（32 通道@32²）两组特征所有分组 8 维范数的 Q95，$\lambda=1/(\mathrm{Q95}+10^{-8})$，输出 `scales["2"]`、`lambda` 与统计 |
| `tools/diagnose_midtar.py`（新增） | v7 `diagnose_cth_v7.py` 的 v8 版：按 batch 的梯度统计（`tar.stage2.pt/content/difference/gate/block` 分组、mean vs rms 分开）、可选 `--baseline` 的逐像素转变计数、错误分桶（边界 2px 带、内部、小目标、无变化图）；`--synthetic` 可无数据集冒烟 |
| `tests/test_midpoint_tar.py`（新增） | 15 项：解析重建、交换对称、同图零差、局部增益稳定、运输等距与权重对称、闭式距离、三支梯度非零、折叠重载、整网部署一致、无参数/变体校验 |
| `train_scripts/CASA-RepH/Run8_MidpointTAR/`（新增） | 复用 Run7 的调度/采集脚本并改为 Run8：`jobs_P1.json`（6 臂×2 库×2 种子=24 个 8K）、`jobs_P2.json`（6 臂×2 库×3 种子=36 个 40K）、`run_one.sh`（`--tar-variant` 与 `--mid-scale-file`）、`upload.py`；已上传冻结 runtime `v8-midtar-d23fb23a10fa`，服务器侧完成两库校准、D0 与 S0 试跑（见 §6） |

## 2. 仿真设计（S1–S5）

全部 CPU、`torch.set_num_threads(2)`、PyTorch 2.9.0。脚本在
`models_RepH/Simulation/MidpointTAR/`，`python run_all.py` 可一次复现。

- **S1 几何恒等（121 项）**：$\lambda\in\{0.25,0.5,1,2\}$ 下提升/中点/半差/归一化切向
  场、交换对称、相同输入 $D=0$、$[M,V]=0$、重建两期提升坐标、局部增益稳定性、
  运输等距（切向正交、范数守恒、权重 $c$ 对称）、距离闭式与 `asinh` 一致性、批量
  缩放共享（$T$ 与 content 输入关系）。
- **S2 一阶/梯度（26 项）**：以 $\varepsilon^2$ 截断的解析判据检查共享 boost/rotation
  生成元在恒等点的一阶项（应为 0，二阶非零），对称度量扰动一阶可见，v7 度量对称/
  反称对照，V8 三支核（$k/\eta/\alpha$）梯度非零且与有限差分一致，$\eta$ 线性坡道
  抵消、成对二次项非零，$B$ 求和恒等，层交换与同图零差。
- **S3 数值稳定性（325 行，FP64/FP32）**：稳定公式（`midpoint_half_displacement`
  的合成式）、朴素公式（逐项）、$q$ 泰勒式（$q<10^{-4}$ 时 $4q-\tfrac43q^2+\tfrac{32}{45}q^3$）、
  范数下限 $1\text{e-}3$、$\rho\in\{0,0.5,1\}$、$\lambda\in\{0.05,\ldots,8\}$、
  折叠（理想 plain + $k^\star$）与权重误差；记录合法性、重建误差、非有限值。
- **S4 附录 A 复现（67 行）**：三族（e/via_o/h）init=0、swap=0、同图 $D=0$、FP32 折叠、
  参数量、梯度范数、FP64 核折叠；整网 `cg→mid` 替换（256² 与 128²）logit/prob/翻转/
  交换差；负对照（via_o、E、缩放、仅门控、去空间核）与 manifold 模式。
- **S5 附录 B 复现（16 行）**：4096 邻域、$\rho\in\{0,0.8\}$、$\lambda\in\{0.25,0.5,1,2\}$、
  FP64/FP32，H/H-O/E 三路径相对差与精度指标。

## 3. 结果

### 3.1 与方案自报读数对照（全部一致）

| 检查 | 方案 §6.3 / 附录 | 本次复现（S4/S5） |
|---|---:|---:|
| 三族 init 差 / swap 差 / 同图 $D$ 最大 | 0 | 0 / 0 / 0 |
| 三族 FP64 切向核折叠差 | $\le 4.45\times10^{-16}$ | 2.22e-16 / 4.44e-16 / 3.33e-16（e/via_o/h） |
| 三族 FP32 层折叠差 | H 层 $\le 7.16\times10^{-7}$ | e 1.91e-6 / via_o 8.34e-7 / h 7.15e-7 |
| 第二层参数 训练/plain/部署 | 22,326 / 22,306 / 19,296 | 22,326 / 22,306 / 19,296 |
| 整网参数 cg / mid-rep（训练/部署） | 2,093,461/2,043,842 · 2,093,321/2,043,682 | 2,093,461/2,043,842 · 2,093,321/2,043,682 |
| H 层 $k/\eta/\alpha$ 梯度范数 | 0.01661 / 0.01659 / 0.01655 | 0.016613 / 0.016589 / 0.016552 |
| 整网替换第二层（256²）logit / prob / 翻转 | 2.39e-6 / 2.69e-7 / 0 | 2.38e-6 / 2.68e-7 / 0 |
| manifold 模式四级 logit 差 / 形状 | 1.91e-6 / `[1,1,256,256]` | 1.91e-6 / `[1,1,256,256]` / 翻转 0 |
| 交换整网 logit 差（仅换第二层） | 3.687 | 3.687（256²）、4.44（128²） |
| 负对照：via_o / E / 缩放 $D$ / 缩放 fused / 去空间核 | 0.306% / 5.18% / 0 / 59.92% / 21.36% | 0.306% / 5.18% / 0 / 59.92% / 21.36% |
| FP64 重建第一期提升坐标 | 1.89e-15 | 1.89e-15 |
| 附录 B H↔H-O（ρ=0，λ=.25/.5/1/2） | 0.155/0.522/1.316/2.207% | 0.155/0.522/1.316/2.207% |
| 附录 B H↔H-O（ρ=0.8） | 0.030/0.103/0.285/0.564% | 0.030/0.103/0.285/0.564% |
| 附录 B H↔E（ρ=0） | 0.427/1.446/3.688/6.303% | 0.427/1.446/3.688/6.303% |
| 附录 B H↔E（ρ=0.8） | 0.366/1.231/3.120/5.350% | 0.366/1.231/3.120/5.350% |
| 附录 B 折叠最大差 FP64 / FP32 | 3.33e-16 / 1.79e-7 | 3.33e-16 / 1.79e-7 |
| 附录 B 正交残差 / 平方范数误差（FP32） | 3.58e-7 / 3.28e-7 | 3.58e-7 / 3.28e-7 |

说明：S4 整网替换用的 `s` 是默认 `rep=True` 的 H 层，故整网计数对应文档 Rep 行；
Plain 行 = Rep 行 − 20（$\eta$ 16 + $\alpha$ 4）。

### 3.2 其它读数

- **S1**：121/121 通过。最大误差：重建 A 1.78e-13、重建 B 1.74e-13、`asinh` 距离恒等
  3.55e-14、交换 0、相同输入 $T$ 与“bloc k 输入”一致 6.22e-15；批量缩放下范数不变性
  3.55e-15。
- **S2**：26/26 通过。共享 boost/rotation/boost+rot 生成元一阶 1.42e-10 / 7.11e-11 /
  1.07e-10（阈值 1e-9），二阶 32.2 / 56.9 / 110.0；对称扰动一阶可见 32.9；V8 核
  $k/\eta/\alpha$ 与有限差分差 5.3e-14 / 1.9e-13 / 1.6e-13；$\eta$ 线性坡道抵消 0，
  成对项 2.0；$B$ 求和恒等 8.3e-17。
- **S3**（0 失败）：FP64 合法性最差 4.26e-14（$\lambda=8$）、重建 1.07e-14、朴素重建
  2.91e-13；FP32 合法性 1.18e-5、重建 3.77e-6、朴素中点误差 6.39e-5、朴素重建
  1.34e-4（稳定式约 2–3× 优）、层折叠 y 4.77e-7 / $D$ 2.98e-8、权重误差 4.4e-16。
- **重算口径**：S4 的整网折叠是经 `switch_to_deploy()`（其 `RepLocalBlock` 重建为
  float32 conv）在随机初始化 `cg` 权重 + H 层下测得；真实训练臂的折叠一致性由
  方案 §7.2 的 `strict_fold_precision` / 完整 val 另行检查，本次未做。
- **测试**：`tests/test_midpoint_tar.py` 15 项通过；`pytest tests -q` 全仓 118 项通过
  （含 v7 MCS、v6 CTH 等）；`diagnose_midtar.py --synthetic` 冒烟通过（mid_kernel
  梯度 0.0085、content 0.095、difference 0.104、gate 0.035、block 1.22，分桶 CSV 已写）。

### 3.3 结论性判断

- **成立**：中点/切向半差分解、直接运输的相似权重与等距性、三支解析折叠、参数账本
  与文档一致；在恒等点共享生成元确实一阶不可见，说明若只训练同构生成元不会得到
  一阶收益，必须学习非等距相对位移（本实现的 $k/\eta/\alpha$ 与局部归一）。
- **数值稳健**：稳定合成式在 $\lambda$ 从 0.05 到 8、$q$ 极小到 $10^{-12}$ 时仍保持
  FP64 $10^{-14}$、FP32 $10^{-6}$ 量级；无需对 $s$ 与 $q$ 做特殊截断之外的处理。
- **敏感度**：负对照显示空间核（去核改 21.36%）、E 路径（5.18%）与缩放归一（融合输出
  改 59.92%）都对输出有实质影响；直接运输相对经原点只差 0.306%（随机特征），这与
  方案 §7.1/附录 B 的判断一致，P1 必须保留 H-O 对照，否则无法区分路径贡献。
- **局限**：上述全为随机初始化与随机特征，$\lambda$ 为常数（0.25 或扫描值），没有
  real-feature 校准和训练；哪些收益来自局部归一、哪些来自中点结构，需 P1 的真实
  对照与 §7.4 的干预实验才能回答。

## 4. 未执行与风险提示

1. **服务器训练未启动**：两库真实尺度已由 `calibrate_midtar.py` 校准（LEVIR
   0.133779、SYSU 0.138383）；P1（24×8K）、P2（36×40K）未启动，因为 D0 未过放行
   判据（见 §6）。
2. **S0 已在试跑产物上验证**：LEVIR 真实批次 cg/H-Rep 试跑产物通过独立
   `deploy_check_midtar.py` 全量 val 验收（最大概率差 ~1.8e−6 ≤2e−4；H-Rep 局部
   FP64 折叠 3.33e−16 ≤1e−12）；§7.2 要求的完整梯度拆分与实际分割损失干预实验
   仍需在 P1 启动前补跑。
3. **D0 已执行但未通过**：在 Run7 `none` 冻结特征上，SYSU 加入 $B$ 后 AP 仅
   +0.0001（置信区间跨 0，远低于 +0.2pp），LEVIR 略降，H/H-O/E 三条路径均无增量；
   C/D 探针与语义解耦检验尚未做（需训练得到新层后）。
4. **`switch_to_deploy()` 的 dtype 注意**：它新建的 `RepDW3/RepPW1x1` 为 float32；
   若要在 FP64 下严格比较折叠，请用「plain 层 + 折叠核 $k^\star$」或先 `.double()`
   再重建，避免把 dtype 差异误判为折叠误差（S3 即按此处理）。
5. **状态**：本地修复已提交（`01509c9`、`acff67a`、`d6c5a57`）；`models_RepH/README.md`
   已加 v8 条目（见提交记录）。

## 5. 上机前复核与训练建议（2026-12-16）

**建议保留当前 Midpoint-TAR 结构，先上机做校准、D0 和 S0，暂缓整批启动 P1。** 六臂均能在本地完成一次梯度更新和部署折叠。直接启动 24 个任务的主要风险集中在 Linux 启动、尺度文件、断点恢复和结果采集。§0–§4 记录原始仿真结果，涉及 S3 精度、诊断可用性和上机条件时以本节为准。

### 5.1 本地实测覆盖到了哪里

用两种方式检查了训练入口和实际模型。

- **训练入口**　用临时构造的双时相图像对（train、val 各 2 对）跑通校准、`cg` 和 `cg_mid_h_rep` 的单步训练、val 选模、保存与折叠。两个臂的主图最大概率差分别为 5.96e−8、2.09e−7，翻转均为 0。用同一批产物调用诊断脚本，默认文件名读取失败。给 H-Rep 指定 CG 基线时，按候选结构加载基线也会失败。
- **六臂同输入对照**　在 CPU FP32 上用注册入口构造整网，种子 2333，随机初始化，`module=none`。输入为两对 256² 合成 RGB 图，在第二期替换一个矩形区域。五个新臂统一取 $\lambda=0.25$。调用项目 `training_losses` 和 `make_optimizer`，反向并更新一步，再以 `eval()` 和 `strict_fold_precision()` 对比原网与部署网。

| 实验臂 | 更新后四级最大概率差 | 主图翻转像素 |
|---|---:|---:|
| CG | 5.96e−8 | 0 |
| E-Plain / E-Rep | 各 2.68e−7 | 各 0 |
| H-Plain / H-Rep | 各 2.38e−7 | 各 0 |
| H-O-Rep | 2.38e−7 | 0 |

H-Rep 的编码器首卷积、内容投影、差异投影、门控投影梯度范数分别为 55.49、0.1847、0.0887、0.0208，$k,\eta,\alpha$ 分别为 0.00505、0.00492、0.00487。更新后同时置零这三组核参数，主图最大概率变化为 **8.64e−7**。该样本能检测到邻域支路，但影响很小。§3 的 21.36% 是局部干预读数，不能据此推断主图会改变相同比例。

### 5.2 模型判断与改进重点

[第二尺度实现](../../../Code/model/layers/midpoint_tar.py)保留了 TAR 的内容与差异两路。$C$ 接收原始均值和归一化后的中点坐标，$A=|r|$ 保留中心差异，$B=-r\odot z$ 表达中心与邻域的方向关系。$D$ 由 $[A,B]$ 无偏置投影得到，同时参与门控和直接相加。第二尺度交换两期时 $r,z$ 同时变号，$A,B$ 不变。其余三个尺度仍保留有序输入，整网交换差非零符合当前结构。**交换对称和同图零差可以证明，内容与变化的语义解耦还需要真实特征探针。**

**三支展开改变了优化过程。** 每组 13 个训练参数折为 8 个邻域权重，四组共减少 20 个参数。输入相关的中点、权重与平行移动仍在部署图中。对于同一损失，记 $g_i=\partial L/\partial k_i$，则每组都有

$$
k^\star_i=k_i+\frac{\eta_{i\bmod4}}{\sqrt2}+\frac{\alpha}{\sqrt8},
\qquad
\frac{\partial L}{\partial\eta_j}=\frac{g_j+g_{j+4}}{\sqrt2},
\qquad
\frac{\partial L}{\partial\alpha}=\frac{\sum_{i=0}^{7}g_i}{\sqrt8},
\quad j=0,\ldots,3.
$$

三种 Rep 臂的梯度恒等式最大残差为 9.32e−10 以内。三个梯度非零说明计算图连通，不能据此认定学到了三种独立信息。对普通 SGD，展开对反向偏移之差、对向成对且全局零均值的分量、全环常量分量分别产生 **1、2、3 倍**的有效步长。项目使用 Adam，各参数独立归一化，实际倍率需实测。建议按固定训练步记录 $\|\Delta k^\star\|$、成对分量和全环均值，同时记录去掉 $B$ 后主图 logit 与错误区域的变化。若 Rep 只在早期领先，再给 Plain 单独匹配核更新量，区分收敛加速与最终精度收益。

干预应放在融合之前。令 $B=0$ 后重算 $D,G$ 可测邻域贡献，令 $G=1$ 可测门控贡献，固定原 $G$ 并去掉直接相加的 $D$ 可测直连贡献。`module=none` 只消费融合结果，事后缩放返回元组中的 $D$ 不影响主图。优先做这三项干预，现阶段保留 H、H-O、E 和 Plain 对照。

### 5.3 仿真判据需要修订的地方

| 项目 | 复核结果与建议 |
|---|---|
| [S1](../../../Simulation/MidpointTAR/s1_geometry.py) 与 [S2](../../../Simulation/MidpointTAR/s2_first_order.py) | 121/121 和 26/26 的现有判据通过。S2 的二阶量来自线性截断 $I+\varepsilon A$。对真正的 Lorentz 生成元，共享 $\exp(\varepsilon A)$ 在所有阶都保持双曲距离。二阶非零反映截断误差，不能解释为精确共享等距变换会改变距离。 |
| [S3](../../../Simulation/MidpointTAR/s3_stability.py) 的采样 | 这里的 $\rho$ 是组范数 0.3、1、3，两期等半径，未充分覆盖径向差异。$q$ 泰勒扫描从 $10^{-8}$ 起，属于距离读出的辅助验证。补入异半径、近重合、单期近零及真实 train 的 Q95/Q99 样本，优先测 v8 实际经过的 $M,s,w,B,D$。 |
| S3 的判定 | `M_err` 和 `s_err` 已写入 CSV，但未纳入失败判定。原表 FP32、$\rho=3,\lambda=8$ 时 `s_err` 为 2.39e−5，超过脚本中 2e−5 的绝对误差参照。原 `w_err` 把 $M$ 转为 FP64，并对同一个截断后的内积比较两种等价表达，4.44e−16 只能说明公式一致。 |
| [S4](../../../Simulation/MidpointTAR/s4_appendix_a.py)、[S5](../../../Simulation/MidpointTAR/s5_appendix_b.py) | 67 行和 16 行是输出记录数。S4 手工替换层，S5 使用独立的标量邻域能量。建议给数值恒等式和有限性加失败判定，并让 `run_all.py` 透传失败。H 与 H-O 差异大小属于观察量，另用正式入口的实际 $B,D$ 和主图复核。 |

**S3 补测。** 同一份已舍入的 FP32 输入分别做 FP32 和 FP64 前向，按 `fields` 中的 $s=\|v\|^2$ 和 `offsets` 的八个真实邻居计算 $w=2/(1+[M_j,M_i])$。表内为三个组范数下的最大绝对差。

| $\lambda$ | $M$ | $s$ | $w$ |
|---:|---:|---:|---:|
| 0.25 | 1.65e−7 | 2.23e−8 | 2.38e−7 |
| 8 | 1.02e−6 | 2.29e−5 | 3.81e−6 |

全网格 $w$ 最大误差为 4.77e−6，出现在 $\lambda=4$。$\lambda=8$ 时 $s$ 的最大归一化误差 $|s_{32}-s_{64}|/(1+|s_{64}|)$ 为 2.12e−7。建议同时报告绝对误差和归一化误差，非有限值直接判失败。现有结果支持保留稳定公式，尚无依据增加截断或改变曲率。中间量误差与部署概率差使用各自的判据。

### 5.4 上机前怎么改

**先处理启动和恢复。** [Run8 调度目录](../../../../train_scripts/CASA-RepH/Run8_MidpointTAR/)的任务定义正确。P1 为 6 臂 × 2 库 × 2 种子，共 24 个 8K 任务，P2 为 6 臂 × 2 库 × 3 种子，共 36 个 40K 任务。两份清单内均无重复组合。

| 优先级与文件 | 当前影响 | 修改建议 |
|---|---|---|
| 启动前 · `run_one.sh`、`upload.py` | 本地工作树首行为 `#!/bin/bash\r\n`。上传脚本直接传原始字节，调度器用 `Popen` 直接执行，Linux 会把回车读进解释器路径。上传脚本还会先删除远端同名 Code，未按项目要求冻结源码和生成两份清单。 | 在新 staging 目录中将 shell 脚本写成 LF，确认首行、可执行位及 `bash -n`。打包本轮 Code 和调度脚本，排除缓存，生成逐文件 SHA-256 的 `runtime_manifest.json`、`source_manifest.json`。沿用项目远端工具传至新目录，保留旧 runtime，远端命令失败立即停止。 |
| 启动前 · `pipeline.py` | 调度器读取 `REPH_ROOT`，子脚本读取 `ROOT`，自定义路径时可能分流。默认 GPU 0 双进程，启动前不检查两库尺度。若都缺失，P1 的 20 个新臂任务无法训练。 | 启动时明确传入 `ROOT=str(ROOT)` 和 `STAGE`，一次确认数据列表、预训练权重、解释器和两份尺度。先用单进程、正式 batch 32 测 H-Rep 的训练与验证峰值显存、每步耗时，再按实测安排并发。 |
| 启动前 · `pipeline.py`、`run_one.sh` | 固定 `attempt01` 且不传 `--resume`，中断后存在 `last.pth` 会被训练器拒绝。失败记录为字典，部分判断却用字符串键，重试成功也可能遗留 FAILED，最终失败仍返回退出码 0。 | 配置相同且有有效断点时显式续训，重新训练则开新 attempt。历史失败保留，按任务键和当前有效产物计算缺项。恢复时先接管在跑任务，完成条件核对配置和结果，缺项或失败返回非零退出码。 |
| 校准前 · [calibrate_midtar.py](../../../Code/tools/calibrate_midtar.py)、[train_CASA.py](../../../Code/train_CASA.py) | 脚本先分组求 Q95、取倒数及限幅、再求均值，与方案的合并 Q95 不等价。输出主键 `scales["2"]` 可读，辅助字段写 `lam`、读取却找 `lambda`。仅凭层号会接受其它数据集或 v7 的尺度。 | 采用方案定义。每库固定 train 前 1024 对，两期四组局部归一化范数合并，令 $Q_{95}$ 为 `torch.quantile(norms.flatten(), 0.95)`，取 $\lambda=1/(Q_{95}+10^{-8})$。保留逐组统计，统一用 `scales["2"]`。读取时核对数据集、train、层号和特征索引均为 2、归一化与校准方法、有限正值。同库所有新臂和种子共享一份。 |
| 首次试跑前 · `train_CASA.py`、[casa_net.py](../../../Code/model/casa_net.py) | 实测 CG 写入 v6 协议、日志显示 v5，五个新臂使用 v8。manifest 记录 `cudnn_tf32=True`，实际关闭。直接调用 `CASANet` 时，非 legacy 的 `reph_arm` 可先进入另一条 TAR 路径，绕过新臂互斥判断。 | 由 Run8 入口为六臂明确指定同一实验协议，保留各自 `tar_variant`，旧轮次协议保持原值。精度字段读取实际后端状态。将直接构造的互斥校验移到分支选择之前，与命令行一致。 |

**再修诊断和汇表。** 这些问题会使训练正常结束后仍无法回答双曲解耦是否有效。

1. **按实际权重重建模型。** [diagnose_midtar.py](../../../Code/tools/diagnose_midtar.py) 的 `--run-dir` 应指向 `checkpoints/<阶段>/<库>/<臂>/seed…/steps…/attempt01/`，默认读取 `run_manifest.json` 和 `best_model.pth`。基线从自身权重目录读取清单，双方分别构造并严格加载。CG 与 H-Rep 结构不同会报错，E-Rep 与 H-Rep 参数形状相同则可能静默跑错几何路径。以 CG 对 H、E 对 H 两组实际产物验收。
2. **补全误检统计。** 当前含变化图的边界、内部和小目标桶全部落在正标签内，FP→TN、TN→FP 必然为零。增加全图桶，用半径 2 的膨胀减腐蚀得到双侧边界，分别统计内部和外部背景。小目标按 train 四连通域面积 Q25 定义，替换固定 64，连通域放到 CPU 批量处理。小目标可与边界重叠，总量按全图统计。默认仅看 8 批 train，`--batches 0` 目前会立即退出。改为 0 遍历全量，正式诊断使用完整 val，逐图保存四种转变、TP/FP/FN 和样本名。
3. **拆开梯度与部署检查。** 诊断把三支合在 `mid_kernel`，按参数累加的范数也不能直接解释为均值。分别输出 $k,\eta,\alpha$ 及投影层的梯度范数和 RMS。`verify_deployment` 当前只取首个 val 批次的一张图，以主图概率判定。增加独立 S0 入口，在同一批输入上比较原网、折叠网、严格重载的部署网，逐级汇总最大 logit 差、概率差和翻转位置，记录训练与部署参数量、buffer、显存和耗时。
4. **按种子配对。** `collect_p1.py` 默认只读 2333，另跑 2334 会覆盖默认文件。`plot_p1.py`、`make_table.py` 也要保留种子维度。两阶段都从 jobs 清单逐项读 `run_manifest.json` 与 `val_probe_result.json` 的 `deploy_check`，列明缺失项。按同库、同种子、同步数配对，先相减再汇总。`collect_p2.py` 同时给出有效配对数和每对读数，避免缺失任务被静默跳过。除 CG 外，必须分别比较 H-Plain、E-Rep、H-O-Rep。

### 5.5 放行顺序与决策

**第一步，真实特征筛查 D0。** 校准使用统一初始编码器，探针使用同一套冻结的已训练 CG 特征。train 拟合、val 报告。比较 `基线 logit + A`、`基线 logit + A + B`、去方向的幅值对照和随机翻转邻居方向，分别测 H、H-O、E。沿用[方案 §7](RepH_v8_双曲结构重参数化复盘与中点切向场方案.md)的建议，优先看 SYSU 加入 $B$ 后 AP 是否提高至少 0.2 个百分点、同召回率 FP 是否下降，并报告 LEVIR 代价。若三条路径都没有增量，先定位对应错位、权重过小或 $B$ 被门控削弱。训练得到新层后，再用等容量的 $C$、$D$、$C+D$ 探针及单期增益、局部阴影、1–2 像素错位检验语义解耦。

**第二步，真实数据工程验收 S0。** 在独立试跑目录做真实批次更新，检查共享层初值、Plain/Rep 初始输出、实际损失梯度和三项干预。要求局部 FP64 折叠误差不超过 $10^{-12}$，完整 val 的四级 FP32 最大概率差不超过 $2\times10^{-4}$，记录二值翻转位置并核查异常。先用一对 CG/H-Rep 产物完整跑通诊断及采集，再覆盖其余四臂。试跑权重与 P1 初始权重分开。

**第三步，P1 决定是否长训。** D0 支持方向信息、S0 通过后再发 24 个 8K 任务。SYSU 两种子上，H-Rep 相对 CG、H-Plain、E-Rep 的平均 F1 差均为正，目标错误桶改善，且 LEVIR 相对 CG 不低于 −0.3 个百分点，再进入 P2。H 与 H-O 持平时保留路径对照。P1、P2 均用 val 选模和报告，锁定方案后再独立评估 test，保存完整 `TEST RESULTS` 和逐图 TP/FP/FN。

**当前边界。** 本地实测覆盖本地 CPU、合成输入和一步优化；服务器侧已完成真实尺度校准、D0 与 S0 试跑（见 §6）。D0 未通过，S0 工程验收通过；真实精度收益仍待 P1/P2 实测，目前尚不足以认定 v8 优于 CG。

### 5.6 本轮修复与本地验证（2026-12-16）

按 §5.3、§5.4 完成本地修复；本轮未改主线 `models/`，未启动 Run8 的 P1/P2。服务器侧执行记录见 §6。

**代码与脚本**

- **启动与恢复。** `run_one.sh` 改为 LF 并以 `--protocol` 统一传入实验协议，支持可选 `--resume`；`upload.py` 生成内容寻址的 `staging/v8-midtar-<sha12>`，写入逐文件 SHA-256 的 `runtime_manifest.json`、`source_manifest.json` 和确定性 `tar.gz`，不删除旧 runtime；`pipeline.py` 向子任务显式传 `ROOT`/`STAGE`，启动前检查任务清单、runtime 清单、数据列表、预训练权重、解释器、两份尺度，要求实验协议一致，`failed` 统一为字典，支持接管运行中任务、按有效断点续训、新 attempt 重试、`P1_DONE`/`P1_FAILED` 标记和非零退出，双槽前必须存在 `gpu_measurement.json`；新增 `measure_gpu.py` 记录正式 batch 32 下 H-Rep 的每步耗时与峰值显存。
- **校准与协议。** `calibrate_midtar.py` 改为每库固定 train 前 1024 对，合并两组四组局部归一化范数后用 `torch.quantile(..., 0.95)` 求 $Q_{95}$，取 $\lambda=1/(Q_{95}+10^{-8})$，保留逐组统计并统一写 `scales["2"]`；`train_CASA.py` 读取尺度时核对数据集、split=train、层号与特征索引均为 2、归一化、校准方法、有限正值，Run8 六臂经 `--protocol` 统一写 `rep_h_v8_midtar_v1` 并保留各自 `tar_variant`，精度字段从真实后端状态读取，直接构造 `CASANet` 的互斥校验前移到分支选择之前。
- **诊断与验收。** `diagnose_midtar.py` 改为从 run 目录默认读取 `run_manifest.json`/`best_model.pth`，基线与实验模型分别构造并严格加载，补全图、膨胀减腐蚀双侧边界及内部/外部背景桶，按 train 四连通域面积 Q25 定义小目标，`--batches 0` 遍历全量并逐图保存四种转变、TP/FP/FN 和样本名，梯度拆成 $k,\eta,\alpha$ 与投影层分别输出范数和 RMS；`verify_deployment` 记录原网/折叠/严格重载三级及逐尺度差异；新增 `deploy_check_midtar.py` 作为独立 S0 入口，比较同一批输入上的原网、折叠网、严格重载部署网，检查局部 FP64 折叠、完整 val 四级 FP32 最大概率差、翻转位置，以及参数量、buffer、显存和耗时。
- **汇表与绘图。** `collect_p1.py`、`collect_p2.py`、`make_table.py`、`plot_p1.py`、`plot_p2.py` 改为从 jobs 清单逐项读取 `run_manifest.json` 与 `val_probe_result.json`，保留种子维度，列明缺失或无效原因并默认非零退出（仅显式 `--allow-missing` 时继续）；配对差按同库、同种子、同预算先逐种子相减再汇总，分别比较 CG、H-Plain、E-Rep、H-O-Rep 四个基线；P2 输出有效配对数与每对读数。
- **仿真判据。** S2 显式验证真正共享的 $\exp(\varepsilon A)$ 在所有阶都保持双曲距离，线性截断 $I+\varepsilon A$ 的二阶项单独命名为 `second_order_nonzero`；S3 对同一份已舍入 FP32 输入分别做 FP32/FP64 前向，实测 v8 经过的 $M,s,w,B,D$ 及 stage 折叠，补入异半径、近重合、单期近零以及覆盖真实 train Q95/Q99 尺度水平的样本（邻域常量仍为合成），并把 `M_err`、`s_err` 等纳入失败判定；S4、S5 为数值恒等式和有限性加入 PASS/FAIL 判定及非零退出；`run_all.py` 任一步失败即返回非零。

**本地验证结果**

- `python -m pytest models_RepH/Code/tests -q`：118 passed（含 `test_midpoint_tar.py` 15 项）。
- `python models_RepH/Simulation/MidpointTAR/run_all.py`：S1–S5 全部通过。S2 42 行、S3 591 行、S4 76 行、S5 16 行，`failed=0`。S3 的 FP32 最大归一化误差：`M` 1.64e−7、`s` 2.12e−7、`w` 2.38e−6、`stage_y` 9.10e−7；S5 的 FP64 最大正交残差 6.66e−16、FP64 折叠能量误差 3.33e−16、FP32 正交残差 3.58e−7，全部通过判据。
- `python -m unittest train_scripts/CASA-RepH/Run8_MidpointTAR/test_run8_scripts.py`：7 项通过，覆盖任务清单校验、staging 清单与确定性哈希、完成判定（协议与部署阈值）、缺失任务非零退出、种子维度汇表与四类配对差、preflight（错误尺度、缺少显存记录被拒）、假 runner 端到端调度（续训失败后开新 attempt、`attempt01` 失败后重试成功）。
- `bash -n run_one.sh`（Git Bash）：通过，文件无 CR 字节。

## 6. 服务器执行记录（2026-12-16）

服务器工作目录 `/home/yqwang/outputs/CASA-CD/CASA-RepH/Run8`，仅使用 GPU1，
数据 `/share_datasets/CD/<ds>`，预训练权重
`/home/yqwang/projects/CASA-CD/pretrained_weight/mobilenet_v2-b0353104.pth`，
解释器 `/home/yqwang/miniforge3/envs/lsrep/bin/python3`。

- **冻结 runtime**：提交 `acff67a`（新增 `tools/probe_midpoint_d0.py`，修复
  `deploy_check_midtar.py` 两处 dtype/索引问题）与 `d6c5a57`（`upload.py` 所有
  生成清单与 `SHA256SUMS` 以 LF 写入；此前首次上传因 Windows CRLF 失败）。
  `upload.py` 成功上传并冻结 `runtime/v8-midtar-d23fb23a10fa`（99 文件，
  `runtime_manifest_sha256=6e971077e9cf088721bb1fc697b354eb88668f3329e933e38b1a628d7d0a3ba7`），
  `runtime_current.json` 指向该目录。
- **真实特征校准（`calibrate_midtar.py`，train 前 1024 对，路由到 GPU1）**：
  LEVIR-CD-256 scale `0.13377898931503296`（Q95 `7.475015163421631`）；
  SYSU-CD-256 scale `0.13838310539722443`（Q95 `7.226315498352051`）。
  产物 `scales/<ds>.json`，日志 `logs/calibrate/<ds>.log`。
- **D0（Run7 `none` / `tar_variant=reparam` 冻结特征，train 256 图×512 像素，
  val 256 图×2048 像素，固定核 k=16/256、η=0、α=0）**：

  | 数据集 | 探针 | AP | F1 | sameRecallFP/img |
  |---|---|---|---|---|
  | SYSU | logit | 0.8718 | 0.7861 | 72.61 |
  | SYSU | logit+A_h | 0.8719 | 0.7864 | 72.23 |
  | SYSU | logit+A_h+B_h | 0.8719 | 0.7857 | 72.89 |
  | SYSU | logit+A_o+B_o | 0.8719 | — | 72.90 |
  | SYSU | logit+A_e+B_e | 0.8718 | — | 72.96 |
  | LEVIR | logit | 0.9613 | 0.8960 | 5.59 |
  | LEVIR | logit+A_h | 0.9599 | 0.8959 | 5.75 |
  | LEVIR | logit+A_h+B_h | 0.9592 | 0.8949 | 6.04 |

  bootstrap（image-paired，50 次）：SYSU `logit+A_h → logit+A_h+B_h` AP 差
  −0.00001（95% CI [−0.0008, 0.00067]），F1 差 −0.00066；LEVIR AP 差 −0.00074。
  **结论：D0 放行判据（SYSU AP 提高 ≥0.2pp 且同召回 FP 下降）未通过**；H、H-O、
  E 三条路径均无增量（Bflip 在 SYSU +0.0009 但 CI 宽），LEVIR 略降。探针权重范数
  显示 B 组系数很小（logit 2.66/4.18，含 B 2.73/4.20）。报告
  `analysis/d0/<ds>/report.json` 与逐图 CSV，日志 `logs/d0_<ds>.log`。
- **S0 工程验收（GPU1，batch 32，完整 val）**：
  - 基线 Run7 `none`（LEVIR 1024 图 / SYSU 4000 图）：原网 vs 折叠网、折叠网 vs
    严格重载网；折叠网与重载网逐级完全一致（0），原网 vs 折叠网主图最大概率差
    LEVIR 3.16e−6、SYSU 2.44e−6（≤2e−4），四级翻转 LEVIR 1 个、SYSU 19 个
    （均在阈值边界），通过；`fp64_fold` 因无 midpoint 核跳过。
  - 真实批次试跑产物（`trial/s0/LEVIR-CD-256/<arm>`，`--module none
    --decoder-variant reparam --protocol rep_h_v8_midtar_v1 --batch-size 32
    --seed 2333 --selection-split val --val-only --max-steps 2`，实际 222 steps =
    1 epoch）：cg（F1 0.81795，日志 `[MODE] rep_h_v8_midtar_v1_cg`，参数
    2.093461M）与 cg_mid_h_rep（F1 0.80700，`[MODE]
    rep_h_v8_midtar_v1_cg_mid_h_rep`，参数 2.093321M）均保存
    `arch.json/best_model.pth/last.pth/run_manifest.json`。
  - 对上两产物跑全量 LEVIR S0：cg 四级最大概率差 1.85e−6，翻转 1 个（无 midpoint
    核，fp64 跳过）；H-Rep 四级最大概率差 1.85e−6，翻转 2 个，**局部 FP64 折叠
    max_abs_diff 3.33e−16（容差 1e−12，eta/alpha 已折叠移除），passed=true**；
    `folded vs reloaded` 全 0；参数账本 cg 2,093,461→2,043,842（−49,619）、
    H-Rep 2,093,321→2,043,682（−49,639）；报告
    `analysis/s0_trial/LEVIR-CD-256/<arm>/deploy_check.json`。
- **GPU 实测（`measure_gpu.py`，GPU1，batch 32，H-Rep）**：sec/step 0.0636
  （实测 epoch 0.1045 s/step），峰值 allocated 8689 MiB / reserved 9106 MiB
  （RTX 5090 32GB，torch 2.14.0+cu132），写入 `gpu_measurement.json`。
- **当前决策**：D0 未过放行判据，**不启动 Run8 P1/P2**；S0 工程验收已通过，
  双槽并发所需的显存测量已留档。后续若推进，需先定位 D0 对应错位/权重过小/B 被
  门控削弱的问题，再重新评估。当前仍不能给出 v8 的真实 F1 结论。

## 7. P1S 缩小探索（2026-12-16 晚，GPU1，种子 2333）

按用户后续指令（缩小规模 P1 探索，固定种子 2333，共 10 个任务，双槽并行），
在冻结 runtime `v8-midtar-7f9c626956c8`（提交 `904b917`，100 文件，
`runtime_manifest_sha256=284dae56e194049248669629e6eb913e88a4480bfd1be8dc7350e5f2213153d1`）
上运行 `pipeline.py --stage P1S`，仅使用 GPU1。P1S 清单见
`train_scripts/CASA-RepH/Run8_MidpointTAR/jobs_P1S.json`：5 臂
（`cg`、`cg_mid_e_rep`、`cg_mid_h_plain`、`cg_mid_h_rep`、`cg_mid_o_rep`，
不含 E-Plain）× 2 库（LEVIR/CD、SYSU/CD）× 种子 2333 × 8K，三轮协议统一
`rep_h_v8_midtar_v1 --module none --decoder-variant reparam --val-only
--selection-split val`；所有产物 `deploy_check` 通过，`test_evaluated=false`。

- **进度与产物**：17:22 启动，20:00 完成 10/10、0 失败；日志
  `logs/P1S/<ds>__<arm>__s2333__steps8000__attempt01.log`，结果目录
  `outputs/P1S/<ds>/<arm>/seed2333/steps8000/attempt01/`，权重
  `checkpoints/P1S/.../best_model.pth`。`collect_p1.py --stage P1S` 生成
  `outputs/P1S/p1s_summary.csv` 与 `p1s_means.csv`（本地备份
  `outputs/CASA-RepH/Run8/analysis/p1s/`）。
- **浅层校验**：10/10 `selection_split=val`、`val_only=true`、`test_evaluated=false`，
  协议均 `rep_h_v8_midtar_v1`，`cudnn_tf32=false`、`matmul_tf32=false`；
  实际步数 LEVIR 8214（37 epoch）、SYSU 8250（22 epoch）；参数
  cg 2,093,461、`cg_mid_h_plain` 2,093,301、各 rep 臂 2,093,321；
  fold 部署检查 `deploy_max_diff` 最大 1.311e−6（LEVIR h-plain），
  `deploy_logit_max_diff` 最大 9.537e−6，`binary_disagreement=0`×10。
- **val probe F1（best epoch，全部为 val 选模/报告，非 test）**：

  | 臂 | LEVIR val F1 | Δ vs CG (pp) | SYSU val F1 | Δ vs CG (pp) |
  |---|---|---|---|---|
  | `cg` | 0.907567 | 0.000 | 0.817832 | 0.000 |
  | `cg_mid_e_rep` | 0.909328 | +0.176 | 0.812138 | −0.569 |
  | `cg_mid_h_plain` | 0.906765 | −0.080 | 0.814466 | −0.337 |
  | `cg_mid_h_rep` | 0.908548 | +0.098 | 0.819165 | +0.133 |
  | `cg_mid_o_rep` | 0.907088 | −0.048 | 0.815183 | −0.265 |

  相对消融：LEVIR 上 H-Rep−H-Plain +0.178 pp、H-Rep−E-Rep −0.078 pp、
  H-Rep−O-Rep +0.146 pp；SYSU 上 H-Rep−H-Plain +0.470 pp、
  H-Rep−E-Rep +0.703 pp、H-Rep−O-Rep +0.398 pp。
  best epoch（LEVIR/SYSU）：CG 34/6；E-Rep 33/6；H-Plain 33/6；
  H-Rep 33/5；O-Rep 31/6。
- **全量 val 误差分解（`diagnose_midtar.py --batches 0`，H-Rep 相对 CG）**：
  - LEVIR（val 1024 图）：FP→TN 46,669、TN→FP 54,949（净 FP +8,280，增多）；
    FN→TP 47,192、TP→FN 35,251（净 FN −11,941，减少）。分桶净修正
    （FP 减少为正 / FN 减少为正）：no_change FP +1,374；boundary_inner FN
    +13,115；boundary_outer FP −14,217；interior FN −1,174；small FN +21。
  - SYSU（val 4000 图）：FP→TN 3,410,537、TN→FP 2,649,340（净 FP −761,197，
    减少）；FN→TP 2,718,028、TP→FN 3,120,268（净 FN +402,240，增多）。
    分桶：background FP +761,197；boundary_outer FP +131,580；
    boundary_inner FN −137,026；interior FN −265,214；small FN −14,240。
  - 即 H-Rep 相对 CG 在 LEVIR 主要换回边界内侧漏检、代价是外边界误检增加；
    在 SYSU 主要压低背景/外边界误检、代价是内部与小目标漏检增加。两库的
    误差桶变化方向相反，**不是一致的目标误差桶改善**。
- **判断（保留边界）**：H-Rep 是 5 臂中唯一两库相对 CG 均为正、且两库均优于
  H-Plain 与 H-O-Rep 的臂；`rep` 相对 `plain` 在 H 族两库均正，E 族不稳
  （SYSU 明显退化）。这支持「完整结构 + 平行移动」的单种子信号，但增益幅度
  （0.10–0.13 pp）与此前观察到的种子波动同量级，且 D0 仍未过、目标错误桶未
  一致改善，故**不能给出 v8 稳定优于 CG 的结论**，也不应直接进入 P2。下一步
  建议先做种子 2334 同口径确认（5 臂 × 2 库，约 2.5–3 小时，GPU1 两槽）；
  若两种子 SYSU 的三个配对差均正且 LEVIR ≥ −0.3 pp，再补全 P1 六臂并评估 P2。
