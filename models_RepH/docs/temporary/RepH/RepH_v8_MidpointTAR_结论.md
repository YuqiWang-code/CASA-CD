# RepH v8（Midpoint-TAR）实现与数学仿真结论

2026-12-16 · 方案：[RepH_v8_双曲结构重参数化复盘与中点切向场方案](RepH_v8_双曲结构重参数化复盘与中点切向场方案.md)
· 代码目录：[Code](../../../Code/) · 仿真目录：[Simulation/MidpointTAR](../../../Simulation/MidpointTAR/)

## 0. 结论速览

1. **方案 §6.1 的本地部分全部落地**：新增 `MidpointTARStage`（中点内容 + 切空间半差 +
   邻域平行移动加权），5 个变体接入 `MultiScaleTAR` 的第二尺度；`CASANet` 透传
   `mid_scale`；`train_CASA` 新增 `--mid-scale-file` 与协议 `rep_h_v8_midtar_v1`，
   记录 `mid_arm/mid_layer/mid_scale`，把 `tar.stage2.pt.*` 放入无衰减组；新增
   `tools/calibrate_midtar.py`、`tools/diagnose_midtar.py`、`tests/test_midpoint_tar.py`。
2. **本地仿真 S1–S5 全部通过**：S1 121 项、S2 26 项、S3 325 行、S4 附录 A 复现 54 行、
   S5 附录 B 复现 16 行；代码测试 15 项（全仓 118 项）通过。**所有数值与方案 §6.3/附录 A/B
   自报的读数逐项一致**（见 §3）。
3. **数学性质成立**：中点/半差是精确分解（交换对称、零差 $D=0$、可重建）；邻域运输
   保持测地线与范数（FP32 正交残差 $\le 3.6\times10^{-7}$）；三支核可精确折叠为单核
   （FP64 $\le 4.5\times10^{-16}$，FP32 整层 $\le 2.0\times10^{-6}$，整网 prob 差
   $\le 2.7\times10^{-7}$、翻转 0）；共享生成元在恒等点一阶不可见（$10^{-10}$ 量级），
   对称度量扰动可见（27 量级），与方案第 4 节的动机一致。
4. **仿真边界**：S1–S5 是随机特征、固定 $\lambda$ 的 CPU 数值验证，不含遥感数据、
   不含训练；**不能**换算成 F1。方案 §7 的 D0、S0（真实批次/完整 val 的
   `strict_fold_precision`）、P1（24×8K）、P2（36×40K）均未执行——按用户指示
   「先不要上服务器训练」，`calibrate_midtar.py` 与 Run8 脚本仅备好未上传/未运行。
5. **下一步**（若继续）：服务器上用 train 特征跑 `calibrate_midtar.py` 得到每库
   $\lambda=1/(\mathrm{Q95}+10^{-8})$，再做 S0 真实批次折叠与 val 全量检查；然后按方案
   §7.3 开 P1 六臂（CG、E-Plain/Rep、H-Plain/Rep、H-O-Rep）× 两库 × 种子 2333/2334，
   8K、val-only、`--module none --decoder-variant reparam`。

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
| `train_scripts/CASA-RepH/Run8_MidpointTAR/`（新增） | 复用 Run7 的调度/采集脚本并改为 Run8：`jobs_P1.json`（6 臂×2 库×2 种子=24 个 8K）、`jobs_P2.json`（6 臂×2 库×3 种子=36 个 40K）、`run_one.sh`（`--tar-variant` 与 `--mid-scale-file`）、`upload.py`；**尚未上传服务器、未运行** |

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
- **S4 附录 A 复现（54 行）**：三族（e/via_o/h）init=0、swap=0、同图 $D=0$、FP32 折叠、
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

1. **服务器训练未启动**（按要求）：`Run8_MidpointTAR/` 的 `upload.py`、`run_one.sh`、
   `jobs_P1/P2.json` 未上传验证；`calibrate_midtar.py` 未在真实 train 特征上运行，
   因此实际 $\lambda$ 未知（方案要求每库一个固定值）。
2. **S0 未做**：`strict_fold_precision`（FP64 局部 1e-12、整网 FP32 概率差 ≤2e-4、
   覆盖真实批次与完整 val、记录翻转位置）尚未在真实数据上验证；§7.2 要求的
   `content/difference/gate/k/eta/alpha` 与编码器梯度实际分割损失检查也未做。
3. **D0 未做**：真实错误区域的分桶、方向/强度探针、冻结特征上的 C/D 探针需数据与
   Run7 checkpoint（可在服务器按 §7.1 执行）。
4. **`switch_to_deploy()` 的 dtype 注意**：它新建的 `RepDW3/RepPW1x1` 为 float32；
   若要在 FP64 下严格比较折叠，请用「plain 层 + 折叠核 $k^\star$」或先 `.double()`
   再重建，避免把 dtype 差异误判为折叠误差（S3 即按此处理）。
5. **状态**：工作树改动尚未提交；`models_RepH/README.md` 已加 v8 条目（见提交记录）。
