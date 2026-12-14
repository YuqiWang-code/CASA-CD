# RepH v6 / Run6：CTH-Rep 跨时相双曲度量结构重参数化

## Run5 审查、遗留问题修复、数学设计、仿真、代码改造、服务器训练与迭代完整任务书

> 仓库：`YuqiWang-code/CASA-CD`；本任务依据提交 `d123f02287c3be85c0f284d71de28d6879fa9484`。研究目录为 `models_RepH/`，不修改 CASA-CD 主线 `models/`。
>
> 目标：在 LEVIR-CD-256 和 SYSU-CD-256 上验证具有真实变化判别价值、严格可折叠、部署轻量的双曲结构重参数化。输入为普通 RGB 双时相图像，256×256，全监督二值变化检测，独立验证集选模，测试集只在方案锁定后评价。
>
> 本文是下一轮的执行任务书，不是已完成实验报告。用户已经同意先修复、再研究 CTH-Rep、再依据实验迭代的路线。本文对具体接口、分组、门槛和目录作出执行层面的默认设计；若本地源码或环境与预设不符，先核对证据，再记录最小必要调整。本文不表示已经修改仓库、启动服务器或取得新模型精度。

> **执行状态（2026-12-14）**：本任务书已执行完毕。实现、仿真验收（C1–C6，133 项）、参数/效率（S14）与 P1（14 个 8K 任务，seed 2333，val-only）均已完成；结论为 NO-GO（无跨库一致增益，停在 P1，不进 P2/S12）。完整结果与复现见 `docs/temporary/RepH/RepH_v6_CTH-Rep_结论.md`。

---

## 0. 总结与执行路线

### 0.1 本轮最重要的决定

Run5 的30个40K任务已给出较可信的负向证据：原 LA-LGR 放在 TAR 输出后作为额外特征增强模块，在两个数据集上没有稳定的精度收益。停止继续延长这一旧路线的训练，不再给旧后置算子堆叠更多空间分支、RMS、李代数或 Strain 变体。

但停止的是**特定接入方式与已验证的参数化组合**，不是双曲结构重参数化这一研究目标。下一轮将作用位置前移到双时相融合之前：在原始 A/B 特征上建立共享、尺度受控的可学习 Lorentz 表示，直接计算跨时相几何距离，保留原始 TAR 的内容与差分处理能力，通过小型残差投影把几何证据提供给解码器。

主路线暂命名 CTH-Rep（Cross-Temporal Hyperbolic Re-parameterization，跨时相双曲度量结构重参数化）。它是研究代号，不宣称已有论文新颖性或精度优势。

### 0.2 必须按阶段推进

```mermaid
flowchart TD
  A[Run5 原始证据复核及 R0 修复] --> B[D1-D4 已有40K权重机制诊断]
  B --> C[M1 CTH-Rep 最小实现与数学验收]
  C --> D[S0 真实数据冒烟及独立部署验收]
  D --> E[P1 七臂 两库 8K 短训]
  E --> F{度量/变换是否有价值}
  F -->|有证据或轻微差异仍合理| G[P2 核心五臂 两库 三种子 40K]
  F -->|明确机制问题| H[I1 一次针对性迭代]
  H --> G
  G --> I{归因及实际成本是否支持}
  I -->|支持| J[P3 锁定方案 独立测试与部署]
  I -->|Strain 有明确动机| K[条件性 Strain 单变量验证]
  I -->|无独立收益| L[保留负结果 调整作用点或展开机制]
```

R0 与 D1-D4 可并行开展，但不得修改历史运行目录；M1/S0 是新训练的正确性硬门。P1 不是最后精度裁决；P2 不应再因单种子小幅波动而被跳过。Strain 修复属于必要的代码研究工作，Strain 训练是条件性任务，不混入首轮 CTH-Rep 七臂。无需再大规模重复验证旧 ILSR、LC、LR、RMS 的数学结论。

### 0.3 需要回答的科学问题

1. 对齐双时相特征中，双曲距离相比欧氏距离是否改善变化证据的区分能力？这种差异是否在真实变化、背景、弱变化和不同半径条件下存在？
2. 共享的非等距几何变换能否进一步改善该证据？若仅使用公共等距变换，理论上不能改变两时相的内在距离。
3. 在相同部署函数族、相同初始化、相同数据与训练协议下，双曲多分支展开是否比直接训练具有独立收益？这一收益是否超过欧氏对应展开的收益？
4. 能否在保持双曲点合法性和精确折叠的同时，实现真实可用的低参数、低计算、低延迟部署？

四个问题分别回答。数学正确、分支激活、几何有效、重参数化有效、部署有效是不同结论，不可相互替代。

---

## 1. Run5 审查：已知事实与可归因结论

### 1.1 对应证据

最新仓库快照报告 V4-F 全部30个任务完成：5臂×2库×3种子（2333/2334/2335），目标40K步，batch32，独立 val 选模，未访问 test。依据 `train_scripts/CASA-RepH/Run5_LorentzStrain/results/v4f_runs.csv` 原始30行及 `results/analysis_v4f.md`，不是依据图中标注或历史测试结果。服务器实际运行源码和所有日志尚需本地执行者核实，网页审查未直接登录服务器。

### 1.2 三种子验证集 F1

单位为 %，均值±样本标准差，非 test 成绩。

| 数据集 | CTRL | E-Plain | E-Rep | H-Plain | H-Rep |
|---|---:|---:|---:|---:|---:|
| LEVIR | 91.447±0.069 | 91.482±0.039 | 91.441±0.045 | 91.404±0.027 | 91.511±0.145 |
| SYSU | 80.902±0.173 | 81.111±0.485 | 80.652±0.518 | 80.804±0.383 | 80.612±0.160 |

| 配对差，pp | LEVIR mean±sd | SYSU mean±sd |
|---|---:|---:|
| H-Rep − CTRL | +0.064±0.118 | −0.290±0.273 |
| H-Rep − H-Plain | +0.108±0.118 | −0.192±0.295 |
| E-Rep − E-Plain | −0.042±0.017 | −0.459±0.843 |
| H-Plain − E-Plain | −0.079±0.066 | −0.307±0.659 |
| (H-Rep−H-Plain)−(E-Rep−E-Plain) | +0.149±0.117 | +0.267±1.118 |

H-Rep 对 CTRL 的 LEVIR 三种子差值约 +0.081/+0.173/−0.062pp；SYSU 约 −0.046/−0.584/−0.239pp。后者三组均负。H-Rep 对 H-Plain 的 LEVIR 三组 +0.183/+0.168/−0.029pp，SYSU −0.301/+0.142/−0.418pp。交互项为正并不意味着 H-Rep 高于 CTRL；SYSU 交互项波动尤其大。

结论：本轮不支持旧后置 LA-LGR 的稳定精度增益，也不支持其静态展开的跨库普适收益。E-Plain 是均值上两库都不低于 CTRL 的臂，但三种子、微小差异并不足以证明稳定收益，更不能宣称已经证实收益来自普通线性通道。

### 1.3 SYSU 的具体薄弱点

| SYSU 三种子均值 | Precision % | Recall % |
|---|---:|---:|
| CTRL | 82.95 | 78.98 |
| E-Plain | 83.73 | 78.71 |
| H-Plain | 81.69 | 79.96 |
| H-Rep | 83.64 | 77.81 |

H-Rep 相对 CTRL 的 Precision 约 +0.68pp，Recall 约 −1.17pp，三个种子的 Recall 均降低。漏检是重点诊断对象，不能据此直接断言小目标、边缘或弱变化就是漏检来源，须通过分桶实证。

最佳 epoch 索引：LEVIR 126–180，SYSU 2–36；实际40K目标按完整 epoch 取整，按现有报告分别40182/40125步（核对 manifest、数据集长度与 drop_last）。两库分别约181/107个 epoch。SYSU 所有臂包括 CTRL 都在较早时期达到最佳验证 F1，提示任务相关训练问题，不是双曲模块独有。需要追回 train/val loss、每 epoch P/R/F1、最后 epoch 结果、实际学习率、选模与重跑记录，区分过拟合、学习率、分布差异及校准变化。现阶段不要直接改共同 loss 或训练策略；若确认共同协议有问题，单独做所有臂一致的协议对照，不与几何模块同时修改。

### 1.4 Run5 实际完成与未完成项

| 项目 | 已有证据 / 限制 |
|---|---|
| 40K 三种子 V4-F | 30行完整 val 指标，5个旧 LA/CTRL 臂 |
| Strain S1/S2/S3 | 部分闭式、普通对角分支折叠、梯度和数值检查；仍存在设计与验收缺陷 |
| Strain 真实训练 V5-S | 未执行；不能认定 Strain 精度失败 |
| 尺度控制 I1、空间/低秩独立训练消融 | 未形成完整对应结果 |
| D1 | 报告包含部分真实 checkpoint 诊断；公开脚本不足以支持全部描述，且尺度索引错误 |
| 正式独立 test | 未执行 |
| 实际部署延迟、吞吐、显存 | 未完成足以支持部署优势的对照 |

原始 CSV 的30个首级概率差均在约2.74e−6以内，首级二值差异均为0。这是有限样本上的概率折叠证据，不是所有 raw logits、中间几何状态、模型重载和实际部署效率的完整证据。

---

## 2. R0：先解决 Run5 的代码与实验问题

### 2.1 R0.1 数据、日志与运行源码核对

读取仓库 `AGENTS.md`、README、`.codex/STATE.md`、`.codex/SERVER.md`（以实际存在文件为准），确认工作源码与 Run4/Run5 冻结源码。Run5 服务器路径为报告中的 `/home/yqwang/outputs/CASA-CD/CASA-RepH/Run5/`，runtime 为 `runtime/v5-strain/Code`。按各任务 manifest 追回真实 `source_code.tar.gz`、`arch.json`、训练日志、best/last 权重、实际步数和退出状态。核对30个任务是否均与 CSV 一一对应，不借用历史轮次的当前源码解释旧权重。历史运行目录只读。

确认 D1 声称的额外 Run4 seed2334 checkpoint 的实际来源。公开 Run4 `jobs_p1.json` 只含2333；如存在额外真实任务，应记录其 manifest 和运行源码，否则该行标记未核实，不能冒充正式 Run4 数据。D1 所称低秩范数、移除分支 F1、径向压缩结果须追回原始文件；未找到时以重新执行的 D1-D4 为准，不编造缺失记录。

V4-F collector 应验证完整30个唯一键、各任务实际 `strain_arm=none`、协议、requested/actual steps、seed、split、test_evaluated=false、退出状态。不得只凭文件存在认定任务完成。保留 raw JSON 和最后完整 VAL PROBE；VAL PROBE 不进入正式 test 指标表。重跑必须有独立 attempt，不能选择指标最好的一次作为结果。

### 2.2 R0.2 修复后处理工具和训练输出语义

`CASANet.forward(a,b)` 默认返回四级 sigmoid 概率；`return_aux=True` 返回 raw logits 和 auxiliary。统一实现明确接口或 `forward_logits()`，避免测试代码以变量名 logits 推断语义。

- 训练 BCEWithLogits 传 raw logits；Dice 使用 sigmoid 一次；四级 BCE+Dice 等权求和，保留现有 baseline 实际实现。
- 正式概率阈值为 `prob > 0.5`，等价 raw logit > 0；禁止重复 sigmoid、禁止 raw logit > 0.5。
- `verify_deployment()` 当前仍比较概率，修为同时比较四级 raw logits 和概率，检查有限性、四级翻转数、首级最大差以及几何中间状态。保持 `strict_fp32_fold_v1` 的首级概率 maxdiff≤2e−4 兼容口径，新增明确 raw logits 误差记录与验收；不能混报为相同指标。
- `tools/deploy_check_la.py` 当前独立版本已正确取 raw logits 后 sigmoid，但记录的是概率差；补 raw logits 差，补 `strain_arm`/`cth_arm` 架构重建，支持新目录层级、各数据集自己的 loader，不使用一个 dataset-root 检查不同库。
- `smoke_la_corrected.py` 及新冒烟一律调用真实 loss 或明确 raw logits BCE，使用真实 train batch，不以随机标签代替真实任务梯度验收。随机输入保留作数值测试。
- VAL PROBE JSON 补 `last_val_score`、best/last epoch、actual_optimizer_steps、训练参数、部署参数、部署资产、四级 fold、运行协议等；训练和验证均不访问 test。

### 2.3 R0.3 修复 D1 半径诊断

当前 `Simulation/Lorentz_Strain/d1_la.py` 的 `outs[:2]` 统计 TAR 第一、第二级，而旧 LA-LGR 在 `layers[1]`、`layers[2]` 即第二、三级。必须通过 hook 捕获实际模块输入，按 level 分开统计，不能将不同分辨率位置混为同一统计。

空间坐标模长 `r=||z||` 与单位曲率双曲测地半径 `rho=asinh(r)` 分别记录。报告 p50/p90/p95/p99/max，按场景、时相、尺度、组统计。`calibrate_scale` 不能 flatten 整图，不能用验证集拟合尺度。原 `d1_la.py` 在切换 deploy 前已计算输出但 precision 环境不同，且 `switch_to_deploy()` 原地改动后才统计 train 参数；应在 strict FP32 环境内对原模型与 deepcopy 后模型独立前向，并在转换前保存 train 账本。真实数据加载统一复用仓库 Dataset/transform，标签 `gray>=128`，不得因独立 loader 的插值/路径差异导致指标偏差。

### 2.4 R0.4 修复 Strain 的结构和数学定义

当前 `lorentz_strain.py` 有如下问题，修复实现放在新的独立类/文件或明确的新版本，不覆盖旧类语义，不改变历史 checkpoint 对应的运行定义。

| 问题 | 当前实现 | 修复 |
|---|---|---|
| 空间核 | `_zero_sum_kernel_stub` 只有中心 free，非零和 | 纯通道臂删除它；空间臂使用真实八邻域 zero-sum LGR 核 |
| Boost 时间坐标 | 构造 S=(0,tb+Ωz+...) | 使用完整 AX=(bᵀz,tb+Ωz)，再与 Strain 同基点投影 |
| TRep 失活 | `t_rep=0,t_alpha=0` | `a` 非零单位向量，`alpha=0`；真实初始化梯度及多步更新检查 |
| 无用参数 | `a[:,1:]=t_rep[:,1:]`，首维未用 | 全 d 个空间坐标参与，不创建无效参数 |
| 对照异族 | Diag Plain 与 Diag+rank1 Rep | 对角 vs 完整对称是容量消融；完整对称 Plain vs 完整对称+rank1 Rep 才是同部署族 |
| 对称矩阵组装 | `0.5*(T+T.T)` 将上三角非对角系数减半 | 显式镜像，或明确系数定义并在所有对照与账本中一致 |
| 尺度 | 只乘 S 的部分项，实际 lift 未缩放 | 真正 `Lift(s*z)`；用同一 s 的 E/H 对照；不得重复乘 s² 压低某一支路 |
| 几何数值 | 切向范数通过大数平方相减 | 局部正交切标架计算欧氏范数，FP64参考；显式检查 future 支、有限性 |
| 部署 | clone 未 detach、完整矩阵 buffer 膨胀、scale dtype | detach clone 注册持久 buffer；紧凑系数存储；明确 dtype/device 与重载骨架 |

注意：S1 当前模拟的是固定中心缩放，而不是新的 Strain 对真实空间结构的作用。它的 DenseRef 使用了同样错误的 Boost 定义，所以误差为0并不证明符合原设计。不要把修复后的 Strain 与未修复版本的历史仿真直接混用。

### 2.5 R0.5 参数、部署与实际效率账本

Run5 CSV 训练参数：CTRL 2,047,125；E/H-Plain 2,047,829；E/H-Rep 2,048,245。与报告中1.924M、训练=部署等说法冲突。以对应运行的实际模型重新计数。

旧两尺度 LA Plain 704 个训练系数、Rep 1120 个；共享空间核完整存储9（其中中心是依赖量），b=8、Ω上三角28，每组45，16组合计720个紧凑部署系数。Rep/Compact=1120/720≈1.56；按独立自由度1120/704≈1.59。必须区分独立自由度、实际持久存储的学习系数、可训练 parameter、常数/BN 统计 buffer、展开运行时权重、文件字节数。折叠后的 buffer 不得忽略；也不能将所有浮点统计 buffer 都称为可训练参数。

本轮重新实现 `count_model_assets(model, deploy)` 或等价工具：列出模块级账本，校验实际 state_dict 持久键和形状，部署实际学习系数=部署 Parameter + 由学习权重折叠得到的持久 buffer（去重）。固定几何尺度单列；BN 运行统计及索引单列；另报总 state_dict bytes。禁止为了压低参数统计将权重改成不注册的 Tensor。

### 2.6 R0.6 修复测试、校准与调度

- S3 `gradcheck` 用 `torch.func.functional_call`（或显式纯函数）替代直接给 module Parameter 属性赋值；实际初始化与随机填充分别测。仿真 ALL_PASS 必须由真实断言和退出码决定，不只 print。S2 padding invariance 不能硬编码0；用真实 impulse、不同边界和错误核位置作负对照。S1 一阶检查须覆盖 b/Ω/T 与空间核，不是只验证中心缩放；矩阵指数/等距证明不代替本模块测试。
- Strain 当前 train 入口取第一批 train 并让模型处于 train 模式进行尺度校准，消耗 sampler/augmentation 并更新 BN；下一版使用独立 eval/no_grad 校准流程，不修改待训练模型 BN、RNG 或数据顺序，校准结果在全部对应臂复用。
- `make_optimizer` 中 `la.*` 为 WD0，而 `strain.*` 落入 body_decay。新 `cth.*` 几何系数及 evidence head 的分组规则明确（几何系数 WD0；证据投影权重按所有 CTH 臂统一规则，建议与几何一并 WD0），同族 E/H、Plain/Rep 相同，不能让 WD 差异混入几何对照。若改 matched spatial step，单独实验且只改重复空间参数 lr。
- 调度器已有 seed/steps 目录，但 `run_one.sh` 固定 attempt01，pipeline 也固定 attempt01；修为统一分配并记录真实 attempt，保存失败日志，不清空历史目录。完成条件检查进程退出码+manifest+完整结果+实际步数。placement 明确物理 GPU；现有任务先查，不能重复启动或终止无关训练。锁与任务状态要防止重复启动，崩溃后核实仍活跃的子进程。
- 正式 test 脚本在训练方案锁定前不得运行。旧 `eval_locked.py` 如复用，先核对 split、重建参数和测试阈值。

R0 输出：`r0_audit.md`、`r0_checks.json`（每条检查的证据/通过/未验证/失败）、旧 V4-F 指标表补充 source/attempt/actual_steps、修复后的测试与工具。禁止将旧报告的“已修复”直接当作验收。

---

## 3. D1–D4：用已有40K权重定位真实任务问题

本阶段不需要重新训练全部30组旧模型。先利用 Run5 best 和 last（若最后权重存在），使用对应冻结源码；旧权重只用于分析，不用作新 CTH 正式训练初始化。

### 3.1 D1：真实输入、输出及局部几何响应

先对每库、每个核心臂和三个种子提取正确实际 LA 接入尺度（32×32、16×16）。首轮可用固定 train 256 对、val 128 对（不足则全部），按名单预先确定或固定随机种子抽样，覆盖有变化和无变化场景，不按某模型的好坏挑选。最终关键结论扩展至全 val，训练统计用于校准，验证只评估。记录 image id、split、level、group、checkpoint、feature shape、有效位置数、GT mask 下采样规则。不要用最高分辨率位置数量淹没低分辨率尺度。

分别记录：

- 输入/输出空间模长 r 与测地半径 rho 的分位数；FP32/FP64 的绝对/相对双曲面残差，未来支时间坐标最小值，NaN/Inf。
- 空间局部位移 `u_sp`、Boost `u_B`、Rotation `u_R`、主生成元和低秩分支 `u_aux` 的逐位置范数、方向夹角、融合后范数、相互抵消情况。不要仅用生成元 Frobenius 范数代替实际输出贡献。
- 按输入 r 分桶的局部位移、空间读出差、相对变化量 `||z_out−z||/(||z||+eps)`；小 r 的相对量另报绝对量。
- true change 与 unchanged 的条件分布；背景并不等同伪变化，只有明确的外观扰动样本/人工确认困难背景才称伪变化。
- 若能取得 raw logs 或 optimizer checkpoint，比较训练初期/中期/末期的低秩 f/g、实际生成元和有效核变化，检查高半径与更新过大是否相关。只有真实统计支持时才能认为尺度是实际负收益原因。

数学背景：对于直接 lift `X=(sqrt(1+||z||²),z)`，局部度量为 `ds²=||dz||²−(zᵀdz)²/(1+||z||²)`，径向方向的长度因子为 `1/sqrt(1+r²)`，正交方向为1。注意这描述几何距离的局部度量，而不是后续回缩的输出增益。若更新的环境向量为 `(0,c z)`、c>0，回缩后空间坐标相对更新幅度为

$$\frac{\|Y_s-z\|}{\|z\|}=\sqrt{1+c^2r^2(1+r^2)}-1+c(1+r^2).$$

它随 r 非线性放大。Run5 S1 在 r=0.1/0.5/1/2/4/6 下的相对更新约5.05%/6.29%/10.25%/27.47%/114.61%/293.09%；这是中心缩放特例，不是证明完整 Strain 必定不稳定，更不是真实网络漏检的直接因果证据。D1 将测地压缩和读出放大分别检查。

### 3.2 D2：对训练后分支进行可归因干预

在每个 H-Rep checkpoint 的独立 clone 中，关闭空间核、Boost、Rotation、低秩辅助生成元，分别比较同一验证样本的 logit/prob、F1、P/R、AP 和分桶指标。先做 H-Plain 对应空间/通道干预，再做 E-Rep 对应消融。关闭低秩支时保留主生成元，不同时改变其他支路；关闭空间分支时只将对应系数置零。所有干预保持 eval、无更新 BN、不重新选模、不重新训练。

低秩系数可与主系数互相补偿，后验移除造成的变化不能直接等同于该支路独立训练收益；反过来，移除变化小也不等于训练期无贡献。结合新训练的 Plain/Rep 配对，以及条件性 SpaceRep/ARep 独立实验，才可建立因果归因。每个干预使用原模型作为对应基线，保留同一图像混淆矩阵，按场景或图像进行配对 bootstrap，不能把所有像素当独立样本。

### 3.3 D3：SYSU 漏检与训练曲线

追回30个任务 epoch/step 曲线；在统一表格中记录 best/last F1、P、R、loss、实际 lr、最佳 epoch、近最佳持续区间。若缺失 last 权重，标记缺失，不用 best 冒充 last。所有旧模型对同一 val 图像在固定0.5阈值下生成概率，不对 test 或 val 主指标调整阈值。

分桶建议：GT 连通区域按训练集面积分位数确定 small/medium/large；边界使用固定2px 内外带（定义空集规则）；变化内部、边缘、细小连通区域分别统计召回/Precision 或对应 FP/FN；目标级召回明确匹配规则（例如预定 IoU≥0.5 或覆盖率≥0.5，不事后调）。弱变化定义优先采用 train 集上固定的低外观差异区间/固定 CTRL 特征距离区间，并记录代理定义，不直接以某模型预测低称弱变化。分析 PR 曲线、AP/AUROC、固定阈值混淆、概率分布和 ECE（可选）以区分排序与校准。No-change 图像保留在全局 pixel AP 与 FPR 计算中；单图 AP 无正类时标记 NA 并报告数量，不能随意填0混入 macro。

若发现 SYSU 的共同训练后期退化，先报告原40K曲线与机制，不擅自改训练协议。可在未来单独用 CTRL 和固定代表臂比较共同的早停/调度策略，但本轮 CTH 主矩阵继续同一40K协议，以保持公平；val 最优模型已缓解部分后期退化。

### 3.4 D4：跨时相度量的真实价值预诊断

使用同一冻结 CTRL backbone 的双时相原始 S2/S3 特征（native 32/96ch），而不是旧 TAR 融合后的单一特征。选择相同 train/val 图像和分组，计算同尺度归一化的 E/H 距离，按原始特征半径、径向/正交差异、变化与背景分桶比较。先用 train 样本定义半径桶及尺度，再在 val 评价，不训练新骨干。可在小型 probe 上使用相同轻量证据头，重复配对种子，作为真实端到端训练前机制证据，不用其替代整网实验。

评价粗尺度时，必须说明下采样的标签语义：用原始 GT 区域面积占比作为 soft target/统计权重，或用预先固定占比阈值定义粗尺度二值标签，并报告被丢失的小变化比例；另将距离图用相同双线性插值恢复256×256，与原始 GT 计算像素 AP、PR、F1（probe 训练的分类头用 prob>0.5）。各臂共享处理规则。不能通过 coarse label 丢失小变化来断言双曲几何有效或无效。

D1-D4 输出文件建议：`diagnostics/radius_by_level.csv`、`branch_displacement.csv`、`ablation_val.csv`、`train_curves.csv`、`region_metrics.csv`、`metric_separability.csv`、`scene_bootstrap.csv`、`diagnostic_report.md`。包含所有样本定义、统计范围及缺失项。已有30个权重如不能全部读取，先用可核实的两库 paired subset，报告限制，不虚构全量统计。

---

## 4. CTH-Rep：整体架构、张量接口与任务假设

### 4.1 结构设计

```mermaid
flowchart TD
  IA[T1 256x256 RGB] --> EA[共享 MobileNetV2]
  IB[T2 256x256 RGB] --> EB[共享 MobileNetV2]
  EA --> A[原始四级 A 特征]
  EB --> B[原始四级 B 特征]
  A --> TAR[原始 TAR]
  B --> TAR
  A --> HA[S2/S3 共享分组及尺度受控 Lift]
  B --> HB[S2/S3 共享分组及尺度受控 Lift]
  HA --> GA[共享 LA-LGR 几何算子]
  HB --> GB[共享 LA-LGR 几何算子]
  GA --> DIST[逐位置逐组跨时相平方双曲距离]
  GB --> DIST
  DIST --> SCORE[log1p 距离证据 + 1x1 投影]
  TAR --> ADD[对应尺度残差融合]
  SCORE --> ADD
  ADD --> DCR[原始 DCR]
  DCR --> HEAD[共享预测头 四级预测]
```

设计原则：双曲分支从尚未融合的时相 A/B 特征读取信息，**不读取已经融合的 TAR 特征来计算跨时相距离**。原始 TAR 仍使用原有 A/B 输入，不被新分支替换。双曲算子两时相完全共享；几何分支输出距离证据，不将两个完整双曲特征都拼接给解码器。DCR、预测头、loss、原始 TAR 保持不变。首轮不改 H-TAR、不全双曲化 DCR、不混入 HRA、QKV 或频域模块。

原始 Legacy 具体定义保持与 V4-F 一致：MobileNetV2 预训练、`--module none --reph-arm legacy --la-arm none --strain-arm none --tar-variant reparam --decoder-variant reparam --reparam-mode reparam`。它不是历史 CG-TAR+HRA 强模型，不使用历史不同协议的指标作为本轮 CTRL。

### 4.2 接入位置和分组（本任务书锁定的首版选择）

当前 RepH `CASANet` 从 encoder 取得五级输出，原 TAR 使用 `features_a[1:] / features_b[1:]` 四级 native 特征。根据当前 `MultiScaleTAR((24,32,96,320),dim=64)`，256输入对应如下。执行者必须实际 hook 验证，不依赖注释推测。

| 四级索引 | 预计分辨率 | Native C | CTH 分组 | TAR 输出 | 本轮处理 |
|---|---:|---:|---:|---:|---|
| S1 / index0 | 64×64 | 24 | — | 64 | 原样保留 |
| S2 / index1 | 32×32 | 32 | G=4,d=8 | 64 | 接入 CTH |
| S3 / index2 | 16×16 | 96 | G=12,d=8 | 64 | 接入 CTH |
| S4 / index3 | 8×8 | 320 | — | 64 | 原样保留 |

首版选择直接使用 native 特征分组（S2 4组，S3 12组，每组8维），而不是先增加可学习的 32/96→64 PW 投影。这是为了减少容量混淆并隔离几何作用，符合“直接进入双曲空间”的设计。E/H 对照使用相同通道顺序、组数、输入、证据头。后续如果 D4 表明 native 分组表达不足，才增加**双方完全匹配**的共享 PW 投影，Fixed/Plain/Rep 的定义及参数预算随之重新制定，不能用旧组作异族对照。

张量接口：`A_l,B_l: [B,C_l,H_l,W_l]`；`z_A,z_B: [B,G_l,8,H_l,W_l]`；H 点为 `[B,G_l,9,H_l,W_l]`（time-first），E 仍为8维；逐组距离 `[B,G_l,H_l,W_l]`；证据投影 `[B,64,H_l,W_l]`；融合特征为原 TAR 输出加残差。A/B 可以沿 batch 维拼接一次执行共享几何变换，再拆开，确保完全共享且无跨样本归一化。不得在 channel 维拼接后使用不同权重。

### 4.3 可证伪假设

- H1（度量）：在相同输入、尺度和融合头条件下，H-Fixed 比 E-Fixed 提供更有效的变化排序/分割证据。
- H2（学习）：H-Plain 比 H-Fixed 提高变化判别，尤其是 Run5 中不足的 Recall/弱变化区域指标；同时与 E-Plain 比较以区分通用学习能力。
- H3（展开）：相同部署函数族下 H-Rep 比 H-Plain 获得独立训练收益，且结合 E-Rep−E-Plain 的交互项评价是否存在双曲特异性。
- H4（效率）：折叠部署达到实际精度—成本目标；必须测延迟和显存，不能以数学自由度代替实际部署速度。

先验证 H1/H2，再评价 H3。即使 H1 不成立，也可能通过学习变换使 H2 成立，但必须实际比较。H3 不成立时不宣称重参数化创新成功；H3 成立但 E 同样改善时不能称双曲特异性。几何模块非零梯度、A_aux 非零、距离变化、合法流形、严格折叠均只是必要证据，不是精度收益证明。

---

## 5. CTH-Rep 数学：尺度受控的双曲嵌入

### 5.1 统一度规与坐标

固定单位负曲率，Lorentz 度规用时间正号约定：

$$J=\operatorname{diag}(1,-I_d),\qquad \langle X,Y\rangle_J=X^T JY.$$

$$\mathbb H^d=\{X=(t,z):t>0,\ \langle X,X\rangle_J=1\}.$$

注意部分旧报告使用时间负号及 q=-1，本轮新代码及所有推导统一采用 J 正时间、q=+1；如复用旧函数，先检查实际符号。切空间 `T_X H^d={V: <X,V>_J=0}`，Riemannian 范数 `||V||_L²=−<V,V>_J`。

对每个 native 特征组 `f`，使用实际缩放后的空间坐标：

$$z=sf,\quad L(z)=(\sqrt{1+\|z\|^2},z).$$

$$X_A=L(sF_A),\quad X_B=L(sF_B).$$

`L` 为直接 lift，不是原点 Exp 映射；测地半径 `rho=asinh(||z||)`，不要把 r 误称 rho。E 分支输入同样是 `z_A=sF_A,z_B=sF_B`，不构造时间坐标。

### 5.2 训练集尺度校准

每库、每级一个固定标量 `s_l`，两时相、全部组和 E/H/Fixed/Plain/Rep 共用。首版不引入可学习曲率、不使用动态逐像素 scale、不对图像独立归一化，避免抹去幅值差异。

取相同 MobileNetV2 预训练初始模型，在 eval/no_grad 下使用预先固定的 train 256–512 对图像（eval transforms，不使用 val/test），记录 S2/S3 每像素每组 `||f||`。A/B 合并后按级计算 p95。默认 `r_target=1`，

$$s_l=\min\left(1,\frac{r_{target}}{\max(P95_l,\epsilon)}\right),\qquad \epsilon=10^{-8}.$$

先比较 train 中 r_target=0.5/1/2 的几何合法性、径向压缩、距离分布、FP32 误差和真实变化/背景统计，不用 val F1 扫尺度。若 r_target=1 数值合理则采用它；只有机制证据显示明显问题时才预先锁定一个替代值并记录理由，不允许每个模型各自根据 val 选择尺度。记录每个数据集的校准输入图像ID、预训练来源、p95、s、r_target 和后续真实训练半径漂移。校准不能更新正式模型 BN、消耗正式训练 DataLoader 的 RNG 或改变正式模型初始状态。

尺度以持久 buffer 注册，dtype/device 正确迁移。训练期间默认冻结 s，观察实际半径变化。若末期半径漂移明显，先诊断；动态尺度/有界投影须单独作为有明确原因的新实验，不隐式添加。禁止把 `s*K`、`s²*T` 称为输入尺度控制。禁止将整个 feature map flatten 后的图像范数用于校准。

### 5.3 为什么这样设计并非必然有优势

直接 lift 的诱导度量为

$$ds_H^2=\|dz\|^2-\frac{(z^Tdz)^2}{1+\|z\|^2}.$$

所以当空间坐标径向变化为主时，内在距离被压缩；与 z 正交的变化在一阶上不被压缩。对相同空间坐标的两点，Lorentz 距离不大于空间坐标欧氏距离（可沿空间直线路径积分该度量），因此不能简单说双曲距离天然放大变化。

真正要研究的是：**网络能否学习使不可靠外观变化与真实结构变化分布在不同几何方向，并利用这种距离差异改善变化判别。** 如果真实弱变化也主要位于径向，反而可能导致 Recall 降低。D4 与 P1 分桶将验证这一点。对于原始 E/H-Fixed，尺度和距离读出一致，避免把单纯数值尺度差异当成几何优势。随着 s→0，归一化的平方双曲距离趋向同一原始欧氏平方距离（在未变换点上）；过小尺度也可能使几何差异消失。

---

## 6. 共享 LA-LGR：局部几何更新与严格结构折叠

### 6.1 Plain 的空间分支

在每组的完整双曲点上进行有符号环境空间卷积：

$$S_{sp}(p)=\sum_{\delta\in\mathcal N}k_\delta X_{p+\delta},\quad k_0=-\sum_{\delta\ne0}k_\delta.$$

`N` 为3×3九位置，八个非中心独立系数，复制边界 padding。所有9个 Lorentz 环境坐标共享同组空间核。中心依赖量保证常量场空间分支为零；不得使用 Run5 Strain 的中心 stub。纯通道条件性对照不创建空间参数。E 版本同一 k 在8维空间坐标上聚合。

### 6.2 完整李代数通道分支

$$A=\begin{pmatrix}0&b^T\\b&\Omega\end{pmatrix},\quad \Omega^T=-\Omega,\quad A^TJ+JA=0.$$

$$AX=(b^Tz,\ tb+\Omega z),\qquad \langle X,AX\rangle_J=0.$$

每组 b 有8个系数，Ω 上三角28个系数。不能丢弃 Boost 时间分量，不能退回 `exp(A)X` 再做空间更新。公共 Lorentz 等距变换不改变 A/B 内在距离；本轮使用同基点切投影后的一次回缩，它**不是整体等距变换**，可以改变点间几何关系，但是否有利于变化检测必须验证。

### 6.3 同基点切投影与共享回缩

$$P_X(S)=S-\langle X,S\rangle_JX.$$

$$V=P_X(S_{sp}+AX)=P_X(S_{sp})+AX.$$

$$R_X(V)=\sqrt{1+\|V\|_L^2}\,X+V.$$

对合法 X 与切向 V，输出 q(Y)=1 且时间坐标为正；测地更新距离为 `asinh(||V||_L)`，不是等步长指数映射。

实现用局部正交切标架避免大数平方相减。对于 `X=(t,z)`、任意环境向量 `S=(S_t,S_z)`，定义

$$\operatorname{boost}_X(S)=S_z+z\left(\frac{z^TS_z}{1+t}-S_t\right).$$

$$u_{sp}=\operatorname{boost}_X(S_{sp}),\quad u_A=\Omega z+tb-\frac{z(z^Tb)}{1+t}.$$

$$u=u_{sp}+u_A,\quad a=\sqrt{1+\|u\|^2},\quad c=z^Tu.$$

$$Y=B_X^{-1}L(u)=\left(ta+c,\ u+z\left(a+\frac c{1+t}\right)\right).$$

这里 `B_X` 是把 X 送到原点的 Lorentz boost；不需要显式构造 (d+1)×(d+1) 矩阵，不计算 matrix_exp，不使用全局原点 Log 后普通卷积。`u` 是在 X 的局部正交标架中的切向坐标。首版只执行一次共享回缩。

### 6.4 欧氏公平对应算子

E 和 H 使用相同分组、相同 k/b/Ω 参数数量、同初始有效核、同输入尺度、同证据头、同 WD/LR 与接入位置。

$$Y_E=z+\sum_\delta k_\delta z_{p+\delta}+b+\Omega z.$$

这是结构和参数量匹配的欧氏加性更新，不是所有输入上的 H 函数等价。E 不执行 Lift、不执行9维环境卷积。两者几何响应存在不同的 Jacobian，需记录实际 `||Y_s−z||` / `||Y_E−z||` 与梯度；若出现严重尺度差异，应当独立做响应匹配对照，不把差异自动归因于曲率。

### 6.5 Rep 的训练展开（先保持已修复的 LA-LGR 家族）

空间：主3×3八个自由系数，水平中心行两个、垂直中心列两个、四个对角自由系数；每分支中心系数由本分支零和决定。所有分支使用相同中心、复制 padding、尺寸。主+方向分支对每个非中心位置恰好重复两次。方向核必须准确放置在中心行/列，不能偏一像素。

$$k^*=k_m+k_h+k_v+k_d.$$

通道：主完整李代数生成元加低秩辅助生成元，

$$A^*=A_{main}+A_{aux},\qquad A_{aux}=fg^TJ-gf^TJ.$$

$$b_{aux}=g_0f_s-f_0g_s,\qquad \Omega_{aux}=g_sf_s^T-f_sg_s^T.$$

每组 f,g 各9维，rank(A_aux)≤2，且满足同一李代数约束。E-Rep 使用完全相同的 b/Ω 生成参数化，但计算欧氏加性更新。Plain 与 Rep 的最终可表达部署函数族相同：8个空间自由系数、36个通道自由系数。Rep 只改变训练参数化，不增加部署函数族。

初始化：k/b/Ω 均0；低秩 f 为每组固定 seed 生成的非零单位向量，含非零时间和空间分量，g=0。f 使用独立 RNG，不消耗骨干/TAR/DCR 初始化的 RNG；E/H 共享同一 f 初值。初始 A_aux=0，f 的梯度在第一有效反向可以为0，g 的梯度在非退化任务下应该非零。由于新证据头也采用零初始化，整网第一步几何分支的梯度为0是预期；先在局部损失中检查 g，再在真实任务证据头激活后的若干步检查实际 g 和 A_aux 是否更新。禁止同时将 f,g 初始化为0。

本轮首矩阵 Rep 同时开启 SpaceRep 和 ARep，以与历史核心比较一致；不把结果直接归因于任一子机制。若 Rep 优于 Plain 或明确显示一类展开有问题，追加 `SpaceRep-only`（主+方向，完整 A）与 `ARep-only`（单空间核，主+低秩 A）两个条件性同族消融，再分别配对 E/H。

### 6.6 部署严格折叠

令最终环境矩阵核为

$$W_\delta=\begin{cases}k_\delta^*I,&\delta\ne0,\\k_0^*I+A^*,&\delta=0.\end{cases}$$

则

$$\sum_\delta W_\delta X_{p+\delta}=S_{sp}(p)+A^*X_p.$$

训练各线性环境分支求和与部署合并后的单个结构化矩阵核严格等价，再共同执行一次投影与回缩。可在训练中先求等价核以节省计算，但独立验收必须显式执行各支路、再和真正的部署类对照，不能只比较同一 `spatial_kernel()` 函数输出。部署不保留 f/g、方向分支或多余训练参数；由紧凑系数重建 Ω/核。对照 `DenseRef` 使用独立实现完整环境矩阵卷积和通用 FP64 投影/回缩。

必须如实区分：数学上折叠为单个结构化矩阵核，工程上紧凑实现可能调用共享空间 DW-like 卷积、组内矩阵乘法和几何逐元素运算。它不是折叠成一个无几何运算的普通 conv2d；距离与证据头也不能被折叠进该核。A/B 共享同一部署资产，但各自需要几何计算；可沿 batch 拼接以提高利用率。

### 6.7 参数与实际存储账本（首版）

S2 G=4，S3 G=12，共16个组；同一算子供两个时相复用，不乘2计参数。每尺度独立系数，两个尺度的证据头均为无 bias 的 `Conv2d(G_l,64,1)`，合计 `(4+12)*64=1024` 个学习系数。以下仅新增 CTH 模块，不含 Legacy 骨干/TAR/DCR，固定尺度 buffer 另计2个。

| 单组结构 | 训练系数 | 部署独立自由度 | 紧凑持久系数 |
|---|---:|---:|---:|
| Fixed | 0 | 0 | 0 |
| Plain | 8+36=44 | 44 | 9+36=45 |
| SpaceRep-only | 16+36=52 | 44 | 45 |
| ARep-only | 8+36+18=62 | 44 | 45 |
| Rep | 16+36+18=70 | 44 | 45 |

| 两尺度新增部分 | 训练系数 | 紧凑部署持久学习系数 |
|---|---:|---:|
| Metric-Fixed | 1024 | 1024 |
| Metric-Plain | 704+1024=1728 | 720+1024=1744 |
| Metric-Rep | 1120+1024=2144 | 720+1024=1744 |

单算子 Rep 的紧凑训练/部署存储约1.56倍；包括证据头的新增模块为2144/1744≈1.23倍。整网折叠率应按实际全模型参数统计，不宣称1.56倍整网压缩。若采用8自由 tap 紧凑存储，部署学习系数可为704（核中心运行时计算），但实际实现采用哪种存储必须明确。H DenseRef 两尺度9×9×3×3 完整核为16×729=11664个系数，不是紧凑部署方案；E 也需同口径报告完整展开成本。由于本轮是新增证据路径，即使几何分支折叠也不自动比 CTRL 更省参数或更快。最终若有效，再单独验证替代原局部块/减少 TAR 冗余，保持控制变量，不能把附加模块称为整网压缩成果。

### 6.8 展开优化的诊断而非默认修补

静态重复空间参数的理想 SGD 更新使同一 tap 的有效步长加倍；在 Adam、梯度历史一致及无正则等条件下也可能出现相似重复更新。低秩参数化非线性，其有效更新不能仅靠 lr×0.5 全部匹配。记录实际折叠前后 `||Δk^*||`、`||Δb^*||`、`||ΔΩ^*||` 与主/辅助更新占比。只有观察到空间重复更新过大且影响任务时，才增加 `MatchedSpatialStep`，仅对重复空间参数 lr×0.5，保持 WD、其他参数 lr 与同族 Plain/Rep 不变。禁止把梯度乘常数在 Adam 下自动称为严格有效步长匹配。

---

## 7. 跨时相几何距离与变化证据融合

### 7.1 定义真正的跨时相距离

对每个像素 p、每组 g，令 `Y_A=H_theta(X_A)`、`Y_B=H_theta(X_B)`；Fixed 直接取 `Y_A=X_A,Y_B=X_B`，无几何参数。E 对应 `Y_EA/Y_EB` 为8维空间坐标。

$$D_H(p,g)=d_H(Y_A,Y_B)^2=\operatorname{acosh}(\langle Y_A,Y_B\rangle_J)^2.$$

$$D_E(p,g)=\|Y_{EA}-Y_{EB}\|_2^2.$$

A/B 交换不改变距离；相同输入且共享变换时距离为0；组间不互相混合。这里只保证**CTH 度量证据**的时相交换对称，原始 TAR 可能有有符号时相分量，不能宣称整个模型天然严格对称。额外记录整网交换预测差异，与 CTRL 比较。

### 7.2 平方双曲距离的稳定实现（必须避免 acosh 在1处的反向奇异）

令 Y_A=(t_a,z_a),Y_B=(t_b,z_b)，对合法点：

$$h=\|z_a-z_b\|^2-(t_a-t_b)^2=2(\langle Y_A,Y_B\rangle_J-1)\ge0.$$

$$d_H^2=4\,\operatorname{asinh}^2(\sqrt h/2).$$

可用稳定的时间差恒等式：

$$\Delta t=\frac{(z_a+z_b)^T(z_a-z_b)}{t_a+t_b}.$$

实际实现先检查完整输出 Y 的 q 残差、未来支与有限性。若以合法空间坐标重建时间项以减小舍入误差，须明确这是数值坐标重建，不得借此掩盖非法回缩。FP64 通用参考与 `acosh` 在非近零区域对照；生产 FP32 关闭几何路径 TF32/autocast（或确保精确等价的 FP32 执行），在真实半径档进行误差和梯度验收。

对 h≈0 使用平方距离的解析级数：

$$d_H^2=h-\frac{h^2}{12}+\frac{h^3}{90}+O(h^4).$$

示意实现（阈值 `h_small=1e-4`、负舍入容差须经真实半径验收，不可无条件掩盖非法点）：

```python
def lorentz_sqdist(a, b):  # [..., d+1] 或按 B,G,C,H,W 重写
    ta, za = a[..., :1], a[..., 1:]
    tb, zb = b[..., :1], b[..., 1:]
    dz = za - zb
    dt = ((za + zb) * dz).sum(-1, keepdim=True) / (ta + tb)
    spatial = dz.square().sum(-1)
    h_raw = spatial - dt.squeeze(-1).square()
    # 运行时/诊断检查 h_raw：显著负值或非有限值必须调查。
    h = h_raw.clamp_min(0.0)  # 仅允许通过容差检查的浮点舍入负值
    hs = 1e-4
    # 安全构造两分支：避免 torch.where 未选分支在 sqrt(0) 反向产生 NaN
    h_safe = h.clamp_min(hs)
    large = 4.0 * torch.asinh(0.5 * torch.sqrt(h_safe)).square()
    small = h - h.square()/12.0 + h.pow(3)/90.0
    return torch.where(h < hs, small, large)
```

工程实现还需避免在巨大 h 上计算未选的高阶多项式溢出（对 small 分支输入使用 `h.clamp_max(hs)`）。若高半径下差平方仍发生消减，使用 FP64 诊断和正项参考（非零空间模长 `r_a,r_b`）：

$$h=4\sinh^2\left(\frac{\operatorname{asinh}r_a-\operatorname{asinh}r_b}{2}\right)+r_ar_b\left\|\frac{z_a}{r_a}-\frac{z_b}{r_b}\right\|^2.$$

当任一 r=0 时角度项取0，分母安全处理。正项公式主要作为独立数值参考或条件性生产替代；零半径处梯度要专测。不得用 `acos` 或不受控 `acosh(clamp_min(1+eps))` 在相同点制造非零距离地板。固定点重合时 d² 应为0，有限且正确的零输入梯度；从 h 到 d² 的一阶导数趋于1。FP32 显著负值需报告比例、幅度和输入半径；仅小量舍入可截断。

### 7.3 统一距离读出和证据头

$$C_H=\log\left(1+\frac{D_H}{s_l^2}\right),\qquad C_E=\log\left(1+\frac{D_E}{s_l^2}\right).$$

使用 `log1p`，同一正 s，不能对 H/E 单独根据 val 指标改变缩放或温度。除以 s² 是控制初始输入尺度的统一口径，不保证训练后 H/E 响应完全相同；同时记录原始 d²、归一化分数、log1p 后分布。在几何 Fixed 臂中，E 归一化距离恰为原始 native 组欧氏平方距离。固定/学习型几何、E/H 都用相同证据头。

$$F'_l=F_{TAR,l}+W_{c,l}C_l.$$

`W_c` 为 1×1、G→64、无 bias、权重全0初始化。无额外激活、BN、动态 gate、额外 loss 或训练期辅助标签。这样初始残差为0且同一输入 A=B 时度量证据残差为0；但原 TAR 可能仍预测变化，不能宣称整网 A=B 时必输出全0。原 TAR 保留有符号差分和内容，使纯距离丢失方向信息的风险较小。

零投影初始使 CTH 对主任务梯度为0，第一步应检查 W_c 是否得到非零有限任务梯度；W_c 更新后检查几何核/主生成元获得非零有限任务梯度，Rep 的 g 之后更新，f 在 g 非零后可以更新。不得在内部再加一个零 gamma 门，避免双重零门导致整个支路无法学习。真实数据 2/10/50/100 步验证 W_c、A_aux、几何证据与 logits 的变化；使用非退化标签/特征，若个别梯度为0需区分数学零、门控、任务梯度抵消与代码断图。

融合头是否被利用要通过训练后将 `W_c C` 置0 的验证干预、输出 RMS 与 TAR 主流 RMS 比率、分组证据排序、区域贡献来诊断。不能仅以 W_c 非零称几何有效。若 H 距离 AP 优于 E 但整网 F1 无改善，优先研究证据融合/校准，不直接增加几何分支。

### 7.4 轻量化约束和后续可选证据

首轮仅 G 张距离图，S2 4、S3 12 张。暂不加入中点/方向读出、跨时相注意力、跨空间搜索或多尺度共享字典。若 D3/D4 证据表明纯距离丢失关键方向，才条件性验证额外交换对称的中点参考位移读出（如局部位移绝对值/范数，需说明坐标依赖），E/H 使用同容量对应输入与头；不能在原七臂中悄悄加入。几何距离的内在对称性不意味着任意坐标依赖的学习变换对公共 Lorentz isometry 等变。

---

## 8. 条件性 Lorentz Strain（修复后保留，不直接堆入主矩阵）

### 8.1 正确的非等距对称形变

设 `T=T^T` 为 d×d 对称矩阵，`D=diag(0,T)` 是环境空间矩阵，不要求属于 Lorentz 李代数。完整更新：

$$S=S_{sp}+AX+DX,\qquad V=P_X(S),\qquad Y=R_X(V).$$

$$u_D=Tz+\frac{z(z^TTz)}{1+t}.$$

$$u=u_{sp}+u_A+u_D.$$

`u_D` 与其他分支都在同一 X 的局部正交标架中，最后只执行一次回缩。E 对应 `Y_E=z+S_sp^E+b+Ωz+Tz`。不使用 Run5 的 S=(0,tb+Ωz+...) 错误定义，不额外乘 s²，s 只在初始嵌入处统一应用。若空间分支存在，使用真实 zero-sum 邻域核；纯通道时不要用中心 stub 冒充空间建模。

在固定半径下，对角 T 可提供沿坐标方向的独立伸缩；完整对称 T 可学习通道方向组合。这里的“方向选择性”依赖学习到的通道坐标系，不是天然对应建筑/植被类别。它可能缓解通道表达限制，也可能放大噪声。不能将 Strain 本身等同于背景抑制或天然更好的度量。只有实际 D1-D4 和 CTH 结果支持通道方向伸缩不足时才训练。

### 8.2 正确的 Strain 展开

第一阶段对角 `T=diag(t_diag)` 仅8个独立系数；第二阶段完整对称 `T_0` 为36个独立系数；显式镜像上三角，不无意将非对角系数减半。

$$T_{Rep}=T_0+\alpha aa^T,\quad a\in\mathbb R^8,\quad \alpha\in\mathbb R.$$

`a` 用非零单位向量初始化（全部8维有效），`alpha=0`，`T_0=0`。初始 TRep=0，在非退化损失下 alpha 梯度可非零，a 初始梯度为0，alpha 更新后再验证 a 梯度与实际秩一矩阵贡献。禁止 `a=alpha=0`。允许 alpha 正负以表示伸缩/压缩；不引入不必要的约束或新激活。Plain 与 Rep 均有完整对称 T_0，Rep 多9个训练系数，每组36→45训练展开，部署均36个 T 系数。对角 Plain vs 对角+秩一完整形变不能称同函数族结构重参数化。

当其余部分固定为原 LA-LGR Plain 时，完整对称 Strain Plain 每组44+36=80系数，TRep=89；紧凑部署实际81（含完整9 tap）。对角 Strain 每组52自由系数、53完整存储。TRep 的新增收益需与相同 LA 拓扑及 T Plain 对照，不能同时启用 ARep/SpaceRep 再归因于 TRep。若最终同时保留多个展开，另做可归因对照。折叠矩阵核：中心 `W_0=k_0I+A+D`，其余 `W_delta=k_delta I`，与之前同理。

### 8.3 进入 Strain 的条件与实验顺序

不启动旧 TAR 后置 Strain 的大规模训练。R0 先把数学实现和测试修复，保持新模块可单独调用。只有当 CTH 的几何度量/变换有独立价值，且 D1-D4 或新诊断表明方向伸缩/通道表达不足，才开展以下最小对照：

| 阶段 | 对照 | 目的 |
|---|---|---|
| S-Diag | H-LA-Plain vs H-LA+Diag（同 S2/S3）及 E 对应两组 | 是否确实需要对角伸缩 |
| S-Sym | H/E-LA+Diag vs H/E-LA+Sym | 完整方向组合是否有价值（容量变化） |
| S-TRep | H/E-LA+Sym-Plain vs H/E-LA+Sym-TRep | 同部署函数族的独立重参数化 |

先单种子真实短训、配对两库；只有实际证据支持才推进正式3种子40K。若 Scale 控制本身解决问题，优先保留更简单结构，不无条件执行后面变体。若 CTH 纯几何固定/学习型距离均明显无价值，暂停 Strain 的真实训练，而不是借新增参数强行挽回精度。

---

## 9. M1/M2：`models_RepH/Code/` 具体代码修改任务

### 9.1 文件规划与修改边界

以下文件名为建议的新增接口，允许按真实工程最小调整，但不应覆盖 Run1–Run5 的历史实现或改变旧 checkpoint 的定义。

| 文件 | 操作与职责 |
|---|---|
| `model/layers/lgr_geometry.py` | 复用已验证的 lift、空间核构造、共享卷积、局部 boost 与 inverse boost；补必要的符号/边界/数值单测，不改历史默认语义 |
| `model/layers/la_lgr_corrected.py` | 保留旧的融合后 LA 兼容类；提取/复用返回完整 Lorentz 点的纯几何 core，不调用旧 `spatial_readout` 作为 CTH 的 H 输出 |
| `model/layers/cth_geometry.py`（新增） | 统一 Lift、局部回缩、稳定平方 Lorentz 距离、E 对应更新；支持 G=4/12,d=8；显式 FP32 及 FP64 reference |
| `model/layers/cth_rep.py`（新增） | `CTHLocalGeometry`、`CTHGeometryDeploy`、`CTHMetricLevel`、`MultiScaleCTH`；Fixed/Plain/Rep；共享时相；证据头；折叠及参数账本 |
| `model/layers/lorentz_strain_corrected.py`（新增） | 修复版对角/完整对称/TRep core，复用同一局部标架；初期只供条件性实验及测试，勿自动装配 |
| `model/casa_net.py` | 新增 `cth_arm="none"`，保持旧 `la_arm`/`strain_arm`；在原 A/B native 特征和 TAR 输出均可用的位置调用 CTH；折叠、配置与诊断接口 |
| `train_CASA.py` | CLI、参数组、manifest、raw logits、数据隔离、校准文件读取、best/last、真实 fold 记录、阶段结果 JSON |
| `tools/calibrate_cth.py`（新增） | train-only 校准 per-scale r95/s；固定样本，独立 eval 模型，不改训练状态 |
| `tools/diagnose_reph.py`（新增或复用） | 对 Run5 frozen runtime 执行 D1–D4；与新 CTH 训练日志使用相同分桶定义 |
| `tools/smoke_cth.py`（新增） | 真实训练批次冒烟、梯度、S0、初始化对齐、训练后折叠与重载 |
| `tools/deploy_check_la.py` 或新增 `tools/deploy_check_cth.py` | 独立真实 val 数据部署核查、多层 logits、state_dict roundtrip、账本 |
| `tests/test_cth_geometry.py` / `tests/test_cth_rep.py` | 几何性质、距离梯度、参数族、分支与折叠、输入边界、完整前向和回传 |
| `tests/test_lorentz_strain_corrected.py` | Strain 原始定义、真低秩初始化、非零更新、对照与序列化 |
| `profile_CASA.py` | 新臂配置支持、真实训练/部署资产、几何逐元素运算说明、GPU实测 |
| `models_RepH/Simulation/CTH_Rep/` | 必要仿真、独立参考、数值及小型学习诊断的代码与原始结果 |
| `train_scripts/CASA-RepH/Run6_CTHRep/` | 本轮唯一 pipeline、任务矩阵、runner、collector、分析与 locked test |

核心原则：`models/` 完全不动；`models_RepH/Code/` 旧 arm 默认行为不变；新 `cth_arm=none` 必须与 Legacy 相同。不要新增与研究无关的兼容框架、可选组件或 loss。

### 9.2 Core 接口及前向伪代码

```python
# 伪代码，实际按现有 torch 布局实现
class CTHLocalGeometry(nn.Module):
    # family: e/h; kind: fixed/plain/rep; d=8; groups=4 or 12
    def __init__(self, groups, family, kind):
        # fixed 不创建几何参数
        # plain: k_main, b, omega_upper
        # rep: k_main/k_h/k_v/k_diag, b, omega_upper, f, g
        ...

    def forward(self, x):
        # x 为 E scaled coordinates 或 H 完整 Lorentz points
        if self.kind == 'fixed':
            return x
        k = self.effective_spatial_kernel()
        b, omega = self.effective_generator()
        S = shared_group_conv(x, k)
        if self.family == 'h':
            return corrected_h_full(x, S, b, omega)  # 完整时间+空间坐标
        return corrected_e_grouped(x, S, b, omega)  # 仍为 B,G,d,H,W

    def to_deploy(self):
        # 不使用原地修改训练类伪装成折叠
        # 新 deploy 类只保留紧凑合并核、b、upper 等持久学习系数
        ...

class CTHMetricLevel(nn.Module):
    def forward(self, fa, fb, fused_tar):
        B, C, H, W = fa.shape
        assert fa.shape == fb.shape and C == self.groups * 8
        za = self.scale * fa.reshape(B, self.groups, 8, H, W)
        zb = self.scale * fb.reshape(B, self.groups, 8, H, W)
        pair = torch.cat((za, zb), dim=0)
        if self.family == 'h':
            pair = lift_grouped(pair)
        pair = self.geometry(pair)
        ya, yb = pair.split(B, dim=0)
        if self.family == 'h':
            dist2 = lorentz_sqdist_grouped(ya, yb)
        else:
            dist2 = (ya - yb).square().sum(dim=2)
        evidence = torch.log1p(dist2 / self.scale.square())
        delta = self.evidence_proj(evidence)   # Conv2d(G,64,1,bias=False), zero init
        return fused_tar + delta
```

核心中不使用 detach 切断真实训练梯度；诊断日志使用 detach/no_grad 独立计算，不能保存每步整张巨大特征图造成显存或磁盘膨胀。几何计算用 FP32，参考用 FP64；检查 `torch.backends` 与 matmul 精度设置是否实际生效。尽量向量化组内计算及双时相拼 batch，不在每个像素 Python 循环，不为每次推理动态构造完整稠密矩阵核。

注意 `LGCorrectedLocal.forward` 历史返回欧氏空间读出，此处必须重用其底层完整点 `corrected_h`，不能从读出重新 lift 来掩盖中间非法输出。E/H Fixed 不应调用无用空间卷积或生成元。CTHMetricLevel 不建立独立的 A/B 两套模块；`state_dict` 应只有一套几何资产。

### 9.3 Arm 表及网络装配

建议正式 CLI 名称如下（旧 arm 不变）：

```python
CTH_ARMS = {
    'none': None,
    'e-metric-fixed': dict(family='e', kind='fixed'),
    'h-metric-fixed': dict(family='h', kind='fixed'),
    'e-metric-plain': dict(family='e', kind='plain'),
    'h-metric-plain': dict(family='h', kind='plain'),
    'e-metric-rep':   dict(family='e', kind='rep'),
    'h-metric-rep':   dict(family='h', kind='rep'),
}
```

首版要求 `cth_arm!=none` 时 `module=none,reph_arm=legacy,la_arm=none,strain_arm=none,tar_variant=reparam,decoder_variant=reparam,reparam_mode=reparam`，拒绝无定义的叠加组合。Strain 条件性臂在 CTH 内部以新的明确配置增加，不启用旧 `strain_arm` 后置路径。无需设计大量无用开关。

`CASANet._decode` 改造示意：

```python
features_a = self.encoder(a)
features_b = self.encoder(b)
fa, fb = features_a[1:], features_b[1:]
# 保留现有 TAR 返回 tuple/list 解析语义和原始路径
result = self.tar(fa, fb)
tar, difference, tar_edges = parse_existing_tar_result(result)
if self.cth is not None:
    tar = self.cth(fa, fb, tar)  # S1/S4 恒等，S2/S3 计算几何证据
# 保留原 context、detail、DCR 与 head 流程
```

示意中的 `parse_existing_tar_result` 不要求新建抽象层，按实际当前实现解析。新类最好在共同模块初始化完成后构造，或使用 `torch.random.fork_rng()`；正式训练中必须保证所有共享 Legacy 权重/BN buffers 初始化完全相同。不要只用“同 seed”推断完全对齐：创建新模块会改变 RNG 消耗顺序。对每个 seed 用同一 fresh Legacy 初始 state 或独立 seed 初始化共同部分，检查 encoder/TAR/DCR/head 共同 state_dict 的逐项相等；新增层初始化单独记录。每个正式任务从 MobileNetV2 预训练重新初始化整网，不能拿前一轮训练权重或短训 checkpoint 作初始化。

### 9.4 折叠、架构重建与序列化

- `CASANet.switch_to_deploy()` 保留现有 TAR/DCR 折叠，同时调用 `cth.switch_to_deploy()`；重复调用应安全或显式拒绝二次折叠，不能重新生成不同参数。
- 为训练与部署骨架提供可重建配置：`cth_arm`, family, kind, levels, native channel sizes, d, groups, scale, deploy flag, evidence head shapes, kernel boundary rule。用 `strict=True` 加载对应 state_dict。
- 独立部署类用 `register_buffer` 保存折叠学习系数（detach.clone），`Parameter` 保存未折叠的证据头权重；所有资产随 `.to(device,dtype)` 正确迁移。不要把完整核存成不注册的 attribute。
- 独立保存实际部署 state_dict、架构 JSON、参数账本；从全新部署骨架 reload，不借用原训练模型内存。真实输入 FP32 CPU→GPU、GPU→CPU 迁移检查。
- 紧凑实现与稠密参考分别提供，不把 DenseRef 的巨大存储算成正式紧凑参数；如果之后实现融合算子，单独测速度和逐级一致性，不以理论折叠推断 CUDA kernel fusion。

### 9.5 训练入口与日志

新增 CLI `--cth-arm`、`--cth-scale-file`（非 none 必填或从明确预生成配置读取），必要时 `--cth-diagnostics` 仅影响日志不改变训练函数。保持 `--val-only` 只创建 train/val，`selection_split=val`；正向主 loss 使用 raw logits。更新 `PROTOCOL`（建议 `rep_h_v6_cth_metric_v1`）以及 manifest/arch/evaluation_manifest/source archive，包含校准文件内容、arm config、实际分组、optimizer groups、预训练来源、种子、actual steps、数据 split、运行时库版本、TF32 与几何精度策略。续训必须核对这些字段。

训练诊断按预先固定频率（如 step 1/2/10/50/100/200/500，随后每 epoch 或每1000步）记录有限性、代表固定 train batch 上的几何状态、梯度范数、证据 RMS、有效核变化、W_c 范数；计算额外统计不得更新 BN 或消耗训练 sampler。保存 best 与 last 权重及其独立 val 指标，记录真实 optimizer steps。使用对应运行的 checkpoint 和日志汇表。

---

## 10. 必要仿真与正确性验收：C1–C6 / S0

本轮数学研究继承多轮已证明的局部回缩与折叠，不再重复数千组历史仿真。只做会影响下一步决策的独立验证。主要用 PyTorch FP64/FP32 验证生产代码，必要时 MATLAB 作独立几何参考，不要求两种语言重复所有检查。目录建议 `models_RepH/Simulation/CTH_Rep/`。

### 10.1 C1：几何合法性及 Strain 修复验收

- 用独立随机 b/Ω/T/k 与合法点验证 `A^T J+JA=0`、`<X,AX>=0`、`P_X(S)` 切正交、Y 的 q=1 和 t>0。
- 对完整 b/Ω/Strain/空间核的局部闭式与环境空间 dense 参考比较，不仅测试零更新或中心缩放。用不同曲率半径档与位移档覆盖真实数据分布。
- 对 `u_D=Tz+z(z^TTz)/(1+t)` 做独立有限差分和一般切向参考；验证纯对角、完整对称、低秩展开及完整时间分量；错误地丢弃 bᵀz 应产生可检测差异。
- 常量场空间核应为零；通道分支可能有合法非零更新。真实 impulse 验证主/h/v/diag 的位置、零和及 replicate padding。错误 pad/中心偏移作为负对照。
- TRep 的 true init `a!=0,alpha=0` 进行非退化损失梯度检查和数步优化，验证 alpha 更新后 a 能学习；人为填充非零只用于折叠测试，不能替代真实初始化。

本任务书额外独立数值核查（不是仓库测试，也不是完整仿真）：使用 NumPy FP64、1000组8维随机点（z std=0.5，随机小幅空间/Boost/Rotation/Strain 系数），比较上述闭式与通用环境投影+回缩，最大绝对差约1.33e−15，双曲面残差约5.33e−15；平方距离闭式与 acosh² 参考最大差约3.33e−15。仅说明公式在该随机区间的一致性，不能替代生产实现、FP32高半径和真实梯度检查。执行者保存自己的可复现脚本与结果。

### 10.2 C2：距离数值、导数和几何度量性质

测试以下情形，固定 FP64 与 FP32 随机种子、输入档和相对误差口径：

| 情形 | 需要验证 |
|---|---|
| A=B / z=0 | d²=0，有限正确梯度；无距离 floor |
| 极近点（差幅 1e−6…1e−2） | 平方距离连续、梯度有限；避免 acosh 反向奇异 |
| 径向、正交、一般方向 | 与理论诱导度量一阶响应一致，记录 s 对相对距离影响 |
| 公共 Lorentz rotation/boost | 距离不变（仅验证距离函数，不把整体 CTH 称为等变） |
| 大 r / 极小扰动 | 负 h 舍入比例、FP64误差、是否需要更稳定实现 |
| A/B swap、batch regroup | 距离对称，组/样本独立 |
| 不合法点/NaN/Inf | 测试应明确失败或诊断，不静默变成正常距离 |

r 档至少0、0.25、0.5、1、2、4、8，追加 D1 真实 p99 与可观测极端档。用 `torch.autograd.gradcheck`、有限差分/纯函数 `functional_call` 覆盖输入、k、b、Ω、f/g、条件性 T/alpha/a。注意环境坐标独立扰动可能离开流形，距离的输入梯度优先对 lift 前空间坐标测试。FP64正常范围目标 abs/rel~1e−10或更紧，真实 FP32 误差按实际幅度与参考记录；不以某个极端高半径的绝对差强行与近原点阈值比较，但合法性、有限性和实际 logits 误差必须满足要求。距离同点梯度应为0，非同点梯度与数值差分吻合。

### 10.3 C3：真正的结构折叠与同函数族

每个 E/H Plain/Rep（及条件性 SpaceRep/ARep/Strain TRep）进行：

1. 随机非零训练参数，独立执行各环境分支并求和，计算一次共享几何回缩，得到 reference；比较直接构造的有效 k/A/T、DenseRef 与 CompactDeploy 输出。对 H 比较完整 t,z、距离证据和读出；E 对比对应加性更新。
2. 用同一 Plain 有效核赋值到 Rep（均分方向重复 tap、主生成元一致、辅助零），证明初始相同函数；验证部署函数族自由度和实际训练/存储系数。Fixed 应无几何参数。关闭低秩不得改函数族。
3. 将错误方向核、漏掉低秩、漏掉时间项、错误组顺序等作为负对照，确保验收能发现真正问题。
4. `state_dict` 保存、全新部署 skeleton strict reload、设备迁移、重复折叠检查；比较原训练模型 eval、折叠模型、重载模型。不同 batch1/2/32（按资源）、真实 S2/S3、复制 padding 边界。
5. 对训练后的非零系数再次执行同样检查。训练期与部署期 geometry 共享非线性不要求移除；不声称数学精确就代表实际 FP32 逐位相同。

### 10.4 C4：展开真实激活及优化诊断

用小型非退化局部目标验证所有应参与的参数；真初始化 g=0、f!=0 时 g 可学习，f 第一步零合理；数步后 g/A_aux 非零、f 可更新。对零证据头整网初始化记录 W_c 第一步梯度及门控行为，W_c 更新后确认内部几何核、b、Ω 和 g 真正获得任务梯度；拒绝只检查 `any(grad!=0)`。

对 Plain/SpaceRep/Rep 在同有效核初值下执行1–10个实际优化器更新，记录有效 tap、b、Ω 变化以及梯度；区分静态空间重复与低秩非线性参数化。不要通过只改变 SGD 理论步长假定 Adam 已经匹配。若需要可加局部纯合成教师拟合任务，数据独立 train/val 随机种子，匹配 teacher 函数族、同初始化及更新预算，不将合成精度作为进入真实训练的唯一门槛。

### 10.5 C5：真实 frozen backbone 的度量探针（可复用 D4）

在同一真实 train/val A/B 特征上使用匹配 E/H Fixed/Plain 几何，训练轻量证据头或直接比较原始距离排序。记录 AP/AUROC、弱变化、半径分桶与 no-change FPR；用标准 sklearn 或独立小例子校验指标（相同 scores/labels 计算 AP/AUC）。验证相同输入距离零、时相交换、不同位置/组共享正确。训练 probe 只用于诊断；不将冻结特征结果冒充整网正式 F1，不用探针权重初始化 P1/P2。D4 已能回答的部分不重复执行。

### 10.6 C6：整网初始等价与时相证据

用同一共同 state 初始化 CTRL、六个 CTH 臂；确保所有新增证据头0，四级 raw logits 和概率与 CTRL 在 eval FP32 下匹配（目标最大误差≤1e−6，具体容差记录）；检查共享权重逐项相同。比较 A/B 交换后 CTH distance 与 delta 相同、整网交换差异与 CTRL 的对照。A=B 时 CTH delta=0，不要求 CTRL 本身输出全0。测试 forward/logits/aux 语义、train/val 独立、无 test loader、loss 正确。

### 10.7 S0：真实服务器冒烟（硬门）

在新独立 smoke 目录中，读取真实 train batch32（可先 batch2 做显存预查），每库至少覆盖 E/H Fixed/Plain/Rep；用真实 loss 100–200 steps 代表性训练检查，先在少量任务中确认每臂可运行，不进入正式结果目录。测试需要覆盖两个不同尺度与代表真实 r 档、W_c 和内部梯度的实际激活、NaN/Inf、真实训练半径和几何位移、显存峰值、训练后 deploy/serialization。记录初始共享 state 相等、有效参数数量、实际 GPU/精度。

S0 硬门：真实任务损失和梯度有限、无错误 split、几何输入输出合法、距离数值正确、核心支路未失活（零初始化预期阶段单列）、匹配拓扑与初始输出、严格折叠与重载、batch32 资源可承受。FP32 首级概率 maxdiff≤2e−4（沿用项目口径），四级概率和 raw logits 差均报告；建议四级概率均≤2e−4、raw logits maxdiff≤2e−4 为新验收目标，并记录相对误差。若某档 logits 误差超限，先定位并修复，不因概率饱和而放行。首级二值差异目标0，若出现必须核实 near-threshold 数值与实际影响，不能把翻转默认为通过。不能以随机小半径输入上的数学结果代替真实 S0。

所有测试输出原始 CSV/JSON 和可复现命令，失败时 nonzero exit；不自动降低阈值、跳过失败断言或只打印 OK。完成 C1–C6、S0 后才进入 P1；D1-D4 中缺少历史权重的部分明确限制，不必以无法追回全部旧权重阻断正确性已通过的新训练。

---

## 11. P1：七臂真实短训（两库14任务）

### 11.1 训练矩阵

统一使用 seed2333，目标8K步，各臂从同一预训练与同一共同初始权重重新训练。校准 s 按库锁定。两个数据集均执行下列七臂，不增加旧后置 LA 或旧 Strain 训练任务。

| 代号 | CLI `--cth-arm` | 度量 | 共享变换 | 用途 |
|---|---|---|---|---|
| C0 | none | 无 | 无 | CTRL |
| C1 | e-metric-fixed | 欧氏 | 无参数恒等 | 基础距离证据 |
| C2 | h-metric-fixed | 双曲 | 无参数恒等 | 基础几何度量 |
| C3 | e-metric-plain | 欧氏 | 单核、完整生成元 | 学习型欧氏 |
| C4 | h-metric-plain | 双曲 | 单核、完整生成元 | 学习型双曲 |
| C5 | e-metric-rep | 欧氏 | 空间展开+低秩展开 | 欧氏重参数化 |
| C6 | h-metric-rep | 双曲 | 空间展开+低秩展开 | 双曲重参数化 |

“Fixed” 仅指几何算子没有学习参数，端到端训练仍更新共同 backbone、TAR、DCR、证据头；它不代表冻结整个特征提取器。与 D4 frozen probe 区分。

### 11.2 统一训练协议

| 项目 | 规定 |
|---|---|
| 数据 | `/share_datasets/CD/LEVIR-CD-256`、`/share_datasets/CD/SYSU-CD-256`，核实 A/B/label/list 路径 |
| 输入 | RGB 256×256，双时相几何变换同步 |
| 标签 | 灰度≥128 为变化，mask nearest resize |
| 预训练 | `/home/yqwang/projects/CASA-CD/pretrained_weight/mobilenet_v2-b0353104.pth` |
| batch | 32，train drop_last=True，val 不丢样本 |
| loss | 四级 BCEWithLogits+Dice 等权求和，原共同 loss 不变 |
| optimizer | 原 RepH 协议 Adam/GradMultAdam 实际配置，base lr=5e−4，betas=(0.9,0.99)，eps=1e−8；确认 Legacy 的有效设置 |
| weight decay | 原 backbone/body 保持当前协议，CTH 几何与证据头统一 WD=0；E/H、Plain/Rep 一致 |
| scheduler | poly 指数0.9，沿 Run5 的实际全局 step<200 warmup；核对 runtime，不与旧首 epoch warmup 口径混淆 |
| 增广 | 沿用 Run5 同一 resize、随机裁剪后恢复、水平/垂直翻转、90°旋转、时相交换；不新增独立光度扰动 |
| 训练预算 | 8K目标向上取整至完整 epoch；实际按数据长度和 manifest 核对（历史同条件 LEVIR8214、SYSU8250） |
| 模型选择 | 独立 val F1@0.5，每 epoch，平局更新；报告 best 和 last |
| 评价 | prob>0.5，像素全局混淆矩阵；P/R/OA/F1/IoU/Kappa，另记 AP/PR 及分桶诊断 |
| 精度 | 同一 FP32 策略，几何路径关闭 TF32/autocast 的不安全近似；如共同卷积启用 TF32，所有臂相同并记录；strict fold 关闭 TF32 |
| test | P1/P2 只使用 train、val，禁止构建/访问 test loader 或输出 TEST RESULTS |

保留 sampler 与 worker 独立随机流，同 seed 下记录实际 shuffle/augment 对齐的证据；新增模块、校准和诊断不能改变共同随机序列。共同状态检查不意味着非确定性 CUDA 训练逐位相同，必要时记录重复运行差异。不能用不同 seed 或不同重跑尝试挑出优势。新实验协议若与项目当前真实实现有冲突，先核实并给出可归因修订，所有对照保持一致。

### 11.3 重点比较与输出

逐库、逐 seed 报告以下差值，单位 pp：

$$\Delta_{metric}=F1(H_{Fixed})-F1(E_{Fixed}),$$
$$\Delta_{learn,H}=F1(H_{Plain})-F1(H_{Fixed}),\quad \Delta_{learn,E}=F1(E_{Plain})-F1(E_{Fixed}),$$
$$\Delta_{geometry}=F1(H_{Plain})-F1(E_{Plain}),$$
$$\Delta_{rep,H}=F1(H_{Rep})-F1(H_{Plain}),\quad \Delta_{rep,E}=F1(E_{Rep})-F1(E_{Plain}),$$
$$\Delta_{interaction}=\Delta_{rep,H}-\Delta_{rep,E}.$$

同时报告每个臂相对 CTRL 的整网变化、H-Rep 相对 E-Rep 的差值和 Recall/Precision。P1 用于诊断，不宣称单 seed 稳定收益。输出完整 val probe JSON、best/last 曲线、机制统计、逐图混淆矩阵、真实部署对照与成本预查。

---

## 12. D5 / I1：根据 P1 的真实问题迭代一次

### 12.1 必须获取的机制证据

| 诊断项 | 具体记录与解释 |
|---|---|
| 原始和变换后的跨时相距离 | 同一臂 Fixed-like 输入距离与 learned 输出距离；同一图像的 true change/unchanged/弱变化分布，macro/micro AP、AUROC、PR |
| 输入半径与输出半径 | 按级、时相、组、GT 条件，r/rho p50/p95/p99/max；尺度前后对照 |
| 方向响应 | 变换前 A/B 空间差相对于共同参考方向（例如均值方向）的径向/正交分量，明确零参考处理；检查弱变化是否被压缩 |
| 局部位移 | `u_sp/u_B/u_R/u_aux` 分布、融合范数与相互抵消，A/B 更新差、输出 Y 的合法性 |
| 梯度与有效核 | W_c 激活时刻，几何参数、f/g、主/辅助生成元梯度，实际 Δk/ΔA，而非仅参数总范数 |
| 证据融合 | C 分布、W_c 非零、`RMS(W_c C)/RMS(TAR)`，移除整个 CTH 残差的 val 变化 |
| 结构分支贡献 | 移除空间、Boost、Rotation、低秩（保持其他不变）；后验干预与独立训练效应分开 |
| 误检与漏检 | D3 的固定小目标、边缘、内部、困难背景定义；SYSU 重点检查 Recall 与排序/阈值效应 |
| 训练轨迹 | 每 epoch train/val loss、best/last、P/R/F1、学习率；不把早期峰值等同于过拟合证明 |
| 资源 | 训练耗时、峰值显存、几何计算占比；部署资产和真实延迟 |

对于 H/E 的度量差异，不使用仅看特征范数或未对齐坐标的粗略可视化代替真实判别；对同一像素/场景配对统计。若训练后数据不同模型的 learned features 发生变化，只能说明整个学习路径差异；要隔离距离本身，在相同空间坐标上同时计算 E/H score 的反事实对照，并说明这是后验度量替换，不是同一训练函数。

### 12.2 决策表（先诊断，再只改一个主要因素）

| P1 / D5 现象 | 优先行动 | 不应该做的事 |
|---|---|---|
| H-Fixed > E-Fixed，或 H-Plain > H-Fixed/E-Plain | 保留核心度量，推进 P2；若只 Fixed 有效则保留 Fixed 正式确认 | 马上加更多 Strain/注意力 |
| H 的 AP 更好但固定阈值 Recall/F1 较差 | 检查 log1p 与 W_c 的响应/融合、PR 排序与校准；候选最小改动须与 E 对照 | 在 test 调阈值、直接改 loss |
| 真实弱变化的径向压缩明显且关联漏检 | 用训练集机制证据重新锁定较适中的 r_target（例如从1改0.5），统一 E/H scale，配对重训；检查几何是否退化为 E | 同时改变曲率、scale、loss、decoder |
| u/半径过大、FP32 不稳定 | 先修数值与尺度；必要时独立试验统一位移幅值控制（E/H 对应），明确其非线性在部署仍保留 | 静默 clamp 严重非法值，声称通过 |
| H-Plain 有价值，H-Rep 无价值，空间有效步长过大 | SpaceRep-only / ARep-only、MatchedSpatialStep 最小对照 | 再发明多个重复方向分支 |
| 几何变换有价值但通道方向表达不足 | 进入第8节修正版 Diag Strain | 同时上 Sym/TRep、变更多尺度 |
| 完整空间更新使小目标/边界退化 | 条件性 H/E Channel-only（去空间）或 S2-only/S3-only，其他不变，检查实际位移 | 无依据新增局部大核 |
| 纯距离确实缺方向，原 TAR 未补足 | 第7.4节的最小对称位移证据对照；先改融合信息，再改变换 | 丢弃原 TAR 的全部内容表示 |
| H/E Fixed 与学习型距离都无实际收益 | 停止该证据注入候选，先核实真实 A/B 特征判别；若仍明确负向，保留证据并重新研究任务作用点 | 无限制追加容量，强求结果为正 |

I1 优先 SYSU 的明确失败原因，用同一修改在 LEVIR 验证，不为每库分别选择不同模块。原则上每次迭代最多2–3个新候选，对应必要的 E/H/Plain/Rep 或 CTRL 对照；不要把多个不同机制混进一个新 arm。每次修改写出 `hypothesis / evidence / change / control / falsification` 五项，先锁定再运行。符合正确性、成本验收且没有明显不可修复退化的候选，应该进入完整40K，而不是每轮在8K下更换结构。

---

## 13. P2：40K 三种子完整确认，P3：独立测试

### 13.1 核心正式矩阵

若 P1/S0 未发现不可修复的机制错误，执行与 Run5 同样级别的完整训练：

| 核心臂 | LEVIR | SYSU | 种子 |
|---|---|---|---|
| CTRL | 40K | 40K | 2333/2334/2335 |
| E-Metric-Plain | 40K | 40K | 同上 |
| H-Metric-Plain | 40K | 40K | 同上 |
| E-Metric-Rep | 40K | 40K | 同上 |
| H-Metric-Rep | 40K | 40K | 同上 |

5×2×3=30任务。若要正式声称基础度量或学习型变换独立贡献，必须补 E/H-Metric-Fixed 两臂同样三种子40K（新增12任务，完整七臂42任务）；不能用8K Fixed 指标与40K Plain 直接对比。若 P1 明确支持 Fixed 而非 Plain，也应优先给 Fixed 与 CTRL 一次同预算确认。若 I1 修改了部署函数族、scale 或共享协议，受影响的对应 E/H/Plain/Rep 与 CTRL 按同一冻结代码和协议重新定义，不复用旧异族指标冒充对照。

P2 重新从 MobileNetV2 预训练训练，**不是在8K probe 权重上续训到40K**。目标实际步数历史 LEVIR40182、SYSU40125，按本轮 manifest 核对。共同协议不变。所有任务仍 `--val-only`，test 不访问；保留 best 与 last、逐 epoch 完整日志及每个 seed 的原始指标。若明确数值或资源不合格，不硬跑30个失败任务，先修复再执行，记录失败和原因。

### 13.2 统计及决策口径

三种子均值±样本标准差、逐 seed 配对差、正向种子数、配对差均值±标准差；可报告小样本置信区间，但 n=3 的不确定性较大，不宣称统计显著普适提升。图像层面 bootstrap 只反映当前模型对样本的变化，不代替跨种子不确定性。若多图来自相同大场景/原始影像，尽量按 scene cluster bootstrap。

建议提前固定实际意义门槛：例如 H-Rep 相对对应 Plain 在两库均值同向、总体有约≥0.3pp 的有意义提升且大多数配对种子同向，同时相对 CTRL 不明显退化；如不足0.3pp 但有可复现的资源收益，可按精度—成本折中讨论，而不称稳定精度提升。这是候选决策量级，不是显著性阈值，不得事后移动门槛或排除不利 seed。对于 Recall 退化，必须结合 Precision/PR、目标级和边界指标判断，不能只挑有利指标。若双曲相对欧氏无独立优势但 Rep 有收益，应如实报告为参数化收益，不能称双曲特异性。

建议 P2 结束后的判定：

- `H-Plain` 的几何/度量有竞争力且 `H-Rep` 的配对收益一致：保留 CTH-Rep，进行锁定结构测试和实际部署，再研究替换/减少原 TAR 中冗余局部计算。
- 度量有价值但 Rep 不改善：保留 Plain 作为方法机制证据，后续只研究不同训练展开机制，不声称重参数化成功。
- H-Rep 有收益但 H-Plain/E-Plain 的度量差异不能解释：补同预算 Fixed/独立展开对照，验证真正来源。
- H 与 E 的直接度量、学习型变换均无收益：停止该 CTH 候选的无条件扩展，保留负结果。只有新的真实诊断支持不同作用点/任务机制才开始下一轮；不因数学可行而无限训练。

### 13.3 P3：锁定后独立 test

在 val 上完成选模、结构与训练预算锁定后才执行一次预先规定的独立 test 评价。预先列明所有正式对照及 seed 对应 best checkpoint，不能只测试其中最好的 seed；不依据 test 重新决定 scale、模型、阈值或重跑种子。保持 prob>0.5 固定。正式指标读取同一运行日志最后一个完整 `=== TEST RESULTS ===` 至 `=== END TEST RESULTS ===` 区块，报告 Recall/Precision/OA/F1/IoU/Kappa 以及资源；VAL PROBE 不计入正式结果。独立 evaluator 也必须输出完整 TEST 区块并保存对应 manifest、checkpoint、源码归档、split 及阈值。

只评价 LEVIR、SYSU。本轮不扩展 WHU/CDD、不声明四库 SOTA。若后续准备投稿，需要再单独核实相关工作题名、venue、正式发表状态、官方实现及统一协议下的可比性；本任务书未完成新颖性检索，不将方法代号或数学折叠当作首创声明。

---

## 14. 服务器执行、目录与调度

### 14.1 环境和目录

沿用项目 RSML-3 服务器及授权范围：项目 `/home/yqwang/projects/CASA-CD`，数据 `/share_datasets/CD`，两张 RTX5090。项目默认 `casacd`，Run5 脚本实际使用 `/home/yqwang/miniforge3/envs/lsrep/bin/python3`。本轮先核对实际可用环境与 `.codex/SERVER.md`，优先沿用已经验证的 RepH 环境，不自行更换 Torch/CUDA/cuDNN。记录硬件、软件版本和训练精度。连接使用项目 `.codex/ssh.py` 或 `.codex/status.py`，连接信息仅从 `.vscode/sftp.json` 读取，不展示凭据。

新一轮建议：

```text
train_scripts/CASA-RepH/Run6_CTHRep/
  pipeline.py
  run_one.sh
  jobs_p1.json
  jobs_p2.json
  collect.py
  analyze.py
  eval_locked.py
models_RepH/Simulation/CTH_Rep/
  README.md
  c1_geometry.py
  c2_metric.py
  c3_fold.py
  c4_grad.py
  results/
models_RepH/docs/temporary/RepH/
  RepH_v6_CTH-Rep_研究与执行方案.md
  RepH_v6_CTH-Rep_结论.md
```

服务器日志根（与已有路径约定一致）：`/home/yqwang/outputs/CASA-CD/CASA-RepH/Run6/`；checkpoint 优先放项目规定的大容量路径 `/share_datasets/yqwang/checkpoints/CASA-CD/CASA-RepH/Run6/`，如 RepH 已有实际统一目录约定则核实并明确写入 manifest。不要继续混用历史 outputs 与 checkpoints 位置。

```text
Run6/
  runtime/v6-cth/Code/                 # 冻结实际运行代码
  calibration/<dataset>.json          # train-only s
  diagnostics/                        # D1-D4 / D5
  smoke/<dataset>/<arm>/<attempt>/    # 不污染正式目录
  outputs/<stage>/<dataset>/<arm>/seed<seed>/steps<steps>/attemptNN/
  results/
  logs/
  pipeline_status.json
  placement.json
```

每任务必须有独立的 `stage,dataset,arm,seed,steps,attempt` 键；源码版本变化则使用新的 runtime/stage 及记录，禁止覆盖活动训练源码。保留 source_code.tar.gz 和 manifest；新旧代码区别清楚，不新增不必要的哈希机制。数据、权重、outputs、凭据不提交 Git。按项目 collector 与 README 规范保存指标和规定源码快照；用户最新授权范围内更新文档、提交推送。

### 14.2 命令模板（须以实际代码接口验收后使用）

以下为 P1/P2 `run_one.sh` 的命令形状，非已经执行的命令。真实变量、环境和路径由本地执行者根据当前状态确认。

```bash
# 先读取实时 GPU/进程/已有 pipeline 状态，再决定实际 GPU 和 slot。
# ROOT=/home/yqwang/outputs/CASA-CD/CASA-RepH/Run6
# CKROOT=/share_datasets/yqwang/checkpoints/CASA-CD/CASA-RepH/Run6
# PY=/home/yqwang/miniforge3/envs/lsrep/bin/python3  # 以实际环境为准
# STAGE=P1; DS=LEVIR-CD-256; ARM=h-metric-rep; SEED=2333; STEPS=8000
# ATTEMPT=attempt01; GPU=0  # 由 pipeline 分配，非固定假设
cd "$ROOT/runtime/v6-cth/Code"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CUDA_VISIBLE_DEVICES="$GPU" "$PY" -u train_CASA.py \
  --dataset-root "/share_datasets/CD/$DS" \
  --output-dir "$ROOT/outputs/$STAGE/$DS/$ARM/seed$SEED/steps$STEPS/$ATTEMPT" \
  --checkpoint-dir "$CKROOT/$STAGE/$DS/$ARM/seed$SEED/steps$STEPS/$ATTEMPT" \
  --pretrained /home/yqwang/projects/CASA-CD/pretrained_weight/mobilenet_v2-b0353104.pth \
  --module none --reph-arm legacy --la-arm none --strain-arm none \
  --cth-arm "$ARM" --cth-scale-file "$ROOT/calibration/$DS.json" \
  --tar-variant reparam --decoder-variant reparam --reparam-mode reparam \
  --max-steps "$STEPS" --batch-size 32 --seed "$SEED" \
  --selection-split val --val-only --device cuda:0 --num-workers 2
```

CTRL 可接受相同 scale 配置但不使用几何模块。`calibrate_cth.py` 先生成 train-only scale 文件并验证对应 native shape。P2 只改变 stage/steps/seed 与锁定 arm，所有共同参数一致。

### 14.3 调度与失败管理

Run5 的实际情况曾出现3 slot OOM、外部作业占用和旧 attempt 残留。不得从报告直接推断当前 GPU 空闲。启动前核查实际 GPU 物理编号、显存、进程、已存在队列；按 S0 实测峰值和安全留量安排并行。用户允许两卡按资源并行补位，不表示固定3 slot 或随意终止其他任务。默认优先 LEVIR→SYSU，可跨库填补空闲资源。

单个 `pipeline.py` 为本轮唯一调度器；记录实际 PID/物理 GPU、任务键、开始/结束时间、退出码、attempt、runtime、显存。启动时防止重复实例并识别遗留子进程；失败保留日志/权重和原因，不擅自重启或删除。续训检查 optimizer、global step、随机状态、loader RNG 及 scheduler；不能精确恢复时明确轨迹差异。正式失败任务重跑的选择规则依据完整执行与正确性而不是指标；需要重跑或改变预算时按授权记录。新阶段训练不得覆盖上一阶段。

---

## 15. 部署效率及研究价值验收

### 15.1 三类实际模型

比较未折叠训练模型 eval、紧凑部署模型和独立 DenseRef（仅数学参考）。另有原始 CTRL 部署作为真实成本基线。Plain 与 Rep 部署后应具有相同结构和同等存储规模；若实测不同，检查隐藏参数或多余分支。不得以旧未折叠模型与新折叠模型的速度差宣称相对 CTRL 更快。

### 15.2 数值验收

用预先固定的真实 train/val 样本、随机点与 D1 真实半径极端档，FP32 strict（禁 TF32）评估：四级 raw logits 最大绝对/相对差、四级概率差、首级与各级二值翻转数/比例、中间几何 q 残差、距离分数差、重载后的逐级输出。原项目首级概率差≤2e−4 为通过条件，Run6 新增 raw logits 和全部尺度检查（第10节）。如果有异常，先查高半径、padding、核组装、权重保存/加载、精度模式；禁止只比较 sigmoid 饱和输出。

### 15.3 参数、计算和真实速度

- 部署学习系数≤5M 为目标，完整统计已折叠 buffer；独立自由度、实际存储、文件大小分别报告。新 CTH 是增量模块，局部压缩比例不等同于整网压缩。
- 以相同 256×256 双时相输入，报告 FLOPs/MACs 的单位及覆盖范围。若 THOP 等遗漏 lift、点积、boost、回缩、asinh、平方距离、log1p 等逐元素运算，必须说明，并另给估算/测量；A/B 两次运算不能只计一次。
- GPU RTX5090，记录实际 Torch/CUDA、输入、batch1（单图对延迟）和代表性较大 batch（吞吐），FP32/实际部署精度分别测。预热例如100次、正式500次（资源允许时），使用 CUDA events/synchronize，记录 p50/p95/mean latency、pairs/s；统一是否包含 H2D 与后处理，默认只测已驻留设备的模型前向。显存 `reset_peak_memory_stats` 后记录 peak allocated 与 reserved，避免将其他进程显存当模型显存。
- 用相同 `predict`/forward 口径比较 CTRL 与 E/H Fixed/Plain/Rep 折叠模型，报告几何路径与证据头开销。模型跨时相共享参数不代表计算只执行一次。
- 若紧凑结构化核实际速度不佳，优先移除无用构造/重复算子、缓存部署固定系数、批次拼接，之后才条件性研究融合 kernel；优化后必须重新验收数值。若只能在精度上改善但部署变慢，如实报告精度—效率折中，不宣称极轻量快速部署。

---

## 16. 交付、阶段退出条件与执行清单

| 阶段 | 必交付 | 进入下一阶段的条件 |
|---|---|---|
| R0 | 审查报告、修复 diff、旧30任务证据账本、测试结果 | 核心接口与日志错误已修复；缺失历史证据明确标注 |
| D1–D4 | 真实特征统计、分支干预、曲线、弱变化与跨时相度量诊断 | 知道已有证据和待检验假设；不强求旧模型有收益 |
| M1/C1–C6 | 新 core、Strain 修正版、独立参考、梯度及严格折叠原始结果 | 数学/数值/拓扑/数据硬门通过 |
| M2/S0 | 网络接入、真实训练短冒烟、初始等价、激活与重载 | 实际任务梯度、数值和资源通过 |
| P1 | 两库七臂14个8K probe、原始日志、机制分析 | 判断是直接进入 P2 还是仅做一轮 I1 |
| I1（条件性） | 最小改动、匹配对照、逐项机制证据 | 候选与协议重新锁定 |
| P2 | 核心30个40K任务，必要时 Fixed 12个；逐种子数据、配对分析 | 完整评估几何/展开/整网收益，明确正负结论 |
| Strain（条件性） | Diag/Sym/TRep 对照及部署验收 | 只在明确通道伸缩问题且机制值得时执行 |
| P3 | 锁定后独立 TEST、真实部署参数/成本、最终结论 | 不再用 test 反向选方案 |

建议 `RepH_v6_CTH-Rep_结论.md` 最终包含：本轮实际 commit/runtime、已完成/未完成项、修复检查、训练矩阵与全部种子、数据与协议、逐级部署、D1-D5 机制证据、实际参数/效率、是否支持 H1–H4、负结果与下一步。报告中不保留“待回填”占位冒充完成，不混淆历史轮次，所有图表能追回原始 CSV/JSON/log。

### 16.1 最重要的停止规则

1. 旧后置 LA-LGR 30组40K实验作为真实负向证据保留，不重新大规模训练。
2. 首版 CTH 先验证跨时相度量，再验证学习变换及展开；不把数学正确等同于任务有用。
3. 不再出现双零低秩初始化、只检查任一梯度非零、重复 sigmoid、错误粗标签、异族 Plain/Rep 等问题。
4. 不因单次小幅负收益无限换公式，也不因为目标必须成功而人为修改统计、挑 seed、调 test 阈值。
5. 若完整公平实验仍负向，接受这一具体机制的负结论，下一步依据真实薄弱点研究新的任务作用位置或训练机制，不将其包装成稳定提升。

---

## 17. 对应源码与证据索引

以下链接指向本任务依据的固定 GitHub 提交，避免 main 后续变化造成历史审查错位。

- [Run5 结论](https://github.com/YuqiWang-code/CASA-CD/blob/d123f02287c3be85c0f284d71de28d6879fa9484/models_RepH/docs/temporary/RepH/RepH_v5_%E7%BB%93%E8%AE%BA.md)
- [30组 V4-F 原始 CSV](https://github.com/YuqiWang-code/CASA-CD/blob/d123f02287c3be85c0f284d71de28d6879fa9484/train_scripts/CASA-RepH/Run5_LorentzStrain/results/v4f_runs.csv)
- [V4-F 配对分析](https://github.com/YuqiWang-code/CASA-CD/blob/d123f02287c3be85c0f284d71de28d6879fa9484/train_scripts/CASA-RepH/Run5_LorentzStrain/results/analysis_v4f.md)
- [旧 Strain 源码](https://github.com/YuqiWang-code/CASA-CD/blob/d123f02287c3be85c0f284d71de28d6879fa9484/models_RepH/Code/model/layers/lorentz_strain.py)
- [LA-LGR-Corrected](https://github.com/YuqiWang-code/CASA-CD/blob/d123f02287c3be85c0f284d71de28d6879fa9484/models_RepH/Code/model/layers/la_lgr_corrected.py)
- [D1 诊断脚本](https://github.com/YuqiWang-code/CASA-CD/blob/d123f02287c3be85c0f284d71de28d6879fa9484/models_RepH/Simulation/Lorentz_Strain/d1_la.py)
- [S1 数学](https://github.com/YuqiWang-code/CASA-CD/blob/d123f02287c3be85c0f284d71de28d6879fa9484/models_RepH/Simulation/Lorentz_Strain/s1_math.py)；[S1 原始响应](https://github.com/YuqiWang-code/CASA-CD/blob/d123f02287c3be85c0f284d71de28d6879fa9484/models_RepH/Simulation/Lorentz_Strain/results/s1_summary.txt)
- [S2 折叠](https://github.com/YuqiWang-code/CASA-CD/blob/d123f02287c3be85c0f284d71de28d6879fa9484/models_RepH/Simulation/Lorentz_Strain/s2_fold.py)；[S3 梯度](https://github.com/YuqiWang-code/CASA-CD/blob/d123f02287c3be85c0f284d71de28d6879fa9484/models_RepH/Simulation/Lorentz_Strain/s3_grad.py)
- [网络装配](https://github.com/YuqiWang-code/CASA-CD/blob/d123f02287c3be85c0f284d71de28d6879fa9484/models_RepH/Code/model/casa_net.py)；[训练入口](https://github.com/YuqiWang-code/CASA-CD/blob/d123f02287c3be85c0f284d71de28d6879fa9484/models_RepH/Code/train_CASA.py)
- [独立部署工具](https://github.com/YuqiWang-code/CASA-CD/blob/d123f02287c3be85c0f284d71de28d6879fa9484/models_RepH/Code/tools/deploy_check_la.py)
- [Run5 调度器](https://github.com/YuqiWang-code/CASA-CD/blob/d123f02287c3be85c0f284d71de28d6879fa9484/train_scripts/CASA-RepH/Run5_LorentzStrain/pipeline.py)；[运行脚本](https://github.com/YuqiWang-code/CASA-CD/blob/d123f02287c3be85c0f284d71de28d6879fa9484/train_scripts/CASA-RepH/Run5_LorentzStrain/run_one.sh)

历史 CALE 冻结特征探针曾报告 LEVIR E-Learn/H-Learn AP=88.72/92.59%，SYSU=73.39/74.16%，为重新研究跨时相距离提供动机；其历史实验条件与本轮不同，不是本轮正式结果或双曲度量已证实的普适优势。需要在 D4 和 CTH 的真实训练中独立复核。

**给执行者的最终要求：先读实际源码和运行证据，完成 R0 与可用历史诊断，再实现 CTH 最小结构并通过真实验收。不要直接启动大量 Strain 训练，不要改主线，不要使用 test 调参。后续以真实两库证据驱动一次针对性迭代和完整40K配对验证。坚持双曲结构重参数化的目标，同时如实接受每一项具体机制的正向或负向证据。**
