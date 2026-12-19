# CASA-CD Run12R：HRA 高分辨率局部几何重构与停训后重训执行方案

> 基于 GitHub `8e945b3fba590ef82710b24af79261d298d0e54d`（2026-11-29 最新核查）。适用于 `CASA-MinorGoal` 主线，不是早期 CASA-Pyramid 或 CASA-STRNet 的 Run12。本文为实施任务书；尚未修改仓库、停止服务器进程或执行新训练。

## 1. 决策与改动范围

**暂停原 Run12 的非 CTRL 训练；保持已完成且协议一致的 CTRL，重新设计 HRA 后再训练非 CTRL 实验臂。** 本次不继续优化 Run11 的全局原型检索，不启动新一轮大规模仿真。

将新模块暂记为 **HRA-R2（High-resolution Relational Change Refinement，暂用工程名）**。研究问题是：在不压缩空间位置、不构造全局注意力的前提下，双时相浅层特征的局部几何位移与邻域结构变化，能否补充多尺度解码的细粒度变化证据，改善小目标漏检、边界偏差和局部断裂？双曲几何是否优于相同计算结构的欧氏实现？

本次固定三项结构改进，其他共同部分原则上不变：

| 问题 | 原 Run12 | Run12R 修改 |
|---|---|---|
| 双曲参与程度 | 16维空间坐标绝对差 + 1维中心距离 + 4维邻域距离差；H/E 只改变5个标量 | 16维中心位移也采用真实双曲 Log 与平行移动；1维中心距离 + 8维邻域距离差同样采用双曲度量 |
| 小目标信息 | 取 s0：24ch、64×64，回写 DCR d1 | 取更浅的 stem：16ch、128×128，在 FineRefine 后的128²主预测处回写 |
| 局部空间交互 | 四邻域 + 1×1 投影 | 八邻域（含对角方向）+ 轻量 1×1/DW3×3/1×1 空间处理 |
| 辅助监督 | 单层 LN 的 DiffGuide | 训练计算完全不变；实际预测路径跳过仅训练所需的 guide |
| 全局检索 | 已取消 | 继续取消，不引入原型、温度、support、QKV、全局注意力 |

**不把三个潜在不足表述为已经证实的失败原因。** 原 Run12 的非 CTRL 尚无完整训练证据；这次按用户决定主动改变候选结构。新一轮能够检验新设计是否有效，但不能凭一次新旧比较把增益分别归因于三项同时变化的改动。需要单项归因时按第9节补充有限消融。

Run7/Run10 选择不变：采用 Run10 的竞争式 TAR、原生 MobileNetV2、DCR 和 FineRefine。保持 Run12 的单层 DiffGuide、数据增强、训练损失与初始化。Run7 的加法式 TAR 和 Run11 的全局 HRA 保留历史证据，不同时复活或更改。

## 2. 停训与控制基线保留（先做，后改代码）

### 2.1 已知运行状态与边界

仓库 `.codex/STATE.md` 最新记录：2026-11-29 21:00，SYSU 两个 Run12 CTRL 已完成，POINT 已接续；物理 GPU0 两槽，GPU1 有外部任务。

| 原 Run12 CTRL | SYSU TEST F1 (%) | Recall (%) | Precision (%) |
|---|---:|---:|---:|
| 2334 | 82.3457 | 78.50 | 86.59 |
| 2335 | 82.8560 | 79.79 | 86.17 |
| 两 seed 均值 | 82.60085 | 79.145 | 86.38 |

以上是仓库状态记录，并非本次直接读取服务器日志得到的结果。实际停止前重新查询实时 `pipeline_status.json`、`pipeline.pid`、进程树和 GPU；确认 CTRL 是否还有活动任务或 LEVIR 已完成。不得把上述历史状态当成实时状态。

### 2.2 安全停训

1. 用 `.codex/status.py` 或 `.codex/ssh.py` 检查 `/home/yqwang/outputs/CASA-CD/CASA-MinorGoal/Run12/` 下的实时状态、PID、每个活动 arm/dataset、最后 checkpoint 与完整 TEST 区块。连接信息仅从规定配置读取，不输出凭据。
2. 核实旧 Run12 `pipeline.py` 的 PID、命令行与实际目录。先阻止旧调度器继续发派非 CTRL 任务，再停止所属非 CTRL 训练组。不要只 kill 一个训练子进程，否则调度器可能自动补位。
3. 若活动任务均为非 CTRL，向**已核实身份的旧 Run12 调度器**发送 SIGTERM。现有 `pipeline.py` 有 SIGTERM 处理及活动进程组清理机制；检查退出后 `pipeline_status.json` 为 stopped，进程组全部退出。若 CTRL 正在训练，先确保其结果得到保护：不得误杀 CTRL；若调度器不能区分暂停派发与停止子任务，先停止派发并通过明确的运维方式保留该 CTRL，或者保存其最新完整 checkpoint 后仅恢复该 CTRL，不能直接整体杀掉后假定 CTRL 已完成。
4. 保留原有 `runtime/`、`source_code.tar.gz`、训练日志、`best_model.pth`、`last.pth`、原状态及已有指标。记录终止原因 `user_requested_architecture_revision`，标注非 CTRL 中断、不得作为正式结果。完成的旧结构结果仅作为历史记录，不混入新结构。
5. 不使用 `killall python`、宽泛的 `pkill -f train_CASA.py` 或停止无关进程；不碰 GPU1 外部训练。不得覆盖活动 runtime、权重或日志。
6. 新实验采用独立目录 `CASA-MinorGoal/Run12R`，新调度器只管理新结构与缺失控制臂。保留原 Run12 实验身份；不在旧目录原地修改后 `--resume`。新非 CTRL 从 MobileNetV2 预训练重新初始化，不能续旧 POINT/E_REL/H_REL 或短训权重。

### 2.3 如何复用 CTRL 而不破坏公平性

- 已完整结束的原 Run12 CTRL（当前已知 SYSU 两个 seed）作为新轮只读外部控制引用，不复制成伪造的新训练记录。
- 比对原冻结源码、run manifest、数据划分、seed、context_seed、实际步数、优化器分组、权重衰减、数据增强、损失、选模、阈值、训练精度。核对原日志最后一个完整 `=== TEST RESULTS ===` 到 `=== END TEST RESULTS ===`；验证成绩取 `result.json.best_selection_f1` 和对应验证 epoch。
- 对旧 CTRL 与新代码的 `module=guide` 进行严格 state_dict 加载和同输入 FP32 输出检查（四级 logits 与 guide）；在相同随机状态下检查训练模式的输出、损失、共同参数梯度和一步优化器更新。新模块构造不得影响 CTRL 的初始化或训练数据 RNG。
- 新 `predict()` 跳过 guide 属推理路径优化，不改变 CTRL 的训练图、val logits 或预测结果；以同权重重新测效率。保留原始训练结果和新部署基准的版本信息。
- 若 LEVIR CTRL 未完成，则用**原样 CTRL** 补齐缺失的 seed；可以仅保留旧 CTRL 训练程序完成，或在已证明等价的新 CTRL 程序完成。缺失的库不能拿 SYSU 或 Run11 的 CTRL 代替。若上述等价检查失败，必须说明原因并补训受影响的控制，而非强行复用。
- 新比较脚本显式记录 `control_origin`、数据集、seed、原运行路径和协议，不把旧 CTRL 再计入训练项或重复登记 Excel。

## 3. 新 HRA 的功能、位置与数据流

### 3.1 数据流

```text
A,B: (B,3,256,256)
  └─ 共享 MobileNetV2
      ├─ stemA, stemB: (B,16,128,128) ──→ HRA-R2
      │       └─ 共享 LN + PW(16→16)，两时相几何位移、八方向关系差分
      │          └─ R: (B,25,128,128)
      │             └─ PW(25→16) → SiLU → DW3×3 → SiLU
      │                └─ gamma ⊙ hidden → PW(16→1) → ΔL: (B,1,128,128)
      │
      └─ s0/s1/s2/s3 → Run10 TAR(cg) → T_s,D_s
          ├─ D_s → Run12 DiffGuide（仅辅助监督，训练图不变）
          └─ T_s → DCR → d1:(B,64,64,64)
                     └─ 共享 head + 上采样 + 原 FineRefine
                        └─ L_base:(B,1,128,128)

L_new = L_base + ΔL
L_final = Bilinear(L_new, 256×256)
prob = sigmoid(L_final)
mask = prob > 0.5
```

HRA 不改变 encoder、TAR 或 DCR 输出张量，不要求对已经融合的 TAR 特征做再次全局检索。几何分支读取原始双时相 stem，**证据提取在时相融合之前的特征上完成，回写发生在解码之后**。实际 forward 可在解码完成后调用分支，不需要改变执行顺序，只需要保证输入确实为原始双时相特征。

此处选择在 FineRefine 后回写128² logits，而不是把 HRA 写回64² d1 或改造 FineRefine 内部。理由：保留已训练 CTRL 的全部计算路径，避免浅层信息再次降采样，直接接受最终变化任务梯度，额外计算较小，避免 FineRefine 的零初始化末层与 HRA 的零 gamma 形成双重梯度门控。该设计属于局部预测残差，不应描述为所有中间特征均处于双曲流形。

### 3.2 为什么需要三种证据

- 中心位移向量：保留变化方向在各嵌入维度上的幅度信息，不把全部差异压成一个标量。
- 中心距离：提供整体变化强度；它与位移向量范数相关，不是独立语义信息，仅作为低成本的显式强度统计。
- 邻域关系差分：衡量同一时相内部相邻位置的几何距离是否因时相改变而变化，补充小目标周边与局部边界结构。稳定邻域不会因“存在边缘”本身就产生高关系变化值。

三者经空间卷积共同处理。HRA 不使用 GT 边缘作为推理输入，不假定所有几何变化都是真实语义变化（配准误差、季节和光照也可能产生响应）；由共同的分割监督决定其对 logits 的修正方向。

## 4. 双曲中心位移：替换普通绝对差，而非增加距离通道

### 4.1 坐标约定（与既有 Lorentz 空间一致）

对两个时相使用同一逐位置 LayerNorm 和无偏置 1×1 投影：

$$z_A=W\operatorname{LN}(F_A)/\sqrt{d},\quad z_B=W\operatorname{LN}(F_B)/\sqrt{d},\quad d=16.$$

这里 $z$ 是 Lorentz 空间的空间坐标，不是原点 Log 映射后的切向量。曲率固定为 −1。定义：

$$X=L(z_A)=(t_A,z_A),\quad Y=L(z_B)=(t_B,z_B),\quad t=\sqrt{1+\|z\|^2}.$$

Minkowski 内积采用 $\langle X,Y\rangle_L=-X_0Y_0+X_s^\top Y_s$，因此 $c=-\langle X,Y\rangle_L\ge 1$，$d_H^2=\operatorname{acosh}^2(c)$。不要混淆内积符号，也不要把空间坐标绝对差称为双曲 Log 位移。

### 4.2 双曲位移向量：共同中点与平行移动

如果直接比较 $\log_X(Y)$ 与 $\log_Y(X)$，二者位于不同切空间，不能直接相减。选择两点的测地中点作为共同锚点：

$$M=\frac{X+Y}{\sqrt{2+2c}}.$$

在 $T_M\mathbb H$ 中计算端点位移差：

$$V_M=\log_M(Y)-\log_M(X)=\frac{d_H}{2\sinh(d_H/2)}(Y-X).$$

然后将其沿唯一测地线平行移动到固定原点 $O=(1,0,\dots,0)$，得到所有位置共享坐标系的切向量。平行移动保留切向量长度，其空间部分可直接写成：

$$v_H=\frac{d_H}{\sqrt{2(c-1)}}\left[(z_B-z_A)-(t_B-t_A)\frac{z_A+z_B}{\sqrt{2+2c}+t_A+t_B}\right].$$

其中 $d_H=0$ 时前面的比例连续延拓为1；相同输入的结果为零。此公式等价于中点 Log 差并平行移动到原点，**不是用普通减法冒充双曲残差**。它不需要显式存储 17 维完整 Lorentz 张量，不需要逐点构造平行移动矩阵。交换 A/B 时 $v_H$ 反号，其绝对值严格对称；理论上 $\|v_H\|^2=d_H^2$。

欧氏对照使用相同的共享投影、维度、后续结构：

$$v_E=z_B-z_A,\qquad d_E^2=\|v_E\|^2.$$

中心证据定义统一为：

$$a_i=|v_G(i)|\in\mathbb R^{16},\quad m_i=\log(1+d_G^2(i))\in\mathbb R,\quad G\in\{E,H\}.$$

H_REL 的全部16维中心位移和后续9维距离证据均由双曲几何决定，E_REL 则完全使用欧氏对应算子；两者参数、输入、损失相同。双曲坐标图与欧氏切向量在原点附近会接近，因此仍不能保证双曲优势。应记录半径、实际几何差异及梯度，而不是主动扩张半径或增加曲率参数。

### 4.3 数值稳定实现

使用既有 `acosh1p_squared` 的近零级数，不直接对接近1的内积调用 `acosh` 再求导。推荐添加 `point_displacement_and_sq_distance()`；复用在中心位移与邻域距离的基础运算中。

```python
# models/model/layers/lorentz_ops.py
# 以下为核心实现骨架；需在项目环境中通过单测后再冻结。
def point_displacement_and_sq_distance(a, b, geometry, ta=None, tb=None):
    # a,b: B,D,H,W; compute in fp32 in real training
    dz = b - a
    chord2 = dz.square().sum(1, keepdim=True)
    if geometry == 'euclidean':
        return dz, chord2
    if geometry != 'lorentz':
        raise ValueError(geometry)
    if ta is None:
        ta = (1 + a.square().sum(1, keepdim=True)).sqrt()
    if tb is None:
        tb = (1 + b.square().sum(1, keepdim=True)).sqrt()
    # stable time-coordinate difference, instead of subtracting two close roots
    dt = (dz * (a + b)).sum(1, keepdim=True) / (ta + tb)
    xi = (0.5 * (chord2 - dt.square())).clamp_min(0)
    d2 = acosh1p_squared(xi)
    # ratio sqrt(d2/(2*xi)); avoid 0/0 and unsafe inactive branches
    safe_xi = xi.clamp_min(1e-3)
    regular = (acosh1p_squared(safe_xi) / (2 * safe_xi)).sqrt()
    factor = torch.where(xi < 1e-3, 1 - xi / 12 + 3 * xi.square() / 160, regular)
    denom = (4 + 2 * xi).sqrt() + ta + tb
    v = factor * (dz - dt * (a + b) / denom)
    return v, d2
```

注意：近零比例使用二阶展开 `1−xi/12+3xi²/160`（由 `acosh(1+xi)/sqrt(2xi)` 展开得到）；如 FP64 单测需更高精度，可以收紧近零阈值。上述公式的非近零部分已用独立 NumPy FP64 随机点检查，200对16维点的 `||v_H||²−d_H²` 最大绝对误差约 `7.1e−15`；这仅验证数学公式，不等于实际 PyTorch 实现和训练通过。

- `point_sq_distance` 的原有函数应保留历史接口，新增稳定的逐点函数或复用 `xi` 计算；不要为旧 Run11 无关路径重写大批算子。
- FP32 几何算子应在关闭 autocast 的明确作用域中计算（当前 Run12 AMP=False）。投影后转换为 float32，复用时间坐标；如后续引入 AMP，仍保持几何部分 FP32，并单独验证。FP64 参考测试不得强制降成 FP32。
- `clamp_min(0)` 只处理舍入；记录负 xi 比例与最小值。若训练出现大量负值、极端半径、非有限梯度，暂停候选并定位，不以强行裁剪掩盖问题。
- 不给 E/H 分别选择不同宽度、归一化或独立初始化，不使用 learnable curvature 或专门为 H_REL 调参。

## 5. 八邻域关系与高分辨率局部空间处理

### 5.1 八方向关系差异

$$\mathcal N_8=\{(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)\}.$$

令 $j=i+\delta$，在 A、B 各自的特征内分别计算几何边长：

$$r_{i,\delta}=\left|\log(1+d_G^2(z_A(i),z_A(j)))-\log(1+d_G^2(z_B(i),z_B(j)))\right|.$$

最终 $R_i=[a_i,m_i,r_{i,1},\ldots,r_{i,8}]\in\mathbb R^{25}$。

- 关系通道顺序固定：上、下、左、右、左上、右上、左下、右下。中心16维位移占 `[0:16]`，中心距离 `[16:17]`，八关系 `[17:25]`。
- 使用 replicate padding，不使用 `torch.roll`。边界对角坐标按行、列分别夹到有效范围；不允许跨图边界形成虚假邻接。所有臂使用同一 padding。
- 对角边不单独除以像素距离，因本轮比较的是同一方向跨时相的关系变化；若后续研究尺度归一化，必须独立对照。
- H/E 两臂均用相同的 `log1p` 和绝对差，保持 A/B 对称性。POINT 关系列固定为8个精确零，其余计算不变。
- 第一版逐方向计算并复用 a、b 与时间坐标，输出逐方向标量图；不要 `unfold` 成 (B,D,9,H,W) 大张量，不构造全局 (HW)² 矩阵，不重复计算每个邻域完整位移向量（邻域仅需距离）。若显存偏高，可进一步使用四条唯一无向边与边界安全索引复用；需要逐元素等价验证，不能在运行中无条件切换。

### 5.2 局部混合与回写

推荐固定一个轻量结构，不同时引入注意力、动态卷积、复杂多尺度池化或新的监督：

```python
self.mix = nn.Conv2d(25, 16, 1, bias=False)
self.local = nn.Conv2d(16, 16, 3, padding=1,
                       padding_mode='replicate', groups=16, bias=False)
self.gamma = nn.Parameter(torch.zeros(16))
self.out = nn.Conv2d(16, 1, 1, bias=False)

h = F.silu(self.mix(evidence))
h = F.silu(self.local(h))
residual = self.out(h * self.gamma[None, :, None, None])
logits_128 = base_logits_128 + residual
```

- 1×1 混合中心和关系证据，DW3×3 处理相邻证据的空间一致性，最后1×1 产生有符号的 logits 修正。允许增加或降低变化置信度，不强制只增强。
- 不加入 bias 或 BN，避免零证据经过仿射偏置得到非零修正；SiLU(0)=0。因此相同 stem 输入下证据和修正均为零，即使 gamma 已学到非零值。全网 TAR/stem 拼接仍可能不对称，不能声称整网严格 A/B 对称或相同图像必然输出全背景。
- gamma 置零，mix/local/out 使用常规非零初始化。第一步允许 gamma 得到梯度而内部投影暂受门控；gamma 打开后内部各层应有非零任务梯度。不得将 out 也零初始化形成双重死门控。
- 不加入新 loss，不把边界监督包装成主创新。若需语义条件门控，只有在验证发现浅层伪变化导致 FP 上升时，再增加基于 DCR 语义的抑制并单因子验证。本轮先直接检验局部几何证据。

### 5.3 开销预算

按 stem 16ch、投影16维、25维证据、隐藏16维估算新增训练参数：

| 算子 | 参数数 |
|---|---:|
| 共享 LN(16) | 32 |
| 共享 1×1(16→16) | 256 |
| 1×1(25→16) | 400 |
| DW3×3(16) | 144 |
| gamma(16) | 16 |
| 1×1(16→1) | 16 |
| 合计（不含共同 guide） | 864 |

理论卷积 MAC（batch=1，256²输入、128²分支）约17.56M，包含两个时相各自投影及回写，不包含 LN、Lorentz 点运算、log1p、SiLU、padding 和内存访问。这是设计估算，不是实测部署 FLOPs 或延迟。不能仅因新增参数少便认定速度快。128²与八方向会显著增加逐元素操作及训练激活显存，正式前必须用 RTX5090 batch32 真实测量。

## 6. 文件级修改（models 主线）

### 6.1 `models/model/layers/lorentz_ops.py`

新增第4节逐点双曲位移算子。保留 `point_sq_distance` 公共接口，必要时提取内部稳定 xi helper，使中心位移与邻域度量使用同一坐标口径。增加数学单测：原点、中点、相同点、近平行/同方向点、近零、非零半径、较大半径、A/B 交换、FP64 参考、前向与梯度有限。

### 6.2 `models/model/layers/relational_change.py`

保留 DiffGuide、DiffGuideContext 的训练行为和初始化顺序。新版本可使用独立 `HighResolutionRelationalResidual`（推荐类名，避免误将旧的64²残差视为新实现），只在新 Run12R 的 rel 实验调用。

- 输入改为 `in_ch=16` 的 stemA/stemB；共享 LN、投影，width=16。
- 使用新中心向量位移和8方向距离差；R 通道数根据 `width + 1 + len(OFFSETS_8)` 生成，禁止散落硬编码索引。
- `center_only=True` 时显式零八个通道；不删除 mix 的8列或修改初始化。
- 局部混合按第5节实现；`forward(fa,fb,base_logits_128)` 返回修正 logits 与需要时的诊断。也可以单独返回 ΔL，由 CASANet 相加；只选一个清晰接口。
- `collect_diag=False` 为默认，父模块亦默认 False。诊断开启时记录 detached 统计，不在每次训练或推理中调用 `float(tensor)`/`.item()`。细节见第7节。
- 若工作源码仍需兼容旧 rel 调用，不添加繁杂的开关组合；原 Run12 可在其冻结副本复现，新源码只保留当前入口及必要历史接口，历史运行不可覆盖。

### 6.3 `models/model/casa_net.py`

当前 `_decode()` 在 `pyramid[0]` 上调用 `context.refine(features_a[1], features_b[1], ...)`。删除新路径中的这次64²回写；改为将原始 `features_a[0]` 与 `features_b[0]` 传到主预测构造函数（可扩展内部返回值或封装专用主头 helper）。

```python
# 概念接口，具体参数名与当前实现对齐
base_128 = self._primary(self.head(pyramid[0]), stem_concat, detail)
if self.module == 'rel':
    base_128 = self.context.refine(stem_a, stem_b, base_128)
primary = self._resize(base_128, image_size)
```

`forward` 与 `predict` 共享同一个主预测 helper，避免部署时漏用或重复应用 HRA。其余三级深监督输出保持原样，最后四级训练 logits 均为输入分辨率。避免改动 `FineRefine` 内部及原 CTRL 的逻辑。

**辅助 guide 修复：** 对 `module=guide`/`module=rel`，在 `self.training or return_aux` 为真时生成 `guide_logits`；纯 `predict()` 和 eval `forward(return_aux=False)` 不计算 DiffGuide（可返回空 auxiliary）。验证训练入口、`evaluate()`、`evaluate_auxiliary()` 仍明确请求需要的辅助值。旧路径使用 guide 作为真实检索条件的模块不能一律跳过。

`switch_to_deploy()` 保持 TAR/DCR 原折叠和 FineRefine 的已有数值策略。新 HRA 的几何、SiLU、DW、gamma 保留在部署图中。不要声称它们全部折叠成单卷积。辅助 guide 本轮建议仍保留注册参数以支持兼容的 `return_aux=True` 和复测，但预测图不执行；区分模型存储参数和实际推理执行参数，不能把“跳过计算”说成参数已物理删除。

### 6.4 `models/train_CASA.py`

- `--module rel|guide`、`--rel-geometry`、`--rel-center-only` 保留，`--rel-width=16` 默认保留。新 run manifest 和 `axis_report` 记录 stem 索引0、输入通道16、128²、位移类型（Euclidean / midpoint Log + PT）、八方向、25通道、回写位置 `post_fine_128_logit`、gamma shape `[16]`、实际局部卷积及无原型。
- 删除/改正沿用旧 HRA 的误导性元数据：如 `context_gamma_shape=[4,64]`、`local_gamma_shape=[2,64]`、`local_scales=[1,2]`、`hyperbolic_key=...s0`。对新 rel 填真实值；guide 仅训练的 metadata 也按实际记录。完整检查 `context_values` 等字典覆盖所有新臂，避免再次出现 Run12 初次 manifest KeyError。
- `context_decay_names()` 必须识别新增 context 下的 Conv2d/Linear weight，确保沿用已有解耦衰减；gamma/LN 按原 context no_decay 规则。共同优化器组不得改变。核对实际 optimizer 参数列表无遗漏、无重复。
- 原 guide loss、四级 BCE+Dice 权重、阈值、val 选模不变。不得为新模块额外增加边界或几何监督。
- 默认不统计诊断。现有 `evaluate()` 在每次 forward 后把 `collect_diag=False`，实质上只记录首批。将此行为明确为固定首批诊断（由外层显式开启，`try/finally` 恢复），或使用独立固定 val 子集汇总；不要把首批统计冒充全验证集平均。

### 6.5 `models/test_relational_change.py`、`train_scripts/CASA-MinorGoal/Run12R/validate.py`

修复旧边界测试、错误通道切片及仅检查 E/H 总体输出不同的弱断言，详见第8节。原 Run12 历史测试文件保留其实际运行记录；新代码对应新测试。

## 7. 审核中的六项工程问题：全部处理

| 原问题 | 修改与验收 |
|---|---|
| `compare.py` 用 TEST 指标裁决结构 | 新 `compare.py` 将 val 决策与 TEST 描述分开。以 `result.json.best_selection_f1`（验证为0–1比例）或最佳 val epoch 完整记录作为主决策数值；最终测试仅汇总固定阈值正式 TEST。禁止拿 `test_calibrated`、last_val 或 test F1 选结构。 |
| `compare.py` 不检查 seed 完整及方向 | 按 `(dataset, seed, arm)` 精确配对，检查两臂都有2334/2335且已完整完成；缺失则 pending。输出逐 seed Δ、均值、方向和阈值；另外检查所有候选相对 CTRL，而非只检查相邻臂。 |
| `casa_net.py` 推理仍运行 DiffGuide | 仅在训练或显式辅助请求计算；纯 predict 和不请求辅助的 eval 路径跳过。单测用 forward hook 确认 guide 调用数为0、预测与辅助开启一致。 |
| `test_relational_change.py` 边界测试同索引自比、常量通道经 LN 可能归零 | 使用有通道差异和非零变化的输入，逐方向构造手算邻接，验证四角、边缘、内部，检查 A=B 零证据。 |
| `validate.py` 原关系项 `[:,5:]` 取错通道 | 动态 `relation_start = width+1`，本轮为17；严格检查 `[17:25]` 零/非零，其他通道单独检查。 |
| `relational_change.py` 诊断默认开启 | 父子模块默认 False；训练和推理默认不进行任何设备→CPU 标量同步。只在明确诊断采样时开启，记录实际 split、批次与样本数。 |

补充：`prepare.py` 原设备折叠仅记录 binary diff，修正为显式断言；`benchmark.py` 使用实际训练完成的 best 权重和独占 GPU，明确是否跳过 guide，避免随机权重或在其他进程并行时的延迟误导。所有这些工程修复不改变旧 CTRL 的任务计算。

### 7.1 结果裁决的代码逻辑（必须执行）

```python
# 单位：所有差值转为百分点。
# 读取两个臂同 dataset 的 best val F1，不能用 test 替代。
required = {2334, 2335}
if set(candidate_records) != required or set(reference_records) != required:
    verdict = 'pending_or_unpaired'
else:
    delta = {s: 100 * (candidate_records[s]['best_selection_f1']
                      - reference_records[s]['best_selection_f1'])
             for s in sorted(required)}
    mean_delta = sum(delta.values()) / len(delta)
    same_positive = all(x > 0 for x in delta.values())
    verdict = ('pass' if mean_delta >= minimum and same_positive
               else 'inconclusive_or_fail')
```

实际代码还要核对 `selection_split=val`、协议、实际 optimizer_steps、checkpoint 存在、源 CTRL 记录匹配、完整正式 TEST（若做最终汇总）。使用已完成 run 的 `best_selection_f1` 必须核对与 epoch 日志相同，浮点值单位一致，不混淆图像级 F1 平均与整库混淆矩阵 F1。

同时生成 `comparison_val.md/json`（结构选择，只读 val）和 `comparison_test.md/json`（正式结果，报告所有已完成臂，不做重新选型）。训练入口现有流程会自动测试各臂，避免事后用已经看过的 test 值调结构；如修改未来流程，先冻结候选决定再读取/发布 test。旧的 Run12 已有 TEST 记录不能伪装成盲测。额外 seed 的触发只依据 val，并按预先登记的规则执行。

## 8. 数值、数据流和真实训练预检（不新增探索仿真）

以下是实现正确性验收，不需要重新进行 V1–V6 合成仿真。所有检查通过后才启动正式任务。

### 8.1 几何正确性

- FP64 参考：显式 Lorentz lift、Minkowski 内积、测地中点、Log 映射及平行移动独立实现；比较闭式公式。在正常半径随机输入下建议 FP64 误差 `atol=1e-8, rtol=1e-7`（近零以绝对误差为主）；FP32 可按 `atol=1e-5, rtol=1e-4` 验收正常范围。对近零及大半径单独记录误差，不放宽到掩盖公式问题。
- `d_G²>=0`、`d(x,x)=0`、`d(a,b)=d(b,a)`，`v(a,b)=-v(b,a)`，`||v_H||²≈d_H²`。检查 a=b 和近似相同时前向及反向无 NaN/Inf。FP64 通过小张量 gradcheck（避开 abs 不可微点和分段切换点），另单独检查零处梯度有限。
- 真实 checkpoint / 真实短训中记录实际半径、xi 的负值比例、梯度最大值。不能仅凭公式数值通过认为 HRA 学到语义信息。

### 8.2 边界、通道、局部交互测试

```python
# 使用直接嵌入后的坐标图测试邻接，避免 LN 消除常量输入。
# 比如 3×5 非方形网格、两个通道含不同空间模式。
# 逐点手算 j=(clip(i_y+dy), clip(i_x+dx))，与 neighbor_from_padded 对照。
rel_start = width + 1  # 17
assert point_evidence[:, rel_start:].abs().max() == 0
assert rel_evidence[:, rel_start:].abs().max() > 0  # 构造确有关系变化的输入
assert torch.equal(point_evidence[:, :rel_start], e_rel_evidence[:, :rel_start])
```

- 逐个验证八个方向，至少覆盖四角和非方形网格；同方向同一位置不能写两次自比。对 1×1 网格关系差应全部为零。
- 真实模块输入另用非恒定通道的 stem 特征（例如单点 `[1,-2,3,...]`，而非所有通道填相同常数）。LN 后确认投影证据非零。
- 同权重 POINT/E_REL 中心17通道一致；POINT 的8个关系通道及 mix 对应列的任务梯度精确零（衰减可能仍改变权重，这是优化器行为）。E/H 同参数同输入，中心向量、距离与关系通道至少在非退化样本上存在可测差异。
- 交换日期后证据和 HRA 修正一致；相同 stem 且任意非零 gamma 时修正严格为零。全网 A/B 输出差异另记，不要求整网数学严格对称。
- 空间交互测试：单点证据输入，在 DW 核非零、gamma 打开时邻域输出可变化；检查实际输出大小与 FineRefine 128² logits 对齐。

### 8.3 初始化与任务梯度

1. 每 seed 同共同主干权重、相同 DiffGuide 初始化，零 gamma 下四臂最终主输出相同（同 FP32 条件下先检查精确或极小误差），其他三输出不受新增路径影响。训练态测试需控制 BN 与随机状态，不能误用 eval 等价宣称全网 train/eval 相同。
2. 对实际分割 BCE+Dice 做反向，不使用仅 `sigmoid().mean()` 代替任务损失。初始 gamma 梯度允许非零，内部投影梯度受 gamma 门控；至少完成几步后检查 `project/mix/local/out/gamma` 实际任务梯度、分支 RMS 与损失是否正常。人工打开 gamma 仅做功能测试，不能替代从零真实学习检查。
3. 对 E_REL、H_REL 做相同真实 batch32 的短训（建议同样的固定训练样本和数据顺序，最多一 epoch）；POINT 至少完成真实多步 smoke；缺失 CTRL 如需补跑也用真实预检。记录显存、每步时间、非有限检查、gamma、残差 RMS、主分割梯度。短训产物单独保存，不加载到正式训练。
4. 如果128²分支在 batch32 超出显存，先降并发到每卡1槽，保持 batch32 和结构。若单任务仍无法运行，再通过等价的逐方向边复用/重计算改善实现。若必须改宽度或 batch，则为所有匹配臂统一调整、重新核对控制公平性，不能仅给 H_REL 特殊协议。不得因试验显存增加挤占其他用户的 GPU。

### 8.4 部署与预测一致性

- 使用同权重比较 `forward(return_aux=False)[0]`、`sigmoid(forward(return_aux=True)[0][0])` 与 `predict()`（注意第二项取原始 logits 元组的首级）。三者预测应一致，不能遗漏或重复 HRA 修正。
- strict_fp32_fold_v1：关闭 TF32，四级输出最大绝对差逐级记录；首级不超过 `2e-4`，二值差要求0。测试 gamma=0、人工非零 gamma 和训练后的 best 权重；不能只靠零残差隐藏问题。
- `prepare.py` 实际 assert 二值差为0；`switch_to_deploy()` 不改变 HRA 几何算子，不能错误折叠 FineRefine 的保留 BN。实测真实 best checkpoint 后重新报告，不用随机初始化结果代替。
- 检查 guide 在训练时有调用、在纯推理时为0；没有新增 CPU 同步诊断。测量时不使用 `collect_diag=True`。

## 9. 重新训练矩阵、门限与后续决策

### 9.1 正式核心臂：不扩大到新一轮大量消融

统一 Run10 TAR/DCR/FineRefine 和 Run12 DiffGuide，全部不使用原型压缩。新 rel 宽度16、128²、空间混合结构完全相同。

| Arm | 中心位移/距离 | 邻域关系 | 局部处理 | 作用 |
|---|---|---|---|---|
| CTRL | 无 | 无 | 原底座 | 复用合格原 Run12 CTRL，缺失者补训 |
| POINT | 欧氏向量与距离 | 8列恒零 | PW→DW3×3→PW | 高分辨率中心变化证据与局部回写的整体作用 |
| E_REL | 欧氏向量与距离 | 8个欧氏关系差 | 同 POINT | 邻域关系的独立增益 |
| H_REL | 双曲中点 Log 位移+PT、测地距离 | 8个双曲关系差 | 同 E_REL | 双曲几何的整体独立增益 |

SYSU、LEVIR × seed 2334/2335 × 三个新候选 = **12项新正式训练**。若 LEVIR 的两个 CTRL 尚未完成，另外补2项 CTRL；若实时状态显示已完成且合格，直接引用。已有 SYSU CTRL 不再重训。不得把中断的旧 Run12 POINT 权重或测试结果计为新 POINT。

H_REL 与 E_REL 参数逐键匹配；POINT 也保留相同参数数量（8列恒零），只是实际几何计算量较小。POINT−CTRL 同时包括更高分辨率输入、中心差异和局部混合，不能声称只隔离了 DW 或分辨率。H_REL−E_REL 只改变整组几何运算（中心向量、距离和关系），并不分别证明 Log/PT 与邻域测地距离各自贡献。

### 9.2 训练与选模协议（不改共同训练）

- 继承 Run12 实际训练协议：256×256，batch32，40K 目标向上取整到完整 epoch，SYSU/LEVIR 按实际 list/loader 计算步数（当前历史记录为 SYSU 40125；LEVIR 40182），不硬编码假设。`num_workers=1`，seed2334/2335，`context_seed=2333`，配对初始化与 loader 随机状态一致。
- Adam lr5e-4，betas=(0.9,0.99)，eps=1e-8，poly(1−step/total)^0.9，现版本 `step<200` 全局 warmup；实际 frozen Run12 manifest 为准。encoder/body 1e-4 coupled L2，context Conv/Linear weight 1e-4 decoupled，其他 context no decay（不是早期 CASA Run7 的 optimizer 口径）。
- 四级 BCE+Dice 权重 `(1,.5,.25,.125)`；原 DiffGuide 面积 BCE 0.1；retrieval/edge/detail loss 0，保持原数据增强；标签灰度>=128、预测 `logit>0` 等价 `prob>0.5`。禁止额外边界损失、按 test 调 threshold、筛选 seed。
- val F1 最高选 best，ties update；结构选择只用 val。test 阈值固定0.5，正式结果取最后完整 TEST 区块，报告所有候选。
- 运行协议标识建议 `casa_minor_run12r_highres_rel_v1`；训练入口内部既有全局 PROTOCOL 字段与调度协议名称可能不同，两者如实记录，不能把原 Run12 的 manifest 冒充新轮。工作源/冻结运行副本分别留存。

### 9.3 预登记门限（保持原 Run12 规则，不降低）

以原 Run12 的参考噪声0.39 pp与门限为决策尺度，而非显著性检验。

| val 对比 | 预登记实用门限 | 解释 |
|---|---:|---|
| POINT−CTRL | ≥+0.59 pp 且两 seed 同正 | 高分辨率局部中心证据具有实用价值 |
| E_REL−POINT | ≥+0.36 pp 且两 seed 同正 | 八邻域关系额外有益 |
| H_REL−E_REL | ≥+0.36 pp 且两 seed 同正、另一库无明确退化 | 双曲几何有进一步验证价值 |
| 任意最终候选−CTRL | 至少一个主要库均值≥+0.59 pp 且两 seed 同正；另一库不出现一致的实质退化（暂以−0.36 pp为警戒线） | 整体模块需带来实际效果，而非局部消融自洽 |

主要报告两库分别的逐 seed 结果与均值，不合并掩盖符号。若两 seed 反向或临界，根据 val 按原协议补2336的配对臂：几何争议补 CTRL/E_REL/H_REL；若争议为关系贡献，则另补 POINT；若只有 POINT 与 CTRL 的问题，则补这两个。**不因为 TEST 更好才触发补 seed。** 三 seed 仍不稳定且无实用增益，则不主张稳定双曲提升；优先选有效且效率更好的欧氏版本或无 HRA 控制。

对最终候选在相同协议下补 WHU、CDD（及对应 CTRL），检验四库泛化。目标 LEVIR 约92、SYSU 约84、WHU 约95、CDD 约98 是研究目标，不是本轮承诺，也不是未经统一评价证明的 SOTA。任何 test 结果用于描述、不能回流到结构选择；将来的新研究轮次如要做新假设，明确其开发来源和新的验证/最终评价设计。

### 9.4 只在主方案有价值时做定位消融

- POINT 有增益、E_REL 不增益：关系项没有提供额外价值，优先保留中心支路；检查新增边界证据是否只是噪声，不增加更复杂关系。
- E_REL 优于 POINT、H_REL 与 E_REL 持平：局部关系机制有效、几何独立价值不成立，采用欧氏版本。可在成功候选上分别比较 64² 与128²（保持同类回写设计、尺寸处理明确）、四邻域与八邻域、DW3×3 与逐点处理；不要在本轮同时训练全部组合。
- H_REL 有稳定收益：先做 `H_CENTER_E_NEIGHBOR`（仅中心使用双曲）和 `E_CENTER_H_NEIGHBOR`（仅关系使用双曲）的一个必要对照以定位作用；若第一项已经解释增益，不必再扩张双曲操作。使用相同投影、输出维度与共同控制。
- 两种关系均无增益：先检查真实错误切片、残差尺度与有效梯度。若主要是小目标漏检但128² stem 证据弱，下一次才尝试在同一高分辨率上加入语义条件；若伪变化/错位 FP 主导，先验证空间配准容忍的局部关系而不是继续扩大邻域。若几何残差无实际贡献，则停掉该分支，不回到无证据的全局原型路线。
- 本轮不启动局部 Lorentz 质心池化、流形卷积、曲率学习、OEM、径向重锚、全量 KV 或自适应分区。它们只有在清晰的新证据支持时才值得研究，不能为增加故事性而堆叠。新的双曲 Log/PT 与测地关系差分已经是明确几何机制。

## 10. 训练后必须记录的证据和效率

### 10.1 分割与小目标/边界

- 同一 TEST 区块完整记录 Recall、Precision、OA、F1、IoU、Kappa；数据集级混淆矩阵为主。val 最佳值和 TEST 值分开。
- 结构诊断优先使用 train/val 固定样本。以 8连通 GT 组件面积预定义小目标统计档（如 <=16、17–64、65–256、>256 像素，256²原分辨率）；每档报告组件数量、像素数量、前景召回、组件覆盖率（预测变化覆盖 GT 组件的比例）及覆盖率≥0.5 的检测比例。阈值固定，不做 test 搜索；样本极少的档注明不足。
- 沿用原 `SpatialMetrics` 边界匹配与2像素内部诊断，报告边界F1@1/2 px、内部 F1 和 FP/FN 数量；排除人工图像边框，给出空前景样本的误检比例。注意边界匹配F1与边界带分割F1不是同一指标。
- 对比 CTRL、POINT、E_REL、H_REL 的固定 val 样本，观察中心位移、邻域关系均值、八方向响应、ΔL、最终 logits 与标签；分析漏检减少是否伴随大量新增 FP。
- 逐 seed 单独统计；若做 Bootstrap，以固定相同样本、图像/可靠 scene_id 为配对单元，汇总整数 TP/FP/FN，再计算 F1。图像抽样区间不代表训练 seed 方差。

### 10.2 几何实际使用情况

记录每个选定诊断批次的 `a`、`m`、`r` RMS；双曲半径 `asinh(||z||)`（不得重复 /sqrt(d)），同权重 E/H 反事实下中心向量差、关系差与 ΔL 差；gamma RMS、ΔL/L_base RMS、按前景/背景/边界的 ΔL 分布；必要时在 val 对已训练模型做仅关闭关系/仅关闭残差的冻结反事实。冻结反事实是解释，不代替重新训练的消融。

不能仅凭 gamma 变大、关系响应高或半径分布不同断言模型有效。只有任务性能及配对消融支持，才能主张局部关系或几何增益。

### 10.3 真实效率

- 部署参数（存储量及推理路径实际参与的量，明确区分）、MAC/FLOPs 统计工具及遗漏项、峰值训练与推理显存分别记录。用户既定部署参数目标≤5M，本方案理论上远低于上限，仍以实际统计为准。
- RTX5090、256²、batch1、FP32、固定 TF32 策略、`eval()+inference_mode()`、已折叠 best checkpoint、固定输入、独占 GPU，同步测量；建议 warmup≥100、重复≥500，报告中位数/P95、吞吐及 CUDA peak allocated。另测 batch32 训练峰值和每步时间。若时间不足，先做相同次数的初测，再在最终候选上充分重复。
- 对旧 CTRL 权重使用新推理路径重新测；不用旧的延迟和新版本混比。记录 driver/PyTorch/设备、重复次数及模型版本。不要把只有864个参数的估算当成实际运行成本。

## 11. 新轮次脚本、执行顺序与交付

建议新建 `train_scripts/CASA-MinorGoal/Run12R/`，复用 Run12 的调度骨架，更新 `config.py`、`PROTOCOL.md`、`validate.py`、`prepare.py`、`run_one.py`、`pipeline.py`、`compare.py`、`benchmark.py`、`collect_results.py`。不要引入额外校验和、复杂兼容配置或重复调度器；使用既有冻结和 manifest 机制即可。

- `config.py`：只列12项新 rel 任务及实际缺失 CTRL；记录已完成 CTRL 的只读引用，不允许为已完成 CTRL 创建重复任务。GPU0优先（当前用户指定不碰GPU1）；先查实际 GPU 状态及授权，遵循实测 reservation 与 headroom，初次建议一个新结构短训实测后决定能否两槽。各库、seed 与共同参数清晰可审计。
- `validate.py/prepare.py`：执行上述几何、通道、guide、同初始化、主输出、梯度、部署检查。真实 H_REL 短训必须通过训练入口全部 manifest 和数据流程后再正式开始。
- `pipeline.py`：唯一调度器，物理 GPU placement 记录正确，不启动旧 Run12 队列，不擅自处理其他用户任务。正式新候选均非 `--resume`；失败保存现场和原因，用户另行授权才恢复。
- `compare.py`：分离 val/test、强制配对及完整性、最终相对 CTRL 门限、控制来源。
- `benchmark.py`：加载 best checkpoint，关闭诊断，推理跳 guide，按第10节测量。
- `collect_results.py`：仅收集最后完整 TEST；原 Run12 CTRL 历史单元格保留，新增非 CTRL 正式结果使用 Run12R 身份。不得覆盖历史指标表；未完成的任务明确标注。

### 执行清单

- [ ] 查服务器实时状态并安全停止旧非 CTRL 队列；确认原 CTRL 完整性与权限范围。
- [ ] 保留旧 Run12 日志、权重、源码；登记中断原因，不复用旧非 CTRL 权重。
- [ ] 实现中心双曲位移（中点 Log + PT）及相同欧氏对照。
- [ ] 改用128² stem、八邻域关系与 PW/DW/PW 预测回写；保持共同底座。
- [ ] 修复 guide 推理、诊断、边界单测、通道检查、compare 和 manifest。
- [ ] 复用 CTRL 等价性测试及数据/协议核对；只补缺失 CTRL。
- [ ] 完成 FP32/FP64 几何测试、真实短训、训练梯度与 strict fold；实际显存决定槽位。
- [ ] 新目录冻结实际源码和协议，更新 README 与 `.codex/STATE.md`；不要覆盖旧 runtime。
- [ ] 新 Run12R dry-run 核对任务，按用户本次授权开始新非 CTRL 训练；确实缺失的 CTRL 仅接续原已授权的控制任务，若授权范围不明则先确认；不另行扩增其他研究臂。
- [ ] val 配对裁决、完整 TEST 汇总、真实效率与小目标/边界分析；再按规则决定是否需要条件性位置/几何消融。
- [ ] 收齐指标、日志与冻结源码快照，按项目规则提交源码、文档、指标表和规定快照；不提交数据、权重、输出目录或凭据。

## 12. 依据与限制

当前仓库证据（固定提交）：

- [Run12 状态与首对 CTRL](https://github.com/YuqiWang-code/CASA-CD/blob/8e945b3fba590ef82710b24af79261d298d0e54d/.codex/STATE.md)
- [原 Run12 预登记协议](https://github.com/YuqiWang-code/CASA-CD/blob/8e945b3fba590ef82710b24af79261d298d0e54d/train_scripts/CASA-MinorGoal/Run12/PROTOCOL.md)
- [原 relational_change.py](https://github.com/YuqiWang-code/CASA-CD/blob/8e945b3fba590ef82710b24af79261d298d0e54d/models/model/layers/relational_change.py)
- [原 Lorentz 运算](https://github.com/YuqiWang-code/CASA-CD/blob/8e945b3fba590ef82710b24af79261d298d0e54d/models/model/layers/lorentz_ops.py)
- [CASANet](https://github.com/YuqiWang-code/CASA-CD/blob/8e945b3fba590ef82710b24af79261d298d0e54d/models/model/casa_net.py)
- [原单测](https://github.com/YuqiWang-code/CASA-CD/blob/8e945b3fba590ef82710b24af79261d298d0e54d/models/test_relational_change.py)
- [原 validate.py](https://github.com/YuqiWang-code/CASA-CD/blob/8e945b3fba590ef82710b24af79261d298d0e54d/train_scripts/CASA-MinorGoal/Run12/validate.py)
- [原 compare.py](https://github.com/YuqiWang-code/CASA-CD/blob/8e945b3fba590ef82710b24af79261d298d0e54d/train_scripts/CASA-MinorGoal/Run12/compare.py)
- [Run11 正式结果与 V6 修正版附录](https://github.com/YuqiWang-code/CASA-CD/tree/c1fe3068ba48c1fb26acec8a821c907fea7e65fa/docs/simulation/hyperbolic_v6/final_addendum)；[Run11 训练协议与结果](https://github.com/YuqiWang-code/CASA-CD/blob/c1fe3068ba48c1fb26acec8a821c907fea7e65fa/train_scripts/CASA-MinorGoal/Run11/PROTOCOL.md)。Run11 的全局几何三轴无稳定增益，不能证明本轮局部双曲位移同样无效；V6 保真度与冻结预算结果不支持重新默认引入压缩。

本文未直接连接 RSML-3、读取实时服务器原始日志或权重，未停止或启动任何任务、未修改 GitHub。Run12R 命名、16维隐藏层、八方向及 FineRefine 后 logits 回写为本次设计选择，需要按预检和正式配对实验验证。数学公式已作独立数值自检，其他代码为实施骨架，不是声称已部署的代码。最终是否保留双曲由实际任务收益决定，不能承诺达到四库目标。
