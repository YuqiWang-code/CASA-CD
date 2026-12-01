# CASA-STRAC / Run1：时空重参数化与变化感知压缩 KV 交叉注意力网络

**文档性质：新主线模型设计、源码修改与实验验收规范（可直接交给 Codex 执行）**  
**设计依据：CASA-MinorGoal / Run13 v2 及 pre-Run14 四项诊断；GitHub 提交 `a8875c6d73e29369f2bceb6bda0234edff1aba90`**  
**新主线：`CASA-STRAC`；首轮：`Run1`；协议：`casa_strac_run1_v1`**

> 本文是一份待实现、待验证的工程与科研设计，不是已训练模型的结果报告。允许据此修改工作树、编写检查脚本并进行必要的预检；正式训练须另行取得用户授权。旧 Run13 已停止，不续训，不覆盖其运行源码、日志或权重。本轮不使用双曲空间。

## 0. 执行结论与命名

建议将本次迭代独立命名为 **CASA-STRAC**（**Change-Aware Spatio-Temporal Reparameterized Asymmetric Cross-Attention**，变化感知时空重参数化非对称交叉注意力）。这是项目内部工作名称，暂不宣称论文命名唯一性或方法首创性。

- **STRAC**：核心模块，时空结构重参数化变化值构造 + 变化感知 KV 压缩 + 完整 Q 的双向跨时相、跨层多头交叉注意力。
- **SSR（Subpixel Semantic Refinement，亚像素语义细化）**：重新设计的 FineRefine，融合多通道 DCR 语义、浅层时空变化、原分辨率子像素证据以及 STRAC 检索结果，直接产生 256×256 主预测。
- **新训练目录**：`train_scripts/CASA-STRAC/Run1/`，不命名为 CASA-MinorGoal/Run14。
- **新服务器日志根目录**：`/home/yqwang/outputs/CASA-CD/CASA-STRAC/Run1/`。
- **新 checkpoint 根目录**：`/share_datasets/yqwang/checkpoints/CASA-CD/CASA-STRAC/Run1/`。

此次不是在 HRA-LSD 上换一个算子，而是重建最高分辨率预测路径，使其真正承担语义细节恢复功能。保留共享 MobileNetV2、四级 cg TAR、DCR 主体及原有训练协议；移除 HRA-LSD 和双曲运算；不更换骨干，不额外堆叠频域、Mamba、MoE、边缘大分支或特殊激活。仅在旧基线对照臂中保留原 FineRefine 的最小实现，不在新模型主路径保留它。

### 0.1 本轮拟验证的两项贡献

| 贡献 | 核心问题 | 必须证明的结果 |
|---|---|---|
| SSR 高分辨率语义细化 | 旧 FineRefine 被粗 logits 直通路径绕过；小目标与边缘定位不足 | 新的细节路径实际参与预测，保持多通道语义，改善分面积召回和边界 F1 |
| STRAC 时空重参数化变化感知压缩检索 | 普通局部差分不能可靠区分变化与背景；低分辨率语义与高分辨率细节缺少交互 | 固定相同 Q 和 KV 数量下，变化感知分配及重参数化变化值构造产生可归因的精度收益 |

两个贡献均须有独立训练对照，不能将简单组合卷积和注意力本身当作创新。模型规模目标部署参数 ≤5M，内部优先约 2.1M；参数小不等于计算少或推理快，部署效率必须实测。

## 1. 为什么这样改：从 Run13 的直接证据出发

| Run13 证据（SYSU VAL best，除特别说明） | 设计响应 |
|---|---|
| 六个 HRA 臂关闭 HRA 后 F1 平均仅下降约 0.0458 pp，最大 0.1140 pp | 不再将新增模块挂到弱贡献的末端细节残差上 |
| H_FULL-2334：完整 81.6704%，coarse_only 81.6820%，FineRefine 原特征关闭后 81.6803% | 删除新主线粗 logits 直通结构，直接从融合特征预测 |
| 部分 FineRefine 通道 RMS 接近零；Run12R CTRL 也有类似情况 | 不使用双重零初始化；单独检查局部特征、语义特征与注意力的任务梯度和实际贡献 |
| 完整 H 臂的 H 标量 AUC：总体变化约 0.509、极小目标约 0.195、边缘约 0.515 | 不再采用固定低通/高频残差作为变化证据；用成对时相表示构造 V，并以语义变化分数控制 KV 分配 |
| E/H 同权重切换最大 F1 差约 0.0115 pp，几何方向高度相似 | 取消双曲空间，先证明欧氏上下文检索与细节解码有效 |
| SYSU 训练集 12000 图，仅 217 个 1–16 px 连通组件；高分辨率诊断存在采样遗漏 | 原图级子像素输入与直接 256² 输出；所有小目标指标基于原始 256² 标签 |
| 同 seed 两轮 CTRL 初始化逐位相同，但 SYSU 仍有波动；LEVIR 基本相当 | 保留同轮重训 CTRL，不能只和历史测试集比较 |

证据边界：上述分支反事实是固定权重、特定 checkpoint 的条件贡献，不证明重新训练删除分支后的结果。原报告主要覆盖 SYSU best，不能推广到所有数据集和 last；其 AUC 是通道 RMS 的标量排序能力，不证明整个多通道特征没有信息。旧报告的百分点换算、重复样本 bootstrap、FP32 对照及 H=0 的 E_LOW 混入 H 均值等错误不再沿用。当前诊断未给出“必须使用哪一种新注意力”的证据，STRAC 是待验证假设。

依据链接：

- [Run13 诊断报告（固定提交）](https://github.com/YuqiWang-code/CASA-CD/blob/a8875c6d73e29369f2bceb6bda0234edff1aba90/docs/temporary/CASA-MinorGoal_Run13_preRun14_diagnostics.md)
- [诊断原始 CSV/JSON](https://github.com/YuqiWang-code/CASA-CD/tree/a8875c6d73e29369f2bceb6bda0234edff1aba90/docs/temporary/run13_diagnostics)
- [当前模型](https://github.com/YuqiWang-code/CASA-CD/blob/a8875c6d73e29369f2bceb6bda0234edff1aba90/models/model/casa_net.py)

## 2. 整体架构

### 2.1 数据流（B 为 batch size，所有空间尺寸按 256² RGB 输入）

```text
A, B: [B,3,256,256]
  │
  ├─ shared MobileNetV2 (保留)
  │     S_A,S_B: [B,16,128,128]
  │     F1_A/B : [B,24, 64, 64]
  │     F2_A/B : [B,32, 32, 32]
  │     F3_A/B : [B,96, 16, 16]
  │     F4_A/B : [B,320, 8,  8]
  │
  │     F1…F4 ── cg TAR ── T1…T4 ── DCR ── d1,d2,d3,d4
  │                   └── D1…D4（传播后的差异特征）
  │                              └── DiffGuide → G1…G4（原 guide 辅助监督）
  │
  ├─ S_A,S_B ── 双向共享 TemporalRep1x1 + RepDW3 ── T0 [B,32,128,128]
  │
  ├─ d1 [B,64,64,64] ── 64→32 PW + SiLU ── 上采样 ── U [B,32,128,128]
  │
  ├─ 原图 |A−B| ── PixelUnshuffle(2) ── 12→16 PW + SiLU ── R [B,16,128,128]
  │
  └─ STRAC：
        Q_A,Q_B：S_A/S_B + U + 坐标，完整 128² 查询
        K_A,K_B：F1/F2 各时相的外观投影
        V_AB,V_BA：F1/F2 的双向时空重参数化 + d1/d2 语义
        G1,G2：变化感知高/低证据压缩分配，A/B 共享
        Q_A → K_B,V_AB；Q_B → K_A,V_BA
        每窗口 8 个局部 KV + 32 个跨层全局 KV；4 heads
        双向读出平均 → C [B,32,128,128]

  SSR：Concat(U,T0,R,C) → PW 112→32 + BN + SiLU
       → RepLocalBlock(32) → PW 32→4 → PixelShuffle(2)
       → 主 logits [B,1,256,256] → sigmoid

  四级训练预测：主 logits；shared head(d2)、head(d3)、head(d4) 上采样至256²。
  部署 predict：仅主预测；不计算其他三个预测头。
```

REFINE 无注意力臂的 SSR 输入是 `Concat(U,T0,R)`（80 通道），不创建未使用的 STRAC 参数。旧 CTRL 保持历史粗预测残差路径用于公平对照。其余四个新臂均使用同一种 SSR。

### 2.2 为什么 STRAC 放在这里而不是每一级编码器

1. 完整 128² Q 能够逐位置检索语义上下文，避免把细节位置压成低分辨率 token 后再猜测边界。
2. 64²、32² 源特征含不同语义尺度，比直接把 128² 浅层特征做全局自注意力更适合当前轻量预算。
3. DCR 已有深层语义聚合，不重复在 8²、16²、32²、64² 四级堆叠同类模块。
4. STRAC 输出是 32 通道上下文特征，直接进入 SSR 的空间非线性融合，不回写 1 通道 logits，不使用旧 HRA 的零 Gamma 旁路。
5. 局部路径 T0 与原分辨率 R 不经过 token 压缩，避免小目标完全依赖压缩 KV。注意力负责跨时相、跨层判别和补充上下文，而不是替代全部局部细节。

## 3. SSR：重新设计 FineRefine

### 3.1 多通道语义输入

令 DCR 最细特征为 `d1`，第二级为 `d2`。定义同一个 `sem_proj = Conv2d(64,32,1,bias=True)`：

$$S_s=\operatorname{SiLU}(P_{sem}(d_s)),\qquad U=\operatorname{Bilinear}(S_1,128^2).$$

`align_corners=False`。在 REFINE 臂只需要 `S1`；STRAC 臂同时计算 `S2`，共享该投影参数。保留 32 个语义通道而不是旧 FineRefine 的单通道粗预测。这里不是直接恢复原图像素，而是提供区域类别及结构条件。

### 3.2 T0：局部双向时空重参数化

定义 `BiTemporalSpatialRep(Cin, C=32, aux=True)`，对同一个输入尺度使用一套时序投影和空间卷积。对 A→B 与 B→A 共享权重，同时堆叠在 batch 维计算：

$$X=[A;B]_{batch},\quad Y=[B;A]_{batch}.$$

$$J(X,Y)=BN_c(W_c[X,Y])+BN_s(W_s(X+Y))+BN_d(W_d(Y-X)).$$

$$T(X,Y)=\operatorname{SiLU}(\operatorname{RepDW3}(\operatorname{SiLU}(J(X,Y)))).$$

复用 `models/model/str_tar.py::TemporalRep1x1` 和 `models/model/str_reparam.py::RepDW3`。`[X,Y]` 在 J 内指通道拼接。TemporalRep 的 concat、sum、signed-difference 分支分别 BN 后相加，再激活；RepDW3 的 3×3、1×3、3×1 及 alpha identity 分支在激活之前相加。两方向应同批执行，避免新增 BN 因先 A→B 后 B→A 调用产生方向依赖运行统计。

```python
class BiTemporalSpatialRep(nn.Module):
    def __init__(self, cin, dim=32, aux=True):
        super().__init__()
        self.temporal = TemporalRep1x1(cin, dim, use_aux=aux)
        self.spatial = RepDW3(dim, use_aux=aux, use_residual=True)

    def forward(self, a, b):
        x = torch.cat((a, b), dim=0)
        y = torch.cat((b, a), dim=0)
        z = F.silu(self.temporal(x, y))
        z = F.silu(self.spatial(z))
        return z.chunk(2, dim=0)  # T_AB, T_BA

    def switch_to_deploy(self):
        self.temporal.switch_to_deploy()
        self.spatial.switch_to_deploy()
        return self
```

`T0 = (T_AB + T_BA)/2`，在**非线性处理之后**进行方向对称聚合，避免在第一个线性层之前平均使 signed-difference 分支严格抵消。两方向内部存在可学习的顺序差异，最终局部输出对 A/B 交换不变；不保证整个 cg TAR/DCR 网络严格交换不变。不能把 concat/sum/difference 三者说成三个独立信息源（线性可重参数化的本质恰是它们可以等价融合）。

T0 提供完整 128² 的局部时空变化特征，方向卷积训练分支可能帮助学习水平/垂直结构；不宣称其天然就是边缘检测器。所有新臂共享同一个 T0 结构，独立验证源 V 的重参数化效应时不改变 T0。

### 3.3 R：原分辨率子像素证据

旧模型即使在 128² 做细化，最终仍通过双线性插值获得 256² 预测，单个细节位置不能直接输出四个不同子像素 logits。新路径使用：

$$R_0=\operatorname{PixelUnshuffle}_2(|A-B|)\in\mathbb R^{B\times12\times128\times128},$$
$$R=\operatorname{SiLU}(P_{raw}(R_0))\in\mathbb R^{B\times16\times128\times128}.$$

`A/B` 为既有训练协议 ImageNet 归一化后的 RGB；`P_raw=Conv2d(12,16,1,bias=True)`。不将 R 直接作为预测、不把 RGB 差异称为真实变化。R0 是原分辨率差异的无损空间到通道重排（相对于差异张量本身），保留每个 2×2 块的四个位置顺序；R0 的后续投影、融合仍可能丢失信息。它无需增加完整 256² 的宽通道特征图，适合控制成本。

该路径只处理差异而非原图全部内容，因此受光照、阴影和错位影响，需要 U、T0、STRAC 联合判断。原始像素差异作为单独子像素证据不是主要创新，不能仅凭它断言极小目标召回必然提高。不要加固定 Sobel 或小波高频图作为默认额外分支，Run13 的结果已经表明高频强度不等于变化。

### 3.4 融合与直接预测

$$F=\operatorname{SiLU}(BN(P_{fuse}([U,T_0,R,C]))),$$
$$P_0=\operatorname{PixelShuffle}_2(P_{out}(\operatorname{RepLocalBlock}(F))).$$

- `P_fuse` 为 112→32 的 1×1 无 bias 卷积 + BN；REFINE 无 C 时为 80→32。
- `RepLocalBlock(32,use_aux=True,use_residual=True)` 复用 DCR 的 DW/PW 结构，分别激活。这个融合后的 3×3 卷积也会跨越 STRAC 查询窗口边界。
- `P_out=Conv2d(32,4,1,bias=True)`；PyTorch `PixelShuffle(2)` 把 4 个通道排列成 2×2 空间位置。不要再对主输出做 bilinear 或加 coarse logits。
- 主输出直接接原始 256² 监督。所有新臂不创建 `base128 + delta` 路径，也不叠加额外 edge head。
- 新 head 用正常非零初始化（例如 Kaiming uniform，bias=0），新增主干不使用零 Gamma、零最终预测权重和相乘的双门控。重参数化辅助训练分支按既有实现零初始化是允许的，因为主分支保持非零。

代码骨架：

```python
class SubpixelSemanticRefine(nn.Module):
    def __init__(self, with_context=False):
        super().__init__()
        self.sem = nn.Conv2d(64, 32, 1)
        self.local = BiTemporalSpatialRep(16, 32, aux=True)
        self.raw = nn.Conv2d(12, 16, 1)
        self.fuse = nn.Conv2d(80 + 32 * int(with_context), 32, 1, bias=False)
        self.norm = nn.BatchNorm2d(32)
        self.mix = RepLocalBlock(32, use_aux=True, use_residual=True)
        self.out = nn.Conv2d(32, 4, 1)
        self.with_context = with_context
        # 按第6节统一初始化；fuse 共享80列的随机数不受是否存在C影响

    def project_semantics(self, d):
        return F.silu(self.sem(d))

    def forward(self, a, b, sa, sb, u, context=None):
        t_ab, t_ba = self.local(sa, sb)
        t = (t_ab + t_ba) * 0.5
        r = F.silu(self.raw(F.pixel_unshuffle((a - b).abs(), 2)))
        parts = [u, t, r]
        if self.with_context:
            assert context is not None and context.shape == u.shape
            parts.append(context)
        else:
            assert context is None
        f = F.silu(self.norm(self.fuse(torch.cat(parts, dim=1))))
        return F.pixel_shuffle(self.out(self.mix(f)), 2)
```

正式实现需补 `switch_to_deploy()`（见第5节）及形状断言，不能直接照搬缺少折叠分支的骨架。核心是主预测必须依赖融合特征，但网络仍可能在训练中只依赖 U，所以必须做任务梯度、反事实及同轮对照，不能以取消 logits 直通就宣布退化问题解决。

## 4. STRAC：时空重参数化变化感知压缩 KV 的跨时相、跨层多头交叉注意力

### 4.1 模块输入、输出和固定超参数

| 项目 | Run1 固定配置 |
|---|---|
| Q 输入 | S_A/S_B(16ch,128²)，上采样多通道语义 U(32ch,128²)，绝对归一化坐标 2ch |
| K 输入 | F1_A/B(24ch,64²)、F2_A/B(32ch,32²)，分别外观投影；对应坐标 2ch |
| V 输入 | F1/F2 双时相成对特征经时空重参数化，拼对应 S1/S2 语义 |
| 压缩分数 | cg TAR 已有差异 guide 的 G1(64²)、G2(32²)，原辅助损失不变 |
| Q 维度 / heads | 32 / 4，每头8维 |
| Q 数量 | 每方向 128×128=16384，保持完整、不池化、不选择、不裁剪 |
| 查询窗口 | 16×16，64个窗口，每窗口256个查询 |
| 局部 KV（64²） | 4×4 cell，两个软原型/格；每个 Q 窗口对应2×2个 cell、8个 token |
| 全局 KV（32²） | 8×8 cell，两个软原型/格；全图4×4个 cell、32个 token |
| 每查询 KV 数 | 8+32=40，每个方向单独计算 |
| 方向 | A→B（Q_A,K_B,V_AB），B→A（Q_B,K_A,V_BA） |
| 输出 | [B,32,128,128]，进入 SSR，非 logits |
| dropout | 0；不加 FFN、多次注意力、相对位置大表、额外可学习温度 |

选择 64² 局部细尺度与 32² 全局粗尺度，而不是所有四级源特征，目的是保留相邻区域检索和跨区域语义上下文，同时控制完整 Q 的开销。两级 K/V 的感受野不同；本轮不声称已经解决窗口切割与跨尺度分配的最优性。

### 4.2 Q：语义条件下的完整浅层查询

为每个空间网格生成固定坐标 `coord(h,w)`，像素中心归一化到 [-1,1]，通道顺序固定为 x,y。坐标无可训练参数，不使用数据集标签或图像绝对地理坐标。定义 `LN_C` 为对 NCHW 张量逐位置沿通道做 LayerNorm（不能错误地沿 H/W 归一化）。

$$Q_t=LN_{32}\left(P_Q([LN_{16}(S_t),U,coord_{128}])\right),\quad t\in\{A,B\}.$$

`P_Q=Conv2d(50,32,1)`，A/B 共用 Q 投影与 LN。U 不是门控系数，而是真正进入查询的语义特征，使查询既保留日期局部信息又具有当前任务的语义条件。两方向 16384 个 Q 分别进入注意力；分窗口仅重新排布，不减少查询数量。

### 4.3 K：另一时相的外观表示

$$K_{s,t}=P^s_K([LN_{C_s}(F_{s,t}),coord_s]),\quad s\in\{1,2\}.$$

- `P_K^1=Conv2d(26,32,1)`，`P_K^2=Conv2d(34,32,1)`；同尺度两时相共享，不同尺度允许不同映射。
- K 是可检索的外观表示，不直接拿差值充当 K。位置坐标在 K 投影前进入，并随同一权重压缩，因此压缩原型保有一定位置线索；不把它称为严格位置保持。
- 压缩后对每个32维 K token 使用共享 LN32。不要对 V 按头做 L2 归一化，也不要再对注意力缩放重复除 sqrt(d)。

### 4.4 V：时空重参数化成对变化证据（核心）

对 64²、32² 分别建立 `BiTemporalSpatialRep(24,32)` 和 `BiTemporalSpatialRep(32,32)`。与 T0 结构同类，但参数各自独立。令 `S_s` 为 SSR 的共享语义投影输出：

$$T_{s,AB},T_{s,BA}=\operatorname{BiTemporalSpatialRep}(F_{s,A},F_{s,B}),$$
$$V_{s,AB}=P_V([T_{s,AB},S_s]),\quad V_{s,BA}=P_V([T_{s,BA},S_s]).$$

`P_V=Conv2d(64,32,1)`，两个尺度与两个方向共享（均已统一32通道）。V 的含义是**在原生源位置形成的成对变化与语义特征**，而非 V_B−V_A 在注意力之后计算，也不是把单日期 V 拼成任意“变化”向量。

为什么结构重参数化放在 V：注意力负责选择上下文，V 决定被传播的内容。如果 V 是弱判别差分，QK 权重再复杂也难有收益。本设计先在 64²/32² 对两个日期做时间和空间联合建模，再压缩变化值；训练中可利用有符号差、和、拼接、方向卷积分支，部署时每级 V 仍只需一组折叠后的时间 PW 和空间 DW。Q/K 只做外观和语义投影，避免把同样的多分支处理复制到三个投影上。

**注意：** 重参数化不保证 V_AA 恒为零。它含内容/语义支路，同图输入时也可能有响应；最终输出的同图误检率应实测。不能要求 V 在所有位置为纯粹变化特征，亦不能在推理时使用 GT。

### 4.5 变化感知压缩：同一分配同时作用于 K 与 V

保留原 `DiffGuide`：共享 LN64 和 Conv64→1，输入 TAR 的传播后差异图 `D1…D4`，输出 `G1…G4`，训练仍采用原有 area BCE，权重 0.1。STRAC_FULL / STRAC_PLAIN 在推理阶段使用前两级 guide；其余两级仅训练使用。STRAC_FIXED 不使用 guide 控制压缩，但训练仍保持完全相同的辅助监督。

使用 G 的原始 logits 而不是标签或二值化后的预测掩码。在每个压缩 cell 内，包含 n 个位置（细层 n=16，粗层 n=64）：

$$z_i=\operatorname{clip}\left(\frac{g_i-\bar g}{\max(\sqrt{\operatorname{mean}_j(g_j-\bar g)^2+10^{-6}},0.25)},-3,3\right),$$
$$w_i^+=\operatorname{softmax}_{i}(z_i),\qquad w_i^-=\operatorname{softmax}_{i}(-z_i).$$

分母下限 0.25 和裁剪 ±3 是 Run1 的固定数值保护选择，而不是已证明的最佳超参；防止局部几乎恒定的分数被放大，不从 TEST 调整。分数相等时两个原型退化成同一均值，这是正常退化情形，需报告发生比例及有效原型差异。两类权重仅表示 cell 内相对高/低变化证据，不是硬语义前景/背景类别。分配对 A/B 两个 K 和两方向 V 完全共享，保留位置对应。

$$\bar K_{s,t}^{r}=\sum_i w_i^r K_{s,t,i},\qquad \bar V_{s,AB}^{r}=\sum_i w_i^r V_{s,AB,i},\quad r\in\{+,-\}.$$

B→A 的 V 同样处理。不能单独压 K、单独压 V 或为每日期各自产生不一致的权重。不要 top-k、排序剔除、离散索引采样或按阈值删除位置。保持全程可微，G 不 detach：主预测可对 guide 的分配产生梯度；辅助监督仍是共同控制项。若 guide 的主损失梯度与辅助监督冲突，报告而不是临时添加新 loss。

**固定预算对照（STRAC_FIXED）**：每格使用确定性的棋盘格分数 `z_ij=(-1)^(i+j)`，同样对 +z/-z 做 softmax，产生两个非重复软空间原型。除此之外 Q/K/V、窗口、头数、V 重参数化、SSR 与 FULL 完全一致。不能使用两份完全相同的 avg pool 作为唯一对照，因为名义相同的 token 数却只有一个独立值，混淆有效容量。FIXED 与 FULL 的差异是数据依赖变化分配 vs 固定空间分配（含 guide 参与主任务梯度的机制差异），并非分数统计完全匹配；不夸大因果范围。

实现示例（可直接作为 `compress_kv.py` 的核心逻辑）：

```python
def to_cells(x, p):
    # NCHW → [B, Gh, Gw, p*p, C]，严格行优先
    b, c, h, w = x.shape
    assert h % p == 0 and w % p == 0
    return (x.reshape(b, c, h//p, p, w//p, p)
             .permute(0, 2, 4, 3, 5, 1).reshape(b, h//p, w//p, p*p, c))


def cell_weights(g, p, mode):
    # g 为 [B,1,H,W]；fixed 只需要正确的形状、device、dtype
    x = to_cells(g.float(), p)[..., 0]
    if mode == 'change':
        d = x - x.mean(-1, keepdim=True)
        z = (d / (d.square().mean(-1, keepdim=True) + 1e-6)
                 .sqrt().clamp_min(0.25)).clamp(-3., 3.)
    elif mode == 'fixed':
        t = torch.arange(p, device=x.device)
        pattern = (1 - 2*((t[:, None] + t[None, :]) % 2)).float().flatten()
        z = pattern.view(1, 1, 1, p*p).expand_as(x)
    else:
        raise ValueError(mode)
    return torch.stack((z.softmax(-1), (-z).softmax(-1)), dim=-2)
    # [B,Gh,Gw,2,p*p]


def pool_with_weights(x, p, w):
    # 位置顺序和 w 必须相同，不创建 N×N 分配矩阵
    v = to_cells(x, p)
    return torch.matmul(w.to(v.dtype), v)  # [B,Gh,Gw,2,C]
```

实际 FIXED 推理不要为构造形状而执行无用的 DiffGuide；用源特征的空间尺寸和 device 生成棋盘格权重。上面 `g` 在 FIXED 中只作形状示例。权重归一化 FP32，在当前 FP32 协议中所有投影均 FP32。注意单元测试中验证 reshape 及 K/V/A/B 的共享权重，禁止仅凭输出 shape 判断对齐正确。

### 4.6 局部 + 跨层全局的 token 布局

128² Q 分成 8×8 个 16×16 窗口（不降采样）。对应 64² 源上的同位置区域是 8×8，它包含 2×2 个 4×4 cell，每 cell 2 token，共 8 个局部 KV。

32² 全图使用 8×8 cell，共 4×4 个 cell，32 个全局 KV。所有 64 个窗口共享这 32 个粗层 token。由此每个窗口检索 40 个 KV，局部上下文与粗层全局上下文在同一个多头注意力中交互。

| 张量 | 细层 | 粗层 |
|---|---|---|
| 源格点 | 64×64=4096 | 32×32=1024 |
| 压缩后 token（每个日期或方向） | 16×16×2=512 | 4×4×2=32 |
| 单窗口取出的 token | 2×2×2=8 | 全图32 |

窗口排布代码骨架：

```python
def q_windows(q):
    # [B,32,128,128] → [B,64,256,32]，复用行优先 to_cells
    b = q.shape[0]
    return to_cells(q, 16).reshape(b, 64, 256, 32)


def local_windows(x):
    # x = [B,16,16,2,32] → [B,64,8,32]
    b = x.shape[0]
    return (x.reshape(b, 8, 2, 8, 2, 2, 32)
             .permute(0, 1, 3, 2, 4, 5, 6).reshape(b, 64, 8, 32))


def global_tokens(x):
    # [B,4,4,2,32] → [B,32,32]
    return x.reshape(x.shape[0], 32, 32)


def undo_q_windows(x):
    # x [B,64,256,32] → [B,32,128,128]
    b = x.shape[0]
    return (x.reshape(b,8,8,16,16,32).permute(0,5,1,3,2,4)
             .reshape(b,32,128,128))
```

`K_B_local` 与 `V_AB_local` 使用完全相同的窗口 cell 顺序，`K_B_global` 与 `V_AB_global` 使用同一全局 token 顺序。每窗口先局部8，再全局32；反向同理。全局 token 尽量用 expand/小块拼接，不在整个128² Q 上 repeat 一份全局键值。Q 的窗口与源格点空间对齐用整数坐标，不涉及插值位置推测。Run1 固定 256×256 训练/评估，不在此次为任意尺寸输入添加复杂 padding/mask；输入尺寸不满足规范直接报错，未来单独扩展。

### 4.7 双向跨时相多头交叉注意力

在每个窗口 w，每个头 h（head_dim=8）：

$$C_{AB}^{w,h}=\operatorname{softmax}\left(Q_A^{w,h}(\bar K_B^{w,h})^\top/\sqrt8\right)\bar V_{AB}^{w,h},$$
$$C_{BA}^{w,h}=\operatorname{softmax}\left(Q_B^{w,h}(\bar K_A^{w,h})^\top/\sqrt8\right)\bar V_{BA}^{w,h}.$$

拼接 4 头，恢复 128² 空间图，并对双向结果求平均：

$$C=P_O((\operatorname{Merge}(C_{AB})+\operatorname{Merge}(C_{BA}))/2),$$

`P_O=Conv2d(32,32,1)`。这是**双向跨时相（cross-date）、跨层（cross-level）、多头（multi-head）、Q/KV 非对称（asymmetric）**的同一注意力，不是四个独立叠加的 attention 模块。跨层来自两个 K/V 源共同检索，跨时相来自 Q_A 读取 K_B、Q_B 读取 K_A；V 是匹配方向的成对变化值。避免用同日期 Q/K 或同源 QKV 冒称跨时相。

实现优先用 `torch.nn.functional.scaled_dot_product_attention`，不要手写生产路径 `Q @ K.T` 全量保存权重：

```python
def attend(qw, kl, vl, kg, vg, chunk_windows=8):
    # qw:[B,64,256,32], kl/vl:[B,64,8,32], kg/vg:[B,32,32]
    # 可将AB/BA放到batch维，使 B 在这里等于原始2B
    def split_heads(x):
        b, w, n, c = x.shape
        return x.reshape(b*w,n,4,8).transpose(1,2).contiguous()
    out = []
    for first in range(0, 64, chunk_windows):
        last = min(first + chunk_windows, 64)
        w = last - first
        k = torch.cat((kl[:,first:last], kg[:,None].expand(-1,w,-1,-1)), dim=2)
        v = torch.cat((vl[:,first:last], vg[:,None].expand(-1,w,-1,-1)), dim=2)
        q = qw[:,first:last]
        # K的LN32在压缩后的token上完成，进入此函数前统一处理
        z = F.scaled_dot_product_attention(split_heads(q), split_heads(k), split_heads(v),
                                           dropout_p=0.0, is_causal=False)
        out.append(z.transpose(1,2).contiguous().reshape(qw.shape[0], w, 256, 32))
    return torch.cat(out, dim=1)
```

上面是读出逻辑骨架，生产代码必须按实际 GPU 后端检查显存。FP32 不假设一定进入 FlashAttention；若 math backend 在 batch32 下不满足预算，将上述**纯 Q/K/V 注意力块**在训练中用 non-reentrant activation checkpoint 分窗口重算（不要把 BN、guide 或随机状态相关操作放进重算闭包），推理不重算。该策略应在预检中确定，并对所有含注意力臂一致使用，记录实际后端及 chunk 大小。不为某臂暗中改 AMP、batch 或有效步数。普通循环分块本身不能保证 backward 不保存全部块的中间量，因此必须以实测为准。

### 4.8 语义 guide 和方向一致性的边界

- 模块级测试：当 S1/S2、U、G1/G2 固定，交换双时相输入，Q、K、V 两方向交换，双向聚合结果应在容差内不变。共同语义与分配从上游获得，整个模型可能受现有 cg TAR 与共享骨干 BN 调用顺序影响，因此不承诺端到端严格 A/B 交换不变。报告整网交换差异。
- 训练用的 `mask` 不进入预测和分配；`return_aux` 不影响主预测结果。改变标签时不应改变任何 logits；只有诊断统计和 loss 变化。
- Guide 本身有区域监督、与粗尺度差异一致，但不保证高/低原型语义正确。特别是小目标在 G2 粗网格上可能不可分，必须测原型覆盖与分辨率敏感性。R/T0 和完整 Q 的存在不代表已经消除此风险。

## 5. 时空重参数化如何部署，以及开销预算

### 5.1 折叠公式（只在 eval 模式）

已有 `fold_conv_bn` 在 FP64 构造等价核。对时间投影中折叠 BN 后的参数，用上标 prime 表示：

$$W_A^*=W'_{c,A}+W'_s-W'_d,\qquad W_B^*=W'_{c,B}+W'_s+W'_d,$$
$$b^*=b'_c+b'_s+b'_d.$$

部署为 `Conv2d(2Cin,32,1)` 作用于通道拼接 `(X,Y)`。空间 RepDW3 将折叠后的 1×3、3×1 权重中心填充到 3×3，并加入 `alpha I` 的中心核：

$$W^*=W'_3+\operatorname{pad}(W'_{1\times3})+\operatorname{pad}(W'_{3\times1})+\alpha I.$$

bias 相加。T0 和两个 source V 的方向计算共享同一个折叠卷积，部署仍要分别计算两个方向，不能把非线性之前的两方向合并为一个方向后声称等价。SSR `RepLocalBlock` 使用现有 `RepDW3/RepPW1x1` 折叠；`fuse+BN` 通过已有 `fold_conv_bn` 折成带 bias 的单 PW，并显式保持 device、dtype，删除对应 BN。折叠仅在线性相加、无中间激活的位置成立。

注意力、softmax 分配、LayerNorm、SiLU、PixelShuffle、插值和 guide 不能折叠为卷积；部署图中保留真实执行的部分。旧 LEGACY 对照仍保留其两个 FineRefine BN（复现旧折叠策略），不可为了让新模型显得更快而修改旧对照。新 BN 若训练后折叠数值异常，不许调宽容差；先定位死通道或增益异常，再决定是否保留该 BN，并如实报告实际部署结构。

### 5.2 参数预算（手算估计，不是实测）

依据 Run13 CTRL 部署常驻参数 2,025,667（含注册的辅助参数，旧 FineRefine 保留 BN）。本方案按上面全部维度、bias 与 affine LN 计：

| 部分 | 新增部署常驻参数估计 |
|---|---:|
| SSR semantic 64→32 | 2,080 |
| T0 折叠时间 PW、空间 DW | 1,376 |
| R 12→16 | 208 |
| SSR 融合 PW（FULL 112→32） | 3,616 |
| RepLocalBlock(32) 折叠 DW、PW | 1,376 |
| 输出 32→4 | 132 |
| Q 投影与两个 LN | 1,728 |
| 两级 K 投影与 LN | 2,160 |
| 两级 V 时空折叠与共享 V 投影 | 6,368 |
| STRAC 输出 32→32 | 1,056 |
| 合计（FULL 细节头 + 注意力） | 20,100 |

旧 FineRefine 常驻约 3,009 参数（保留两个 BN），替换后整个 FULL 常驻部署估计 `2,025,667−3,009+20,100=2,042,758`，约 **2.043M**；REFINE 细节头约 7,764，常驻部署约 2.030M。该预算假设按本文定义、不新增额外位置表、投影和归一化；所有参数数量最终以实现后 `sum(p.numel())` 及实际预测图审计为准。训练参数多于部署参数。FIXED、PLAIN、FULL 常驻部署结构应等规模；由于 FULL/PLAIN 使用 guide，实际活跃推理参数可能较 FIXED 多原 guide 的193个参数（LN64 的128及 Conv 的65），常驻参数和实际参与 predict 的参数均报告。共享辅助 head 在新 predict 中不调用，仍在注册参数中计入；不可通过把它排除出统计人为减少常驻模型参数。

### 5.3 注意力计算与显存

每方向原生源共有 4096+1024=5120 位置，压成 512+32=544 个不同空间原型，空间压缩约 9.41×。每个查询实际检索 40 个 KV，与全源 5120 个位置的全局交叉注意力相比，pair 数减少128×；这是**稀疏窗口与压缩共同作用**，不能把128×全部归因于压缩。

对于单图双时相对，4 heads、总维度32：

$$\operatorname{MAC}_{QK+AV}=2\text{(方向)}\times2\text{(QK和AV)}\times16384\times40\times32=83,886,080.$$

约 0.084 GMAC（若 1 MAC=2 FLOPs，则约 0.168 GFLOPs，仅注意力矩阵乘）。不包含 Q/K/V 投影、软分配、归一化、local/global gather、插值、卷积、解码器或数据搬运。SSR/STRAC 卷积及完整网络计算量必须重新测量；不能直接继承 Run13 FLOPs。仅 QK+AV 的成本不代表端到端速度。

若在 batch32 下同时显式保存两方向 64 个窗口 4 头的所有 attention logits，则有 `2×32×64×4×256×40=167,772,160` 个 FP32 元素，单张矩阵约 640 MiB，还未计 softmax、梯度、其他特征。chunk=8 时单块约 80 MiB（仍需实测 backward）。因此：

- 预检记录 batch32 真实前/反向峰值 `max_memory_allocated/reserved` 与 `nvidia-smi` 进程峰值，不能只测 batch1 推理。
- 首选 SDPA；若显存超预算按第4.7节使用固定分块和纯注意力 checkpoint，重新核验全部含 attention 臂。
- 采用 FP32 共同训练协议，保留现有 cuDNN TF32 设置，严格折叠验证关闭全部 TF32。不得为仅某臂改精度以通过显存检查。
- 轻量效率目标：部署常驻 ≤5M，内部期望约2.1M；对 REFINE 和 FULL 实测相对 LEGACY 的 GMAC/GFLOPs、batch1 延迟、吞吐、显存。若精度增益不够弥补延迟/显存开销，不宣称轻量优势。先记录成本，再确定允许的并发，不以历史 11,200 MiB 作为本轮既定预留。

## 6. models 源码改动：逐文件执行规范

### 6.1 工作树与历史隔离

从已停止的 Run13 对应工作树 `a8875c6` 开始；先确认 `.codex/STATE.md` 与服务器 `pipeline_status.json`、实际训练进程一致。Git 历史和旧运行 `source_code.tar.gz/runtime` 是历史实验复现依据，不需要为了兼容历史任务保留一套双曲运行分支。禁止改动旧运行目录或使用旧 checkpoint 作为新一轮初始化。

```text
models/
├── train_CASA.py                         # 更新CLI、协议、manifest、诊断与resume
├── test_strac.py                         # 新单元/集成测试
├── model/
│   ├── casa_net.py                       # 主数据流与模式切换
│   ├── mobilenet_v2.py                   # 不改
│   ├── str_tar.py                        # 不改核心；复用 TemporalRep1x1
│   ├── str_dcr.py                        # 不改主体；复用 RepLocalBlock
│   ├── str_reparam.py                    # 复用已有折叠，必要最小 device/eval 修正
│   ├── fine_refine.py                    # 新：SSR + 最小 LegacyFineRefine 对照
│   ├── metric_tool.py                    # 保留已有指标，必要时加单测而非换算法
│   └── layers/
│       ├── __init__.py                   # 更新导出
│       ├── diff_guide.py                 # 从旧 hra_lsd.py 抽出 guide，权重语义不变
│       ├── temporal_spatial_rep.py       # 双向共享时空投影
│       ├── compress_kv.py                # cell、分配、池化、窗口工具
│       └── strac.py                      # 核心模块
└── README.md                             # 新主线结构、参数及开关说明
```

删除当前工作树 `models/model/layers/hra_lsd.py`、`lorentz_ops.py`、旧 `models/test_hra_lsd.py` 中仅针对 HRA 的活动入口（先检查仓库 `rg` 引用；历史工具可保留，但不依赖当前 models，旧运行从冻结 runtime 导入）。不要删除旧 Run13 脚本、结果、快照。若有其他活跃模块仍引用某文件，先核实用途再移除，不盲删历史资料。`DiffGuide`、`DiffGuideContext` 的必要接口迁移，取消无意义的 geometry/lsd 参数与半径诊断；不把新的普通注意力伪装为旧 HRA 模式。

### 6.2 `casa_net.py` 主数据流与接口

新 CLI 最小模式集合：`--module {legacy,refine,strac}`；仅 STRAC 模式接受 `--kv-mode {fixed,change}`、`--source-rep {plain,rep}`。默认 `strac/change/rep`。非 STRAC 不创建 attention 子模块，也不接受无效组合。`--tar-variant cg`、`--decoder-variant reparam` 固定。Run1 不提供其他注意力宽度、窗口、head 数、温度的自由组合 CLI（固定于该轮 config）。

保持 `forward(a,b,return_aux=False,mask=None)` 和 `predict(a,b)` 的协议：

```python
# 仅示意主数据流；保持旧 shared head 和 encoder 构造顺序
fa, fb = self.encoder(a), self.encoder(b)
tar, diff = self.tar(fa[1:], fb[1:])
pyramid = self.decoder.forward_pyramid(tar)
d1, d2, d3, d4 = pyramid

# 训练或return_aux时计算四级guide；只在change attention推理时计算G1/G2
needs_aux = self.training or return_aux
if needs_aux:
    g = self.context.guide(diff)
    aux = {'guide_logits': g}
elif self.module == 'strac' and self.kv_mode == 'change':
    g = self.context.guide(diff[:2])
    aux = None
else:
    g, aux = None, None

if self.module == 'legacy':
    coarse = self.head(d1)
    base = F.interpolate(coarse, size=fa[0].shape[-2:], mode='bilinear', align_corners=False)
    primary = self.fine(base, torch.cat((fa[0],fb[0]),1))
    primary = F.interpolate(primary, size=a.shape[-2:], mode='bilinear', align_corners=False)
else:
    s1 = self.fine.project_semantics(d1)
    u = F.interpolate(s1, size=fa[0].shape[-2:], mode='bilinear', align_corners=False)
    c = None
    if self.module == 'strac':
        s2 = self.fine.project_semantics(d2)
        c = self.context.strac(fa[0],fb[0],fa[1:3],fb[1:3],u,(s1,s2),
                                None if self.kv_mode=='fixed' else g[:2])
    primary = self.fine(a,b,fa[0],fb[0],u,c)

# forward: primary + head(d2), head(d3), head(d4) 上采样后的四级 logits
# return_aux=True → (logits_tuple,aux)；否则返回四级 sigmoid 概率
# predict: 复用相同主预测函数，仅返回 primary.sigmoid()，无额外 coarse head 或 guide 辅助输出
```

必须抽出唯一的 `_primary` / `_features` 实现供 `forward`、`predict`、诊断使用，不能维护两份不同数据流。`LegacyFineRefine` 在同轮控制臂完全复现 Run13 guide 模式的旧输入、零初始化、权重和 BN 行为。新 `self.fine` 仅构建 SSR 或 LEGACY 二者之一。

`context` 保留 `guide` 这个共享模块，`strac` 实例挂在 `context.strac`，方便当前 context 优化器分组延续。`context.axis_report()` 返回 mode、query_hw、query_tokens、source_hw、pool_sizes、tokens_per_cell、unique_kv_tokens、per_query_kv、heads、head_dim、cross_date、cross_level、source_rep、kv_mode、writeback 等真实字段。`set_diagnostics` 不再以 `geometry != 'none'` 判断，改为按实际模块能力或明确 `module` 标志。REFINE/LEGACY 的必要诊断单独支持，无模块时返回空记录而非伪造值。

### 6.3 初始化与优化器公平性

- 新一轮所有臂从同一 MobileNetV2 预训练文件重新初始化，不加载 Run13 探针或训练权重。
- 同 seed 下 `encoder`、`tar`、`decoder`、shared `head`、`context.guide` 的初始 state_dict 必须逐张量相同。按原构造顺序建立共同部分，guide 保持原 `torch.random.fork_rng()` 及 `context_seed=seed`。不得改变共享初始化的 RNG 消耗。新 SSR/STRAC 在独立 fork_rng 作用域构建。
- 四个新臂共享 SSR 的语义、raw、T0、mix、out 初始化；由于融合层有80和112列，显式生成并复制共同80列，新增32列用同一预注册的非零小幅初始化（例如标准差为共同列的0.25倍）；避免改变 fan-in 导致共同列初始化不公平。通过独立 generator 或明确复制实现，不靠全局 RNG 顺序碰巧一致。
- STRAC_FIXED、STRAC_PLAIN、STRAC_FULL 的共同 Q/K/V 主层初始化一致。PLAIN 与 FULL 的 source temporal `use_aux=False/True`、source spatial `use_aux=False/True`，**identity 残差均保留**，主卷积/BN/alpha 初值完全相同。复用 `skip_init` 及零初始化辅助分支；用单测验证共同主层与初始输出一致。若辅助初始化本身并非严格零输出，先修而不是强称公平。
- 所有新主预测头均非零初始化；不增加零 Gamma。REFINE vs LEGACY 无需初始输出相同，因为是头部整体重构对照；FIXED vs CHANGE 初始预测可以不同，因其分配机制不同。
- 优化器保持 Run13 共用协议：Adam 5e−4，betas=(0.9,0.99)，eps=1e−8；encoder/body coupled L2 1e−4；context 卷积/线性权重 decoupled 1e−4，其余 context 参数无衰减。`self.fine` 属 body，维持原分组；`context.strac` 按现有 context 规则。核查 `context_decay_names` 覆盖所有新投影和辅助卷积权重、BN/LN/bias 分组，所有 trainable 参数恰好属于一组，空组处理正确。不要额外为新模块单设更大学习率或替换 optimizer；若后续确定需要优化策略改变，另做对照。

### 6.4 `train_CASA.py`、评价、日志与 resume

1. 将 `PROTOCOL` 改为 `casa_strac_run1_v1`；CLI 删除 `--lsd-*`，按6.2添加 mode 选项；默认 val 选模，Run1 runner 强制 `selection_split=val`。
2. 保留原 BCE+Dice 四级权重 `(1,.5,.25,.125)`、guide area BCE 0.1、阈值 `logit>0`；不额外添加边缘损失、小目标权重、蒸馏或改变增强，以先归因结构。辅助 guide 的标签仍按原尺度 area pool，不改变定义。可用诊断揭示极小目标训练信号不足，但不得把新增 loss 当成主要创新。
3. `return_aux=True` 的四级 logits 保持形状 `[B,1,256,256]`；主损失必须回传 SSR、STRAC、guide 分配与共同主干。`evaluate()` 只用第一预测做 F1/IoU/Recall/Precision/OA/Kappa；固定 0.5。
4. 保留 `SpatialMetrics`、`ComponentRecall` 和 `per_image_cm.npz`；原图256²、8连通、1–16/17–64/65–256/257+ px、覆盖≥50%检出；保存各档分子分母、背景 FP、边缘 BF1@1/2px、内部 F1。验证每次 CPU 拷贝复用（避免旧代码注释与实现不一致）。正式 TEST 指标仍只读同一日志最后完整 TEST 区块。
5. `run_manifest.json` 记录新的全部结构字段、guide 推理是否启用、实际执行/训练参数、预训练来源、seed、loader、optimizer、数据划分、步数、dtype、SDPA 后端与 checkpoint 策略。删除过时 lsd、hyperbolic 字段及不实的“guide全部训练专用”说明。可保留必要通用字段兼容项目 collector，不能写伪默认值。
6. `last.pth` 保存 model、optimizer、步数、epoch、best_state_dict、RNG、train/eval generator。修复旧代码把 `test_loader.generator` 保存为 evaluation RNG 而恢复给 `select_loader` 的不一致：本轮保存 `select_loader.generator.get_state()`，仅恢复当前协议的同 arm/dataset/seed。续训时严格校验结构、训练协议、scheduler、loader 和预算，旧 Run13 checkpoint 不允许 resume。保存采用原子 replace。
7. 最佳 val F1 相同时沿用后轮更新。诊断通过显式 `begin_diagnostics/finish_diagnostics` 或独立 probe 捕获，不每个 batch 重复 GPU→CPU 同步；正常训练日志记录便宜的聚合统计，详细分支和 AUC 用固定 val 样本/最佳模型单独执行。输出完整原始计数，不在写入时过早四舍五入。
8. `switch_to_deploy` 只调用已经存在的 TAR/DCR 折叠、新 SSR 折叠及 STRAC 的 source Rep 折叠。传入 eval 模型并 deepcopy；部署图保持推理 guide 必要部分。验证四级输出及 `predict`；保存实际部署权重/manifest（按项目既有约定），不覆盖训练 best 权重。未通过折叠时先停止部署评价并定位问题。

## 7. 新建 `train_scripts/CASA-STRAC/Run1/`：实验矩阵与运行管理

### 7.1 五个预注册实验臂（不再运行 HRA）

| arm | mode | SSR | attention KV | source V temporal/spatial | 作用 |
|---|---|---|---|---|---|
| LEGACY | legacy | 旧 FineRefine | 无 | 无 | 同轮旧 CTRL，基线 |
| REFINE | refine | 新 SSR | 无 | 无 | 单独验证新细节头（含T0、R、直接读出） |
| STRAC_FIXED | strac | 新 SSR | 固定棋盘格两原型 | rep | 同 token 预算、非数据依赖压缩对照 |
| STRAC_PLAIN | strac | 新 SSR | 变化感知两原型 | plain（无额外训练支路） | 相同部署核形状的重参数化对照 |
| STRAC_FULL | strac | 新 SSR | 变化感知两原型 | rep | 完整候选 |

所有含注意力臂的 heads=4、Q维度=32、窗口16²、两级 K/V 数量及输出融合完全一致。PLAIN 仅关闭 **source V** 的多分支辅助结构，T0、SSR fusion、TAR、DCR 仍相同，不能称为“整网无结构重参数化”；其空间 identity 残差与 FULL 一致，部署都是单 DW3×3。

对照归因：

| 对照 | 解释范围 |
|---|---|
| REFINE − LEGACY | SSR 整体重构（多通道语义、T0、R、直接子像素输出）贡献；不是其中某一算子的独立贡献 |
| STRAC_FIXED − REFINE | 在新细节头上加入跨时相跨层检索与 source V 的整体贡献 |
| STRAC_FULL − STRAC_FIXED | 变化感知 KV 分配相对于固定空间分配的贡献（同 token 预算） |
| STRAC_FULL − STRAC_PLAIN | 相同注意力、相同部署核形状下 source V 的训练期多分支效应 |
| STRAC_FULL − REFINE | 完整 STRAC 的独立功能贡献 |
| STRAC_FULL − LEGACY | 整体方法收益 |

Run1 不同时加入自注意力、单头、单层、全局无限 KV、边缘 loss 等训练臂。若 FULL 通过功能门，再按事先明确的机制问题，新增同预算 cross-date vs same-date K、跨层全局 vs 局部等对照；必要时补 SSR 中 R/T0/子像素输出的独立消融。没有这些对照之前，不能单独宣称多头、跨层、跨时相、子像素或方向卷积各自都带来提升。

### 7.2 训练协议与任务数

| 设置 | Run1 |
|---|---|
| 首批数据集 | SYSU-CD-256、LEVIR-CD-256 |
| 随机种子 | 2334、2335，context_seed 同对应 seed |
| 批量 | 32；workers=1 |
| 输入与标签 | 普通双 RGB，256²；label gray≥128；ImageNet normalize |
| 数据增强 | 与 Run13 同步 resize、随机裁剪恢复、翻转、90°旋转、时相交换；A/B/label 几何一致 |
| 学习率 | 5e−4；Adam(0.9,0.99), eps=1e−8；原 weight decay 分组 |
| 学习率调度 | 全局200步 warmup，poly 0.9；保留对应实际代码，不误述为旧 Run7 实现 |
| 训练预算 | 40K 向上取整至整 epoch；SYSU 40125/107epoch，LEVIR 40182/181epoch（启动时核实 loader 长度） |
| 选模与阈值 | 独立 val F1，固定0.5；同分更新；test 仅描述预先固定模型 |
| 训练初始化 | 全部从 MobileNetV2 预训练重新初始化 |
| 精度 | FP32，现行训练 cuDNN TF32 策略一致；严格折叠检查关闭 TF32 |

5臂×2数据集×2seed = **20项正式训练**，全部为新任务，不复用旧 Run13 CTRL。优先执行 SYSU 的 LEGACY/REFINE 双种子，再执行 SYSU 其余三臂，最后 LEVIR 五臂；允许根据已授权 GPU 和实测显存填补空位，但不得因为调度选择 seed 或丢失失败记录。全矩阵是预注册计划，不需要在第一批结果未出来时临时加臂；若出现数值、显存、模型未参与训练等严重阻塞，停止受影响任务并向用户报告，不自行重启或切换协议。

**不从 Run13 TEST 选择阈值、数据子集、结构或 seed。** Run1 默认与之前共同协议比较：预先固定20个臂，val 裁决全部候选，正式 TEST 可在每个预注册臂完成并锁定 best 后按统一脚本记录，不用 test 决定后续改动。若要更严格地隔离后续结构决策，可将 test 执行集中到全部训练结束后的冻结评价阶段（需在启动前统一落实，而非部分臂采用不同口径）。Run1 先不自动训练 WHU/CDD，候选通过门后另授权在 WHU/CDD 以同协议评价，最终四库统一报告。

### 7.3 训练目录和脚本职责

```text
train_scripts/CASA-STRAC/Run1/
├── PROTOCOL.md         # 固定结构、5臂、超参、裁决门和本文件关键约束
├── config.py           # ROOT/RUNTIME/CHECKPOINTS、arms、seed、data、job顺序
├── environment.sh      # 复用当前 casacd 环境路径
├── environment_probe.py
├── bootstrap.py        # 打包并冻结本轮models与必要脚本，沿用现有manifest
├── validate.py         # pytest + 结构检查、梯度、折叠、参数、SDPA布局
├── prepare.py          # 真实数据短训+完整val冒烟、生成实测scheduling.json
├── run_one.py          # 唯一单任务启动入口，参数显式传入
├── pipeline.py         # 唯一调度器，进程锁、GPU布局、状态与失败留存
├── benchmark.py        # best与折叠图实测、相同输入和精度
├── collect_results.py  # 正式日志完整TEST块与val记录，历史账本追加
└── compare.py          # 配对seed、功能门、小目标和效率裁决
```

`config.py` 推荐常量：

```python
PROTOCOL = 'casa_strac_run1_v1'
DATASETS = ('SYSU-CD-256','LEVIR-CD-256')
SEEDS = (2334,2335)
BASE_ARMS = {
    'LEGACY':       dict(module='legacy'),
    'REFINE':       dict(module='refine'),
    'STRAC_FIXED':  dict(module='strac',kv_mode='fixed', source_rep='rep'),
    'STRAC_PLAIN':  dict(module='strac',kv_mode='change',source_rep='plain'),
    'STRAC_FULL':   dict(module='strac',kv_mode='change',source_rep='rep'),
}
# 统一tar=cg, decoder=reparam, selection_split=val, bs32, 40K
# ARM_ORDER按上表；任务键 arm-seed/dataset；ROOT和CHECKPOINTS使用新路径
```

复用 Run13 的 `pipeline.py`、`bootstrap.py` 等成熟逻辑，只改协议、矩阵、路径和实测预留。实际 GPU 使用必须先查看 `nvidia-smi`、服务器状态与用户本轮授权；两张 RTX5090 不是默认可独占。仅启动本轮唯一调度器，不终止他人任务。`pipeline_status.json` 记录 active/placement/completed/failed/stopped 及时间；失败保留权重/日志，检查完整 TEST 是否真正存在，不能把仅有 best 权重的中断任务标为完成。禁止把旧 Run13 路径、旧 lsd 配置、旧预留复制成活动配置。

`bootstrap` 继续使用项目现有 runtime/source manifest 和快照机制，不新增无用哈希/兼容框架；冻住实际运行版本后不覆盖。正式执行前必须确认用户允许训练，预检通过不等于授权。

## 8. 代码修改完成后的第一阶段：静态与数学检查

目标：尽早发现实现不正确、数据流错位、模型支路被绕过，不靠40K步训练才发现问题。用 CPU pytest + CUDA 复核，不仅仅运行 `py_compile`。所有失败给出定位、输入、误差和对应文件；修复后重跑受影响测试。

### 8.1 形状、完整 Q、压缩和跨层空间对齐

| ID | 检查 | 通过条件 |
|---|---|---|
| S01 | 五臂 batch1/2，256²输入，forward/return_aux/predict | 四级 logits 形状正确，guide 四级分辨率正确，predict 同首级 sigmoid |
| S02 | 完整 Q 计数 | 每方向16384个位置；窗口64×256；无 query pooling/selection |
| S03 | KV 计数 | local 原型512、global32；每查询40；两方向 shape 一致 |
| S04 | cell 排序 | 用 `arange` 位置标记，to_cells、local_windows 与独立循环参考逐项一致 |
| S05 | query window 逆变换 | `undo_q_windows(q_windows(q))` 严格恢复 q，包含非连续输入 |
| S06 | K/V 同分配 | 构造可识别的线性位置编码，显式循环加权参考一致；同一位置同时用于两个日期 K 和双向 V |
| S07 | 权重数值 | 正负权重非负、每原型和1，恒定分数均匀，极端分数有限；固定棋盘格两原型在非恒定输入不重复 |
| S08 | 双向方向 | 人工 A/B 不同内容，对照显式 Q_A→K_B,V_AB；不能误取 K_A 或颠倒 V |
| S09 | 跨层检索 | 两尺度 token 位置与数量正确，替换任一源时上下文可改变；不能仅拼接 shape 却丢弃一层 |
| S10 | 多头 | 4 heads 各8维，显式 attention FP64/FP32 小尺寸参考一致，缩放仅一次 |
| S11 | 子像素顺序 | PixelUnshuffle/Shuffle round-trip，4个子像素通道各产生指定位置的 logits；不插值主预测 |
| S12 | 防泄漏 | 更换 mask/labels 或 return_aux 不改变 eval 的主 logits，guide 不读取 GT |

用不同值和位置构造确定性输入，不只用全零/全一张量。对不合法的窗口尺寸、形状、模式及错误通道显式报错。测试代码 `models/test_strac.py` 使用 pytest 的真实入口 `python -m pytest models/test_strac.py -q`，`validate.py` 调用该入口；禁止只执行一个没有 main 的 test 文件却认为所有用例通过。

### 8.2 时空重参数化与公平初始化

- 分别对 `BiTemporalSpatialRep(16/24/32)` 的 AB/BA、SSR fusion+BN、RepLocalBlock，以及完整五臂检查 eval 折叠前后的输出。人工设置 BN running mean/var、bias、非零辅助核和 alpha，不能只验证刚初始化零分支。
- 主卷积及共同 BN 参数与共享初始化逐张量比较，检查 LEGACY vs 冻结 Run13 CTRL 的同 seed 初始预测（同设备、同预训练、相同后端）；新臂的共同 encoder/TAR/DCR/head/guide 必须相同。
- STRAC_PLAIN vs STRAC_FULL 在同初始主权重和零辅助分支时，eval 主预测应一致（容差内）；在真实短训之后允许不同。不能要求所有新臂初始输出等于 LEGACY。
- FIXED vs FULL 在非恒定 guide、非退化输入下应具有不同分配和输出；通过特定构造证明改变 source V、K、Q 或 R 子像素能改变主预测。初始输出若完全相同且所有梯度也为零，应追查是否接错路径。
- `switch_to_deploy()` 连续两次调用应等价，不新增重复模块；严格检查设备、dtype、padding、bias、训练分支删除状态及 deployed 参数数。
- 同图 A=A：检查 finite、局部差分原始 R0=0、对称输出；由于 T0/V 带内容项，不能硬要求初始预测为全0。整网 A/B 交换在训练与 eval 的差异分别记录；对新增模块在固定共同语义/guide 下必须通过交换对称性测试。

### 8.3 任务梯度与 no-op 检查

只用主 BCE+Dice，不加 guide aux loss，使用真实含变化和背景的样本检查下列参数的梯度 `isfinite`、norm、是否非零：

| 组 | 重点 |
|---|---|
| encoder / TAR / DCR | 主任务仍能反传至共同主干 |
| SSR | sem、T0 主/差分/空间分支、raw、fuse、mix、out |
| STRAC | Q投影、两级K投影、两级source temporal/spatial、V投影、O投影 |
| guide | CHANGE 的 G1/G2 分配到主损失的梯度；FIXED 主任务不应强制要求 guide 梯度，原 aux loss 下仍有梯度 |

记录初始、第1/4/20个 optimizer step 的梯度与更新范数比；对新主路径不应出现 Run13 的双零门控。零初始化的辅助重参数化分支个别参数首步可零（例如序列低秩中第一层被零 BN scale 门控），应在若干步后验证激活并区分设计预期，不强制每个单参数每一步非零。源 `use_aux=False` 的 PLAIN 不应注册不存在的辅助参数。对两个日期共享权重的反向梯度合计检查，不因为只看一个方向误判。

用 `torch.autograd.grad` 或独立 backward 区分 primary-only 和总 loss 梯度，不把 Adam weight decay 更新当作任务贡献。无论 no-op 守卫或梯度为正，都不代表实际提升，需下一阶段验证。

## 9. 第二阶段：真实数据预检（训练前必须完成）

只使用 train/val，服务器上的正式训练目录不写入冒烟产生的权重。预检 scratch 路径放 `analysis/preflight/`；每臂每次重新从同预训练初始化，不复用预检权重到正式训练。

### 9.1 真实 batch32 短训

- 在 SYSU、LEVIR 均为五臂执行真实 batch32 的前向/反向/optimizer 更新（至少20步，先测第1步和第4步的任务梯度；可按需要增加至100步，预算在运行前确定）。不能用合成随机 tensor 或 sigmoid 转回 BCE 替代生产训练 loss。
- 记录各 arm loss 曲线、finite、梯度、显存、step time、源 V 的实际输出、Q/K/V norm、投影梯度、T0/R/U/C 相对幅度。固定重复小批次的过拟合测试仅用于排查训练路径断裂，不作为泛化证据，不作为训练初始化。
- 使用完整独立 val 至少跑一次所有模式（尤其 FULL 的4000张 SYSU 和1024张 LEVIR），验证小目标统计、guide 推理计算、branch probe、manifest 与日志。短训 val 只检查流程和数值，不以它提前判断方法最终胜负。单臂随机/短训权重的低 F1 不是失败理由。
- 从真实训练后权重复制并切换部署，strict FP32（禁 cuDNN/ matmul TF32），对固定 val 子集检查四级输出最大绝对差、首级逐像素 XOR（不是正像素计数差）、`predict` 一致性。沿用首级概率 maxdiff ≤2e−4，期望二值差0；若出现阈值附近翻转，报告位置、概率距离并复核，不以总正像素数量相等替代一致性。新增局部 fold 的中间特征也检查，定位误差来源。
- SDPA 小尺寸参考、chunk=8 与 unchunked（可用小 batch）、checkpoint 开/关的前向和梯度相同（固定容差并报告）。正式 FP32 实际 backend 由 profiler/环境记录验证；不得只凭 API 名称宣称 fused kernel。

### 9.2 运行与显存验收

- 记录 torch/CUDA/cuDNN、GPU 型号、device、实际 batch、精度、SDPA 后端、allocated/reserved 峰值和进程占用；每 arm 真实训练至少一次 batch32。若 OOM，记录外部进程、空闲显存、该 arm 开销，不直接改成更小 batch。
- 计算每 arm reservation（以实测峰值 + 安全余量），按当前卡空闲和实际外部任务决定单槽/双槽，`scheduling.json` 记录每张已授权 GPU 的预算。Run13 有 OOM 历史，不能从两条任务简单相加 2×11GB 就假设安全。
- `prepare.py` 只有 S01–S12、折叠、主任务梯度、真实短训、完整 val、参数预算与环境检查全通过才写 READY。没有 GPU 可用则记录 pending，不绕过预检。
- 服务器流程（路径以当前 `.codex/SERVER.md` 为准）：确认 Run13 停训/无遗留 → 本地 pytest/validate → `bootstrap.py` 冻结新 runtime → 服务器环境检查 → `prepare.py --fold-device cuda` → 生成预检报告和实测排程 → 用户审核并授权 → `pipeline.py` 启动。具体 CLI 由新脚本实现，不能照抄不存在的参数。

## 10. 第三阶段：训练中和训练后诊断（重点防止 Run13 的失活再次发生）

新建 `tools/CASA-STRAC/Run1/` 放独立诊断脚本，实际输出到 `outputs/CASA/` 对应新 tag 的 `analysis/` 目录（本地使用 `outputs/CASA-STRAC/Run1/analysis/`，服务器用新日志根目录的 `analysis/`）。使用冻结 runtime 导入，不使用更新中的工作树解释旧运行。不改变原模型权重，不回写正式 checkpoint。建议文件：`branch_probe.py`、`token_probe.py`、`discrimination.py`、`baseline_probe.py`、`report.py`。可复用 Run13 工具公共实现，但必须修正此前统计错误。

### 10.1 分支贡献诊断（best + last，SYSU + LEVIR）

对 LEGACY/REFINE/FIXED/PLAIN/FULL 两个 seed，在完整 val 固定阈值0.5比较正常预测及以下反事实。只关闭融合输入或替换分配，不重新训练，不修改 BN 统计，不重新计算不同的共享 backbone 随机特征。

| mode | 处理 | 检验 |
|---|---|---|
| full | 正常模型 | 参考 |
| no_R | R 置零 | 原图子像素证据是否影响预测 |
| no_T0 | T0 置零 | 高分辨率局部时空特征贡献 |
| no_U | U 的最终融合输入置零，Q 中原语义保持不变 | 直接语义融合贡献（不等于移除全部语义） |
| no_C | C 置零，其他输入固定 | STRAC 的条件贡献 |
| only_U | T0/R/C 均置零 | 是否再次主要依赖粗尺度语义 |
| only_detail | U 的融合输入置零（如仍存在 C，注明 C 含语义） | 局部细节路径依赖程度，不声称无语义 |
| fixed_assignment | CHANGE checkpoint 中仅换成固定棋盘格权重 | 学到的动态分配是否产生实际差异 |
| uniform_assignment | 两个均匀 token，专用反事实不作为训练对照 | 原型退化后预测是否不变 |
| local_off / global_off | 从注意力源中移除一组 token 后 softmax 重新归一 | 两尺度条件贡献；token 数改变，不能当等预算消融 |
| swap_K_date | 固定 Q/V，仅将另一时相 K 替换为同日期 K | 诊断跨时相 K 依赖；不是最终公平训练消融 |

对于 LEGACY 仍用旧 `full/no_fine/coarse_only`；REFINE 不存在 C，记录 N/A 而不是填零后参与 STRAC 平均贡献。没有路径的探针不执行。`only_U` 的情况下如果 no_T0/no_R/no_C 未使指标下降，不能宣称细节路径已被使用。必要时比较融合前的 U/T0/R/C 逐通道 RMS、归一化后特征、最终 logit 差、像素翻转率、边缘/小目标区改动，而不只看 feature RMS。

输出至少包括：每图 TP/FP/FN/TN、四档组件召回和像素召回、BF1@1/2、背景 FP、变化与背景 logit 差统计、完整阈值固定 F1。若没有主任务贡献，即使 attention 熵低、guide AUC 高或梯度非零，也不能宣布机制有效。反事实置零可能引入分布偏移，因此因果结论以独立训练臂为主，反事实用于机制定位。

### 10.2 压缩原型与注意力诊断

对原生 64²、32² 两级分别输出（两方向分别统计）：

- G 的概率与 GT area occupancy 相关性、ROC-AUC/AP（原 guide 定义）；记录实际变化分数的 cell 内标准差、裁剪率、平坦 cell 比例。
- 两种原型的分配熵/有效支持 `exp(entropy)`、正负权重重叠 `sum(min(w+,w-))`、K/V 原型 cosine 与范数差；报告被压为近重复的比例。不是单凭熵高就认为注意力失活。
- 以原图 mask 的 area pooling 计算源位置的变化占比，再用同一 w 得到原型加权占比；比较高/低原型的变化占比、覆盖不同面积的变化组件及背景纹理响应。使用 GT 仅统计，绝不参与 forward。原型“高变化”需由数据证明，不能先当标签。
- 统计每头 local/global token 的注意力质量（mass）、高/低证据原型 mass，注意力熵、头间相似性及最大值分布；可在固定采样窗口以显式 QK/softmax 重算，禁止为了记录注意力在生产 forward 保存完整巨矩阵。
- 同一图的 native vs fixed_assignment，及局部/全局移除，比较最终预测变化和分区域指标。若 Q/K/V 特征有差异而 logits 基本不变，仍属于读出未有效利用，不能重复 Run13 的错误结论。
- 若源 V rep 的部署收益存在，比较 FULL/PLAIN 的训练期各分支输出、主任务梯度、折叠后的有效核及其最终指标。注意力不是被重参数化为卷积，只是 V 构造中的卷积被折叠。

### 10.3 小目标、边缘与背景纹理判别性（修正旧诊断口径）

全量训练标签与验证标签分别统计面积分布，报告每档组件数、像素数、空图率。所有预测空间指标在 **256²** 上计算；不再用 `mask[::2,::2]` 丢失目标。若分析中间128²特征，有两种明确口径：将 scalar 或通道特征 bilinear 上采样至256² 后与原 mask 比较（说明这是插值后的响应，而非恢复信息）；或按2×2面积占比/any-overlap 映射标签，并明确记录混合单元、覆盖率和剩余目标数，不能将二者混用。子像素输出本身直接256²，不做插值。

固定区域划分：变化内部、真边缘、1–16/17–64/65–256/>256 px 组件、同目标的邻近非变化环、远处背景、纹理背景、FP/FN 区域。邻近环必须排除所有 GT，并按同一个对象/图像配对，避免把极小目标与大型建筑边缘的邻近背景混成错误负样本。纹理背景阈值预先从固定 train 样本统计（或全 val 无监督统一口径），不要使用第一张偶然图像的阈值。所有模式共享采样索引和负样本预算，记录 RNG。

- 特征统计：U、T0、R、C、融合特征、logits 的标量 RMS、均值/分位数；对每档目标以对象为单位统计响应及其背景环差。RMS AUC 仅评价响应排序，不声称多通道信息不存在。
- 如需判断是否包含可解码信息，额外用固定 train 子集拟合简单线性 probe，在 val 上评价（不参与正式训练、不把 probe 权重回写）；分别比较 U、T0、R、C 以及组合，统一采样、标准化和 probe 训练预算。不能在 val 上拟合再用同一 val 宣称判别性。
- 同时报每档组件召回、像素召回、精确分子分母、BF1@1/2、内部 F1、背景 FP、总体 F1。面积1–16 px SYSU val 仅98个组件时，1个组件约1.02 pp，必须展示实际数量及不确定性；极小目标与其他小目标不能合并掩盖下降。
- 固定样本可视化：按 train/val 的 GT 面积、困难模式及 CTRL 错误定义选样；固定 ID 列表、所有臂相同样本，包含随机样本和失败样本。输出 A、B、GT、预测、FP/FN、原生 U/T0/R/C 热图、guide 与原型分配、局部/全局注意力。禁止事后只选有利图片。记录图像来源和分辨率，生成的中间特征/图像不提交 Git（可按项目规范归档摘要）。

### 10.4 训练动力学与底座退化监测

- 每 epoch 全量 VAL F1、loss、Recall/Precision、边界/组件指标；训练 loss 的 `main` 与 `aux` 分开；同一 loss 组成才比较绝对量，关注 train/val 随时间趋势及最佳/末轮差距。
- 每个 epoch 记录 SSR 与 STRAC 关键参数 RMS、BN running_var/scale/bias 的分布、近零通道数量（定义如 RMS<1e−5，并报告相对尺度判据）、激活前后范数、任务梯度。诊断至少固定早期（如1/4/10 epoch）、best、last；不得仅保存最后一个 val batch 后称为全验证集统计。
- 特别检查 SSR 融合权重的 U/T0/R/C 输入列块贡献、输出子像素四通道的统计与 checkerboard 错误。注意 BN 缩放可改变特征绝对幅值，需结合 logit 反事实与实际指标。
- 若 SYSU 再次出现第4–36 epoch best、后续 train loss 降而 val F1 下降，按同轮 LEGACY 区分共同泛化问题与新增机制问题；不擅自调整早停、训练步数或挑 seed。若持续退化同时两条新细节路径均无贡献，判定需要重新考虑优化/结构，不增加更多注意力。
- 对新 LEGACY 与冻结 Run13/Run12R 的 CTRL：核对同 seed 共同初始化、loader generator、前若干批索引/增强、LR、训练配置和初始 logits；不要用相同初始化断言完整 RNG 轨迹一致。跨轮差异只作背景描述，本轮判定以同轮对照为准。

### 10.5 统计与报告规范（修复 Run13 诊断生成器）

所有指标内部以 [0,1] 保存；打印百分点用 `100*(a-b)`；F1 百分数用 `100*a`；先判定后四舍五入。HRA 已移除，不再生成无意义的 H 统计。分别计算有注意力的六个臂-种子贡献（每库），不要把 LEGACY/REFINE 的缺失值视作零加入平均。每个对照按相同 dataset+seed+split+checkpoint+mode 键配对，核对样本 ID 顺序。

如需置信区间，使用相同 val 图像的配对 TP/FP/FN 重采样，重算 pooled F1；按独立原始场景分组（如数据划分具备场景 ID）优先 scene-level bootstrap。不要把同一图跨模式/seed 的重复行当成独立样本；图像 bootstrap 只描述采样不确定性，不代替跨 seed 稳定性。两 seed 分开报告与算术均值，必要时列范围；少量种子不能声称显著或稳定普适提升。

## 11. 第四阶段：正式结果裁决与部署实测

### 11.1 预注册判据（VAL，不读 TEST 裁决）

沿用历史预注册效应量的量级（0.59 pp 模块级，0.36 pp 单轴，跨库不劣于−0.36 pp），它们是项目内部经验阈值，不是由两 seed 证明的统计显著性。首要库 SYSU，LEVIR 为迁移性检验。

| 评价轴 | 判据（两个配对 seed） |
|---|---|
| SSR 贡献 | REFINE−LEGACY 在 SYSU 平均 ≥+0.36 pp、两 seed 同正；LEVIR 平均 ≥−0.36 pp；边界 BF1@2 平均至少 +0.36 pp，且小目标保护门成立，才能称 SSR 取得可验证的细化收益 |
| STRAC 功能 | FULL−REFINE 在 SYSU 平均 ≥+0.36 pp、两 seed 同正，LEVIR ≥−0.36 pp；小目标保护门成立 |
| 变化感知分配 | FULL−FIXED 在 SYSU 平均 ≥+0.36 pp、两 seed 同正，LEVIR ≥−0.36 pp |
| V 重参数化 | FULL−PLAIN 在 SYSU 平均 ≥+0.36 pp、两 seed 同正，LEVIR ≥−0.36 pp；部署核形状/参数一致，实际效率不劣于合理测量噪声 |
| 整体最终 | FULL−LEGACY 在 SYSU 平均 ≥+0.59 pp、两 seed 同正，LEVIR ≥−0.36 pp，且边缘、小目标保护与部署门全部通过 |

小目标保护门：对预定候选与相应控制，在两个库、每个配对 seed 上，1–16px 档的组件召回、像素召回均不得下降超过1.00 pp，背景 FP 率上升不得超过0.05 pp（沿用 Run13 保守约束）；额外报告17–64、65–256档，若连续下降需记录并不宣称细粒度增强。边缘门：最终候选相对 LEGACY 的 SYSU BF1@2 平均至少+0.36 pp，BF1@1 平均不下降，LEVIR 两个边界指标平均下降不超过0.36 pp；若只是保持不降而没有改善，不能宣称边缘提升。若要宣称“小目标更强”，除保护门外，还需至少一个小面积档的组件/像素召回在两个 seed 上同向改善，另一个库无明确退化，并结合实际目标计数。阈值预先写入 PROTOCOL，不从结果倒推。

若 FULL 未过门但 REFINE 过门，保留 SSR 作为已验证的候选底座，不能继续宣称 STRAC 有效。若 FULL 相对 REFINE 有效但 FULL−FIXED 不过门，说明检索可能有用但变化感知压缩缺乏独立依据，考虑保留更简单方案而非强化创新宣传；若 FULL−PLAIN 不过门，则不能主张 source V 多分支训练带来精度优势。即使整体有效，也只报告通过验证的机制，不把全部模块写成各自有效。任何对照缺数据都标 pending，不填0。两 seed 反向或临界，只有在事先规定的比较轴上申请补一个 seed2336，相关控制和候选一起补，所有种子全报；不能使用 TEST 触发补种子。

正式报告同时给出全部预注册臂的 TEST 描述（只读最后完整 TEST 块），按同口径记录 Recall、Precision、OA、F1、IoU、Kappa。不得凭某个 seed 的 TEST 高分替代 val 裁决。LEVIR、SYSU 仅首轮两库验证，尚未证明 WHU/CDD 的效果，也不能宣称 SOTA。

### 11.2 `benchmark.py` 与实际部署检查

- 使用每臂训练得到的 val best 权重，按相同折叠策略和输入运行；fresh 初始化只用于预检，不作正式效率替代。
- RTX5090 同一物理卡、记录设备名、PyTorch/CUDA版本、FP32/TF32/AMP设置、输入 `(1,3,256,256)×2`、同一执行模式 `eval+inference_mode`、GPU空闲情况。建议100次 warmup、300次计时（CUDA events 或明确同步），报告 p50、p95、mean ms 和 batch1 FPS=1000/mean_ms；不要将 batch 吞吐 FPS 混为单图延迟。
- 峰值显存同时报 allocated/reserved，重置峰值统计；单模型推理与 batch32 训练显存分开，外部占用另记。
- 常驻训练/部署参数与实际活跃 predict 参数均报；实际模型文件大小可另记，不用优化器文件大小代替部署模型。
- THOP/其他工具若不统计 SDPA、softmax、cell pool、LN 等，额外按本文矩阵乘公式及实测操作补充，清楚区分 GMAC 和 GFLOPs；报告未覆盖的运算，不把遗漏部分的 FLOPs 当作完整值。避免重复将工具已统计的矩阵乘再加一次。
- Strict fold 检查在真实 best 权重进行，首级概率最大差≤2e−4，逐像素 XOR 和四级差都列出。真正的 `predict` 图不得包含不需要的辅助输出；STRAC 的 guide（G1/G2）是实际推理依赖，不能误删或将其参数排除。
- 目标为轻量部署与性能的共同改善。预检阶段测得 LEGACY/REFINE 后记录参考成本；FULL 若部署≤5M 但延迟或显存明显增加，必须结合实际精度增益讨论是否值得，不直接宣称极轻量。效率结果本身不替代精度和机制证据。

## 12. Codex 最终交付清单与停止条件

### 12.1 本次修改交付（在用户授权正式训练之前）

- [ ] `models/` 主线仅保留 LEGACY 对照、新 SSR、STRAC 三类必要入口；没有双曲和 HRA-LSD 活动依赖。
- [ ] 旧 backbone、TAR、DCR 主体不变；DiffGuide 提取后的共同初始权重和目标一致。
- [ ] 五臂模型结构、张量、运行路径、共享初始化、参数预算与部署形状审计完成。
- [ ] 新目录 `train_scripts/CASA-STRAC/Run1/`、`PROTOCOL.md`、配置和唯一调度器完整，路径不与 Run13 混淆。
- [ ] `models/test_strac.py`、`validate.py` 和预检脚本能真实执行；所有静态/参考/梯度/折叠检查通过。
- [ ] 实际 CUDA batch32 真实数据短训、两库全量 val 冒烟、SDPA 后端、显存与排程报告齐全。
- [ ] 新诊断工具就绪，能独立对冻结 checkpoint 运行分支、token、判别、底座四类检查。
- [ ] 更新 README、models/README、AGENTS.md 中过时主线描述和 `.codex/STATE.md`；记录确切待执行协议、结构与工作树状态。Git 仅提交授权的源码、文档、指标及规定快照，不提交数据、权重、凭据或 outputs。
- [ ] 生成审核报告，列出通过/失败/尚未执行项及修复决定；不宣称没有实际运行的检查已通过。
- [ ] 正式启动前向用户提交预检报告并等待新主线训练授权。

### 12.2 必须停止并报告的情况

出现以下任一情况，不用继续堆模块或擅自重启：

- 生产输出与测试参考不一致、K/V 空间错位、标签泄漏、折叠失败、NaN/Inf。
- 新主预测分支被粗尺度直通绕过，或 STRAC/SSR 必要主路径在真实 batch 上持续没有任务梯度且定位不明。
- 实测显存不足或外部任务挤占资源，当前授权 GPU 无法安全运行；保留日志，等待用户安排，不占用他人卡。
- 发现训练初始化、数据口径、优化器或协议不匹配；不能用旧 Run13 结果冒充新对照。
- 正式结果无法支持核心假设：根据第11节区分“细节头有效”“注意力有效”“变化感知有效”“重参数化有效”，而不是继续无目标试验。

## 13. 文献依据及创新边界

下列资料用于支持方法设计中的基础技术选择，不是对 STRAC 性能的证明。Run1 不直接引入任何外部模型代码；使用现有仓库重参数化算子、PyTorch 标准算子和新的明确数据流。若后续引用/移植，按项目规则更新 `models/SOURCES.md`（若存在）与参考文献索引，核对许可证与实际源码。

| 工作 | 已核实出处与链接 | 对本设计的参考边界 |
|---|---|---|
| Pyramid Vision Transformer: A Versatile Backbone for Dense Prediction Without Convolutions | ICCV 2021，[官方论文页](https://openaccess.thecvf.com/content/ICCV2021/html/Wang_Pyramid_Vision_Transformer_A_Versatile_Backbone_for_Dense_Prediction_Without_ICCV_2021_paper.html) | 空间缩减注意力提供保留 Q、缩减 K/V 的基础，不等同变化感知的双原型分配 |
| Remote Sensing Image Change Detection With Transformers（BIT） | IEEE TGRS 2022（卷60），[DOI](https://doi.org/10.1109/TGRS.2021.3095166)，[官方代码](https://github.com/justchenhao/BIT_CD) | 遥感双时相紧凑 token 上下文建模已有先例，不能宣称“首次压缩变化检测 token” |
| Remote Sensing Change Detection With Bitemporal and Differential Feature Interactive Perception | IEEE TIP 2024，[DOI](https://doi.org/10.1109/TIP.2024.3424335)，[作者项目页](https://hongsong-wang.github.io/TIP2024/) | 双时相与差异特征交互可作为相关任务依据；本方案将外观 K 与成对变化 V 解耦并使用局部/全局压缩检索，尚需严格对照 |
| RepViT: Revisiting Mobile CNN From ViT Perspective | CVPR 2024，[官方论文页](https://openaccess.thecvf.com/content/CVPR2024/html/Wang_RepViT_Revisiting_Mobile_CNN_From_ViT_Perspective_CVPR_2024_paper.html)，[官方代码](https://github.com/THU-MIG/RepViT) | 高效结构重参数化可作为部署设计参考，不更换本项目骨干、不照搬 RepViT 结论 |
| ACNet: Strengthening the Kernel Skeletons for Powerful CNN via Asymmetric Convolution Blocks | ICCV 2019，[官方论文页](https://openaccess.thecvf.com/content_ICCV_2019/html/Ding_ACNet_Strengthening_the_Kernel_Skeletons_for_Powerful_CNN_via_Asymmetric_ICCV_2019_paper.html) | 1×3、3×1 与 3×3 的可合并方向卷积已有基础，本项目复用既有 RepDW3，不以该算子自身作为原创 |

本轮拟主张的研究问题是：在轻量遥感二值变化检测中，能否通过**高分辨率子像素语义读出 + 保持完整查询的变化感知非对称检索 + 可折叠时空变化值构造**，实现对真实细粒度变化的更有效判别与部署成本控制。该组合中的每个基础技术都有既有研究，创新性必须由任务特定数据流、严格消融、几何/时空机制分析（本轮为普通欧氏）和相对强基线的精度效率证据支撑，不能只以模块名字或组合数量主张新颖性。此处不是穷尽2024–2026年所有相关文献的查新结论。

## 14. 最终执行指令摘要

在 CASA-CD 当前工作树新建主线 CASA-STRAC。保留共享 MobileNetV2、cg TAR、DCR 及共同训练协议；抽取原 DiffGuide；删除活动 HRA-LSD/双曲路径。将原 FineRefine 改为 SSR（32ch DCR 语义、32ch 双向时空局部特征、16ch 子像素原图差异、可选32ch STRAC 上下文；直接输出4ch→PixelShuffle 256²）。STRAC 在128²使用完整 Q，另一日期 64² 局部及32²全局压缩 KV，4头、每查询40 token、双向共享投影；V 由每级可折叠时空重参数化及对应 DCR 语义构造，K/V 共享 guide 驱动的正负软分配。最终仅用融合特征直接预测，不再有旧粗 logits 直通或零 Gamma 旁路。

新建 `train_scripts/CASA-STRAC/Run1/`，五臂、两seed、两库共20项，先完成新源码检查、真实数据短训、全量验证冒烟和训练后折叠验证预案。正式训练需另行授权。Run1 的目标首先是证明细节读出、压缩检索和时空重参数化的可归因价值；不承诺指标一定提升，不以测试集作为设计依据。若模型整体提升但小目标或边缘没有改善，必须如实报告，不能宣称已解决 Run13 的核心问题。
