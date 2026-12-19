# CASA-CD · Run13 停训与 Run14 前置诊断执行方案

> 执行对象：本地项目中的 Codex / 服务器操作端。当前任务是安全停止 Run13 队列、保护现有产物、使用已有 checkpoint 完成四项诊断，并提交证据充分的复盘报告。**本任务不设计或实现 Run14，不启动正式训练，不修改 Run13 模型结构，不使用 TEST 集进行诊断与结构选择。**
>
> 依据：2026-12-01 GitHub 快照 `420e80244447d6895172d8c4d98f6cf3a59366cd`，Run13 v2 运行源码记录 `911b740e8ff3403d9695c50b55bfeac9c3a173ce`。实际执行前，以服务器相应轮次 `source_code.tar.gz`、运行 manifest、日志及实时队列为准。本方案不代表服务器操作已经执行。

## 1. 研究目的与已知证据

本轮诊断不是为了继续寻找能够提升 TEST F1 的参数组合，而是回答四个问题：

1. HRA 是补充 FineRefine 原有特征，还是实际取代了它？
2. 区域变化 L 和局部细节 H 是否能够区分真实小目标、真实变化边界和不相关背景纹理？
3. 双曲几何相对欧氏几何是否提供了额外且与任务相关的判别信息？
4. 为什么 Run13 的 SYSU CTRL 相比 Run12R 下降？FineRefine 原有特征的衰减到底是 HRA 导致的，还是基础网络本身存在的问题？

### 1.1 证据基线（执行前已有，不作为新实验的结论）

Run13 冻结结构：共享 MobileNetV2 → TAR(cg) → DCR(reparam) → FineRefine。HRA-LSD 使用 128²、16 通道 stem，投影为 d=16，中心加权 3×3 质心，区域变化 L 与细节变化 H 各 16 通道；逐通道绝对值拼接，经 PW/DW 混合、DCR d1 语义门控和 γ 残差注入 FineRefine 的 DW3×3 之前。其后为 DW→BN→SiLU→1×1。所有臂共用 guide 监督。新增参数 3,584，部署约 2.029251 M。

SYSU 双 seed 结果（原始日志末个完整 TEST 块及最佳验证 epoch；单位 %）：

| Arm | VAL F1 | TEST F1（仅历史描述） | VAL BF1@1px | VAL BF1@2px | 最佳 epoch |
|---|---:|---:|---:|---:|---|
| CTRL | 81.33865 | 81.36065 | 25.01035 | 34.38828 | 6 / 36 |
| E_LOW | 81.35750 | 82.33460 | 25.04846 | 34.53347 | 6 / 26 |
| E_FULL | 81.05005 | 82.30545 | 23.59111 | 32.70021 | 4 / 13 |
| H_FULL | 81.44885 | 82.54380 | 23.87603 | 33.07366 | 14 / 4 |

- `E_LOW−CTRL` VAL +0.01885 pp，`E_FULL−E_LOW` −0.30745 pp（双 seed 同负），`H_FULL−E_FULL` +0.39880 pp（seed 2334 +0.8603，2335 −0.0627），`H_FULL−CTRL` +0.11020 pp。未证明稳定功能收益。
- SYSU val 极小组件只有 98 个、734 个变化像素，全部变化像素约 5,644 万。小样本组件指标必须报实际计数，不仅报百分比。CTRL/E_LOW/E_FULL/H_FULL 双 seed 检出数分别 14/12、19/10、9/12、10/7（覆盖≥50%）；65–256 px 组件检出数分别 45/55、51/35、32/40、32/29（每 seed 分母 248）。这些是每图 8 连通 GT 组件，不必然是完整真实物理目标。
- 原 FineRefine 隐特征与 HRA 残差 RMS 比值存在异常增大。E_FULL-2335 最佳 epoch13：原特征 0.011415、更新 0.16933、比值 14.834；末 epoch106：原特征 3.3518e−8、更新 0.87254、比值约 2.6032e7。E_LOW-2335 最佳 epoch26 比值 90.512，末轮约 45779。H_FULL-2334 最佳比值 4.254，末轮 40.715；H_FULL-2335 最佳 0.36985，末轮 53327。**比值大不等于预测贡献大**，后续 DW/BN/SiLU 可能改变响应；分支因果贡献尚未测量。
- SYSU E_LOW-2335 最佳 epoch 门控变化区域均值 0.49429、背景 0.93230；E_FULL-2335 对应 0.79574 / 0.90487。门控均值并不等于预测贡献，而且原诊断标签由 256² 双线性下采样后 >0.5 得到，可能漏掉小目标。
- SYSU CTRL 两 seed 末轮 VAL F1 约 79.64%，H_FULL 约 79.70%，均低于各自最佳轮；训练损失降、验证损失升。LEVIR 已完成 CTRL/E_LOW 最佳轮 162–180，训练趋势不同。需要区分数据集泛化与模块作用，不以延长训练或调整 TEST 阈值解决。
- 历史 SYSU CTRL TEST：Run11 82.61105%、Run12R 82.60085%、Run13 81.36065%。跨轮描述差异 −1.24020 pp，不能先验认定是某一组件或随机性导致。
- GitHub 快照显示 13/16 完成；E_FULL-2335/LEVIR 最后完整验证 epoch176，H_FULL-2334/LEVIR epoch116，H_FULL-2335/LEVIR 尚无同步日志。执行时重新清点，不用旧快照代替实时状态。

原始日志中部署折叠差异最大约 1.192e−6，完整 TEST 二值差均为 0。现有日志未证明几何公式错误，亦没有足够证据证明几何有效。

## 2. 停训、保护现场与运行范围

### 2.1 先读项目规则与环境

- 本地 `F:\Code_Repositories_2\CursorCode\CASA-CD`；RSML-3 `/home/yqwang/projects/CASA-CD`，环境 `casacd`。按 `.codex/SERVER.md`、实际 runtime 的 `environment.sh` 及 `run_one.py` 激活环境。
- 连接仅使用 `.codex/ssh.py` / `.codex/status.py` 的既有方式，凭据从 `.vscode/sftp.json` 读取，不打印、不复制到报告。
- Run13 日志根目录 `/home/yqwang/outputs/CASA-CD/CASA-MinorGoal/Run13`，权重根目录 `/share_datasets/yqwang/checkpoints/CASA-CD/CASA-MinorGoal/Run13`；Run12R 对应同级目录。不要误操作 CASA-Pyramid 同名 Run13。

### 2.2 安全停止 Run13（用户已经授权停训）

先检查 `pipeline_status.json`、`pipeline.pid`、`ps`、`nvidia-smi`、活动子进程命令行、调度器 cwd 和对应 placement。保留停训前状态与每个活动任务最近完整 epoch。禁止复用历史 PID。

```bash
ROOT=/home/yqwang/outputs/CASA-CD/CASA-MinorGoal/Run13
cat "$ROOT/pipeline_status.json"
cat "$ROOT/pipeline.pid"
nvidia-smi
# 先人工/程序核对 pid 对应的 /proc/<pid>/cmdline、cwd、归属及运行目录
# 确认是本轮 pipeline 且仍存活，才执行：
kill -TERM <verified_run13_pipeline_pid>
```

`911b740` 的 `pipeline.py` 安装 SIGTERM handler，转为 KeyboardInterrupt，并对自身活动子进程组发送 SIGTERM；超时才 SIGKILL，写 stopped 状态。先停止唯一调度器，防止杀掉一个训练子进程后自动补位。随后确认队列不再启动任务、活动 PID 退出、GPU 仅剩合法其他任务；仅在确有本轮残留且身份核实后清理其进程组。不得 `pkill python` 或按 GPU 一刀切杀进程。

`last.pth` 在完整 epoch 后以临时文件替换方式保存；停止时正在运行的 epoch 可能尚未保存。保留 `.tmp`、失败日志、旧源码及权重，不将 `.tmp` 当成可用权重，不伪造完整 TEST。若调度器已自然结束，直接记录实际结果，不再发送信号。若发现任务已经停止，不重复停训。

### 2.3 快照和输出隔离

新建独立诊断目录（下文 `${DIAG}`）：

```text
/home/yqwang/outputs/CASA-CD/CASA-MinorGoal/Run13/analysis/pre_run14/
  inventory/           # 停训前后状态、清点表、环境、checkpoint/运行来源
  branch/              # 测试1
  discrimination/      # 测试2
  geometry/            # 测试3
  baseline/            # 测试4
  figures/             # 固定样本的可视化与汇总图
  summary.md
  diagnostic_manifest.json
```

诊断脚本放本地 `tools/CASA-MinorGoal/Run13_diagnostics/`（若项目已有合适 tools 目录，沿用项目布局），部署到独立 analysis 工作区。按轮次分别解包只读源码到工作区 `runtime_run13/`、`runtime_run12r/`，用独立 Python 进程或明确的 `PYTHONPATH` 加载，禁止两个版本同进程混用 `model` 包。不要覆盖 `models/`、训练 runtime、原训练日志、原 result.json 或 checkpoint。文件清单沿用现有 manifest，不新增哈希/校验机制。

保留每项 `run_manifest.json`、`source_manifest.json`（如存在）、`evaluation_manifest.json`、`continuations.json`、`placement.json`、`deploy_check.json`、`last.pth`、`best_model.pth`、`train_log.txt`、`result.json`（完整任务）。记录实际 epoch、step、是否中断/续训、训练环境和数据划分。以完整日志块核验已完成任务。若 checkpoint 缺失或无法读取，记 unavailable，不用邻近 seed 或别的轮次补齐。

### 2.4 实验矩阵和资源

| 范围 | 权重 | 内容 |
|---|---|---|
| SYSU Run13 四臂 × 两 seed | best + last | 核心四项诊断；CTRL 用于无 HRA 对照；完整 8 个任务优先 |
| LEVIR Run13 已有四臂 | 可用 best + last | 同样分析；未完成的明确标注“截至 epoch/step 的阶段 checkpoint” |
| SYSU Run12R CTRL × 两 seed | best + last（存在才用） | 基线退化、分支原始响应与同权重/初始化等价性 |
| Run12R / Run13 CTRL | 重建初始状态；一次受控真实 batch 的更新检查 | 不进行正式再训练；仅在诊断工作区运行 |

最佳权重从 `last.pth` 的 `best_state_dict` 与 `best_epoch` 读取，并与 `best_model.pth` 核对；末权重读取 `last.pth['state_dict']`，实际末 epoch=`last['epoch']−1`。不以文件修改时间或文件名猜测最佳轮次。若两份 best 权重不同，先查保存中断及日志时间，明确选择依据。

第一阶段：优先完成 SYSU best 四项测试，继而 SYSU last、LEVIR、历史基线。LEVIR 不完整训练不能形成正式跨库双 seed 结论。只使用实际空闲且获授权的 GPU（此前为 GPU1，需实时核实）；诊断 batch 默认 4 或 8，根据实测调整，完整验证不得 drop_last。不要启动额外训练队列；不要求并行，避免干扰其他任务。只保存少量固定示例的完整特征，其余在线累计统计，避免生成全库 BCHW 大张量文件。

## 3. 共同诊断协议

### 3.1 数据、模型和精度

- 仅 train/val，主要性能与分布诊断用完整 val，train 用于描述目标面积分布、固定标准化/纹理阈值、真实 batch 梯度及初始化检查。诊断 train 采用无随机增广的确定性读取；梯度测试额外复现原训练增广，明确区分。
- 直接使用冻结版本 `Dataset`、`transforms.Scale(256,256)`、`Normalize(MEAN,STD)`、`ToTensor()`，保持 RGB、A/B 配对、mask gray≥128、图像 bilinear 和 mask nearest。`Dataset` 自身返回 `(img,label)`；诊断 wrapper 增加 `file_list[idx]` 和索引，不改原类。按原 list 顺序遍历，禁止 shuffle，禁止漏图。无需创建 test loader。
- 从各自 manifest 精确构造模型。Run13 CTRL `module='guide'`；其余 `module='lsd'`、`lsd_geometry='euclidean'/'lorentz'`、`lsd_detail` 和 `lsd_dim=16`。`tar_variant='cg'`、`decoder_variant='reparam'`；context_seed 采用实际 manifest（Run13 为对应 seed）。严格 `load_state_dict(..., strict=True)`。
- 诊断推理 `model.eval()` + `torch.inference_mode()`，FP32，无 AMP；默认先使用 strict FP32（关闭 cudnn/matmul TF32、benchmark），确保配对一致。另以日志中原始 evaluation backend（cudnn TF32 true，matmul TF32 false，benchmark true）及原评估 batch32 复核基准，必要时减少 batch 并注明。不得将不同精度或不同 batch 的细微结果差异误判为模块收益。
- 主诊断使用未折叠 eval 权重，便于读取 BN 和分支；正常预测与折叠 `predict()` 做一致性抽查。原部署验证首级最大概率差≤2e−4，二值差应记录。若不一致，先查源码及权重，不混用折叠前后的诊断。FineRefine 的两处 BN 当前有意保留，不能擅自折叠。
- 阈值固定 `prob>0.5`（raw logit>0），不做阈值搜索。记录异常 finite、shape、空掩码、预测/标签类型及实际样本数。所有 GT 参与仅限离线统计，不进入模型预测或门控计算。

### 3.2 评价口径

基础指标：整库 TP/FP/FN/TN 计算 Recall、Precision、OA、F1、IoU、Kappa；不存在分母时标为 NA，不能当 0。对每图记录计数以便配对分析。边界指标沿用 `SpatialMetrics`：3×3 形态学梯度、replicate padding、Chebyshev 匹配容差 1/2 px，先累计匹配/边界计数再求 BF1；内部 F1 采用 GT dilation2−erosion2 带之外的像素。

组件指标使用已经修复的 `component_stats` / `ComponentRecall`，GT 8 连通、面积档 1–16 / 17–64 / 65–256 / >256 px、覆盖≥0.5 视为检出；报告每档 GT 组件数、检出数、组件召回、GT 像素数、TP、像素召回，并报告背景 FP rate=FP/(FP+TN)。另报完整组件覆盖率分布（0、(0,0.25)、[0.25,0.5)、[0.5,0.75)、[0.75,1]），避免单个 50% 阈值决定结论。这里的组件不是严格的实例级检测 AP，尤其切片边界与小标注碎片需单独注明。

每个对照使用同一图、同一权重、同一后端；按数据集和 seed 分开报告，再给配对平均差。建议固定诊断随机种子 20261201，按图像（如有原场景 ID 优先按场景）进行配对 bootstrap 1000 次，报告 95% 区间；不是训练随机种子不确定性。无足够对象/场景则报样本量和 NA，不能过度解读。对于离线干预，F1 差 0.36 pp、0.59 pp 可作为既有参考量级，不是统计显著性；同时看小目标、边界、FP。多个统计的目的为定位机制，不宣称多重检验后显著。

### 3.3 固定诊断样本与分区

先以 train 标签、无增强确定整体组件面积/前景比例分布及背景纹理量级。val 全量统计。可视化固定样本按 val GT 面积档、细长/复杂边界、无变化高纹理、较大区域选择，分层各 3–5 张，空档标记；另用 CTRL best 的 FN/FP 选取固定失败样例（明确是条件分析），所有实验臂用同一列表。不得给每个臂挑不同的有利图。

建立 `sample_manifest.csv`（dataset, split, filename, component ids/area, reason, reference seed/checkpoint）。源标签保持 256²；128²/64² 特征需要与输入像素中心对齐。主方案把**标量证据图** bilinear 上采样至256²（align_corners=False），在原 GT 分区统计；同时报告 128² 按 2×2 GT 面积覆盖权重的统计作为稳健性检查，不能把原图小目标直接二值下采样丢失。

分区采用以下固定定义：

| 分区 | 定义（原图像素） |
|---|---|
| Tiny / Small / Medium / Large | 原始 GT 8 连通组件分档；各组件等权与全像素加权都报告 |
| Changed edge | GT 双侧形态梯度（3×3 replicate），与 GT 前景交集；另报双侧边界带 |
| Changed interior | GT 前景且距 GT 边界至少 2px（沿用 `mask_boundary(radius=2)==0`） |
| Near background | GT 背景且位于 GT 边界 2px 带内 |
| Far background | GT 背景且位于 2px 带外 |
| Textured background | Far background 且双时相平均灰度 Sobel 梯度幅值高于 train Far background 的固定 75% 分位数 |
| Smooth background | Far background 且梯度幅值低于 train Far background 的固定 25% 分位数 |
| FP / FN / TP / TN | 同一固定基准 checkpoint@0.5 的预测与 GT 交集；另列各 arm 自身 FP/FN（仅用于自身错误诊断） |

RGB 纹理代理使用反归一化图像恢复至 [0,1]，灰度统一采用 0.299R+0.587G+0.114B，两时相梯度幅值平均；不要将纹理背景等同于配准错误或光照变化。Tiny/Small 与边界分区允许重叠，明确交叉统计，不把重叠样本相加为总数。原图对齐方式固定，后处理不改标签。

## 4. 测试一：分支贡献与原始 FineRefine 衰减

### 4.1 要回答的问题

既有 RMS 比值只是输入融合点的幅度证据。本测试在**同一训练好的模型**上进行反事实推理，判断 HRA 是否实际改变最终预测、原始 FineRefine 是否已经丧失预测贡献，以及二者是否存在互补或竞争。

### 4.2 精确挂钩位置

依据 `911b740:models/model/casa_net.py` 中 `CASANet._decode`、`_primary`、`FineRefine.head_in/head_out`，以及 `hra_lsd.py:HRALocalDecomposition.forward`。不应关闭整个 `fine` 模块来声称只关闭其原始特征，因为 HRA 也使用 FineRefine 的下游预测头。

设 `B` 为 `self.head(pyramid[0])` 上采样至128²后的 coarse logit，`F` 为 `fine.head_in(B, stem)`，`U` 为 `gamma * out(gate * hidden)`，`R(F+U)=fine.head_out(F+U)`。

```python
# 诊断脚本中的独立 readout；不写回训练模型。
# 注意：_decode 返回 pyramid, auxiliary, stem, stem_a, stem_b。
@torch.inference_mode()
def branch_forward(model, a, b):
    pyramid, _, stem, sa, sb = model._decode(a, b, return_aux=False)
    coarse = model.head(pyramid[0])
    base = model._resize(coarse, stem.shape[-2:])
    fine = model.fine.head_in(base, stem)
    if model.module == 'lsd':
        # 正式实现建议复用测试2/3的 extract_lsd，直接读取 U，避免相减精度损失。
        parts = extract_lsd(model.context.residual, sa, sb, pyramid[0])
        update = parts['update'].to(fine.dtype)
    else:
        update = torch.zeros_like(fine)
    zero = torch.zeros_like(fine)
    logits128 = {
        'full': base + model.fine.head_out(fine + update),
        'no_hra': base + model.fine.head_out(fine),
        'no_original_fine': base + model.fine.head_out(update),
        'zero_hidden': base + model.fine.head_out(zero),
        'coarse_only': base,
    }
    return {k: model._resize(v, a.shape[-2:]) for k, v in logits128.items()}
```

`extract_lsd` 见 §5.2。模型 eval 下不更新 BN running stats，不重估 BN，不把 γ 参数永久置零。`zero_hidden` 与 `coarse_only` 要分开：DW 后 BN 和 out bias 可能导致零输入仍产生非零 logit 修正。`no_original_fine` 仅去除 `F`，coarse 路径和 DCR 语义条件保持存在；不能称“只靠 HRA 的独立网络”。CTRL 中 `full=no_hra`、`no_original_fine=zero_hidden` 应严格或数值容差内相等。诊断脚本 full 与原 predict 在相同设置下概率最大差目标≤1e−6（二值差为0；超差先定位）。

### 4.3 计算贡献（全 val）

| 指标 | 计算方式 |
|---|---|
| HRA 条件贡献 | `metric(full) − metric(no_hra)` |
| Fine 原特征条件贡献 | `metric(full) − metric(no_original_fine)` |
| HRA 单独条件收益 | `metric(no_original_fine) − metric(zero_hidden)` |
| 原特征单独条件收益 | `metric(no_hra) − metric(zero_hidden)` |
| 交互（logit） | `Z_full − Z_no_hra − Z_no_original_fine + Z_zero_hidden` 的 RMS、分区均值 |
| 后端基线偏置 | `Z_zero_hidden − Z_coarse_only` |

每个模式都报 F1、Recall、Precision、BF1@1/2、内部 F1、各面积组件与像素召回、FP 率。并在原图级别记录 logit/概率差（有符号均值、绝对均值、RMS、P95）、0→1 与 1→0 数量、纠正的 FN、引入的 FP、纠正的 FP、引入的 FN。分区使用 §3.3 的固定 masks。F1 的非线性差不可直接相加为分支贡献总和，交互项只在 logit 层解释。

额外输出每图 Fine RMS、Update RMS、相加后 RMS、通道级 RMS、余弦相关、各自经过 DW 的 RMS（同一 DW；BN 处理后的实际响应另记），不要用接近 0 的分母制造无限比值；分母<1e−8 时标记 near_zero，并保留绝对幅度。对两条路径各自进行 `R(F)`、`R(U)` 与 `R(0)` 差值统计，以区分前端强度和后端实际输出贡献。

### 4.4 结果解释与判据

| 观察 | 支持的结论 | 不能声称 |
|---|---|---|
| 原特征 RMS 接近 0，去除原特征几乎不改变预测；关闭 HRA 明显退化 | 在该 checkpoint 上细节读出主要依赖 HRA，原分支功能弱化 | HRA 必然导致弱化；需测试4对照 CTRL |
| 更新 RMS 很大，但关闭 HRA 后预测几乎不变 | 下游读出可能压制、归一化或忽略 HRA | HRA 的所有参数完全失活 |
| 关闭 HRA 提升 F1、边界或小目标召回且两 seed 同向 | 已训练 HRA 在这些条件下存在负贡献 | 重新训练无 HRA 的精度会等于离线关闭结果 |
| 两条路径分别关闭均明显变差 | 存在互补或共同依赖 | 二者贡献可线性相加 |
| 原特征幅值小但关闭后明显变差 | 下游 BN/读出仍利用小幅特征 | 仅凭 RMS 宣称原分支失活 |

最佳 checkpoint 用于判断当前方案实际功能；末轮用来分析演化，不以末轮代替 best 正式结果。固定诊断网络去掉分支会改变 BN 输入分布，这是干预本身的一部分，不是重新训练的结构消融结果。必要时只在独立补充诊断中记录分布偏移，不在主结论重估 BN。

产物：`branch/metrics.csv`、`branch/paired_deltas.csv`、`branch/region_contribution.csv`、`branch/channel_rms.csv`、`branch/per_image.npz`、固定样本差异图。

## 5. 测试二：L/H 特征判别性、小目标与边缘纹理

### 5.1 要回答的问题

区分“有细节响应”“细节能判别真实变化”和“细节被后续读出利用”。如果 H 对目标边缘和背景高纹理都很强，或者在小目标上只产生周围响应而中心无有效证据，则结构瓶颈并非缺少更多高频通道。

### 5.2 共用特征提取器

以运行版 `hra_lsd.py` 的 `embed/decompose/forward` 为准，直接复用投影、卷积和几何函数；不要在诊断时另写一套近似几何。以下是实现骨架，使用该轮 `model.layers.lorentz_ops`：

```python
import torch
from torch.nn import functional as F
from model.layers.lorentz_ops import spatial_change_split

@torch.inference_mode()
def extract_lsd(res, stem_a, stem_b, d1, geometry=None, detail=None,
                gate_mode='native'):
    z_a, z_b = res.embed(stem_a).float(), res.embed(stem_b).float()
    geom = res.geometry if geometry is None else geometry
    use_detail = res.detail if detail is None else detail
    with torch.autocast(device_type=z_a.device.type, enabled=False):
        low, high = spatial_change_split(z_a, z_b, geom)
    used_high = high if use_detail else torch.zeros_like(high)
    evidence = torch.cat((low.abs(), used_high.abs()), 1).to(res.mix.weight.dtype)
    m = F.silu(res.mix(evidence))
    h = m + F.silu(res.local(m))
    semantic = F.interpolate(res.semantic(d1.float()), size=h.shape[-2:],
                             mode='bilinear', align_corners=False)
    gate = 0.25 + 0.75 * torch.sigmoid(res.gate(torch.cat((semantic, h), 1)))
    if gate_mode == 'native':
        used_gate = gate
    elif gate_mode == 'constant_initial':
        used_gate = torch.full_like(gate, 0.625)
    elif gate_mode == 'constant_channel_mean':
        # 此处为当前样本、当前通道的空间均值，保留通道选择但去除空间变化。
        used_gate = gate.mean(dim=(2,3), keepdim=True).expand_as(gate)
    else:
        raise ValueError(gate_mode)
    delta = res.out(used_gate * h)
    update = res.gamma[None,:,None,None] * delta
    return dict(za=z_a, zb=z_b, low=low, high=high, used_high=used_high,
                evidence=evidence, mix=m, local=h, semantic=semantic,
                gate=gate, used_gate=used_gate, gated=used_gate*h,
                delta=delta, update=update)
```

核对 native `fine + update` 与原 `res.forward` 一致；E_LOW 的 `high` 是未使用的反事实几何输出，实际 `used_high=0`，不得混为模型已经学习的 H。CTRL 没有 HRA 参数，不为它虚构 L/H 特征；可记录其 stem abs 差、Fine 特征和 DCR 响应作为参考（与 HRA 不同维度，只比较各自标量的判别性能）。

### 5.3 标量证据及统计

对每个位置的多通道特征 `V`，主标量 `e(V)=sqrt(mean_c(V_c²))`，此外计算 `mean(abs(V))`。保留签名 L/H 的内积与余弦，记录零向量比例。原始 HRA 是逐通道 `abs(L),abs(H)`，不要误把它描述为仅使用向量模长。

提取以下图：

- `e(stem_B−stem_A)`、`e(z_B−z_A)`；
- `e(L)`、`e(H)`、`e(L+H)`；`cos(L,H)`、`e(H)/(e(L)+e(H)+eps)`（零证据单列）；
- `e(mix)`、`e(local)`、`gate.mean(channel)`、`e(gated)`、`e(update)`；
- 原 Fine 隐特征及 coarse/full/no_hra logit、`full−no_hra` 的有符号贡献图。

对 §3.3 每个区域分别报告像素数、组件数、均值、RMS、P25/P50/P75/P90/P95、IQR；对小目标另做每组件平均/最大响应及其分布，再按组件等权汇总。用固定 train 样本的稳健尺度（例如中位数和 IQR）做辅助标准化，分母为零标记；原始数值同时报告。禁止每张图单独 min-max 归一后进行跨图数值比较。可视化对同一信号和数据集固定色标，注明裁剪百分位。

### 5.4 判别性指标

在完整 val 或确定性分层像素采样（记录种子、数量、抽样权重和真实先验）上评价：

| 二分类任务 | 正样本 | 负样本 |
|---|---|---|
| Change | GT 变化 | Far background |
| Tiny | 1–16 px GT 组件前景像素 | 同图近邻背景与高纹理 Far background（分开报告） |
| Small/Medium | 17–64 / 65–256 px GT 前景 | 同样负样本定义 |
| Edge | 真实变化前景边缘 | 不变高纹理背景；另做变化内部作为对照 |
| Texture error | 固定 CTRL 的 FP 背景 | 固定 CTRL 的 TN 高纹理背景 |

对 L/H、mix、gated、update 分别报 ROC-AUC、AP（真实正类比例或显式加权恢复原先验）、正负响应中位数差、稳健分离度 `(median_pos−median_neg)/(IQR_pos+IQR_neg+eps)`。AUC 方向固定“较大标量=正样本”，不将 AUC<0.5 自动翻转为优势。AP 跨不同抽样先验不可直接比较；相同样本对比才有效。记录全量或固定抽样，按图/场景 bootstrap；无需训练分类器。若离线标量无判别性，仍不能排除其通道组合含有判别信息；后续结合 §4 实际预测干预判断。

可选辅助：对每个 GT 小组件 C，取其外部 2px halo（排除其他 GT 前景），统计中心与 halo 的 e(H) 及正向 HRA logit 增量；同一组件 `center/(halo+eps)` 和 `center−halo`。区分细节响应是否扩散到不变区域。仅基于 val/GT 离线定义，不进入训练。

### 5.5 细节及语义门控的反事实测试

在 E_FULL/H_FULL best 同一权重上，复用 §4 的预测读出，以下一次只改变指定证据/门控：

| 模式 | 操作 | 目的 |
|---|---|---|
| native | L/H、原 gate | 基准 |
| H_off | `detail=False`，L 不变，H 置零 | 当前模型是否真正利用 H |
| L_off | L 置零，H 不变 | 当前模型是否真正利用区域变化 |
| gate_constant | gate 固定0.625 | 检查学习门控是否优于初始固定门 |
| gate_spatial_off | gate 用每图每通道空间均值 | 保留通道选择，去除空间选择 |
| semantic_off（辅助） | 仅输入 gate 的 semantic 张量置零，local 不变 | 检查 gate 是否依赖 DCR 条件 |

对 L_off / semantic_off 在诊断脚本显式插入对应张量替换，不改变模型参数。gate_constant 同时改变平均门值，因此优先结合 gate_spatial_off 解释，不能仅据此断言门控失败。置零干预属于分布外输入，结论是固定 checkpoint 敏感性，非重新训练结果。

输出 §3.2 完整指标与预测变化；重点小目标 FN 改善、halo FP、边界 precision/recall。分析 `gate*hidden` 及最终 `update`，不要只比较 gate 均值。对 fixed CTRL FP / TP 及原图小目标与背景统计 gate，避免依赖已下采样的诊断 mask。

### 5.6 判定

- H 在高纹理背景响应高、Tiny/Edge AUC/AP 不优于 L 或 stem 差，H_off 改善 BF1/组件召回：支持细节证据缺少任务判别性。
- H 对 Tiny/Edge 有更好分离，但 H_off 无影响或有害、经过 mix/gate 后分离下降：优先怀疑读出与融合，而非 H 数学形式本身。
- gate 空间选择关闭后改善且两 seed 一致，结合门控前后 FP/Tiny 分布：支持门控策略存在问题；若只是均值不同但预测无变化，不应断言无效。
- H 对真实边界好但对小目标差：分开报告，不将两个任务强行归为同一机制。

产物：`discrimination/region_stats.csv`、`component_response.csv`、`separation_metrics.csv`、`gate_ablation.csv`、`halo_stats.csv`、固定样本的 RGB A/B、GT、原始预测、L/H/gate/update/差分热图。

## 6. 测试三：双曲几何是否带来独立信息

### 6.1 核心原则

独立训练的 H_FULL 和 E_FULL 同时改变了参数学习轨迹，直接比较最终 embedding 不足以识别几何本身的贡献。必须固定完全相同的 stem、LN、投影、局部窗口及后续权重，仅替换 `spatial_change_split(..., geometry=...)`。

本测试不引入新曲率、不训练新的几何模型、不改投影维度；曲率固定 −1，实际 lift 是 `X=(sqrt(1+||z||²),z)`，不是把 z 直接当指数映射的切空间向量。

### 6.2 双向固定权重对照

| checkpoint 来源 | native 几何 | counterfactual 几何 |
|---|---|---|
| E_FULL best/last | euclidean | lorentz |
| H_FULL best/last | lorentz | euclidean |

两 seed、两库按可用权重完成。E_LOW 可作为辅助区域分量对照，不替代 E_FULL/H_FULL。每次 `extract_lsd` 以同一缓存的 `za/zb`、d1 和 F 执行，确保 `z_a,z_b` 逐位相同；不得重建不同投影。native 与 counterfactual 只替换几何，后续 mix/local/gate/out/γ 均相同。验证结果不构成正式几何训练消融；H→E 单边退化也可能只是训练适配，必须双向并结合判别统计。

### 6.3 半径、曲率效应和几何数值

设 Lorentz 时间分量 t=√(1+||z||²)，到原点 O 的测地半径 `r=acosh(t)=asinh(||z||)`。计算 A/B 的 radius、局部质心和公共锚 M 的 radius；记录 mean/std/CV（均值接近零不报 CV）、P1/P5/P50/P95/P99/max、按变化/背景/Tiny/Edge 分区统计。近原点比例（r<0.1、0.25、0.5）作为描述，不是双曲有效性的硬阈值。`radius CV` 单独不足以证明层级表示。

同时在固定权重下记录：

- `L_E,H_E,L_H,H_H`（下标 E/H 表示空间，不混淆细节 H）；逐位置 `||L_H−L_E||/(||L_E||+eps)`、`||H_H−H_E||/(||H_E||+eps)`、余弦、Pearson/Spearman（抽样明确）、绝对 RMS 差；零分母比例，报告全局相对 RMS `RMS(diff)/RMS(ref)`。
- 欧氏对齐中心距离与 Lorentz 对齐中心距离 `d_H=acosh(t_A t_B−z_A·z_B)`；使用冻结版稳定距离或 FP64 参考，不用不稳定 FP32 内积减1直接推断差异。比较距离的排序、相对尺度及任务分离指标。
- `L+H` 重构：欧氏 `z_B−z_A`，Lorentz 共同锚中心 Log 差经 PT 到原点后的空间部分。检查最大误差、RMS、有限性；随机小样本用 FP64 独立参考验证流形单位条件、切向条件、PT 等距；记录 `xi` clamp 前负值、质心归一化前 Minkowski norm²<1 的比例和幅度（只诊断，不改变运算）。
- 分区 ROC-AUC/AP、组件响应及 halo 指标沿用测试二，同一固定权重下比较 H/E。另用 train 固定样本估计每分量 RMS 做尺度匹配后比较（仅分析，不能改变正式模型）；原始尺度始终同时报告。区分几何排序/方向变化与单纯整体缩放。
- 固定权重后端预测：native vs swapped geometry，输出完整 val F1/BF1/小目标/背景 FP，比较实际 logits。另报告 gate 随几何改变的响应差异。

### 6.4 判定与后续研究边界

| 结果模式 | 可支持的判断 |
|---|---|
| 半径集中近原点，H/E 证据几乎同向、排序近似、判别指标基本一致 | 在当前 embedding/读出下双曲机制缺少可测独立价值，不能靠更复杂公式宣称优势 |
| H/E 差异明显，但 H 的 Tiny/Edge 判别无改善或背景 FP 更差 | 几何确实改变了特征，尚未形成任务相关优势 |
| H 的特征判别改善，而固定后端预测退化 | 可能存在读出适配/尺度/门控问题，尚不能证明结构有效 |
| 两种 checkpoint 来源均显示 H 在相同样本的 Tiny/Edge 分离改善，预测及分区指标也有一致优势 | 值得保留几何研究，但仍需新一轮匹配训练证实 |

如果 H_FULL 在 Run13 不满足预注册功能门与小目标门，应据实结束**当前 HRA-LSD 精度设计**，不以离线诊断绕过正式门限。离线诊断可以确定新机制的研究假设，不能宣称双曲空间整体无效或已有独立增益。若证据只说明半径小，不直接建议扩大半径或学习曲率。

产物：`geometry/radius_stats.csv`、`geometry/pair_geometry_delta.csv`、`geometry/numerical_checks.json`、`geometry/fixed_weight_metrics.csv`、`geometry/region_separation.csv`、半径分布和 H/E 同图对比。

## 7. 测试四：基线退化、FineRefine BN 与训练轨迹

### 7.1 源码与训练协议等价性核查

不能简单把 Run13 CTRL 的 TEST 下降归因于 HRA（CTRL 没有 HRA），也不能假定一定是随机种子。对 Run12R CTRL 和 Run13 CTRL 的实际 frozen source、manifest 按 seed 对齐：

- 模型构建顺序、encoder/TAR/DCR/head/FineRefine 参数 shape 和初始化；guide 的构造顺序、LN 是否重复、guide loss 与四级损失权重；预训练实际加载的 key、缺失/不匹配 key。
- Adam lr/betas/eps、body coupled L2、context conv decoupled WD、参数组成员；warmup200、poly0.9、实际 optimizer steps、batch32、num_workers1、context_seed、训练 sampler/worker RNG、梯度有限性检查。
- 训练/验证 list 原始内容及长度、实际 A/B/label 文件，验证增强是否关闭，尺寸/标签/归一化、训练随机裁剪与交换；仅对 train/val 做数据诊断，不访问 TEST 内容做结构决策。
- torch/cuda/cuDNN、GPU 型号、backend TF32/benchmark、是否 OOM/续训、checkpoint 保存/恢复。注意 Run13 的 checkpoint 代码保存 `loader_rng_state['evaluation']=test_loader.generator.get_state()`，恢复至 `select_loader.generator`，当选模 split=val 时并非同一 generator；记录为恢复状态来源不一致。val 无随机增强且不 shuffle，此项是否影响训练轨迹需验证，不能直接认定是基线下降原因。E_LOW SYSU 和 CTRL-2334 LEVIR 有续训记录；SYSU 两 CTRL 的日志未见续训。

已初步核对 GitHub 上两个版本的 MobileNetV2、TAR、DCR、dataset、transforms 文件内容一致；但这不等于实际训练轨迹相同。Run13 的 `head_in/head_out` 拆分在 CTRL 下理论等价，需要基于实际 frozen source 验证。

### 7.2 初始等价性与单步训练检查

在独立诊断进程执行（不保存至训练权重路径）：

1. 按两个实际 manifest、相同 seed、相同预训练，重建 Run12R 与 Run13 的 CTRL，记录初始化时各 key 与最大绝对差、参数/缓冲区数量和初始化后 RNG 状态。逐版本按原入口构造顺序（包括 loader generator 创建、模型构建和 optimizer）；先 CPU FP32 再同一 GPU strict FP32。
2. 使用完全相同的一批真实 train 图片与标签（已固定增广结果，保存文件名及增广记录），分别运行 `eval` 四级 logits 和 guide raw logits，比对 encoder 各层、TAR/difference、DCR d1、FineRefine 输出。如果模型/guide 结构或参数不匹配，记录第一处差异，不使用 `strict=False` 掩盖。
3. 两种比较分别进行：A 原协议独立初始化（检测构造/RNG 差异）；B 同名同形参数严格等价后从相同权重出发（检测计算实现差异）。若 key 不同，仅在已人工确认对应关系后映射，说明不可映射部分；不能自动填零或随机补权重。
4. 在同一真实 batch 上，分别进入 train 模式，固定随机状态，使用各版本原 `training_losses` 和 optimizer、同一步 lr（复现实际 warmup/更新顺序），记录四级 logits、guide、BCE/Dice、总 loss、梯度逐层 RMS/maxdiff、BN running buffer 变化和一次 `optimizer.step()` 后参数差。若需要分辨 stochastic CUDA 行为，在相同权重和 batch 下重复一次，采用相同 backend。只做诊断一至两步，不创建新正式 run、不用 probe 权重初始化 Run14。
5. 比较前 1–3 个 train epoch 的已存日志（loss main/guide、lr、val F1、Recall/Precision、val loss、step）。没有历史中间 checkpoint 时不声称已恢复完整权重轨迹。

严格等价检查记录 `torch.equal`、max_abs、relative RMS 和二值差，FP32 目标 maxdiff≤1e−6（涉及不同 kernel 的浮点舍入可单独给容差和原因）。不同初始状态先查 seed 和构造顺序，不直接算单步差后归因于 HRA。

### 7.3 FineRefine BN、通道有效性与参数尺度

对所有 Run13 best/last，以及 Run12R CTRL best/last：

| 对象 | 统计 |
|---|---|
| `fine.fuse.weight` | 每输出通道 L2、RMS、接近零比例；分别统计 base logit 输入权重与 stem A/B 输入权重 |
| `fine.norm` / `fine.dw_norm` | affine weight/bias、running_mean/var、num_batches_tracked，`abs(weight)/sqrt(running_var+eps)`，每通道及分位数 |
| `fine.dw.weight` | 每通道核 RMS/L1，接近零比例 |
| `fine.out.weight/bias` | 每输入通道权重幅值及非零比例 |
| HRA `gamma`, `out`, `project`, `mix`, `local`, `gate` | 各参数 RMS、通道/权重尺度、γ P50/P95/max；结合测试一实际输出贡献 |

说明：BN `eps` 使用真实模块值，不能因 running_var 极小就计算出不存在的无限增益。历史代码注释记载过 FineRefine 折叠不稳，但本轮是否存在同样现象需要权重实测。不要将小 running_var 单独等同于通道死亡。

利用 forward hooks/显式 `head_in/head_out` 分解，对完整 val 统计这些节点的逐通道均值、RMS、标准差及近零比例：fuse pre-BN → norm → SiLU(F) → F+U → DW → dw_norm → SiLU → out，以及 `coarse logit`。Run12R 的 FineRefine 没有完全相同公开方法时，从冻结代码同一算子位置 hook。报告 `RMS<1e−6 / 1e−4 / 1e−3` 的通道数量和总通道数，另报相对全层中位数 1% 以下通道数量；这是描述阈值不是绝对失活定义。均值常量而方差低的通道与真正接近0的通道分开；结合下游权重和测试一关闭贡献。

如可用 checkpoint 覆盖多个 epoch，只分析存在的 epoch。常规只有 best/last 两份权重，不以插值虚构中间参数。日志已有 full-val Fine/HRA RMS 可画完整轨迹；CTRL 缺少该日志时仅报告 best/last 的真实诊断。尤其检查：

- CTRL 也是否存在 FineRefine 隐特征 RMS 大幅衰减？若是，说明不是 HRA 独有问题。
- LSD 臂是否比 CTRL 原始特征更弱、同时去掉原特征对预测影响更小？若是，支持融合竞争假设。
- BN affine 的衰减与卷积权重衰减、输出头权重之间是否一致？若仅输入尺度变化但实际输出贡献仍在，不认定死亡。
- 若有 `last.pth` optimizer 状态，记录关键参数 moment RMS；不要用 optimizer moment 代替当前梯度。可选做固定真实 train batch 的独立 backward，在复制模型上统计关键层任务梯度与主梯度，不更新原权重/BN。

### 7.4 泛化与数据分布诊断

从日志读取每一条完整验证 epoch 以及对应 TRAIN-EPOCH、MODULE-DIAG、SPATIAL-DIAG，保留续训边界。若重复 epoch，按实际有效 checkpoint/最后完整记录处理并记录重复，不拼接出不存在的训练轨迹。绘制每 seed train main loss（与 val 主损失口径可比）、guide/总 loss、val F1/Recall/Precision、BF1、tiny 检出数、HRA 更新比、lr 随实际 optimizer step 的变化。比较 SYSU、LEVIR 时以 step 对齐，不用 epoch 数直接比较。

额外按 train/val 无增广标签统计：每图变化像素比例、空图率、各面积组件数与像素占比、目标边界像素比例；若有原场景 ID，检查划分的场景分布及重叠，不能仅凭文件名判断数据泄漏。比较 val 与 train 的分布差异；只有直接数据支持时才能解释 SYSU 与 LEVIR 的泛化差异。按当前 loss 计算 Tiny 前景像素占比、Tiny 对整图 BCE 的实际损失/梯度贡献比例（固定 batch，logit 梯度，可选）说明小目标监督稀释风险，而不在本轮增加 loss 或改变协议。

### 7.5 判断基线问题是否定位成功

- 如果初始和一次更新数值一致、train/val 数据协议一致，但历史曲线有差异：记录 CUDA 算法、环境/随机轨迹等未确定因素，不能宣称已找到唯一原因。后续如有必要再申请一次短训重现对照，不在当前任务自动启动。
- 如果源代码、初始化、guide 或优化器存在实际差异：确定第一处差异、影响范围及对应 manifest，给出可验证的因果链。不能因为 TEST 较高就选回旧协议。
- 如果原特征衰减在 CTRL 与 HRA 均存在：Run14 首先需要保证共同底座的细节读出有效，再判断新增几何是否有必要。
- 如果只在 HRA 中出现明显的原特征功能弱化：优先考虑分支功能分工及融合机制，不因 γ 大/小单独下结论。

产物：`baseline/source_protocol_diff.md`、`baseline/init_equivalence.json`、`baseline/one_step_equivalence.json`、`baseline/bn_channel_stats.csv`、`baseline/activation_channel_stats.csv`、`baseline/curves.csv`、`baseline/data_distribution.csv`、训练曲线和通道响应图。

## 8. 实施脚本与验收

建议实现如下脚本（新建于隔离的 tools 目录；命名可沿用项目惯例，不复制整个训练框架）：

```text
tools/CASA-MinorGoal/Run13_diagnostics/
  common.py             # 版本、manifest、checkpoint、dataset、完整验证、分区和配对累计
  inventory.py          # 停训后的只读清点（停训操作由已授权执行端按 §2 验证后完成）
  branch_probe.py       # §4；同时输出共享激活统计
  discrimination.py     # §5；共用 extract_lsd 与分区
  geometry_probe.py     # §6；复用同权重前端及判别统计
  baseline_probe.py     # §7；分版本子进程、日志与参数/激活分析
  report.py             # 生成 CSV/JSON/图及最终 summary.md
  test_diagnostics.py   # 小规模针对性单测
```

CLI 统一参数 `--run-root --checkpoint-root --source-root --output-dir --dataset --arm --seed --checkpoint {best,last} --batch-size --device`，另提供只读 manifest/固定样本路径。上述为实现接口建议，非仓库当前已有命令。所有报告写入 `${DIAG}`，失败保留日志，禁止自动重训。支持从已完成诊断阶段继续，但不覆盖不同 checkpoint/精度模式结果。每个文件明确 dataset/seed/arm/epoch/step、geometry、precision、runtime 来源。

启动顺序：

1. 安全停训、清点、确认冻结源码和权重完整性；先读取已完成 SYSU 8 项的 best/last。
2. 完成 `test_diagnostics.py` 和一批真实 val 样本的无干预 full sanity；若失败先修诊断脚本，不改训练模型。
3. SYSU best 的测试一、二、三；共用前端缓存减少重复 encoder/TAR/DCR 推理。测试四先查源码、manifest、日志及参数，再做激活和单步检查。
4. SYSU last 对应诊断；LEVIR 所有可用权重，同样运行，未完成项明确标注训练步数。
5. Run12R CTRL 对照和两版本初始/单步等价；汇总配对结果和判定。无需全部再跑训练或预先估计训练时长。

### 8.1 必需单测（只检查会影响判断的风险）

- full 原生输出等价、CTRL no_hra 等价、zero_hidden 与 coarse_only 正确区分；同一个 U 作用于不同 F 时的非线性读出不应被错误实现成简单 logit 加法。
- 流式统计与小张量直接统计一致；batch 切分不改变累计计数、末 batch 不丢失；CPU/GPU 传递显式，禁止直接 `np.asarray(cuda_tensor)`。
- 8 连通组件面积/覆盖与 SciPy 参考一致，含孤立 1px、对角相连、多 run 跨行、边界组件、空 GT；分区 GT 1px 目标不能在统计阶段消失。
- 在同一 HRA 的固定 `za/zb` 上切换 E/H，不修改任何参数、BN 缓冲区；native 复现、同日零、时相交换证据不变、FP64 几何参考、有限性。
- 小目标/边缘指标分母为0返回 NA，AP 与 AUC 相同样本对比；配对 bootstrap 同图同步重采样。
- 诊断前后原权重与模型参数未被修改；单步测试仅使用独立模型副本。不得用诊断结果更新原训练 best/last。

## 9. 最终报告要求（完成诊断后交付）

在 `analysis/pre_run14/summary.md` 按以下顺序给出结论，不只输出一堆图和 CSV：

1. 执行情况：实际停训时间、已完成/中断任务、checkpoint 覆盖及缺失、环境、样本数和评估口径。
2. 核心结果：测试一 full/no_hra/no_original_fine/zero_hidden/coarse_only 的配对 F1、BF1、tiny/中小目标、背景 FP；真实预测贡献与 RMS 比值是否一致。
3. 细节判别：L/H 分区响应、AUC/AP、组件 halo、H_off/L_off 与 gate 反事实；说明问题出在证据本身还是后端使用。
4. 几何：同权重双向对照、半径及近原点比例、几何差异、Tiny/Edge 判别差和预测差；明确是否值得保留双曲研究。
5. 基线：Run12R/Run13 CTRL 等价性、BN/通道和实际贡献、泛化曲线；说明基线下降是否找到了直接原因。
6. 一张根因表：问题、直接证据、反例、支持程度（确认/支持/待验证/否定）、对 Run14 的设计约束。不要提前写 Run14 架构或保证指标提升。

必须同时报告两个 seed 以及完整 val 的主要计数；阶段 LEVIR 不冒充正式完成。若某项诊断因数据、源码或 checkpoint 缺失而无法完成，明确所缺文件、已完成部分和受限结论。所有数字引用原始 CSV/JSON、日志文件路径或报告表，不填假设数据。

### 9.1 决策优先级（不是 Run14 方案）

| 诊断结果 | Run14 前置设计约束 |
|---|---|
| CTRL 自身细节读出衰减或协议不等价 | 先确认稳定共同底座；不在退化基线上解释相对增益 |
| HRA 实际替代原始 FineRefine | 后续需明确分支功能与实际贡献，避免无约束相加竞争 |
| H 的判别性不足 | 不再简单扩大高频分解、窗口或通道数；先解决真实变化与纹理区分 |
| H 判别性存在但读出丢失 | 优先解决后端语义使用与融合位置/方式，保持几何对照可归因 |
| 双曲仅产生尺度变化或没有稳定判别优势 | 停止当前双曲局部几何精度路线，除非获得新的任务相关证据 |
| 数据分布及小目标梯度贡献明确不足 | 作为共同底座/训练问题另行提出控制实验，不能包装为 HRA 创新 |

不把离线干预的提升直接当成新的正式指标。若诊断支持多个解释，按证据强度排序，保留不确定性；Run14 的结构设计和训练授权由用户在本报告审核后另行给出。

## 10. 来源、边界与提交规范

本方案依据以下 GitHub 文件（固定引用，后续以实际服务器冻结版本校准）：

- [Run13 v2 实际运行源码记录：911b740](https://github.com/YuqiWang-code/CASA-CD/commit/911b740e8ff3403d9695c50b55bfeac9c3a173ce)
- [Run13 阶段快照：420e802](https://github.com/YuqiWang-code/CASA-CD/commit/420e80244447d6895172d8c4d98f6cf3a59366cd)
- [阶段结果](https://github.com/YuqiWang-code/CASA-CD/blob/420e80244447d6895172d8c4d98f6cf3a59366cd/docs/temporary/CASA-MinorGoal_Run13_partial_results.md)；[15 份压缩日志](https://github.com/YuqiWang-code/CASA-CD/tree/420e80244447d6895172d8c4d98f6cf3a59366cd/docs/temporary/run13_logs)
- [casa_net.py](https://github.com/YuqiWang-code/CASA-CD/blob/911b740e8ff3403d9695c50b55bfeac9c3a173ce/models/model/casa_net.py)；[hra_lsd.py](https://github.com/YuqiWang-code/CASA-CD/blob/911b740e8ff3403d9695c50b55bfeac9c3a173ce/models/model/layers/hra_lsd.py)；[lorentz_ops.py](https://github.com/YuqiWang-code/CASA-CD/blob/911b740e8ff3403d9695c50b55bfeac9c3a173ce/models/model/layers/lorentz_ops.py)
- [train_CASA.py](https://github.com/YuqiWang-code/CASA-CD/blob/911b740e8ff3403d9695c50b55bfeac9c3a173ce/models/train_CASA.py)；[metric_tool.py](https://github.com/YuqiWang-code/CASA-CD/blob/911b740e8ff3403d9695c50b55bfeac9c3a173ce/models/model/metric_tool.py)
- [Run13 PROTOCOL](https://github.com/YuqiWang-code/CASA-CD/blob/911b740e8ff3403d9695c50b55bfeac9c3a173ce/train_scripts/CASA-MinorGoal/Run13/PROTOCOL.md)；[pipeline.py](https://github.com/YuqiWang-code/CASA-CD/blob/911b740e8ff3403d9695c50b55bfeac9c3a173ce/train_scripts/CASA-MinorGoal/Run13/pipeline.py)
- [Run12R 历史代码参考 377559a](https://github.com/YuqiWang-code/CASA-CD/commit/377559af3e93cab6472a1c8aa99eae775e7cdded)；[项目状态](https://github.com/YuqiWang-code/CASA-CD/blob/420e80244447d6895172d8c4d98f6cf3a59366cd/.codex/STATE.md)

上述诊断中的反事实模式、分区定义、抽样种子和统计规则属于本次提出的执行设计，不是已有训练结果。代码骨架需在对应冻结版本和真实数据上通过 §8 单测后使用。当前网页会话没有访问 RSML-3 的 SSH 执行能力，无法确认实时停止、权重完整或实际诊断结果。

按照 AGENTS.md、README 和当前用户授权更新 `.codex/STATE.md`、README 的进度与结论；提交诊断脚本、必要的精简指标/复盘文件及规定源码快照，原始图片、权重、大型特征、outputs 和凭据不提交 Git。用户当前要求的是停训后的诊断任务，不自动提交新的模型改动、不启动 Run14。完成后汇报实际执行结果及 Git 提交（仅按项目授权执行），等待用户审核下一轮设计。
