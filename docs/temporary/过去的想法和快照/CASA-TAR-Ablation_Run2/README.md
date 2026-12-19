# CASA-TAR-Ablation / Run2 结果快照（2026-12-09 13:44 跑完）

协议 `casa_tar_ablation_run2_v1`，源码冻结在 `source_code.tar.gz`（`runtime_manifest.json`
逐文件 SHA-256，43 个文件），运行环境 `torch 2.14.0+cu132 / CUDA 13.2 / RTX 5090`。
4 臂 × 2 seed × 2 库 = **16 任务全部完成、0 失败**，GPU0 双槽（每槽 reservation 12.8 / 12.4 GiB），
总墙钟约 24 h（预估 28 h），GPU1 未使用。

本目录每个任务一个 TXT（配置、参数量、逐 epoch 验证轨迹、逐 epoch 空间诊断、训练步采样、
`TEST RESULTS` 原文、以及 SYMCG/DIFF 四次的 val 小目标离线诊断表）。原始日志、检查点、
`per_image_cm.npz` 留在服务器 `/home/yqwang/outputs/CASA-CD/CASA-TAR-Ablation/Run2/`，
按仓库约定不入库。

## 一、臂定义（严格对称门控的重构，单因子隔离）

| 臂 | `--tar-variant` | 结构 |
|---|---|---|
| `SYMCG` | `cg` | `SymCGStage`：差分支 `SiLU(1×1[|P−Q|])`、内容支 `SiLU(1×1[P+Q])`，门只读 64 维差分、融合 `δ + G·content`，自粗向细闭环 + α 门控精炼（α 初始 0.25） |
| `DIFF` | `diff` | 最小 TAR：`|P−Q|` → 1×1+BN → SiLU → `RepLocalBlock`，无门控/无传播 |
| `SYMCG_NOGATE` | `cg_nogate` | 门退化为常数 0.5，部署丢弃门卷积，其余逐位一致 |
| `SYMCG_NOPROP` | `cg_noprop` | 关断自粗向细闭环，其余张量不变 |

四臂共享逐位一致的初始化流（同 seed 同 `context_seed`），`--module manifold`、
`--decoder-variant reparam`、`support=mass`、`prototype_pooling=lorentz`、`aggregate=lorentz`、
4 万步 / batch 32 / val 选模 / test 独立。

## 二、val F1（%，选模 epoch）与运行开销

| 臂 | SYSU 2334 | SYSU 2335 | LEVIR 2334 | LEVIR 2335 |
|---|---|---|---|---|
| SYMCG | 81.69 (e14) | 81.67 (e13) | 91.49 (e162) | 91.55 (e150) |
| DIFF | 82.05 (e17) | 81.50 (e13) | 91.45 (e156) | 91.33 (e162) |
| SYMCG_NOGATE | 81.97 (e18) | 81.82 (e15) | 91.67 (e167) | 91.41 (e173) |
| SYMCG_NOPROP | 81.67 (e27) | 81.94 (e46) | 91.58 (e159) | 91.54 (e159) |

- 单任务：SYSU 10,125–11,663 s、LEVIR 10,126–10,286 s；峰值显存 10,605–11,008 MiB（process 约 12.2–12.6 GiB）。
- 训练后四尺度部署折叠 maxdiff 4.8e−07–2.3e−05，`deploy_binary_disagreement = 0`（16/16）。
- SYSU 最优 epoch 集中在前 50（13–46），LEVIR 集中在 150–173；SYSU 早停/过拟合明显。

## 三、预注册对照与判定（candidate−reference，pp，逐 seed 逐库）

| 对照 | 门槛 | SYSU 2334 / 2335 | LEVIR 2334 / 2335 | 判定 |
|---|---|---|---|---|
| `content_context`（SYMCG−DIFF） | SYSU ≥ +0.36，LEVIR ≥ −0.36 | −0.37 / +0.17 | +0.04 / +0.22 | **fail** |
| `learned_gate`（SYMCG−NOGATE） | 同 | −0.29 / −0.15 | −0.18 / +0.13 | **fail** |
| `propagation`（SYMCG−NOPROP） | 同 | +0.01 / −0.27 | −0.09 / +0.01 | **fail** |

四条臂在 SYSU 上全部落在 81.50–82.05（0.55 pp 带宽），差异在噪声尺度内；LEVIR 的三个 "pass"
只是"不劣化"（≥ −0.36），不构成增益证据。

**边界保护（SYMCG−DIFF）**：BF1@2 SYSU +1.61 / +1.95、LEVIR +0.37 / +0.47；
BF1@1 SYSU +1.28 / +1.64、LEVIR +1.07 / +0.79——两库两 seed 全正，**pass**。
这是唯一明确成立的收益。

## 四、小目标离线诊断（val，阈值 0.5，1–16 px GT 组件，8 邻接）

| 指标 | SYSU 2334 | SYSU 2335 | LEVIR 2334 | LEVIR 2335 |
|---|---|---|---|---|
| SYMCG 组件召回 | 17.3% | 16.3% | 9.3% | 9.3% |
| DIFF 组件召回 | 14.3% | 18.4% | 6.5% | 7.4% |
| Δ组件召回（pp） | +3.06 | **−2.04** | +2.78 | +1.85 |
| SYMCG 像素召回 | 13.4% | 12.1% | 8.2% | 8.5% |
| DIFF 像素召回 | 12.3% | 14.3% | 4.0% | 5.1% |
| Δ像素召回（pp） | +1.09 | **−2.18** | +4.18 | +3.41 |
| Δ背景 FP 率（pp） | −0.23 | −0.68 | −0.04 | +0.03 |

门限 `recall_floor = −1.00 pp`、`background_fp_ceiling = +0.05 pp`：SYSU/2335 的组件召回 −2.04、
像素召回 −2.18 同时击穿下限 → **tiny-object protection = fail**。

绝对水平更值得注意：1–16 px 组件召回在 SYSU 只有 14–18%、LEVIR 6–9%，两个 TAR 都一样。
这不是 TAR 的问题，是主干（MobileNetV2 四尺度 + 224 原型检索）在这两个库上的能力边界；
TAR 既没有修好它，也没能在第二个 seed 上稳定保住它。

## 五、TEST（描述性，val 选模，无判定权）

| 库 | 臂 | 2334 | 2335 |
|---|---|---|---|
| SYSU | SYMCG | 82.52 | 82.97 |
| SYSU | DIFF | 81.94 | 82.30 |
| SYSU | SYMCG_NOGATE | 82.33 | 82.83 |
| SYSU | SYMCG_NOPROP | 83.28 | 82.79 |
| LEVIR | SYMCG | 91.15 | 91.21 |
| LEVIR | DIFF | 90.88 | 90.77 |
| LEVIR | SYMCG_NOGATE | 90.99 | 91.01 |
| LEVIR | SYMCG_NOPROP | 90.96 | 91.19 |

TEST 端 SYMCG 对 DIFF 一致为正（SYSU +0.58/+0.67，LEVIR +0.27/+0.44），与 Run1 同形态：
TEST 有个正差、val 判不死。按预注册规则不能据此改判，也不能写成"test 独立盲测通过"。
参数：SYMCG 2.021047 M 训练 / 1.970916 M 部署；DIFF 1.973683 / 1.923808 M——
多出的 47 k 参数换来的是边界 F1，不是总 F1。

## 六、结论

1. **TAR 有效性未建立**（overall fail）：主对照 fail、两个机制隔离 0/2、小目标保护 fail；
   只有边界保护 pass。`models/` 里保留 `cg` 是因为它与 Run2 冻结源码一致，不是因为它被验证有效。
2. 可辩护的表述：对称 TAR 在以 F1 为主判据的协议下与最小 `|P−Q|` 统计上不可区分，
   但它把边界 F1 稳定抬高 0.4–2.0 pp，且不增加多少参数。
3. 若继续这条线，应换判据（边界加权 F1 / 小目标召回）或在数据侧放大 1–16 px 组件，
   而不是继续加门控参数——Run1（旧门控）与 Run2（新对称门控）两次都已说明参数化不解决问题。

## 七、复现

```bash
# 逐任务指标（本地，从 outputs/CASA-TAR-Ablation/Run2 读）
python train_scripts/CASA-TAR-Ablation/Run2/compare.py --root outputs/CASA-TAR-Ablation/Run2
# 小目标离线诊断（服务器，val，最省时间的做法是全量 4 臂 × 2 库，约 40 min）
cd .../Run2/runtime/train_scripts/CASA-TAR-Ablation/Run2 && \
/home/yqwang/miniforge3/envs/casacd/bin/python -u diagnose_small_objects.py \
  --root /home/yqwang/outputs/CASA-CD/CASA-TAR-Ablation/Run2 \
  --models /home/yqwang/outputs/CASA-CD/CASA-TAR-Ablation/Run2/runtime/models
```

同目录的 `CASA-TAR-Ablation_Run2_模型图.pptx` 是本轮源码的结构图；模型开关说明见
`models/README.md`，主线叙述见根 `README.md` 的「TAR 消融」小节。
